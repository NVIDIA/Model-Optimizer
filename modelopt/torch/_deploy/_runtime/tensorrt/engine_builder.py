# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools
import logging
import re
import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import onnx
import tensorrt as trt

from modelopt.onnx.autocast.convert import convert_to_f16
from modelopt.onnx.utils import check_model_uses_external_data, name_onnx_nodes, save_onnx

from ..._runtime.common import read_bytes, timeit, write_bytes, write_string
from ..._runtime.tensorrt.layerwise_profiling import process_layerwise_result
from ...utils import OnnxBytes
from .constants import (
    DEFAULT_NUM_INFERENCE_PER_RUN,
    SHA_256_HASH_LENGTH,
    TRT_MODE_FLAGS,
    WARMUP_TIME_MS,
    TRTMode,
)
from .tensorrt_utils import convert_shape_to_string, prepend_hash_to_bytes

logging.basicConfig(
    level=logging.INFO,
    format="[modelopt][_deploy] - %(levelname)s - %(message)s",
    stream=sys.stdout,
)


def _run_trtexec_with_logging(args: list[str], cwd: Path | None = None) -> tuple[int, bytes]:
    """Run a 'trtexec' command via subprocess, logging the cmd and any failure output.

    The 'trtexec' binary is hardcoded as the executable; only its arguments may be supplied
    by the caller. This restricts the function to trtexec invocations.

    Output handling: stdout and stderr are merged and captured in memory.
    On failure (non-zero returncode) or timeout, the captured output is logged at ERROR level;
    on success, this function emits nothing to the console.

    Args:
        args: Arguments to pass to trtexec (without the 'trtexec' command itself).
        cwd: Optional working directory for the subprocess.

    Returns:
        A tuple of (returncode, output) where output is the combined stdout/stderr bytes.

    Raises:
        FileNotFoundError: If the 'trtexec' binary is not found in PATH.
        subprocess.TimeoutExpired: If trtexec does not finish within 60 minutes.
            The captured output is logged before re-raising.
    """
    cmd = ["trtexec", *args]
    logging.info(" ".join(cmd))
    try:
        result = subprocess.run(  # nosec B603 - cmd[0] is hardcoded "trtexec"
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(cwd) if cwd else None,
            timeout=3600,
        )
    except FileNotFoundError as e:
        raise FileNotFoundError(
            "'trtexec' binary not found. Please ensure TensorRT is installed and 'trtexec' is in PATH."
        ) from e
    except subprocess.TimeoutExpired as e:
        logging.error((e.stdout or b"").decode(errors="ignore"))
        raise
    if result.returncode != 0:
        logging.error(result.stdout.decode(errors="ignore"))
    return result.returncode, result.stdout


def _get_profiling_params(profiling_runs: int) -> list[str]:
    return [
        f"--warmUp={WARMUP_TIME_MS}",
        f"--avgRuns={DEFAULT_NUM_INFERENCE_PER_RUN}",
        f"--iterations={profiling_runs * DEFAULT_NUM_INFERENCE_PER_RUN}",
        "--noDataTransfers",
        "--useCudaGraph",
        "--useSpinWait",
    ]


def _get_trtexec_params(
    engine_path: Path,
    builder_optimization_level: str,
    timing_cache_file: Path | None = None,
    verbose: bool = False,
) -> list[str]:
    cmd = [
        f"--saveEngine={engine_path}",
        f"--builderOptimizationLevel={builder_optimization_level}",
        "--skipInference",
    ]

    if timing_cache_file:
        cmd.append(f"--timingCacheFile={timing_cache_file}")

    if verbose:
        cmd.append("--verbose")

    return cmd


def _is_low_bit_mode(trt_mode: str) -> bool:
    return trt_mode in [
        TRTMode.INT8,
        TRTMode.INT4,
        TRTMode.FLOAT8,
        TRTMode.BEST,
        TRTMode.STRONGLY_TYPED,
    ]


def _update_dynamic_shapes(dynamic_shapes: dict, cmd: list[str]) -> None:
    """Update the dynamic shapes in the command list."""
    shapes = ["minShapes", "optShapes", "maxShapes"]
    for shape in shapes:
        if shape in dynamic_shapes:
            cmd.extend([f"--{shape}={convert_shape_to_string(dynamic_shapes[shape])}"])


@functools.cache
def _default_artifact_dir() -> Path:
    """Return this process's private temporary directory for builds without an ``output_dir``.

    The default must not be a fixed path under the shared temp dir: another local user could
    pre-create it, plant symlinks in it, or swap the engine between its write and read-back. One
    unpredictable directory per process keeps timing-cache reuse across calls and bounds what is
    left behind to one directory, however many engines the process builds.
    """
    return Path(mkdtemp(prefix="modelopt_trt_"))


_TRTEXEC_VERSION_PATTERNS = (
    re.compile(r"TensorRT(?:\s+version)?\s*[:=]\s*(\d+)\.", re.IGNORECASE),
    re.compile(r"\[TensorRT v(\d{2})\d{4,6}\]"),
)
_STANDARD_ONNX_DOMAINS = ("", "ai.onnx", "ai.onnx.ml")


def _has_nonstandard_op(model: onnx.ModelProto) -> bool:
    """Return True if any node (including subgraphs and local functions) is non-standard."""
    local_functions = {(fn.domain, fn.name) for fn in model.functions}

    def _nodes_have_nonstandard(nodes) -> bool:
        for node in nodes:
            if (node.domain, node.op_type) not in local_functions:
                norm_domain = "" if node.domain == "ai.onnx" else node.domain
                if (
                    node.domain not in _STANDARD_ONNX_DOMAINS
                    or node.op_type == "SimplifiedLayerNormalization"
                    or not onnx.defs.has(node.op_type, norm_domain)
                ):
                    return True
            for attr in node.attribute:
                subgraphs = (
                    (attr.g,)
                    if attr.type == onnx.AttributeProto.GRAPH
                    else (attr.graphs if attr.type == onnx.AttributeProto.GRAPHS else ())
                )
                if any(_nodes_have_nonstandard(g.node) for g in subgraphs):
                    return True
        return False

    return _nodes_have_nonstandard(model.graph.node) or any(
        _nodes_have_nonstandard(fn.node) for fn in model.functions
    )


def _get_trtexec_major_version(trtexec_path: str | None) -> int | None:
    """Return the TensorRT major version reported by ``trtexec_path``, or ``None``."""
    if not trtexec_path:
        return None
    try:
        result = subprocess.run(  # nosec B603 - resolved trtexec path with fixed flag
            [trtexec_path, "--help"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    banner = result.stdout or ""
    for pattern in _TRTEXEC_VERSION_PATTERNS:
        if match := pattern.search(banner):
            return int(match.group(1))
    return None


def _is_trt11() -> bool:
    """Return True when the active TensorRT CLI (or Python binding fallback) is >= 11."""
    cli_major = _get_trtexec_major_version(shutil.which("trtexec"))
    if cli_major is not None:
        return cli_major >= 11
    return int(trt.__version__.split(".", maxsplit=1)[0]) >= 11


def _convert_onnx_precision_for_trt11(onnx_path: Path, low_precision_type: str) -> None:
    """Encode FP16/BF16 precision in a standard ONNX graph for TensorRT 11."""
    model = onnx.load(str(onnx_path), load_external_data=False)
    if _has_nonstandard_op(model):
        raise ValueError(
            "TensorRT 11 FP16/BF16 builds with custom or plugin ops require offline AutoCast "
            "conversion followed by precision='stronglyTyped'."
        )
    target_dtype = (
        onnx.TensorProto.FLOAT16
        if low_precision_type == TRTMode.FLOAT16
        else onnx.TensorProto.BFLOAT16
    )
    declared_dtypes = (
        {
            v.type.tensor_type.elem_type
            for v in (*model.graph.input, *model.graph.output, *model.graph.value_info)
            if v.type.HasField("tensor_type")
        }
        | {init.data_type for init in model.graph.initializer}
        | {
            attr.t.data_type
            for node in model.graph.node
            if node.op_type == "Constant"
            for attr in node.attribute
            if attr.name == "value"
        }
    )
    if target_dtype in declared_dtypes and onnx.TensorProto.FLOAT not in declared_dtypes:
        return
    external_data = check_model_uses_external_data(model)
    if external_data:
        onnx.external_data_helper.load_external_data_for_model(model, str(onnx_path.parent))
    name_onnx_nodes(model.graph)
    model = convert_to_f16(
        model,
        low_precision_type=low_precision_type,
        keep_io_types=True,
    )
    save_onnx(model, str(onnx_path), save_as_external_data=external_data)


def _artifact_dir(output_dir: Path | None) -> Path:
    """Return ``output_dir`` (created if missing), or this process's private temporary directory."""
    if not output_dir:
        return _default_artifact_dir()
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


@timeit
def build_engine(
    onnx_bytes: OnnxBytes,
    trt_mode: str = TRTMode.FLOAT32,
    engine_path: Path | None = None,
    timing_cache_path: Path | None = None,
    calib_cache: str | None = None,
    dynamic_shapes: dict | None = None,
    plugin_config: dict | None = None,
    builder_optimization_level: str = "3",
    output_dir: Path | None = None,
    verbose: bool = False,
    decomposable_attentions: bool = False,
) -> tuple[bytes | None, bytes]:
    """This method produces serialized TensorRT engine from an ONNX model.

    Args:
        onnx_bytes: Data of the ONNX model stored as an OnnxBytes object.
        engine_path: Path to save the TensorRT engine.
        timing_cache_path: Path to save/load the TensorRT timing cache.
        trt_mode: The precision with which the TensorRT engine will be built. Supported modes are:
            - TRTMode.FLOAT32
            - TRTMode.FLOAT16
            - TRTMode.BFLOAT16
            - TRTMode.INT8
            - TRTMode.FLOAT8
            - TRTMode.INT4
            - TRTMode.STRONGLY_TYPED
            - TRTMode.BEST
            For more details about TensorRT modes, please refer to:
            https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#trtexec-flags
        calib_cache: Calibration data cache.
        dynamic_shapes: Dictionary of dynamic shapes for the input tensors. Example is as follows:
            {
                "minShapes": {"input": [1,3,244,244]},
                "optShapes": {"input": [16,3,244,244]},
                "maxShapes": {"input": [32,3,244,244]}
            }
        plugin_config: Dictionary of plugin configurations. Example is as follows:
            {
                "staticPlugins": ["staticPluginOne.so", "staticPluginTwo.so", ...],
                "dynamicPlugins": ["dynamicPluginOne.so", "dynamicPluginTwo.so", ...],
                "setPluginsToSerialize": ["dynamicPluginOne.so", "pluginSerializeOne.so", ...],
                "ignoreParsedPluginLibs": False
            }
        builder_optimization_level: Optimization level for the TensorRT builder.
            For more details, please refer to:
            https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/python-api/infer/Core/BuilderConfig.html
        output_dir: Directory to save the engine file and trtexec artifacts.
            If not provided, this process's private temporary directory is used (created on first
            use, not removed at exit).
        verbose: Set trtexec command to verbose or not.
        decomposable_attentions: Allow TensorRT to decompose Attention layers when no dedicated
            fused kernel supports their shape or dtype.

    For TensorRT 11, FP16/BF16 precision is encoded in standard ONNX graphs while preserving I/O
    types. Implicit quantization modes, calibration caches, and FP16/BF16 builds with custom
    plugins require offline conversion or quantization followed by ``stronglyTyped``.

    Raises:
        ValueError: TensorRT 11 is given an unsupported implicit mode, calibration cache, or
            custom-plugin FP16/BF16 build.

    Returns:
        The generated engine file data.
        The stdout log produced by trtexec tool. \
            [If there is subprocess.CalledProcessError, this byte variable is transferred to str]
    """
    trt11 = _is_trt11()
    mode_flags = TRT_MODE_FLAGS[trt_mode]
    if trt11:
        if (
            trt_mode
            not in (TRTMode.FLOAT32, TRTMode.FLOAT16, TRTMode.BFLOAT16, TRTMode.STRONGLY_TYPED)
            or calib_cache is not None
        ):
            raise ValueError(
                "TensorRT 11 requires explicit ONNX precision. Quantize the model offline "
                "and use precision='stronglyTyped' without a calibration cache."
            )
        has_plugins = bool(
            plugin_config
            and any(
                plugin_config.get(key)
                for key in ("staticPlugins", "dynamicPlugins", "setPluginsToSerialize")
            )
        )
        if has_plugins and trt_mode in (TRTMode.FLOAT16, TRTMode.BFLOAT16):
            raise ValueError(
                "TensorRT 11 FP16/BF16 builds with custom plugins require offline AutoCast "
                "conversion followed by precision='stronglyTyped'."
            )
        mode_flags = []

    def _build_command(
        onnx_path: Path,
        engine_path: Path,
        calib_cache_path: Path | None = None,
        timing_cache_path: Path | None = None,
    ) -> list[str]:
        cmd = [f"--onnx={onnx_path}"]
        cmd.extend(mode_flags)

        if trt_mode == TRTMode.INT8 and calib_cache and calib_cache_path:
            write_string(calib_cache, calib_cache_path)
            cmd.append(f"--calib={calib_cache_path}")

        if dynamic_shapes:
            _update_dynamic_shapes(dynamic_shapes, cmd)

        if decomposable_attentions:
            cmd.append("--decomposableAttentions=*")

        if plugin_config:
            for key, plugins in plugin_config.items():
                if key == "ignoreParsedPluginLibs":
                    if plugins:
                        cmd.append("--ignoreParsedPluginLibs")
                elif isinstance(plugins, list):
                    cmd.extend([f"--{key}={plugin}" for plugin in plugins])

        opt_level = "4" if _is_low_bit_mode(trt_mode) else builder_optimization_level
        cmd += _get_trtexec_params(engine_path, opt_level, timing_cache_path, verbose=verbose)

        return cmd

    def _setup_files_and_paths(
        tmp_dir_path: Path,
        engine_path: Path | None,
        timing_cache_path: Path | None,
    ) -> tuple[Path, Path, Path | None, Path | None, Path]:
        tmp_onnx_dir = tmp_dir_path / "onnx"
        onnx_bytes.write_to_disk(str(tmp_onnx_dir))
        onnx_path = tmp_onnx_dir / f"{onnx_bytes.model_name}.onnx"
        if trt11 and trt_mode in (TRTMode.FLOAT16, TRTMode.BFLOAT16):
            _convert_onnx_precision_for_trt11(onnx_path, trt_mode)

        final_output_dir = _artifact_dir(output_dir)
        engine_path = (
            Path(engine_path)
            if engine_path
            else final_output_dir / f"{onnx_bytes.model_name}.engine"
        )
        engine_path.parent.mkdir(parents=True, exist_ok=True)
        calib_cache_path = final_output_dir / "calib_cache" if calib_cache else None
        timing_cache_path = (
            Path(timing_cache_path) if timing_cache_path else final_output_dir / "timing.cache"
        )

        return onnx_path, engine_path, calib_cache_path, timing_cache_path, final_output_dir

    with TemporaryDirectory() as tmp_dir:
        onnx_path, engine_path, calib_cache_path, timing_cache_path, final_output_dir = (
            _setup_files_and_paths(Path(tmp_dir), engine_path, timing_cache_path)
        )
        cmd = _build_command(onnx_path, engine_path, calib_cache_path, timing_cache_path)

        try:
            ret_code, out = _run_trtexec_with_logging(cmd)
            if ret_code != 0:
                return None, out

            engine_bytes = prepend_hash_to_bytes(read_bytes(engine_path))
            engine_hash = engine_bytes[:SHA_256_HASH_LENGTH].hex()[:8]
            engine_path_with_hash = (
                final_output_dir / f"{engine_hash}-{onnx_bytes.model_name}.engine"
            )
            shutil.move(engine_path, engine_path_with_hash)
            logging.info("Engine saved to %s", engine_path_with_hash)

            return engine_bytes, out
        except Exception as e:
            logging.exception(str(e))
            return None, str(e).encode()


@timeit
def profile_engine(
    engine_bytes: bytes,
    profiling_runs: int = 1,
    onnx_node_names: list[str] | None = None,
    enable_layerwise_profiling: bool = False,
    dynamic_shapes: dict | None = None,
    output_dir: Path | None = None,
) -> tuple[dict[str, float] | None, bytes]:
    """This method profiles a TensorRT engine and returns the detailed results.

    Args:
        engine_bytes: Bytes of the serialized TensorRT engine, prepended with a SHA256 hash.
        onnx_node_names: List of node names in the onnx model.
        profiling_runs: number of profiling runs. Each run runs `DEFAULT_NUM_INFERENCE_PER_RUN` inferences.
        enable_layerwise_profiling:
            True or False based on whether layerwise profiling is required or not.
        dynamic_shapes: Dictionary of dynamic shapes for the input tensors. Example is as follows:
            {
                "minShapes": {"input": [1,3,244,244]},
                "optShapes": {"input": [16,3,244,244]},
                "maxShapes": {"input": [32,3,244,244]}
            }
        output_dir: Directory to save the engine file and trtexec artifacts.
            If not provided, this process's private temporary directory is used (created on first
            use, not removed at exit).
    Returns:
        Layerwise profiling output as a json string.
        Stdout log produced by trtexec tool.
    """

    def _build_command(engine_path: Path, profile_path: Path, layer_info_path: Path) -> list[str]:
        cmd = [f"--loadEngine={engine_path}"]
        cmd += _get_profiling_params(profiling_runs)

        if enable_layerwise_profiling:
            cmd += [
                "--dumpProfile",
                "--separateProfileRun",
                f"--exportProfile={profile_path}",
                "--profilingVerbosity=detailed",
                f"--exportLayerInfo={layer_info_path}",
            ]

        if dynamic_shapes:
            _update_dynamic_shapes(dynamic_shapes, cmd)

        return cmd

    def _setup_files_and_paths(tmp_dir_path: Path, engine_hash: str) -> tuple[Path, Path, Path]:
        engine_path = tmp_dir_path / f"{engine_hash}-model.engine"
        write_bytes(engine_bytes[SHA_256_HASH_LENGTH:], engine_path)

        final_output_dir = _artifact_dir(output_dir)
        profile_path = final_output_dir / f"{engine_hash}-profile.json"
        layer_info_path = final_output_dir / f"{engine_hash}-layerInfo.json"

        return engine_path, profile_path, layer_info_path

    with TemporaryDirectory() as tmp_dir:
        engine_hash = engine_bytes[:SHA_256_HASH_LENGTH].hex()[:8]
        engine_path, profile_path, layer_info_path = _setup_files_and_paths(
            Path(tmp_dir), engine_hash
        )
        cmd = _build_command(engine_path, profile_path, layer_info_path)

        try:
            ret_code, out = _run_trtexec_with_logging(cmd)
            if ret_code != 0:
                return None, out

            layerwise_results = {}
            if enable_layerwise_profiling and profile_path.exists():
                layerwise_results = process_layerwise_result(profile_path, onnx_node_names)

            logging.info("Profile saved to %s", profile_path)
            logging.info("LayerInfo saved to %s", layer_info_path)
            return layerwise_results, out

        except Exception as e:
            logging.exception(str(e))
            return None, str(e).encode()
