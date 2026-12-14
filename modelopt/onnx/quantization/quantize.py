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

"""This module is used to convert an ONNX model (w/o QDQ nodes) and calibration data into an ONNX model with QDQ nodes.

Quantization typically targets linear operations like Convolution (Conv), Matrix Multiplication (MatMul), etc., as these
transformations often yield significant performance improvements. However, many other operations can also be quantized
(i.e., they have low-precision kernels available), which can provide optimal performance with a minimal drop in
accuracy.

The default operation types that this ONNX post-training quantization (PTQ) tool quantizes in different quantization
modes are as follows:
- INT8 mode: Add, AveragePool, BatchNormalization, Clip, Conv, ConvTranspose, Gemm, GlobalAveragePool, MatMul, MaxPool,
Mul
- INT4 mode: Gemm, MatMul
- FP8 mode: Conv, Gemm, MatMul

This tool inserts Quantize-Dequantize (QDQ) nodes following compiler-friendly patterns and generates an explicit ONNX
model.
"""

import copy
import math
import os
import platform
import re
import shutil
import tempfile
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import onnx
import onnx.onnx_cpp2py_export.checker as C
import onnx_graphsurgeon as gs
import onnxslim
from onnxruntime.quantization.calibrate import CalibrationDataReader

from modelopt.onnx.logging_config import configure_logging, logger
from modelopt.onnx.op_types import is_data_dependent_shape_op
from modelopt.onnx.quantization.calib_utils import (
    CalibrationDataProvider,
    CalibrationDataType,
    RandomDataProvider,
)
from modelopt.onnx.quantization.fp8 import quantize as quantize_fp8
from modelopt.onnx.quantization.graph_rewrites import (
    cast_custom_ops,
    remove_redundant_cast_nodes,
    rewrite_strided_convs,
)
from modelopt.onnx.quantization.graph_selection import (
    find_nodes_from_mha_to_exclude,
    find_nodes_to_exclude,
    get_input_shapes,
    validate_op_types_spelling,
)
from modelopt.onnx.quantization.int4 import quantize as quantize_int4
from modelopt.onnx.quantization.int8 import quantize as quantize_int8
from modelopt.onnx.quantization.ort_utils import create_input_shapes_profile, update_trt_ep_support
from modelopt.onnx.quantization.precision_utils import _convert_to_runtime_precision
from modelopt.onnx.quantization.qdq_graph import print_stat
from modelopt.onnx.quantization.qdq_utils import (
    qdq_to_dq,
    remove_graph_input_q,
    remove_input_dq_and_output_q,
)
from modelopt.onnx.trt_utils import _load_onnx_model, interpret_trt_plugins_precision_flag
from modelopt.onnx.utils import (
    BASE_MIN_OPSET,
    QDQ_PRECISION_MIN_OPSET,
    clear_stale_value_info,
    duplicate_shared_constants,
    get_opset_version,
    name_onnx_nodes,
    save_onnx,
)

__all__ = ["quantize"]


@dataclass
class _AutotuneContext:
    ort_config: tuple[list[str], list[str], list[tuple[gs.Node, gs.Node, str]], list[str]]
    baseline_model: onnx.ModelProto
    performance_threshold: float
    output_dir: Path
    temporary_output_dir: tempfile.TemporaryDirectory | None = None

    def cleanup(self) -> None:
        if self.temporary_output_dir is not None:
            self.temporary_output_dir.cleanup()
            self.temporary_output_dir = None


def _run_with_autotune_cleanup(
    context: _AutotuneContext | None, function: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    try:
        return function(*args, **kwargs)
    except BaseException:
        if context is not None:
            context.cleanup()
        raise


def _has_qdq_site(model: onnx.ModelProto) -> bool:
    return any(node.op_type in {"QuantizeLinear", "DequantizeLinear"} for node in model.graph.node)


def _normalize_quantize_mode_for_opset(quantize_mode: str) -> str:
    """Map variants like "int4_awq", "int4_rtn", "nvfp4" to their base precision types for lookup purposes."""
    mode_lower = quantize_mode.lower()
    if "int4" in mode_lower:
        return "int4"
    if "nvfp4" in mode_lower or "float4" in mode_lower:
        return "float4_e2m1fn"
    # For "int8", "fp8", etc., return as-is (fp8 falls back to BASE_MIN_OPSET which is correct)
    return quantize_mode


def _realign_input_shapes_profile(
    input_shapes_profile: Sequence[dict[str, str]],
    original_calibration_eps: list[str],
    calibration_eps: list[str],
) -> Sequence[dict[str, str]]:
    """Keep per-EP profiles aligned after ``calibration_eps`` is updated."""
    assert len(input_shapes_profile) == len(original_calibration_eps), (
        "Number of calibration EPs and number of input-shapes-profile don't match"
    )
    assert len(set(original_calibration_eps)) == len(original_calibration_eps), (
        "Calibration EPs must be unique when input_shapes_profile is provided"
    )
    if original_calibration_eps == calibration_eps:
        return input_shapes_profile

    profiles_by_ep = dict(zip(original_calibration_eps, input_shapes_profile, strict=True))
    return [profiles_by_ep.get(ep, {}) for ep in calibration_eps]


TRT_RUNTIMES = ("general", "safety", "dla")
# Largest Conv stride in the TensorRT Safety scope (TensorRT 10.16).
SAFETY_MAX_CONV_STRIDE = 8


def _remove_intermediates(
    intermediate_dir: str, intermediate_files: list[str], use_external_data_format: bool
) -> None:
    shutil.rmtree(intermediate_dir, ignore_errors=True)
    # Some intermediates are written next to the input model or in the system temp directory.
    for file in intermediate_files:
        if os.path.exists(file):
            os.remove(file)
        if use_external_data_format and os.path.exists(file + "_data"):
            os.remove(file + "_data")


def _preprocess_onnx(
    onnx_path: str,
    use_external_data_format: bool,
    intermediate_dir: str,
    enable_shared_constants_duplication: bool,
    trt_plugins: list[str] | None,
    trt_plugins_precision: list[str] | None,
    override_shapes: str,
    simplify: bool = False,
    quantize_mode: str = "int8",
    opset: int | None = None,
    allow_cpu_fallback: bool = False,
) -> tuple[str, onnx.ModelProto, list[str], bool, bool, bool, dict, dict, bool]:
    logger.info(f"Preprocessing the model {onnx_path}")
    intermediate_generated_files = []
    model_name = os.path.splitext(os.path.basename(onnx_path))[0]

    # Load the model and weights
    onnx_model, has_custom_op, custom_ops, onnx_path, use_external_data_format, trt_unavailable = (
        _load_onnx_model(
            onnx_path,
            trt_plugins,
            override_shapes,
            use_external_data_format,
            intermediate_generated_files,
            allow_cpu_fallback=allow_cpu_fallback,
        )
    )

    # Clear stale type metadata to prevent type check failures in ORT
    if clear_stale_value_info(onnx_model):
        onnx_path = os.path.join(intermediate_dir, f"{model_name}_reconciled.onnx")
        save_onnx(onnx_model, onnx_path, use_external_data_format)
        intermediate_generated_files.append(onnx_path)

    if has_custom_op:
        onnx_path = os.path.join(intermediate_dir, f"{model_name}_ort_support.onnx")
        save_onnx(onnx_model, onnx_path, use_external_data_format)
        logger.info(
            f"Model with custom ops is saved to {onnx_path}. Model contains custom ops: {custom_ops}"
        )
        intermediate_generated_files.append(onnx_path)
    elif platform.system() != "Windows":
        logger.info(
            "No custom ops found. If that's not correct, please make sure that the 'tensorrt' python package"
            " is correctly installed and that the paths to 'libcudnn*.so' and TensorRT 'lib/' are in"
            " 'LD_LIBRARY_PATH'. If the custom op is not directly available as a plugin in TensorRT, please"
            " also make sure that the path to the compiled '.so' TensorRT plugin is also being given via the "
            " '--trt_plugins' flag (requires TRT 10+)."
        )

    # Opset 19 is the minimum required for fp16 scales in Q/DQ nodes
    # Higher opsets required for specific quantization modes (int4: 21, nvfp4: 23)
    original_opset_version = get_opset_version(onnx_model)

    # Determine minimum required opset based on quantization mode
    # Normalize quantize_mode to handle variants like "int4_awq", "nvfp4", etc.
    normalized_mode = _normalize_quantize_mode_for_opset(quantize_mode)
    mode_min_opset = QDQ_PRECISION_MIN_OPSET.get(normalized_mode, BASE_MIN_OPSET)

    # Determine target opset version
    if opset is not None:
        target_opset = opset
        # Warn if user-specified opset is below mode minimum (but still respect it)
        if opset < mode_min_opset:
            logger.warning(
                f"Opset {opset} is below the minimum opset {mode_min_opset} required for "
                f"{quantize_mode} quantization. Upgrading to opset {mode_min_opset}."
            )
            target_opset = mode_min_opset
        # Warn if user-specified opset is lower than original
        if opset < original_opset_version:
            logger.warning(
                f"Specified opset {opset} is lower than the original model's opset {original_opset_version}. "
                f"Using original model's opset {original_opset_version}."
            )
            target_opset = max(target_opset, original_opset_version)
    else:
        # Use model's opset if it's >= mode_min_opset, otherwise upgrade to mode_min_opset
        target_opset = (
            max(original_opset_version, mode_min_opset)
            if original_opset_version != 1
            else mode_min_opset
        )

    if original_opset_version < target_opset and original_opset_version != 1:
        try:
            onnx_model = onnx.version_converter.convert_version(onnx_model, target_opset)
        except Exception as e:
            logger.warning(
                "onnx.version_converter failed (%s). Performing lightweight opset update.", e
            )
            current_opset = {opset.domain: opset.version for opset in onnx_model.opset_import}
            new_opset_imports = [onnx.helper.make_opsetid("", target_opset)]
            if "com.microsoft" not in current_opset:
                new_opset_imports.append(onnx.helper.make_opsetid("com.microsoft", 1))
            for domain, version in current_opset.items():
                if domain not in ["", "ai.onnx"]:
                    new_opset_imports.append(onnx.helper.make_opsetid(domain, version))
            onnx_model.ClearField("opset_import")
            onnx_model.opset_import.extend(new_opset_imports)
        onnx_path = os.path.join(intermediate_dir, f"{model_name}_opset{target_opset}.onnx")
        save_onnx(onnx_model, onnx_path, use_external_data_format)
        logger.info(f"Model is cloned to {onnx_path} with opset_version {target_opset}")
        intermediate_generated_files.append(onnx_path)

    # Simplify model if requested
    if simplify:
        logger.info("Attempting to simplify model")
        try:
            model_simp = onnxslim.slim(onnx_model, skip_fusion_patterns=["FusionGemm"])
            if model_simp:
                onnx_model = model_simp
                onnx_path = os.path.join(intermediate_dir, f"{model_name}_simp.onnx")
                save_onnx(onnx_model, onnx_path, use_external_data_format)
                intermediate_generated_files.append(onnx_path)
                logger.info(f"Simplified model was validated and saved in {onnx_path}")
            else:
                logger.warning(
                    "Simplified ONNX model could not be validated. Will use the original model"
                )
        except Exception as e:
            logger.warning(
                f"Simplification of {onnx_path} failed with error: {e}. Will use the original model"
            )

    # Check if data-dependent shape ops are present in the model
    graph = gs.import_onnx(onnx_model)
    has_dds_op = len([node for node in graph.nodes if is_data_dependent_shape_op(node.op)]) > 0
    if has_dds_op:
        logger.debug("Found data-dependent shape operations in the model")

    # Sometimes input onnx model does not contain the node names
    # This tool depends on those names, so we assign names if needed
    graph = onnx_model.graph
    is_named = name_onnx_nodes(graph)
    is_duplicated_constant = False
    if enable_shared_constants_duplication:
        logger.info("Duplicating shared constants")
        onnx_model, is_duplicated_constant = duplicate_shared_constants(
            onnx_model
        )  # FasterViT-0, eef

    if is_named or is_duplicated_constant:
        onnx_path = os.path.join(intermediate_dir, f"{model_name}_named.onnx")
        save_onnx(onnx_model, onnx_path, use_external_data_format)
        logger.info(f"Model is cloned to {onnx_path} after naming the nodes")
        intermediate_generated_files.append(onnx_path)

    # If custom op precisions are given, add Cast or Q/DQ where appropriate.
    custom_ops_to_cast = {}
    custom_ops_to_quantize = {}
    if trt_plugins_precision:
        custom_ops_to_cast, custom_ops_to_quantize = interpret_trt_plugins_precision_flag(
            onnx_model, trt_plugins_precision, quantize_mode
        )
        if custom_ops_to_cast.get("fp16", {}):
            onnx_model = cast_custom_ops(onnx_model, custom_ops_to_cast["fp16"])
            onnx_path = os.path.join(intermediate_dir, f"{model_name}_castFP16.onnx")
            save_onnx(onnx_model, onnx_path, use_external_data_format)
            logger.info(f"Model is cloned to {onnx_path} after casting tensors to FP16")
            intermediate_generated_files.append(onnx_path)

    return (
        onnx_path,
        onnx_model,
        intermediate_generated_files,
        has_custom_op,
        has_dds_op,
        use_external_data_format,
        custom_ops_to_cast.get("fp32", {}),
        custom_ops_to_quantize,
        trt_unavailable,
    )


def _find_nodes_to_quantize_autotune(
    onnx_model: onnx.ModelProto,
    quantize_mode: str,
    trt_plugins: list[str] | None,
    high_precision_dtype: str = "fp16",
    direct_io_types: bool = False,
    op_types_to_exclude_fp16: list[str] | None = None,
    custom_ops_to_cast_fp32: dict | None = None,
    opset: int | None = None,
    mha_accumulation_dtype: str = "fp16",
    output_dir: str | None = None,
    num_schemes_per_region: int = 50,
    pattern_cache_file: str | None = None,
    state_file: str | None = None,
    qdq_baseline_model: str | None = None,
    node_filter_list: list[str] | None = None,
    verbose: bool = False,
    use_trtexec: bool = False,
    timing_cache_file: str | None = None,
    warmup_runs: int = 50,
    timing_runs: int = 100,
    trtexec_args: str | None = None,
    remote_model_path: str | None = None,
    concat_elimination: bool = True,
    nodes_to_quantize: list[str] | None = None,
    nodes_to_exclude: list[str] | None = None,
    op_types_to_exclude: list[str] | None = None,
) -> _AutotuneContext:
    """Extracts quantization information from Autotune to provide ORT quantization."""
    logger.info("Running Auto Q/DQ with TensorRT")

    try:
        from modelopt.onnx.quantization.autotune.workflows import (
            init_benchmark_instance,
            region_pattern_autotuning_workflow,
        )
    except ImportError as e:
        raise RuntimeError(
            f"Failed to import Autotune dependencies: '{e}'."
            "Make sure that all Autotune requirements are installed (i.e., TensorRT)."
        )

    benchmark_instance = init_benchmark_instance(
        use_trtexec=use_trtexec,
        plugin_libraries=trt_plugins,
        timing_cache_file=timing_cache_file,
        warmup_runs=warmup_runs,
        timing_runs=timing_runs,
        trtexec_args=trtexec_args.split() if trtexec_args else None,
        remote_model_path=remote_model_path,
    )

    if benchmark_instance is None:
        raise RuntimeError("Failed to initialize TensorRT benchmark")

    temporary_output_dir = None
    if output_dir is None:
        temporary_output_dir = tempfile.TemporaryDirectory(prefix="modelopt_autotune_")
        resolved_output_dir = Path(temporary_output_dir.name)
    else:
        resolved_output_dir = Path(output_dir)

    def model_transform(model: onnx.ModelProto) -> onnx.ModelProto:
        return _convert_to_runtime_precision(
            model,
            quantize_mode=quantize_mode,
            high_precision_dtype=high_precision_dtype,
            direct_io_types=direct_io_types,
            op_types_to_exclude_fp16=op_types_to_exclude_fp16,
            custom_ops_to_cast_fp32=custom_ops_to_cast_fp32,
            trt_extra_plugin_lib_paths=trt_plugins,
            opset=opset,
            mha_accumulation_dtype=mha_accumulation_dtype,
        )

    precision_map = {"fp16": "float16", "fp32": "float32", "bf16": "bfloat16"}
    try:
        # What quantize_int8/quantize_fp8 quantize with autotune: these nodes_to_quantize if
        # given, else Autotune's, minus the exclusions expanded as they expand them.
        final_nodes_to_exclude = find_nodes_to_exclude(
            gs.import_onnx(onnx_model), nodes_to_exclude or [], op_types_to_exclude or []
        )
        autotuner = region_pattern_autotuning_workflow(
            onnx_model,
            output_dir=resolved_output_dir,
            num_schemes_per_region=num_schemes_per_region,
            pattern_cache_file=pattern_cache_file,
            state_file=state_file,
            quant_type=quantize_mode,
            default_dq_dtype=precision_map[high_precision_dtype],
            qdq_baseline_model=qdq_baseline_model,
            node_filter_list=node_filter_list,
            verbose=verbose,
            model_transform=model_transform,
            concat_elimination=concat_elimination,
            final_nodes_to_quantize=nodes_to_quantize,
            final_nodes_to_exclude=final_nodes_to_exclude,
        )
        return _AutotuneContext(
            ort_config=autotuner.get_ort_quantization_config(),
            baseline_model=model_transform(copy.deepcopy(onnx_model)),
            performance_threshold=autotuner.config.performance_threshold,
            output_dir=resolved_output_dir,
            temporary_output_dir=temporary_output_dir,
        )
    except BaseException:
        if temporary_output_dir is not None:
            temporary_output_dir.cleanup()
        raise


def _apply_autotune_final_guard(
    candidate_model: onnx.ModelProto,
    context: _AutotuneContext,
    *,
    use_external_data_format: bool,
) -> onnx.ModelProto:
    """Keep the calibrated artifact only when it beats its no-Q/DQ reference."""
    # Keep Autotune's Torch and TensorRT imports off the ordinary quantization path.
    from modelopt.onnx.quantization.autotune.workflows import benchmark_onnx_model

    logs_dir = context.output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = context.output_dir / "calibrated_baseline.onnx"
    candidate_path = context.output_dir / "calibrated_candidate.onnx"
    baseline_model = copy.deepcopy(context.baseline_model)
    candidate_model = copy.deepcopy(candidate_model)
    save_onnx(baseline_model, str(baseline_path), use_external_data_format)
    save_onnx(candidate_model, str(candidate_path), use_external_data_format)

    baseline_latency = benchmark_onnx_model(
        str(baseline_path), str(logs_dir / "calibrated_baseline.log")
    )
    if not math.isfinite(baseline_latency) or baseline_latency <= 0:
        raise RuntimeError(
            "Autotune could not establish a finite positive latency for the "
            "high-precision no-Q/DQ reference"
        )

    candidate_latency = benchmark_onnx_model(
        str(candidate_path), str(logs_dir / "calibrated_candidate.log")
    )
    candidate_is_valid = math.isfinite(candidate_latency) and candidate_latency > 0
    speedup = baseline_latency / candidate_latency if candidate_is_valid else 0.0
    keep_candidate = _has_qdq_site(candidate_model) and speedup >= context.performance_threshold

    selection = "qdq" if keep_candidate else "no_qdq"
    logger.info(
        "Autotune selected %s: baseline=%.3f ms, candidate=%.3f ms, speedup=%.3fx, threshold=%.3fx",
        selection,
        baseline_latency,
        candidate_latency,
        speedup,
        context.performance_threshold,
    )
    if not keep_candidate:
        logger.warning("The saved Autotune artifact is not quantized.")
    return candidate_model if keep_candidate else baseline_model


def quantize(
    onnx_path: str,
    quantize_mode: str = "int8",
    calibration_data: CalibrationDataType = None,
    calibration_method: str | None = None,
    calibration_cache_path: str | None = None,
    calibration_data_reader: CalibrationDataReader | None = None,
    calibration_shapes: str | None = None,
    calibration_eps: list[str] = ["cpu", "cuda:0", "trt"],
    override_shapes: str | None = None,
    op_types_to_quantize: list[str] | None = None,
    op_types_to_exclude: list[str] | None = None,
    op_types_to_exclude_fp16: list[str] | None = None,
    nodes_to_quantize: list[str] | None = None,
    nodes_to_exclude: list[str] | None = None,
    use_external_data_format: bool = False,
    keep_intermediate_files: bool = False,
    output_path: str | None = None,
    log_level: str = "INFO",
    log_file: str | None = None,
    trt_plugins: list[str] | None = None,
    trt_plugins_precision: list[str] | None = None,
    high_precision_dtype: str = "fp16",
    mha_accumulation_dtype: str = "fp16",
    disable_mha_qdq: bool = False,
    dq_only: bool = False,
    block_size: int | None = None,
    use_zero_point: bool = False,
    passes: list[str] = ["concat_elimination"],
    simplify: bool = False,
    calibrate_per_node: bool = False,
    input_shapes_profile: Sequence[dict[str, str]] | None = None,
    model_id: str | None = None,
    trust_remote_code: bool = False,
    direct_io_types: bool = False,
    opset: int | None = None,
    target_dla: bool = False,
    autotune: bool = False,
    autotune_output_dir: str | None = None,
    autotune_num_schemes_per_region: int = 50,
    autotune_pattern_cache_file: str | None = None,
    autotune_state_file: str | None = None,
    autotune_qdq_baseline: str | None = None,
    autotune_node_filter_list: list[str] | None = None,
    autotune_verbose: bool = False,
    autotune_use_trtexec: bool = False,
    autotune_timing_cache: str | None = None,
    autotune_warmup_runs: int = 50,
    autotune_timing_runs: int = 100,
    autotune_trtexec_args: str | None = None,
    autotune_remote_model_path: str | None = None,
    trt_rtx_backend: str = "legacy",
    trt_runtime: str = "general",
    **kwargs: Any,
) -> None:
    """Quantizes the provided ONNX model.

    Args:
        onnx_path:
            Path to the input ONNX model.
        quantize_mode:
            Quantization mode. One of 'int8' (default), 'int4' and 'fp8'.
        calibration_data:
            Calibration data, either a numpy array or list/dict of numpy arrays.
        calibration_method:
            Calibration method choices. Options are int8/fp8: {'entropy' (default), 'max'}
            and int4: {'awq_clip' (default), 'awq_lite', 'awq_full', 'rtn_dq'}.
        calibration_cache_path:
            Path to pre-calculated activation tensor ranges, also known as calibration cache.
        calibration_data_reader:
            Instance of a CalibrationDataReader object to provide calibration data.
        calibration_shapes:
            Input shapes used for calibration process.
            It should be provided as a string representing the shape of each input tensors for one calibration step.
            Example input shapes spec: input0:1x3x256x256,input1:1x3x128x128
        calibration_eps:
            Priority order for the execution providers (EP) to calibrate the model.
            Any subset of ['NvTensorRtRtx', 'trt', 'cuda:x', 'dml:x', 'cpu'], where 'x' is the device id.
            For TensorRT-RTX, pass 'NvTensorRtRtx' for either backend; select the backend with trt_rtx_backend.

            .. note::
                If a custom op is detected in the model, 'trt' will automatically be added to the EP list.
        trt_rtx_backend:
            TensorRT-RTX implementation used when calibration_eps contains 'NvTensorRtRtx'.
            Either 'legacy' (default) or 'abi'. The legacy backend uses TensorRT-RTX
            libraries on PATH; the ABI backend uses the standalone EP plugin.
        override_shapes:
            Override model input shapes with static shapes.
        op_types_to_quantize:
            List of op types to quantize. If None (default), all supported operators are quantized.
            This flag does not support regular expression.
        op_types_to_exclude:
            List of op types to exclude from quantization. This flag does not support regular expression.
        op_types_to_exclude_fp16:
            List of op types to exclude from FP16 conversion.
            This is only relevant if '--high_precision_dtype != fp32'.
        nodes_to_quantize:
            List of node names to quantize. If None (default), all supported nodes are quantized.
            This flag supports regular expression.
        nodes_to_exclude:
            List of node names to exclude from quantization. This flag supports regular expression.
        use_external_data_format:
            If True, separate data path will be used to store the weights of the quantized model.
        keep_intermediate_files:
            If True, keep all intermediate files generated during the ONNX model's conversion/calibration.
        output_path:
            Output filename to save the quantized ONNX model.
            If None, save in the same directory as the original ONNX model with .quant suffix.
        log_level:
            Log level. One of 'DEBUG', 'INFO', 'WARNING', 'ERROR'.
        log_file:
            Path to the log file for the quantization process.
        trt_plugins:
            A space-separated list with the custom TensorRT plugin library paths in .so format (compiled shared
            library). If this is not None or the model has custom ops, TensorrtExecutionProvider becomes the first
            choice as calibration execution provider, meaning that the TensorRT is a requirement.
        trt_plugins_precision:
            A space-separated list indicating the precision for each custom op.
            Each item should have the format <op_type>:<precision>, where precision can be fp32 (default) or fp16.
            For example: op_type_1:fp16 op_type_2:fp32.
        high_precision_dtype:
            High precision data type of the output model. If high_precision_dtype is 'fp16' or 'bf16'
            and the input model is of dtype fp32, model's weight and activation will be converted to
            'fp16' or 'bf16'.
        mha_accumulation_dtype:
            MHA accumulation dtype. One of ['fp32', 'fp16']. 'fp16' by default. If quantize_mode == 'fp8' and
            mha_accumulation_dtype == 'fp32', Cast nodes will be added to MHA's bmm1 and bmm2's input
            and output tensors.
        disable_mha_qdq:
            Don't add Q/DQ layers to MatMuls in MHA pattern.
        dq_only:
            If True, only add DQ nodes to the model. If False (default), add Q/DQ nodes to the model.
        block_size:
            Block size parameter for int4 quantization.
        use_zero_point:
            Use zero-point based quantization, if True.
        passes:
            List of optimization passes name, if set, appropriate pre/post-processing passes will be invoked.
        simplify:
            Simplify the given model before quantization.
        calibrate_per_node:
            Calibrate the model node by node instead of calibrating the entire model. This allows calibration with
            a lower system memory with the cost of longer calibration time.
        input_shapes_profile:
            This is a sequence of shapes-profile for each EP in calibration_eps. Some EPs like NvTensorRtRtx use these
            shapes profile for optimized engine generation for those input shapes. Length of this parameters should
            equal length of calibration_eps (i.e. one profile data per EP in calibration_eps, in that order).
            A shapes-profile comprises of "min", "max", and "opt" values for the shapes of model inputs
            (esp. dynamic shapes). Consider following example snippets for shape-profile data-format of some EPs.

                input_shape_profile_for_NvTensorRtrRtx_EP = {
                    "nv_profile_min_shapes":  "input1:dim1xdim2...,input2:dim1xdim2...,...",

                    "nv_profile_max_shapes":  "input1:dim1xdim2...,input2:dim1xdim2...,...",

                    "nv_profile_opt_shapes":  "input1:dim1xdim2...,input2:dim1xdim2...,...",

                }

                input_shape_profile_for_TensorRT_EP = {
                    "trt_profile_min_shapes":  "input1:dim1xdim2...,input2:dim1xdim2...,...",

                    "trt_profile_max_shapes":  "input1:dim1xdim2...,input2:dim1xdim2...,...",

                    "trt_profile_opt_shapes":  "input1:dim1xdim2...,input2:dim1xdim2...,...",

                }

            For EPs that don't require such shapes profile (e.g. CPU EP, CUDA EP, DML EP), empty profile {} can be used.
            For example, if calibration_eps are ["NvTensorRtRtx", "cpu"], then input_shapes_profile can be set to:

            - [input_shapes_profile_for_NvTensorRtRtx_EP, {}]

            If None of the calibration_eps require any such shapes profile for model inputs, then nothing needs to be
            set for this "input_shapes_profile" parameter.
            Default value is None.
        model_id:
            Hugging Face model ID, local config directory, or local ``config.json`` path used to infer input shape
            profiles when ``input_shapes_profile`` is not provided.
        trust_remote_code:
            Whether to allow custom code to be loaded when resolving ``model_id`` with Hugging Face transformers.
            Defaults to False.
        direct_io_types:
            If True, modify the I/O types in the quantized ONNX model to be lower precision whenever possible.
            If False, keep the I/O types in the quantized ONNX model the same as in the given ONNX model.
        opset:
            Target ONNX opset version for the quantized model. If None, uses required minimum opset
            (19 for int8/fp8, 21 for int4, 23 for nvfp4). If the specified opset is lower than the required minimum,
            a warning will be issued and the opset will be upgraded to the required minimum.
        trt_runtime:
            The TensorRT runtime the quantized model is deployed with: ``"general"`` (default),
            ``"safety"`` or ``"dla"``.

            - ``"safety"``: INT8 only. Rewrites Convs with a stride above the Safety scope limit
              of 8 and kernel equal to stride (e.g. ViT patch embeddings) into an exact MatMul, and
              keeps the residual stream of transformer blocks in high precision. Build the engine with
              ``trtexec --safe --stronglyTyped``.
            - ``"dla"``: expand INT8 Q/DQ coverage for DLA and preserve scalar operator constants.
              TensorRT 10.7 and earlier require the separate Q/DQ Translator workflow.
              DLA deployment is unsupported after 10.7 through 11.3. TensorRT 11.4+ supports
              direct Q/DQ deployment with strongly typed DLA support enabled.
              Requires a compatible DLA platform and package. Only affects INT8 quantization and
              may reduce accuracy.
        target_dla:
            Deprecated alias for ``trt_runtime="dla"``.
        autotune:
            If True, detect optimal Q/DQ node placements according to the TensorRT version and platform available.
            If False, use the default pattern-based quantization approach.
        autotune_output_dir:
            Output directory for autotune results (state file, logs). Default: temp directory.
        autotune_num_schemes_per_region:
            Number of Q/DQ schemes to test per region.
        autotune_pattern_cache_file:
            Path to pattern cache YAML for warm-start.
        autotune_qdq_baseline:
            Path to a pre-quantized ONNX model to import Q/DQ patterns as warm-start.
        autotune_state_file:
            State file path for crash recovery and resume capability (default: <output_dir>/autotuner_state.yaml).
        autotune_node_filter_list:
            Path to a file containing wildcard patterns to filter ONNX nodes (one pattern per line). Regions without
            any matching nodes are skipped during autotuning.
        autotune_verbose:
            Enable verbose logging in the autotuner.
        autotune_use_trtexec:
            Use trtexec for benchmarking instead of the TensorRT Python API.
        autotune_timing_cache:
            TensorRT timing cache file for faster engine builds.
        autotune_warmup_runs:
            Number of warmup runs before timing.
        autotune_timing_runs:
            Number of timed runs for latency measurement.
        autotune_trtexec_args:
            Additional trtexec arguments as a single quoted string.
            Example: --autotune_trtexec_args '--fp16 --workspace=4096'
        autotune_remote_model_path:
            Path for the engine on the remote device. By default, a unique filename is created
            in the remote user's working directory. A custom path is overwritten and removed after
            each benchmark; concurrent runs must use distinct paths.
        kwargs:
            Additional keyword arguments for int4 quantization, including:

            - awqlite_alpha_step (float): Alpha step for lite, range [0, 1].
            - awqlite_reuse_activations (bool): Default False. Share captured activations
              across adjacent same-input weights in per-node AWQ Lite/Full when
              enable_fast_path_using_high_sysram=False. Stochastic graphs share samples.
            - awqclip_alpha_step (float): Min alpha step for clip, range [awqclip_alpha_step, 1].
            - awqclip_alpha_min (float): Alpha step to find best alpha for clip.
            - awqclip_bsz_col (int): Batch size for processing the column dimension in clip.

    Returns:
        None, writes the quantized onnx model in the supplied output_path
        or writes to the same directory with filename like "<model_name>.quant.onnx".
    """
    if not isinstance(target_dla, bool):
        raise ValueError("target_dla must be a boolean; use trt_runtime='dla' to target DLA")
    if trt_runtime not in TRT_RUNTIMES:
        raise ValueError(f"trt_runtime must be one of {TRT_RUNTIMES}, got {trt_runtime!r}")
    if target_dla:
        if trt_runtime == "safety":
            raise ValueError("target_dla=True conflicts with trt_runtime='safety'")
        warnings.warn(
            "target_dla is deprecated; use trt_runtime='dla' (CLI: --trt_runtime dla) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        trt_runtime = "dla"
    target_dla = trt_runtime == "dla"
    if trt_runtime == "safety" and quantize_mode != "int8":
        raise ValueError(
            f"trt_runtime='safety' supports only int8 quantization, got {quantize_mode!r}"
        )
    if trt_runtime == "safety" and autotune:
        raise ValueError("Autotune does not support trt_runtime='safety'")

    if trt_rtx_backend not in ("legacy", "abi"):
        raise ValueError(f"trt_rtx_backend must be 'legacy' or 'abi', got {trt_rtx_backend!r}")
    if trt_plugins and "NvTensorRtRtx" in calibration_eps:
        raise ValueError(
            "TensorRT plugin paths are not supported with the TensorRT-RTX backend. "
            "Remove --trt_plugins or select the classic TensorRT EP."
        )

    if autotune and autotune_verbose:
        log_level = "DEBUG"
    configure_logging(log_level.upper(), log_file)
    logger.info(f"Starting quantization process for model: {onnx_path}")
    logger.info(f"Quantization mode: {quantize_mode}")

    if calibrate_per_node and quantize_mode not in ["int8", "fp8"]:
        raise ValueError(
            "Per node calibration is only supported for int8 and fp8 quantization modes"
        )

    # quantize_static creates a shape-inferred copy at the input model's directory
    # Needs to check if we have write permission to this directory
    assert onnx_path.endswith((".onnx", ".pb"))
    if not os.access(os.path.dirname(os.path.abspath(onnx_path)), os.W_OK):
        old_dir = os.path.dirname(os.path.abspath(onnx_path))
        tmp_dir = tempfile.mkdtemp()
        logger.info(f"Directory {old_dir} is not writable, store intermediate files in {tmp_dir}")
        onnx_path = os.path.join(tmp_dir, os.path.basename(onnx_path))

        # We assume that the model directory contains only model related weights and protobuf file
        # Anything extra in the model directory will be copied unnecessarily
        for file in os.listdir(old_dir):
            old_file_path = os.path.join(old_dir, file)
            new_file_path = os.path.join(tmp_dir, file)
            if os.path.isfile(old_file_path):
                shutil.copy(old_file_path, new_file_path)

    model_name = os.path.splitext(os.path.basename(onnx_path))[0]
    if not output_path:
        output_dir = os.path.dirname(onnx_path)
        output_path = os.path.join(output_dir, f"{model_name}.quant.onnx")
        logger.info(f"No output path specified, save quantized model to {output_path}")
    else:
        if os.path.isabs(output_path):
            output_dir = os.path.dirname(output_path)
        else:
            output_dir = os.path.dirname(os.path.join(os.getcwd(), output_path))
        assert os.path.exists(output_dir), f'output directory "{output_dir}" does not exist'

    # Per-run, so same-stem runs never clobber each other's intermediates; in output_dir, so large
    # external-data intermediates stay on the output's filesystem.
    intermediate_dir = tempfile.mkdtemp(prefix=f"{model_name}_intermediates_", dir=output_dir)

    # We need to preprocess the model with naming, weight duplication etc.
    enable_shared_constants_duplication = kwargs.get("enable_shared_constants_duplication", True)
    allow_cpu_fallback = (
        any("cpu" in ep for ep in calibration_eps)
        and trt_plugins is None
        and not trt_plugins_precision
        and not autotune
    )
    (
        onnx_path,
        onnx_model,
        intermediate_generated_files,
        has_custom_op,
        has_dds_op,
        use_external_data_format,
        custom_ops_to_cast_fp32,
        custom_ops_to_quantize,
        trt_unavailable,
    ) = _preprocess_onnx(
        onnx_path,
        use_external_data_format,
        intermediate_dir,
        enable_shared_constants_duplication,
        trt_plugins,
        trt_plugins_precision,
        override_shapes,  # type: ignore[arg-type]
        simplify,
        quantize_mode,
        opset,
        allow_cpu_fallback=allow_cpu_fallback,
    )
    if autotune and _has_qdq_site(onnx_model):
        raise ValueError("Autotune requires an unquantized source model without Q/DQ nodes")

    rewritten_convs: list[str] = []
    if trt_runtime == "safety":
        try:
            onnx_model, rewritten_convs = rewrite_strided_convs(onnx_model, SAFETY_MAX_CONV_STRIDE)
            if rewritten_convs and calibration_cache_path:
                raise ValueError(
                    f"trt_runtime='safety' rewrote Conv(s) {rewritten_convs} into MatMul, whose "
                    "inputs the calibration cache of the source model does not cover. Calibrate "
                    "with calibration_data instead of calibration_cache_path."
                )
        except ValueError:
            if not keep_intermediate_files:
                _remove_intermediates(
                    intermediate_dir, intermediate_generated_files, use_external_data_format
                )
            raise
    if rewritten_convs:
        onnx_path = os.path.join(intermediate_dir, f"{model_name}_safety.onnx")
        save_onnx(onnx_model, onnx_path, use_external_data_format)
        intermediate_generated_files.append(onnx_path)
        # The rewritten patch embeddings are MatMuls now; keep excluding them like Convs.
        if op_types_to_exclude and "Conv" in op_types_to_exclude:
            nodes_to_exclude = [
                *(nodes_to_exclude or []),
                *(f"^{re.escape(n)}$" for n in rewritten_convs),
            ]

    original_calibration_eps = list(calibration_eps)
    if trt_unavailable:
        calibration_eps = [ep for ep in calibration_eps if "cpu" in ep]
    else:
        trt_plugins = update_trt_ep_support(calibration_eps, has_dds_op, has_custom_op, trt_plugins)  # type: ignore[arg-type]

    if input_shapes_profile is not None:
        input_shapes_profile = _realign_input_shapes_profile(
            input_shapes_profile, original_calibration_eps, calibration_eps
        )
    elif model_id:
        input_shapes_profile = create_input_shapes_profile(
            model_id, calibration_eps, trust_remote_code=trust_remote_code
        )

    if calibration_data_reader is None:
        if calibration_data is None:
            calibration_data_reader = RandomDataProvider(onnx_path, calibration_shapes)
        else:
            calibration_data_reader = CalibrationDataProvider(
                onnx_path, calibration_data, calibration_shapes
            )

    nodes_to_quantize = nodes_to_quantize or []
    nodes_to_exclude = nodes_to_exclude or []

    # Check op types spelling in 'op_types_to_exclude' and '_to_quantize'
    validate_op_types_spelling(onnx_path, op_types_to_quantize, op_types_to_exclude)

    # (1) If disable_mha_qdq is set, don't add Q/DQ layers to MatMuls in MHA pattern.
    # (2) else when quantize_mode == "int8", if seq_len > 512, don't add Q/DQ layers to
    # MatMuls in MHA pattern.
    # (3) else when quantize_mode == "fp8", if head_size > 256 or head_size <= 8
    # or mha doesn't meet fp8 fMHA v2 pattern, don't add Q/DQ layers to MatMuls in MHA pattern.
    if not (target_dla and quantize_mode == "int8"):
        nodes_to_exclude = find_nodes_from_mha_to_exclude(
            onnx_path,
            use_external_data_format,
            nodes_to_exclude,
            disable_mha_qdq,
            quantize_mode,
            intermediate_generated_files,
            calibration_data_reader,
            calibration_eps,
            input_shapes_profile,
            trt_rtx_backend,
        )

    if calibrate_per_node and not calibration_shapes:
        calibration_shapes = get_input_shapes(onnx_path)

    autotune_context = None
    if quantize_mode in ["fp8", "int8"]:
        if autotune:
            autotune_context = _find_nodes_to_quantize_autotune(
                onnx_model,
                quantize_mode,
                trt_plugins,
                high_precision_dtype,
                direct_io_types=direct_io_types,
                op_types_to_exclude_fp16=op_types_to_exclude_fp16,
                custom_ops_to_cast_fp32=custom_ops_to_cast_fp32,
                opset=opset,
                mha_accumulation_dtype=mha_accumulation_dtype,
                output_dir=autotune_output_dir,
                num_schemes_per_region=autotune_num_schemes_per_region,
                pattern_cache_file=autotune_pattern_cache_file,
                state_file=autotune_state_file,
                qdq_baseline_model=autotune_qdq_baseline,
                node_filter_list=autotune_node_filter_list,
                verbose=autotune_verbose,
                use_trtexec=autotune_use_trtexec,
                timing_cache_file=autotune_timing_cache,
                warmup_runs=autotune_warmup_runs,
                timing_runs=autotune_timing_runs,
                trtexec_args=autotune_trtexec_args,
                remote_model_path=autotune_remote_model_path,
                # Per-node calibration ranges every tensor on its own and ignores the
                # concat_elimination groups, so no Concat shares a scale in the final model then.
                concat_elimination=bool(passes)
                and "concat_elimination" in passes
                and not calibrate_per_node,
                nodes_to_quantize=nodes_to_quantize,
                nodes_to_exclude=nodes_to_exclude,
                op_types_to_exclude=op_types_to_exclude,
            )
            (
                nodes_to_quantize_autotune,
                op_types_to_quantize_autotune,
                no_quantize_inputs,
                op_types_needing_output_quant,
            ) = autotune_context.ort_config
            op_types_to_quantize = op_types_to_quantize or op_types_to_quantize_autotune
            nodes_to_quantize = nodes_to_quantize or nodes_to_quantize_autotune
            kwargs["no_quantize_inputs"] = no_quantize_inputs
            kwargs["op_types_needing_output_quant"] = op_types_needing_output_quant

        kwargs["target_dla"] = target_dla
        kwargs["trt_runtime"] = trt_runtime
        quantize_func = quantize_int8 if quantize_mode == "int8" else quantize_fp8
        onnx_model = _run_with_autotune_cleanup(
            autotune_context,
            quantize_func,
            onnx_path=onnx_path,
            calibration_method=calibration_method or "entropy",
            calibration_data_reader=calibration_data_reader,
            calibration_cache_path=calibration_cache_path,
            calibration_shapes=calibration_shapes,
            calibration_eps=calibration_eps,
            op_types_to_quantize=op_types_to_quantize,
            op_types_to_exclude=op_types_to_exclude,
            op_types_to_exclude_fp16=op_types_to_exclude_fp16,
            custom_ops_to_cast_fp32=custom_ops_to_cast_fp32,
            nodes_to_quantize=nodes_to_quantize,
            nodes_to_exclude=nodes_to_exclude,
            use_external_data_format=use_external_data_format,
            intermediate_generated_files=intermediate_generated_files,
            trt_extra_plugin_lib_paths=trt_plugins,
            high_precision_dtype=high_precision_dtype,
            mha_accumulation_dtype=mha_accumulation_dtype,
            passes=passes,
            log_level=log_level,
            calibrate_per_node=calibrate_per_node,
            custom_ops_to_quantize=list(custom_ops_to_quantize.keys()),
            direct_io_types=direct_io_types,
            opset=opset,
            autotune=autotune,
            input_shapes_profile=input_shapes_profile,
            trt_rtx_backend=trt_rtx_backend,
            **kwargs,
        )

    elif "int4" in quantize_mode:
        onnx_model = quantize_int4(
            onnx_path=onnx_path,
            calibration_method=calibration_method or "awq_clip",
            calibration_data_reader=calibration_data_reader,
            calibration_eps=calibration_eps,
            use_external_data_format=use_external_data_format,
            block_size=block_size,
            nodes_to_exclude=nodes_to_exclude,
            use_zero_point=use_zero_point,
            log_level=log_level,
            input_shapes_profile=input_shapes_profile,
            trt_rtx_backend=trt_rtx_backend,
            **kwargs,
        )
    else:
        raise RuntimeError(f"Invalid quantization mode choice: {quantize_mode}")

    if onnx_model:
        if quantize_mode in ["int8", "fp8"]:
            if dq_only:
                onnx_model = _run_with_autotune_cleanup(autotune_context, qdq_to_dq, onnx_model)
            if custom_ops_to_quantize:
                onnx_model = _run_with_autotune_cleanup(
                    autotune_context,
                    remove_input_dq_and_output_q,
                    onnx_model,
                    quantizable_custom_ops=custom_ops_to_quantize,
                )
            if direct_io_types:
                onnx_model = _run_with_autotune_cleanup(
                    autotune_context, remove_graph_input_q, onnx_model
                )
            if autotune_context is not None:
                onnx_model = _run_with_autotune_cleanup(
                    autotune_context,
                    _apply_autotune_final_guard,
                    onnx_model,
                    autotune_context,
                    use_external_data_format=use_external_data_format,
                )
        else:
            remove_redundant_cast_nodes(onnx_model.graph)

        graph = _run_with_autotune_cleanup(autotune_context, gs.import_onnx, onnx_model)
        _run_with_autotune_cleanup(autotune_context, print_stat, graph)
        _run_with_autotune_cleanup(
            autotune_context, save_onnx, onnx_model, output_path, use_external_data_format
        )
        if autotune_context is not None and not _has_qdq_site(onnx_model):
            logger.info(f"Autotune high-precision ONNX model is saved as {output_path}")
        else:
            logger.info(f"Quantized onnx model is saved as {output_path}")

    if autotune_context is not None:
        autotune_context.cleanup()

    # Check if intermediate files should be deleted
    if not keep_intermediate_files:
        logger.info("Cleaning up intermediate files")
        _remove_intermediates(
            intermediate_dir, intermediate_generated_files, use_external_data_format
        )
    else:
        logger.info(f"Intermediate files are kept in {intermediate_dir}")

    # Check if the quantized model is valid
    try:
        logger.info("Validating quantized model")
        onnx.checker.check_model(output_path)
    except C.ValidationError as e:
        logger.warning("ONNX model checker failed, check your deployment status")
        logger.warning(e)

    logger.info("Quantization process completed")
