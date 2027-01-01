# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Deploy published image checkpoints without importing their engines during collection."""

import copy
import fnmatch
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from .deploy_config import (
        IMAGE_PIPELINE_CLASSES,
        RESERVED_ENGINE_FIELDS,
        VIDEO_PIPELINE_CLASSES,
        VISUAL_QUANT_ALGOS,
        engine_version_meets_minimum,
    )
else:
    from deploy_config import (
        IMAGE_PIPELINE_CLASSES,
        RESERVED_ENGINE_FIELDS,
        VIDEO_PIPELINE_CLASSES,
        VISUAL_QUANT_ALGOS,
        engine_version_meets_minimum,
    )

__all__ = ["ImageModelDeployer"]

_GPU_SKIP_EXIT_CODE = 77
_IMAGE_RESERVED_ENGINE_FIELDS = RESERVED_ENGINE_FIELDS | {
    "revision",
    "transformer_weights_path",
    "component_paths",
    "component_weights_paths",
    "server_args",
}


class _UnavailableGPUError(Exception):
    """The visible allocation cannot run this image recipe."""


class ImageModelDeployer:
    """Run a pinned image-generation checkpoint in an isolated engine process."""

    def __init__(
        self,
        model_id,
        backend,
        revision,
        pipeline_class,
        engine_version,
        tensor_parallel_size=1,
        mini_sm=100,
        sm_versions=None,
        engine_kwargs=None,
        sampling_kwargs=None,
        chat_kwargs=None,
        input_config=None,
        task="image-generation",
        quant_algo="NVFP4",
    ):
        if task == "image-generation":
            if backend not in {"trtllm", "sglang"}:
                raise ValueError(
                    "Image deployment requires the TRT-LLM or SGLang image-generation task"
                )
            allowed_pipelines = IMAGE_PIPELINE_CLASSES
        elif task == "video-generation":
            if backend != "trtllm":
                raise ValueError("Video deployment requires the TRT-LLM video-generation task")
            allowed_pipelines = VIDEO_PIPELINE_CLASSES
        else:
            raise ValueError(f"Unsupported visual deployment task: {task}")
        if pipeline_class not in allowed_pipelines:
            raise ValueError(f"Unsupported {task} pipeline: {pipeline_class}")
        if quant_algo not in VISUAL_QUANT_ALGOS:
            raise ValueError(f"Unsupported {task} quant_algo: {quant_algo}")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Visual deployment requires a complete pinned Hugging Face revision")
        if chat_kwargs:
            raise ValueError("Visual deployment does not accept chat_kwargs")
        if not input_config or set(input_config) != {"prompt"}:
            raise ValueError("Visual deployment input_config must contain only a text prompt")
        if not isinstance(input_config["prompt"], str) or not input_config["prompt"].strip():
            raise ValueError("Visual deployment requires a nonempty text prompt")
        options = copy.deepcopy(engine_kwargs or {})
        if {"quant_config", "quantization", "component_quantizations"} & options.keys():
            raise ValueError("Load quantization metadata from the published checkpoint")
        if _IMAGE_RESERVED_ENGINE_FIELDS & options.keys():
            raise ValueError("Set the published model and revision on the deployment case")
        if backend == "trtllm":
            parallel = options.setdefault("parallel_config", {})
            if "tp_size" in parallel and parallel["tp_size"] != tensor_parallel_size:
                raise ValueError("parallel_config.tp_size conflicts with tensor_parallel_size")
            parallel["tp_size"] = tensor_parallel_size
        else:
            if options.get("backend", "sglang") != "sglang":
                raise ValueError("SGLang image deployment requires its native diffusion backend")
            if options.setdefault("tp_size", tensor_parallel_size) != tensor_parallel_size:
                raise ValueError("tp_size conflicts with tensor_parallel_size")
            num_gpus = options.setdefault("num_gpus", tensor_parallel_size)
            if type(num_gpus) is not int or num_gpus < 1 or num_gpus % tensor_parallel_size:
                raise ValueError("num_gpus must be a positive multiple of tensor_parallel_size")
        sampling = copy.deepcopy(sampling_kwargs or {})
        count_key = "num_images_per_prompt" if backend == "trtllm" else "num_outputs_per_prompt"
        if sampling.get(count_key) != 1:
            raise ValueError(f"{task} deployment requires {count_key}: 1")
        for dimension in ("width", "height"):
            if type(sampling.get(dimension)) is not int or sampling[dimension] < 1:
                raise ValueError(f"{task} deployment requires a positive integer {dimension}")
        if task == "video-generation":
            if type(sampling.get("num_frames")) is not int or sampling["num_frames"] < 1:
                raise ValueError(
                    "video-generation deployment requires a positive integer num_frames"
                )
            frame_rate = sampling.get("frame_rate")
            if type(frame_rate) not in (int, float) or frame_rate <= 0:
                raise ValueError("video-generation deployment requires a positive frame_rate")
        self.model_id = model_id
        self.backend = backend
        self.config = {
            "model_id": model_id,
            "backend": backend,
            "task": task,
            "revision": revision,
            "pipeline_class": pipeline_class,
            "quant_algo": quant_algo,
            "engine_version": engine_version,
            "tensor_parallel_size": tensor_parallel_size,
            "mini_sm": mini_sm,
            "sm_versions": sm_versions,
            "engine_kwargs": options,
            "sampling_kwargs": sampling,
            "input_config": copy.deepcopy(input_config),
        }

    def run(self, output_dir):
        """Generate and validate an RGB image, retaining configuration, logs, and evidence."""
        # Pytest and the shared runner are needed only in the parent process.
        import pytest

        from .examples.run_command import _run_capturing

        directory = Path(output_dir).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        config_path = directory / "deployment-config.json"
        _write_json(
            config_path,
            {
                key: self.config[key]
                for key in (
                    "model_id",
                    "revision",
                    "backend",
                    "pipeline_class",
                    "quant_algo",
                    "engine_version",
                    "tensor_parallel_size",
                    "mini_sm",
                    "sm_versions",
                    "task",
                )
            },
        )
        evidence_path = directory / "deployment-result.json"
        _record_result(evidence_path, {"stage": "starting", "passed": False})
        print(f"Image deployment artifacts: {directory}", flush=True)
        try:
            assert os.name == "posix", "Image deployment requires Linux"
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json") as payload:
                json.dump(self.config, payload)
                payload.flush()
                command = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    payload.name,
                    str(directory),
                ]
                returncode, output = _run_capturing(command, Path.cwd(), os.environ.copy())
            if returncode == _GPU_SKIP_EXIT_CODE:
                evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
                if evidence.get("stage") == "skipped":
                    pytest.skip(evidence["reason"])
            if returncode:
                raise subprocess.CalledProcessError(returncode, command, output=output)
        except (subprocess.SubprocessError, OSError) as error:
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
            evidence.update(passed=False, subprocess_error=str(error))
            _record_result(evidence_path, evidence)
            print(f"Image deployment failed: {json.dumps(evidence)}", flush=True)
            raise
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        assert evidence.get("passed") is True, f"Image deployment did not pass: {evidence}"


def _record_request(directory, sampling):
    fields = (
        "width",
        "height",
        "num_frames",
        "frame_rate",
        "num_inference_steps",
        "guidance_scale",
        "seed",
        "num_images_per_prompt",
        "num_outputs_per_prompt",
    )
    public = {name: sampling[name] for name in fields if type(sampling.get(name)) in (int, float)}
    _write_json(directory / "deployment-request.json", public)


def _record_result(path, evidence):
    _write_json(path, evidence)
    mode = "w" if evidence["stage"] == "starting" else "a"
    with path.with_name("deployment.log").open(mode, encoding="utf-8") as log:
        print(json.dumps(evidence), file=log)


def _write_json(path, value):
    # A killed worker must leave its last complete evidence available to the parent.
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def _active_weight_files(component):
    """Return the weight index's tensor->file map, or (None, files) for a single file."""
    for name in ("diffusion_pytorch_model.safetensors", "model.safetensors"):
        index = component / f"{name}.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            return weight_map, {component / filename for filename in weight_map.values()}
        if (component / name).is_file():
            return None, {component / name}
    raise FileNotFoundError(f"No safetensors weights or weight index in {component}")


# Static per-block NVFP4 and static per-tensor FP8 scale layouts.
_SCALE_DTYPES_BY_ALGO = {
    "NVFP4": {"weight_scale": "F8_E4M3", "weight_scale_2": "F32", "input_scale": "F32"},
    "FP8": {"weight_scale": "F32", "input_scale": "F32"},
}
_WEIGHT_DTYPE_BY_ALGO = {"NVFP4": "U8", "FP8": "F8_E4M3"}


def _valid_static_scale(scale, suffix, weight_shape, quant_algo):
    if quant_algo == "NVFP4" and suffix == "weight_scale":
        rows, packed_columns = weight_shape
        # One scale covers 16 FP4 values, stored in eight packed bytes.
        blocks, remainder = divmod(packed_columns, 8)
        if remainder or scale.shape != (rows, blocks) or not scale.numel():
            return False
    elif scale.numel() != 1:
        return False

    # CPU reductions need FP32 for FP8 inputs. Bound the conversion to 4 MiB at a time.
    for chunk in scale.reshape(-1).split(1024 * 1024):
        minimum, maximum = chunk.float().aminmax()
        if not (minimum.item() > 0 and math.isfinite(maximum.item())):
            return False
    return True


def _transformer_components(snapshot):
    components = ["transformer"]
    has_second = (snapshot / "transformer_2").is_dir()
    model_index_path = snapshot / "model_index.json"
    if not has_second and model_index_path.is_file():
        entry = json.loads(model_index_path.read_text(encoding="utf-8")).get("transformer_2")
        has_second = isinstance(entry, list) and any(item is not None for item in entry)
    if has_second:
        components.append("transformer_2")
    return components


def _check_component_static_scales(component, name, directory, expected_quant_algo, safe_open):
    config = json.loads((component / "config.json").read_text(encoding="utf-8"))
    _write_json(directory / f"{name}-config.json", config)
    quant = config.get("quantization_config", {})
    quant_algo = quant.get("quant_algo")
    assert quant_algo == expected_quant_algo, (
        f"Expected published {expected_quant_algo} metadata in {name}, got {quant}"
    )
    groups = quant.get("config_groups", {})
    assert groups and all(
        group.get("targets") == ["Linear"]
        and group.get("weights", {}).get("dynamic") is False
        and group.get("input_activations", {}).get("dynamic") is False
        for group in groups.values()
    ), f"Published {quant_algo} in {name} must contain static Linear weights and input activations"
    scale_dtypes = _SCALE_DTYPES_BY_ALGO[quant_algo]
    weight_dtype = _WEIGHT_DTYPE_BY_ALGO[quant_algo]
    shards = set(component.glob("*.safetensors"))
    weight_map, active_files = _active_weight_files(component)
    with ExitStack() as files:
        opened = {
            path: files.enter_context(safe_open(str(path), framework="pt", device="cpu"))
            for path in sorted(active_files)
        }
        if weight_map is None:
            (shard,) = opened.values()
            entries = dict.fromkeys(shard.keys(), shard)
        else:
            # The index is authoritative: only the shard it names may supply a tensor, so
            # a duplicated key in another active shard cannot shadow the indexed copy.
            names = {path: set(shard.keys()) for path, shard in opened.items()}
            entries = {}
            for tensor_name, filename in sorted(weight_map.items()):
                assert tensor_name in names[component / filename], (
                    f"Weight index maps {tensor_name} to a shard that lacks it"
                )
                entries[tensor_name] = opened[component / filename]
        packed = sorted(
            tensor_name.removesuffix(".weight")
            for tensor_name, shard in entries.items()
            if tensor_name.endswith(".weight")
            and shard.get_slice(tensor_name).get_dtype() == weight_dtype
            and len(shard.get_slice(tensor_name).get_shape()) == 2
            and not any(
                fnmatch.fnmatchcase(tensor_name.removesuffix(".weight"), pattern)
                for pattern in quant.get("ignore", [])
            )
        )
        missing = {suffix: [] for suffix in scale_dtypes}
        invalid = []
        for prefix in packed:
            weight = f"{prefix}.weight"
            shape = entries[weight].get_slice(weight).get_shape()
            for suffix in missing:
                key = f"{prefix}.{suffix}"
                if key not in entries:
                    missing[suffix].append(prefix)
                    continue
                scale_slice = entries[key].get_slice(key)
                if scale_slice.get_dtype() != scale_dtypes[suffix] or not _valid_static_scale(
                    entries[key].get_tensor(key), suffix, shape, quant_algo
                ):
                    invalid.append(key)
    return {
        "packed_modules": packed,
        "missing_scales": missing,
        "invalid_scales": invalid,
        "unreferenced_shards": sorted(path.name for path in shards - active_files),
    }


def _check_static_nvfp4(snapshot, directory, expected_quant_algo="NVFP4"):
    """Check static NVFP4 or FP8 weight metadata and scale values in the active checkpoint files."""
    # Only the visual worker needs safetensors.
    from safetensors import safe_open

    assert expected_quant_algo in _SCALE_DTYPES_BY_ALGO, (
        f"Unsupported expected quantization algorithm: {expected_quant_algo}"
    )
    components = _transformer_components(snapshot)
    results = {
        name: _check_component_static_scales(
            snapshot / name, name, directory, expected_quant_algo, safe_open
        )
        for name in components
    }
    if len(components) == 1:
        evidence = {"quant_algo": expected_quant_algo, **results[components[0]]}
    else:
        evidence = {
            "quant_algo": expected_quant_algo,
            "components": results,
            "packed_modules": [
                f"{name}.{module}"
                for name, item in results.items()
                for module in item["packed_modules"]
            ],
            "missing_scales": {
                suffix: [
                    f"{name}.{module}"
                    for name, item in results.items()
                    for module in item["missing_scales"][suffix]
                ]
                for suffix in _SCALE_DTYPES_BY_ALGO[expected_quant_algo]
            },
            "invalid_scales": [
                f"{name}.{key}" for name, item in results.items() for key in item["invalid_scales"]
            ],
            "unreferenced_shards": [
                f"{name}/{shard}"
                for name, item in results.items()
                for shard in item["unreferenced_shards"]
            ],
        }
    _write_json(directory / "static-activation-scales.json", evidence)
    for name, item in results.items():
        assert item["packed_modules"], (
            f"Published checkpoint {name} contains no static {expected_quant_algo} Linear modules"
        )
        assert not any(item["missing_scales"].values()), (
            f"Published {expected_quant_algo} checkpoint {name} is missing scales: "
            f"{item['missing_scales']}"
        )
        assert not item["invalid_scales"], (
            f"Published {expected_quant_algo} checkpoint {name} has invalid scales: "
            f"{item['invalid_scales']}"
        )


def _generate_sglang(config, snapshot, directory):
    # SGLang is optional and must not be imported in a TRT-LLM image.
    from sglang.multimodal_gen.runtime.entrypoints.diffusion_generator import DiffGenerator

    request = {
        **config["sampling_kwargs"],
        "prompt": config["input_config"]["prompt"],
        "output_path": str(directory),
        "output_file_name": "output.png",
        "save_output": True,
    }
    _record_request(directory, request)
    with DiffGenerator.from_pretrained(
        model_path=str(snapshot), **config["engine_kwargs"]
    ) as engine:
        runtime = {
            name: getattr(engine.server_args, name)
            for name in ("num_gpus", "tp_size", "sp_degree")
            if type(getattr(engine.server_args, name)) is int
        }
        runtime["pipeline_config_class"] = type(engine.server_args.pipeline_config).__name__
        _write_json(directory / "deployment-runtime.json", runtime)
        result = engine.generate(sampling_params_kwargs=request)
        assert result is not None and not isinstance(result, list), (
            "SGLang must return exactly one generated image"
        )
        assert result.output_file_path, "SGLang generated no image file"
        return Path(result.output_file_path), request["width"], request["height"]


def _check_gpu_allocation(cuda, config, required_gpus, gpus):
    visible = cuda.device_count()
    if visible < required_gpus:
        raise _UnavailableGPUError(
            f"Configured image parallelism needs {required_gpus} GPUs, got {visible}"
        )
    for index in range(len(gpus), required_gpus):
        properties = cuda.get_device_properties(index)
        sm = properties.major * 10 + properties.minor
        gpus.append({"name": properties.name, "sm": sm, "memory_bytes": properties.total_memory})
        if sm < config["mini_sm"]:
            raise _UnavailableGPUError(f"GPU {index} requires SM{config['mini_sm']}, got SM{sm}")
        if config["sm_versions"] and sm not in config["sm_versions"]:
            raise _UnavailableGPUError(
                f"GPU {index} SM{sm} is outside configured candidates {config['sm_versions']}"
            )


_AUDIO_VIDEO_PIPELINE_CLASSES = frozenset({"MiniMaxH3ModularPipeline"})


def _validate_video_output(result, params, pipeline_class):
    import torch

    assert result.video is not None, "TRT-LLM generated no video"
    assert result.video.dtype == torch.uint8, (
        f"Expected uint8 video tensor, got {result.video.dtype}"
    )
    expected_shape = (1, params.num_frames, params.height, params.width, 3)
    assert tuple(result.video.shape) == expected_shape, (
        f"Expected video shape {expected_shape}, got {result.video.shape}"
    )
    if pipeline_class in _AUDIO_VIDEO_PIPELINE_CLASSES:
        assert result.audio is not None, f"TRT-LLM {pipeline_class} generated no audio"
    if result.audio is not None:
        assert result.audio.ndim >= 2 and result.audio.numel() > 0, (
            f"Expected nonempty audio tensor, got shape {result.audio.shape}"
        )
        assert torch.isfinite(result.audio).all(), "Generated audio contains non-finite values"


def _deploy(config, directory, evidence):
    # Engine and CUDA imports are confined to the child, keeping collection lightweight.
    import torch

    assert os.name == "posix", "Image deployment requires Linux"
    if not torch.cuda.is_available():
        raise _UnavailableGPUError("Image deployment requires a CUDA GPU")
    evidence["gpus"] = []
    backend = config["backend"]
    options = config["engine_kwargs"]
    required_gpus = options["num_gpus"] if backend == "sglang" else config["tensor_parallel_size"]
    _check_gpu_allocation(torch.cuda, config, required_gpus, evidence["gpus"])
    package = "tensorrt_llm" if backend == "trtllm" else "sglang"
    version = importlib.metadata.version(package)
    evidence["engine_version"] = version
    task = config["task"]
    if task == "video-generation":
        assert engine_version_meets_minimum(
            version, config["engine_version"], allow_unparseable=False
        ), f"Expected {backend}>={config['engine_version']}, got {version}"
    else:
        assert version.split("+")[0] == config["engine_version"], (
            f"Expected {backend} {config['engine_version']}, got {version}"
        )
    if backend == "trtllm":
        # TRT-LLM is optional and must not be imported in a SGLang image.
        from tensorrt_llm import VisualGen, VisualGenArgs

        unknown = options.keys() - VisualGenArgs.model_fields.keys()
        if unknown:
            raise ValueError(f"Unknown VisualGen engine parameters: {sorted(unknown)}")
        runtime_args = VisualGenArgs(**options)
        # VisualGen can allocate additional workers for CFG and Ulysses parallelism.
        _check_gpu_allocation(
            torch.cuda, config, runtime_args.parallel_config.n_workers, evidence["gpus"]
        )

    from huggingface_hub import snapshot_download

    evidence["stage"] = "download"
    _record_result(directory / "deployment-result.json", evidence)
    snapshot = Path(snapshot_download(repo_id=config["model_id"], revision=config["revision"]))
    evidence.update(stage="checkpoint", snapshot=str(snapshot))
    model_index = json.loads((snapshot / "model_index.json").read_text(encoding="utf-8"))
    _write_json(directory / "model_index.json", model_index)
    assert model_index.get("_class_name") == config["pipeline_class"], model_index
    _check_static_nvfp4(snapshot, directory, expected_quant_algo=config["quant_algo"])
    evidence["stage"] = "generation"
    _record_result(directory / "deployment-result.json", evidence)
    if backend == "sglang":
        output_path, width, height = _generate_sglang(config, snapshot, directory)
    else:
        runtime_args.model = str(snapshot)
        _write_json(
            directory / "deployment-runtime.json",
            runtime_args.model_dump(
                mode="json", include={"parallel_config": {"tp_size", "cfg_size", "ulysses_size"}}
            ),
        )
        # No quant_config override: VisualGen loads the checkpoint's static quantization metadata.
        with VisualGen(model=str(snapshot), args=runtime_args) as engine:
            params = engine.default_params
            unknown = config["sampling_kwargs"].keys() - type(params).model_fields.keys()
            if unknown:
                raise ValueError(f"Unknown VisualGen sampling parameters: {sorted(unknown)}")
            validated = type(params).model_validate(config["sampling_kwargs"])
            for name in config["sampling_kwargs"]:
                setattr(params, name, getattr(validated, name))
            _record_request(directory, params.model_dump(mode="json"))
            result = engine.generate(inputs=config["input_config"]["prompt"], params=params)
            assert result.error is None, f"TRT-LLM {task} failed: {result.error}"
            if task == "video-generation":
                _validate_video_output(result, params, config["pipeline_class"])
                from tensorrt_llm.media.encoding import resolve_video_format

                _, video_ext = resolve_video_format("auto")
                output_path = result.save(directory / f"output{video_ext}")
                assert output_path.is_file() and output_path.stat().st_size > 0, (
                    f"{backend} did not produce a nonempty {output_path}"
                )
                evidence.update(
                    stage="passed",
                    passed=True,
                    output=str(output_path),
                    video_shape=list(result.video.shape),
                    audio_shape=list(result.audio.shape) if result.audio is not None else None,
                )
                return
            assert result.image is not None, "TRT-LLM generated no image"
            expected_shape = (1, params.height, params.width, 3)
            assert tuple(result.image.shape) == expected_shape, (
                f"Expected image shape {expected_shape}, got {result.image.shape}"
            )
            output_path = result.save(directory / "output.png")
            width, height = params.width, params.height
    from PIL import Image

    assert output_path.is_file(), f"{backend} did not produce {output_path}"
    with Image.open(output_path) as image:
        image.load()
        assert image.mode == "RGB", f"Expected RGB image, got {image.mode}"
        assert image.size == (width, height), image.size
    evidence.update(stage="passed", passed=True, output=str(output_path))


if __name__ == "__main__":
    config_path = Path(sys.argv[1])
    directory = Path(sys.argv[2])
    config = json.loads(config_path.read_text(encoding="utf-8"))
    evidence = {
        "model_id": config["model_id"],
        "backend": config["backend"],
        "revision": config["revision"],
        "stage": "environment",
        "passed": False,
    }
    try:
        _deploy(config, directory, evidence)
    except _UnavailableGPUError as error:
        evidence.update(stage="skipped", reason=str(error))
        sys.exit(_GPU_SKIP_EXIT_CODE)
    except Exception as error:
        evidence["error_type"] = type(error).__name__
        raise
    finally:
        _record_result(directory / "deployment-result.json", evidence)
