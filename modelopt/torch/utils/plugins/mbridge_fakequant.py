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
"""Floating HF layout references for Megatron-Bridge fake-quantized export."""

import copy
import json
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from safetensors import safe_open

import modelopt.torch.utils.distributed as dist

from .hf_checkpoint_utils import copy_non_model_files, resolve_checkpoint_file

__all__ = ["floating_hf_reference", "validate_fakequant_reference"]

_ENCODED_DTYPES = ("fp4", "fp8", "float8", "nvfp4", "mxfp4", "int", "uint", "iq", "q4", "q8")
_FLOAT_DTYPES = {
    "bfloat16": "bf16",
    "bf16": "bf16",
    "float16": "fp16",
    "fp16": "fp16",
    "float32": "fp32",
    "fp32": "fp32",
}


def _dtype(value: Any) -> str:
    return str(value).lower().removeprefix("torch.")


def _floating_config(config: dict) -> dict | None:
    config = copy.deepcopy(config)
    text = config.get("text_config") or config
    scopes = [config] if text is config else [config, text]
    encoded = False
    for scope in scopes:
        quantization = scope.get("quantization_config") or {}
        if not isinstance(quantization, dict):
            raise ValueError("HF quantization_config must be a dictionary.")
        encoded |= any(
            value and str(value).lower() != "none"
            for value in (quantization.get("quant_algo"), quantization.get("quant_method"))
        ) or any(
            _dtype(scope.get(name, "")).startswith(_ENCODED_DTYPES)
            for name in ("dtype", "torch_dtype", "expert_dtype")
        )
    if not encoded:
        return None
    default = (
        text.get("dtype")
        or text.get("torch_dtype")
        or config.get("dtype")
        or config.get("torch_dtype")
    )
    if _dtype(default) not in _FLOAT_DTYPES:
        raise ValueError("An encoded HF reference needs a floating-point default dtype.")
    for scope in scopes:
        quantization = scope.pop("quantization_config", None) or {}
        method = str(quantization.get("quant_method", "none")).lower()
        algorithm = str(quantization.get("quant_algo", "none")).lower()
        if method not in ("none", "fp8") or algorithm != "none":
            raise ValueError("Only FP8/MXFP4 references with paired scale tensors are supported.")
        expert_dtype = _dtype(scope.get("expert_dtype", ""))
        if expert_dtype.startswith(_ENCODED_DTYPES):
            if not expert_dtype.startswith(("fp4", "mxfp4", "fp8", "float8")):
                raise ValueError("Unsupported encoded expert dtype.")
            scope["expert_dtype"] = _FLOAT_DTYPES[_dtype(default)]
    return config


def _check_destination(source: str | Path, export_dir: str | Path) -> None:
    if Path(source).resolve() == Path(export_dir).resolve():
        raise ValueError("Fake-quantized export destination must differ from its HF reference.")


def validate_fakequant_reference(
    config: dict, *, source: str | Path | None = None, export_dir: str | Path | None = None
) -> None:
    """Reject encoded references whose source codec cannot safely be bypassed."""
    _floating_config(config)
    if source is not None and export_dir is not None:
        _check_destination(source, export_dir)


def _prepare_reference(
    source: Path, config: dict, export_dir: str | Path, *, packed_weights: bool = False
) -> str:
    _check_destination(source, export_dir)
    if not source.is_dir():
        raise ValueError("Fake-quantized export needs a local HF checkpoint directory.")
    index = json.loads(resolve_checkpoint_file(source, "model.safetensors.index.json").read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("The encoded HF reference needs a nonempty safetensors index.")
    for name, shard in weight_map.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(shard, str)
            or not shard.endswith(".safetensors")
            or Path(shard).name != shard
            or "\\" in shard
            or "\0" in shard
        ):
            raise ValueError("The HF index must map tensor names to safetensors basenames.")
    unsupported = (
        ".qweight",
        ".qzeros",
        ".g_idx",
        "_packed",
        "_blocks",
        ".weight_scale",
        ".weight_scale_2",
        ".weight_shape",
    )
    if any(
        name.endswith(unsupported)
        or (name.endswith("_scale_inv") and not name.endswith(".weight_scale_inv"))
        for name in weight_map
    ):
        raise ValueError("Unsupported packed source tensor layout.")
    scales = {
        name: name.removesuffix(".scale") + ".weight"
        if name.endswith(".scale")
        else name.removesuffix("_scale_inv")
        for name in weight_map
        if name.endswith((".scale", ".weight_scale_inv"))
    }
    if (
        not scales
        or any(weight not in weight_map for weight in scales.values())
        or len(set(scales.values())) != len(scales)
    ):
        raise ValueError("Each encoded scale must pair with exactly one indexed weight.")
    shards: dict[str, list[tuple[str, str]]] = {}
    for scale, weight in scales.items():
        shards.setdefault(weight_map[weight], []).append((scale, weight))
    encoded_scales = set()
    for shard, pairs in shards.items():
        path = resolve_checkpoint_file(source, shard, max_bytes=None)
        with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
            for scale, weight in pairs:
                storage = checkpoint.get_slice(weight).get_dtype()
                if storage.startswith("F8_") or (packed_weights and storage in ("I8", "U8")):
                    encoded_scales.add(scale)
                elif storage not in ("BF16", "F16", "F32", "F64"):
                    raise ValueError(f"Unsupported encoded weight storage: {storage}.")
    if not encoded_scales:
        raise ValueError("The reference contains no supported encoded weight/scale pairs.")
    index["weight_map"] = {
        name: shard for name, shard in weight_map.items() if name not in encoded_scales
    }
    if "metadata" in index:
        if not isinstance(index["metadata"], dict):
            raise ValueError("The HF index metadata must be a dictionary.")
        index["metadata"].pop("total_size", None)
    parent = Path(export_dir).absolute().parent
    parent.mkdir(parents=True, exist_ok=True)
    reference = Path(tempfile.mkdtemp(prefix=".modelopt-float-reference-", dir=parent))
    try:
        copy_non_model_files(source, reference)
        (reference / "config.json").write_text(json.dumps(config))
        (reference / "model.safetensors.index.json").write_text(json.dumps(index))
    except BaseException:
        shutil.rmtree(reference)
        raise
    return str(reference)


@contextmanager
def floating_hf_reference(bridge: Any, export_dir: str | Path) -> Iterator[Any]:
    """Yield a Bridge whose HF layout cannot re-encode folded floating-point weights.

    Encoded sources with supported scale pairs use a temporary metadata-only reference. The
    original Bridge and checkpoint remain untouched; every rank must enter and exit.
    """

    def inspect() -> tuple[dict, bool] | None:
        original = bridge.hf_pretrained.config
        original = original if isinstance(original, dict) else original.to_dict()
        config = _floating_config(original)
        if config is None:
            return None
        scopes = (original, original.get("text_config") or original)
        packed = any(
            _dtype(scope.get("expert_dtype", "")).startswith(("fp4", "mxfp4")) for scope in scopes
        )
        return config, packed

    def agree(configs: list[tuple[dict, bool] | None]) -> tuple[dict, bool] | None:
        if any(config != configs[0] for config in configs[1:]):
            raise ValueError("HF export reference configs differ across ranks.")
        return configs[0]

    inspected = dist.all_reduce("Fake-quantized HF reference config", inspect, combine=agree)
    if inspected is None:
        yield bridge
        return
    config, packed_weights = inspected
    reference = dist.broadcast_from(
        "Prepare floating HF reference",
        lambda: _prepare_reference(
            Path(bridge.hf_pretrained.model_name_or_path),
            config,
            export_dir,
            packed_weights=packed_weights,
        ),
    )
    try:
        with dist.fail_together("Load floating HF reference"):
            floating_bridge = type(bridge).from_hf_pretrained(
                reference,
                trust_remote_code=bool(getattr(bridge.hf_pretrained, "trust_remote_code", False)),
                local_files_only=True,
            )
        yield floating_bridge
    except BaseException:
        # A failing distributed saver must reach the caller's abort, not another collective.
        if not dist.is_distributed_run():
            shutil.rmtree(reference, ignore_errors=True)
        raise
    else:
        # A fast writer must not remove metadata a peer's streaming saver still needs.
        dist.barrier()
        dist.broadcast_from("Remove floating HF reference", lambda: shutil.rmtree(reference))
