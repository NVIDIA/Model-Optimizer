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
    if config.get("model_type") != "deepseek_v4":
        raise ValueError("Encoded fake-quantized HF references are supported only for DeepSeek-V4.")
    default = (
        text.get("dtype")
        or text.get("torch_dtype")
        or config.get("dtype")
        or config.get("torch_dtype")
    )
    if _dtype(default) not in _FLOAT_DTYPES:
        raise ValueError("An encoded DeepSeek-V4 reference needs a floating-point default dtype.")
    for scope in scopes:
        quantization = scope.pop("quantization_config", None) or {}
        method = str(quantization.get("quant_method", "none")).lower()
        algorithm = str(quantization.get("quant_algo", "none")).lower()
        if method not in ("none", "fp8") or algorithm != "none":
            raise ValueError("Only DeepSeek-V4's FP8/MXFP4 .scale reference layout is supported.")
        expert_dtype = _dtype(scope.get("expert_dtype", ""))
        if expert_dtype.startswith(_ENCODED_DTYPES) and not expert_dtype.startswith(
            ("fp4", "mxfp4", "fp8", "float8")
        ):
            raise ValueError("Unsupported encoded DeepSeek-V4 expert dtype.")
        if "expert_dtype" in scope:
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


def _prepare_reference(source: Path, config: dict, export_dir: str | Path) -> str:
    _check_destination(source, export_dir)
    if not source.is_dir():
        raise ValueError("Fake-quantized export needs a local HF checkpoint directory.")
    index = json.loads(resolve_checkpoint_file(source, "model.safetensors.index.json").read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("The DeepSeek-V4 reference needs a nonempty safetensors index.")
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
    scales = {name for name in weight_map if name.endswith(".scale")}
    if not scales or any(
        name.removesuffix(".scale") + ".weight" not in weight_map for name in scales
    ):
        raise ValueError("Each encoded .scale must have a matching .weight in the HF index.")
    index["weight_map"] = {name: shard for name, shard in weight_map.items() if name not in scales}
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

    Encoded DeepSeek-V4 sources use a shared, temporary metadata-only reference. The
    original Bridge and checkpoint remain untouched; every rank must enter and exit.
    """

    def inspect() -> dict | None:
        config = bridge.hf_pretrained.config
        return _floating_config(config if isinstance(config, dict) else config.to_dict())

    def agree(configs: list[dict | None]) -> dict | None:
        if any(config != configs[0] for config in configs[1:]):
            raise ValueError("HF export reference configs differ across ranks.")
        return configs[0]

    config = dist.all_reduce("Fake-quantized HF reference config", inspect, combine=agree)
    if config is None:
        yield bridge
        return
    reference = dist.broadcast_from(
        "Prepare floating HF reference",
        lambda: _prepare_reference(
            Path(bridge.hf_pretrained.model_name_or_path), config, export_dir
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
