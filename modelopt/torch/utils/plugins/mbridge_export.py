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
"""Exporter-only construction and native weight loading for builder-backed Bridge."""

import re
from functools import cache, partial
from pathlib import Path
from typing import Any

import torch
from megatron.bridge import AutoBridge
from megatron.bridge.conversion.checkpoint import _model_state_dict, resolve_checkpoint_path
from megatron.bridge.models.common.hybrid.hybrid_builder import get_default_hybrid_stack_spec
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.dist_checkpointing.strategies.common import COMMON_STATE_FNAME
from megatron.core.dist_checkpointing.validation import StrictHandling
from megatron.core.models.gpt import GPTModel
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.utils import unwrap_model
from torch.distributed.checkpoint import FileSystemReader
from transformers import AutoConfig, AutoTokenizer

import modelopt.torch.utils.distributed as dist
from modelopt.torch.opt.plugins.mcore_dist_checkpointing import (
    _converted_alike,
    _forget_checkpoint_layout,
    _read_checkpoint_layout,
    _refuse_partly_restored,
    forget_megatron_checkpoint_layout,
    restore_sharded_modelopt_state,
)
from modelopt.torch.utils import print_rank_0, safe_load, warn_rank_0
from modelopt.torch.utils.plugins.megatron_layer_specs import (
    hybrid_stack_spec_grouped_mlp,
    hybrid_stack_spec_sequential_mlp,
)

__all__ = [
    "forget_megatron_checkpoint_layout",
    "get_language_model",
    "is_vlm_config",
    "load_mbridge_model_from_hf",
    "load_modelopt_megatron_checkpoint",
    "read_megatron_checkpoint_layout",
    "resolve_modelopt_megatron_checkpoint",
    "use_moe_grouped_gemm",
]

_GROUPED_EXPERTS = re.compile(r"experts\.linear_fc[12]\.weight\d")


def get_language_model(model: torch.nn.Module) -> tuple[torch.nn.Module, bool]:
    """Return the language model and whether it is inside a multimodal wrapper."""
    language = getattr(model, "language_model", None)
    if isinstance(language, torch.nn.Module):
        return language, True
    if isinstance(model, GPTModel | HybridModel) or callable(
        getattr(model, "sharded_state_dict", None)
    ):
        return model, False
    raise TypeError("Export requires a Megatron model with a sharded state dictionary.")


@cache
def _hf_config(path: str, trust_remote_code: bool):
    return AutoConfig.from_pretrained(path, trust_remote_code=trust_remote_code)


def is_vlm_config(hf_model_name_or_path: str, trust_remote_code: bool = False) -> bool:
    """Inspect multimodal metadata without loading Hugging Face weights."""
    return hasattr(_hf_config(hf_model_name_or_path, trust_remote_code), "vision_config")


def use_moe_grouped_gemm(
    hf_model_name_or_path: str, trust_remote_code: bool = False, force_sequential: bool = False
) -> bool:
    """Keep the established ModelOpt expert-layout selection for export."""
    if force_sequential:
        return False
    config = _hf_config(hf_model_name_or_path, trust_remote_code)
    text = getattr(config, "text_config", config)
    if not any(
        getattr(text, key, None) for key in ("num_experts", "num_local_experts", "n_routed_experts")
    ):
        return True
    from modelopt.torch.export.plugins.mcore_common import all_mcore_hf_export_mapping

    architecture = (getattr(config, "architectures", None) or [""])[0]
    grouped = "experts.linear_fc1" in all_mcore_hf_export_mapping.get(architecture, {})
    if not grouped:
        warn_rank_0(f"{architecture} uses SequentialMLP experts for HF export.")
    return grouped


def _expert_layout(config, grouped: bool) -> None:
    if hasattr(config, "hybrid_stack_spec"):
        factory = config.hybrid_stack_spec or get_default_hybrid_stack_spec
        if isinstance(factory, ModuleSpec) or not callable(factory):
            raise ValueError(
                "Export requires a hybrid stack factory to preserve its expert layout."
            )
        config.hybrid_stack_spec = partial(
            hybrid_stack_spec_grouped_mlp if grouped else hybrid_stack_spec_sequential_mlp,
            factory,
        )
    if hasattr(config, "moe_grouped_gemm"):
        config.moe_grouped_gemm = grouped


def load_mbridge_model_from_hf(
    *,
    hf_model_name_or_path: str,
    trust_remote_code: bool = False,
    provider_overrides: dict[str, Any] | None = None,
    init_model_parallel: bool = True,
    moe_grouped_gemm: bool = True,
    load_weights: bool = False,
) -> tuple[Any, Any, list, torch.nn.Module, Any]:
    """Build with consolidated Bridge; native checkpoint weights load separately."""
    bridge = AutoBridge.from_hf_pretrained(
        hf_model_name_or_path, trust_remote_code=trust_remote_code
    )
    if not callable(getattr(bridge, "get_model_config", None)) or not callable(
        getattr(bridge, "get_model", None)
    ):
        raise RuntimeError("This exporter adapter requires builder-backed Megatron-Bridge.")
    config = bridge.get_model_config()
    for name, value in (provider_overrides or {}).items():
        if not hasattr(config, name):
            raise ValueError(f"{type(config).__name__} has no model override {name!r}.")
        setattr(config, name, value)
    if getattr(config, "virtual_pipeline_model_parallel_size", None) not in (None, 1):
        raise ValueError("Native ModelOpt export does not support virtual pipeline chunks.")
    if not init_model_parallel and not parallel_state.is_initialized():
        raise ValueError(
            "Model-parallel groups must already exist when initialization is disabled."
        )
    _expert_layout(config, moe_grouped_gemm)
    config.transformer.perform_initialization = False
    model = bridge.get_model(config, load_weights=load_weights, wrap_with_ddp=False)
    if len(model) != 1:
        raise ValueError("Native ModelOpt export requires one model chunk per pipeline stage.")
    unwrapped = unwrap_model(model[0])
    get_language_model(unwrapped)
    tokenizer = AutoTokenizer.from_pretrained(
        hf_model_name_or_path, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return bridge, config, model, unwrapped, tokenizer


def _agree(values):
    if any(value != values[0] for value in values[1:]):
        raise ValueError("Ranks disagree on the native checkpoint or its layout.")
    return values[0]


def _checkpoint_holds(model: list, path: str):
    checkpoint = dist.all_reduce(
        "Which export checkpoint to load",
        lambda: str(resolve_checkpoint_path(path).resolve()),
        combine=_agree,
    )

    def inspect():
        keys = list(FileSystemReader(checkpoint).read_metadata().state_dict_metadata)
        language_only = any(
            get_language_model(chunk)[1] for chunk in unwrap_model(model)
        ) and not any(key.startswith("language_model.") for key in keys)
        return (
            language_only,
            any(_GROUPED_EXPERTS.search(key) for key in keys),
            any(".local_experts." in key for key in keys),
            any("_quantizer." in key for key in keys),
        )

    return checkpoint, dist.all_reduce("What the export checkpoint holds", inspect, combine=_agree)


def resolve_modelopt_megatron_checkpoint(model: list, megatron_path: str) -> tuple[str, bool]:
    """Pin the exact iteration before inspecting or restoring any ModelOpt state."""
    checkpoint, flags = _checkpoint_holds(model, megatron_path)
    return checkpoint, flags[0]


def read_megatron_checkpoint_layout(
    model: list, megatron_path: str, ckpt_step: int | None = None
) -> None:
    """Plan quantizer keys using the exact saved layout without loading model tensors."""
    _refuse_partly_restored(unwrap_model(model), equal_chunk_count=True)
    path = (
        str(Path(megatron_path) / f"iter_{ckpt_step:07d}")
        if ckpt_step is not None
        else megatron_path
    )
    checkpoint, flags = _checkpoint_holds(model, path)
    chunks = (
        [get_language_model(m)[0] for m in unwrap_model(model)] if flags[0] else unwrap_model(model)
    )
    with dist.fail_together("Read native checkpoint content metadata"):
        common = dist_checkpointing.load_common_state_dict(checkpoint)
        metadata = dist_checkpointing.load_content_metadata(preloaded_state_dict=common)
    _read_checkpoint_layout(chunks, checkpoint, prefix="", metadata=metadata)


def _restorable_state(checkpoint: str) -> bool:
    path = Path(checkpoint) / "modelopt_state"
    if not path.is_dir():
        return False
    legacy = path / COMMON_STATE_FNAME
    state = (
        safe_load(legacy)
        if legacy.is_file()
        else dist_checkpointing.load_common_state_dict(str(path))
    )
    return any(mode != "kd_loss" for mode, _ in state.get("modelopt_state_dict", []))


def load_modelopt_megatron_checkpoint(
    model: list, megatron_path: str, restore_modelopt_state: bool = True
) -> list:
    """Restore checked ModelOpt reconstruction state, then load native model tensors only."""
    chunks = unwrap_model(model)
    _refuse_partly_restored(chunks, equal_chunk_count=True)
    checkpoint, (language_only, grouped, sequential, quantized) = _checkpoint_holds(
        model, megatron_path
    )
    if language_only:
        chunks = [get_language_model(chunk)[0] for chunk in chunks]
    if len(chunks) != 1:
        raise ValueError("Native ModelOpt export requires one model chunk per pipeline stage.")

    def expert_layout():
        names = [name for chunk in chunks for name, _ in chunk.named_parameters()]
        return any(".experts." in name for name in names), any(
            _GROUPED_EXPERTS.search(name) for name in names
        )

    flags = dist.all_reduce(
        "Built export expert layout",
        expert_layout,
        combine=lambda values: tuple(map(any, zip(*values))),
    )
    if (grouped and sequential) or (
        flags[0] and ((grouped and not flags[1]) or (sequential and flags[1]))
    ):
        raise ValueError(
            "The checkpoint and export model use different grouped/sequential expert layouts."
        )
    converted = _converted_alike(chunks[0])
    with dist.fail_together("Native export checkpoint content metadata"):
        common = dist_checkpointing.load_common_state_dict(checkpoint)
        metadata = dist_checkpointing.load_content_metadata(preloaded_state_dict=common)
    if restore_modelopt_state:
        state = dist.all_reduce(
            "Whether native ModelOpt state exists",
            lambda: _restorable_state(checkpoint),
            combine=_agree,
        )
        if state:
            restore_sharded_modelopt_state(chunks, checkpoint, metadata=metadata)
        elif quantized:
            raise RuntimeError(
                "The checkpoint has quantizer tensors but no restorable ModelOpt state."
            )
    elif quantized and not converted:
        raise RuntimeError("Restore native ModelOpt state before loading quantizer tensors.")
    if converted:
        _read_checkpoint_layout(chunks, checkpoint, prefix="", metadata=metadata)
    try:
        with dist.fail_together("Native export tensor load plan"):
            template = _model_state_dict(chunks, metadata)
        loaded = dist_checkpointing.load(
            template, checkpoint, strict=StrictHandling.RAISE_UNEXPECTED
        )
        with dist.fail_together("Apply native export tensors"):
            for index, chunk in enumerate(chunks):
                chunk.load_state_dict(
                    loaded["model" if len(chunks) == 1 else f"model{index}"], strict=True
                )
    finally:
        for chunk in chunks:
            _forget_checkpoint_layout(chunk)
    print_rank_0(f"Loaded native model weights from {checkpoint}.")
    return chunks
