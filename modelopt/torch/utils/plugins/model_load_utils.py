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

"""HuggingFace model loading: :func:`load_pretrained`, by a plan to distribute the model."""

import contextlib
import copy
import dataclasses
import functools
import inspect
import json
import logging
import math
import os
import re
import sys
import threading
import warnings
from collections import defaultdict
from contextlib import contextmanager
from itertools import chain
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn
import transformers
import transformers.distributed as hf_distributed
import transformers.modeling_utils as hf_modeling_utils
from huggingface_hub import snapshot_download
from packaging.version import parse

if TYPE_CHECKING:
    from collections.abc import Callable, Container, Iterable
from safetensors.torch import safe_open
from torch.distributed import device_mesh
from torch.distributed.checkpoint import HuggingFaceStorageReader
from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.tensor import DTensor, Replicate
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSeq2SeqLM,
    AutoModelForSpeechSeq2Seq,
    AutoTokenizer,
    FineGrainedFP8Config,
    GenerationConfig,
    Mxfp4Config,
    PretrainedConfig,
    PreTrainedTokenizerBase,
)
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.core_model_loading import (
    WeightConverter,
    WeightTransform,
    build_glob_alternation,
    dot_natural_key,
    rename_source_key,
)
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES

from modelopt import env
from modelopt.torch.export.model_utils import get_language_model_from_vl
from modelopt.torch.quantization.utils.layerwise_calib import LayerActivationCollector
from modelopt.torch.speculative.utils import is_speculative_config
from modelopt.torch.utils import distributed as dist
from modelopt.torch.utils import moe
from modelopt.torch.utils.distributed import (
    DistributionPlan,
    ParallelState,
    _hf_parameter_plan_lookup,
    barrier,
    broadcast_state_dict,
    is_initialized,
    set_distribution_plan,
)
from modelopt.torch.utils.fsdp2_utils import _off_dtype_params, fsdp2_wrap
from modelopt.torch.utils.logging import print_rank_0, warn_rank_0
from modelopt.torch.utils.moe import (
    _EP_MIN_TRANSFORMERS,
    _EXPERTS_STYLES,
    _FSDP2_TAKES,
    _SUB_CONFIG_ATTRS,
    _choose_ep_degree,
    _ep_config,
    _ep_spec,
    _fsdp2_way_out,
    _num_experts_from_config,
    _routed_expert_keys,
    _routed_expert_modules,
    _spec_ep_plan,
    _spec_refusal,
    _spec_refuses_ep,
    apply_distributed_support,
    check_distributed_support,
    config_levels,
    register_torch_a2a,
)
from modelopt.torch.utils.plugins.hf_checkpoint_utils import (
    checkpoint_tensor_files,
    ensure_local_checkpoint,
    indexed_weight_map,
    off_index_safetensors_files,
    read_safetensors_subset,
)

try:  # where newer transformers keeps it; older releases, under integrations (now a partial shim)
    from transformers.distributed.tensor_parallel import replace_layer_number_by_wildcard
except ImportError:
    from transformers.integrations.tensor_parallel import replace_layer_number_by_wildcard

__all__ = [
    "build_meta_causal_lm",
    "fsdp2_wrap",
    "get_model",
    "get_tokenizer",
    "load_and_prepare_ep",
    "load_pretrained",
    "parallel_load_and_prepare_fsdp2",
    "record_unplaced_source_keys",
    "resolve_distribution_plan",
    "unplaced_source_keys",
]

logger = logging.getLogger(__name__)


def _meta_model_factory(config):
    """Auto class that builds ``config``'s whole model, vision tower included for a VLM.

    A remote-code checkpoint is built with the head its ``auto_map`` registers: image-text-to-text
    for a multimodal config that registers it, else causal-LM (Nemotron VL registers its full model
    there). A Transformers VLM is built as image-text-to-text: ``AutoModelForCausalLM`` rejects most
    VLM configs, and for the rest may build a text-only class whose parameter names no longer match
    the checkpoint.
    """
    auto_map = getattr(config, "auto_map", None) or {}
    multimodal = hasattr(config, "vision_config")
    if "AutoModelForImageTextToText" in auto_map and (
        multimodal or "AutoModelForCausalLM" not in auto_map
    ):
        return AutoModelForImageTextToText
    if "AutoModelForCausalLM" in auto_map:
        return AutoModelForCausalLM
    if (
        multimodal
        and getattr(config, "model_type", None) in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
    ):
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def _resolve_checkpoint_dir(ckpt_path: str, rank: int) -> str:
    """Local dir for ``ckpt_path``; resolves an HF Hub ID (rank 0 downloads, others wait)."""
    if os.path.isdir(ckpt_path):
        return ckpt_path
    if rank == 0:
        snapshot_download(ckpt_path)
    if is_initialized():
        barrier()
    return snapshot_download(ckpt_path)


def _materialize_meta_model(model: nn.Module, device: torch.device) -> None:
    """Replace meta params/buffers with empty real ones on ``device``; move real buffers there.

    Goes through ``model._apply`` so FSDP2's override refreshes its internal
    ``_sharded_param_data`` pointers via ``reset_sharded_param``.
    """
    model._apply(lambda t: torch.empty_like(t, device=device) if t.is_meta else t.to(device))


def _promote_non_dtensor_to_gpu(model: nn.Module, device: torch.device) -> None:
    """Move all non-DTensor params + buffers in ``model`` to ``device`` in-place.

    Used after CPU-offload loading: decoder DTensor shards stay on CPU (FSDP2
    streams them to GPU per layer), while root-level plain params and buffers
    need to live on GPU so forwards work.
    """
    for module in model.modules():
        for name, param in list(module._parameters.items()):
            if param is None or isinstance(param, DTensor):
                continue
            module._parameters[name] = nn.Parameter(
                param.data.to(device), requires_grad=param.requires_grad
            )
        for name, buf in list(module._buffers.items()):
            if buf is None or isinstance(buf, DTensor):
                continue
            module._buffers[name] = buf.to(device)


def _conversion_plan(model: nn.Module, conversions: list | None = None) -> dict | None:
    """Transformers' own conversion mapping for ``model``, or ``None`` if nothing needs converting.

    ``legacy_renames`` covers a remote-code model's ``_checkpoint_conversion_mapping``; the
    ``renamings``/``converters`` from HF's engine drive renaming + MoE weight fusion directly.
    ``conversions`` replaces the model's stock mapping with a given list, such as the one
    ``from_pretrained`` records of what it ran; that record is complete, so no legacy renames are
    layered on top of it.
    """
    if conversions is None:
        legacy_renames = dict(getattr(model, "_checkpoint_conversion_mapping", None) or {})
        conversions = get_model_conversion_mapping(model)
    else:
        legacy_renames = {}
    renamings, converters = [], []
    for entry in conversions:
        (converters if isinstance(entry, WeightConverter) else renamings).append(entry)
    if not (legacy_renames or renamings or converters):
        return None
    return {
        "conversions": conversions,
        "legacy_renames": legacy_renames,
        "renamings": renamings,
        "converters": converters,
        "prefix": getattr(model, "base_model_prefix", ""),
        "meta_state_dict": model.state_dict(),
    }


def _resolve_target(plan: dict, key: str) -> tuple[str, str | None, list]:
    """Resolve a checkpoint key to ``(target param name, converter source pattern, conversions)``.

    No tensors are read. ``source_pattern`` is ``None`` for a plain (non-fused) key, and
    ``conversions`` holds the plan's conversions that produced the target name.
    """
    meta_state_dict = plan["meta_state_dict"]
    original_key = key
    for old, new in plan["legacy_renames"].items():
        key = re.sub(old, new, key)
    # transformers' ``rename_source_key``, rule by rule so the rules that rename the key are known:
    # every matching renaming in turn, then the first matching converter.
    applied, source_pattern = [], None
    for renaming in plan["renamings"]:
        key, pattern = renaming.rename_source_key(key)
        if pattern is not None:
            applied.append(renaming)
    for converter in plan["converters"]:
        key, source_pattern = converter.rename_source_key(key)
        if source_pattern is not None:
            applied.append(converter)
            break
    target = rename_source_key(key, [], [], plan["prefix"], meta_state_dict)[0]
    # As transformers' own loader does: a key that already names a model parameter but is renamed
    # away from it keeps its name. The mapping recurses into submodules, so a VLM picks up its text
    # sub-model's rules (Qwen3.5 on transformers 5.5: ``model.language_model.`` -> ``model.``),
    # which only apply when that sub-model is loaded on its own.
    if target not in meta_state_dict and original_key in meta_state_dict:
        target = rename_source_key(original_key, [], [], plan["prefix"], meta_state_dict)[0]
        return target, None, []
    return target, source_pattern, applied


# The hook below is installed on Transformers' classes, so process-wide: blocks that overlap in
# time take turns, or one restoring the methods would drop the hook another still counts on. A load
# that needs it also holds this across prepare_model_for_loading, whose hooks are process-wide too.
_CONVERSION_HOOK_LOCK = threading.RLock()


def _tracks_used_conversions() -> bool:
    """Whether Transformers records which conversions a load used (``was_used``) by itself."""
    return callable(getattr(WeightTransform, "was_used", None))


@contextmanager
def _flagging_used_conversions(defer_to_was_used: bool = True):
    """Flag each conversion as a key in the block is matched with it, as ``was_used`` does.

    Transformers keeps the record of a load's conversions to those some key matched
    (``was_used``), and the export reverts that record. One without ``was_used`` (5.5) keeps every
    conversion, and the export then reverts renames no key took: Gemma3's tied ``lm_head``, which
    its checkpoint has no tensor for, comes out as ``language_model.model.lm_head``. There the flag
    is set here, where Transformers matches each key, so the load's own matching decides it,
    whatever files and keys it read.

    Yields the conversions matched in the block, by id, or ``None`` when Transformers keeps
    ``was_used`` itself and ``defer_to_was_used``; :func:`_used_conversions` reads either.
    """
    if defer_to_was_used and _tracks_used_conversions():
        yield None
        return
    with _CONVERSION_HOOK_LOCK:
        # Holding each keeps its id from going to a later object while the record is filtered.
        matched: dict[int, WeightTransform] = {}
        classes, pending = [], [WeightTransform]
        while pending:
            cls = pending.pop()
            pending.extend(cls.__subclasses__())
            if "rename_source_key" in vars(cls):
                classes.append(cls)

        def flagging(rename):
            def rename_source_key(self, source_key):
                renamed, source_pattern = rename(self, source_key)
                if source_pattern is not None:
                    matched[id(self)] = self
                return renamed, source_pattern

            return rename_source_key

        originals = {cls: vars(cls)["rename_source_key"] for cls in classes}
        try:
            for cls, rename in originals.items():
                cls.rename_source_key = flagging(rename)
            yield matched
        finally:
            for cls, rename in originals.items():
                cls.rename_source_key = rename


def _used_conversions(conversions: list, matched: dict | None) -> list:
    """The ``conversions`` a load matched a key with.

    ``matched`` is what :func:`_flagging_used_conversions` yielded for the load.
    """
    if matched is None:
        return [c for c in conversions if c.was_used()]
    return [c for c in conversions if id(c) in matched]


def _conversion_plans(model: nn.Module) -> list[dict]:
    """The plans a load of ``model`` may have converted keys with; see :func:`unplaced_source_keys`.

    The stock mapping, and the record ``from_pretrained`` kept of what it ran when it built ``model``.
    """
    loaded = getattr(model, "_weight_conversions", None)
    plans = (_conversion_plan(model), _conversion_plan(model, loaded) if loaded else None)
    return [plan for plan in plans if plan is not None]


def _target_param(plans: list[dict], key: str, model_param_names: set[str]) -> str | None:
    """The parameter or buffer ``key`` loads into under any of ``plans``, or ``None`` for none."""
    if not plans:
        return key if key in model_param_names else None
    for plan in plans:
        target = _resolve_target(plan, key)[0]
        if target in model_param_names:
            return target
    return None


def _convert_keys(plan: dict, state: dict) -> dict:
    """Rename 1:1 keys and fuse per-expert keys by driving transformers' own conversion ops."""
    result: dict = {}
    collected: dict = {}  # target -> (converter, {source_pattern: [(sort_key, tensor)]})
    for key in sorted(state, key=dot_natural_key):
        renamed, source_pattern, _ = _resolve_target(plan, key)
        if source_pattern is None:  # plain rename, no fusion
            result[renamed] = state[key]
            continue
        conv = next(c for c in plan["converters"] if source_pattern in c.source_patterns)
        collected.setdefault(renamed, (conv, {}))[1].setdefault(source_pattern, []).append(
            (dot_natural_key(key), state[key])
        )
    for target, (conv, by_src) in collected.items():
        tensors = {
            sp: [t for _, t in sorted(lst, key=lambda kt: kt[0])] for sp, lst in by_src.items()
        }
        for op in conv.operations:  # transformers runs the fusion math (any op, no whitelist)
            tensors = op.convert(
                tensors, source_patterns=conv.source_patterns, target_patterns=conv.target_patterns
            )
        if len(tensors) != 1:
            raise NotImplementedError(
                f"Only many-to-one conversions supported; got {list(tensors)}"
            )
        result[target] = next(iter(tensors.values()))
    return result


def resolve_model_class(config, trust_remote_code: bool = False) -> type | None:
    """The class :func:`build_meta_causal_lm` builds for ``config``, found without building it.

    ``None`` when it cannot be resolved that way: remote code without ``trust_remote_code``, or a
    config type no Transformers auto class maps.
    """
    factory = _meta_model_factory(config)
    auto_map = getattr(config, "auto_map", None) or {}
    if factory.__name__ in auto_map:
        if not trust_remote_code:
            return None
        return get_class_from_dynamic_module(auto_map[factory.__name__], config._name_or_path)
    return factory._model_mapping.get(type(config), None)


def build_meta_causal_lm(
    ckpt_path: str,
    trust_remote_code: bool,
    attn_implementation: str | None,
    hf_config=None,
    auto_class: Any = None,
    include_buffers: bool = False,
):
    """Build a meta-init causal LM (no real storage allocated), or ``auto_class``'s model.

    Its buffers are materialized unless ``include_buffers`` puts them on the meta device too.

    It leaves ``auto_class`` as it found it, and the auto classes a remote model's ``__init__``
    builds its parts through (``AutoModel``, ``AutoModelForCausalLM``). Building a remote-code
    model through an auto class registers its class there, as it is, and a later load through that
    auto class builds the registered class, without the ``GenerationMixin`` a first load adds: a
    rank that built one more meta model than its peers, as rank 0 deciding a distribution does,
    would load its model without the ``generate`` theirs have. That assumes a remote model registers
    its classes while it is built: one its module registered when imported is undone as well, and a
    later load in the process, which finds the module imported, does not register it again.
    """
    if hf_config is None:
        config_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if attn_implementation is not None:
            config_kwargs["attn_implementation"] = attn_implementation
        hf_config = AutoConfig.from_pretrained(ckpt_path, **config_kwargs)
    elif attn_implementation is not None:
        # Honor the override even when the caller passed in a pre-fetched config.
        hf_config._attn_implementation = attn_implementation
    dtype = getattr(hf_config, "dtype", None) or torch.bfloat16
    from accelerate import init_empty_weights  # only real callers of this function need it

    model_factory = auto_class if auto_class is not None else _meta_model_factory(hf_config)
    # Where transformers records the class a remote-code build registers: in the auto class built
    # through, and in those a remote VLM builds its towers through. Read without a fallback: if a
    # release moves it, this fails here rather than leave one rank's model without generate.
    kept = [
        (cls._model_mapping._extra_content, dict(cls._model_mapping._extra_content))
        for cls in (model_factory, AutoModel, AutoModelForCausalLM)
    ]
    try:
        with init_empty_weights(include_buffers=include_buffers):
            model = model_factory.from_config(
                hf_config, dtype=dtype, trust_remote_code=trust_remote_code
            )
    finally:
        for registered, saved in kept:
            registered.clear()
            registered.update(saved)
    # from_pretrained keeps a model's ``_keep_in_fp32_modules(_strict)`` tensors in fp32 as it loads
    # them; a build from the config gives them ``dtype``, and the load would then round them to it.
    dtype_plan = model._get_dtype_plan(dtype)
    if dtype_plan:
        pattern, group_to_glob, _ = build_glob_alternation(list(dtype_plan))
        for name, tensor in chain(model.named_parameters(), model.named_buffers()):
            if match := pattern.search(name):
                tensor.data = tensor.data.to(dtype_plan[group_to_glob[match.lastgroup]])
    # from_pretrained reads the checkpoint's generation_config.json; a build from the config gets
    # defaults without its stop/pad tokens, which an export would then write in its place.
    if (
        ckpt_path
        and os.path.isfile(os.path.join(ckpt_path, "generation_config.json"))
        and model.can_generate()
    ):
        model.generation_config = GenerationConfig.from_pretrained(ckpt_path)
    model.eval()
    return model


def _layers_for_rank(n_layers: int, world_size: int, r: int) -> list[int]:
    return [i for i in range(n_layers) if i % world_size == r]


def _read_and_convert(
    resolved_path: str, weight_map: dict, keyset: set[str], plan: dict | None
) -> dict:
    raw = read_safetensors_subset(resolved_path, weight_map, lambda k: k in keyset)
    return _convert_keys(plan, raw) if plan else raw


# One decoder layer's converted weights (param-name suffix -> tensor); the outer dict is keyed
# by decoder-layer index.
LayerStateDict = dict[str, torch.Tensor]
OwnedLayerStateDicts = dict[int, LayerStateDict]


def _read_owned_layers(
    resolved_path: str,
    weight_map: dict,
    layer_sources: dict,
    owned_layer_indices: list[int],
    plan: dict | None,
) -> OwnedLayerStateDicts:
    """Read + convert this rank's owned decoder layers from disk (ranks read in parallel)."""
    return {
        layer_idx: _read_and_convert(resolved_path, weight_map, set(layer_sources[layer_idx]), plan)
        for layer_idx in owned_layer_indices
    }


def _broadcast_load_group(
    layer_indices: list[int],
    source_rank: int,
    current_rank: int,
    owned_layer_state_dicts: OwnedLayerStateDicts,
    decoder_layers: list[nn.Module],
    layer_prefixes: list[str],
    device: torch.device,
    cpu_offload: bool,
) -> None:
    """Broadcast ``layer_indices`` from ``source_rank`` to all ranks and reshard into FSDP2 shards.

    The owner assembles the group's full tensors; every rank receives them, reshards its local slice,
    then frees the full copy (capping the transient GPU peak). The owner drops its read copy after.
    """
    group_state_dict: dict | None = None
    if current_rank == source_rank:
        group_state_dict = {}
        for layer_idx in layer_indices:
            group_state_dict.update(owned_layer_state_dicts[layer_idx])
    broadcasted_state_dict = broadcast_state_dict(group_state_dict, src=source_rank, device=device)
    for layer_idx in layer_indices:
        prefix = layer_prefixes[layer_idx]
        layer_state_dict = {
            k[len(prefix) :]: v for k, v in broadcasted_state_dict.items() if k.startswith(prefix)
        }
        if cpu_offload:
            layer_state_dict = {k: v.cpu() for k, v in layer_state_dict.items()}
        set_model_state_dict(
            decoder_layers[layer_idx],
            layer_state_dict,
            options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=False),
        )
        del layer_state_dict
    del broadcasted_state_dict
    if current_rank == source_rank:
        for layer_idx in layer_indices:
            del owned_layer_state_dicts[layer_idx]


def _group_sources_by_layer(
    ckpt_keys: "Iterable[str]",
    indexed: "Container[str]",
    plans: list[dict],
    model_param_names: set[str],
    layer_prefixes: list[str],
) -> tuple[dict[int, list[str]], list[str], list[str], set[str]]:
    """Bucket checkpoint keys by the decoder layer their converted target lives in.

    Returns ``(layer_sources, non_layer_sources, unplaced, targets)``: ``layer_sources[i]`` holds
    the keys targeting decoder layer ``i``, ``non_layer_sources`` holds root (embed/lm_head/norm)
    keys, and ``unplaced`` NAMES the keys whose target isn't in the model -- weights the built model
    has no home for (an MTP head, an auxiliary tower). The names are kept, not just counted, so the
    export can copy them through: PTQ never touches them, but the exported checkpoint is still
    expected to contain them. ``targets`` holds the parameter names some key loads into.

    Only keys the index lists (``indexed``) are bucketed, as only those are read. One only a shard's
    header has is unplaced if its target isn't in the model, and otherwise left out: it supplies no
    parameter, so one no indexed key supplies is reported as unsourced rather than left unloaded.
    """
    layer_sources: dict[int, list[str]] = {i: [] for i in range(len(layer_prefixes))}
    non_layer_sources: list[str] = []
    unplaced: list[str] = []
    targets: set[str] = set()
    for ckpt_key in ckpt_keys:
        target = _target_param(plans, ckpt_key, model_param_names)
        if target is None:
            unplaced.append(ckpt_key)
            continue
        if ckpt_key not in indexed:
            continue
        targets.add(target)
        for i, prefix in enumerate(layer_prefixes):
            if target.startswith(prefix):
                layer_sources[i].append(ckpt_key)
                break
        else:
            non_layer_sources.append(ckpt_key)
    return layer_sources, non_layer_sources, unplaced, targets


def _check_every_param_sourced(model: nn.Module, sourced_targets: set[str]) -> None:
    """Raise if a parameter (or meta buffer) of ``model`` gets no tensor from the checkpoint.

    The FSDP2 loader materializes the model with uninitialized storage, so a parameter no checkpoint
    key converts into would silently calibrate on garbage, e.g. when a VLM checkpoint names its
    weights in a layout the conversion plan does not cover. A tied pair (``lm_head`` and the
    embedding) counts as sourced if either name is: ``tie_weights`` fills the other after the load,
    from the mapping it recomputes here.
    """
    sourced = set(sourced_targets)
    tied = getattr(model, "get_expanded_tied_weights_keys", None)
    for target, source in (tied(all_submodels=True) if tied else {}).items():
        if target in sourced or source in sourced:
            sourced.update((target, source))
    required = chain(
        (n for n, _ in model.named_parameters()),
        (n for n, b in model.named_buffers() if b.is_meta),
    )
    missing = sorted(n for n in required if n not in sourced)
    if missing:
        raise RuntimeError(
            f"FSDP2 load: {len(missing)} parameter(s) of the built model get no tensor from the "
            f"checkpoint, e.g. {missing[:5]}. The checkpoint's key layout does not match the "
            "model class it was built with."
        )


def unplaced_source_keys(
    model: nn.Module, ckpt_path: str, tensor_files: "dict[str, str] | None" = None
) -> list[str]:
    """Checkpoint tensors the loaded ``model`` has no parameter for, e.g. an MTP head.

    Every tensor in the weight files the loader opened
    (:func:`~modelopt.torch.utils.plugins.hf_checkpoint_utils.checkpoint_tensor_files`, which also
    sees tensors the index omits) is mapped through the conversions the load ran, and is placed if
    that names a parameter or buffer of ``model``. Architecture-agnostic by construction: nothing
    here knows what an MTP head looks like.

    The loader's own ``unexpected_keys`` cannot stand in for this. Transformers drops from it the
    keys an architecture's ``_keys_to_ignore_on_load_unexpected`` matches -- Qwen3-Next ``^mtp.*``,
    DeepSeek-V3 and GLM their MTP layers -- which are exactly the weights the export must carry, and
    it names some keys after conversion (a fused ``...experts.gate_up_proj``) where the export needs
    the source tensors on disk.

    Two conversion plans are replayed, and a key resolving through either is placed: the model's
    stock mapping, and ``_weight_conversions``, the record ``from_pretrained`` keeps of what it ran.
    Only the record has what loading adds to the stock mapping -- a dequantizing quantizer folds FP8
    ``weight_scale_inv`` and MXFP4 ``*_blocks``/``*_scales`` into the weights, an on-the-fly
    decompressor feeds ``weight_packed`` experts in -- but it lists only conversions some key used,
    and a model our own loader built from its config has none, so the stock mapping answers there.

    A checkpoint without safetensors (``pytorch_model.bin``) has nothing the export can carry: ``[]``.
    Pass ``tensor_files``, the checkpoint's ``tensor name -> file`` map, when the load already read it.
    """
    if tensor_files is None:
        tensor_files = checkpoint_tensor_files(ckpt_path)
    if not tensor_files:
        return []
    # Every name of a tied parameter: a checkpoint can store the one named_parameters() drops by
    # default (Qwen3-0.6B stores lm_head.weight beside the embedding it is tied to).
    model_param_names = {
        n
        for n, _ in chain(
            model.named_parameters(remove_duplicate=False),
            model.named_buffers(remove_duplicate=False),
        )
    }
    plans = _conversion_plans(model)
    # A key that already names a parameter is placed as it is: a registered Qwen VLM's checkpoint
    # uses the model's own names, which its stock mapping would rename away.
    return [
        key
        for key in tensor_files
        if key not in model_param_names and _target_param(plans, key, model_param_names) is None
    ]


def record_unplaced_source_keys(
    model: nn.Module,
    ckpt_path: str,
    keys: "Iterable[str] | None" = None,
    tensor_files: "dict[str, str] | None" = None,
) -> list[str]:
    """Record on ``model`` the checkpoint tensors it has no parameter for, for the export to carry.

    The load is what knows how the checkpoint maps onto the model, so the list is worked out once,
    at load time, and the export reads it back (``_modelopt_unplaced_source_keys``, beside the
    checkpoint in ``_modelopt_source_checkpoint``) rather than deriving it again. Pass ``keys`` when
    the loader already found them while placing the weights; otherwise :func:`unplaced_source_keys`
    derives them from the loaded model, from ``tensor_files`` when the load already read them. Every
    loader of a model that may be exported calls this: :func:`load_pretrained` and
    :func:`parallel_load_and_prepare_fsdp2` do.
    """
    if keys is None:
        # The map by keyword, and only when the load read it: a caller that replaced
        # unplaced_source_keys with its two-argument form gets its keys as before.
        keys = (
            unplaced_source_keys(model, ckpt_path)
            if tensor_files is None
            else unplaced_source_keys(model, ckpt_path, tensor_files=tensor_files)
        )
    keys = sorted(keys)
    model._modelopt_unplaced_source_keys = keys
    model._modelopt_source_checkpoint = str(ckpt_path)
    return keys


_EXPERT_PARALLEL = "expert-parallel"
_FSDP2 = "FSDP2"
# What each sharded load takes besides the checkpoint. These loads build the model class and place
# it themselves, so from_pretrained's own arguments (device_map, max_memory, ...) do not reach them.
_FSDP2_ONLY = frozenset({"cpu_offload", "mp_policy", "broadcast_chunk_size"})
_SHARDED_LOAD_OPTIONS = {
    _EXPERT_PARALLEL: frozenset(
        {
            "trust_remote_code",
            "attn_implementation",
            "hf_config",
            "freeze",
            "require_lm_head",
        }
    ),
    _FSDP2: _FSDP2_ONLY | {"trust_remote_code", "attn_implementation", "hf_config"},
}
# The FSDP2-only values that ask nothing of any load but the FSDP2 one: its defaults, and None where
# that leaves the option unset (a None broadcast_chunk_size asks for all of a source's layers). Any
# other option asks nothing at None, from_pretrained's own default (device_map=None, say).
_ASKS_NOTHING = {"cpu_offload": (False, None), "mp_policy": (None,), "broadcast_chunk_size": (8,)}


# The options only the expert-parallel load takes, which a whole-model load would hand on to
# from_pretrained.
_EP_ONLY_LOAD_OPTIONS = _SHARDED_LOAD_OPTIONS[_EXPERT_PARALLEL] - _SHARDED_LOAD_OPTIONS[_FSDP2]


def _route(plan: DistributionPlan) -> str | None:
    """The sharded load ``plan`` takes, or ``None`` when every rank loads the whole model."""
    if plan.world_size != dist.size():
        raise ValueError(
            f"{plan!r} is for {plan.world_size} ranks, but this run has {dist.size()}."
        )
    if plan.is_expert_parallel:
        return _EXPERT_PARALLEL
    return _FSDP2 if plan.is_fsdp_dense else None


@contextmanager
def _refused_together(label: str, alone: bool):
    """Raise on every rank if the block raises on any, so no rank waits for one that refused."""
    error = None
    try:
        yield
    except BaseException as e:  # A SystemExit too: the others would wait for this rank as well.
        error = e

    def refuse() -> None:
        if error is not None:
            raise error

    if alone:  # A process of a launch that set no group up has no peers to tell.
        refuse()
    else:
        dist.all_reduce(label, refuse, combine=lambda _: None)


def _builds_mtp(hook_type: str, ckpt_path: str) -> bool:
    """Whether ``hook_type``'s loading hook builds an MTP head for this checkpoint."""
    from modelopt.torch.models.hf import checkpoint_has_mtp

    return checkpoint_has_mtp(hook_type, ckpt_path)


def _one_mtp_build(builds: list[bool]) -> bool:
    """Whether every rank builds the MTP head; ranks that differ are refused."""
    if len(set(builds)) > 1:
        building = [r for r, b in enumerate(builds) if b]
        raise ValueError(
            f"Rank(s) {building} would build this checkpoint's MTP head by their loading hook and "
            "the other ranks would not, so the ranks would hold different models under one plan: "
            "pass the same model_type, config and checkpoint on every rank."
        )
    return builds[0]


def _read_config(path, auto_class, trust_remote_code: bool = False, **hub_options):
    """``path``'s config as ``auto_class.from_pretrained`` reads it: config_class, or AutoConfig."""
    if (reader := getattr(auto_class, "config_class", None)) is not None:
        return reader.from_pretrained(path, **hub_options)
    return AutoConfig.from_pretrained(path, trust_remote_code=trust_remote_code, **hub_options)


def _init_quantized_weights() -> bool:
    """Whether ``init_quantized_weights`` patched ``from_pretrained`` to quantize and place."""
    return getattr(AutoModelForCausalLM.from_pretrained, "_modelopt_init_quantized_weights", False)


def _whole_instead(decided: bool, route: str = _FSDP2) -> str:
    """How to have every rank load the model whole: the knob counts only for a decided plan.

    Instead of the expert-parallel load it takes both knobs, as the plan decision refuses to
    replicate an expert-parallel MoE unasked.
    """
    if route == _EXPERT_PARALLEL:
        plan = f"distribution=DistributionPlan({dist.size()}, 1, 'replicate')"
        knobs = "MODELOPT_EP_DEGREE=1 with MODELOPT_FSDP_SIZE=1"
    else:
        plan = f"distribution=DistributionPlan({dist.size()}, dense='replicate')"
        knobs = "MODELOPT_FSDP_SIZE=1"
    return f"{knobs} or {plan}" if decided else plan


def _refuse_sharded_load_options(
    route, auto_class, kwargs, decided: bool, measured: bool = False
) -> None:
    """Refuse what the sharded load ``route`` cannot honor; ``measured``: the decision chose it.

    By rank 0's GPU memory for the FSDP2 load, by the model's experts for the expert-parallel one.
    """
    # The options that ask anything (_ASKS_NOTHING).
    passed = {
        name
        for name, value in kwargs.items()
        if (value not in _ASKS_NOTHING[name] if name in _ASKS_NOTHING else value is not None)
    }
    unknown = sorted(passed - _SHARDED_LOAD_OPTIONS[route] - {"dtype", "torch_dtype"})
    # torch_dtype is from_pretrained's older name for dtype, and None means "auto" to it.
    dtypes = [name for name in ("dtype", "torch_dtype") if kwargs.get(name) not in (None, "auto")]
    # What does not apply to a sharded load: a dtype to load in, or an option neither load takes.
    taken = _SHARDED_LOAD_OPTIONS[_FSDP2] | _SHARDED_LOAD_OPTIONS[_EXPERT_PARALLEL]
    refused = sorted({*(passed - taken - {"dtype", "torch_dtype"}), *dtypes})
    if measured and refused:
        # Say so, rather than refuse the options below as if the caller had asked for this load.
        chose = (
            "no plan or MODELOPT_EP_DEGREE asked for a layout, and the plan decision shards the "
            "model's routed experts over the ranks"
            if route == _EXPERT_PARALLEL
            else "no plan or MODELOPT_FSDP_SIZE asked for a layout, and by rank 0's GPU memory the "
            f"model does not fit one GPU, so the {route} load shards it"
        )
        raise TypeError(
            f"{refused} do not apply to a sharded load, but {chose}. To load it whole on every "
            f"rank: {_whole_instead(decided, route)}."
        )
    if _init_quantized_weights():
        how = (
            "builds the model through from_pretrained with its own config and device mesh, so "
            "init_quantized_weights' placement and compression do not apply"
            if route == _EXPERT_PARALLEL
            else "builds the model without from_pretrained, so it would skip "
            "init_quantized_weights' quantization"
        )
        raise NotImplementedError(
            f"The {route} load {how}; load the model whole on every rank: "
            f"{_whole_instead(decided, route)}."
        )
    if auto_class not in (None, AutoModelForCausalLM):
        name = getattr(auto_class, "__name__", repr(auto_class))
        builds = (
            "the checkpoint's own, a VLM's image-text class included"
            if route == _EXPERT_PARALLEL
            else "a causal LM's or a text-only VLM's image-text class"
        )
        raise NotImplementedError(
            f"The {route} load builds its model class itself, {builds}, so it takes no "
            f"auto_class={name}: leave it out to have the load pick, or load the model whole with "
            f"it: {_whole_instead(decided, route)}."
        )
    if dtypes:  # A sharded load keeps the checkpoint's dtype.
        name = dtypes[0]
        # Only the FSDP2 load computes in another dtype, through its mp_policy.
        computes = "; FSDP2's mp_policy sets the dtype it computes in" if route == _FSDP2 else ""
        raise TypeError(
            f"The {route} load reads the checkpoint's tensors as stored and keeps their dtype, so "
            f"{name}={kwargs[name]!r} does not apply to it{computes}."
        )
    other = _FSDP2 if route == _EXPERT_PARALLEL else _EXPERT_PARALLEL
    if elsewhere := sorted(passed & (_SHARDED_LOAD_OPTIONS[other] - _SHARDED_LOAD_OPTIONS[route])):
        # Not placement: a whole model on every rank, the way out below, would refuse them too. An
        # expert-parallel plan that FSDP2-shards the dense part is refused as well (_route).
        instead = (
            "pass a plan with ep_size > 1 to shard an MoE's routed experts"
            if other == _EXPERT_PARALLEL
            else "pass a plan with ep_size=1 and dense='fsdp' to shard the whole model with FSDP2"
        )
        raise TypeError(
            f"{elsewhere} only apply to the {other} load, and the {route} load takes "
            f"{sorted(_SHARDED_LOAD_OPTIONS[route])}; drop them, or {instead}."
        )
    if unknown:
        raise TypeError(
            f"{unknown} do not apply to the {route} load, which places the model itself; it "
            f"takes {sorted(_SHARDED_LOAD_OPTIONS[route])}. To place the model yourself, have "
            f"every rank load it whole: {_whole_instead(decided, route)}."
        )


def _sharded_load_kwargs(
    route,
    plan,
    ckpt_path,
    auto_class,
    model_type,
    kwargs,
    hub_options,
    decided: bool,
    measured: bool,
    prepared: bool = False,
) -> dict:
    """What the sharded load ``route`` names takes, refusing what it cannot honor.

    ``prepared`` is whether an ``hf_config`` in ``kwargs`` is prepared by the model's spec already:
    one the caller or the plan decision handed in is; the checkpoint's own config read for the load,
    or a copy of a ``config`` passed for it, is not. Left out, it is taken as not, as preparing
    again is harmless (:attr:`~modelopt.torch.models.EPSpec.prepare`) and skipping it is not.
    """
    from modelopt.torch.models.hf import checkpoint_has_mtp

    _refuse_sharded_load_options(route, auto_class, kwargs, decided, measured)
    # Past the refusal, anything else is a dtype the load keeps or an option at its default, None.
    kwargs = {k: v for k, v in kwargs.items() if k in _SHARDED_LOAD_OPTIONS[route]}
    if checkpoint_has_mtp(model_type, ckpt_path):
        # The head is built on a whole model only; carried over, it would export unquantized.
        raise NotImplementedError(
            f"The {route} load cannot build the MTP head this {model_type} checkpoint carries. To "
            f"load it whole on every rank: {_whole_instead(decided, route)}."
        )
    trust_remote_code = kwargs.pop("trust_remote_code", False)
    hf_config = kwargs.pop("hf_config", None)
    if route == _EXPERT_PARALLEL:
        _refuse_a_rank_without_its_gpu(route, decided)
        if hf_config is None or not prepared:
            if hf_config is None:
                hf_config = AutoConfig.from_pretrained(
                    ckpt_path, trust_remote_code=trust_remote_code, **hub_options
                )
            hf_config = apply_distributed_support(
                model_type, hf_config, ckpt_path=ckpt_path, trust_remote_code=trust_remote_code
            )
        else:
            # Prepared with its plan, and preparing can patch modeling code, so it is not prepared
            # again; a model its spec refuses is refused all the same.
            check_distributed_support(model_type)
        # Unfrozen unless asked, as the other loads return the model: which load runs is decided.
        kwargs.setdefault("freeze", False)
        return {
            "plan": plan,
            "trust_remote_code": trust_remote_code,
            "hf_config": hf_config,
            "hub_options": hub_options,
            **kwargs,
        }
    if hf_config is None:
        hf_config = AutoConfig.from_pretrained(
            ckpt_path, trust_remote_code=trust_remote_code, **hub_options
        )
    nested = (getattr(hf_config, name, None) for name in ("text_config", "llm_config"))
    if any(getattr(c, "quantization_config", None) is not None for c in (hf_config, *nested)):
        # Read as stored, quantized weights (a VLM's language model's too) would load as if not.
        raise NotImplementedError(
            f"The {route} load cannot dequantize this {model_type} checkpoint. To load it whole on "
            f"every rank: {_whole_instead(decided)}."
        )
    # As build_meta_causal_lm builds: AutoModelForCausalLM refuses most VLMs' configs, and builds
    # some as the language model alone, whose other towers the export would carry unquantized.
    builds = _meta_model_factory(hf_config)
    if _auto_class(hf_config, trust_remote_code=trust_remote_code) is not builds:
        raise NotImplementedError(
            f"The {route} load builds a causal LM or a vision-language model, which this "
            f"{model_type} checkpoint is not. To load it whole on every rank, pass its model class "
            f"as auto_class, with {_whole_instead(decided)}."
        )
    if not dist.is_initialized() and "RANK" not in os.environ:
        # FSDP2 shards through a process group even on one rank.
        raise RuntimeError(
            f"The {route} load shards through a process group, even on one rank, which a process "
            "started without a launcher cannot set up; launch it with `torchrun --nproc_per_node=1`."
        )
    _refuse_a_rank_without_its_gpu(route, decided)
    return {"trust_remote_code": trust_remote_code, "hf_config": hf_config, **kwargs}


def _refuse_a_rank_without_its_gpu(route, decided: bool) -> None:
    """Refuse a rank without a GPU of its own before the ``route`` load, with the other ranks.

    Inside the FSDP2 load, the others would wait for this rank in its collectives; the
    expert-parallel load refuses only a run in which some ranks have one, and neither names the way
    to a whole model.
    """
    if not _has_own_gpu():
        raise RuntimeError(
            f"The {route} load shards onto each rank's own GPU, and this rank has none: it sees "
            f"{torch.cuda.device_count()} GPU(s) as local rank {dist.local_rank()}. To load it "
            f"whole on every rank: {_whole_instead(decided, route)}."
        )


def _own_gpu_index() -> int | None:
    """This rank's GPU, as torch's DeviceMesh takes it, or ``None`` for a rank with none there.

    The device CUDA is set to once it is set up, else the one the rank's local rank numbers.
    """
    if not torch.cuda.is_available():
        return None
    if torch.cuda.is_initialized():
        return torch.cuda.current_device()
    index = dist.local_rank()
    return index if index < torch.cuda.device_count() else None


def _has_own_gpu() -> bool:
    """Whether this rank has a GPU of its own (:func:`_own_gpu_index`)."""
    return _own_gpu_index() is not None


def _load_sharded(route, ckpt_path, load_kwargs) -> nn.Module:
    """The sharded load ``route`` names, by the arguments :func:`_sharded_load_kwargs` checked."""
    if route == _EXPERT_PARALLEL:
        return load_and_prepare_ep(ckpt_path, **load_kwargs)
    if not dist.is_initialized():
        # A single process's group of one, which the sharded model needs while it lives.
        dist.setup()
    return parallel_load_and_prepare_fsdp2(
        ckpt_path,
        torch.device("cuda", _own_gpu_index()),
        dist.rank(),
        dist.size(),
        **load_kwargs,
    )


def load_pretrained(
    ckpt_path: str,
    auto_class: Any = None,
    *,
    model_type: str | None = None,
    distribution: DistributionPlan | None = None,
    **kwargs,
) -> nn.Module:
    """Load a Hugging Face model for ModelOpt to optimize and export, whole or distributed.

    ``distribution`` is the :class:`~modelopt.torch.utils.distributed.DistributionPlan` to load by:
    every rank takes rank 0's or, when rank 0 passes none, :func:`resolve_distribution_plan`'s.

    * ``ep_size > 1``: :func:`load_and_prepare_ep` shards an MoE's routed experts over the process
      group as they load, with the dense part replicated or FSDP2-sharded as the plan says. It
      builds and places the model itself, so it takes its own options but no ``auto_class``,
      placement or ``dtype``, and refuses a quantized checkpoint. Here it leaves the model unfrozen,
      as the other loads do, unless ``freeze=True``.
    * ``dense="fsdp"``: :func:`parallel_load_and_prepare_fsdp2` shards a causal LM, or a text-only
      VLM it supports, over the process group (one process needs ``torchrun --nproc_per_node=1``).
      It builds and places the model itself, so it takes its own options but no ``auto_class``,
      placement or ``dtype``, and refuses a quantized checkpoint.
    * otherwise ``auto_class.from_pretrained(ckpt_path, **kwargs)`` (``auto_class`` defaults to
      ``AutoModelForCausalLM``); on a distributed run every rank loads the whole model, onto its own
      GPU unless ``device_map`` is passed or ``init_quantized_weights`` places it.

    A refusal on any rank raises on every rank, before the load. The plan is recorded on the model
    (:func:`~modelopt.torch.utils.distributed.set_distribution_plan`) for calibration and export, so
    :func:`~modelopt.torch.utils.fsdp2_utils.fsdp2_wrap` refuses it: to shard a model yourself,
    load it with ``from_pretrained``. :doc:`/guides/_distributed_loading` has the routing in full.
    Around the load:

    * A Hub model ID is made local first (:func:`ensure_local_checkpoint`, which takes the
      ``revision``, ``token``, ``cache_dir`` and ``local_files_only`` ``kwargs``): the export reads
      the source checkpoint from disk. Under ``torch.distributed`` every rank must call this. The
      config read, a whole-model load and the expert-parallel load still take all but
      ``revision``: an ``auto_map`` entry can name custom code in another Hub repo, which
      Transformers fetches with them. The FSDP2 load builds the model with ``from_config``, which
      takes none. A ``subfolder`` is part of where the checkpoint is: the config, the loading hook
      and the record below read it, as the load does.
    * The model type's loading hook runs
      (:func:`~modelopt.torch.models.hf.prepare_model_for_loading`), e.g. to keep the MTP head a
      Nemotron-H checkpoint carries. ``model_type`` selects it; when omitted, the type of the
      ``config`` passed for the load, else of the checkpoint's config. A sharded load cannot run
      it, so it refuses a checkpoint the hook would build modules for; a plan left to decide
      loads such a checkpoint whole.
    * The checkpoint tensors the model has no parameter for are recorded
      (:func:`record_unplaced_source_keys`), so the export carries them over unchanged. The model
      is returned alone: ``output_loading_info=True`` is refused. So is a ``variant``: the record
      and the export read the checkpoint's default weight files.
    """
    # Importing modelopt.torch.models registers every model spec; only callers of this need them.
    from modelopt.torch.models.hf import prepare_model_for_loading

    # A launch whose processes set no group up (hf_ptq without --use_fsdp2): each loads alone.
    alone = dist.is_distributed_launch() and not dist.is_initialized()
    if alone and isinstance(distribution, DistributionPlan) and distribution.world_size > 1:
        raise RuntimeError(
            f"{distribution!r} is for {distribution.world_size} ranks, whose process group this "
            f"{os.environ['WORLD_SIZE']}-rank launch has not set up; load inside distributed_run(), "
            "which sets it up."
        )
    if alone and isinstance(distribution, DistributionPlan) and _route(distribution) is not None:
        # One rank cannot set the launch's group up, and a one-rank plan is no plan for the launch.
        launch = os.environ["WORLD_SIZE"]
        raise RuntimeError(
            f"The {_route(distribution)} load shards through this {launch}-rank launch's process "
            "group, which is not set up; load inside distributed_run(), which sets it up, with a "
            f"plan for the launch: DistributionPlan({launch}, dense='fsdp')."
        )
    if alone and distribution is None:
        # Knobs asking to shard over the launch are refused, as is a value that is no EP degree.
        ep, world = _ep_degree(None), int(os.environ["WORLD_SIZE"])
        asked = [f"MODELOPT_EP_DEGREE={env.ep_degree()}"] if ep != "auto" and ep > 1 else []
        if _dense_from_env(world) == "fsdp":
            asked.append(f"MODELOPT_FSDP_SIZE={env.fsdp_size()}")
        if asked:
            raise RuntimeError(
                f"{' and '.join(asked)} ask to shard the model over this "
                f"{os.environ['WORLD_SIZE']}-rank launch, whose process group is not set up; load "
                "inside distributed_run(), which sets it up."
            )
    # None is these options' own default: passed explicitly, it is no option to refuse.
    for name in ("config", "variant", "hf_config"):
        if name in kwargs and kwargs[name] is None:
            del kwargs[name]
    # The config to load with, or, as from_pretrained also takes it, a path to read it from.
    config = kwargs.get("config")
    config = config if isinstance(config, (PretrainedConfig, str, os.PathLike)) else None

    def handed() -> DistributionPlan | None:
        if distribution is None:
            return None
        if not isinstance(distribution, DistributionPlan):
            raise TypeError(f"distribution={distribution!r}: expected a DistributionPlan or None.")
        _route(distribution)
        return distribution

    # Every rank loads rank 0's distribution, which rank 0 checks before it sends it.
    plan = handed() if alone else dist.broadcast_from("distribution", handed)
    hub_options = {
        k: kwargs.pop(k) for k in ("token", "cache_dir", "local_files_only") if k in kwargs
    }
    revision = {"revision": kwargs.pop("revision")} if "revision" in kwargs else {}
    decided = plan is None and dist.size() > 1
    # Each rank checks its own arguments; a refusal on one fails every rank before the fetch.
    with _refused_together("load arguments", alone):
        if decided:
            # Parsed in this check, a knob one rank cannot parse fails every rank.
            _ep_degree(None)
        if kwargs.pop("output_loading_info", False):
            raise ValueError(
                "load_pretrained returns the model alone and does not take "
                "output_loading_info=True; the checkpoint tensors the model has no parameter for "
                "are recorded on it instead (see record_unplaced_source_keys)."
            )
        if kwargs.get("variant") is not None:
            raise ValueError(
                f"load_pretrained does not take variant={kwargs['variant']!r}: the checkpoint "
                "tensors the model has no parameter for are recorded from, and carried into the "
                "export from, the checkpoint's default weight files."
            )
        if config is not None and "hf_config" in kwargs:
            raise TypeError("config and hf_config both name the config to load with; pass one.")
        if "hf_config" in kwargs and (plan is None or _route(plan) is None):
            # Only a sharded load builds from hf_config, so it needs the plan it came with.
            raise TypeError(
                "hf_config is the config resolve_distribution_plan returned with a plan that "
                "shards the model: pass that plan as distribution=, or pass config= to have the "
                "plan decided from your config."
            )
        if plan is not None and _route(plan) is not None:
            # A config passed becomes the load's hf_config; subfolder is where the checkpoint is.
            _refuse_sharded_load_options(
                _route(plan),
                auto_class,
                {
                    k: v
                    for k, v in kwargs.items()
                    if k != "subfolder" and not (k == "config" and config is not None)
                },
                decided=False,
            )
    # Rank 0 fetches the checkpoint; a rank that cannot see it then fails every rank.
    with _refused_together("checkpoint fetch", alone):
        _, ckpt_path = ensure_local_checkpoint(ckpt_path, **revision, **hub_options)
        if config is not None and not isinstance(config, PretrainedConfig):
            # Read as the load reads it, so the plan and the loading hook follow the model's config.
            trust = kwargs.get("trust_remote_code", False)
            config = _read_config(config, auto_class, trust, **hub_options)
    subfolder = kwargs.pop("subfolder", None)
    if subfolder:
        ckpt_path = os.path.join(ckpt_path, subfolder)
    trust_remote_code = kwargs.get("trust_remote_code", False)
    hf_config = kwargs.get("hf_config")
    if decided:
        # The fetch checked the checkpoint's root, not the subfolder joined to it since: a rank that
        # cannot see that fails every rank here, before any rank reads its config below.
        with _refused_together("checkpoint subfolder", alone):
            if not os.path.isdir(ckpt_path):
                raise RuntimeError(
                    f"The checkpoint's subfolder {subfolder!r} is at {ckpt_path}, which this rank "
                    "cannot see. Put the checkpoint on storage shared by every node."
                )
        # A config with a blank type loads by the checkpoint's hook, read below in any case: read
        # it before planning, so the plan follows that hook too. As the read may run the
        # checkpoint's code, in a step of its own that every rank takes, once the fetch has failed
        # every rank or none.
        with _refused_together("loading hook", alone):
            chosen = hf_config if hf_config is not None else config
            blank_type = chosen is not None and not getattr(chosen, "model_type", None)
            if model_type is None and blank_type:
                model_type = _read_config(
                    ckpt_path, auto_class, trust_remote_code, **hub_options
                ).model_type
        plan, hf_config = resolve_distribution_plan(
            ckpt_path,
            config=config,
            auto_class=auto_class,
            trust_remote_code=trust_remote_code,
            model_type=model_type,
            **hub_options,
        )
        # Each rank builds rank 0's plan by its own loading hook, which alone builds an MTP head:
        # ranks that differ on it would hold different models under one plan, and wait in
        # collectives the others never join. Refused on every rank before any weight loads.
        hook = model_type if model_type is not None else getattr(hf_config, "model_type", "") or ""
        dist.all_reduce("MTP head agreed", lambda: _builds_mtp(hook, ckpt_path), _one_mtp_build)
        if _route(plan) is not None:
            kwargs.setdefault("hf_config", hf_config)
    elif plan is None:
        # One rank holds the whole model, whatever the model: there is nothing to decide or read.
        plan = DistributionPlan()
    route = _route(plan)
    # Each rank reads the config itself, so a refusal of it fails every rank before the load.
    with _refused_together("load checks", alone):
        # Options only the FSDP2 load takes would reach from_pretrained, which has no use for them.
        if route is None:
            for name, nothing in _ASKS_NOTHING.items():
                if name in kwargs and kwargs[name] in nothing:
                    del kwargs[name]
        if route is None and (sharded := sorted(set(kwargs) & _FSDP2_ONLY)):
            raise TypeError(
                f"{sharded} only apply to the FSDP2 load, but {plan!r} gives every rank the whole "
                "model; pass a plan with dense='fsdp' to shard it."
            )
        # As do the options only the expert-parallel load takes, but for one passed as None, which
        # asks nothing of either load: its default holds, rather than None read as False.
        for name in _EP_ONLY_LOAD_OPTIONS:
            if name in kwargs and kwargs[name] is None:
                del kwargs[name]
        if route is None and (sharded := sorted(set(kwargs) & _EP_ONLY_LOAD_OPTIONS)):
            raise TypeError(
                f"{sharded} only apply to the expert-parallel load, but {plan!r} gives every rank "
                "the whole model; pass a plan with ep_size > 1 to shard an MoE's routed experts."
            )
        # Whether the decision chose this sharded layout with nothing asking for it: by rank 0's GPU
        # memory for the FSDP2 load, by the model's routed experts for the expert-parallel one.
        measured = decided and (
            (route == _FSDP2 and _dense_from_env(plan.world_size) == "auto")
            or (route == _EXPERT_PARALLEL and _ep_degree(None) == "auto")
        )
        # Whether hf_config is prepared by the model's spec: handed in with its plan, it is; read or
        # copied here, the expert-parallel load prepares it, once its own checks pass.
        prepared = True
        if route is not None and config is not None:
            # The sharded load builds from hf_config, a copy, as building writes to the config.
            del kwargs["config"]
            if "hf_config" not in kwargs:
                kwargs["hf_config"] = copy.deepcopy(config)
                prepared = False
        if model_type is None:
            # The load uses the config passed for it, if any, so the loading hook follows that one.
            if route is not None and hf_config is None and config is None:
                # A sharded load builds from the checkpoint's config too: read it once, for both.
                hf_config = AutoConfig.from_pretrained(
                    ckpt_path, trust_remote_code=trust_remote_code, **hub_options
                )
                kwargs["hf_config"] = hf_config
                prepared = False
            chosen = hf_config if hf_config is not None else config
            model_type = getattr(chosen, "model_type", None) or (
                _read_config(ckpt_path, auto_class, trust_remote_code, **hub_options).model_type
            )
        load_kwargs = (
            {}
            if route is None
            else _sharded_load_kwargs(
                route,
                plan,
                ckpt_path,
                auto_class,
                model_type,
                kwargs,
                hub_options,
                decided,
                measured,
                prepared=prepared,
            )
        )
    if route is not None:
        model = _load_sharded(route, ckpt_path, load_kwargs)
        # A sharded load finds the unplaced keys while it places the weights.
        keys = model._modelopt_unplaced_source_keys
    else:
        auto_class = auto_class or AutoModelForCausalLM
        # No collective runs here, so a rank failing alone, placing or loading the model, would
        # leave the others in the next one.
        with _refused_together("whole-model load", alone):
            # init_quantized_weights computes the device map itself, and refuses one it is passed.
            spread = plan.world_size > 1 and not _init_quantized_weights()
            if spread and (index := _own_gpu_index()) is not None:
                # Each rank takes the whole model onto its own GPU: under "auto", every rank's
                # accelerate could pick the same idle GPU.
                kwargs.setdefault("device_map", {"": f"cuda:{index}"})
            elif spread and "device_map" not in kwargs:
                # This rank says so itself: rank 0 may have a GPU of its own, and nothing to say.
                warnings.warn(
                    f"Rank {dist.rank()} has no GPU of its own: it sees "
                    f"{torch.cuda.device_count()} GPU(s) as local rank {dist.local_rank()}, so it "
                    "loads the whole model where from_pretrained places it without a device_map, "
                    "on the CPU.",
                    stacklevel=2,
                )
            whole = None if auto_class in (AutoModel, AutoModelForCausalLM) else auto_class
            with (
                contextlib.nullcontext() if _tracks_used_conversions() else _CONVERSION_HOOK_LOCK,
                prepare_model_for_loading(
                    model_type, ckpt_path, trust_remote_code, model_class=whole
                ),
                _flagging_used_conversions() as matched,
            ):
                model = auto_class.from_pretrained(ckpt_path, **hub_options, **kwargs)
        keys = None
        if matched is not None and getattr(model, "_weight_conversions", None):
            # A Transformers without was_used kept every conversion; keep the ones the load used.
            model._weight_conversions = _used_conversions(model._weight_conversions, matched)
    set_distribution_plan(model, plan)
    unplaced = record_unplaced_source_keys(model, ckpt_path, keys)
    if unplaced:
        print_rank_0(
            f"{len(unplaced)} checkpoint tensor(s) the model has no parameter for "
            f"(e.g. {unplaced[0]}); the export will carry them over unchanged."
        )
    return model


def get_tokenizer(ckpt_path, trust_remote_code=False, **kwargs) -> PreTrainedTokenizerBase:
    """Load the checkpoint's tokenizer; one without a pad token pads with its EOS token."""
    print_rank_0(f"Initializing tokenizer from {ckpt_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        ckpt_path, trust_remote_code=trust_remote_code, **kwargs
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    assert tokenizer.pad_token is not None, f"Pad token for {ckpt_path} cannot be set!"

    return tokenizer


def _unpack_compressed_linear_weights(model, ckpt_path=None):
    """Hybrid restoration: restores BF16 layers and fixes expert metadata.

    1. BF16 layers (vision, lm_head) are restored from checkpoint and marked non-compressed.
    2. INT4 experts stay compressed in HBM to save memory (decompressed on-the-fly).
    3. Metadata (weight_shape) is fixed to avoid decompression errors.
    """
    try:
        from compressed_tensors.linear.compressed_linear import CompressedLinear
        from compressed_tensors.quantization import QuantizationStatus
    except ImportError:
        return

    if ckpt_path is None:
        ckpt_path = getattr(model.config, "_name_or_path", None)
    if not ckpt_path:
        return

    def _resolve_file(filename):
        local = os.path.join(ckpt_path, filename)
        return local if os.path.exists(local) else None

    # Load non-expert weights and metadata from safetensors
    checkpoint_weights = {}
    index_file = _resolve_file("model.safetensors.index.json")
    if index_file:
        with open(index_file) as f:
            index = json.load(f)
        st_filenames = list(set(index.get("weight_map", {}).values()))
    else:
        st_filenames = ["model.safetensors"]

    for fname in st_filenames:
        sf_path = _resolve_file(fname)
        if sf_path is None:
            continue
        with safe_open(sf_path, framework="pt") as f:
            for key in f.keys():  # noqa: SIM118 - safe_open is not iterable
                if ".mlp.experts." not in key or "weight_shape" in key:
                    checkpoint_weights[key] = f.get_tensor(key)

    # Hybrid restoration
    for name, module in model.named_modules():
        if not isinstance(module, CompressedLinear):
            continue

        with torch.no_grad():
            target_device = next(module.parameters()).device

            # CASE A: Real BF16 weight exists (vision, lm_head)
            if f"{name}.weight" in checkpoint_weights:
                w = checkpoint_weights[f"{name}.weight"].to(target_device)
                module._parameters.pop("weight", None)
                module._buffers.pop("weight", None)
                module.__dict__.pop("weight", None)
                param = torch.nn.Parameter(w, requires_grad=False)
                module._parameters["weight"] = param
                module.__dict__["weight"] = param
                module.quantization_status = QuantizationStatus.FROZEN
                logger.debug("Restored BF16 layer: %s", name)

            # CASE B: Expert (stay compressed, fix metadata)
            elif f"{name}.weight_shape" in checkpoint_weights:
                ws = checkpoint_weights[f"{name}.weight_shape"]
                if f"{name}.weight_packed" in checkpoint_weights:
                    module.weight_packed = checkpoint_weights[f"{name}.weight_packed"].to(
                        torch.int32
                    )
                module._parameters.pop("weight", None)
                module._buffers.pop("weight", None)
                module.__dict__.pop("weight", None)
                shape_param = torch.nn.Parameter(ws.to(torch.int32), requires_grad=False)
                module._parameters.pop("weight_shape", None)
                module.__dict__.pop("weight_shape", None)
                module._parameters["weight_shape"] = shape_param
                module.__dict__["weight_shape"] = shape_param

    # Ensure compressed experts do not carry a stale weight attribute
    for name, module in model.named_modules():
        if not isinstance(module, CompressedLinear):
            continue
        if getattr(module, "quantization_status", None) != QuantizationStatus.COMPRESSED:
            continue
        module._parameters.pop("weight", None)
        module._buffers.pop("weight", None)
        module.__dict__.pop("weight", None)


def _resolve_init_config(hf_config, auto_model_module, ckpt_path, config_kwargs):
    """Re-derive a built-in config for a remote-code config used with a built-in model class.

    The re-derived config matches the model definition's version; otherwise ``hf_config`` is kept.
    """
    if auto_model_module in [AutoModelForCausalLM, AutoModel]:
        return hf_config
    if not type(hf_config).__module__.startswith("transformers_modules"):
        return hf_config
    builtin_config_kwargs = {k: v for k, v in config_kwargs.items() if k != "trust_remote_code"}
    try:
        return AutoConfig.from_pretrained(ckpt_path, **builtin_config_kwargs)
    except Exception as e:
        warnings.warn(
            f"Could not re-derive a built-in config for {ckpt_path} ({e}); using the "
            "remote-code config for device-map inference."
        )
        return hf_config


def _get_config_dtype(config):
    config_dtype = (
        getattr(config, "dtype", None) or getattr(config, "torch_dtype", None) or torch.bfloat16
    )
    if isinstance(config_dtype, str):
        config_dtype = getattr(torch, config_dtype)
    return config_dtype


def _apply_dtype_to_config(model_kwargs, config_dtype, dtype_kwarg, apply_config_dtype=False):
    model_kwargs = model_kwargs.copy()
    if dtype_kwarg == "torch_dtype":
        model_kwargs["torch_dtype"] = config_dtype
        model_kwargs.pop("dtype", None)
    elif apply_config_dtype:
        model_kwargs["dtype"] = config_dtype
    return model_kwargs


def _fmt_max_memory(max_memory: dict) -> str:
    """Format a ``{device: bytes}`` budget dict into a human-readable string."""
    parts = []
    for key in sorted(max_memory.keys(), key=lambda k: (isinstance(k, str), k)):
        val = max_memory[key]
        label = f"{val / 1024**3:.1f} GiB" if isinstance(val, int) else str(val)
        key_str = f"GPU {key}" if isinstance(key, int) else str(key)
        parts.append(f"  {key_str}: {label}")
    return "\n".join(parts)


def get_model(
    ckpt_path,
    device="cuda",
    gpu_mem_percentage=0.8,
    trust_remote_code=False,
    use_seq_device_map=False,
    attn_implementation=None,
    experts_implementation=None,
    offload_folder=None,
    max_cpu_memory_gb=None,
    max_gpu_memory_gb=None,
    distribution: DistributionPlan | None = None,
):
    """Load the whole model at ``ckpt_path`` on ``device``, for calibration.

    A single process spreads the model over its GPUs; each rank of a data-parallel
    ``distribution`` holds its own copy on ``device``, which names its GPU. A plan that shards the
    model is refused: :func:`load_pretrained` loads it.

    Args:
        gpu_mem_percentage: The share of each GPU's memory the load may use where a map is sized
            over the node's GPUs: under ``use_seq_device_map``, with ``offload_folder``, or for a
            model that does not fit. A rank's pinned copy ignores it.
        use_seq_device_map: Fill the GPUs in order rather than balance the model over them. A
            model's PTQ spec may turn it on; a rank's pinned copy refuses it.
        experts_implementation: The MoE experts implementation to load, e.g. ``"eager"``;
            ``None`` leaves the choice to transformers.
        offload_folder: Where the weights beyond the GPU and CPU budgets stream from. The
            dense general load requires this if automatic placement needs disk. The speculative,
            pack-quantized and MXFP4 load paths ignore it, with a warning.
        max_cpu_memory_gb: The host-memory budget in GiB, read only with ``offload_folder``.
        max_gpu_memory_gb: Each GPU's budget in GiB, in place of ``gpu_mem_percentage``, read
            only with ``offload_folder``.
    """
    # Only callers of this need accelerate, an optional dependency, as for build_meta_causal_lm.
    from accelerate import init_empty_weights
    from accelerate.utils import get_max_memory

    # Importing modelopt.torch.models registers every model spec; only callers of this need them.
    from modelopt.torch.models import get_ptq_spec, hf_model_type
    from modelopt.torch.models.hf import prefers_bundled_code, prepare_model_for_loading

    print_rank_0(f"Initializing model from {ckpt_path}")
    # The plan to load the whole model by on every rank; a single process's by default. Only a plan
    # the caller gave reaches load_pretrained: without one it decides itself as before, and refuses
    # MODELOPT_* knobs asking to shard over a launch whose process group is not set up.
    plan = distribution or DistributionPlan()
    if plan.is_expert_parallel or plan.is_fsdp_dense:
        raise ValueError(
            f"{plan!r} shards the model over the ranks, but get_model loads the whole model on "
            "every rank: load it with load_pretrained."
        )
    routing = {} if distribution is None else {"distribution": distribution}

    _disk_offload = offload_folder is not None
    if _disk_offload and max_cpu_memory_gb is None:
        warnings.warn(
            "offload_folder is set but max_cpu_memory_gb is not specified. "
            "CPU memory usage during model load will be unbounded. "
            "Pass max_cpu_memory_gb to cap CPU usage.",
            UserWarning,
        )

    # Under torchrun each rank asks for its own "cuda:<local_rank>". Do not fall through to "auto":
    # accelerate runs its placement heuristic INDEPENDENTLY in every rank, and on a node whose GPUs
    # are all idle every rank scores them identically and picks the SAME card. All ranks' weights,
    # and with them every quantizer's _amax buffer, then live on one GPU; the first NCCL collective
    # binds the whole data-parallel group to that single device and aborts with "Duplicate GPU
    # detected : rank 1 and rank 0 both on CUDA device ...". Every load path below honours the pin
    # except those that load with no device map (a spec's ``no_auto_device_map`` or
    # ``no_device_map``): each rank builds a whole copy in host memory and only then moves it to
    # its own GPU, so the node needs one host copy per rank.
    # A dense model too large to replicate per rank wants --use_fsdp2, not "auto" sharding: under
    # data-parallel calibration each rank must own its own GPU. A single process keeps "auto".
    # hf_ptq hands in its run's torch.device, which never equals a string such as "cpu".
    on_cpu = torch.device(device).type == "cpu"
    if plan.world_size > 1 and not on_cpu and ":" not in str(device):
        raise ValueError(
            f"{plan!r} has each rank hold its own copy of the model on its own GPU, but "
            f"device={device!r} names no GPU index; pass the rank's own GPU, cuda:<local_rank>."
        )
    pinned = {"": str(device)} if not on_cpu and plan.world_size > 1 else None
    device_map = "cpu" if on_cpu else pinned or "auto"

    # Prepare config kwargs for loading
    config_kwargs = {"trust_remote_code": trust_remote_code} if trust_remote_code else {}

    # Load config once and handle VL model detection
    try:
        hf_config = AutoConfig.from_pretrained(ckpt_path, **config_kwargs)
    except Exception as e:
        raise RuntimeError(f"Failed to load model configuration from {ckpt_path}") from e
    ptq = get_ptq_spec(hf_model_type(hf_config))
    if ptq.no_auto_device_map is not None:
        print_rank_0(f"Loading without an automatic device map: {ptq.no_auto_device_map}.")
        device_map = None
    if attn_implementation is not None:
        config_kwargs["attn_implementation"] = attn_implementation

    # Note: Forcibly converting the model precision between bf16 and fp16 may introduce accuracy drop
    model_kwargs = config_kwargs.copy()
    model_kwargs.setdefault("dtype", "auto")
    # Only when asked, on every load below: an explicit None is a value transformers stores.
    experts_kwargs = (
        {} if experts_implementation is None else {"experts_implementation": experts_implementation}
    )
    model_kwargs.update(experts_kwargs)

    # Multi-GPU only: a single GPU cannot split what is tied, and sequential would needlessly cap
    # max_memory there.
    if (
        not pinned
        and not on_cpu
        and torch.cuda.device_count() > 1
        and ptq.sequential_device_map is not None
    ):
        print_rank_0(f"Using device_map='sequential': {ptq.sequential_device_map}.")
        use_seq_device_map = True

    if use_seq_device_map and pinned:
        raise ValueError(
            f"--use_seq_device_map spreads one model over every GPU, but each rank of this run "
            f"holds its own copy on its own GPU ({device}). Drop it, or shard the model with "
            "--use_fsdp2."
        )
    if use_seq_device_map:
        device_map = "sequential"
        # If we use sequential, set max_memory limit to ensure that the model does not occupy the full GPU
        max_memory = get_max_memory()
        max_memory = {
            key: value * gpu_mem_percentage if isinstance(key, int) else value
            for key, value in max_memory.items()
        }
        model_kwargs["max_memory"] = max_memory

    if ptq.no_device_map is not None:
        print_rank_0(f"Loading without a device map: {ptq.no_device_map}.")
        device_map = None

    # Only the general load path below threads max_memory/offload_folder into
    # from_pretrained; the specialized loaders build their own calls.
    if _disk_offload and (
        is_speculative_config(hf_config)
        or _ckpt_is_pack_quantized(hf_config)
        or _ckpt_quant_method(hf_config) == "mxfp4"
    ):
        warnings.warn(
            "offload_folder is ignored for speculative, pack-quantized, and MXFP4 "
            "checkpoints: these use dedicated load paths that cannot offload. The model "
            "will be loaded fully resident.",
            UserWarning,
        )

    if is_speculative_config(hf_config):
        model = load_pretrained(
            ckpt_path,
            AutoModelForCausalLM,
            model_type=hf_config.model_type,
            **routing,
            device_map=device_map,
            **model_kwargs,
        )
    elif _ckpt_is_pack_quantized(hf_config):
        # Imported here: the HF quantization plugin loads under import_plugin, so a release it
        # cannot load leaves this module's other loaders working; only this load path needs it.
        from modelopt.torch.quantization.plugins.huggingface import patch_compressed_linear_loading

        # A spec's request for no device map holds here too, as on the general path: the model
        # then moves whole to ``device`` below.
        packed_map = None if device_map is None else "cpu" if on_cpu else pinned or "auto"
        with patch_compressed_linear_loading():
            model = load_pretrained(
                ckpt_path,
                AutoModelForCausalLM,
                model_type=hf_config.model_type,
                **routing,
                device_map=packed_map,
                trust_remote_code=trust_remote_code,
                dtype="auto",
                **experts_kwargs,
            )
    elif _ckpt_quant_method(hf_config) == "mxfp4":
        # Native MXFP4 checkpoints (e.g. openai/gpt-oss-*) must be dequantized to
        # plain BF16 experts (``GptOssExperts``) so ModelOpt can insert and export
        # quantizers: the packed-kernel experts wrapper (``Mxfp4GptOssExperts``,
        # used when the optional ``kernels`` package is present) is not supported by
        # the unified HF export. Force dequantization regardless of whether
        # ``kernels`` is installed.
        # Load with a *sequential* device map (not "auto"): the MXFP4->BF16 dequant
        # runs inside Transformers' threaded weight loader, and an "auto"/balanced
        # split across multiple GPUs trips a CUDA illegal-memory access during dequant
        # materialization. Sequential keeps each shard's dequant on a single device
        # (the whole model lands on one GPU when it fits there).
        model_kwargs["quantization_config"] = Mxfp4Config(dequantize=True)
        model = load_pretrained(
            ckpt_path,
            AutoModelForCausalLM,
            model_type=hf_config.model_type,
            **routing,
            device_map="cpu" if on_cpu else pinned or "sequential",
            **model_kwargs,
        )
    else:
        if not hf_config.architectures:
            raise ValueError(f"Model config at {ckpt_path} has no architectures defined")
        architecture = hf_config.architectures[0]

        # Use the checkpoint's bundled code when the model plugin says the built-in class can't
        # represent it (dense Nemotron-H on Transformers 5.5, whose built-in class is MoE-only) or
        # is the wrong one for it (a DeepSeek architecture).
        use_bundled_code = (
            trust_remote_code
            and hasattr(transformers, architecture)
            and prefers_bundled_code(hf_config.model_type, hf_config, ckpt_path, config_kwargs)
        )

        if not hasattr(transformers, architecture) or use_bundled_code:
            if not hasattr(transformers, architecture):
                warnings.warn(
                    f"Architecture {architecture} not found in transformers: {transformers.__version__}. "
                    "Falling back to AutoModelForCausalLM (or AutoModel for non-causal architectures)."
                )
            assert trust_remote_code, (
                "Please set trust_remote_code to True if you want to use this architecture"
            )

            # Use AutoModelForCausalLM for causal LMs, AutoModel for encoder-decoder models
            if getattr(hf_config, "is_encoder_decoder", False):
                auto_model_module = AutoModel
            else:
                auto_model_module = AutoModelForCausalLM
            from_config = auto_model_module.from_config
        else:
            auto_model_module = getattr(transformers, architecture)
            from_config = auto_model_module._from_config

        config_for_init = _resolve_init_config(
            hf_config, auto_model_module, ckpt_path, config_kwargs
        )

        # Retained placement must use the dtype from_pretrained will actually load.
        # With no config dtype, Transformers derives it from checkpoint metadata on meta.
        with dist.fail_together("model placement dtype"):
            if (
                not _disk_offload
                and not pinned
                and device_map not in (None, "cpu")
                and ptq.dtype_kwarg == "dtype"
                and getattr(config_for_init, "dtype", None) is None
                and getattr(config_for_init, "torch_dtype", None) is None
                and _ckpt_quant_method(hf_config, ckpt_path) is None
            ):
                checkpoint_files, metadata = hf_modeling_utils._get_resolved_checkpoint_files(
                    ckpt_path,
                    variant=None,
                    gguf_file=None,
                    use_safetensors=None,
                    user_agent=None,
                    transformers_explicit_filename=getattr(
                        config_for_init, "transformers_weights", None
                    ),
                    is_remote_code=type(config_for_init).__module__.startswith(
                        "transformers_modules"
                    ),
                )
                config_for_init, _ = hf_modeling_utils._get_dtype(
                    "auto", checkpoint_files, config_for_init, metadata, None, weights_only=True
                )

        with (
            prepare_model_for_loading(
                hf_config.model_type,
                ckpt_path,
                trust_remote_code,
                model_class=(
                    None
                    if auto_model_module in (AutoModel, AutoModelForCausalLM)
                    else auto_model_module
                ),
            ),
            init_empty_weights(include_buffers=True),
        ):
            # When computing the device_map, assuming bfloat16 precision by default,
            # unless specified by the hf_config.
            config_dtype = _get_config_dtype(config_for_init)
            model_kwargs2 = _apply_dtype_to_config(
                model_kwargs, config_dtype, ptq.dtype_kwarg, apply_config_dtype=True
            )
            if auto_model_module not in [AutoModelForCausalLM, AutoModel]:
                model_kwargs2.pop("trust_remote_code", None)
            model_kwargs2.pop("max_memory", None)
            model = from_config(config_for_init, **model_kwargs2)

        # The loader can broadcast a rank-0 plan its peers were not passed as input.
        # Every rank must join the placement guard before entering that broadcast.
        with dist.fail_together("model placement"):
            max_memory = get_max_memory()

            if _disk_offload:
                for _k in max_memory:
                    if isinstance(_k, int):
                        if max_gpu_memory_gb is not None:
                            max_memory[_k] = int(max_gpu_memory_gb * 1024**3)
                        else:
                            max_memory[_k] = int(max_memory[_k] * gpu_mem_percentage)
                if max_cpu_memory_gb is not None:
                    max_memory["cpu"] = int(max_cpu_memory_gb * 1024**3)
                model_kwargs["max_memory"] = max_memory
                print_rank_0(
                    "Disk-offload mode enabled. "
                    f"Memory budgets: {_fmt_max_memory(max_memory)}\n"
                    f"Offload folder: {offload_folder}\n"
                    "Weights exceeding GPU+CPU budgets will be streamed from disk."
                )
            elif (
                not pinned
                and device_map not in (None, "cpu")
                and _ckpt_quant_method(hf_config, ckpt_path) != "bitsandbytes"
            ):
                # Native bitsandbytes loading sizes converted weights; a dense meta map is not valid.
                # A pinned copy goes onto its rank's GPU whole, by a map that ignores max_memory: sizing
                # it over the node's GPUs would print a limit the load does not apply.
                # Use the loader's reserve and no-split policy, then keep its decision: a second
                # automatic placement can change as memory availability changes between the calls.
                inferred_device_map = hf_modeling_utils._get_device_map(
                    model, device_map, model_kwargs.get("max_memory"), None
                )
                if "cpu" in inferred_device_map.values() and "max_memory" not in model_kwargs:
                    for _device in max_memory:
                        if isinstance(_device, int):
                            max_memory[_device] *= gpu_mem_percentage

                    print_rank_0(
                        "Model does not fit to the GPU mem. "
                        f"We apply the following memory limit for calibration: \n{max_memory}\n"
                        "If you hit GPU OOM issue, please adjust `gpu_mem_percentage` or "
                        "reduce the calibration `batch_size` manually."
                    )
                    model_kwargs["max_memory"] = max_memory
                    inferred_device_map = hf_modeling_utils._get_device_map(
                        model, device_map, max_memory, None
                    )

                if "disk" in inferred_device_map.values():
                    raise ValueError(
                        "Automatic model placement requires disk offload, but offload_folder was "
                        "not provided. Free device memory or configure offload_folder and explicit "
                        "memory budgets before loading. "
                        f"Available memory before placement: {_fmt_max_memory(max_memory)}."
                    )
                device_map = inferred_device_map

        model_kwargs2 = _apply_dtype_to_config(model_kwargs, config_dtype, ptq.dtype_kwarg)
        if _disk_offload:
            model_kwargs2["offload_folder"] = offload_folder
        model = load_pretrained(
            ckpt_path,
            auto_model_module,
            model_type=hf_config.model_type,
            **routing,
            device_map=device_map,
            **model_kwargs2,
        )
    model.eval()

    # If device_map was disabled (None), manually move model to target device. Before unpacking:
    # the unpacking puts each weight on its module's device, so it lands where the model runs.
    if device_map is None and not on_cpu:
        print_rank_0(f"Moving model to {device} device...")
        model = model.to(device)

    if _ckpt_is_pack_quantized(hf_config):
        _unpack_compressed_linear_weights(model, ckpt_path)

    if torch.device(device).type == "cuda" and not _is_model_on_gpu(model):
        # A print, as in the example: a warning filter set to raise would raise on rank 0 alone.
        print_rank_0(
            "Warning: Some parameters are not on a GPU. Calibration can be slow or hit OOM"
        )

    return model


def _is_model_on_gpu(model) -> bool:
    """Returns if the model is fully loaded on GPUs."""
    return all("cuda" in str(param.device) for param in model.parameters())


def _fsdp2_wrap_modules(model: "torch.nn.Module") -> list["torch.nn.Module"]:
    """The blocks to FSDP2-wrap one by one: the language backbone's ``_no_split_modules`` blocks.

    Falls back to modelopt's decoder-layer detection. A VLM :func:`get_language_model_from_vl`
    recognizes is searched from its language backbone, so its vision blocks, which the language-only
    calibration never runs, are not wrapped; any other model is searched whole, so an unrecognized
    VLM's listed vision blocks are wrapped too. A model whose language backbone shows no blocks is
    refused.
    """

    def _boundaries(root: "torch.nn.Module") -> "list[torch.nn.Module] | None":
        ns = set(getattr(root, "_no_split_modules", None) or [])
        if ns:
            mods = [m for m in root.modules() if type(m).__name__ in ns]
            if mods:
                return mods
        layers = LayerActivationCollector.get_decoder_layers(root)
        return list(layers) if layers is not None else None

    # A recognized VLM -> only its language backbone's blocks (vision/audio unwrapped); else the whole model.
    lineage = get_language_model_from_vl(model)
    root = lineage[-1] if lineage else model
    mods = _boundaries(root)
    if mods:
        return mods
    raise RuntimeError(
        f"Could not determine FSDP2 wrap boundaries: {type(root).__name__} exposes no "
        "`_no_split_modules` and modelopt's decoder-layer auto-detection did not match. Provide a "
        "standard HF causal-LM / VLM checkpoint, or replicate the dense part (MODELOPT_FSDP_SIZE=1)."
    )


def _map_ckpt_keys_to_model(model: "torch.nn.Module", ckpt_keys, model_keys) -> dict:
    """Map each checkpoint key to the model ``state_dict`` key it feeds.

    Map each CHECKPOINT key to the built model's ``state_dict`` key it feeds, reproducing what
    ``from_pretrained`` resolves on load -- so a DCP by-name load fills the right tensors.

    Three passes per checkpoint key (first hit wins): (1) exact match (the common case); (2) the model's
    ``_checkpoint_conversion_mapping`` regexes if it carries any (first pattern that fires); (3) longest
    UNIQUE trailing-component match. Pass 3 covers the transformers>=5 VLM prefix-nesting
    (``model.layers.*`` checkpoint -> ``model.language_model.layers.*`` model, ``visual.*`` -> ``model.visual.*``)
    WITHOUT hard-coding it: the leaf path is preserved, so the ckpt key's component suffix uniquely locates
    the model key. Ambiguous (>1 candidate) or absent suffixes are left unmapped -> caught by the caller's
    coverage guard rather than mis-assigned.

    ``model_keys`` must be the WHOLE model's keys, even when only some of them will be loaded: a suffix is
    unique only if no other model key shares it, and the caller drops the mappings it does not load. Each
    model key takes at most one checkpoint key -- a later pass never maps onto a key an earlier pass
    claimed, and two checkpoint keys claiming one key in the same pass are both left unmapped. Otherwise a
    key the model has no place for (an MTP layer's ``model.layers.61.shared_head.norm.weight``, a layer a
    truncated model lacks) lands on ``model.norm.weight`` by suffix alone and overwrites it, with set order
    picking the winner.

    It does not resolve keys through :func:`_target_param`: a model built on meta has no record of what
    ``from_pretrained`` ran, and the stock mapping lacks a remote-code model's renames. The loader instead
    refuses a mapping that fills a tensor the model's load recorded as unplaced, which the export carries.
    """
    key_map: dict = {}
    remaining = set(ckpt_keys)

    def claim(hits: dict) -> None:
        claimed = set(key_map.values())
        for mk, cks in hits.items():
            if len(cks) == 1 and mk not in claimed:
                key_map[cks[0]] = mk
            remaining.difference_update(cks)

    # Pass 1: exact
    claim({ck: [ck] for ck in remaining if ck in model_keys})
    # Pass 2: model-declared regex conversion mapping (rare; e.g. leaf renames)
    conv = getattr(model, "_checkpoint_conversion_mapping", None) or {}
    if conv and remaining:
        compiled = [(re.compile(p), r) for p, r in conv.items()]
        hits: dict = defaultdict(list)
        for ck in remaining:
            mk = ck
            for rx, repl in compiled:
                mk, n = rx.subn(repl, mk)
                if n:
                    break
            if mk in model_keys:
                hits[mk].append(ck)
        claim(hits)
    # Pass 3: longest unique component-suffix match. Candidates only grow as the suffix shortens, so the
    # longest suffix with any candidate decides.
    if remaining:
        suffix_idx: dict = defaultdict(list)
        for mk in model_keys:
            comps = mk.split(".")
            for k in range(1, len(comps) + 1):
                cands = suffix_idx[tuple(comps[-k:])]
                if len(cands) < 2:  # only "exactly one candidate" is read below
                    cands.append(mk)
        hits = defaultdict(list)
        for ck in remaining:
            comps = ck.split(".")
            for k in range(len(comps), 0, -1):
                cands = suffix_idx.get(tuple(comps[-k:]))
                if cands:
                    if len(cands) == 1:
                        hits[cands[0]].append(ck)
                    break
        claim(hits)
    return key_map


def _copy_tied_values(kept: torch.Tensor, src: torch.Tensor, name: str) -> None:
    """Copy ``name``'s checkpoint values from ``src`` into ``kept``, the tied param that replaced it.

    The copy is local: plain tensors, or DTensors laid out alike (one mesh, the same placements), as
    FSDP2 shards tied params. Any other layout would need a redistribution and is refused instead.
    """
    alike = kept.shape == src.shape and (
        not (isinstance(kept, DTensor) or isinstance(src, DTensor))
        or (
            isinstance(kept, DTensor)
            and isinstance(src, DTensor)
            and kept.device_mesh == src.device_mesh
            and kept.placements == src.placements
        )
    )
    if not alike:
        raise RuntimeError(
            f"meta+DCP load: tie_weights replaced {name}, which the checkpoint filled, with a param "
            "laid out differently, so its values cannot be carried over"
        )
    with torch.no_grad():
        if isinstance(kept, DTensor):
            kept, src = kept.to_local(), src.to_local()
        kept.copy_(src)


def _meta_dcp_load(
    model: "torch.nn.Module",
    local_dir: str,
    device,
    *,
    load_names: set,
) -> None:
    """Materialize a meta-built model's ``load_names`` params and fill them through torch DCP.

    Each rank materializes the params on ``device`` and fills them from the HF safetensors via DCP's
    ``HuggingFaceStorageReader``.

    PLACEMENT is decided entirely by the CALLER, not here: ``dcp.load`` reads a FULL tensor into a plain
    (replicated) param and only the LOCAL SLICE into a ``Shard`` ``DTensor``. The EP hybrid ``fully_shard``-s
    its dense modules first, so each rank loads only its dense shard, and no full copy is made.

    ``load_names`` restricts the checkpoint load to those ``state_dict`` names -- the dense params in the EP
    hybrid, whose experts are ALREADY materialized by ``from_pretrained`` and must not be touched.

    Materialization is SELECTIVE (module-by-module, only where params are meta) so already-real params (EP
    experts) are never re-emptied. ``to_empty`` also re-empties BUFFERS (rotary ``inv_freq`` etc., + any the
    caller already loaded), so they are snapshotted and restored -- a params-only checkpoint load would
    otherwise leave them garbage and the calibration forward would drift (weights load fine but activation
    amax is wrong). Persistent buffers ``load_names`` names are (re)loaded from the checkpoint via DCP below.

    Every target param ends up filled -- from the checkpoint, by ``tie_weights`` with a param the
    checkpoint filled, or with the value it already had -- or the load fails: nothing is left as the
    uninitialized memory ``to_empty`` hands out. A rank failing before ``dcp.load`` fails every rank.
    """
    prepared: list[_MetaDcpPrepared] = []
    # Each rank reads the checkpoint, checks it and materializes its params itself: one failing must
    # fail every rank here, before the others enter dcp.load's collectives and wait there for it.
    dist.all_reduce(
        "the meta-DCP load's preparation",
        lambda: prepared.append(_meta_dcp_prepare(model, local_dir, device, load_names)),
        lambda _: None,
    )
    _meta_dcp_fill(model, prepared[0])


class _MetaDcpPrepared(NamedTuple):
    """What :func:`_meta_dcp_prepare` hands :func:`_meta_dcp_fill`, by name."""

    reader: HuggingFaceStorageReader
    load_sd: dict[str, torch.Tensor]
    full_sd: dict[str, torch.Tensor]
    want_params: set[str]
    mapped_names: set[str]
    emptied: set[str]
    kept_names: set[str]


def _meta_dcp_prepare(
    model: "torch.nn.Module", local_dir: str, device, load_names: set
) -> _MetaDcpPrepared:
    """:func:`_meta_dcp_load`'s checks and materialization, up to the state dict DCP fills."""
    # Read what the checkpoint holds before changing the model, so a refusal leaves it as it was.
    reader = HuggingFaceStorageReader(str(local_dir))
    ckpt_md = reader.read_metadata().state_dict_metadata
    ckpt_keys = set(ckpt_md)
    if not ckpt_keys:
        raise RuntimeError(
            f"meta+DCP load: the checkpoint at {local_dir} has NO tensors -- the resolved snapshot carries no "
            "safetensors (a config-only / incomplete HF revision; e.g. refs/main pointing at a weightless "
            "snapshot). Re-download the checkpoint or pass a complete local snapshot dir / pinned revision."
        )
    if isinstance(model, FSDPModule):
        raise RuntimeError(
            "meta+DCP load: the root module is fully_shard-ed. The load materializes module by module, "
            "so already-real params survive, which a root-sharded FSDP2 state does not take: shard the "
            "decoder layers only."
        )
    meta_buffers = sorted(n for n, b in model.named_buffers() if b.is_meta)
    if meta_buffers:
        raise RuntimeError(
            f"meta+DCP load: {len(meta_buffers)} buffer(s) are on meta, which a checkpoint of params "
            f"cannot fill (a non-persistent buffer is not in it): {meta_buffers[:3]}. Build the model "
            "with its buffers materialized, as accelerate's init_empty_weights does."
        )

    # ``dcp.load`` matches state_dict entries to checkpoint entries BY NAME, but a checkpoint's stored key
    # names can differ from the built model's ``state_dict`` names, and from_pretrained bridges the gap on
    # load. E.g. Qwen2.5-VL's checkpoint stores ``model.layers.*`` / ``visual.*`` while transformers>=5 nests
    # them as ``model.language_model.layers.*`` / ``model.visual.*`` -- a pure prefix-insertion with the leaf
    # path preserved, which the model carries no ``_checkpoint_conversion_mapping`` attribute for. A raw by-name
    # match would SILENTLY skip every renamed weight (they stay ``to_empty`` garbage -> a wrecked model that
    # only surfaces as a confusing downstream crash). Reproduce from_pretrained's result generically via
    # :func:`_map_ckpt_keys_to_model`: exact -> conversion-mapping regexes -> longest UNIQUE suffix.
    # (sharded or plain) params + persistent buffers; a DTensor's shape is its global one.
    model_shapes = {k: t.shape for k, t in model.state_dict().items()}
    target_names = set(load_names) & set(model_shapes)
    # {ckpt_key: model_key}, mapped against the WHOLE model and then cut to what this load fills: a suffix
    # unique among the targets alone can still belong to a key outside them (an expert's, when only the
    # dense part loads here).
    key_map = {
        ck: mk
        for ck, mk in _map_ckpt_keys_to_model(model, ckpt_keys, set(model_shapes)).items()
        if mk in target_names
    }
    # The export carries the checkpoint tensors the model has no parameter for over raw, as the load
    # that built the model recorded them (record_unplaced_source_keys): filling one here too would
    # write it twice, once quantized.
    carried = sorted(
        set(key_map) & set(getattr(model, "_modelopt_unplaced_source_keys", None) or ())
    )
    if carried:
        raise RuntimeError(
            f"meta+DCP load: {len(carried)} checkpoint tensor(s) map onto this model's params by name, "
            f"but its load recorded them as having no param, for the export to carry over raw: "
            f"{carried[:3]}. The two would write them twice."
        )
    # dcp.load refuses a checkpoint tensor whose shape is not its model tensor's only once to_empty has
    # re-emptied the model; refuse it while the model is untouched.
    mismatched = sorted(
        f"{ck} {tuple(ckpt_md[ck].size)} -> {mk} {tuple(model_shapes[mk])}"
        for ck, mk in key_map.items()
        if ckpt_md[ck].size != model_shapes[mk]
    )
    if mismatched:
        raise RuntimeError(
            f"meta+DCP load: {len(mismatched)} checkpoint tensor(s) differ in shape from the model "
            f"tensor they map onto, as when the model's config does not match the checkpoint: "
            f"{mismatched[:3]}"
        )
    # Build load_sd in the model's state_dict ORDER (identical on every rank) -- NOT key_map/set iteration
    # order, which is hash-randomized per process. dcp.load's collective load planner deadlocks if ranks
    # present the same keys in different orders, so a deterministic, rank-consistent order is required.
    inv = {mk: ck for ck, mk in key_map.items()}  # model_key -> ckpt_key (1:1 on model keys)
    mapped_names = set(key_map.values())
    # Fail fast, BEFORE the load, if the mapping left over half of the TARGET WEIGHT unloaded -- a key scheme
    # this path did not resolve. Weight by NUMEL, not param COUNT: a fused-expert MoE (Qwen3-MoE: per-expert
    # checkpoint -> grouped ``experts.gate_up_proj``/``down_proj`` model params DCP can't fuse) leaves only
    # ~2 params/layer unloaded but they are ~95% of the weight, so a count-based guard misses it. A smaller
    # shortfall can be tied weights, which ``tie_weights`` fills after the load; whatever it does not fill
    # fails there. Every alias of a tied param counts, as in unplaced_source_keys: the checkpoint can
    # store the one named_parameters() drops by default. Only meta params weigh in: one already real
    # keeps its value without a checkpoint tensor.
    want_params: set[str] = set()
    numel: dict[str, int] = {}
    for n, p in model.named_parameters(remove_duplicate=False):
        if n in target_names:
            want_params.add(n)
            if p.is_meta:
                numel[n] = p.numel()
    unloaded = numel.keys() - mapped_names
    total_nel = max(1, sum(numel.values()))
    unloaded_nel = sum(numel[n] for n in unloaded)
    if 2 * unloaded_nel > total_nel:
        raise RuntimeError(
            f"meta+DCP load: {len(unloaded)}/{len(numel)} meta params ({100 * unloaded_nel / total_nel:.0f}% "
            f"of their weight) matched no checkpoint key -- the checkpoint's key naming was not resolved "
            f"to this model's state_dict (exact + conversion-mapping + suffix match all missed), or it needs a "
            f"weight conversion DCP can't do (FUSED EXPERTS, split qkv, on-the-fly dequant). Unloaded e.g.: "
            f"{sorted(unloaded)[:5]}. Replicating the dense part (MODELOPT_FSDP_SIZE=1) loads it through "
            "from_pretrained instead."
        )
    loaded_bufs = mapped_names - {n for n, _ in model.named_parameters(remove_duplicate=False)}
    if loaded_bufs:
        warn_rank_0(
            f"meta+DCP load: loaded {len(loaded_bufs)} persistent buffer(s) from checkpoint: "
            f"{sorted(loaded_bufs)[:5]}"
        )
    # Snapshot real buffers (to_empty re-empties them), materialize params, restore buffers. Materialize
    # selectively, module by module, so the real experts are not re-emptied. That is safe only because no
    # root is fully_shard-ed: a per-module loop corrupts a ROOT-sharded FSDP state (its state_dict then
    # returns wrong keys).
    saved_buffers = {n: b.detach().clone() for n, b in model.named_buffers() if not b.is_meta}
    # A module's ``to_empty`` re-empties every direct param, so a param already real beside a meta one
    # (a router's ``e_score_correction_bias`` next to its meta ``weight``) is kept here too: nothing
    # outside ``load_names`` would refill it. Every name counts: ``to_empty`` gives a param the module
    # registers twice a tensor under each name.
    saved_params: dict[str, torch.Tensor] = {}
    emptied: set[str] = set()
    for name, m in model.named_modules():
        direct = dict(m.named_parameters(recurse=False, remove_duplicate=False))
        if any(p.is_meta for p in direct.values()):
            prefix = f"{name}." if name else ""
            saved_params.update(
                (prefix + n, p.detach().clone()) for n, p in direct.items() if not p.is_meta
            )
            emptied.update(prefix + n for n in direct)
            m.to_empty(device=device, recurse=False)
    with torch.no_grad():
        for n, b in model.named_buffers():
            src = saved_buffers.get(n)
            if src is not None:
                b.copy_(src.to(device=b.device, dtype=b.dtype))
        for n, src in saved_params.items():
            p = model.get_parameter(n)
            p.copy_(src.to(device=p.device, dtype=p.dtype))
    # The clones are restored; only the names of the params they kept are needed from here on.
    kept_names = set(saved_params)
    del saved_buffers, saved_params

    full_sd = model.state_dict()  # the materialized tensors: to_empty replaced the meta params
    load_sd = {inv[mk]: full_sd[mk] for mk in full_sd if mk in inv}
    return _MetaDcpPrepared(
        reader=reader,
        load_sd=load_sd,
        full_sd=full_sd,
        want_params=want_params,
        mapped_names=mapped_names,
        emptied=emptied,
        kept_names=kept_names,
    )


def _meta_dcp_fill(model, prepared: _MetaDcpPrepared) -> None:
    """:func:`_meta_dcp_load`'s DCP load and re-tie, from :func:`_meta_dcp_prepare`'s state."""
    dcp.load(prepared.load_sd, storage_reader=prepared.reader)
    # Taken before tying, which can swap a filled param out of its module; in state_dict order, the
    # same on every rank, so every rank keeps the same param of a tied group.
    filled = {
        n: model.get_parameter(n)
        for n in prepared.full_sd
        if n in prepared.want_params and n in prepared.mapped_names
    }
    if hasattr(model, "tie_weights"):
        model.tie_weights()  # re-establish tied weights the checkpoint omitted
    # Tying keeps one param of each tied group, not necessarily the one the checkpoint filled: a tied
    # checkpoint storing only ``lm_head.weight`` loses its values to the embedding's empty param. The kept
    # param takes the filled one's values, as from_pretrained leaves it.
    loaded = {id(p) for p in filled.values()}
    for name, src in filled.items():
        kept = model.get_parameter(name)
        if id(kept) not in loaded:
            _copy_tied_values(kept, src, name)
            loaded.add(id(kept))
    # A re-emptied param no checkpoint tensor filled, and that tying did not make a loaded param, still
    # holds ``to_empty``'s memory, whether or not ``load_names`` named it. from_pretrained would
    # initialize it; this loader can't run the model's init on shards, so it fails rather than return
    # the model. Every rank reaches the same verdict.
    unfilled = sorted(
        n
        for n in prepared.emptied - prepared.mapped_names - prepared.kept_names
        if id(model.get_parameter(n)) not in loaded
    )
    if unfilled:
        raise RuntimeError(
            f"meta+DCP load: {len(unfilled)} param(s) have no checkpoint tensor and are tied to no loaded "
            f"param, so they would stay uninitialized: {unfilled[:5]}"
        )


def parallel_load_and_prepare_fsdp2(
    ckpt_path: str,
    device: torch.device,
    rank: int,
    world_size: int,
    trust_remote_code: bool = False,
    mp_policy=None,
    cpu_offload: bool = False,
    attn_implementation: str | None = None,
    hf_config=None,
    broadcast_chunk_size: int | None = 8,
) -> nn.Module:
    """Load and FSDP2-shard a HuggingFace causal LM via parallel safetensors reads.

    Round-robin assigns decoder layers to ranks; each rank reads only its owned
    layers' weights from disk in parallel, then broadcasts to the others. Non-decoder
    weights (embed, lm_head, norm) are read on rank 0 and broadcast.

    Requires an initialized ``torch.distributed`` process group (FSDP2's ``fully_shard``
    and the per-layer broadcasts both need it). A 1-rank PG (e.g. ``torchrun
    --nproc_per_node=1``) is allowed; bare single-process is not.

    Pass ``hf_config`` if the caller has already fetched it (skips a redundant fetch).

    ``broadcast_chunk_size`` sets how many of a source's owned layers are broadcast per collective:
    a smaller value lowers the peak transient GPU memory at the cost of more collectives (default 8;
    pass ``None`` to broadcast all of a source's layers at once).

    It records no distribution plan: a caller records its own, as :func:`load_pretrained` does
    (:func:`~modelopt.torch.utils.distributed.set_distribution_plan`).
    """
    resolved_path = _resolve_checkpoint_dir(ckpt_path, rank)
    weight_map = indexed_weight_map(resolved_path)
    if not weight_map:
        raise RuntimeError(
            f"No safetensors checkpoint at {resolved_path} "
            "(expected model.safetensors or model.safetensors.index.json)."
        )

    model = build_meta_causal_lm(resolved_path, trust_remote_code, attn_implementation, hf_config)

    # transformers fuses/renames checkpoint keys so they no longer match param names 1:1
    # (None => nothing to convert). Taken before the wrap: fully_shard swaps in an ``FSDP<cls>``
    # class that transformers treats as custom code, dropping that class's renamings (a VLM's
    # ``model.layers`` -> ``model.language_model.layers``). Parameter names are unchanged by it.
    plan = _conversion_plan(model)

    # fsdp2_wrap shards each decoder layer + the root (embed/lm_head/norm sharded, not replicated).
    decoder_layers = fsdp2_wrap(model, mp_policy=mp_policy, cpu_offload=cpu_offload)
    module_to_name = {m: n for n, m in model.named_modules()}
    layer_prefixes = [module_to_name[layer] + "." for layer in decoder_layers]

    # Valid targets; keys converting to anything else are aux weights (e.g. an MTP head) we skip.
    model_param_names = {n for n, _ in chain(model.named_parameters(), model.named_buffers())}

    # Bucket each checkpoint tensor by its target's decoder layer (root params go to
    # non_layer_sources). Every tensor in the files the index names, not only the ones it lists, so
    # the unplaced ones fall out of this same pass. A model built from its config ran no
    # conversions of its own, so the stock plan is the only one.
    layer_sources, non_layer_sources, unplaced, sourced_targets = _group_sources_by_layer(
        checkpoint_tensor_files(resolved_path),
        weight_map,
        [plan] if plan else [],
        model_param_names,
        layer_prefixes,
    )
    if unplaced:
        logger.debug(
            "%d checkpoint keys have no parameter in the built model (e.g. an MTP head); "
            "recorded for the export to copy through verbatim",
            len(unplaced),
        )
    # Recorded on the model so export can read them back from the source without being told where
    # it came from. Not a state dict: holding these tensors from load to export would waste the
    # memory this loader exists to save.
    record_unplaced_source_keys(model, resolved_path, unplaced)
    # What from_pretrained records: the conversions some checkpoint key used. The export reverts
    # these and would otherwise query the wrapped class, which has lost them. They are matched over
    # exactly the keys the reads below convert -- the bucketed ones, all in weight_map, which is what
    # read_safetensors_subset selects from -- so a rename only an unread key matches, such as one
    # with no parameter that is only carried over, doesn't rename the export. Transformers'
    # was_used isn't used even where it exists: the placement pass above set it for every key. Nor
    # is a hook on each rule's matching: a key that already names a parameter keeps that name even
    # where a rule matched it (a VLM's text sub-model rule), so only the rules that named the target
    # count.
    model._weight_conversions = []
    if plan:
        used = {
            id(conversion)
            for key in chain(non_layer_sources, *layer_sources.values())
            for conversion in _resolve_target(plan, key)[2]
        }
        model._weight_conversions = [c for c in plan["conversions"] if id(c) in used]
    _check_every_param_sourced(model, sourced_targets)

    _materialize_meta_model(model, torch.device("cpu") if cpu_offload else device)

    owned_layer_indices = _layers_for_rank(len(decoder_layers), world_size, rank)
    owned_layer_state_dicts = _read_owned_layers(
        resolved_path, weight_map, layer_sources, owned_layer_indices, plan
    )

    # Smaller broadcast_chunk_size lowers the transient GPU peak (more, smaller collectives).
    for source_rank in range(world_size):
        source_layer_indices = _layers_for_rank(len(decoder_layers), world_size, source_rank)
        if not source_layer_indices:
            continue
        chunk = broadcast_chunk_size or len(source_layer_indices)
        for start in range(0, len(source_layer_indices), chunk):
            _broadcast_load_group(
                source_layer_indices[start : start + chunk],
                source_rank,
                rank,
                owned_layer_state_dicts,
                decoder_layers,
                layer_prefixes,
                device,
                cpu_offload,
            )

    # Non-decoder params: rank 0 reads + broadcasts; resharded into the root below.
    # TODO: layerwise support.
    non_layer = None
    if rank == 0:
        non_layer = _read_and_convert(resolved_path, weight_map, set(non_layer_sources), plan)
    non_layer = broadcast_state_dict(non_layer, src=0, device=device)
    if cpu_offload:
        non_layer = {k: v.cpu() for k, v in non_layer.items()}
    # shard_root=True makes the root params sharded DTensors, so reshard the full tensors via
    # set_model_state_dict. strict=False: decoder keys are absent here (loaded above).
    set_model_state_dict(
        model,
        non_layer,
        options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=False, strict=False),
    )

    if cpu_offload:
        # Loaded on CPU for set_model_state_dict; FSDP2 streams decoder shards per forward, but
        # the unwrapped root must live on GPU, so promote it.
        _promote_non_dtensor_to_gpu(model, device)
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    return model


def _auto_class(hf_config, require_lm_head: bool = True, trust_remote_code: bool = False) -> Any:
    """The auto class that builds ``hf_config``'s whole model.

    A causal LM builds through ``AutoModelForCausalLM``, head included: ``require_lm_head`` only
    applies to a model whose architecture reads as a VLM's -- a nested text config, a vision
    config, or a ``*ForConditionalGeneration`` architecture -- or that is an encoder-decoder model
    (``is_encoder_decoder``), whether or not it names its architecture. Without ``require_lm_head``
    such a model builds through ``AutoModel``, its base model, when that can build it (the config
    is a native one, or a trusted remote one registering ``AutoModel``): most base models leave the
    head out, since it is not required, though some keep it (Llama4's). Otherwise it builds through
    the remote ``AutoModelForCausalLM`` when the checkpoint registers its
    ``*ForConditionalGeneration`` there, its code is trusted and it registers no image-text class,
    else through its seq2seq class if it is an encoder-decoder model, else through
    ``AutoModelForImageTextToText`` if that recognizes the config or, its code trusted, the
    checkpoint registers one, else through ``AutoModelForCausalLM`` if that recognizes it (as it
    does Phi-4-multimodal), else still through ``AutoModel``.
    """
    architectures = getattr(hf_config, "architectures", None) or []
    is_vlm = (
        getattr(hf_config, "text_config", None) is not None
        or getattr(hf_config, "vision_config", None) is not None
        or any("conditionalgeneration" in str(arch).lower() for arch in architectures)
    )
    if not is_vlm and not getattr(hf_config, "is_encoder_decoder", False):
        return AutoModelForCausalLM
    auto_map = getattr(hf_config, "auto_map", None) or {}
    if not require_lm_head and (
        type(hf_config) in AutoModel._model_mapping
        or (trust_remote_code and "AutoModel" in auto_map)
    ):
        return AutoModel
    remote_with_head = (
        trust_remote_code
        and "conditionalgeneration" in str(auto_map.get("AutoModelForCausalLM", "")).lower()
    )
    if remote_with_head and "AutoModelForImageTextToText" not in auto_map:
        return AutoModelForCausalLM
    for seq2seq in (AutoModelForSeq2SeqLM, AutoModelForSpeechSeq2Seq):
        if type(hf_config) in seq2seq._model_mapping:
            return seq2seq
    if type(hf_config) in AutoModelForImageTextToText._model_mapping or (
        trust_remote_code and "AutoModelForImageTextToText" in auto_map
    ):
        return AutoModelForImageTextToText
    if type(hf_config) in AutoModelForCausalLM._model_mapping:
        return AutoModelForCausalLM
    return AutoModel


# The share of one GPU's memory a rank may take with the dense part replicated: that whole copy and
# the rank's share of the routed experts. The rest is left to calibration's activations and
# communication buffers.
_REPLICATED_SHARE = 0.6


def _gpu_memory() -> int | None:
    """This rank's GPU memory in bytes, or ``None`` without a GPU."""
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory


def _dense_from_env(world_size: int) -> str:
    """``MODELOPT_FSDP_SIZE`` as a dense layout, or ``"auto"``."""
    value = env.fsdp_size().lower()
    if value == "auto":
        return "auto"
    if value == "1":
        return "replicate"
    if value in ("world", str(world_size)):
        return "fsdp"
    raise ValueError(
        f"MODELOPT_FSDP_SIZE={value!r}: expected auto, 1 (replicate the dense part) or world "
        f"(FSDP2-shard it over all {world_size} ranks)."
    )


# How ep_size and MODELOPT_EP_DEGREE spell "auto", for every reading of them to agree.
_EP_AUTO = ("auto", "0")


def _ep_degree(ep_size, model_type: str | None = None) -> int | str:
    """``ep_size`` as an EP degree or ``"auto"``; ``None`` reads ``MODELOPT_EP_DEGREE``.

    Auto is 1 for a model whose spec refuses expert parallelism on the installed transformers, for
    good or below the release it needs: only an EP degree asked for explicitly meets that refusal.
    Without ``model_type``, where no config is read yet, auto stays auto.
    """
    value = env.ep_degree() if ep_size is None else ep_size
    if str(value).strip().lower() in _EP_AUTO:
        return 1 if model_type is not None and _spec_refuses_ep(model_type) else "auto"
    try:
        degree = int(value)
    except (ValueError, TypeError):  # TypeError: an argument that is no number at all, as [2]
        degree = 0
    if isinstance(value, float) and value != degree:  # int() truncates a fraction
        degree = 0
    if degree < 1:
        name = "MODELOPT_EP_DEGREE" if ep_size is None else "ep_size"
        raise ValueError(f"{name}={value!r}: expected auto, 0 (auto) or an EP degree.")
    return degree


def _decide_distribution(
    ckpt_path: str,
    hf_config,
    world_size: int,
    ep_size,
    dense,
    trust_remote_code: bool,
    auto_class,
    hook_type: str,
) -> DistributionPlan:
    """The plan :func:`resolve_distribution_plan` returns, decided by this rank alone.

    ``hook_type`` is the model type whose loading hook the load runs, which a ``model_type``
    passed to :func:`load_pretrained` can set apart from ``hf_config``'s: the hook, not the config,
    says whether the load builds an MTP head.
    """
    # Importing modelopt.torch.models registers every model spec, as in load_pretrained.
    from modelopt.torch.models.hf import checkpoint_has_mtp

    # What the caller set the EP degree and the dense layout with, for a refusal to name them.
    knob = "MODELOPT_EP_DEGREE" if ep_size is None else "ep_size"
    replicate = "MODELOPT_FSDP_SIZE=1" if dense is None else "dense='replicate'"
    fsdp = "MODELOPT_FSDP_SIZE=world" if dense is None else "dense='fsdp'"
    if world_size == 1:
        # Nothing to shard over, so nothing about the model matters, nor do the knobs: a shell still
        # exporting a multi-GPU run's would otherwise reshape a single process's load. The caller's
        # own arguments still count, as dense="fsdp" for FSDP2 on one rank.
        single = 1 if ep_size is None else _ep_degree(ep_size)
        return DistributionPlan(
            ep_size=single if isinstance(single, int) else 1,
            dense="replicate" if dense in (None, "auto") else dense,
        )
    # Read before _ep_degree, which takes auto as 1 for a model whose spec refuses expert
    # parallelism: only an EP degree the caller set can ask for a replication.
    ep_asked = str(env.ep_degree() if ep_size is None else ep_size).strip().lower() not in _EP_AUTO
    ep_size = _ep_degree(ep_size, hf_config.model_type)
    dense = _dense_from_env(world_size) if dense is None else dense
    # A replication both knobs ask for is the caller's choice, and loads; one reached from "auto"
    # would leave an expert-parallel MoE whole on every rank unasked, and is refused below.
    asked_to_replicate = ep_asked and ep_size == 1 and dense == "replicate"
    if asked_to_replicate:
        # Nothing about the model changes it, so return before the meta build, after which rank 0
        # loaded Nemotron-3-Super with its routed experts uninitialized.
        print_rank_0(
            f"{hf_config.model_type}: ep_size=1 and dense='replicate' as asked, so every rank "
            "holds the whole model."
        )
        return DistributionPlan(world_size)
    if (
        (auto_class not in (None, AutoModelForCausalLM) or _init_quantized_weights())
        and ep_size in ("auto", 1)
        and dense in ("auto", "replicate")
    ):
        # The sharded loads refuse this class and init_quantized_weights: load it whole, unbuilt.
        return DistributionPlan(world_size)
    if auto_class not in (None, AutoModelForCausalLM):
        # Refused here, rather than build the decision's own pick of class, which may not build.
        name = getattr(auto_class, "__name__", repr(auto_class))
        raise NotImplementedError(
            f"A sharded load builds its model class itself, a causal LM's or a supported VLM's "
            f"image-text class, so it takes no auto_class={name} while ep_size={ep_size!r}, "
            f"dense={dense!r} ask to shard. To give every rank the whole model, plan ep_size=1 and "
            "dense='replicate' (MODELOPT_EP_DEGREE=1, MODELOPT_FSDP_SIZE=1)."
        )
    if (
        ep_size in ("auto", 1)
        and dense in ("auto", "replicate")
        and checkpoint_has_mtp(hook_type, ckpt_path)
    ):
        # Neither sharded load builds the MTP head the checkpoint carries (_sharded_load_kwargs
        # refuses it), so with nothing asking to shard, plan the whole load, which builds it.
        warn_rank_0(
            f"{hf_config.model_type}: every rank loads the whole model, since this checkpoint "
            "carries an MTP head, which neither the expert-parallel nor the FSDP2 load builds. "
            "Each rank needs a whole copy to fit its GPU, and host memory on each node for the "
            "copies its ranks stage while they load; fewer ranks per node eases the latter."
        )
        return DistributionPlan(world_size)
    # Building writes to the config it builds from, and only rank 0 decides: build from a copy, so
    # the config returned with the plan, which a sharded load builds from, is alike on every rank.
    hf_config = copy.deepcopy(hf_config)
    try:
        model = build_meta_causal_lm(
            ckpt_path,
            trust_remote_code,
            None,
            hf_config,
            auto_class=_auto_class(hf_config, trust_remote_code=trust_remote_code),
        )
        # init_empty_weights re-wraps every parameter it registers, which unties what from_config
        # tied: re-tie, so a tied embedding and LM head count once, as the loaded model holds them.
        model.tie_weights()
    except Exception as e:
        raise RuntimeError(
            f"Deciding how to distribute {hf_config.model_type} needs its model built on the meta "
            f"device, which failed: {type(e).__name__}: {e}"
        ) from e
    ep_plan = getattr(_ep_config(hf_config), "base_model_ep_plan", None) or {}
    experts = _routed_expert_modules(model, ep_plan)
    if not experts and ep_size == 1:
        # An EP degree of 1 skips the model's spec (resolve_distribution_plan), so a model whose plan
        # only its spec supplies shows no routed experts: look for them through the plan the spec
        # would supply, or such an MoE would load whole on every rank where one with its own refuses.
        ep_plan = _spec_ep_plan(hf_config.model_type)
        experts = _routed_expert_modules(model, ep_plan)
    num_experts = _num_experts_from_config(_ep_config(hf_config)) if experts else 0
    if ep_plan and not experts and ep_size != 1 and _num_experts_from_config(_ep_config(hf_config)):
        # The plan names routed experts the built model has none of under those names: deciding
        # without them would replicate every expert on every rank, and the expert-parallel load
        # finds them the same way.
        containers = ", ".join(sorted(_routed_expert_keys(ep_plan))) or "none"
        raise ValueError(
            f"{hf_config.model_type} has routed experts and a base_model_ep_plan, but none of the "
            f"plan's expert containers ({containers}) names a module of the built model, so they "
            f"can be neither counted nor sharded. Set {knob}=1 and {replicate} to load it without "
            "expert parallelism, whole on every rank."
        )
    if experts and not num_experts and ep_size != 1:
        # The mirror case: the containers are there, but no count to choose a degree by, which
        # would leave every expert replicated on every rank.
        raise ValueError(
            f"{hf_config.model_type}'s base_model_ep_plan names routed experts the built model has, "
            "but its config gives no expert count (num_experts, num_local_experts, "
            f"n_routed_experts or num_routed_experts) to shard them by. Set {knob}=1 and "
            f"{replicate} to load it without expert parallelism, whole on every rank."
        )
    # Why the expert-parallel load would refuse this MoE, or None, whatever EP degree is set: its
    # spec, the transformers it needs, its spec's prepare, its checkpoint or its plan. An MoE it
    # refuses cannot be expert-parallel here, so is not refused below for being left whole.
    refusal = (
        (
            _spec_refusal(hf_config.model_type)
            or _prepare_refusal(hf_config, ckpt_path, trust_remote_code)
            or _ep_load_refusal(hf_config, ep_plan)
        )
        if experts
        else None
    )
    if ep_size == "auto":
        # The expert-parallel load would refuse this model, for some reasons only after the
        # checkpoint's download: with nothing asking for expert parallelism, plan without it.
        ep_size = 1 if refusal is not None else _choose_ep_degree(world_size, num_experts)
    elif ep_size > 1 and world_size % ep_size:
        raise ValueError(f"{knob}={ep_size} must divide the world size ({world_size}).")
    elif ep_size > 1 and (num_experts == 0 or num_experts % ep_size):
        raise ValueError(
            f"{knob}={ep_size} must divide the routed experts {hf_config.model_type} shards "
            f"({num_experts})."
        )
    if refusal is not None and ep_size == 1:
        # It loads as a dense model does, whole on every rank or FSDP2-sharded, whether the decision
        # or the caller set the EP degree to 1: say why its experts are not sharded, and the fix
        # where the load names one. A replication both knobs ask for is the caller's choice.
        warn_rank_0(
            f"{hf_config.model_type} loads without expert parallelism, as a dense model does, since "
            f"the expert-parallel load cannot take it: {refusal}"
        )
    # Why the expert-parallel load cannot shard the dense part, if it cannot: the export cannot write
    # it sharded within several expert-data-parallel replicas, and Distributed Checkpoint, which
    # loads it sharded, reads a block-fp8 checkpoint's tensors as stored, with no dequantization.
    unshardable, remedy = None, ""
    block_fp8 = ep_size > 1 and _ckpt_quant_method(hf_config, ckpt_path) == "fp8"
    if ep_size > 1 and world_size // ep_size > 1:
        unshardable = (
            f"within each of its {world_size // ep_size} expert-data-parallel replicas, a layout "
            "the export cannot write yet"
        )
        # No EP degree lets a block-fp8 dense part shard (below), so none is offered for one.
        remedy = (
            " Set MODELOPT_FSDP_SIZE=1 if the dense part fits one GPU, or start from an "
            "unquantized copy of the model."
            if block_fp8
            else " Set MODELOPT_EP_DEGREE to the world size if it divides the expert count, "
            "MODELOPT_EP_DEGREE=1 to FSDP2-shard the whole model without expert parallelism, or "
            "MODELOPT_FSDP_SIZE=1 if the dense part fits one GPU."
        )
    elif block_fp8:
        # Expert-parallel only, as its remedy holds there alone: the expert-parallel load is the one
        # that dequantizes block FP8 as it loads. Without expert parallelism the dense part is the
        # whole model, and the FSDP2 load refuses a quantized checkpoint itself (_load_sharded).
        unshardable = (
            "from a block-fp8 checkpoint: Distributed Checkpoint reads it as stored, with no "
            "dequantization"
        )
        remedy = (
            " Set MODELOPT_FSDP_SIZE=1 to replicate it, which dequantizes it as it loads, or start "
            "from an unquantized copy of the model."
        )
    if dense == "auto":
        # A rank holds a whole copy of what expert parallelism does not shard, and its 1/ep_size
        # share of the routed experts it does: not of a replica the plan keeps whole under them.
        is_replica = _ep_replica_matcher(ep_plan)
        sharded = (
            {id(p) for m in experts.values() for p in m.parameters()}
            - {id(p) for n, p in model.named_parameters() if is_replica(n)}
            if ep_size > 1
            else set()
        )
        held = sum(
            p.numel() * p.element_size() // (ep_size if id(p) in sharded else 1)
            for p in model.parameters()
        )
        memory = _gpu_memory()
        too_big = memory is not None and held > _REPLICATED_SHARE * memory
        if too_big and unshardable:
            warn_rank_0(
                f"{hf_config.model_type}: a rank holding the dense part whole would take more than "
                f"{_REPLICATED_SHARE:.0%} of a GPU, but it cannot be sharded {unshardable}; "
                f"replicating it, which may run out of memory.{remedy}"
            )
        dense = "fsdp" if too_big and not unshardable else "replicate"
    elif dense == "fsdp" and unshardable:
        raise NotImplementedError(
            f"The dense part of {hf_config.model_type} cannot be sharded {unshardable}.{remedy}"
        )
    if experts and refusal is None and ep_size == 1 and dense == "replicate":
        # The ways out besides sharding the experts, then what the FSDP2 load takes: inside the
        # list, that caveat would read as part of the ways after it.
        others = (
            f"shard the whole model with FSDP2 {_fsdp2_way_out(fsdp)}, load it in a single "
            f"process, or replicate it on every rank outright: {knob}=1 with {replicate}, or "
            f"load_pretrained(..., distribution=DistributionPlan({world_size}, 1, 'replicate')). "
            f"The FSDP2 load takes {_FSDP2_TAKES}."
        )
        # Name a way to shard the experts only where one exists: a count the config spells none of
        # the ways ModelOpt reads leaves no EP degree to name, as does one sharing no factor above 1
        # with the world size.
        if not num_experts:
            way_out = (
                "Its config names its routed-expert count none of the ways ModelOpt reads, so "
                f"no EP degree can shard its experts. {others[:1].upper()}{others[1:]}"
            )
        elif math.gcd(num_experts, world_size) == 1:
            way_out = (
                f"No EP degree above 1 divides both its {num_experts} experts and the world size, "
                f"so none can shard its experts on {world_size} ranks. "
                f"{others[:1].upper()}{others[1:]}"
            )
        else:
            way_out = (
                f"Shard its experts ({knob} above 1, dividing both its {num_experts} experts and "
                f"the world size), {others}"
            )
        # A ValueError, as the decision's other refusals of what its inputs resolve to are.
        raise ValueError(
            f"{hf_config.model_type} can be expert-parallel, but the plan resolved to ep_size=1 at "
            f"world_size={world_size}, so every rank would hold the whole MoE. {way_out}"
        )
    return DistributionPlan(world_size, ep_size, dense)


def resolve_distribution_plan(
    ckpt_path: str,
    *,
    config: PretrainedConfig | None = None,
    auto_class: Any = None,
    trust_remote_code: bool = False,
    ep_size: int | str | None = None,
    dense: str | None = None,
    revision: str | None = None,
    token: str | bool | None = None,
    cache_dir: str | os.PathLike | None = None,
    local_files_only: bool = False,
    subfolder: str | None = None,
    model_type: str | None = None,
) -> tuple[DistributionPlan, PretrainedConfig]:
    """Decide how this run distributes ``ckpt_path``'s model over its ranks.

    The one place a run decides it: a distributed load loads the model by the plan this returns and
    records it on the model (:func:`~modelopt.torch.utils.distributed.set_distribution_plan`), and
    every later step reads it back from there
    (:func:`~modelopt.torch.utils.distributed.distribution_plan`). Returns ``(plan, hf_config)``,
    ``hf_config`` being this rank's own copy of the config (rank 0 decides the plan from its copy),
    for a sharded load to build from: :func:`load_pretrained` takes it only with a plan that shards.

    Rank 0 decides, from the model built on the meta device: from its parameters rather than
    estimates of them, and from its routed experts as an expert-parallel load finds them. Every rank
    takes rank 0's plan (:func:`~modelopt.torch.utils.distributed.broadcast_from`): the inputs are
    read locally, ranks deciding for themselves could disagree, and ranks loading different plans
    hang. Collective: every rank must call it.

    * ``ep_size``: the expert-parallel degree, or ``"auto"``, the largest that divides both the
      world and the routed-expert count of a model whose config carries a ``base_model_ep_plan``,
      or 1 where the dense part is FSDP2-sharded, which the expert-parallel load does not do, and
      for a model whose spec refuses expert parallelism on the installed transformers.
    * ``dense``: ``"replicate"`` or ``"fsdp"`` for the rest of the model, or ``"auto"``, which
      FSDP2-shards it when a whole copy of it and the rank's share of the routed experts would take
      more than 60% of one GPU's memory. That GPU is rank 0's, by its total memory, so ``"auto"``
      assumes the run's GPUs are alike; a rank 0 without a GPU replicates it.

    ``None`` reads ``MODELOPT_EP_DEGREE`` and ``MODELOPT_FSDP_SIZE`` (``1`` replicates; ``world``,
    or the world size as a number, shards) from rank 0's environment, both defaulting to
    ``"auto"``. A single process reads neither and holds the whole model, unless ``dense="fsdp"``
    asks for FSDP2 on one rank.

    ``revision``, ``token``, ``cache_dir``, ``local_files_only`` and ``subfolder`` locate the
    checkpoint as :func:`load_pretrained` takes them, so the plan is decided for what the load reads:
    all but ``subfolder`` resolve a Hub model ID (:func:`ensure_local_checkpoint`), and the config
    read takes all but ``revision``, for custom code its ``auto_map`` names in another Hub repo. It
    returns no path, so a caller that loads the checkpoint resolves it first, with
    :func:`ensure_local_checkpoint`, and passes the local directory: the plan is then decided for
    the snapshot the load reads.

    ``config``, the caller's own config, is decided from instead of the checkpoint's. ``auto_class``
    is the class the load builds with: with one the sharded loads refuse, or inside
    ``init_quantized_weights``, and nothing asking to shard, the plan loads the model whole, decided
    without a build.

    Unless the call or rank 0's knobs rule expert parallelism out (a single process, an
    ``auto_class`` the sharded loads refuse, or an EP degree of 1, which auto is for a model whose
    spec refuses expert parallelism on the installed transformers), every rank applies the model's
    spec to a copy of the config first, in the collective "model spec" step: its plan, and what
    makes the checkpoint's own code importable, with no ``prepare`` run
    (:func:`~modelopt.torch.utils.moe.apply_distributed_support` with ``prepare=False``). For
    several models it is what supplies the expert-parallel plan. An EP degree of 1 still builds the
    model, so the step then runs what makes the checkpoint's own code build, and nothing else of the
    spec (:attr:`~modelopt.torch.models.EPSpec.make_buildable`). An expert-parallel plan then has
    every rank prepare a copy of the config as read, in the collective "model spec prepared" step,
    and returns that copy. Any other plan returns the config as read, with no ``prepare`` run
    (:attr:`~modelopt.torch.models.EPSpec.prepare`). A plan that
    leaves an expert-parallel MoE whole on every rank raises, unless both knobs ask for exactly
    that: ``ep_size=1`` with ``dense="replicate"`` (``MODELOPT_EP_DEGREE=1`` and
    ``MODELOPT_FSDP_SIZE=1``) replicates it, as it does any model, before anything is built. An MoE the
    expert-parallel load cannot take is planned as a dense model is, at an EP degree left to the
    decision or set to 1, with a warning saying why. A checkpoint carrying an MTP head that the
    selected loading hook builds, and neither sharded load does, is planned whole on every rank
    unless the knobs ask to shard it; MTP tensors no hook builds are carried through and still shard.
    ``model_type`` selects that hook, as :func:`load_pretrained` takes it: when ``None``, the
    config's type; no hook for a type without one, a blank type included.
    """
    # Each rank reads the checkpoint for itself. One that cannot must fail every rank here, rather
    # than leave the others waiting in a broadcast below for a rank that already raised.
    read: list[tuple[str, PretrainedConfig]] = []

    def checkpoint_read() -> bool:
        _, local_path = ensure_local_checkpoint(
            ckpt_path,
            revision=revision,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        if subfolder:
            local_path = os.path.join(local_path, subfolder)
        if config is not None:
            read.append((local_path, copy.deepcopy(config)))
            return True
        hf_config = _read_config(
            local_path,
            auto_class,
            trust_remote_code=trust_remote_code,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        read.append((local_path, hf_config))
        return True

    dist.all_reduce("checkpoint read", checkpoint_read, all)
    ckpt_path, hf_config = read[0]
    world_size = dist.size()
    # Whether the run rules expert parallelism out is rank 0's call, as the plan is: a rank that
    # skipped the spec while the others applied it would load without the expert-parallel plan
    # they shard by, and fail once the mesh is up, leaving them waiting in a collective. A model
    # class the sharded loads refuse rules it out too, as does init_quantized_weights with the EP
    # degree left to auto: the decision then plans the whole model on every rank, or a sharded
    # load that is refused, without the spec, whose prepare could fail, or patch the process, for a
    # load that never shards. An EP degree asked for under init_quantized_weights still takes the
    # spec, for the decision to find the experts the load then refuses to shard.
    stated = [hf_config]
    # "build" for an EP degree of 1, whose decision still builds the checkpoint's own code, and for
    # one left to auto under init_quantized_weights, which needs no plan. The build step also readies
    # that code for the load that follows (it keeps its shims on the module), so it runs even where
    # the decision then builds nothing: under init_quantized_weights with a dense layout left to
    # auto or replicated, the whole load still builds the checkpoint's own code.
    step = dist.broadcast_from(
        "spec",
        lambda: (
            world_size > 1
            and auto_class in (None, AutoModelForCausalLM)
            and (
                "plan"
                if (ep := _ep_degree(ep_size, hf_config.model_type)) != 1
                and not (ep == "auto" and _init_quantized_weights())
                else "build"
            )
        ),
    )
    if step:
        # Before deciding: deciding without the spec would read an expert-parallel MoE as dense. Its
        # plan only: its prepare, which may patch the process, runs for an expert-parallel plan
        # alone. A rank that cannot apply it fails every rank, as a checkpoint read does above.
        def spec_stated() -> bool:
            if step == "plan":
                stated[0] = apply_distributed_support(
                    hf_config.model_type,
                    copy.deepcopy(hf_config),
                    ckpt_path=ckpt_path,
                    trust_remote_code=trust_remote_code,
                    prepare=False,
                )
            elif (ep := _ep_spec(hf_config.model_type)) and ep.make_buildable is not None:
                # A copy, as the plan arm's: the config is returned, and the load builds from it.
                ep.make_buildable(
                    copy.deepcopy(hf_config),
                    ckpt_path=ckpt_path,
                    trust_remote_code=trust_remote_code,
                )
            return True

        dist.all_reduce("model spec", spec_stated, all)

    # Planning runs none of the checkpoint's code to find the hook: a config handed in with a blank
    # type finds none, as one of a type without a hook.
    hook_type = model_type
    if hook_type is None:
        hook_type = getattr(hf_config, "model_type", None) or ""

    plan = dist.broadcast_from(
        "plan",
        lambda: _decide_distribution(
            ckpt_path,
            stated[0],
            world_size,
            ep_size,
            dense,
            trust_remote_code,
            auto_class,
            hook_type,
        ),
    )
    if plan != DistributionPlan():
        print_rank_0(f"Distribution: {plan!r}")
    if not plan.is_expert_parallel:
        return plan, hf_config
    # Only the expert-parallel load shards by the plan the spec attached, and only it gets the spec
    # prepared, on every rank.
    prepared = [hf_config]

    def spec_applied() -> bool:
        prepared[0] = apply_distributed_support(
            hf_config.model_type,
            copy.deepcopy(hf_config),
            ckpt_path=ckpt_path,
            trust_remote_code=trust_remote_code,
        )
        return True

    dist.all_reduce("model spec prepared", spec_applied, all)
    return plan, prepared[0]


def _make_expert_param_matcher(ep_plan: dict[str, Any]):
    """``is_expert(param_name)``: whether ``ep_plan`` (the plan the EP load shards by) shards it.

    True when the name, layer indices wildcarded and ``.weight``/``.bias`` stripped, contains a
    non-router plan key as whole dot-separated segments: the key itself, a suffix of the name (plan keys
    omit the ``model.`` prefix), or a container it nests under. Router styles are replicated.
    """
    _router_styles = {"ep_router", "torch_a2a_router"}
    keys = [k for k, v in (ep_plan or {}).items() if v not in _router_styles]

    def is_expert(pname: str) -> bool:
        generic = replace_layer_number_by_wildcard(pname)
        for suffix in (".weight", ".bias"):
            if generic.endswith(suffix):
                generic = generic[: -len(suffix)]
                break
        padded = "." + generic + "."
        return any(("." + k + ".") in padded for k in keys)

    return is_expert


def _ep_replica_matcher(ep_plan: dict[str, Any]):
    """``is_replica(name)``: whether the expert-parallel load keeps ``name`` whole on every rank.

    That is a tensor under a module the kept plan styles ``replicated_with_grad_allreduce`` (5.20+
    post-expert norms): it loads with the experts, but expert parallelism does not shard it.
    ``ep_plan`` is the plan as declared, not the load's swapped one, whose experts' style
    ``_routed_expert_keys`` does not read: both memory estimates take this one matcher from it.
    """
    keys = [k for k, s in _ep_kept_plan(ep_plan or {}).items() if s == _EP_REPLICA_STYLE]

    def is_replica(name: str) -> bool:
        padded = "." + replace_layer_number_by_wildcard(name) + "."
        return any(("." + k + ".") in padded for k in keys)

    return is_replica


@contextlib.contextmanager
def _ep_aware_caching_allocator_warmup(
    ep_degree: int,
    ep_plan: dict[str, Any],
    dense_on_meta: bool = False,
    is_replica: "Callable[[str], bool]" = lambda name: False,
):
    """Size transformers' load-time allocator warmup to this rank's expert-parallel share.

    transformers credits a param its ``1/world_size`` share only through ``_tp_plan``, which holds no
    expert param under the EP load, so the warmup would reserve about the whole GPU on every rank and
    starve the all-to-all's NCCL buffers. While the load runs, an expert param counts ``1/ep_degree`` of
    itself, except a replica (``is_replica``, from :func:`_ep_replica_matcher`), which counts whole,
    and, with ``dense_on_meta``, a dense ``.weight``/``.bias`` nothing. It only sizes a
    reservation: a release without the hook, a hook of another signature, or an error while sizing,
    keeps the stock sizing, and says so.
    """
    if ep_degree <= 1:
        yield
        return
    orig = getattr(hf_modeling_utils, "get_total_byte_count", None)
    if orig is None:
        warn_rank_0(
            f"transformers {transformers.__version__} has no get_total_byte_count in "
            "modeling_utils to size the load warmup by; using its own sizing, which may reserve "
            "most of the device."
        )
        yield
        return
    try:
        params = list(inspect.signature(orig).parameters)
    except (TypeError, ValueError):
        params = []
    # A release whose hook takes other leading parameters calls it in a way this replacement cannot
    # know, so it keeps the stock sizing rather than fail the load at transformers' call site. Said,
    # since that sizing may reserve most of the device and a later NCCL failure would have no cause.
    if params[:3] != ["model", "accelerator_device_map", "hf_quantizer"]:
        warn_rank_0(
            f"transformers {transformers.__version__}'s warmup sizing hook takes {params[:3]}, not "
            "(model, accelerator_device_map, hf_quantizer); using its full-model sizing, which may "
            "reserve most of the device."
        )
        yield
        return

    is_expert = _make_expert_param_matcher(ep_plan)

    def _ep_aware(model, accelerator_device_map, hf_quantizer=None, *args, **kwargs):
        try:
            try:
                get_parameter_plan = _hf_parameter_plan_lookup()
            except ImportError:
                get_parameter_plan = None
            ws = (
                torch.distributed.get_world_size()
                if torch.distributed.is_available() and torch.distributed.is_initialized()
                else 1
            )
            tp_plan = (getattr(model, "_tp_plan", None) or {}) if ws > 1 else {}
            tied = set(getattr(model, "all_tied_weights_keys", {}) or {})
            total: dict = defaultdict(int)
            for pname, dev in accelerator_device_map.items():
                if pname in tied:
                    continue
                try:
                    p = model.get_parameter_or_buffer(pname)
                except Exception:
                    continue
                dsize = (
                    hf_quantizer.param_element_size(model, pname, p)
                    if hf_quantizer is not None
                    else p.element_size()
                )
                nb = p.numel() * dsize
                if is_replica(pname):
                    pass  # loaded whole with the experts (is_expert keeps it off meta)
                elif is_expert(pname):
                    nb //= ep_degree
                elif (
                    tp_plan
                    and get_parameter_plan is not None
                    and get_parameter_plan(pname, tp_plan) is not None
                ):
                    # Placed at its share over the ep submesh by transformers' TP branch, which ignores
                    # get_device, so it is on the device even when the rest of the dense part is on meta.
                    nb //= ep_degree
                elif dense_on_meta and pname.endswith((".weight", ".bias")):
                    # On meta through the load (_ep_dense_meta_load); buffers are not, so they count.
                    continue
                total[dev] += nb
            gib = 1024**3
            sizes = ", ".join(f"{d}: {b / gib:.1f} GiB" for d, b in total.items())
            print_rank_0(
                f"[MEM] EP-aware warmup sizing (experts // ep_degree={ep_degree}"
                f"{', dense on meta -> uncounted' if dense_on_meta else ''}) -> {sizes} "
                f"(was full-model ~device-max; EP-aware plan-driven sizing)"
            )
            return total
        except Exception as e:
            # Its fallback reserves most of the device, so say why, or a later NCCL failure has no cause.
            warn_rank_0(
                f"EP-aware warmup sizing failed ({type(e).__name__}: {e}); using transformers' "
                "full-model sizing, which may reserve most of the device."
            )
            return orig(model, accelerator_device_map, hf_quantizer, *args, **kwargs)

    try:
        hf_modeling_utils.get_total_byte_count = _ep_aware
        yield
    finally:
        hf_modeling_utils.get_total_byte_count = orig


def _refuse_unquantizable_experts(expert_modules) -> None:
    """Refuse routed experts that expert-parallel PTQ would quantize wrong.

    It quantizes the routed experts as they are, through the grouped GEMM of their ``torch_a2a``
    forward (as for DeepSeek, GLM and MiniMax). Experts stored transposed, ``(num_experts, in_dim,
    out_dim)`` like GPT-OSS's, that would leave unquantized. Experts ModelOpt quantizes through a
    wrapper of their own, like Llama4's, ``mtq.quantize`` would convert to it, and its forward drops
    the process group the all-to-all transport passes in. The generic fused-experts wrapper is no
    bar: it quantizes through the grouped GEMM, and ``mtq.quantize`` registers it, for the whole
    process, for every fused-experts class it meets, so a second load of the same class sees it. A
    fused-experts wrapper that quantizes on the eager forward only, like FP8's, is refused: the
    transport runs the grouped GEMM.
    """
    # Imported here: the HF quantization plugin loads under import_plugin, so a release it cannot
    # load leaves this module's other loaders working; only this refusal needs it.
    from modelopt.torch.quantization.plugins.huggingface import (
        _eager_only_experts,
        _transposed_experts,
    )

    # Read once per rule: a one-shot iterable would let the second rule pass on nothing.
    expert_modules = tuple(expert_modules)
    # Quantization's own rules: it leaves transposed experts unquantized, and its torch_a2a check
    # refuses eager-only ones. This refuses both at load.
    transposed = _transposed_experts(expert_modules)
    if transposed:
        raise NotImplementedError(
            f"Expert-parallel PTQ cannot quantize {', '.join(transposed)}: these experts store their "
            "weights transposed, which the grouped quantization leaves unquantized. Quantize the "
            "model without expert parallelism."
        )
    wrapped = _eager_only_experts(expert_modules)
    if wrapped:
        raise NotImplementedError(
            f"Expert-parallel PTQ cannot quantize {', '.join(wrapped)}: ModelOpt quantizes these "
            "experts through a wrapper of their own, whose forward drops the expert-parallel "
            "transport, or on their eager forward only, which the transport does not run. Quantize "
            "the model without expert parallelism."
        )


def _seed_parallel_states(model: nn.Module, expert_names, dense_state, expert_state) -> None:
    """Seed every module's ``_parallel_state`` for calibration's amax sync.

    The routed-expert containers named in ``expert_names`` and everything under them get
    ``expert_state``; every other module gets ``dense_state``. Seeding the plain modules works because
    quantization keeps a ``_parallel_state`` that is already present when it converts a module -- the same
    way Megatron's expert MLPs seed theirs.
    """
    prefixes = tuple(name + "." for name in expert_names)
    for name, module in model.named_modules():
        module._parallel_state = (
            expert_state if prefixes and (name + ".").startswith(prefixes) else dense_state
        )


_FINEGRAINED_FP8_PATCHED = False


def _patch_finegrained_fp8_dequant(target_dtype=None):
    """Correct transformers' block-FP8 dequant (``Fp8Dequantize._dequantize_one``) for DeepSeek-V3.

    transformers 5.9's ``_dequantize_one`` infers the block geometry by *dividing* the weight shape
    by the scale-grid shape and requires exact divisibility::

        block_m = rows // scale_rows  # assumes rows == scale_rows * block_m exactly

    But DeepSeek-V3 block-FP8 uses a fixed 128x128 block with a *ceil* scale grid, so a weight whose
    dimension isn't a multiple of 128 has a partial last block: e.g. ``kv_a_proj_with_mqa`` is
    (576, 7168) with a (5, 56) grid -> ``576 % 5 != 0`` raises ``ValueError``, and degenerate/empty
    scale grids from the merged/sharded expert path hit ``rows % 0`` -> ``ZeroDivisionError``.

    Replace it with a divisibility-free tile-and-crop: broadcast each per-block scale over its
    ``block`` rows/cols (block size from the real ``weight_block_size`` when the grid is inexact,
    else derived), then crop to the weight shape -- correct for both full and partial last blocks,
    2-D dense linears and (leading-dim-broadcast) per-expert tensors. Idempotent.

    A block-FP8 weight reaches the dequant in fp8, or already in the model dtype: transformers loads
    a tensor that no converter renames in that dtype, taking safetensors' "F8_E4M3" for a float, as
    it does DeepSeek-V3's ``kv_a_proj_with_mqa``. Packed FP4 (``float4_e2m1fn_x2``, or ``int8``) goes
    to transformers' own dequant, which unpacks it from 5.9: DeepSeek-V4 declares block FP8 but
    stores its routed experts that way, with ``[1, 32]`` scales.

    transformers >= 5.10.1 keeps its own dequant. Upstream fixed two of the show-stoppers there -- the
    loader's expert ``tensor_idx`` check became ``any(op is MergeModulelist ...)`` (bug 1) and
    ``_dequantize_one`` gained an ``output_dtype`` the loader passes as the destination dtype (bug 3).
    It still derives the block from the scale grid (bug 2), which a partial last block makes wrong: 576
    rows under a 5-row grid do not divide at all, and 448 rows under a 4-row grid divide into blocks of
    112 instead of 128. So there a block-FP8 weight whose grid is the configured block's ceil grid and
    that has a partial last block is padded to whole blocks for it and the result cropped back.
    """
    global _FINEGRAINED_FP8_PATCHED
    from transformers.integrations import finegrained_fp8 as _fp8

    if isinstance(target_dtype, str):
        # A config can name its dtype, or carry "auto" for the checkpoint's own, and Tensor.to reads a
        # string as a device: take the torch.dtype it names, and for "auto" the bfloat16 default.
        name = target_dtype.rsplit(".", 1)[-1]
        target_dtype = torch.bfloat16 if name == "auto" else getattr(torch, name)
    if target_dtype is not None:
        # The model dtype the override emits, kept current even if already patched, and on the class
        # with the override: a re-imported copy of this module sets the dtype the installed one reads.
        _fp8.Fp8Dequantize._modelopt_dequant_dtype = target_dtype
    if _FINEGRAINED_FP8_PATCHED:
        return

    packed_fp4 = {
        getattr(torch, name) for name in ("int8", "float4_e2m1fn_x2") if hasattr(torch, name)
    }
    if parse(transformers.__version__) >= parse("5.10.1"):
        # Re-importing this module loses its flag, and the wrapper calls the method it replaces:
        # the class keeps a flag of its own, so the wrapper never wraps itself.
        if getattr(_fp8.Fp8Dequantize, "_modelopt_dequant_patched", False):
            _FINEGRAINED_FP8_PATCHED = True
            return
        _stock_dequantize_one = _fp8.Fp8Dequantize._dequantize_one

        def _dequantize_partial_blocks(self, quantized, scales, *args, **kwargs):
            if quantized.dim() < 2 or scales.dim() < 2 or quantized.dtype in packed_fp4:
                return _stock_dequantize_one(self, quantized, scales, *args, **kwargs)
            rows, cols = quantized.shape[-2:]
            block = getattr(
                getattr(self.hf_quantizer, "quantization_config", None), "weight_block_size", None
            ) or (128, 128)
            ceil_grid = (-(-rows // block[0]), -(-cols // block[1]))
            if tuple(scales.shape[-2:]) != ceil_grid or (
                rows % block[0] == 0 and cols % block[1] == 0
            ):
                return _stock_dequantize_one(self, quantized, scales, *args, **kwargs)
            pad_rows, pad_cols = ceil_grid[0] * block[0] - rows, ceil_grid[1] * block[1] - cols
            # Padded in its own dtype, so transformers' dequant gets the input it is written for,
            # without an fp32 copy; fp8 through a same-size uint8 view, as pad has no fp8 kernel.
            if quantized.element_size() == 1:
                padded = torch.nn.functional.pad(
                    quantized.view(torch.uint8), (0, pad_cols, 0, pad_rows)
                ).view(quantized.dtype)
            else:
                padded = torch.nn.functional.pad(quantized, (0, pad_cols, 0, pad_rows))
            out = _stock_dequantize_one(self, padded, scales, *args, **kwargs)
            return out[..., :rows, :cols]

        _fp8.Fp8Dequantize._dequantize_one = _dequantize_partial_blocks
        _fp8.Fp8Dequantize._modelopt_dequant_patched = True
        _FINEGRAINED_FP8_PATCHED = True
        return

    # The release's own dequant, for the weights the override leaves to it. Releases without one
    # (5.5) dequantize inline and never call the override. On a re-imported module it is the method
    # the earlier copy's override replaced: wrapping that override would run its cast first.
    stock = vars(_fp8.Fp8Dequantize).get("_dequantize_one")
    stock = getattr(stock, "_modelopt_replaced", stock)

    def _dequantize_one(self, quantized, scales, output_dtype=None):
        # Emit the MODEL compute dtype (bf16), NOT the scale dtype. DeepSeek's weight_scale_inv is F32;
        # transformers' original out_dtype logic would return F32 weights, which then run against bf16
        # activations -> "mat1 and mat2 have the same dtype" RuntimeError in the calibration matmuls.
        # A loader that passes the destination dtype, as transformers' does from 5.10.1, knows it best.
        out_dtype = (
            output_dtype or getattr(type(self), "_modelopt_dequant_dtype", None) or torch.bfloat16
        )
        if quantized.dtype in packed_fp4:
            # Read as block FP8, packed FP4 (two values a byte) would come out at half its width and
            # wrong. transformers' own dequant unpacks it.
            if stock is None:
                raise ValueError(f"block-FP8 dequant: a {quantized.dtype} weight is not block FP8.")
            return stock(self, quantized, scales).to(out_dtype)
        if quantized.dim() < 2 or scales.dim() < 2:
            raise ValueError(
                f"block-FP8 dequant: weight {tuple(quantized.shape)} with scales "
                f"{tuple(scales.shape)} is not a block-scaled 2-D weight."
            )
        q = quantized.to(torch.float32, copy=True)
        rows, cols = q.shape[-2:]
        scale_rows, scale_cols = scales.shape[-2:]
        if scale_rows == 0 or scale_cols == 0 or scales.numel() == 0:
            # Only an empty weight has no scales. A non-empty one with an empty grid was sliced
            # apart from its scales (as 5.9's expert tensor_idx bug did): emitting it unscaled would
            # load wrong weights without a word.
            if q.numel() == 0:
                return q.to(out_dtype)
            raise ValueError(
                f"block-FP8 dequant: weight {tuple(q.shape)} has an empty scale grid "
                f"{tuple(scales.shape)}; the weight and its scales were sliced apart."
            )
        wbs = getattr(
            getattr(self.hf_quantizer, "quantization_config", None), "weight_block_size", None
        ) or (128, 128)

        def _blk(dim, sgrid, cfg_blk):
            # A ceil scale grid at the config block size (DeepSeek's uniform 128x128, incl. partial last
            # block e.g. 576 -> 5 blocks) is the common case -- trust the config block. Only a grid that
            # is NOT the ceil-at-config-block (a coarser/per-tensor scale) derives the block by division;
            # never infer from exact divisibility alone (576 % 5 and 9 % 3 both mislead).
            if sgrid == -(-dim // cfg_blk):
                return cfg_blk
            if dim % sgrid == 0:
                return dim // sgrid
            # Neither: no block is known to place it, and guessing would scale rows wrongly.
            raise ValueError(
                f"block-FP8 dequant: a scale grid of {sgrid} fits neither the configured block "
                f"{cfg_blk} nor an even split of {dim}."
            )

        block_m = _blk(rows, scale_rows, wbs[0])
        block_n = _blk(cols, scale_cols, wbs[1])
        # Scale q, its own copy, in place: its whole column blocks through a view, then a partial
        # last one. The scales are tiled over the rows only, so no full-size fp32 tile is built.
        s = scales.to(torch.float32).repeat_interleave(block_m, dim=-2)[..., :rows, :]
        whole = cols // block_n
        q[..., : whole * block_n].unflatten(-1, (whole, block_n)).mul_(s[..., :whole, None])
        if whole < scale_cols:
            q[..., whole * block_n :].mul_(s[..., whole:])
        return q.to(out_dtype)

    _dequantize_one._modelopt_replaced = stock  # type: ignore[attr-defined]

    # --- Fix the routed-expert block-FP8 load corruption (transformers 5.9) ---------------------
    # The FP8 quantizer's update_weight_conversions PREPENDS Fp8Dequantize to each converter's
    # operations, so for the fused-MoE experts converter operations[0] becomes Fp8Dequantize instead
    # of the original MergeModulelist. The state-dict loader only assigns a per-expert tensor_idx when
    # ``isinstance(mapping.operations[0], MergeModulelist)`` (core_model_loading.py) -- with the prepend
    # that check fails, tensor_idx becomes None, and GroupedGemmParallel.shard_tensor then row-slices
    # each per-expert (2048,7168) weight to param[rank*local:(rank+1)*local] = (16,7168) and slices the
    # scales full/empty per rank. Result: gate_up_proj loads as (256,32,7168), a grouped-GEMM contraction
    # mismatch at calibration. Fix: FUSE the prepended Fp8Dequantize into the expert MergeModulelist (a
    # MergeModulelist subclass that dequantizes each per-expert (weight,scale) pair, dropping scales, then
    # stacks) so operations[0] IS a MergeModulelist again -- the loader assigns tensor_idx (whole-expert
    # selection + EP shard) and Concatenate still runs after scales are dropped. Idempotent (flag-guarded).
    try:
        from transformers.core_model_loading import MergeModulelist as _MergeModulelist
        from transformers.core_model_loading import WeightConverter as _WeightConverter
        from transformers.quantizers.quantizer_finegrained_fp8 import (
            FineGrainedFP8HfQuantizer as _FineGrainedFP8HfQuantizer,
        )

        # Fuse the prepended Fp8Dequantize INTO the expert MergeModulelist: dequantize each per-expert
        # (weight, scale) pair -- dropping scales -- then stack, exactly as the intended
        # [Fp8Dequantize, MergeModulelist, Concatenate] chain does, but packaged as a single op that
        # *is a* MergeModulelist. That keeps operations[0] a MergeModulelist so the loader assigns each
        # per-expert its tensor_idx (whole-expert selection + EP shard) AND Concatenate still runs after
        # dequant has dropped the scales (Concatenate cats every remaining source pattern, so it must not
        # see scale keys). Net execution is identical to upstream's intent; only the op layout changes.
        class _DequantThenMerge(_MergeModulelist):
            def __init__(self, deq, dim=0):
                super().__init__(dim)
                self._deq = deq

            def convert(self, input_dict, source_patterns=None, target_patterns=None, **kwargs):
                deq_out = self._deq.convert(
                    input_dict,
                    source_patterns=source_patterns,
                    target_patterns=target_patterns,
                    **kwargs,
                )
                return super().convert(
                    deq_out,
                    source_patterns=source_patterns,
                    target_patterns=target_patterns,
                    **kwargs,
                )

        # A transformers without the hook prepends no dequant to the expert converters: nothing to fuse.
        if hasattr(_FineGrainedFP8HfQuantizer, "update_weight_conversions") and not getattr(
            _FineGrainedFP8HfQuantizer, "_modelopt_uwc_patched", False
        ):
            _orig_uwc = _FineGrainedFP8HfQuantizer.update_weight_conversions

            # Only reached on transformers < 5.10.1, or a newer one posing as it (the unit tests),
            # where 5.21+ passes the model too.
            @functools.wraps(_orig_uwc)
            def _uwc_fixed(self, weight_conversions, *args, **kwargs):
                convs = _orig_uwc(self, weight_conversions, *args, **kwargs)
                for conv in convs:
                    ops = getattr(conv, "operations", None)
                    # Match the expert converter update_weight_conversions produced:
                    # [Fp8Dequantize, MergeModulelist, <Concatenate...>]. Fuse ops[0]+ops[1].
                    if (
                        isinstance(conv, _WeightConverter)
                        and ops
                        and len(ops) >= 2
                        and isinstance(ops[0], _fp8.Fp8Dequantize)
                        and isinstance(ops[1], _MergeModulelist)
                    ):
                        deq, mml = ops[0], ops[1]
                        ops[:2] = [_DequantThenMerge(deq, dim=mml.dim)]
                return convs

            _FineGrainedFP8HfQuantizer.update_weight_conversions = _uwc_fixed
            _FineGrainedFP8HfQuantizer._modelopt_uwc_patched = True
    except Exception as e:
        # Unpatched, every routed expert would load sliced apart from its scales (see above).
        raise RuntimeError(
            f"block-FP8 load: could not fuse transformers' expert dequant into its merge ({e})."
        ) from e

    # Rebound once the fuse is in, so a refused patch leaves transformers as it was.
    _fp8.Fp8Dequantize._dequantize_one = _dequantize_one
    _FINEGRAINED_FP8_PATCHED = True


def _fsdp2_shard_dense(model: nn.Module, fsdp_mesh, expert_modules) -> int:
    """FSDP2-shard the dense part over ``fsdp_mesh``, block by block; return the blocks wrapped.

    Each :func:`_fsdp2_wrap_modules` block is wrapped whole: ``fully_shard`` swaps a wrapped module's
    class, and quantization and export recognize attention and linear modules by class, so those stay
    plain inside the block. The routed experts (EP-sharded) and params off the model's dtype are left
    out; the root (embeddings, LM head, final norm) is not wrapped and stays replicated.
    """
    # The experts are EP-sharded already; a block ignores the ones it does not hold.
    ignored_params = _off_dtype_params(model)
    for em in expert_modules:
        ignored_params.update(em.parameters(recurse=True))
    ignored_param_ids = {id(p) for p in ignored_params}  # id-based: Tensor.__eq__ is elementwise

    # Only the outermost blocks: a model listing a container and its blocks (Kimi's MoonViT) would
    # wrap a child of a wrapped module, which fully_shard refuses (overlapping meshes).
    wrap_modules = _fsdp2_wrap_modules(model)
    wrap_ids = {id(m) for m in wrap_modules}
    nested_ids: set = set()
    for m in wrap_modules:
        for c in m.modules():
            if id(c) != id(m) and id(c) in wrap_ids:
                nested_ids.add(id(c))
    wrap_modules = [m for m in wrap_modules if id(m) not in nested_ids]

    n = 0
    for layer in wrap_modules:
        layer_ignored = set(ignored_params)  # experts + any pre-sharded dense (below)
        has_shardable = False
        for name, p in list(layer.named_parameters(recurse=True)):
            if id(p) in ignored_param_ids:
                continue
            if isinstance(p.data, DTensor):
                if all(isinstance(pl, Replicate) for pl in p.data.placements):
                    # Re-registered as a plain Parameter (a free view): assigning .data would keep the
                    # DTensor parameter, which fully_shard would place on two meshes.
                    owner_name, _, leaf = name.rpartition(".")
                    owner = layer.get_submodule(owner_name) if owner_name else layer
                    setattr(
                        owner,
                        leaf,
                        nn.Parameter(p.data.to_local(), requires_grad=p.requires_grad),
                    )
                else:
                    layer_ignored.add(
                        p
                    )  # already sharded by the loader (TP) -> leave it distributed
                    continue
            has_shardable = True
        if not has_shardable:
            continue  # nothing left to FSDP-shard in this layer (all expert / already-sharded)
        fully_shard(
            layer,
            mesh=fsdp_mesh,
            reshard_after_forward=True,
            ignored_params=layer_ignored,
        )
        n += 1
    if not n:
        # The dense params were forced to meta for this sharding; with nothing sharded, the load would
        # materialize the whole dense part on every rank, which the plan shards it to avoid.
        raise RuntimeError(
            f"Sharding the dense part found {len(wrap_modules)} block(s) but no dense parameter to "
            "shard in any of them (each is a routed expert's, already sharded, or off the model's "
            "dominant dtype), so every rank would hold the whole dense part. Replicate the dense "
            "part instead (MODELOPT_FSDP_SIZE=1)."
        )
    return n


# The checkpoint formats load_and_prepare_ep dequantizes as it loads, beside unquantized ones (None).
# Not MXFP4: transformers dequantizes it into GPT-OSS's transposed expert layout, whatever the model's.
# fp8 is block FP8; _ckpt_quant_method calls per-tensor FP8 fp8-per-tensor, which the load refuses.
_EP_SOURCE_FORMATS: frozenset[str | None] = frozenset({None, "fp8"})

# The ep_plan styles the expert-parallel load swaps for its torch_a2a styles.
_EP_STYLE_SWAP = {
    "ep_router": "torch_a2a_router",
    "moe_tp_experts": "torch_a2a_experts",
    "nemotron_experts_ep": "torch_a2a_experts",
    # transformers 5.19+ (its own all-to-all dispatch).
    "ep_dispatch_experts": "torch_a2a_experts",
}


# The style a kept plan replicates a module under the routed experts with (5.20+ post-expert norms).
_EP_REPLICA_STYLE = "replicated_with_grad_allreduce"


def _ep_kept_plan(ep_plan: dict[str, str]) -> dict[str, str]:
    """The entries of ``ep_plan`` the expert-parallel load keeps; it drops any other.

    The styles it swaps, grouped_gemm, and a norm under the routed experts replicated with its
    gradient summed over the expert-parallel group (5.20+ post-expert norms, e.g. Muse Spark's). Not
    that style on a dense module, whose gradient would sum over ranks that saw other tokens.
    """
    containers = _routed_expert_keys(ep_plan)
    return {
        name: style
        for name, style in ep_plan.items()
        if style in {"grouped_gemm", *_EP_STYLE_SWAP}
        or (style == _EP_REPLICA_STYLE and any(name.startswith(key + ".") for key in containers))
    }


def _foreign_class_on_path(model: nn.Module, name: str) -> type | None:
    """The first class from ``model`` down to its submodule ``name`` transformers did not define.

    Transformers' are those defined under ``transformers.models``, and plain ``torch.nn``
    containers. With none foreign, every constructor that sizes the submodule's tensors is
    transformers' own, which sizes them from the config. The check trusts a class as transformers
    defines it: code that patches its constructor, or rewrites its ``__module__``, has replaced
    transformers' code. A constructor that sized a tensor short would leave the checkpoint's
    whole tensor mismatched, which ``from_pretrained`` refuses unless a sharding style slices it,
    the slice the definition check in :func:`_record_ep_replicas` catches.
    """
    containers = (nn.ModuleList, nn.ModuleDict, nn.Sequential)
    module = model
    for part in ["", *name.split(".")]:
        module = module.get_submodule(part)
        native = type(module).__module__.startswith("transformers.models.")
        if not (native or type(module) in containers):
            return type(module)
    return None


def _record_ep_replicas(
    model: nn.Module, ep_plan: dict[str, str], build_definition: "Callable[[], nn.Module]"
) -> None:
    """Record on each module the load replicated under the routed experts its whole tensors' shapes.

    The modules are those the kept plan styles ``replicated_with_grad_allreduce`` (5.20+ post-expert
    norms) that transformers built, every module from the root down being a transformers class
    (:func:`_foreign_class_on_path`): a native norm that remote or third-party code builds may be
    sized by the world size, in the definition too. That style only adds gradient hooks, so a
    tensor is recorded only at the shape the model's definition gives it, which catches a slice a
    sharding style made at load: ``build_definition()``, the model built from its config on the
    meta device, once and only for a model with such a module. A definition that cannot be built
    records nothing. The export refuses any plain tensor under the experts without this record.
    """
    keys = {k for k, s in _ep_kept_plan(ep_plan).items() if s == _EP_REPLICA_STYLE}
    modules, foreign = {}, {}
    for name, module in moe._modules_named_by(model, keys).items():
        cls = _foreign_class_on_path(model, name)
        if cls is None:
            modules[name] = module
        else:
            foreign.setdefault(f"{cls.__module__}.{cls.__qualname__}", []).append(name)
    for cls_name, names in foreign.items():
        warn_rank_0(
            f"The expert-parallel export cannot write {sorted(names)[:3]}: {cls_name} on their "
            "path is not a transformers class, so the load cannot vouch that they are whole."
        )
    if not modules:
        return
    try:
        definition = build_definition()
    except Exception as e:  # e.g. code that does not build on the meta device
        warnings.warn(
            f"The expert-parallel export cannot write {sorted(modules)[:3]}: building the model's "
            f"definition to check their full shapes failed ({type(e).__name__}: {e})."
        )
        return
    for name, module in modules.items():
        try:
            declared = definition.get_submodule(name)
        except AttributeError:
            continue
        full = {
            n: tuple(t.shape)
            for n, t in chain(
                declared.named_parameters(recurse=False), declared.named_buffers(recurse=False)
            )
        }
        tensors = chain(module.named_parameters(recurse=False), module.named_buffers(recurse=False))
        record = {
            n: tuple(t.shape)
            for n, t in tensors
            if not t.is_meta and not isinstance(t, DTensor) and full.get(n) == tuple(t.shape)
        }
        setattr(module, moe.EP_REPLICAS_ATTR, record)


def _swapped_ep_plan(ep_plan: dict[str, str]) -> dict[str, str]:
    """The kept plan with the torch_a2a styles the expert-parallel load swaps in."""
    swapped = {k: _EP_STYLE_SWAP.get(v, v) for k, v in _ep_kept_plan(ep_plan).items()}
    # Tag every routed-experts container torch_a2a_experts, found as the plan's decision finds them:
    # some plans style only their parameters, grouped_gemm.
    swapped.update(dict.fromkeys(_routed_expert_keys(ep_plan), "torch_a2a_experts"))
    return swapped


def _ep_plan_refusal(ep_plan: dict[str, str]) -> str | None:
    """Why the expert-parallel load refuses ``ep_plan``'s styles, or ``None``: by the plan alone."""
    if not _routed_expert_keys(ep_plan):
        return (
            f"base_model_ep_plan={ep_plan} styles no routed experts ({', '.join(_EXPERTS_STYLES)} "
            "or grouped_gemm), so this load would leave them whole on every rank."
        )
    # Only grouped_gemm entries shard an expert's weights here: the torch_a2a styles the
    # containers take for the load shard nothing themselves (any other style is refused below).
    unsharded = sorted(
        key
        for key in _routed_expert_keys(ep_plan)
        if not any(
            style == "grouped_gemm" and name.startswith(key + ".")
            for name, style in ep_plan.items()
        )
    )
    if unsharded:
        return (
            f"base_model_ep_plan={ep_plan} shards no weights of {', '.join(unsharded)} through "
            "grouped_gemm, the only expert-weight style this load shards by, so every rank would "
            "hold every expert."
        )
    # The load drops any other style an expert weight takes, so that weight would load whole
    # beside its sharded siblings, and the grouped forward would pair slices of different experts.
    containers, kept = _routed_expert_keys(ep_plan), _ep_kept_plan(ep_plan)
    dropped = sorted(
        name
        for name in ep_plan
        if name not in kept
        and name not in containers
        and any(name.startswith(key + ".") for key in containers)
    )
    if dropped:
        return (
            f"base_model_ep_plan={ep_plan} styles {', '.join(dropped)} by a style this load "
            "drops, so those expert weights would load whole on every rank beside their sharded "
            "siblings."
        )
    return None


def _prepare_refusal(hf_config, ckpt_path: str, trust_remote_code: bool) -> ValueError | None:
    """Why the model spec's ``prepare`` would refuse this checkpoint, or ``None``.

    ``prepare`` runs only once the plan is decided expert-parallel, so the decision asks first
    (``EPSpec.prepare_refusal``): a checkpoint it refuses cannot be expert-parallel here.
    """
    ep = _ep_spec(hf_config.model_type)
    if ep is None or ep.prepare_refusal is None:
        return None
    why = ep.prepare_refusal(hf_config, ckpt_path=ckpt_path, trust_remote_code=trust_remote_code)
    return ValueError(why) if why is not None else None


def _ep_load_refusal(hf_config, ep_plan: dict[str, str]) -> Exception | None:
    """The error the expert-parallel load refuses this model with, by its config, or ``None``.

    A checkpoint format the load does not take (``NotImplementedError``) and the plan's styles
    (``ValueError``); the rest shows only as the experts load. A model spec ruling expert
    parallelism out, or the transformers release it needs, is not asked here: the plan decision and
    the load ask the spec first (:func:`~modelopt.torch.utils.moe.check_distributed_support`).
    """
    # The formats it takes include those the spec's prepare, which runs only once the plan is
    # decided, has the experts decompress as they load.
    ep = _ep_spec(hf_config.model_type)
    takes = _EP_SOURCE_FORMATS | frozenset(ep.decompressed_formats if ep is not None else ())
    if (method := _ckpt_quant_method(hf_config)) not in takes:
        return NotImplementedError(
            f"The expert-parallel load cannot dequantize a {method!r} checkpoint; an unquantized "
            "copy of the model would load expert-parallel."
        )
    refusal = _ep_plan_refusal(ep_plan)
    return ValueError(refusal) if refusal is not None else None


def _decompressed_as_loaded(cfg) -> bool:
    """Whether a model spec installed the on-the-fly decompressor for this config's checkpoint."""
    # Importing modelopt.torch.models registers every model spec; only expert-parallel loads need them.
    from modelopt.torch.models import _onfly_decompress

    return _onfly_decompress.is_marked(cfg)


def _ckpt_quant_method(cfg, ckpt_path: str | None = None):
    """Return the checkpoint's native quantization method, or ``None``.

    Return the checkpoint's native quantization method (e.g. ``"fp8"`` for block-fp8 DeepSeek-V3),
    or ``None`` if the checkpoint isn't natively quantized. Checks the top config, then a VLM's
    ``text_config`` or ``llm_config``. Per-tensor FP8 (AutoFP8's), which names the same method as
    block FP8 but no ``weight_block_size``, is ``"fp8-per-tensor"``. transformers' FP8 config object
    fills in a 128x128 block whatever the checkpoint names, so for one the ``config.json`` in
    ``ckpt_path`` says whether the checkpoint names a block; without a readable one (a Hub ID, say)
    it is ``"fp8-unverified"``, for the load to refuse rather than guess.
    """
    for c in config_levels(cfg):
        qc = getattr(c, "quantization_config", None)
        m = qc.get("quant_method") if isinstance(qc, dict) else getattr(qc, "quant_method", None)
        if m:
            # transformers' config objects carry a QuantizationMethod enum, whose str() is not its value.
            m = str(getattr(m, "value", m))
            if not isinstance(qc, dict) and m == "fp8":
                qc = _config_json_quantization(ckpt_path)
                if qc is None:
                    return "fp8-unverified"
            block = (
                qc.get("weight_block_size")
                if isinstance(qc, dict)
                else getattr(qc, "weight_block_size", None)
            )
            # transformers reads per-tensor FP8 as 128x128 blocks and loads its weights unscaled.
            return "fp8-per-tensor" if m == "fp8" and not block else m
    return None


def _ckpt_is_pack_quantized(cfg) -> bool:
    """Whether any config level names the ``pack-quantized`` format, whose weights need unpacking.

    Reads the levels :func:`_ckpt_quant_method` reads: the top config, a VLM's ``text_config``
    (Kimi K2.5's) and ``llm_config``, each a dict or a config object. Any level counts, whatever
    format another level names: packed weights load wrong without the unpacking.
    """
    for c in config_levels(cfg):
        qc = getattr(c, "quantization_config", None)
        fmt = qc.get("format") if isinstance(qc, dict) else getattr(qc, "format", None)
        # A config object may carry an enum, whose str() is not its value.
        if str(getattr(fmt, "value", fmt)) == "pack-quantized":
            return True
    return False


def _config_json_quantization(ckpt_path: str | None) -> dict | None:
    """The ``quantization_config`` the checkpoint's own ``config.json`` names, or ``None``.

    Read as stored: the top level, else a VLM's text or LLM config, where :func:`_ckpt_quant_method`
    looks too.
    """
    if not ckpt_path:
        return None
    try:
        with open(os.path.join(ckpt_path, "config.json")) as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):  # valid JSON, but no config
        return None
    for c in (raw, raw.get("text_config"), raw.get("llm_config")):
        qc = c.get("quantization_config") if isinstance(c, dict) else None
        if isinstance(qc, dict):
            return qc
    return None


_UNDECLARED = object()


def _declared_ep_plan(ckpt_dir: str, hf_config, ep_cfg):
    """The plan the checkpoint's ``config.json`` declares for ``ep_cfg``, or ``_UNDECLARED``.

    ``ep_cfg`` is ``hf_config`` or one of its nested configs, and the plan is read from the same
    place in the file. Read from the file, not the config: a plan the config carries besides is
    ModelOpt's -- the one a model spec attaches
    (:func:`~modelopt.torch.utils.moe.apply_distributed_support`) -- the config class's, or one set
    on a config passed to the load, and the loaded model keeps none of them: an export writes out
    what the checkpoint declares, if anything. A file this rank cannot read as a JSON object
    declares none, with a warning on this rank, which may be the only one that cannot: what the
    checkpoint declared is lost to its model's config then.
    """
    path = os.path.join(ckpt_dir, "config.json")
    keeps_none = (
        f"so rank {dist.rank()}'s model keeps no expert-parallel plan of its own, and an export "
        "from it writes none"
    )
    try:
        with open(path, encoding="utf-8") as f:
            source = json.load(f)
    except (OSError, ValueError) as e:
        warnings.warn(f"Cannot read {path} ({e}), {keeps_none}.")
        return _UNDECLARED
    if not isinstance(source, dict):
        warnings.warn(f"{path} is not a JSON object, {keeps_none}.")
        return _UNDECLARED
    if ep_cfg is not hf_config:
        attr = next((a for a in _SUB_CONFIG_ATTRS if getattr(hf_config, a, None) is ep_cfg), None)
        source = source.get(attr) if attr else None
    if isinstance(source, dict) and "base_model_ep_plan" in source:
        return source["base_model_ep_plan"]
    return _UNDECLARED


def _transformers_mesh_builder():
    """The module whose ``initialize_distributed_mesh`` ``from_pretrained`` calls, or ``None``.

    Newer transformers drops ``from_pretrained``'s ``device_mesh`` once ``distributed_config`` is
    given: it builds its own world-sized ``tp`` mesh from the config's sizes. That shards the experts
    over every rank instead of this rank's EP group whenever the EP degree is below the world size.
    Older releases honor ``device_mesh`` and have no such builder.
    """
    try:
        import transformers.distributed.mixin as mixin
    except ImportError:
        return None
    return mixin if hasattr(mixin, "initialize_distributed_mesh") else None


def _hf_keeps_ep_apart() -> bool:
    """Whether transformers (5.19+) applies an ``ep_plan`` only through its own expert dispatch."""
    return "ep_size" in {f.name for f in dataclasses.fields(hf_distributed.DistributedConfig)}


@contextlib.contextmanager
def _experts_sharded_over(ep_mesh, distributed_config):
    """Make ``from_pretrained`` shard the experts over ``ep_mesh`` on releases that build their own mesh.

    Only the load given ``distributed_config`` is affected; any other load delegates unchanged.
    """
    mixin = _transformers_mesh_builder()
    if mixin is None:
        yield
        return

    class _OneMesh:
        """transformers 5.19+'s mesh manager, with ``ep_mesh`` for every axis it asks for."""

        def get_mesh(self, dims):
            return ep_mesh

    manager = _OneMesh() if _hf_keeps_ep_apart() else ep_mesh
    original = mixin.initialize_distributed_mesh

    def _ep_mesh(config, *args, **kwargs):
        if config is not distributed_config:
            return original(config, *args, **kwargs)
        index = torch.cuda.current_device() if ep_mesh.device_type == "cuda" else None
        return torch.device(ep_mesh.device_type, index), manager

    patches: list[tuple[Any, str, Any]] = [(mixin, "initialize_distributed_mesh", _ep_mesh)]
    distributor = getattr(mixin, "DistributedMixin", None) if _hf_keeps_ep_apart() else None
    if distributor is not None:
        distribute = vars(distributor)["maybe_distribute_model"].__func__

        def _expert_plan_only(cls, model, config, mesh_manager, *args, **kwargs):
            if mesh_manager is manager:
                # 5.19+ applies an ep_plan only for its own dispatch: the TP path applies the
                # (swapped) expert plan instead, with no dense TP nor the embedding it would shard.
                model.tp_plan = model.ep_plan
            return distribute(cls, model, config, mesh_manager, *args, **kwargs)

        patches.append((distributor, "maybe_distribute_model", classmethod(_expert_plan_only)))
    # Every original is read before anything is patched, so a failed lookup patches nothing.
    originals = [(obj, attr, vars(obj)[attr]) for obj, attr, _ in patches]
    try:
        for obj, attr, patched in patches:
            setattr(obj, attr, patched)
        yield
    finally:
        for obj, attr, kept in originals:
            setattr(obj, attr, kept)


# Held through an expert-parallel load, from its entry to its final barrier: an overlapping load's
# collectives would pair with this one's, and its transformers hooks would restore each other's
# originals. The warmup and dense-on-meta hooks act on any load meanwhile, so another
# from_pretrained during an expert-parallel load is unsupported.
_EP_LOAD_HOOKS = threading.Lock()


@contextlib.contextmanager
def _one_ep_load_at_a_time():
    """Refuse an expert-parallel load while another one in this process has transformers hooked."""
    if not _EP_LOAD_HOOKS.acquire(blocking=False):
        raise RuntimeError("another expert-parallel load is in progress: load one model at a time.")
    try:
        yield
    finally:
        _EP_LOAD_HOOKS.release()


@contextlib.contextmanager
def _ep_dense_meta_load(is_expert):
    """Keep the dense ``.weight``/``.bias`` on ``meta`` through ``from_pretrained``.

    transformers places expert params through its TP branch, which never asks ``get_device``, and every
    other param where ``get_device`` says: ``"meta"`` for a dense key leaves it for
    :func:`_load_ep_dense_distributed` to shard and load. Buffers load as usual unless named
    ``.weight``/``.bias``, which no supported MoE has: such a buffer would go to ``meta`` too, where
    the meta+DCP load refuses it. ``get_device`` is patched in every module the loader looks it up in.
    """
    loader = getattr(hf_modeling_utils, "convert_and_load_state_dict_in_model", None)
    mods = {hf_modeling_utils}
    loader_module = getattr(loader, "__module__", None)
    dm = sys.modules.get(loader_module) if loader_module else None
    if dm is not None:
        mods.add(dm)
    targets = [m for m in mods if hasattr(m, "get_device")]
    if not targets:
        raise RuntimeError(
            "Sharding the dense part keeps it off the device during from_pretrained through "
            f"transformers' get_device, which none of {sorted(m.__name__ for m in mods)} has on "
            f"transformers {transformers.__version__}. Set MODELOPT_FSDP_SIZE=1 if the dense part "
            "fits one GPU."
        )

    def _dense_weight(key) -> bool:
        k = str(key)
        return k.endswith((".weight", ".bias")) and not is_expert(k)

    saved = [(m, m.get_device) for m in targets]

    def _make(orig):
        def patched(device_map, key, *args, **kwargs):
            if _dense_weight(key):
                return "meta"
            return orig(device_map, key, *args, **kwargs)

        return patched

    try:
        for m, orig in saved:
            m.get_device = _make(orig)
        yield
    finally:
        for m, orig in saved:
            m.get_device = orig


def _load_ep_dense_distributed(model, fsdp_mesh, local_dir, is_expert, expert_modules):
    """FSDP2-shard the meta dense part over ``fsdp_mesh`` and DCP-load each rank's shard of it.

    The dense ``.weight``/``.bias`` params arrive on meta (:func:`_ep_dense_meta_load`); the experts,
    already loaded and EP-sharded, are left as they are. Returns the number of layers sharded.
    """
    # The GPU the rank is bound to, as the experts and FSDP2's compute are: not the one its local
    # rank numbers, which a launch showing each process one GPU does not bind.
    cuda = fsdp_mesh.device_type == "cuda"
    device = torch.device(fsdp_mesh.device_type, _own_gpu_index() if cuda else None)
    # A rank failing to wrap (out of memory, say) fails every rank here, before DCP's collectives.
    with _refused_together("the dense part's FSDP2 wrapping", alone=False):
        n_dense = _fsdp2_shard_dense(model, fsdp_mesh, expert_modules)
        # Every alias of a tied param: the checkpoint may store the one named_parameters() drops.
        dense_names = {
            n
            for n, _ in model.named_parameters(remove_duplicate=False)
            if n.endswith((".weight", ".bias")) and not is_expert(n)
        }
    print_rank_0(
        f"[ep] dense-distributed load: FSDP2-sharded {n_dense} dense module(s); "
        f"meta+DCP-loading {len(dense_names)} dense param(s) (experts left EP-sharded)"
    )
    _meta_dcp_load(model, local_dir, device, load_names=dense_names)
    return n_dense


# Refused at entry, before any collective, and held until it returns.
@_one_ep_load_at_a_time()
def load_and_prepare_ep(
    ckpt_path: str,
    plan: DistributionPlan,
    trust_remote_code: bool = False,
    attn_implementation: str | None = None,
    freeze: bool = True,
    hf_config=None,
    require_lm_head: bool = True,
    hub_options: dict | None = None,
) -> nn.Module:
    """Load a MoE causal LM expert-parallel for PTQ: each rank holds its share of the routed experts.

    Collective: every rank of the process group calls it with the same ``plan``, an expert-parallel
    :class:`~modelopt.torch.utils.distributed.DistributionPlan` for the whole group. The caller sets
    the group up and binds each rank to its own GPU first, as
    :func:`~modelopt.torch.utils.distributed.distributed_run` does. Each rank holds
    ``num_experts / ep_size`` routed experts and a replica of the dense part, and tokens reach their
    experts' ranks by all-to-all, so every rank must calibrate on data of its own.

    It loads unquantized checkpoints on transformers 5.7 or later, and block-FP8 ones, which it
    dequantizes as they load, on 5.8 or later. A refusal on any rank -- of its transformers, the
    config, the checkpoint, its GPU, or in the load -- raises on every rank. In the load that rests
    on ``from_pretrained`` running no collective, as transformers' expert-parallel load does not on
    5.7 through 5.23.

    With ``plan.dense == "fsdp"`` the dense part is FSDP2-sharded over the ``ep`` group instead,
    each rank loading only its shard: for a model whose dense part does not fit one GPU. A block-FP8
    checkpoint cannot be loaded that way: Distributed Checkpoint reads it as stored, with no
    dequantization.

    The model builds with its LM head where an auto class builds one; ``require_lm_head=False``
    builds a VLM without it. Without ``hf_config`` every rank reads the checkpoint's config itself;
    on many ranks, pass it. ``hub_options`` (``token``, ``cache_dir``, ``local_files_only``, as
    :func:`load_pretrained` takes them) go to the checkpoint's download, its config read and
    ``from_pretrained``. The caller records the plan on the model
    (:func:`~modelopt.torch.utils.distributed.set_distribution_plan`), as :func:`load_pretrained`
    does; :func:`~modelopt.torch.utils.moe.expert_parallel_mesh` then finds its mesh.
    """
    if not plan.is_expert_parallel:
        raise ValueError(f"{plan!r} shards no routed experts, which is what this load is for.")
    if plan.is_fsdp_dense and plan.edp > 1:
        # Refused before the load: the export, after the whole calibration, is what cannot write it.
        raise NotImplementedError(
            f"{plan!r} FSDP2-shards the dense part within each of {plan.edp} expert-data-parallel "
            "replicas, a layout the export cannot write yet. Set MODELOPT_EP_DEGREE to the world "
            "size if it divides the expert count, or MODELOPT_FSDP_SIZE=1 if the dense part fits "
            "one GPU."
        )
    # Bringing the group up is the launcher's job; this load needs it live and device-bound.
    if not dist.is_initialized():
        raise RuntimeError(
            "load_and_prepare_ep requires a live, device-bound process group; set it up first, e.g. "
            "with modelopt.torch.utils.distributed.distributed_run() under torchrun."
        )
    if plan.world_size != dist.size():
        raise ValueError(
            f"{plan!r} is for {plan.world_size} ranks, but this run has {dist.size()}."
        )
    world_size, ep_degree, edp = plan.world_size, plan.ep_size, plan.edp
    hub_options = dict(hub_options or {})
    # Each rank checks its own transformers, the config it reads or was handed, and the plan against
    # it: one refusing fails every rank here, before the checkpoint's fetch and the meshes.
    with _refused_together("the expert-parallel load's checks", alone=False):
        # 5.7 is the first release that builds a model with the torch_a2a experts.
        moe.require_transformers(
            _EP_MIN_TRANSFORMERS,
            "ModelOpt DP=EP expert-parallel PTQ (transformers MoE EP framework)",
        )
        if hf_config is None:
            config_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code, **hub_options}
            if attn_implementation is not None:
                config_kwargs["attn_implementation"] = attn_implementation
            hf_config = AutoConfig.from_pretrained(ckpt_path, **config_kwargs)
        # A model spec ruling expert parallelism out, or stating a later transformers, refuses it
        # first, as load_pretrained does, for an EP degree asked for or a plan handed in: no other
        # checkpoint of the model, nor a plan of its own, would load.
        check_distributed_support(hf_config.model_type)
        quant_method = _ckpt_quant_method(hf_config, ckpt_path)
        if quant_method == "fp8":
            # 5.8 added the hooks block-fp8 is dequantized through (Fp8Dequantize._dequantize_one,
            # update_weight_conversions). On 5.7 the experts' converter takes their fp8 weights before
            # the dequant can, and they would load unscaled.
            moe.require_transformers("5.8", "Dequantizing a block-fp8 checkpoint expert-parallel")
        if plan.is_fsdp_dense and quant_method == "fp8":
            raise NotImplementedError(
                f"{plan!r}: the dense part of a block-fp8 checkpoint cannot be sharded: Distributed "
                "Checkpoint reads it as stored, with no dequantization. Plan dense='replicate'."
            )
        if quant_method == "fp8-per-tensor":
            # Not "cannot dequantize fp8", which it does: the block size it needs is what is missing.
            raise NotImplementedError(
                "The expert-parallel load dequantizes block-fp8 checkpoints, which name their block in "
                "quantization_config.weight_block_size, and this fp8 checkpoint names none: per-tensor "
                "scales (AutoFP8's) would load as 128x128 blocks, leaving the weights unscaled. Start "
                "from an unquantized copy of the model."
            )
        if quant_method == "fp8-unverified":
            raise NotImplementedError(
                "This fp8 config came in as transformers' config object, whose 128x128 block is a "
                f"default, and {ckpt_path!r} holds no config.json to say whether the checkpoint names "
                "one: per-tensor scales would load as blocks, leaving the weights unscaled. Hand the "
                "config as AutoConfig.from_pretrained reads it, or a local checkpoint."
            )
        if quant_method not in _EP_SOURCE_FORMATS and not _decompressed_as_loaded(hf_config):
            # transformers' own quantizer would load it as stored, for PTQ to treat as plain weights.
            dequantized = ", ".join(sorted(f for f in _EP_SOURCE_FORMATS if f))
            loads = "unquantized checkpoints" + (
                f" and dequantizes {dequantized}" if dequantized else ""
            )
            raise NotImplementedError(
                f"The expert-parallel load cannot dequantize a {quant_method!r} checkpoint: it loads "
                f"{loads}. Start from an unquantized copy of the model."
            )
        # The swapped plan is this load's own: the caller's config keeps the plan its checkpoint declares.
        hf_config = copy.deepcopy(hf_config)
        if _decompressed_as_loaded(hf_config):
            # The decompressor hands the experts over dequantized. Left on the config (Kimi-K2.5's
            # config class copies its text config's to the top level), the checkpoint's
            # quantization_config would build transformers' compressed-tensors quantizer, which from
            # 5.13 claims the same expert converters first. Deleted rather than set to None: before
            # 5.11 transformers takes any quantization_config attribute, None too, for a quantized
            # checkpoint. Every level _ckpt_quant_method reads is cleared.
            levels = config_levels(hf_config)
            for cfg in levels:
                vars(cfg).pop("quantization_config", None)
            # Checked once every level is cleared: a property forwarding to a nested level's is gone
            # then, while a class attribute, or a property of its own, is not.
            if kept := [cfg for cfg in levels if hasattr(cfg, "quantization_config")]:
                raise NotImplementedError(
                    f"{type(kept[0]).__name__} keeps quantization_config off its instance, so this "
                    "load cannot clear it, and transformers' own quantizer would compete with the "
                    "decompressor. Decompress the checkpoint first."
                )
        ep_cfg = _ep_config(hf_config)  # for VLMs the plan lives on .text_config
        ep_plan = dict(getattr(ep_cfg, "base_model_ep_plan", None) or {})
        if not ep_plan:
            raise ValueError("expert-parallel PTQ requires the model to declare base_model_ep_plan")
        # The plan's styles, which the plan decision gives way for too.
        if (refusal := _ep_load_refusal(hf_config, ep_plan)) is not None:
            raise refusal
        # The all-to-all transport needs every rank to hold as many experts, counted as the plan's
        # decision counts them; a count the config does not name is checked once the experts load.
        num_experts = _num_experts_from_config(ep_cfg)
        if num_experts % ep_degree:
            raise ValueError(
                f"{plan!r}: ep_size={ep_degree} must divide the {num_experts} routed experts, which the "
                "all-to-all transport shares out equally over the expert-parallel ranks."
            )

    # Each rank builds the meshes on the GPU it is bound to, and DeviceMesh binds one not bound yet
    # by its local rank. A rank that would so end up on no GPU, or on one another rank is on (as an
    # import that initializes CUDA leaves every rank of a launch that binds none), fails alone in the
    # meshes while the others wait: every rank decides from one gather, and all refuse alike.
    def gpu() -> tuple[bool, bool, str | None]:
        """Whether this rank has a GPU, whether it waits to be bound to one, and the bound one's UUID."""
        if not torch.cuda.is_initialized():
            return _has_own_gpu(), torch.cuda.is_available(), None
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return _has_own_gpu(), False, str(props.uuid)

    gpus = dist.all_reduce(
        "each rank's GPU",
        lambda: [gpu()],
        combine=lambda ranks: [g for facts in ranks for g in facts],
    )
    unbound = [rank for rank, (has, waits, _) in enumerate(gpus) if waits and not has]
    if unbound:
        raise RuntimeError(
            "The expert-parallel load builds its meshes on the GPU each rank is bound to, and rank(s) "
            f"{unbound} are bound to none yet, nor does their local rank name one they see. Bind each "
            "rank to its GPU before the load (torch.cuda.set_device), as distributed_run() does."
        )
    without = [rank for rank, (has, _, _) in enumerate(gpus) if not has]
    if without and len(without) < len(gpus):
        raise RuntimeError(
            "The expert-parallel load builds its meshes on each rank's own GPU, and rank(s) "
            f"{without} have none while the others have theirs. Run one process per GPU, as "
            "torchrun --nproc_per_node=<GPUs per node> does."
        )
    uuids = [uuid for _, _, uuid in gpus]
    shared = [rank for rank, uuid in enumerate(uuids) if uuid is not None and uuids.count(uuid) > 1]
    if shared:
        raise RuntimeError(
            "The expert-parallel load builds its meshes on the GPU each rank is bound to, and rank(s) "
            f"{shared} are bound to the same one. Bind each rank to its own GPU before the load "
            "(torch.cuda.set_device), as distributed_run() does."
        )
    dtype = getattr(hf_config, "dtype", None) or torch.bfloat16
    # The load and the export both read the local snapshot, made only once the checks pass, so a
    # refused load downloads nothing.
    compressed_names: set[str] = set()
    tensor_files: dict[str, str] | None = None  # read once, by the decompressing load's checks
    with _refused_together("the local checkpoint", alone=False):
        _, ckpt_path = ensure_local_checkpoint(ckpt_path, **hub_options)
        if _decompressed_as_loaded(hf_config):
            # Only the experts decompress as they load, and the config cannot say what else the
            # checkpoint compressed, or in which dtypes: what it stores is checked before anything
            # loads. Imported here for the reason _decompressed_as_loaded gives.
            from modelopt.torch.models import _onfly_decompress

            tensor_files = _onfly_decompress.check_compressed_keys(hf_config, ckpt_path)
            # Minus "weight": a float format's anchor is .weight itself, and an unplaced plain weight
            # is what the export has always carried as stored.
            compressed_names = set(_onfly_decompress.stored_names(hf_config)) - {"weight"}
            # An MTP layer is stored past the decoder layers the model builds, so its compressed
            # experts would be refused only after the whole load, by the check that follows it.
            # Refused here instead, before anything loads, from the names just read; that check
            # stays for any other shape. transformers 5.18 builds no decoder layer past
            # num_hidden_layers, so this refuses nothing that check would let through there.
            built = getattr(ep_cfg, "num_hidden_layers", None)
            past = (
                []
                if built is None
                else sorted(
                    name
                    for name in tensor_files
                    if name.rpartition(".")[2] in compressed_names
                    and (layer := re.search(r"(?:^|\.)layers\.(\d+)\.", name))
                    and int(layer[1]) >= built
                )
            )
            if past:
                raise NotImplementedError(
                    f"The checkpoint stores {len(past)} compressed tensors past the model's {built} "
                    f"decoder layers, such as {past[0]} (an MTP layer's, typically): the model builds "
                    "no parameter for them, and the export would copy them as stored, with no "
                    "quantization_config to read them. Decompress the checkpoint first."
                )
            # The files the load never opens (GLM-4.7's standalone mtp.safetensors, say) the export
            # copies as stored, and this load drops the config a compressed tensor there needs:
            # refused here too. A plain one is carried as before.
            sidecar = []
            for file_name in off_index_safetensors_files(ckpt_path):
                with safe_open(os.path.join(ckpt_path, file_name), framework="pt") as f:
                    sidecar += [
                        f"{file_name}'s {name}"
                        for name in f.keys()  # noqa: SIM118 - safe_open is not iterable
                        if name.rpartition(".")[2] in compressed_names
                    ]
            if sidecar:
                raise NotImplementedError(
                    f"The checkpoint stores {len(sidecar)} compressed tensors in files the load "
                    f"never opens, such as {sidecar[0]}: the export would copy them as stored, with "
                    "no quantization_config to read them. Decompress the checkpoint first."
                )

    # Experts are sharded over ``ep`` and replicated over ``edp``; the dense part is replicated over
    # the whole world (``dp``).
    sparse_moe_mesh = device_mesh.init_device_mesh(
        "cuda", (edp, ep_degree), mesh_dim_names=("edp", "ep")
    )
    dense_mesh = device_mesh.init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp",))
    ep_submesh = sparse_moe_mesh["ep"]

    # No tensor parallelism: tp_plan="auto" only switches on the path through which transformers
    # applies the expert plan, and the swapped plan holds expert entries only. Each argument goes on
    # DistributedConfig where this release has a field for it, else to from_pretrained.
    _dc_fields = {f.name for f in dataclasses.fields(hf_distributed.DistributedConfig)}
    _dc_has_tp_plan = "tp_plan" in _dc_fields
    dc_kwargs: dict[str, Any] = {"enable_expert_parallel": True}
    if _dc_has_tp_plan:
        dc_kwargs["tp_plan"] = "auto"
    if _transformers_mesh_builder() is not None and "tp_size" in _dc_fields:
        # This release sizes its own mesh from tp_size; _experts_sharded_over swaps in the EP mesh.
        dc_kwargs["tp_size"] = ep_degree
    if _hf_keeps_ep_apart():
        # 5.19+ applies an ep_plan only for its own dispatch: _experts_sharded_over has the TP path
        # apply the swapped expert plan over the EP mesh instead, as earlier releases did.
        dc_kwargs = {"tp_size": ep_degree}
    distributed_config = hf_distributed.DistributedConfig(**dc_kwargs)
    from_pretrained_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "device_mesh": ep_submesh,
        "distributed_config": distributed_config,
        "trust_remote_code": trust_remote_code,
        **hub_options,
    }
    if not _dc_has_tp_plan:
        from_pretrained_kwargs["tp_plan"] = "auto"
    if attn_implementation is not None:
        from_pretrained_kwargs["attn_implementation"] = attn_implementation
    # Native block-FP8 checkpoints (e.g. DeepSeek-V3: quantization_config.quant_method="fp8", e4m3 with
    # weight_block_size) must be DEQUANTIZED to the model dtype on load: ModelOpt PTQ inserts/exports quantizers on
    # plain bf16 Linears, and the EP grouped_gemm experts expect bf16 fused params -- not fp8 blocks with
    # weight_scale_inv. Mirror get_model's mxfp4 dequant-on-load, using FineGrainedFP8Config(dequantize=True).
    # (compressed-tensors pack-quantized experts, e.g. Kimi, are handled separately by the on-the-fly
    # decompressor plugin; here we only cover the native fp8 case.)
    if quant_method == "fp8":
        # transformers keeps the checkpoint's quantization_config, its weight_block_size included,
        # and takes only the loading attributes (dequantize) from this one.
        from_pretrained_kwargs["quantization_config"] = FineGrainedFP8Config(dequantize=True)
        print_rank_0(
            f"[ep] native block-fp8 checkpoint -> FineGrainedFP8Config(dequantize=True) -> {dtype}"
        )
    # Swap the plan to the torch_a2a styles and select the torch_a2a experts forward: tokens reach
    # their experts' ranks by all-to-all around the quantizable grouped GEMM.
    register_torch_a2a()  # idempotent; register the experts forward + the two styles, right before use
    # Keep expert-related entries (grouped_gemm expert params + the router/experts styles); DROP the TP
    # styles (a2a builds no TP group for them -> would shard attention across the wrong mesh).
    swapped_plan = _swapped_ep_plan(ep_plan)
    from_pretrained_kwargs["experts_implementation"] = "torch_a2a"
    ep_cfg.base_model_ep_plan = swapped_plan
    from_pretrained_kwargs["config"] = hf_config
    print_rank_0(f"[ep] ep_plan={swapped_plan} experts_implementation=torch_a2a")
    is_expert_fn = _make_expert_param_matcher(swapped_plan)
    # A sharded dense part stays on meta through from_pretrained, to be sharded and loaded below.
    _dense_ctx = (
        _ep_dense_meta_load(is_expert_fn) if plan.is_fsdp_dense else contextlib.nullcontext()
    )
    # A rank failing in the load fails every rank here, before the collectives below:
    # from_pretrained runs no collective, so the others finish it and meet the failure in the gather.
    with _refused_together("the expert-parallel load", alone=False):
        # The checkpoint's own plan, for the config the model keeps (below). The read raises on no
        # failure of the file's, but sits in this block regardless: a rank failing there alone
        # would leave the others in the load.
        declared_plan = _declared_ep_plan(ckpt_path, hf_config, ep_cfg)
        # The class the plan's decision chose, with its LM head where an auto class builds one.
        loader = _auto_class(hf_config, require_lm_head, trust_remote_code=trust_remote_code)
        print_rank_0(f"[ep] loader={loader.__name__} (require_lm_head={require_lm_head})")
        with (
            _ep_aware_caching_allocator_warmup(
                ep_degree,
                swapped_plan,
                dense_on_meta=plan.is_fsdp_dense,
                is_replica=_ep_replica_matcher(ep_plan),  # as the plan's decision counted them
            ),
            _dense_ctx,
            _experts_sharded_over(ep_submesh, distributed_config),
        ):
            if quant_method == "fp8":
                # Correct transformers' block-fp8 dequant to emit the model dtype. The patch is
                # class-wide and never undone, so later block-fp8 loads in this process keep it.
                _patch_finegrained_fp8_dequant(dtype)
            model = loader.from_pretrained(ckpt_path, **from_pretrained_kwargs)
        model.eval()
        # The config the model keeps goes back to the checkpoint's plan, as an export writes it out
        # and nothing without ModelOpt knows the torch_a2a styles.
        kept_config = getattr(model, "config", None)
        if kept_config is not None:
            kept_ep_config = _ep_config(kept_config)
            if declared_plan is _UNDECLARED:
                vars(kept_ep_config).pop("base_model_ep_plan", None)
            else:
                kept_ep_config.base_model_ep_plan = declared_plan
        if plan.is_fsdp_dense:
            meta = [n for n, p in model.named_parameters() if p.is_meta]
            dense_meta = [n for n in meta if not is_expert_fn(n)]
            if not dense_meta:
                # A transformers that places the dense part without asking get_device loads it whole
                # on every rank, which is what this layout exists to avoid, and would do so silently.
                raise RuntimeError(
                    "Sharding the dense part needs from_pretrained to leave it on meta, but no dense "
                    f"param came back on meta on transformers {transformers.__version__}: every rank "
                    "loaded the whole dense part. Set MODELOPT_FSDP_SIZE=1 if the dense part fits "
                    "one GPU."
                )
            print_rank_0(
                f"[ep] dense-meta load: {len(dense_meta)} dense param(s) on meta, "
                f"{len(meta) - len(dense_meta)} expert; e.g. {dense_meta[:3]}"
            )
        # The experts forward reads the implementation from the config when it runs, which
        # from_pretrained left on grouped_mm: torch_a2a on every (sub)config. An export writes none.
        for _m in model.modules():
            _cfg = getattr(_m, "config", None)
            if _cfg is not None and hasattr(_cfg, "_experts_implementation"):
                _cfg._experts_implementation = "torch_a2a"

        # The checkpoint tensors the model has no parameter for (an MTP head), worked out once, at load,
        # for the export to carry.
        unplaced = record_unplaced_source_keys(model, ckpt_path, tensor_files=tensor_files)
        # The export would copy them as stored, and this load dropped the quantization_config that
        # reads a compressed one, such as an MTP layer's experts. A suffix is enough to tell them:
        # check_compressed_keys refused any compressed tensor outside the experts.
        if carried := [key for key in unplaced if key.rpartition(".")[2] in compressed_names]:
            raise NotImplementedError(
                f"The checkpoint stores {len(carried)} compressed tensors the model has no parameter "
                f"for, such as {carried[0]}: the export would copy them as stored, with no "
                "quantization_config to read them. Decompress the checkpoint first."
            )

        # The model carries the ep submesh, for calibration to re-install the all-to-all forwards
        # over (expert_parallel_mesh); transformers sets it differently by release.
        model._device_mesh = ep_submesh
        if hasattr(model, "tie_weights"):
            model.tie_weights()
        if freeze:
            model.requires_grad_(False)

        # The tensors the load replicated whole under the experts, for the export to write once,
        # checked against the model built from a copy of its config (from_pretrained copied it too).
        _record_ep_replicas(
            model,
            ep_plan,
            lambda: build_meta_causal_lm(
                ckpt_path,
                trust_remote_code,
                None,
                copy.deepcopy(hf_config),
                auto_class=loader,
                include_buffers=True,
            ),
        )
        # The routed-expert containers, from the plan that drove the sharding.
        expert_modules = _routed_expert_modules(model, ep_plan)
        if not expert_modules:
            raise ValueError(
                f"base_model_ep_plan={ep_plan} names routed-expert containers that no module of "
                f"{type(model).__name__} matches, so calibration would reduce the experts' amax over "
                "ranks holding different experts. Quantize the model without expert parallelism."
            )
        # Calibration tells routed experts by their names, and reduces any other module's weight amax
        # over the expert-parallel group, which would merge the scales of different experts. Imported
        # here, as fsdp2_wrap does: the quantization package sits above this module.
        from modelopt.torch.quantization.model_calib import _is_routed_expert

        unnamed = [name for name in expert_modules if not _is_routed_expert(name)]
        if unnamed:
            raise NotImplementedError(
                f"Expert-parallel PTQ cannot calibrate {len(unnamed)} routed-expert container(s), e.g. "
                f"{unnamed[0]}: calibration tells routed experts by an 'experts' in their names, so it "
                "would merge their weight scales over ranks holding different experts. Quantize the "
                "model without expert parallelism."
            )
        if not num_experts:
            # The config names no count for the check before the load: the experts' weights carry it
            # whole as DTensors (transformers 5.16 on; 5.16.0 splits an uneven count without an error).
            # A count they do not show either is refused, as the distribution plan's decision refuses
            # a count it cannot read.
            counts = {
                param.shape[0]
                for module in expert_modules.values()
                for param in module.parameters(recurse=False)
                if isinstance(param, DTensor)
            }
            if not counts or any(count % ep_degree for count in counts):
                raise ValueError(
                    f"{plan!r}: ep_size={ep_degree} must divide the routed experts, which the all-to-all "
                    "transport shares out equally over the expert-parallel ranks; the config names no "
                    f"count, and the loaded experts' weights show {sorted(counts) or 'none'}."
                )
        # Each rank must hold its share of every container's experts, num_experts // ep_size: the share the
        # all-to-all transport routes tokens by. A load that leaves them whole on every rank (a plan whose
        # expert weights no style shards) or shards them over a mesh of another size would run without an
        # error, computing tokens against other experts' weights and merging the scales of different
        # experts. The check compares counts: it catches a wrong share, not a same-size mesh. A DTensor
        # (transformers 5.16 on) shows the whole count and this rank's share; a plain tensor shows the
        # share, checked against the config's count when it names one. A model whose containers show
        # neither, as containers owning no weights themselves would, is refused too: an unchecked share
        # passes as a correct one. The check reads the containers' weights together, so it relies on a
        # model's routed experts sharing one layout, as every transformers MoE's do.
        # Every rank refuses alike, whichever ranks hold a wrong share: the guard tells every rank.
        held = [
            (param.shape[0], param.to_local().shape[0])
            if isinstance(param, DTensor)
            else (num_experts, param.shape[0])
            for module in expert_modules.values()
            for param in module.parameters(recurse=False)
            if isinstance(param, DTensor) or num_experts
        ]
        if not held:
            raise RuntimeError(
                f"{plan!r}: no routed-expert weight shows how its experts are shared out over the "
                "expert-parallel ranks, so the all-to-all transport's expert-to-rank mapping cannot "
                "be checked. Quantize the model without expert parallelism."
            )
        wrong = sorted({(whole, share) for whole, share in held if share * ep_degree != whole})
        if wrong:
            whole, share = wrong[0]
            raise RuntimeError(
                f"{plan!r}: this rank holds {share} of a routed-expert container's {whole} experts, "
                f"not {whole // ep_degree}: they are not sharded over this rank's expert-parallel "
                "group, so the all-to-all transport would send tokens to ranks without their "
                "experts, and calibration would merge the scales of different experts."
            )
        _refuse_unquantizable_experts(expert_modules.values())

    # The dense part shards over the whole world, the experts' ranks: a forward's dense all-gathers
    # and expert all-to-alls then run in turn on the same ranks, so they cannot deadlock.
    if plan.is_fsdp_dense:
        dense_fsdp_mesh = dense_mesh["dp"]
        n_dense = _load_ep_dense_distributed(
            model, dense_fsdp_mesh, ckpt_path, is_expert_fn, expert_modules.values()
        )
        print_rank_0(
            f"[ep] dense sharded: FSDP2-sharded {n_dense} dense module(s) over the whole world, "
            f"mesh {dense_fsdp_mesh.mesh_dim_names}={tuple(dense_fsdp_mesh.shape)}; experts "
            "EP-sharded on ep"
        )

    # Each module's ParallelState for calibration's amax sync: dense modules reduce over the whole world;
    # routed experts reduce over their expert-data-parallel replicas, and share one input amax across the
    # layer's experts over the expert-parallel group. A size-1 axis is left unused (-1): no collective.
    def _axis(mesh):
        return mesh.get_group() if mesh.size() > 1 else -1

    _seed_parallel_states(
        model,
        expert_modules,
        dense_state=ParallelState(data_parallel_group=_axis(dense_mesh["dp"])),
        expert_state=ParallelState(
            data_parallel_group=_axis(sparse_moe_mesh["edp"]),
            expert_model_parallel_group=_axis(sparse_moe_mesh["ep"]),
        ),
    )
    print_rank_0(
        f"[ep] seeded the expert-parallel state of {len(expert_modules)} routed-expert "
        "module(s) from base_model_ep_plan"
    )
    # Build each amax collective's NCCL comm now, in the same order on every rank, rather than lazily
    # mid-calibration, where subgroups phase-skewed at DP>1 deadlock. Size-1 axes run none.
    warm_device = next(model.parameters()).device
    for _sub in (dense_mesh["dp"], sparse_moe_mesh["ep"], sparse_moe_mesh["edp"]):
        if _sub.size() <= 1:
            continue
        torch.distributed.barrier()
        torch.distributed.all_reduce(torch.ones(1, device=warm_device), group=_sub.get_group())
        torch.cuda.synchronize()
    torch.distributed.barrier()
    return model
