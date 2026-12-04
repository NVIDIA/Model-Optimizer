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

"""Module for advanced quantization algorithms."""

import copy
import fnmatch
import functools
import gc
import hashlib
import numbers
import os
import stat
import types
import uuid
import warnings
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import ExitStack, nullcontext
from typing import Any, cast

import regex as re
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from tqdm import tqdm

from modelopt.torch.opt.conversion import ModeloptStateManager
from modelopt.torch.opt.hparam import CustomHPType, Hparam, HPType
from modelopt.torch.opt.searcher import LPS, BaseSearcher, SearchConfig, SearchStateDict
from modelopt.torch.opt.utils import get_hparam, named_hparams
from modelopt.torch.utils import (
    create_param_grad_clear_hook,
    print_rank_0,
    report_memory,
    safe_save,
)
from modelopt.torch.utils.distributed import (
    DistributedProcessGroup,
    ParallelState,
    all_reduce,
    broadcast_from,
    fail_together,
    is_distributed_run,
    is_fsdp2_model,
    is_master,
    rank,
    recorded_distribution_plan,
)

from . import config as mtq_config
from . import model_calib
from ._auto_quantize_cost import (
    ACTIVE_MOE_EXPERT_RATIO_KEY,
    AUTO_QUANTIZE_CONSTRAINT_KEYS,
    COST_MODEL_ACTIVE_MOE,
    COST_MODEL_WEIGHT,
    _get_module_weights,
    get_auto_quantize_cost_model,
    normalize_auto_quantize_constraints,
)
from ._auto_quantize_kl import (
    TopKReference,
    kl_scoring_config,
    kl_search_config,
    scoring_setup,
    split_score_mask,
    validate_kl_options,
)
from .config import LayerwiseConfig, QuantizeConfig, QuantizerAttributeConfig, QuantizerCfgEntry
from .conversion import set_quantizer_by_cfg
from .ggml import GGML_FORMAT_REGISTRY
from .ggml.common import PIN_OVERRIDES_WEIGHT, drop_search_scales
from .nn import QuantLinearConvBase, QuantModule, SequentialQuantizer, TensorQuantizer
from .utils import enable_weight_access_and_writeback, is_quantized_linear, module_name_maps
from .utils.core_utils import (
    _expert_module_names,
    _fsdp2_sharded_alone,
    _group_ranks,
    _storage_byte_span,
    _storage_overlap,
)


def _is_hf_quant_fused_experts_module(module: nn.Module) -> bool:
    """Return True for a converted HF fused-MoE-experts quantization wrapper."""
    # Late import avoids a circular import: the HF plugin registers AutoQuantize
    # support from this module at import time.
    try:
        from .plugins.huggingface import _is_quant_fused_experts_module
    except ImportError:
        return False
    return _is_quant_fused_experts_module(module)


# Quantizer attribute names that participate in AutoQuantize snapshot/restore.
_STD_QUANTIZER_ATTRS = ("input_quantizer", "weight_quantizer", "output_quantizer")
_FUSED_EXPERTS_QUANTIZER_ATTRS = (
    "gate_up_proj_input_quantizer",
    "gate_up_proj_weight_quantizers",
    "down_proj_input_quantizer",
    "down_proj_weight_quantizers",
)
_FUSED_EXPERTS_REPLAY_QUANTIZER_ATTRS = (
    "gate_up_proj_input_quantizer",
    "gate_up_proj_weight_quantizer",
    "down_proj_input_quantizer",
    "down_proj_weight_quantizer",
)
_NON_GATED_FUSED_EXPERTS_REPLAY_QUANTIZER_ATTRS = (
    "up_proj_input_quantizer",
    "up_proj_weight_quantizer",
    "down_proj_input_quantizer",
    "down_proj_weight_quantizer",
)


def _get_replay_quantizer_attr(attr_name: str) -> str:
    """Return the quantizer name used by config matching/replay."""
    if attr_name.endswith("_quantizers"):
        return attr_name.removesuffix("s")
    return attr_name


def _get_quantizer_attrs(module: nn.Module) -> tuple[str, ...]:
    """Return the quantizer attribute names that AutoQuantize must snapshot/restore.

    For fused MoE experts, this returns the four plural quantizer attrs (two
    shared input quantizers + two ``ModuleList`` of per-expert weight quantizers).
    For standard Linear-derived QuantModules, returns the canonical trio.
    """
    if _is_hf_quant_fused_experts_module(module):
        try:
            from .plugins.huggingface import _get_fused_experts_quantizer_attr_names
        except ImportError:
            return _FUSED_EXPERTS_QUANTIZER_ATTRS
        return _get_fused_experts_quantizer_attr_names(module)
    return _STD_QUANTIZER_ATTRS


def _make_fresh_quantizer_for_attr(module: nn.Module, attr_name: str) -> nn.Module:
    """Return a fresh, default quantizer object suitable to overwrite ``module.<attr_name>``.

    For ModuleList attrs (per-expert quantizers on fused-experts modules), the
    returned ModuleList preserves the original list length so per-expert
    enumeration stays consistent across recipes.
    """
    current = getattr(module, attr_name, None)
    if isinstance(current, nn.ModuleList):
        return nn.ModuleList(TensorQuantizer() for _ in range(len(current)))
    return TensorQuantizer()


# Calibration methods that overwrite the weights they quantize. AutoQuantize calibrates every
# candidate from the same source weights, so such a candidate must keep its result in quantizer
# state (a GGML pinned payload) and the source is restored before the next candidate.
_WEIGHT_REWRITING_METHODS = frozenset({"gptq", "imatrix"})
# All a weight-rewriting candidate may also run: GPTQ and imatrix pin codes for the weight itself,
# so a method that transforms it first (AWQ or SmoothQuant scales, SVDQuant) would leave the
# selected model holding a different weight than scoring measured.
_REWRITE_COMPATIBLE_METHODS = _WEIGHT_REWRITING_METHODS | {None, "max"}


def _algorithm_entries(algorithm) -> list[dict]:
    """Each calibration step of ``algorithm`` as a dict of its method and options."""
    if isinstance(algorithm, list | tuple):
        return [entry for a in algorithm for entry in _algorithm_entries(a)]
    if hasattr(algorithm, "model_dump"):
        algorithm = algorithm.model_dump()
    return [algorithm if isinstance(algorithm, dict) else {"method": algorithm}]


def _algorithm_methods(algorithm) -> set:
    return {entry.get("method") for entry in _algorithm_entries(algorithm)}


def _rewrites_weights(recipe: "QuantRecipe") -> bool:
    return bool(_algorithm_methods(recipe.config.algorithm) & _WEIGHT_REWRITING_METHODS)


def _configures_static_bias(recipe: "QuantRecipe") -> bool:
    """Whether an entry of ``recipe`` configures a static bias, enabled or not."""
    return any(
        # A bias holds the axes it reduces over, static unless its type says dynamic.
        (bias := getattr(config, "bias", None)) and bias.get("type", "static") == "static"
        for entry in recipe.config.quant_cfg
        for config in (entry.cfg if isinstance(entry.cfg, list) else [entry.cfg])
    )


def _resolved_quantizers(
    model: nn.Module,
    hparams: list["QuantRecipeHparam"],
    module_names: dict[int, str],
    fixed_recipe: "QuantRecipe | None",
) -> list[tuple[Any, str, TensorQuantizer]]:
    """``(format, name, quantizer)`` of each quantizer the formats resolved to.

    Each format's in the search groups, then the fixed baseline's outside them.
    """
    found: list[tuple[Any, str, TensorQuantizer]] = [
        (recipe, f"{module_names[id(module)]}.{attr}", leaf)
        for hparam in hparams
        for recipe, by_module in hparam._all_quantizer_choices.items()
        for module, by_attr in by_module.items()
        for attr, quantizer in by_attr.items()
        for leaf in _iter_tensor_quantizers(quantizer)
    ]
    found += [
        (fixed_recipe, name, quantizer)
        for name, quantizer in model.named_modules()
        if isinstance(quantizer, TensorQuantizer)
    ]
    return found


def _quantizes_weight(name: str) -> bool:
    """Whether the quantizer named ``name`` quantizes a weight, as max calibration names them."""
    return any(part.endswith(("weight_quantizer", "weight_quantizers")) for part in name.split("."))


def _calibrates_amax(quantizer: TensorQuantizer) -> bool:
    """Whether ``quantizer`` is enabled and not pinned to a constant amax."""
    return (
        quantizer.is_enabled
        and not quantizer._use_constant_amax
        and quantizer._constant_amax is None
    )


def _refuse_static_bias_on_several_ranks(
    model: nn.Module,
    hparams: list["QuantRecipeHparam"],
    module_names: dict[int, str],
    fixed_recipe: "QuantRecipe | None",
) -> None:
    """Refuse a static bias, but a calibrated weight's, on a model distributed over several ranks.

    Each rank calibrates an activation quantizer's static bias on its own data and keeps it: nothing
    syncs it, and a rank whose experts routing gave no tokens fails loading it alone. A weight
    quantizer's comes from its weight, which every rank holding the weight holds alike. One pinned
    to a constant amax, an activation's or a weight's, gets no bias from calibration, which its
    quantization still reads, on the ranks that run it alone. Read off the quantizers each format
    resolved to, as only an enabled quantizer uses a static bias: an entry disabled itself, or whose
    match a later entry disables, uses none.
    """
    plan = recorded_distribution_plan(model)
    if plan is None or plan.world_size == 1:
        return
    for recipe, name, quantizer in _resolved_quantizers(model, hparams, module_names, fixed_recipe):
        if not (
            quantizer.is_enabled and quantizer.bias is not None and quantizer.bias_type == "static"
        ):
            continue
        if not _calibrates_amax(quantizer):
            raise NotImplementedError(
                f"'{recipe}' uses a static bias for {name}, a quantizer pinned to a constant amax, "
                "for which calibration loads no bias. Use a dynamic bias, or drop the constant amax."
            )
        if not _quantizes_weight(name):
            raise NotImplementedError(
                f"'{recipe}' uses a static bias for {name}, which calibration loads on each rank "
                "from its own data on a model distributed over several ranks. Use a dynamic bias "
                "for activations, or search in a single process."
            )


def _shaped_by_routed_tokens(quantizer: TensorQuantizer) -> bool:
    """Whether ``quantizer``, on a routed expert's input ``[tokens, hidden]``, follows their number.

    Under expert parallelism the all-to-all hands each rank's experts as many tokens as routing sends
    them, which changes with each batch and rank. A static scale kept along the tokens, by an axis or
    by block sizes of ``None`` that leave them out, and static blocks, whose reshape fixes the
    input's shape in every forward, calibrating or not, would change shape on one rank alone, which
    raises inside the experts' forward while its peers wait in the all-to-all. Per-tensor and
    per-channel (``axis=-1``) scales and dynamic blocks do not.
    """
    if not quantizer.is_enabled:
        return False
    blocks = quantizer.block_sizes or {}
    sized = [key for key in blocks if isinstance(key, int)]
    if sized and quantizer._fake_quant and all(blocks[key] is None for key in sized):
        # The forward keeps, as its axis, the dims of [tokens, hidden] these leave out.
        axes = tuple(dim for dim in (0, 1) if dim not in {key % 2 for key in sized})
        static_blocks = False
    else:
        axes = (quantizer.axis,) if isinstance(quantizer.axis, int) else (quantizer.axis or ())
        static_blocks = quantizer.is_static_block_quant
    return static_blocks or (
        _calibrates_amax(quantizer)
        and not quantizer._dynamic
        and any(axis % 2 == 0 for axis in axes)
    )


def _refuse_token_shaped_expert_scales(
    model: nn.Module,
    hparams: list["QuantRecipeHparam"],
    module_names: dict[int, str],
    fixed_recipe: "QuantRecipe | None",
) -> None:
    """Refuse, on an expert-parallel plan, routed experts' input scales the tokens they receive shape.

    See :func:`_shaped_by_routed_tokens`.
    """
    plan = recorded_distribution_plan(model)
    if plan is None or not plan.is_expert_parallel:
        return
    experts = _expert_module_names(model)
    for recipe, name, quantizer in _resolved_quantizers(model, hparams, module_names, fixed_recipe):
        if (
            not _quantizes_weight(name)
            and any(name.startswith(f"{e}.") for e in experts)
            and _shaped_by_routed_tokens(quantizer)
        ):
            raise NotImplementedError(
                f"'{recipe}' quantizes {name} with a static scale or block layout shaped by the "
                "tokens routing sends the experts, which changes with each batch and rank on an "
                "expert-parallel model. Scale the routed experts' inputs per tensor or in dynamic "
                "blocks of a fixed size."
            )


def _refuse_layerwise_dirs(recipe: "QuantRecipe", search_rewrites_weights: bool) -> None:
    """Refuse layerwise directories whose contents would outlive the candidate's calibration."""
    for entry in _algorithm_entries(recipe.config.algorithm):
        # A dict, or a LayerwiseConfig a dict algorithm keeps as given.
        layerwise = LayerwiseConfig.model_validate(entry.get("layerwise") or {})
        if not layerwise.enable:
            continue
        # The export replaces each calibrated layer's weights with packed ones, which scoring and
        # the other candidates' calibrations would then run. An empty path exports here.
        if layerwise.export_dir is not None:
            raise NotImplementedError(
                f"AutoQuantize candidate {recipe} sets layerwise.export_dir, whose export would "
                "leave the model in export form before scoring. Drop export_dir and export the "
                "searched model afterwards."
            )
        # Layerwise calibration keeps no checkpoint in a run of several processes, which it would
        # refuse only once the search has converted the model.
        if layerwise.checkpoint_dir and is_distributed_run():
            raise NotImplementedError(
                f"AutoQuantize candidate {recipe} sets a layerwise checkpoint_dir, which layerwise "
                "calibration does not support in a run of several processes. Drop checkpoint_dir: "
                "auto_quantize's own checkpoint resumes the search."
            )
        # A resume that restores the layers' weights loads them into new Parameters, which the
        # source-weight restore after a rewriting candidate's calibration does not reach.
        if search_rewrites_weights and layerwise.checkpoint_dir and layerwise.calib_mutates_weights:
            raise NotImplementedError(
                f"AutoQuantize candidate {recipe} sets a layerwise checkpoint_dir whose resume "
                "restores the layers' weights, which would replace the weights this search "
                "restores after rewriting them. Drop checkpoint_dir, or set "
                "calib_mutates_weights=False on a calibration that leaves weights alone; the "
                "AutoQuantize checkpoint resumes the search."
            )


def _storage_span(tensor: torch.Tensor):
    """The absolute bytes ``tensor`` spans on its device; None if it holds no data here."""
    return None if isinstance(tensor, DTensor) else _storage_byte_span(tensor)


def _iter_tensor_quantizers(module: nn.Module):
    if isinstance(module, TensorQuantizer):
        yield module
    elif isinstance(module, nn.ModuleList | SequentialQuantizer):
        for child in module:
            yield from _iter_tensor_quantizers(child)


def _rewritten_weight(recipe: "QuantRecipe", name: str, module: nn.Module, attr: str, quantizer):
    """The parameter ``recipe``'s calibration rewrites through ``module.<attr>``, or None.

    Refuses a rewrite the quantizer cannot hold: one that is not a single GGML quantizer, or one
    that rotates the weight.
    """
    enabled = [q for q in _iter_tensor_quantizers(quantizer) if q.is_enabled]
    if "weight_quantizer" not in attr or not enabled:
        return None
    # GPTQ and imatrix are not GGML-specific, but a GGML pin is the only quantizer state that keeps
    # the codes a calibration chose once the source weight is restored for the next candidate.
    if any(isinstance(m, SequentialQuantizer) for m in quantizer.modules()) or any(
        q.backend != "ggml" for q in enabled
    ):
        raise ValueError(
            f"AutoQuantize candidate {recipe} calibrates with "
            f"{sorted(_algorithm_methods(recipe.config.algorithm))}, which rewrites {name}'s "
            f"weights, but its {attr} is not a single GGML quantizer that keeps the rewritten "
            "codes. Search this format with a calibration that leaves weights unchanged."
        )
    # GPTQ rewrites every weight it quantizes; imatrix alone only those its backend's encoder takes
    # (GGML's skips Q8_0). A fused projection is one parameter, and imatrix rewrites the slice of
    # every expert it encodes, even when other experts use another format.
    if "gptq" not in _algorithm_methods(recipe.config.algorithm) and not any(
        map(model_calib._imatrix_encodes, enabled)
    ):
        return None
    # GPTQ and the imatrix encoder pin codes for the weight itself, which a rotating quantizer
    # would replace with its rotation's.
    if any(q.rotate_is_enabled for q in enabled):
        raise NotImplementedError(
            f"AutoQuantize candidate {recipe} rewrites {name}'s weights, but its {attr} rotates "
            "them before quantizing, which the codes its calibration pins do not account for. "
            "Search this format without rotation or with a calibration that leaves weights "
            "unchanged."
        )
    # Only the weight this quantizer covers: "weight_quantizer" -> "weight", a fused module's
    # "gate_up_proj_weight_quantizers" -> "gate_up_proj".
    weight_name = (
        _get_replay_quantizer_attr(attr).removesuffix("weight_quantizer").rstrip("_") or "weight"
    )
    param = getattr(module, weight_name, None)
    if not isinstance(param, nn.Parameter):
        raise NotImplementedError(
            f"{name}'s {attr} does not quantize a single weight parameter, which candidate "
            f"{recipe} would rewrite."
        )
    return param


def _check_restorable(model: nn.Module, params: dict) -> None:
    """Refuse a rewritten weight that a CPU copy of it cannot restore, exactly and alone.

    ``params`` maps each weight to its group's name. Such a weight must be materialized and
    unsharded, stored as a float the GGML decoder writes, and hold storage no other parameter
    shares. Routed experts an expert-parallel load shards over the ranks are refused too: no search
    rewriting each rank's share of them has been validated.
    """
    uses = defaultdict(int)
    for _, param in model.named_parameters(remove_duplicate=False):
        uses[param] += 1
    # Each rank's share of the routed experts an expert-parallel load shards: DTensors from
    # transformers 5.16, plain tensors before. Megatron's experts, under no recorded plan, are each
    # whole on its rank.
    plan = recorded_distribution_plan(model)
    shards = (
        {
            id(param)
            for name in _expert_module_names(model)
            for param in model.get_submodule(name).parameters()
        }
        if plan is not None and plan.is_expert_parallel
        else set()
    )
    for param, name in params.items():
        if id(param) in shards:
            raise NotImplementedError(
                f"Weight-rewriting AutoQuantize candidates do not rewrite routed experts sharded "
                f"expert-parallel, as {name}'s are. Search them with a calibration that leaves "
                "weights unchanged, or in a single process."
            )
        if param.is_meta or isinstance(param, DTensor):
            raise NotImplementedError(
                f"Weight-rewriting AutoQuantize candidates need materialized, unsharded "
                f"weights; {name}'s are on the meta device (offloaded) or a DTensor (FSDP2)."
            )
        # GPTQ and imatrix encode the stored values and the selected codes decode into their
        # dtype, so a packed or scaled weight (a native FP8 checkpoint's) is refused.
        if param.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise NotImplementedError(
                f"Weight-rewriting AutoQuantize candidates need weights stored unscaled in a "
                f"16-bit or wider float; {name}'s are {param.dtype}. Dequantize the model "
                "first, or search it with a calibration that leaves weights unchanged."
            )
    # device -> (first byte, end byte, selected, parameter) of each parameter's absolute storage
    spans = defaultdict(list)
    for param in uses:
        if (span := _storage_span(param)) is not None:
            spans[span[0]].append((*span[1:], param in params, param))
    overlap = _storage_overlap(spans)
    for param, name in params.items():
        if uses[param] > 1 or (overlap is not None and overlap[3] is param):
            raise NotImplementedError(
                f"{name}'s weight shares its storage with another parameter (tied weights, or "
                "a view of them), which a weight-rewriting AutoQuantize candidate would change "
                "too. Exclude it from the search or search it with a calibration that leaves "
                "weights unchanged."
            )


def _full_pin(quantizer, weight: torch.Tensor) -> torch.Tensor | None:
    """The codes ``quantizer``'s GGML format pinned for all of ``weight``, if it pinned any."""
    num_bits = getattr(quantizer, "num_bits", None)
    ggml_format = GGML_FORMAT_REGISTRY.get(num_bits) if isinstance(num_bits, str) else None
    return None if ggml_format is None else ggml_format.full_pin(quantizer, weight)


def _tensor_quantizer_format_signature(quantizer: TensorQuantizer) -> tuple:
    """Return the numerical-format fields relevant to runtime fusion compatibility."""
    return (
        quantizer.is_enabled,
        quantizer.num_bits,
        getattr(quantizer, "_effective_bits", None),
        quantizer.axis,
        repr(quantizer.block_sizes),
        getattr(quantizer, "_dynamic", False),
        quantizer.fake_quant,
        quantizer.backend,
        repr(quantizer.backend_extra_args),
    )


def _fixed_module_format_signature(module: nn.Module) -> tuple:
    return tuple(
        (
            _get_replay_quantizer_attr(attr_name),
            tuple(
                _tensor_quantizer_format_signature(quantizer)
                for quantizer in _iter_tensor_quantizers(getattr(module, attr_name))
            ),
        )
        for attr_name in _get_quantizer_attrs(module)
    )


def _fixed_module_weight_compression(
    module: nn.Module, effective_bits_override: float | None = None
) -> float:
    weight_quantizers = []
    for attr_name in _get_quantizer_attrs(module):
        if "weight_quantizer" not in attr_name:
            continue
        weight_quantizers.extend(_iter_tensor_quantizers(getattr(module, attr_name)))

    if not weight_quantizers or all(not quantizer.is_enabled for quantizer in weight_quantizers):
        return 1.0
    if any(not quantizer.is_enabled for quantizer in weight_quantizers):
        raise ValueError(
            "The fixed quantize baseline enables only some weight quantizers within one "
            "quantizable module. Move that module into an explicit AutoQuantize "
            "module_search_spaces entry."
        )
    if effective_bits_override is not None:
        return effective_bits_override / 16

    compressions = []
    for quantizer in weight_quantizers:
        effective_bits = getattr(quantizer, "_effective_bits", None)
        num_bits = quantizer.num_bits
        if effective_bits is not None:
            compressions.append(effective_bits / 16)
        elif isinstance(num_bits, tuple):
            compressions.append((sum(num_bits) + 1) / 16)
        elif isinstance(num_bits, int):
            compressions.append(num_bits / 16)
        else:
            raise ValueError(f"Cannot infer AutoQuantize cost from num_bits={num_bits!r}.")

    if any(abs(value - compressions[0]) > 1e-12 for value in compressions[1:]):
        raise ValueError(
            "The fixed quantize baseline assigns different weight formats within one quantizable "
            "module. Move that module into an explicit AutoQuantize module_search_spaces entry."
        )
    return compressions[0]


def estimate_quant_compression(quant_cfg: QuantizeConfig) -> float:
    """Estimate the compression ratio of a quantization configuration.

    Effective bits per element resolve in priority order: (1) recipe-level
    ``quant_cfg.effective_bits``; (2) per-entry ``cfg.effective_bits`` (library default,
    e.g. NVFP4 = 4.5); (3) the ``num_bits`` heuristic (``num_bits / 16`` for ints,
    ``(E + M + 1) / 16`` for FP tuples). Per-entry values are aggregated via ``min``, which
    still under-counts activation cost for mixed weight+activation formats.

    Args:
        quant_cfg: The quantization configuration to estimate compression for.

    Returns:
        float: The estimated compression ratio (0.0 to 1.0).
    """
    if quant_cfg.effective_bits is not None:
        return quant_cfg.effective_bits / 16.0

    def estimate_quant_compression_for_quantizer(quantizer_attr_cfg):
        if isinstance(quantizer_attr_cfg, list):
            if not quantizer_attr_cfg:
                return 1.0
            return min(estimate_quant_compression_for_quantizer(q) for q in quantizer_attr_cfg)
        if isinstance(quantizer_attr_cfg, dict):
            # Handle raw quantizer cfg dicts (e.g. {"num_bits": (4, 3), "axis": None})
            if not quantizer_attr_cfg.get("enable", True):
                return 1.0
            effective_bits = quantizer_attr_cfg.get("effective_bits")
            if effective_bits is not None:
                return effective_bits / 16
            num_bits = quantizer_attr_cfg.get("num_bits")
            if num_bits is None:
                return 1.0
            if isinstance(num_bits, tuple):
                return (sum(num_bits) + 1) / 16
            elif isinstance(num_bits, int):
                return num_bits / 16
            else:
                raise ValueError(f"Unknown quantization config {num_bits}")

        if isinstance(quantizer_attr_cfg, QuantizerAttributeConfig):
            if not quantizer_attr_cfg.enable:
                return 1.0
            if quantizer_attr_cfg.effective_bits is not None:
                return quantizer_attr_cfg.effective_bits / 16
            if not hasattr(quantizer_attr_cfg, "num_bits"):
                return 1.0
            if isinstance(quantizer_attr_cfg.num_bits, tuple):
                return (sum(quantizer_attr_cfg.num_bits) + 1) / 16
            elif isinstance(quantizer_attr_cfg.num_bits, int):
                return quantizer_attr_cfg.num_bits / 16
            else:
                raise ValueError(f"Unknown quantization config {quantizer_attr_cfg.num_bits}")

        raise ValueError(f"Unknown type {type(quantizer_attr_cfg)}, {quantizer_attr_cfg}")

    cfgs = []
    for e in quant_cfg.quant_cfg:
        if e.get("enable", True) is False:
            continue
        c = e.get("cfg")
        if c is not None:
            cfgs.append(c)
    return estimate_quant_compression_for_quantizer(cfgs) if cfgs else 1.0


@functools.cache
def _no_quant_signature() -> str:
    """Return the canonical signature used to identify the no-quant recipe."""
    return QuantRecipe(quant_cfg=None).checkpoint_signature


class QuantRecipe(CustomHPType):
    """A subclass of QuantizeConfig enabling auto_quantize specific configurations.

    Args:
        quant_cfg: str or dict or None. dict is used for custom quantization formats.
        name: name for custom quantization formats. Only used if quantization format is a custom
            format not available in :mod:`modelopt.torch.quantization.config`.
    """

    def __init__(self, quant_cfg: str | dict[str, Any] | None = None, name: str | None = None):
        """Initialize the QuantRecipe with the quantization configuration."""
        name = self.get_auto_name_for_config(quant_cfg) or name

        if quant_cfg is None:
            quant_cfg = {"quant_cfg": [{"quantizer_name": "*", "enable": False}]}
        elif isinstance(quant_cfg, str):
            assert hasattr(mtq_config, quant_cfg), f"Unknown quantization format {quant_cfg}"
            quant_cfg = getattr(mtq_config, quant_cfg)
        else:
            assert name is not None, "name must be provided for custom quantization formats"

        self.config = mtq_config.QuantizeConfig(**quant_cfg)  # type: ignore [arg-type]

        # Disable KV Cache quantization
        # Currently KV Cache quantization is enabled for some quantization formats and disabled for others
        # This breaks the monotonicity of the quantization formats in terms of weight compression Vs accuracy
        self.config.quant_cfg.append(
            QuantizerCfgEntry(quantizer_name="*output_quantizer", enable=False)
        )

        self.compression = estimate_quant_compression(self.config)

        self._str_repr: str = f"{name}(effective-bits: {self.compression * 16})"
        self._config_signature = self.config.model_dump_json()

    @property
    def checkpoint_signature(self) -> str:
        """Return the canonical identity used for ordering and checkpoint validation."""
        return getattr(self, "_config_signature", self.config.model_dump_json())

    @property
    def is_no_quant(self) -> bool:
        """Whether this recipe leaves the module unquantized."""
        return self.checkpoint_signature == _no_quant_signature()

    @staticmethod
    def get_auto_name_for_config(quant_cfg: str | dict[str, Any] | None) -> str | None:
        """Get a name for the quantization configuration."""
        if quant_cfg is None:
            return "NONE"
        if isinstance(quant_cfg, str):
            return quant_cfg
        for quant_cfg_name in mtq_config.choices:
            if quant_cfg == getattr(mtq_config, quant_cfg_name):
                return quant_cfg_name
        return None

    @property
    def num_bits(self) -> int:
        """Get the number of bits for the quantization format."""
        return int(self.compression * 16)

    def __str__(self) -> str:
        return self._str_repr

    def __repr__(self) -> str:
        return self._str_repr

    def __lt__(self, other: "QuantRecipe"):
        # Callers treat the last choice as the unquantized end of the format ladder.
        return (self.compression, self.is_no_quant, self.checkpoint_signature) < (
            other.compression,
            other.is_no_quant,
            other.checkpoint_signature,
        )

    def __eq__(self, other: object):
        return (
            isinstance(other, QuantRecipe)
            and self.checkpoint_signature == other.checkpoint_signature
        )

    def __hash__(self) -> int:
        return hash(self.checkpoint_signature)

    @staticmethod
    def disable_folding_pqs_to_weights():
        """Disable the folding of pre_quant_scale to weights."""
        model_calib._ENABLE_FOLDING_PQS_TO_WEIGHTS = False

    @staticmethod
    def fold_pqs_to_weights(model):
        """Fold the pre_quant_scale in weight_quantizers to weights."""
        model_calib._ENABLE_FOLDING_PQS_TO_WEIGHTS = True
        names = module_name_maps(model)
        for unit in model.modules():
            if isinstance(unit, FSDPModule):
                # kl_div's forwards, with no backward after them, leave the root unit's weights whole,
                # and those of any unit set not to reshard after forward: temporaries the next
                # reshard drops. Resharded, the window below writes the fold to the shards.
                unit.reshard()
        for name, module in model.named_modules():
            if is_quantized_linear(module):
                with SequentialQuantizer.convert_to_single_quantizer(module):
                    if module.weight_quantizer.pre_quant_scale is not None:
                        weight_pqs = module.weight_quantizer.pre_quant_scale
                        delattr(module.weight_quantizer, "_pre_quant_scale")
                        # An FSDP2 shard or an offloaded weight is whole only in this window.
                        with enable_weight_access_and_writeback(module, model, names):
                            model_calib._apply_weight_pre_quant_scale(module, weight_pqs)


class QuantRecipeHparam(Hparam):
    """An Hparam for quantization recipes.

    See :class:`Hparam <modelopt.torch.opt.hparam.Hparam>` for more details. In addition, this Hparam also:

    * Keeps a link to its ``quant_modules`` and ``score_modules`` and sets the quantizers for the
      ``quant_modules`` based on the active recipe.
    * Provides ``get_score()`` and ``get_cost()`` methods to evaluate recipes.
    * Registers itself with each ``score_module`` via the ``_hparams_for_scoring`` attribute.
    """

    def __init__(
        self,
        choices: Sequence[QuantRecipe] | None = None,
        quant_modules: list[nn.Module] | None = None,
        score_modules: list[nn.Module] | None = None,
        name: str | None = None,
        quant_module_names: list[str] | None = None,
        cost_weight: float = 1.0,
        allow_no_quant: bool = True,
        fixed_recipe: QuantRecipe | None = None,
    ) -> None:
        """Initializes Hparam with internal scoring choices and solver selectability."""
        candidate_choices = sorted(set(choices or []))
        if fixed_recipe is not None:
            assert candidate_choices == [fixed_recipe]
            assert not allow_no_quant
        # A one-format rule with no-quant disallowed is genuinely fixed: keep that
        # format active while other groups are scored. Multi-format rules retain an
        # internal no-quant reference for sensitivity estimation, then filter it out
        # before LP selection.
        choices = (
            candidate_choices
            if not allow_no_quant and len(candidate_choices) == 1
            else sorted({*candidate_choices, QuantRecipe(quant_cfg=None)})
        )
        super().__init__(choices, original=choices[0])

        self.name = name
        self.quant_module_names = quant_module_names or []
        self.quant_module_replay_attrs = {
            name: tuple(_get_replay_quantizer_attr(attr) for attr in _get_quantizer_attrs(module))
            for module, name in zip(quant_modules or [], self.quant_module_names)
        }
        assert cost_weight >= 0.0, "cost_weight must be non-negative."
        self.cost_weight = cost_weight
        self.allow_no_quant = allow_no_quant
        self.is_fixed = fixed_recipe is not None
        # A format shard scores only its own formats; None scores every choice.
        self._scored_recipes: set | None = None

        # Module hashes depend on object identity, so sets can produce different orders per rank.
        self.quant_modules = list(dict.fromkeys(quant_modules or []))
        self.score_modules = list(dict.fromkeys(score_modules or self.quant_modules))
        self._warned_parallel_state_fallbacks: set[nn.Module] = set()

        fixed_quantizers = (
            {
                module: {
                    attr_name: getattr(module, attr_name)
                    for attr_name in _get_quantizer_attrs(module)
                }
                for module in self.quant_modules
            }
            if fixed_recipe is not None
            else {}
        )

        # This is a hack; We dont want to make the input_quantizer, weight_quantizer, output_quantizer
        # a dynamic attribute for backward compatibility with the model_calib.py
        # TODO: Make input_quantizer, weight_quantizer, output_quantizer a dynamic attribute and get rid of this hack
        # NOTE: For fused-experts modules, the relevant attrs are plural
        # (``*_input_quantizer`` + ``*_weight_quantizers`` ModuleList) — see
        # ``_get_quantizer_attrs``. Both layouts share the same snapshot dict
        # shape so ``active.setter`` swaps the right child modules.
        no_quant_recipe = QuantRecipe(quant_cfg=None)
        calibration_recipes = sorted({*self.choices, no_quant_recipe})
        self._all_quantizer_choices = {quant_recipe: {} for quant_recipe in calibration_recipes}

        quant_recipe: QuantRecipe
        for quant_recipe in calibration_recipes:
            for quant_module in self.quant_modules:
                attr_names = _get_quantizer_attrs(quant_module)
                if quant_recipe == fixed_recipe:
                    self._all_quantizer_choices[quant_recipe][quant_module] = fixed_quantizers[
                        quant_module
                    ]
                    continue
                for attr_name in attr_names:
                    setattr(
                        quant_module,
                        attr_name,
                        _make_fresh_quantizer_for_attr(quant_module, attr_name),
                    )

                set_quantizer_by_cfg(quant_module, quant_recipe.config.quant_cfg)
                self._all_quantizer_choices[quant_recipe][quant_module] = {
                    attr_name: getattr(quant_module, attr_name) for attr_name in attr_names
                }

        self.active = self.original

        # Importance dict is keyed by score_module (where the score is computed)
        self._importance_dict = {
            quant_recipe: dict.fromkeys(self.score_modules) for quant_recipe in self.choices
        }

        # Registration order follows the rank-stable runtime-group construction order.
        for score_module in self.score_modules:
            if not hasattr(score_module, "_hparams_for_scoring"):
                score_module._hparams_for_scoring = []
            score_module._hparams_for_scoring.append(self)

    @property
    def active(self) -> HPType:
        """Return the currently active value."""
        return self._active

    @active.setter
    def active(self, val: HPType | None):
        """Set the active value with a sanity check for choices and dynamic hparams."""
        val = self.original if val is None else val
        assert isinstance(val, QuantRecipe)
        assert val in self._choices, f"val = {val}, choices = {self.choices}"
        if self.is_configurable:
            self._active = val
        else:
            assert self._active == val

        self._apply_quantizer_choice(val)

    def _apply_quantizer_choice(self, recipe: QuantRecipe) -> None:
        for nn_module, quantizer_choices in self._all_quantizer_choices[recipe].items():
            for quantizer_attr_name, quantizer in quantizer_choices.items():
                setattr(nn_module, quantizer_attr_name, quantizer)

    def _iter_quantizer_choices(self, recipe: QuantRecipe | None = None):
        """Yield ``(module, attr, quantizer)`` of ``recipe``'s quantizers, or every recipe's."""
        for choice, modules in self._all_quantizer_choices.items():
            if recipe in (None, choice):
                for module, quantizers in modules.items():
                    for attr, quantizer in quantizers.items():
                        yield module, attr, quantizer

    def set_calibration_recipe(self, recipe: QuantRecipe) -> None:
        """Enable ``recipe`` for this calibration pass or isolate the group."""
        calibration_recipe = recipe if recipe in self.choices else QuantRecipe(quant_cfg=None)
        self._apply_quantizer_choice(calibration_recipe)

    def restore_active_quantizers(self) -> None:
        """Restore quantizer objects corresponding to the solver-visible active recipe."""
        active = self.active
        assert isinstance(active, QuantRecipe)
        self._apply_quantizer_choice(active)

    @property
    def scored_choices(self) -> list[QuantRecipe]:
        """Choices whose sensitivity this process scores."""
        recipes: list[QuantRecipe] = []
        for recipe in self.choices:
            assert isinstance(recipe, QuantRecipe)
            if self._scored_recipes is None or recipe in self._scored_recipes:
                recipes.append(recipe)
        return recipes

    @property
    def solver_choices(self) -> list[QuantRecipe]:
        """Return choices exposed to the LP after removing an internal no-quant baseline."""
        no_quant_recipe = QuantRecipe(quant_cfg=None)
        recipes: list[QuantRecipe] = []
        for recipe in self.choices:
            assert isinstance(recipe, QuantRecipe)
            if self.is_fixed or self.allow_no_quant or recipe != no_quant_recipe:
                recipes.append(recipe)
        return recipes

    @property
    def importance(self) -> dict:
        """Raises an error since this is not a useful abstraction for AutoQuantize."""
        raise NotImplementedError

    def get_score(self, recipe: QuantRecipe) -> float:
        """Get the score for a given recipe."""
        # Each rank's scores, added up per set of process groups, then summed over them once. Every
        # rank joins every set's sum, with zero where its batches never ran a module: skipping a sum
        # would pair its next one with its peers' sum of this one.
        sums: dict[tuple | None, list] = {}
        for score_module in self.score_modules:
            importance = self._importance_dict[recipe][score_module]
            parallel_state = getattr(score_module, "parallel_state", None)
            if parallel_state is None:
                # TODO: Prefer parallel_state owned by the score module; this temporary fallback
                # inherits the first quantized child's state and assumes all grouped quant modules
                # share the same parallel groups.
                parallel_state_source = next(
                    (
                        (module, state)
                        for module in self.quant_modules
                        if (state := getattr(module, "parallel_state", None)) is not None
                    ),
                    None,
                )
                if parallel_state_source is not None:
                    quant_module, parallel_state = parallel_state_source
                    if (
                        torch.distributed.is_initialized()
                        and score_module not in self._warned_parallel_state_fallbacks
                    ):
                        warnings.warn(
                            "Distributed training is initialized but no parallel_state is set for "
                            f"score module {type(score_module)}. Using parallel_state from its first "
                            f"quantized child {type(quant_module)}. All grouped quant modules must "
                            "share the same parallel groups."
                        )
                        self._warned_parallel_state_fallbacks.add(score_module)
            groups = (
                None
                if parallel_state is None
                else tuple(
                    group.group
                    for group in (
                        parallel_state.tensor_parallel_group,
                        parallel_state.data_parallel_group,
                        parallel_state.expert_model_parallel_group,
                    )
                )
            )
            entry = sums.setdefault(groups, [parallel_state, 0.0])
            if importance is not None:
                entry[1] += importance.cpu().item()

        total_score = 0.0
        for parallel_state, score in sums.values():
            if parallel_state is not None:
                score = DistributedProcessGroup.get_dist_syncd_obj(
                    score,
                    [
                        parallel_state.tensor_parallel_group,
                        parallel_state.data_parallel_group,
                        parallel_state.expert_model_parallel_group,
                    ],
                    sum,
                )
            total_score += score
        return total_score

    def weight_layouts(self) -> list[tuple[ParallelState | None, list[tuple[int, tuple]]]]:
        """Each quant module's parallel state, and each weight's size with the groups to sum it over.

        A plain tensor is this rank's shard over the TP and EP groups, and a DTensor is whole over its
        mesh, as for the routed experts transformers shards expert-parallel: a weight is summed over
        the TP and EP groups its mesh leaves out. Makes no collective call.
        """
        layouts = []
        for quant_module in self.quant_modules:
            parallel_state = getattr(quant_module, "parallel_state", None)
            groups = (
                ()
                if parallel_state is None
                else (
                    parallel_state.tensor_parallel_group,
                    parallel_state.expert_model_parallel_group,
                )
            )
            weights = (
                _get_module_weights(quant_module)
                if _AutoQuantizeBaseSearcher._is_auto_quantize_module(quant_module)
                else []
            )
            summed_over = [
                tuple(
                    group
                    for group in groups
                    if group.is_initialized() and not _mesh_spans(weight, group)
                )
                for weight in weights
            ]
            layouts.append(
                (parallel_state, [(w.numel(), over) for w, over in zip(weights, summed_over)])
            )
        return layouts

    def get_cost(self, recipe: QuantRecipe, cost_weight: float | None = None) -> float:
        """Get the cost for a given recipe.

        The cost is the total weight size of the quantizable modules multiplied by
        the compression ratio of the recipe.
        """
        cost_weight = self.cost_weight if cost_weight is None else cost_weight
        cost = 0
        for parallel_state, weights in self.weight_layouts():
            numels: dict[tuple, int] = {}
            for numel, groups in weights:
                numels[groups] = numels.get(groups, 0) + numel
            weight_size = sum(
                DistributedProcessGroup.get_dist_syncd_obj(numel * cost_weight, list(groups), sum)
                if groups
                else numel * cost_weight
                for groups, numel in numels.items()
            )
            if parallel_state is not None:
                # Across data parallel groups, the weight size is the same for all the ranks.
                weight_size = DistributedProcessGroup.get_dist_syncd_obj(
                    weight_size,
                    [parallel_state.data_parallel_group],
                    lambda a: a[0],
                )
            cost += weight_size * recipe.compression

        return cost

    @property
    def attrs(self) -> list[str]:
        """Return the attributes of the hparam for repr."""
        return ["name", "cost_weight", "allow_no_quant", "is_fixed", *super().attrs]


_LINEAR_ATTN_QKVZ_RE = re.compile(r"^(.*?\.linear_attn)\.(?:in_proj_qkv|in_proj_z)$")
_LINEAR_ATTN_BA_RE = re.compile(r"^(.*?\.linear_attn)\.(?:in_proj_a|in_proj_b)$")


def _linear_attn_qkvz_group_key(_model, name: str) -> str | None:
    m = _LINEAR_ATTN_QKVZ_RE.match(name)
    return f"{m.group(1)}/qkvz" if m else None


def _linear_attn_ba_group_key(_model, name: str) -> str | None:
    m = _LINEAR_ATTN_BA_RE.match(name)
    return f"{m.group(1)}/ba" if m else None


def _module_search_space_signature(module_search_spaces) -> tuple:
    """Return a checkpoint-stable description of module-specific candidate spaces."""
    return tuple(
        (
            tuple(search_space["module_name_patterns"]),
            tuple(sorted(recipe.checkpoint_signature for recipe in search_space["quant_recipes"])),
            search_space["allow_no_quant"],
        )
        for search_space in module_search_spaces
    )


def _quantization_formats_signature(quant_recipes) -> tuple[str, ...]:
    """Return a checkpoint-stable description of the global candidate formats."""
    return tuple(sorted(recipe.checkpoint_signature for recipe in quant_recipes))


def _comparable(value: Any) -> Any:
    """``value`` as lists, strings and integers, a dict as its ordered items and a float as its text.

    So the digest of its ``repr`` that ranks compare on resume covers every value they restored,
    order included, where a tensor's own ``repr`` would elide most of them.
    """
    if isinstance(value, torch.Tensor):
        value = value.tolist()
    if isinstance(value, QuantRecipe):
        return value.checkpoint_signature
    if isinstance(value, dict):
        return [[_comparable(key), _comparable(item)] for key, item in value.items()]
    if isinstance(value, (list, tuple)):
        return [_comparable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_comparable(item) for item in value), key=repr)
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return repr(float(value))
    return repr(value)


def _group_name(group: DistributedProcessGroup) -> str:
    """The name of an initialized ``group``'s communicator, which torch gives alike on its ranks."""
    process_group = group.group or torch.distributed.group.WORLD
    return cast("torch.distributed.ProcessGroup", process_group).group_name


def _mesh_spans(weight: torch.Tensor, group: DistributedProcessGroup) -> bool:
    """Whether ``weight`` is a DTensor whose mesh holds every rank of ``group``: whole over it."""
    if not isinstance(weight, DTensor):
        return False
    return _whole_over(set(weight.device_mesh.mesh.flatten().tolist()), set(_group_ranks(group)))


def _whole_over(mesh_ranks: set[int], group_ranks: set[int]) -> bool:
    """Whether a DTensor on ``mesh_ranks`` is whole over ``group_ranks``, or this rank's part of it.

    A mesh holding some of the group's ranks but not all leaves the tensor a part that other ranks
    of the group share, which no sum over the group counts once.
    """
    shared = mesh_ranks & group_ranks
    if len(shared) not in (1, len(group_ranks)):
        raise NotImplementedError(
            f"AutoQuantize cannot count a DTensor whose mesh holds {len(shared)} of the "
            f"{len(group_ranks)} ranks of a group its module is sharded over."
        )
    return shared == group_ranks


def _parallel_groups(parallel_state: ParallelState) -> dict[str, DistributedProcessGroup]:
    return {
        "tp": parallel_state.tensor_parallel_group,
        "ep": parallel_state.expert_model_parallel_group,
        "dp": parallel_state.data_parallel_group,
    }


def _parallel_layout(
    hparams: Sequence["QuantRecipeHparam"], module_names: dict[int, str], fsdp2_alone: set[int]
) -> tuple:
    """Each searched module's tensor-, expert- and data-parallel groups, by their ranks in order.

    Also the mesh and placements of each counted weight that is a DTensor tensor or expert
    parallelism shards, as the same groups can shard a weight along another dim. FSDP2 calibrates
    the weights it alone shards, by id in ``fsdp2_alone``, whole, so their placements are left out.
    With the rank that wrote it, a file's layout tells which shard of each module's weights its
    calibration is of. A group or mesh of one rank shards nothing and is left out, so a search in
    one process under a one-rank process group, as a single-GPU FSDP2 load runs, matches one
    without. Sorted by module name, so a model that registers the same modules in another order,
    such as ``k_proj`` before ``q_proj``, matches too.
    """
    layout = []
    for hparam in hparams:
        for module in hparam.quant_modules:
            state = getattr(module, "parallel_state", None)
            groups = tuple(
                (kind, tuple(_group_ranks(group)))
                for kind, group in (_parallel_groups(state).items() if state is not None else ())
                if group.is_initialized() and group.world_size() > 1
            )
            weights = tuple(
                (
                    tuple(weight.device_mesh.mesh.shape),
                    tuple(weight.device_mesh.mesh.flatten().tolist()),
                    tuple(map(repr, weight.placements)),
                )
                if isinstance(weight, DTensor)
                and weight.device_mesh.size() > 1
                and id(weight) not in fsdp2_alone
                else None
                for weight in (
                    _get_module_weights(module)
                    if _AutoQuantizeBaseSearcher._is_auto_quantize_module(module)
                    else []
                )
            )
            name = module_names.get(id(module))
            # The weights' entries only where one has a placement to record.
            layout.append((name, groups, weights) if any(weights) else (name, groups))
    return tuple(sorted(layout, key=lambda entry: str(entry[0])))


def _save_together(searcher: BaseSearcher, verbose: bool, label: str) -> None:
    """Save each rank's checkpoint file; a write failing on any rank leaves every rank's old one.

    Each rank writes beside its file in one collective, and renames it over the file in another
    once every rank has written: a write failing on one rank, e.g. on a full disk, would otherwise
    leave the others' files a save ahead of its own. A rename failing on one rank, or a job stopped
    between the renames, can still leave the files a save apart; every rank then refuses to resume
    them (``_resume_together``).
    """
    path = searcher._get_checkpoint_path()
    if path is None:  # on every rank alike: every rank checkpoints or none does
        return
    staged = f"{path}.{uuid.uuid4().hex}.saving"
    created = False
    try:
        with fail_together(label):
            if verbose:
                print(f"Saving searcher state to {path}...")
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            # A new file of its own: a name another user could have linked elsewhere would write
            # through the link. The rename then replaces any link at the path, never follows it.
            with open(staged, "xb") as f:
                created = True
                # A re-save keeps its mode.
                if os.path.isfile(path) and not os.path.islink(path):
                    os.chmod(staged, stat.S_IMODE(os.stat(path).st_mode))
                safe_save(searcher.state_dict(), f)
        with fail_together(f"{label} (rename)"):
            os.replace(staged, path)
    except BaseException:
        # Only the file this save created: a name the exclusive open found taken is another's.
        if created and os.path.exists(staged):
            os.remove(staged)
        raise


_NO_BATCH = object()


def _every_rank_or_none(available: list) -> bool:
    """Whether every rank has a batch; refused when only some have (``_lockstep_batches``)."""
    if any(available) and not all(available):
        raise ValueError(
            "Distributed AutoQuantize requires the same number of batches on every rank; use a "
            "distributed sampler with equal-length shards."
        )
    return all(available)


def _lockstep_batches(
    data_loader, num_steps: int, label: str, check_step: Callable[[], None] | None = None
):
    """Up to ``num_steps`` of ``data_loader``'s batches, as many on every rank.

    Every step, each rank runs ``check_step`` and fetches its batch, the loader's start included,
    in one collective: the ranks refuse together when only some have a batch, or when either raises
    on one, rather than leave the others in the next forward's collectives.
    """
    iterator = None
    batch = None

    def fetch() -> bool:
        nonlocal iterator, batch
        if check_step is not None:
            check_step()
        if iterator is None:
            iterator = iter(data_loader)
        batch = next(iterator, _NO_BATCH)
        return batch is not _NO_BATCH

    for _ in range(num_steps):
        if not all_reduce(label, fetch, _every_rank_or_none):
            return
        yield batch


def _calibration_digest(quantizer_states: dict) -> str:
    """A digest of restored calibration: every format's quantizer states and tensors, by name."""
    digest = hashlib.sha256()

    def update(path: str, value: Any) -> None:
        if isinstance(value, dict):
            for key in sorted(value, key=str):
                update(f"{path}/{key}", value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(f"{path}:{len(value)}".encode())
            for index, item in enumerate(value):
                update(f"{path}[{index}]", item)
        elif isinstance(value, torch.Tensor):
            # Its dtype and shape too: the same bytes hold other values in another.
            digest.update(f"{path}:{value.dtype}{tuple(value.shape)}".encode())
            value = value.detach().contiguous().cpu().reshape(-1).view(torch.uint8)
            digest.update(value.numpy().tobytes())
        else:
            digest.update(f"{path}={value!r}".encode())

    for recipe in sorted(quantizer_states, key=lambda r: r.checkpoint_signature):
        # The state restore_quantizer_state rebuilds each quantizer from, and its tensors.
        update(str(recipe.checkpoint_signature), quantizer_states[recipe])
    return digest.hexdigest()


def _plan_signature(model: nn.Module) -> tuple | None:
    """The world size, expert-parallel degree and dense layout of ``model``'s recorded plan."""
    plan = recorded_distribution_plan(model)
    return None if plan is None else (plan.world_size, plan.ep_size, plan.dense)


# Whose and which run's calibration a file holds, and of which shards: a file this release writes
# records all of it, and a file written before records none.
_PROVENANCE = ("checkpoint_rank", "checkpoint_world_size", "parallel_layout", "search_id")


def _missing_provenance(state: dict) -> list[str]:
    """The provenance ``state`` lacks, if it records only part of it."""
    missing = [key for key in _PROVENANCE if state.get(key) is None]
    return [] if len(missing) == len(_PROVENANCE) else missing


def _resume_together(progresses: list) -> None:
    if any(restored != progresses[0] for restored in progresses):
        raise ValueError(
            "Distributed AutoQuantize requires every rank's checkpoint at the same progress, every "
            "rank searching the same layers (pipeline-parallel stages, which do not, resume from a "
            "new checkpoint path). Restore all rank files from the same search, or use a new "
            "checkpoint path on every rank."
        )


class _AutoQuantizeBaseSearcher(BaseSearcher, ABC):
    """Base searcher for AutoQuantize algorithm."""

    # This searcher finds optimal per-layer quantization by searching across quantization formats
    # for each quantizable module (quant module). Optionally, quant grouping rules can restrict
    # certain modules to share the same format. Sensitivity scores are computed from perturbations
    # at score modules. See AutoQuantizeGradientSearcher for detailed documentation.

    candidate_stats: dict[str, dict[str, Any]]
    best: dict[str, Any]
    quantizer_states: dict
    method_name: str | None = None
    method_config_keys: frozenset[str] = frozenset()
    # Hands back the unconverted model for a failure before calibration; ``auto_quantize`` sets it
    # and ``before_search`` drops it once the checks before calibration pass.
    restore_unconverted: Callable[[], None] | None = None
    # Method options that change what a stored score means; saved so a re-solve can honor them.
    scoring_config_keys: frozenset[str] = frozenset()

    quant_grouping_rules = [
        r"^(.*?)\.(q_proj|k_proj|v_proj)$",  # q_proj, k_proj, v_proj for llama like models
        # gate_proj, up_proj, down_proj for Qwen3 like MoE models
        r"^(.*?\.mlp\.experts)\.\d+\.(gate_proj|up_proj|down_proj)$",
        r"^(.*?\.mixer\.experts)\.\d+\.(up_proj|down_proj)$",  # NemotronH MoE experts
        # NemotronH MoE experts in MCore naming (linear_fc1=gate+up fused, linear_fc2=down)
        r"^(.*?\.mlp\.experts\.local_experts)\.\d+\.(linear_fc1|linear_fc2)$",
        r"^(.*?)\.(gate_proj|up_proj)$",  # gate_proj, up_proj for llama like models
        r"^(.*?)\.(\d+\.(w1|w2|w3))$",  # mixtral experts
        # Qwen3.5/3.6 hybrid linear_attn: vLLM fuses (in_proj_qkv, in_proj_z)
        # into ``in_proj_qkvz`` and (in_proj_a, in_proj_b) into ``in_proj_ba`` and
        # requires fused shards to share quant_algo. Two callables (not one
        # regex) so qkv+z and a+b produce DIFFERENT group keys; each pair
        # stays with its own fusion partner.
        _linear_attn_qkvz_group_key,
        _linear_attn_ba_group_key,
    ]

    score_module_rules = []

    @property
    def default_search_config(self):
        """Get the default config for the searcher."""
        return {
            "quantization_formats": ["NVFP4_DEFAULT_CFG", "FP8_DEFAULT_CFG"],
            "fixed_quantization_config": None,
            "module_search_spaces": [],
            "data_loader": None,
            "num_calib_steps": 512,
            "num_score_steps": 128,
            "deployment": None,
            "disabled_layers": None,
            "verbose": is_master(),
            "checkpoint": None,
            "cost_model": COST_MODEL_WEIGHT,
            "cost": {},
            "active_moe_expert_ratio": None,
            "format_shard": None,
        }

    @property
    def default_state_dict(self) -> SearchStateDict:
        """Get the default state dict for AutoQuantize."""
        return {
            "method": self.method_name,
            "cost_model": "weight",
            "cost": {},
            "active_moe_expert_ratio": None,
            "cost_denominator": None,
            "quantization_formats_signature": None,
            "fixed_quantization_config_signature": None,
            "fixed_quantization_config": None,
            "module_search_space_signature": None,
            "resolved_search_setup_signature": None,
            "disabled_layers": None,
            "candidate_stats": defaultdict(dict),
            "quantizer_states": {},
            "format_shard": None,
            "num_calib_steps": None,
            "num_score_steps": None,
            "scoring_config": {},
            # The rank, world size and distribution plan that wrote the checkpoint: its quantizer
            # states are that rank's own, an expert-parallel rank's those of its own experts.
            "checkpoint_rank": None,
            "checkpoint_world_size": None,
            "distribution_plan": None,
            # The parallel groups the writer's searched modules span, by their ranks in order, which
            # also bind a model with no plan recorded, such as Megatron's.
            "parallel_layout": None,
            # Common to the files of every rank of one search, which calibrated and scored together.
            "search_id": None,
            "best": {"recipe": {}, "constraints": {}, "score": float("inf"), "is_satisfied": False},
        }

    def scoring_config_from(self, options: dict | None) -> dict:
        """The scoring options in ``options``, with the defaults for those it does not set."""
        defaults = self.default_search_config
        options = options or {}
        return {key: options.get(key, defaults[key]) for key in sorted(self.scoring_config_keys)}

    def unknown_scoring_options(self, state: dict) -> list[str]:
        """Scoring options ``state`` records that this searcher does not know, e.g. a renamed one."""
        return sorted(set(state.get("scoring_config") or {}) - self.scoring_config_keys)

    def scoring_mismatch(self, state: dict) -> str | None:
        """How the scores in ``state`` were taken other than this search's config takes them.

        Options a checkpoint does not record count as the defaults it was scored with.
        """
        if unknown := self.unknown_scoring_options(state):
            return f"Checkpoint scoring options {unknown} are not known to this search."
        restored = self.scoring_config_from(state.get("scoring_config"))
        current = self.scoring_config_from(self.config)
        if restored != current:
            return f"Checkpoint scoring options {restored} do not match current {current}."
        return None

    def sanitize_search_config(self, config: SearchConfig | None) -> SearchConfig:
        """Sanitize the search config dict."""
        config = config or {}
        config = super().sanitize_search_config(config)
        assert config["data_loader"] is not None, (
            "`data_loader` must be provided for `auto_quantize`."
        )
        assert config["forward_step"] is not None, (
            "`forward_step` must be provided for `auto_quantize`."
        )
        if config["format_shard"] is not None:
            index, count = config["format_shard"]
            if not (isinstance(index, int) and isinstance(count, int) and 0 <= index < count):
                raise ValueError("format_shard must be (index, count) with 0 <= index < count.")
            if self.method_name not in ("gradient", "kl_div"):
                raise ValueError("format_shard supports method='gradient' or 'kl_div'.")
            if config["checkpoint"] is None:
                raise ValueError("format_shard needs a checkpoint to save the shard's scores.")
            config["format_shard"] = (index, count)
        return config

    def validate_search_input(self, constraints, config, model: nn.Module | None = None) -> None:
        """Validate method-specific inputs before quantizing the model."""
        # Refuse scores of another method or scoring options before the model is converted, so the
        # caller can retry the same model with another checkpoint. The search restores the state
        # read here rather than reading the checkpoint again.
        self.config = config
        self._preloaded_state = None
        self.reset_search()
        loaded = False

        def resume_point():
            nonlocal loaded
            loaded = self.load_search_checkpoint()
            state = self.state_dict()
            # A file this release wrote records all of its provenance and an older one none: one
            # recording part of it, as no search writes, cannot show whose and which run's
            # calibration it holds.
            if (
                is_distributed_run()
                and (state["quantizer_states"] or state["candidate_stats"])
                and (missing := _missing_provenance(state))
            ):
                raise ValueError(
                    f"Rank {rank()}'s AutoQuantize checkpoint records only part of its provenance, "
                    f"not {', '.join(missing)}. Restore each rank's own file from the same search, "
                    "or use a new checkpoint path."
                )
            # On several ranks, a file another rank wrote holds other quantizer states, such as
            # other experts'.
            if is_distributed_run() and state["checkpoint_rank"] not in (None, rank()):
                raise ValueError(
                    f"Rank {rank()}'s AutoQuantize checkpoint was written by rank "
                    f"{state['checkpoint_rank']}. Restore each rank's own file from the same "
                    "search, or use a new checkpoint path."
                )
            # A run of another size wrote its files for its own ranks, e.g. their own experts, plan
            # or none (Megatron's); one process refuses them too. Older files, unrecorded, resume.
            world_size = torch.distributed.get_world_size() if is_distributed_run() else 1
            if (state["quantizer_states"] or state["candidate_stats"]) and state[
                "checkpoint_world_size"
            ] not in (None, world_size):
                raise ValueError(
                    "The AutoQuantize checkpoint was written by a run of "
                    f"{state['checkpoint_world_size']} ranks, not {world_size}. Resume with the "
                    "same world size, or use a new checkpoint path. To re-solve its scores in one "
                    "process, pass its search state and constraints to get_auto_quantize_config(), "
                    "e.g. get_auto_quantize_config(state, {'effective_bits': 4.8})."
                )
            # Another plan, or none, gives a rank other experts, or another share of the dense part.
            # Older files, recording no world size, record no plan either and resume.
            plan = None if model is None else _plan_signature(model)
            recorded = state["distribution_plan"]
            if (
                is_distributed_run()
                and model is not None
                and (state["quantizer_states"] or state["candidate_stats"])
                and recorded != plan
                and (recorded is not None or state["checkpoint_world_size"] is not None)
            ):
                raise ValueError(
                    "The AutoQuantize checkpoint was written under (world size, expert-parallel "
                    f"degree, dense layout) {recorded}, not {plan}. Resume "
                    "with the same ones, or use a new checkpoint path."
                )
            # Everything restored but the solved result and what is each rank's own (its rank,
            # groups and calibrations, by format), as a digest: compared only for equality.
            restored = _comparable(
                {
                    **{
                        key: value
                        for key, value in state.items()
                        if key not in ("best", "checkpoint_rank", "parallel_layout")
                    },
                    "quantizer_states": sorted(
                        r.checkpoint_signature for r in state["quantizer_states"]
                    ),
                }
            )
            return hashlib.sha256(repr(restored).encode()).hexdigest()

        if is_distributed_run():
            # In one collective, so a file failing to load, or a rank at another point (every rank
            # searches the same layers), makes every rank raise first.
            all_reduce("AutoQuantize checkpoint", resume_point, _resume_together)
        else:
            resume_point()
        state = self.state_dict()
        self._preloaded_state = state if loaded else {}
        if not state["candidate_stats"]:
            return
        if state.get("method") not in (None, self.method_name):
            raise ValueError(
                f"Checkpoint method '{state['method']}' does not match current method "
                f"'{self.method_name}'. Use a different checkpoint path."
            )
        if mismatch := self.scoring_mismatch(state):
            raise ValueError(f"{mismatch} Use a different checkpoint path.")

    def load_search_checkpoint(self) -> bool:
        state, self._preloaded_state = getattr(self, "_preloaded_state", None), None
        if state is not None:  # read by validate_search_input; search() reset the attributes
            for key, value in state.items():
                setattr(self, key, value)
            return bool(state)
        loaded = super().load_search_checkpoint(strict=False)
        # safe_save stores the defaultdict as a dict, which scoring after a resume fills by name.
        self.candidate_stats = defaultdict(dict, self.candidate_stats)
        return loaded

    def save_search_checkpoint(self, verbose=False) -> None:
        if is_distributed_run():
            _save_together(self, verbose, "AutoQuantize checkpoint save")
        else:
            super().save_search_checkpoint(verbose)

    @staticmethod
    def _is_auto_quantize_module(module):
        if (is_quantized_linear(module) or isinstance(module, QuantLinearConvBase)) and isinstance(
            module, QuantModule
        ):
            return True
        # Fused MoE experts: a single ``QuantModule`` that owns N per-expert
        # weight quantizers in an ``nn.ModuleList`` plus shared input quantizers.
        # All N experts in a layer share one search dimension (one recipe per
        # fused module).
        return _is_hf_quant_fused_experts_module(module) and isinstance(module, QuantModule)

    @staticmethod
    def _get_search_recipes(quantization_formats):
        return sorted(
            {
                QuantRecipe(quant_cfg=q[0], name=q[1])
                if isinstance(q, tuple)
                else QuantRecipe(quant_cfg=q)
                for q in quantization_formats
            }
        )

    def _apply_quant_group_rule(self, name: str, rule) -> str | None:
        """Apply a single quant_group_rule to a module name.

        Args:
            name: Module name
            rule: Either a regex pattern string or a callable that returns a unique key;
                If callable, it should take the model and the name as input and return the unique key

        Returns:
            The group key if the rule matches, None otherwise
        """
        if callable(rule):
            return rule(self.model, name)
        else:
            # Regex pattern
            pattern = re.compile(rule)
            match = pattern.match(name)
            if match:
                return match.group(1)
        return None

    def _apply_score_group_rule(self, name: str, rule) -> str | None:
        """Apply a single score_group_rule to a module name.

        Args:
            name: Module name
            rule: Either a regex pattern string or a callable that returns the score module name.
                If callable, it should take the model and the name as input and return the score module name

        Returns:
            The score module name if the rule matches, None otherwise
        """
        if callable(rule):
            return rule(self.model, name)
        else:
            # Regex pattern - return the matched name or full match
            pattern = re.compile(rule)
            match = pattern.match(name)
            if match:
                # For score rules, return the full match or first group
                return match.group(0) if match.lastindex is None else match.group(1)
        return None

    def _get_score_module_from_name(
        self, model: nn.Module, score_module_name: str, quant_module: nn.Module
    ) -> nn.Module:
        """Get the actual score module object from its name.

        Args:
            model: The model containing all modules
            score_module_name: The name of the score module to retrieve
            quant_module: The quantized module for which the score is estimated

        Returns:
            The score module object, or the quantized module itself if the score module is not found
        """
        try:
            score_module = model.get_submodule(score_module_name)
            return score_module
        except AttributeError:
            warnings.warn(
                f"Score module '{score_module_name}' not found. Score will estimated from the quantized module itself."
            )
            return quant_module

    def _normalize_module_search_spaces(self, module_search_spaces):
        """Convert processed API search spaces to QuantRecipe-based rules."""
        return [
            {
                "module_name_patterns": tuple(search_space["module_name_patterns"]),
                "quant_recipes": self._get_search_recipes(search_space["quantization_formats"]),
                "allow_no_quant": search_space["allow_no_quant"],
            }
            for search_space in module_search_spaces
        ]

    def _candidate_signatures(self) -> dict:
        """Checkpoint-stable signatures of this config's global, fixed and per-module candidates."""
        fixed = self._get_search_recipes(
            [self.config["fixed_quantization_config"]]
            if self.config["fixed_quantization_config"] is not None
            else []
        )
        return {
            "quantization_formats_signature": _quantization_formats_signature(
                self._get_search_recipes(self.config["quantization_formats"])
            ),
            "fixed_quantization_config_signature": fixed[0].checkpoint_signature if fixed else None,
            "module_search_space_signature": _module_search_space_signature(
                self._normalize_module_search_spaces(self.config["module_search_spaces"])
            ),
        }

    def candidate_mismatch(self, state: dict) -> str | None:
        """How the candidates of a checkpoint's calibration or scores differ from this config's."""
        if not (state.get("quantizer_states") or state.get("candidate_stats")):
            return None
        current = self._candidate_signatures()
        restored = state.get("quantization_formats_signature")
        if restored is None:
            return (
                "Checkpoint does not record its quantization_formats signature and cannot be "
                "safely reused."
            )
        if restored != current["quantization_formats_signature"]:
            return "Checkpoint quantization_formats do not match the current search config."
        if (
            state.get("fixed_quantization_config_signature")
            != current["fixed_quantization_config_signature"]
        ):
            return "Checkpoint fixed_quantization_config does not match the current search config."
        restored = state.get("module_search_space_signature")
        if (restored is None and current["module_search_space_signature"]) or (
            restored is not None and restored != current["module_search_space_signature"]
        ):
            return "Checkpoint module_search_spaces do not match the current search config."
        return None

    @staticmethod
    def _match_module_search_space(quant_module_names, module_search_spaces):
        """Return the unique rule that fully covers a runtime-grouped decision."""
        matched_search_spaces = []
        for search_space in module_search_spaces:
            matches = [
                any(
                    fnmatch.fnmatch(module_name, pattern)
                    for pattern in search_space["module_name_patterns"]
                )
                for module_name in quant_module_names
            ]
            if not any(matches):
                continue
            if not all(matches):
                raise ValueError(
                    "A module_search_spaces rule partially matches runtime-grouped modules "
                    f"{quant_module_names}. Update its module_name_patterns so the rule covers "
                    "the entire group or none of it."
                )
            matched_search_spaces.append(search_space)

        if len(matched_search_spaces) > 1:
            raise ValueError(
                "Multiple module_search_spaces rules match runtime-grouped modules "
                f"{quant_module_names}. Make the module_name_patterns disjoint."
            )
        return matched_search_spaces[0] if matched_search_spaces else None

    @staticmethod
    def _resolve_fixed_group_recipe(quant_modules, quant_module_names, fixed_recipe):
        """Resolve a full-model PTQ baseline to one runtime-group-compatible fixed choice."""
        format_signatures = [_fixed_module_format_signature(module) for module in quant_modules]
        if any(signature != format_signatures[0] for signature in format_signatures[1:]):
            raise ValueError(
                "The fixed quantize baseline assigns incompatible formats to runtime-grouped "
                f"modules {quant_module_names}. Move the entire group into one explicit "
                "AutoQuantize module_search_spaces entry."
            )

        compressions = [
            _fixed_module_weight_compression(module, fixed_recipe.config.effective_bits)
            for module in quant_modules
        ]
        if any(abs(value - compressions[0]) > 1e-12 for value in compressions[1:]):
            raise ValueError(
                "The fixed quantize baseline assigns different weight costs to runtime-grouped "
                f"modules {quant_module_names}. Move the entire group into one explicit "
                "AutoQuantize module_search_spaces entry."
            )

        compression = compressions[0]
        if abs(compression - 1.0) <= 1e-12:
            return QuantRecipe(quant_cfg=None)
        if abs(compression - fixed_recipe.compression) > 1e-12:
            raise ValueError(
                "The fixed quantize baseline resolves some unmatched modules to a different "
                "numerical format than its effective_bits cost. Use one uniform PTQ format as "
                "the baseline and put format-specific modules in AutoQuantize "
                "module_search_spaces."
            )
        return fixed_recipe

    def insert_hparams_after_merge_rules(
        self,
        model,
        quant_recipes,
        disabled_layers=None,
        module_search_spaces=None,
        fixed_recipe=None,
    ):
        """Restrict the search space using the merge rules and insert the hparams for the model."""
        # TRTLLM fuses linear layers such as q_proj, k_proj, v_proj into same layer
        # Hence we need to restrict the search space so that all these layers share the same recipe
        # Lets group the modules based on the rules and insert the same hparam for all the modules in the group

        if disabled_layers is None:
            disabled_layers = []
        elif isinstance(disabled_layers, str):
            disabled_layers = [disabled_layers]

        # Map from group key to list of (quant_module, name, disabled, score_module)
        search_map: dict[str, list[tuple[nn.Module, str, bool, nn.Module]]] = {}

        for name, module in model.named_modules():
            if not self._is_auto_quantize_module(module):
                continue

            # Skip layers that match disabled_layers patterns
            disabled = False
            for pattern in disabled_layers:
                if fnmatch.fnmatch(name, pattern):
                    disabled = True
                    break

            # Apply quant_grouping_rules to determine the group key
            group_key = name  # Default: each module in its own group
            for rule in self.quant_grouping_rules:
                result = self._apply_quant_group_rule(name, rule)
                if result is not None:
                    group_key = result
                    # We support only one rule for matching per module
                    break

            # Apply score_module_rules to determine the score module name, then get the actual module
            score_module_name = name  # Default: score from same module
            for rule in self.score_module_rules:
                result = self._apply_score_group_rule(name, rule)
                if result is not None:
                    score_module_name = result
                    # We support only one rule for matching per module
                    break

            # Get the actual score module object immediately
            score_module = self._get_score_module_from_name(model, score_module_name, module)

            if group_key not in search_map:
                search_map[group_key] = [(module, name, disabled, score_module)]
            else:
                search_map[group_key].append((module, name, disabled, score_module))

        for group_key, module_info_list in search_map.items():
            quant_modules = [module for module, _, _, _ in module_info_list]
            disabled = any(disabled for _, _, disabled, _ in module_info_list)
            score_modules = [score_module for _, _, _, score_module in module_info_list]
            quant_module_names = [name for _, name, _, _ in module_info_list]
            cost_weight = self._cost_model.module_cost_weight(
                quant_module_names, self.config["cost"]
            )

            search_space = self._match_module_search_space(
                quant_module_names, module_search_spaces or []
            )
            if disabled:
                _quant_recipes = None
                allow_no_quant = True
                resolved_fixed_recipe = None
            elif search_space is not None:
                _quant_recipes = search_space["quant_recipes"]
                allow_no_quant = search_space["allow_no_quant"]
                resolved_fixed_recipe = None
            elif fixed_recipe is not None:
                resolved_fixed_recipe = self._resolve_fixed_group_recipe(
                    quant_modules, quant_module_names, fixed_recipe
                )
                _quant_recipes = [resolved_fixed_recipe]
                allow_no_quant = False
            else:
                _quant_recipes = quant_recipes
                allow_no_quant = True
                resolved_fixed_recipe = None
            hparam = QuantRecipeHparam(
                _quant_recipes,
                quant_modules=quant_modules,
                score_modules=score_modules,
                name=str(group_key),
                quant_module_names=quant_module_names,
                cost_weight=cost_weight,
                allow_no_quant=allow_no_quant,
                fixed_recipe=resolved_fixed_recipe,
            )

            for module in quant_modules:
                module._register_hparam("quant_recipe", hparam)

    def _get_formatted_weight_compression_constraint(self):
        effective_bits = self.constraints["effective_bits"]
        assert effective_bits > 0 and effective_bits <= 16, (
            "effective_bits should be between 0 and 16."
        )
        weight_compression = self.constraints["effective_bits"] / 16.0

        return weight_compression

    def _verify_constraint(self, search_recipes):
        assert self.constraints["effective_bits"] >= search_recipes[0].num_bits, (
            f"The effective_bits {self.constraints['effective_bits']} constraint cannot be lower than the "
            f"num_bits of most aggressive quantization format for this search which is "
            f"{search_recipes[0]} whose num_bits = {search_recipes[0].num_bits}."
        )

    def _resolved_search_setup_signature(self, quant_recipe_hparams) -> tuple:
        """Fingerprint the runtime groups, choices, scoring boundaries, and cost weights."""
        module_names = {id(module): name for name, module in self.model.named_modules()}
        signature = []
        for hparam in quant_recipe_hparams:
            replay_attrs = tuple(
                (module_name, tuple(attrs))
                for module_name, attrs in sorted(hparam.quant_module_replay_attrs.items())
            )
            score_module_names = tuple(
                sorted(
                    module_names.get(id(module), type(module).__qualname__)
                    for module in hparam.score_modules
                )
            )
            signature.append(
                (
                    hparam.name,
                    tuple(sorted(hparam.quant_module_names)),
                    replay_attrs,
                    score_module_names,
                    tuple(sorted(recipe.checkpoint_signature for recipe in hparam.solver_choices)),
                    hparam.allow_no_quant,
                    hparam.is_fixed,
                    float(hparam.cost_weight),
                )
            )
        return tuple(sorted(signature, key=repr))

    def _verify_resolved_constraint(self, quant_recipe_hparams) -> None:
        """Fail before calibration when resolved per-group choices cannot meet the budget."""
        no_quant_recipe = QuantRecipe(quant_cfg=None)
        # Price every live group and choice once, in the live order every rank shares (get_cost
        # syncs over parallel groups); a resumed search reprices its saved rows from these.
        self._live_prices = {
            id(hparam): (
                hparam.get_cost(no_quant_recipe),
                {
                    recipe.checkpoint_signature: hparam.get_cost(recipe)
                    for recipe in hparam.solver_choices
                },
            )
            for hparam in quant_recipe_hparams
        }
        uncompressed_cost = sum(prices[0] for prices in self._live_prices.values())
        minimum_cost = sum(min(prices[1].values()) for prices in self._live_prices.values())

        # The costs are summed over every group the ranks share but not over pipeline stages, whose
        # budgets are their own: a stage refusing its budget alone would leave the others waiting.
        with fail_together("AutoQuantize budget"):
            if uncompressed_cost <= 0:
                raise ValueError(
                    "AutoQuantize cost denominator is zero after applying the resolved cost "
                    "constraints. Include at least one quantizable module in the cost model."
                )
            target_cost = uncompressed_cost * self._get_formatted_weight_compression_constraint()
            tolerance = uncompressed_cost * 1e-12
            if minimum_cost > target_cost + tolerance:
                minimum_effective_bits = minimum_cost / uncompressed_cost * 16
                raise ValueError(
                    f"The effective_bits target {self.constraints['effective_bits']} is infeasible "
                    "for the resolved module search spaces. The minimum achievable effective bits "
                    f"is {minimum_effective_bits:.4f}."
                )

    @abstractmethod
    def estimate_sensitivity_scores(self) -> None:
        """Estimate sensitivity scores and track them with Hparam."""

    def initialize_candidate_stats(self):
        """Initialize the candidate stats for the model."""
        no_quant_recipe = QuantRecipe(quant_cfg=None)
        for name, hparam in named_hparams(self.model, unique=True):
            if not isinstance(hparam, QuantRecipeHparam):
                continue

            formats, raw_scores, scores, costs = [], [], [], []
            for recipe in hparam.solver_choices:
                formats.append(recipe)
                # A format shard leaves other shards' formats unscored; their merge fills them.
                scored = self._scores_recipe(hparam, recipe)
                raw_scores.append(hparam.get_score(recipe) if scored else None)
                costs.append(hparam.get_cost(recipe))
            scores = _monotone_scores(raw_scores)

            self.candidate_stats[name]["formats"] = formats
            self.candidate_stats[name]["scores"] = scores
            self.candidate_stats[name]["raw_scores"] = raw_scores
            self.candidate_stats[name]["costs"] = costs
            self.candidate_stats[name]["module_names"] = hparam.quant_module_names
            self.candidate_stats[name]["quantizer_attrs"] = hparam.quant_module_replay_attrs
            self.candidate_stats[name]["cost_weight"] = hparam.cost_weight
            self.candidate_stats[name]["allow_no_quant"] = hparam.allow_no_quant
            self.candidate_stats[name]["is_fixed"] = hparam.is_fixed
            # Keep the no-quant cost as denominator metadata even when no-quant is not
            # solver-selectable for this hparam. Fixed formats must remain in the cost model.
            self.candidate_stats[name]["uncompressed_cost"] = hparam.get_cost(no_quant_recipe)
            # The group's (cost-weighted) weight size as this cost model counts it. Searches saved
            # before it was recorded may count fused experts short; see _warn_on_unsized_costs.
            self.candidate_stats[name]["weight_size"] = self.candidate_stats[name][
                "uncompressed_cost"
            ]

    def _refresh_candidate_costs(self) -> bool:
        """Reprice restored candidates with the live prices, keeping their scores.

        Costs depend only on the weights and formats, so a resumed search uses the prices
        _verify_resolved_constraint() took from the model rather than costs an older cost model
        may have saved. It issues no collectives of its own: saved rows and formats, which may be
        ordered differently on each rank, only look prices up. Returns whether any cost changed.
        """
        changed = False
        # Every saved group, looked up by its saved name as run_search() does: a shared group's
        # first registered member may differ on resume.
        for name, stats in self.candidate_stats.items():
            hparam = get_hparam(self.model, name)
            if not isinstance(hparam, QuantRecipeHparam) or id(hparam) not in self._live_prices:
                raise ValueError(f"Saved AutoQuantize group {name} is not searched on resume.")
            uncompressed_cost, prices = self._live_prices[id(hparam)]
            # Match by config identity, as the resume checks do: a display name may change.
            costs = [prices[_saved_signature(fmt, hparam)] for fmt in stats["formats"]]
            if (
                costs != stats.get("costs")
                or uncompressed_cost != stats.get("uncompressed_cost")
                or uncompressed_cost != stats.get("weight_size")
            ):
                stats["costs"], stats["uncompressed_cost"] = costs, uncompressed_cost
                stats["weight_size"] = uncompressed_cost
                changed = True
        # A solve recomputes the denominator; refresh the restored one too, as it is kept with them.
        if self.cost_denominator is not None:
            denominator = self._get_total_weight_size_from_candidate_stats(self.candidate_stats)
            changed = changed or denominator != self.cost_denominator
            self.cost_denominator = denominator
        return changed

    # Whether the ranks step their batches together (_batches), set in before_search.
    _forwards_synchronize = False

    def _batches(
        self, num_steps: int, check_step: Callable[[], None] | None = None, data_loader=None
    ):
        """Up to ``num_steps`` batches of ``data_loader``, by default the calibration data loader.

        Where the forwards run collectives of their own, the experts' all-to-alls under expert
        parallelism or FSDP2's gathers, a rank whose loader runs out first would leave the others in
        them: there, the ranks step together (``_lockstep_batches``), each step after
        ``check_step``. Elsewhere they step on their own, without it: raised on one rank alone, it
        would leave the others in the caller's next collective.
        """
        data_loader = self.config["data_loader"] if data_loader is None else data_loader
        if self._forwards_synchronize:
            yield from _lockstep_batches(data_loader, num_steps, "AutoQuantize batch", check_step)
        else:
            yield from (batch for _, batch in zip(range(num_steps), data_loader))

    def _run_func(self, func, num_iters=1, desc="", check_step=None, data_loader=None):
        batches = self._batches(num_iters, check_step, data_loader)
        for data in tqdm(batches, desc=desc, total=num_iters):
            func(self.model, data)

    def _other_shards_recipes(self, quant_recipe_hparams, search_recipes) -> set:
        """The searched formats this format shard leaves to the others; none without sharding.

        Formats are dealt round-robin in canonical (compression, then config) order, each
        calibrated and scored by its own shard. Every shard calibrates the formats groups hold
        fixed, since those shape the reference the other groups are scored against.
        """
        if self.format_shard is None:
            return set()
        index, count = self.format_shard
        configurable = [hparam for hparam in quant_recipe_hparams if hparam.is_configurable]
        searched = [
            recipe
            for recipe in search_recipes
            if not recipe.is_no_quant and any(recipe in hparam.choices for hparam in configurable)
        ]
        if count > len(searched):
            raise ValueError(
                f"format_shard count {count} exceeds {len(searched)} searched formats."
            )
        owned = set(searched[index::count])
        for hparam in configurable:
            hparam._scored_recipes = owned
        held = {
            recipe
            for hparam in quant_recipe_hparams
            if not hparam.is_configurable
            for recipe in hparam.choices
        }
        return set(searched) - owned - held - self._shared_calibration_recipes(quant_recipe_hparams)

    def _shared_calibration_recipes(self, quant_recipe_hparams) -> set:
        """Recipes every format shard calibrates besides its own (e.g. a scoring context)."""
        return set()

    def _scores_recipe(self, hparam, recipe) -> bool:
        """Whether this process scores ``recipe`` of ``hparam``; BF16 scores 0 by construction."""
        return recipe.is_no_quant or recipe in hparam.scored_choices

    def _snapshot_source_weights(self, quant_recipe_hparams, search_recipes):
        """CPU copies of the weights candidates' calibrations will rewrite, or None if none will.

        Refuses, before any calibration, a candidate that also transforms the weight it rewrites,
        one whose quantizers cannot hold the rewrite (``_rewritten_weight``), and one whose weight
        the copy cannot restore (``_check_restorable``).
        """
        params = {}
        for recipe in filter(_rewrites_weights, search_recipes):
            methods = _algorithm_methods(recipe.config.algorithm)
            if unsupported := methods - _REWRITE_COMPATIBLE_METHODS:
                raise NotImplementedError(
                    f"AutoQuantize candidate {recipe} rewrites weights with "
                    f"{sorted(methods & _WEIGHT_REWRITING_METHODS)}, whose codes are for the "
                    f"weight itself, but also calibrates with {sorted(unsupported)}, which would "
                    "quantize a transformed weight. Combine GPTQ or imatrix only with max."
                )
            for hparam in quant_recipe_hparams:
                for module, attr, quantizer in hparam._iter_quantizer_choices(recipe):
                    param = _rewritten_weight(recipe, hparam.name, module, attr, quantizer)
                    if param is not None:
                        params[param] = hparam.name
        if not params:
            return None
        _check_restorable(self.model, params)
        return {param: param.detach().to("cpu", copy=True) for param in params}

    @staticmethod
    def _restore_source_weights(source_weights):
        with torch.no_grad():
            for param, source in (source_weights or {}).items():
                param.copy_(source)

    @staticmethod
    def _replay_pinned_codes(quant_recipe_hparams):
        """Make the active candidate replay the codes its calibration pinned, over any weight.

        A weight the calibration left alone holds no pin, such as one imatrix skips for an
        unweighted format like Q8_0; it keeps quantizing the source weight, as the selected model
        will.
        """
        for hparam in quant_recipe_hparams:
            for module in hparam.quant_modules:
                for weight, quantizer in module.iter_weights_for_calibration():
                    if quantizer.is_enabled and _full_pin(quantizer, weight) is not None:
                        setattr(quantizer, PIN_OVERRIDES_WEIGHT, True)

    def _write_selected_codes_to_weights(self):
        """Leave each selected weight-rewriting candidate's weights as its codes decode, as GPTQ does."""

        def replays(quantizer):
            return getattr(quantizer, PIN_OVERRIDES_WEIGHT, False)

        with torch.no_grad():
            for _, hparam in named_hparams(self.model, unique=True):
                if not isinstance(hparam, QuantRecipeHparam):
                    continue
                for module in hparam.quant_modules:
                    # Quantizers first: a fused-experts weight slice is a gather under FSDP2.
                    if not any(map(replays, module.iter_weight_quantizers_for_calibration())):
                        continue
                    for weight, quantizer in module.iter_weights_for_calibration():
                        if replays(quantizer):
                            weight.copy_(
                                GGML_FORMAT_REGISTRY[quantizer.num_bits].decode_pinned(
                                    quantizer, weight
                                )
                            )
                            # A decoding encodes to its codes at the pinned scales.
                            drop_search_scales(quantizer)
                # Including the candidates not selected, which would otherwise replay their codes
                # over the selected weights if made active again.
                for _, _, quantizer in hparam._iter_quantizer_choices():
                    for q in filter(replays, _iter_tensor_quantizers(quantizer)):
                        setattr(q, PIN_OVERRIDES_WEIGHT, False)

    def before_search(self):
        """Prepare the model for search by calibrating the quantizers  and collecting ``AutoQuantize`` score."""
        # Import here to avoid circular import
        from modelopt.torch.quantization.model_quant import calibrate

        from .conversion import restore_quantizer_state, update_quantize_metadata
        from .utils import get_quantizer_state_dict, set_quantizer_state_dict

        super().before_search()
        self.constraints = normalize_auto_quantize_constraints(self.model, self.constraints)
        self.config["cost_model"] = self.constraints["cost_model"]
        self.config["cost"] = self.constraints.get("cost", {})
        self.config["active_moe_expert_ratio"] = self.config["cost"].get(
            ACTIVE_MOE_EXPERT_RATIO_KEY
        )
        cost_model = get_auto_quantize_cost_model(self.config["cost_model"])
        restored_method = getattr(self, "method", None)
        if self.candidate_stats and restored_method not in (None, self.method_name):
            raise ValueError(
                f"Checkpoint method '{restored_method}' does not match current method "
                f"'{self.method_name}'. Use a different checkpoint path."
            )
        restored_cost_model = getattr(self, "cost_model", "weight")
        restored_active_moe_expert_ratio = getattr(self, "active_moe_expert_ratio", None)
        if self.candidate_stats and (
            restored_cost_model != self.config["cost_model"]
            or restored_active_moe_expert_ratio != self.config["active_moe_expert_ratio"]
        ):
            raise ValueError(
                "Checkpoint AutoQuantize cost model does not match current search config: "
                f"checkpoint=({restored_cost_model}, {restored_active_moe_expert_ratio}), "
                f"current=({self.config['cost_model']}, {self.config['active_moe_expert_ratio']}). "
                "Use a different checkpoint path."
            )
        mismatch = self.scoring_mismatch(self.state_dict()) if self.candidate_stats else None
        if mismatch:
            raise ValueError(f"{mismatch} Use a different checkpoint path.")
        # validate_search_input refused a checkpoint of another world size or plan.
        plan = _plan_signature(self.model)
        world_size = torch.distributed.get_world_size() if is_distributed_run() else 1
        self.method = self.method_name
        self.scoring_config = self.scoring_config_from(self.config)
        self.cost_model = self.config["cost_model"]
        self.cost = self.config["cost"]
        self.active_moe_expert_ratio = self.config["active_moe_expert_ratio"]
        self.disabled_layers = self.config["disabled_layers"]
        self.cost_denominator = getattr(self, "cost_denominator", None)
        self.checkpoint_rank = rank()
        distribution = recorded_distribution_plan(self.model)
        self._forwards_synchronize = is_distributed_run() and (
            (distribution is not None and distribution.is_expert_parallel)
            or is_fsdp2_model(self.model)
        )
        self.checkpoint_world_size = world_size
        self.distribution_plan = plan
        # Rank and plan say whose shard a file holds, not which run wrote it: a resume keeps the ID
        # every rank restored alike, and a new search, or files saved without one, takes rank 0's.
        if self.search_id is None:
            self.search_id = (
                broadcast_from("AutoQuantize search ID", lambda: uuid.uuid4().hex)
                if is_distributed_run()
                else uuid.uuid4().hex
            )

        module_search_spaces = self._normalize_module_search_spaces(
            self.config["module_search_spaces"]
        )
        default_search_recipes = self._get_search_recipes(self.config["quantization_formats"])
        fixed_search_recipes = self._get_search_recipes(
            [self.config["fixed_quantization_config"]]
            if self.config["fixed_quantization_config"] is not None
            else []
        )
        assert len(fixed_search_recipes) <= 1
        fixed_recipe = fixed_search_recipes[0] if fixed_search_recipes else None
        has_restored_calibration_or_scores = bool(self.quantizer_states or self.candidate_stats)
        mismatch = self.candidate_mismatch(self.state_dict())
        if mismatch:
            raise ValueError(f"{mismatch} Use a different checkpoint path.")
        for key, signature in self._candidate_signatures().items():
            setattr(self, key, signature)
        self.fixed_quantization_config = (
            fixed_recipe.config.model_dump() if fixed_recipe is not None else None
        )

        search_recipes = sorted(
            {
                *default_search_recipes,
                *fixed_search_recipes,
                *(
                    recipe
                    for search_space in module_search_spaces
                    for recipe in search_space["quant_recipes"]
                ),
            }
        )
        self._verify_constraint(search_recipes)
        self._cost_model = cost_model
        restored_parallel_layout = getattr(self, "parallel_layout", None)
        # A rank refusing its search groups alone, e.g. by a rule for a group only its pipeline
        # stage holds, or refusing its own checkpoint, would leave the others in the next cost sum.
        with fail_together("AutoQuantize search groups"):
            self.insert_hparams_after_merge_rules(
                self.model,
                default_search_recipes,
                self.config["disabled_layers"],
                module_search_spaces,
                fixed_recipe,
            )

            quant_recipe_hparams = [
                hparam
                for _, hparam in named_hparams(self.model, unique=True)
                if isinstance(hparam, QuantRecipeHparam)
            ]
            resolved_search_setup_signature = self._resolved_search_setup_signature(
                quant_recipe_hparams
            )
            module_names = {id(module): name for name, module in self.model.named_modules()}
            for refuse in (
                _refuse_static_bias_on_several_ranks,
                _refuse_token_shaped_expert_scales,
            ):
                refuse(self.model, quant_recipe_hparams, module_names, fixed_recipe)
            parallel_layout = _parallel_layout(
                quant_recipe_hparams, module_names, _fsdp2_sharded_alone(self.model)
            )
            restored_resolved_search_setup_signature = getattr(
                self, "resolved_search_setup_signature", None
            )
            if (
                has_restored_calibration_or_scores
                and restored_resolved_search_setup_signature is None
            ):
                raise ValueError(
                    "Checkpoint does not record its resolved search setup and cannot be safely "
                    "reused. Use a different checkpoint path."
                )
            if (
                has_restored_calibration_or_scores
                and restored_resolved_search_setup_signature != resolved_search_setup_signature
            ):
                raise ValueError(
                    "Checkpoint resolved search setup does not match the current runtime groups, "
                    "allowed choices, scoring boundaries, or cost weights. Use a different "
                    "checkpoint path."
                )
            # A file that records no layout, as those written before it was recorded, cannot show it
            # holds this rank's calibration: under tensor or expert parallelism each rank calibrates
            # its own shards, which another rank's file would restore unnoticed, also those of a
            # weight the layout records a placement of where no parallel state names its groups.
            if (
                restored_parallel_layout is None
                and self.quantizer_states
                and any(
                    weights or any(kind != "dp" and len(ranks) > 1 for kind, ranks in groups)
                    for _, groups, *weights in parallel_layout
                )
            ):
                raise ValueError(
                    "The AutoQuantize checkpoint records no parallel layout, as files written "
                    "before ModelOpt 0.50 do not, so this rank cannot verify it holds the "
                    "calibration of its own tensor- or expert-parallel shards. Use a new "
                    "checkpoint path, or re-solve its scores with get_auto_quantize_config()."
                )
            # This rank's own file against this rank's own groups and shards.
            if has_restored_calibration_or_scores and restored_parallel_layout not in (
                None,
                parallel_layout,
            ):
                if [e[:2] for e in restored_parallel_layout] != [e[:2] for e in parallel_layout]:
                    raise ValueError(
                        "The AutoQuantize checkpoint was written for other parallel groups than "
                        "this rank's. Resume with the same tensor-, expert- and data-parallel "
                        "groups, or use a new checkpoint path."
                    )
                raise ValueError(
                    "The AutoQuantize checkpoint records other weight shards than this rank's, or "
                    "no layout of a DTensor weight's shards, as one written under a transformers "
                    "release that loads the weights as plain shards does. Use a new checkpoint "
                    "path, or re-solve its scores with get_auto_quantize_config()."
                )
        if is_distributed_run():
            # A file that records no run (written before it was recorded) proves its calibration one
            # run's only by matching its peers': data-parallel replicas calibrate alike, and the
            # checks above refused such files under TP or EP.
            legacy = restored_parallel_layout is None and bool(self.quantizer_states)

            def refuse_unlike(calibrations: list) -> None:
                if len(set(calibrations)) > 1:
                    raise ValueError(
                        "The ranks' AutoQuantize checkpoints record no run, as files written "
                        "before ModelOpt 0.50 do not, and hold other calibrations: they come from "
                        "different runs. Resume every rank from the same run's files, or use a new "
                        "checkpoint path."
                    )

            all_reduce(
                "AutoQuantize checkpoint calibrations",
                lambda: _calibration_digest(self.quantizer_states) if legacy else None,
                refuse_unlike,
            )
        self.resolved_search_setup_signature = resolved_search_setup_signature
        self.parallel_layout = parallel_layout
        self._verify_resolved_constraint(quant_recipe_hparams)

        format_shard = self.config["format_shard"]
        restored_format_shard = self.format_shard
        if restored_format_shard is not None:
            restored_format_shard = tuple(restored_format_shard)
        if has_restored_calibration_or_scores and restored_format_shard != format_shard:
            raise ValueError(
                f"Checkpoint holds format shard {restored_format_shard}, not {format_shard}. "
                "Combine shard checkpoints with merge_auto_quantize_checkpoints() first."
            )
        self.format_shard = format_shard
        # Scores sum over the batches, so restored calibration and scores keep the step counts they
        # were computed with, which a shard's merge compares; a shard refuses to reuse them under
        # other counts. An unsharded search reuses them as before, e.g. to re-solve a budget.
        reused = {
            "num_calib_steps": bool(self.quantizer_states),
            "num_score_steps": bool(self.candidate_stats),
        }
        for key, is_reused in reused.items():
            if not is_reused:
                setattr(self, key, self.config[key])
            elif format_shard is not None and getattr(self, key) != self.config[key]:
                raise ValueError(
                    f"This shard's checkpoint was computed with {key}={getattr(self, key)}, not "
                    f"{self.config[key]}; resume it with the same counts or a new checkpoint."
                )
        # A weight or shard count one rank refuses alone would leave the others in the first
        # calibration.
        with fail_together("AutoQuantize source weights"):
            # A pipeline stage searches its own layers, and can search fewer formats than a shard
            # count its peers can split.
            other_shards_recipes = self._other_shards_recipes(quant_recipe_hparams, search_recipes)
            calibration_recipes = [r for r in search_recipes if r not in other_shards_recipes]

            source_weights = self._snapshot_source_weights(
                quant_recipe_hparams, calibration_recipes
            )
        QuantRecipe.disable_folding_pqs_to_weights()

        # Iterate over the search recipes and calibrate the quantizers for each recipe
        calibrated_new = False
        try:
            for recipe in calibration_recipes:
                if recipe == QuantRecipe(quant_cfg=None):  # No-quant format
                    continue

                for hparam in quant_recipe_hparams:
                    hparam.set_calibration_recipe(recipe)

                if recipe in self.quantizer_states:
                    saved = self.quantizer_states[recipe]
                    # Each rank restores its own file, which no other rank compares (e.g. its
                    # experts'): one not fitting its quantizers fails every rank, not it alone.
                    with fail_together("AutoQuantize restored calibration"):
                        # config is unused by restore_quantizer_state
                        restore_quantizer_state(
                            self.model, QuantizeConfig(), {"quantizer_state": saved["metadata"]}
                        )
                        # A quantizer the file holds no tensors for would keep the empty buffers
                        # restore_quantizer_state allocated it.
                        if missing := sorted(
                            name
                            for name, tensors in get_quantizer_state_dict(self.model).items()
                            if tensors and name not in saved["state_dict"]
                        ):
                            raise ValueError(
                                f"The AutoQuantize checkpoint holds no tensors for {len(missing)} "
                                f"quantizers of {recipe}, such as {missing[0]}. Use a new "
                                "checkpoint path."
                            )
                        set_quantizer_state_dict(self.model, saved["state_dict"])
                    if _rewrites_weights(recipe):
                        self._replay_pinned_codes(quant_recipe_hparams)
                    if self.config["verbose"]:
                        print_rank_0(f"AutoQuantize: Restored calibration for {recipe}")
                    continue

                # Free the weights conversion replaced before calibrating, as before scoring.
                # Restoring a file's calibration, above, changes no weights, nor does replaying its
                # codes: a refusal of a later payload still hands the unconverted model back.
                self.restore_unconverted = None
                # Lets reduce the number of calibration steps for AWQ since it takes longer
                num_calib_steps = (
                    self.config["num_calib_steps"]
                    if "awq" not in str(recipe.config.algorithm)
                    else max(1, self.config["num_calib_steps"] // 4)
                )

                def forward_loop(model):
                    self._run_func(
                        self.config["forward_step"],
                        num_iters=num_calib_steps,
                        desc=f"Calibrating for {recipe}",
                    )

                num_modes = len(ModeloptStateManager(self.model).state_dict())
                try:
                    calibrate(
                        self.model,
                        algorithm=recipe.config.algorithm,
                        forward_loop=forward_loop,
                    )
                finally:
                    # Calibrate adds a mode per algorithm (none for `algorithm: []`), also those
                    # an algorithm list completes before one fails. Since auto_quantize mixes the
                    # quantization recipes across layers, lets not save them in the modelopt state.
                    # TODO: This is a hack. We need to create a mode for auto_quantize to handle this in a clean way.
                    del ModeloptStateManager(self.model).state_dict()[num_modes:]
                if _rewrites_weights(recipe):
                    self._replay_pinned_codes(quant_recipe_hparams)
                    self._restore_source_weights(source_weights)
                metadata: dict = {}
                # config is unused by update_quantize_metadata
                update_quantize_metadata(self.model, QuantizeConfig(), metadata)
                self.quantizer_states[recipe] = {
                    "metadata": metadata["quantizer_state"],
                    "state_dict": get_quantizer_state_dict(self.model),
                }
                calibrated_new = True
        except BaseException:
            # The failing candidate may have rewritten weights before it failed.
            self._restore_source_weights(source_weights)
            raise
        finally:
            for hparam in quant_recipe_hparams:
                hparam.restore_active_quantizers()
        # Host memory the size of the rewritten weights; scoring does not read it.
        del source_weights
        self.restore_unconverted = None

        if calibrated_new:
            self.save_search_checkpoint(verbose=self.config["verbose"])

        if self.candidate_stats:
            if self.config["verbose"]:
                print_rank_0("AutoQuantize: Restored from checkpoint, skipping scoring")
            # Solve with costs from the model, not the saved ones, which an older cost model may
            # have computed. The resume does not save the checkpoint: it may be read-only, and its
            # saved best recipe matches its saved costs (a method that saves after solving, such as
            # aumann_shapley, then saves the repriced state with its new best recipe).
            if self._refresh_candidate_costs() and self.config["verbose"]:
                print_rank_0("AutoQuantize: Recomputed the checkpoint's candidate costs")
            return

        self.estimate_sensitivity_scores()
        self.initialize_candidate_stats()
        self.save_search_checkpoint(verbose=self.config["verbose"])

    @staticmethod
    def _print_recipe_summary(best_recipe, total_cost, total_weight_size, prefix="AutoQuantize"):
        for name, recipe in best_recipe.items():
            print_rank_0(f"{prefix} best recipe for {name.replace('.quant_recipe', '')}: {recipe}")
        effective_bits = (total_cost / total_weight_size) * 16
        print_rank_0(f"{prefix} effective bits: {effective_bits:.2f}")
        return effective_bits

    @staticmethod
    def _get_total_weight_size_from_candidate_stats(candidate_stats):
        no_quant_recipe = QuantRecipe(quant_cfg=None)
        total_weight_size = 0
        for candidate_stat in candidate_stats.values():
            if "uncompressed_cost" in candidate_stat:
                total_weight_size += candidate_stat["uncompressed_cost"]
                continue
            no_quant_idx = candidate_stat["formats"].index(no_quant_recipe)
            total_weight_size += candidate_stat["costs"][no_quant_idx]
        return total_weight_size

    def _get_constraints_for_search(self, max_weight_size, lower_bound=None):
        constraints = {
            "weight_size_after_compression": (
                lower_bound * max_weight_size if lower_bound else lower_bound,
                max_weight_size,
            )
        }
        return constraints, "weight_size_after_compression"

    def _get_search_lower_bounds(self):
        cost_model = getattr(self, "cost_model", getattr(self, "config", {}).get("cost_model"))
        if cost_model == COST_MODEL_ACTIVE_MOE:
            return [0.99, 0.90, None]
        return [None, 0.99, 0.90]

    def _run_linear_program_search(self, max_weight_size, verbose=False):
        """Select recipes with the standard AutoQuantize linear program."""
        for lower_bound in self._get_search_lower_bounds():
            constraints, constraint_name = self._get_constraints_for_search(
                max_weight_size, lower_bound
            )
            lps = LPS(
                name="AutoQuantize",
                constraints=constraints,
                constraints_to_candidate_costs={
                    constraint_name: [
                        candidate_stat["costs"] for candidate_stat in self.candidate_stats.values()
                    ]
                },
                candidate_scores=[
                    candidate_stat["scores"] for candidate_stat in self.candidate_stats.values()
                ],
                objective_type="minimize",
                verbose=verbose,
            )
            selections, self.status = lps()
            if self.status == "Optimal":
                break

        is_satisfied = self.status == "Optimal"
        if not is_satisfied:
            warnings.warn(
                "AutoQuantize FAILED to find a solution! The searched model might not meet all constraints. "
            )

        best_recipes = {}
        for name, selected_idx in zip(self.candidate_stats, selections, strict=True):
            best_recipes[name] = {
                "format": self.candidate_stats[name]["formats"][selected_idx],
                "costs": self.candidate_stats[name]["costs"][selected_idx],
                "scores": self.candidate_stats[name]["scores"][selected_idx],
            }

        return best_recipes, is_satisfied

    @abstractmethod
    def run_search_with_stats(self, max_weight_size, verbose=False):
        """Run the search with stats to get the best recipe and whether the constraints are satisfied."""

    def run_search(self):
        """Search for the best per-layer quantization configuration and return the best model and configuration."""
        verbose = self.config["verbose"]
        if self.format_shard is not None:
            if verbose:
                print_rank_0(
                    f"AutoQuantize: format shard {self.format_shard} scored; merge the shard "
                    "checkpoints with merge_auto_quantize_checkpoints() to solve."
                )
            return
        assert "effective_bits" in self.constraints and (
            set(self.constraints) <= AUTO_QUANTIZE_CONSTRAINT_KEYS
        ), (
            "`constraints` must contain 'effective_bits' and may contain 'cost_model' and 'cost'. "
            f"Got {self.constraints.keys()}."
        )

        compression = self._get_formatted_weight_compression_constraint()
        assert self.candidate_stats, (
            "candidate_stats must be populated by before_search() before run_search()"
        )
        total_weight_size = self._get_total_weight_size_from_candidate_stats(self.candidate_stats)
        self.cost_denominator = total_weight_size
        max_weight_size = total_weight_size * compression
        if verbose:
            print_rank_0(
                "AutoQuantize cost model: "
                f"{self.config['cost_model']}"
                + (
                    f" (active_moe_expert_ratio={self.config['active_moe_expert_ratio']})"
                    if self.config["cost_model"] == COST_MODEL_ACTIVE_MOE
                    else ""
                )
            )

        # Run the search with stats to get the best recipe and whether the constraints are
        # satisfied. Every rank solves on its own, e.g. in the LP solver's subprocess: one failing
        # alone would leave the others in the picks' sync below.
        with fail_together("AutoQuantize solve"):
            best_recipe_info, is_satisfied = self.run_search_with_stats(max_weight_size, verbose)
        self.best["is_satisfied"] = is_satisfied

        best_recipe = {}
        best_constraints, best_scores = 0, 0
        for name, best_hparam_recipe_info in best_recipe_info.items():
            # Solvers could give different solutions for the same layer across DP/TP/EP groups even though
            # the scores and costs are the same. Lets make sure the same recipe is selected across DP/TP/EP
            _ps = self.model.get_submodule(name.split(".quant_recipe")[0]).parallel_state
            best_format = DistributedProcessGroup.get_dist_syncd_obj(
                best_hparam_recipe_info["format"],
                [
                    _ps.data_parallel_group,
                    _ps.tensor_parallel_group,
                    _ps.expert_model_parallel_group,
                ],
                lambda a: a[0],
            )

            best_recipe[name] = best_format
            get_hparam(self.model, name).active = best_format
            best_constraints += best_hparam_recipe_info["costs"]
            best_scores += best_hparam_recipe_info["scores"]

        if verbose:
            effective_bits_from_search = self._print_recipe_summary(
                best_recipe, best_constraints, total_weight_size
            )
        else:
            effective_bits_from_search = (best_constraints / total_weight_size) * 16

        self.best["recipe"] = best_recipe
        self.best["constraints"] = {"effective_bits": effective_bits_from_search}
        self.best["score"] = best_scores

        self._write_selected_codes_to_weights()
        QuantRecipe.fold_pqs_to_weights(self.model)


def _monotone_scores(raw_scores):
    """Scores never increasing with compression; formats left unscored (None) stay None."""
    scores, prev_score = [], float("inf")
    for score in raw_scores:
        if score is not None:
            score = min(score, prev_score)  # TODO: Should we get rid of this?
            prev_score = score
        scores.append(score)
    return scores


_SHARD_INVARIANT_STATE = (
    "method",
    "scoring_config",
    "cost_model",
    "cost",
    "active_moe_expert_ratio",
    "quantization_formats_signature",
    "fixed_quantization_config_signature",
    "module_search_space_signature",
    "resolved_search_setup_signature",
    "num_calib_steps",
    "num_score_steps",
    # Each rank's shards hold that rank's calibration, e.g. its own experts': merged per rank.
    "checkpoint_rank",
    "checkpoint_world_size",
    "distribution_plan",
    "parallel_layout",
)


def _saved_signature(fmt, hparam) -> str:
    """A saved candidate format's config identity; a format saved as its label is looked up by it."""
    signature = getattr(fmt, "checkpoint_signature", None)
    if signature is not None:
        return signature
    for recipe in hparam.solver_choices:
        if str(recipe) == str(fmt):
            return recipe.checkpoint_signature
    raise ValueError(f"Saved candidate format {fmt} is not searched; start a new checkpoint.")


def _warn_on_unsized_costs(search_state: dict) -> None:
    """Warn when a search state predates recorded weight sizes, whose costs may count experts short.

    Only a search on the model can recompute costs: resuming ``auto_quantize`` with the checkpoint
    solves with recomputed costs, and a new search records the sizes.
    """
    if any("weight_size" not in stats for stats in search_state["candidate_stats"].values()):
        warnings.warn(
            "This AutoQuantize search state was saved before weight sizes were recorded; its costs "
            "may count non-gated fused experts at half size. Resume auto_quantize on the model "
            "with this checkpoint to solve with recomputed costs, or rerun the search with a new "
            "checkpoint to re-solve it without the model.",
            stacklevel=3,
        )


_COST_KEYS = ("costs", "uncompressed_cost", "weight_size")


def merge_auto_quantize_shards(shard_states: Sequence[dict]) -> dict:
    """Combine the states of every format shard of one search into an unsharded search state."""
    ids = [tuple(state.get("format_shard") or ()) for state in shard_states]
    if sorted(ids) != [(index, len(ids)) for index in range(len(ids))]:
        raise ValueError(
            f"Merge needs one checkpoint per format shard (0..count-1, count), got {ids}."
        )
    shards = [state for _, state in sorted(zip(ids, shard_states), key=lambda pair: pair[0])]
    for key in ("num_calib_steps", "num_score_steps"):
        # Unrecorded counts would compare equal across shards whose scores scale differently.
        if any(state.get(key) is None for state in shards):
            raise ValueError(
                f"Every format shard must record {key}; rerun shards saved without it."
            )
    # Copy the containers the merge fills, not the calibrated tensors (GGML codes) they hold.
    merged = {
        **shards[0],
        "quantizer_states": dict(shards[0]["quantizer_states"]),
        "candidate_stats": copy.deepcopy(shards[0]["candidate_stats"]),
    }
    for state in shards[1:]:
        for key in _SHARD_INVARIANT_STATE:
            if state.get(key) != merged.get(key):
                raise ValueError(f"Format shards were run with different search setups ({key}).")
        if state["candidate_stats"].keys() != merged["candidate_stats"].keys():
            raise ValueError("Format shards were run with different quantization groups.")
        merged["quantizer_states"].update(state["quantizer_states"])
        for name, stats in state["candidate_stats"].items():
            target = merged["candidate_stats"][name]
            if [str(f) for f in stats["formats"]] != [str(f) for f in target["formats"]]:
                raise ValueError(f"Format shards list different formats for {name}.")
            if any(stats.get(key) != target.get(key) for key in _COST_KEYS):
                raise ValueError(f"Format shards hold different costs for {name}.")
            for i, score in enumerate(stats["raw_scores"]):
                current = target["raw_scores"][i]
                if score is None or current == score:
                    continue
                # Every shard scores fixed groups alike (0), and BF16 too unless a KL context has
                # shard 0 alone measure it; a sharded format is scored only once.
                if current is not None:
                    raise ValueError(f"Two format shards scored {target['formats'][i]} for {name}.")
                target["raw_scores"][i] = score
    for name, stats in merged["candidate_stats"].items():
        if any(score is None for score in stats["raw_scores"]):
            raise ValueError(f"No format shard scored every format of {name}.")
        stats["scores"] = _monotone_scores(stats["raw_scores"])
    # Every shard's run, in shard order: ranks resuming merged files compare it (resume_point), as
    # equal scores need not mean one run's calibrations. Shards written before runs were recorded
    # record none of their provenance, and neither does their merge.
    for index, state in enumerate(shards):
        if missing := _missing_provenance(state):
            raise ValueError(
                f"Format shard {index} records only part of its provenance, not "
                f"{', '.join(missing)}; rerun it."
            )
    runs = [state.get("search_id") for state in shards]
    merged["search_id"] = None if None in runs else ",".join(map(str, runs))
    merged["format_shard"] = None
    merged["best"] = {"recipe": {}, "constraints": {}, "score": float("inf"), "is_satisfied": False}
    return merged


def _get_auto_quantize_score(grad_output, output_diff):
    x = grad_output.float() * output_diff.float()
    return x.clamp(-1e10, 1e10).square().sum()


class _AutoQuantizeBackwardScoringSession(ABC):
    """Manage temporary model state used by activation-backward scoring."""

    def __init__(
        self,
        model: nn.Module,
        score_modules: Sequence[nn.Module],
        is_param_grad_enabled: Callable,
        verbose: bool = False,
    ) -> None:
        self.model = model
        self.score_modules = tuple(score_modules)
        self.is_param_grad_enabled = is_param_grad_enabled
        self.verbose = verbose
        self._stack = ExitStack()
        self._original_forwards: dict[nn.Module, Callable] = {}
        self._output_grad_hook_handles: set[Any] = set()
        self._grad_accumulators: list[Any] = []

    def __enter__(self):
        """Install scoring hooks and parameter settings."""
        try:
            hparams = list(
                dict.fromkeys(
                    hparam
                    for module in self.score_modules
                    for hparam in module._hparams_for_scoring
                )
            )
            for hparam in hparams:
                self._stack.callback(setattr, hparam, "active", hparam.active)

            def patched_forward(module, *args, **kwargs):
                return self.forward(module, *args, **kwargs)

            for module in self.score_modules:
                original_forward = module.forward
                self._original_forwards[module] = original_forward
                had_instance_forward = "forward" in module.__dict__
                instance_forward = module.__dict__.get("forward")
                module.forward = types.MethodType(patched_forward, module)
                if had_instance_forward:
                    self._stack.callback(setattr, module, "forward", instance_forward)
                else:
                    self._stack.callback(module.__dict__.pop, "forward", None)

            for name, param in self.model.named_parameters():
                requires_grad = param.requires_grad
                enable_grad = self.is_param_grad_enabled(name, self.model)
                param.requires_grad = enable_grad
                self._stack.callback(setattr, param, "requires_grad", requires_grad)
                if not enable_grad:
                    continue
                if self.verbose:
                    print_rank_0(f"AutoQuantize: Enabling gradient for param {name}.")
                accumulator, hook = create_param_grad_clear_hook(param)
                self._grad_accumulators.append(accumulator)
                self._stack.callback(hook.remove)
        except Exception:
            self._stack.close()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Restore all model state changed for scoring."""
        self._clear_output_grad_hooks()
        self._stack.close()
        self._original_forwards.clear()
        self._grad_accumulators.clear()

    def original_forward(self, module: nn.Module) -> Callable:
        """Return the forward method saved before scoring."""
        return self._original_forwards[module]

    def _clear_output_grad_hooks(self) -> None:
        """Remove output hooks whose backward pass has not run."""
        for handle in self._output_grad_hook_handles:
            handle.remove()
        self._output_grad_hook_handles.clear()

    def _register_output_grad_hook(self, output: torch.Tensor, hook: Callable) -> None:
        """Attach an invocation-specific output-gradient hook for this session."""

        def run_once(grad):
            try:
                return hook(grad)
            finally:
                handle.remove()
                self._output_grad_hook_handles.discard(handle)

        handle = output.register_hook(run_once)
        self._output_grad_hook_handles.add(handle)

    @abstractmethod
    def forward(self, module: nn.Module, *args, **kwargs):
        """Run a score module forward pass and collect method-specific state."""


class _AutoQuantizeCandidateReplayScoringSession(_AutoQuantizeBackwardScoringSession):
    """Share baseline execution, candidate replay, and score accumulation."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.no_quant = QuantRecipe(quant_cfg=None)

    def _run_unquantized(self, module: nn.Module, *args, **kwargs):
        """Run a score module with each configurable group unquantized."""
        for hparam in module._hparams_for_scoring:
            if hparam.is_configurable:
                hparam.active = self.no_quant
        output = self.original_forward(module)(*args, **kwargs)
        base = output[0] if isinstance(output, tuple) else output
        return output, base

    def _replay_candidates(self, module: nn.Module, base, candidate_recipes, *args, **kwargs):
        """Measure output differences for the requested candidates."""
        output_diffs = {}
        with torch.no_grad():
            for hparam in module._hparams_for_scoring:
                if not hparam.is_configurable:
                    continue
                recipe_diffs = {}
                for recipe in candidate_recipes(hparam):
                    if recipe == self.no_quant:
                        continue
                    hparam.active = recipe
                    try:
                        replay = self.original_forward(module)(*args, **kwargs)
                    finally:
                        hparam.active = self.no_quant
                    replay = replay[0] if isinstance(replay, tuple) else replay
                    recipe_diffs[recipe] = (replay - base).detach()
                if recipe_diffs:
                    output_diffs[hparam] = recipe_diffs
        return output_diffs

    # A rank's non-finite output gradients, raised on every rank by the next step's batch check
    # where the ranks step together (_batches), else once all have scored (__exit__).
    _nonfinite_gradients: str | None = None

    def raise_nonfinite(self) -> None:
        """Raise this rank's non-finite output gradients, if it met any."""
        if self._nonfinite_gradients:
            raise RuntimeError(self._nonfinite_gradients)

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Restore the model, then raise a rank's non-finite gradients on every rank."""
        super().__exit__(exc_type, exc_value, traceback)
        # Only once every rank scored: after a failure, peers may still be in the scoring.
        if exc_type is None:
            with fail_together("AutoQuantize finite gradients"):
                self.raise_nonfinite()

    def _accumulate_candidate_scores(self, module, output_diffs, grad_output) -> None:
        """Apply the method's score functional to replayed output differences."""
        if grad_output is None or self._nonfinite_gradients is not None:
            return
        if not torch.isfinite(grad_output).all():
            module_name = next(
                name for name, child in self.model.named_modules() if child is module
            )
            message = (
                f"AutoQuantize: Non-finite output gradients in module '{module_name or '<root>'}'. "
                "Cannot compute reliable sensitivity scores. Check the model, data, and loss. "
                "cuDNN SDPA backward on fully masked attention rows is one possible cause; "
                "try torch.backends.cuda.enable_cudnn_sdp(False) before rerunning auto_quantize."
            )
            # On several ranks, raised on every rank together (raise_nonfinite): raised here, in
            # this rank's backward, it would leave the others in their collectives.
            if is_distributed_run():
                self._nonfinite_gradients = message
                return
            raise RuntimeError(message)
        with torch.no_grad():
            for hparam, recipe_diffs in output_diffs.items():
                for recipe, output_diff in recipe_diffs.items():
                    contribution = self._score_contribution(grad_output, output_diff)
                    current = hparam._importance_dict[recipe][module]
                    hparam._importance_dict[recipe][module] = (
                        contribution if current is None else current + contribution
                    )

    def _register_candidate_score_hook(self, module, output, output_diffs) -> None:
        """Bind replayed candidate differences to one output invocation."""
        self._register_output_grad_hook(
            output,
            lambda grad_output: self._accumulate_candidate_scores(
                module, output_diffs, grad_output
            ),
        )

    @abstractmethod
    def _score_contribution(self, grad_output, output_diff):
        """Return this method's score contribution for one replayed candidate."""


class _AutoQuantizeGradientScoringSession(_AutoQuantizeCandidateReplayScoringSession):
    """Collect gradient-based scores while candidate recipes are replayed."""

    def forward(self, module: nn.Module, *args, **kwargs):
        """Run the reference forward and cache each recipe's output perturbation."""
        output, base = self._run_unquantized(module, *args, **kwargs)

        # Checkpointed modules recompute with gradients enabled during backward.
        if not torch.is_grad_enabled() or not base.requires_grad:
            return output

        output_diffs = self._replay_candidates(
            module, base, lambda hparam: hparam.scored_choices, *args, **kwargs
        )
        self._register_candidate_score_hook(module, base, output_diffs)
        return output

    def _score_contribution(self, grad_output, output_diff):
        return _get_auto_quantize_score(grad_output, output_diff)


class _AutoQuantizeBackwardScoringSearcher(_AutoQuantizeBaseSearcher):
    """Share orchestration used by activation-backward scoring methods."""

    score_module_rules = [
        # Score MoE projections together at their enclosing MLP or mixer output.
        r"^(.*?\.mlp)\.experts\.\d+\.(gate_proj|up_proj|down_proj)$",
        r"^(.*?\.mixer)\.experts\.\d+\.(up_proj|down_proj)$",
        r"^(.*?)\.(\d+\.(w1|w2|w3))$",
    ]

    _custom_support: list[tuple[Callable, Callable, Callable]] = []

    @classmethod
    def register_custom_support(
        cls,
        is_supported_checker: Callable,
        grad_ckpt_context: Callable,
        is_param_grad_enabled: Callable,
    ) -> None:
        """Register optional hooks for memory-efficient backward scoring.

        `is_supported_checker` selects models that use these hooks.
        `grad_ckpt_context` enables their gradient-checkpointing context, and
        `is_param_grad_enabled` selects the minimum parameters needed to propagate
        activation gradients.
        """
        cls._custom_support.append((is_supported_checker, grad_ckpt_context, is_param_grad_enabled))

    def _configurable_score_modules(self) -> list[nn.Module]:
        return [
            module
            for module in self.model.modules()
            if hasattr(module, "_hparams_for_scoring")
            and any(hparam.is_configurable for hparam in module._hparams_for_scoring)
        ]

    @abstractmethod
    def _estimate_auto_quantize_scores(self, is_param_grad_enabled: Callable) -> None:
        """Estimate scores while activation gradients are enabled."""

    def estimate_sensitivity_scores(self) -> None:
        """Run backward scoring with the first matching model-specific support hook."""
        self.model.eval()

        def default_is_param_grad_enabled(_name, _model):
            return True

        grad_checkpointing_context = None
        is_param_grad_enabled = default_is_param_grad_enabled
        for is_supported, context_candidate, grad_candidate in self._custom_support:
            if is_supported(self.model):
                grad_checkpointing_context = context_candidate
                is_param_grad_enabled = grad_candidate
                break

        context = (
            grad_checkpointing_context(self.model)
            if grad_checkpointing_context is not None
            else nullcontext()
        )
        with context:
            self._estimate_auto_quantize_scores(is_param_grad_enabled)


class AutoQuantizeGradientSearcher(_AutoQuantizeBackwardScoringSearcher):
    """A searcher for AutoQuantize algorithm that uses gradient based score estimation.

    In AutoQuantize, we search for the best per-layer quantization configuration that minimizes the sum of per-layer
    scores while meeting the specified constraint. AutoQuantize uses Linear Programming Solver to find the
    optimal quantization configuration.

    The auto_quantize score for a layer quantization configuration is an approximation of model loss change due
    to quantizing the particular layer with the particular configuration.
    The approximation is based on taylor expansion of the loss function wrt to the quantized output of the layer and
    substitution of Fisher information for Hessian.
    This approximation is mathematically correct for models where the loss
    is a log likelihood loss such as BERT, GPT, etc. However, the auto_quantize score can still be used as a proxy
    for other models such as ResNet.

    **Quant Modules:**

    This searcher operates on quantizable modules (quant modules), which are typically Linear or Conv layers
    that support quantization. Optionally, grouping rules can be applied to ensure certain layers share the same
    quantization format (e.g., Q, K, V projections in the same attention layer). For details on quant_grouping_rules
    and customization, see the :meth:`auto_quantize <modelopt.torch.quantization.model_quant.auto_quantize>`
    API documentation.

    **Score Modules:**

    By default, for each quant module, its sensitivity score is estimated using that module's output perturbation.
    However, the sensitivity can also be estimated by looking at perturbation at a separate point in the neural
    network (score module). This is helpful in some cases such as MoEs for speed and lower memory consumption.
    Since all experts are already restricted to the same quant format by quant grouping rules, their sensitivity
    can be estimated together at a single point (e.g., the MLP output level).
    """

    method_name = "gradient"

    @property
    def default_search_config(self):
        """Get the default config for the searcher."""
        config = super().default_search_config
        config.update(
            {
                "forward_step": None,
                "loss_func": None,
                "forward_backward_step": None,
            }
        )
        return config

    def sanitize_search_config(self, config: SearchConfig | None) -> SearchConfig:
        """Sanitize the search config dict."""
        config = config or {}
        if "score_func" in config:
            if config["score_func"] is not None:
                warnings.warn("`score_func` is ignored for gradient based `auto_quantize`.")
            config.pop("score_func")
        config = super().sanitize_search_config(config)
        if config["forward_backward_step"] is None:
            assert config["loss_func"] is not None, (
                "`loss_func` or `forward_backward_step` must be provided for `auto_quantize`."
            )
            config["forward_backward_step"] = self._get_default_forward_backward_step()

        return config

    def _get_default_forward_backward_step(self):
        def forward_backward_step(model, data):
            output = self.config["forward_step"](model, data)
            loss = self.config["loss_func"](output, data)
            try:
                loss.backward()
            except RuntimeError as e:
                raise RuntimeError(
                    "AutoQuantize: Error while calling `backward()` on the loss returned by `loss_func`. "
                    "Please fix this!"
                    f"error: {e}"
                ) from e

        return forward_backward_step

    @torch.enable_grad()
    def _estimate_auto_quantize_scores(self, is_param_grad_enabled):
        score_modules = self._configurable_score_modules()
        with _AutoQuantizeGradientScoringSession(
            self.model,
            score_modules,
            is_param_grad_enabled,
            verbose=self.config.get("verbose", False),
        ) as scoring_session:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                report_memory("AutoQuantize: starting score estimation, ")

            def score_step(model, data):
                try:
                    return self.config["forward_backward_step"](model, data)
                finally:
                    scoring_session._clear_output_grad_hooks()

            self._run_func(
                score_step,
                num_iters=self.config["num_score_steps"],
                desc="Estimating auto_quantize scores",
                check_step=scoring_session.raise_nonfinite,
            )

            if torch.cuda.is_available():
                report_memory("AutoQuantize: After score estimation")

        gc.collect()

    def run_search_with_stats(self, max_weight_size, verbose=False):
        """Linear Programming Solve for gradient based auto_quantize.

        AutoQuantize uses Linear Programming Solver to find the optimal quantization configuration which
        minimizes the sum of per-layer auto_quantize scores while meeting the specified constraint.
        """
        return self._run_linear_program_search(max_weight_size, verbose)


@torch.compile(dynamic=True)
def _get_log_softmax_dist(logits: torch.Tensor, tp_group) -> torch.Tensor:
    # In fp32 like the unsharded path: a KL context adds one large base to every score, and a bf16
    # KL would round away the candidates' differences.
    max_logits = torch.amax(logits, dim=-1, keepdim=True)
    torch.distributed.all_reduce(max_logits, op=torch.distributed.ReduceOp.MAX, group=tp_group)
    logits = logits.float() - max_logits
    sum_exp_logits = torch.exp(torch.logsumexp(logits, dim=-1, keepdim=True))
    torch.distributed.all_reduce(sum_exp_logits, op=torch.distributed.ReduceOp.SUM, group=tp_group)
    return logits - torch.log(sum_exp_logits)


def _get_log_prob(logits: torch.Tensor, lm_head: nn.Module = None) -> torch.Tensor:
    parallel_state: ParallelState | None = (
        getattr(lm_head, "parallel_state", None) if lm_head is not None else None
    )
    if parallel_state is not None and parallel_state.tensor_parallel_group.is_initialized():
        return _get_log_softmax_dist(logits, parallel_state.tensor_parallel_group.group)
    return torch.log_softmax(logits.float(), dim=-1)


def _get_kl_div_loss(
    log_prob_unquant: torch.Tensor, logits_quant: torch.Tensor, lm_head: nn.Module = None
) -> torch.Tensor:
    log_prob_quant = _get_log_prob(logits_quant, lm_head=lm_head)
    return F.kl_div(log_prob_quant, log_prob_unquant, reduction="sum", log_target=True)


def _mean_over_sequences(model: nn.Module, num_sequences: int) -> None:
    """Turn the per-sequence KL sums the groups' scores hold into means over the sequences."""
    if num_sequences == 0:
        raise ValueError("The AutoQuantize scoring batches had no scored positions.")
    for _, hparam in named_hparams(model, configurable=True, unique=True):
        if isinstance(hparam, QuantRecipeHparam):
            for scores in hparam._importance_dict.values():
                for module, score in scores.items():
                    if score is not None:
                        scores[module] = score / num_sequences


def _get_lm_head(model: nn.Module) -> nn.Module:
    # HF models do allgather of logits to at lm_head
    # Hence lm_head outputs are not TP sharded - so we dont need to return the lm_head for TP KLDiv
    # Loss
    for name, module in model.named_modules():
        if name.endswith("output_layer"):  # Megatron models
            return module
    return None


class AutoQuantizeKLDivSearcher(_AutoQuantizeBaseSearcher):
    """A searcher for AutoQuantize algorithm that uses KL-Divergence loss based score estimation."""

    method_name = "kl_div"
    method_config_keys = frozenset({"context_quant_level", "kl_measure", "top_k"})
    scoring_config_keys = frozenset({"context_quant_level", "kl_measure", "top_k"})

    @property
    def default_search_config(self):
        """Get the default config for the searcher.

        ``context_quant_level``: the format the other searched groups take while one group's
        candidates are scored (the scoring context). ``None`` (default) leaves them unquantized.
        ``"lowest"`` quantizes each to its lowest-bit quantized candidate, and an int ``k`` to the
        ``k``-th from the lowest, counting from 0 (so ``0`` is ``"lowest"``) and capped at its
        highest. A score is then the KL at that operating point and also counts how a group's
        error compounds with the others'; every candidate, BF16 included, is measured.
        ``"lowest"`` is a good default; in our sub-4-bit tests a context nearer the budget
        measured the same.

        ``kl_measure``: ``"conditional_top_k"`` (default) scores the KL over the search baseline's
        ``top_k`` (default 2048) tokens at each scored position, averaged within each sequence and
        then across sequences; ``"full_vocab_sum"`` sums the full-vocabulary KL over every
        position. ``score_data_loader`` (optional) holds the scoring batches, each marking its
        scored positions in a boolean ``"score_mask"``; without it, the leading ``data_loader``
        batches score every non-padding position.
        """
        config = super().default_search_config
        config.update(
            {
                "forward_step": None,
                "context_quant_level": None,
                **kl_search_config(),
            }
        )
        return config

    def sanitize_search_config(self, config: SearchConfig | None) -> SearchConfig:
        """Sanitize the search config dict."""
        config = config or {}
        for ignored_key in ["score_func", "loss_func", "forward_backward_step"]:
            if ignored_key in config:
                if config[ignored_key] is not None:
                    warnings.warn(
                        f"`{ignored_key}` is ignored for KL-Divergence loss based `auto_quantize`."
                    )
                config.pop(ignored_key)
        config = super().sanitize_search_config(config)
        assert config["forward_step"] is not None, (
            "`forward_step` must be provided for KL-Divergence loss based `auto_quantize`. "
            "`forward_step(model, data)` should return model logits."
        )
        level = config["context_quant_level"]
        if not (level in (None, "lowest") or (type(level) is int and level >= 0)):
            raise ValueError(
                f"kl_div context_quant_level must be None, 'lowest' or an int >= 0, got {level!r}."
            )
        validate_kl_options(config, "kl_div")
        return config

    def scoring_config_from(self, options: dict | None) -> dict:
        """``0`` scores as ``"lowest"``; record one spelling so each reuses the other's scores."""
        config = super().scoring_config_from(options)
        if type(config["context_quant_level"]) is int and config["context_quant_level"] == 0:
            config["context_quant_level"] = "lowest"
        return {**config, **kl_scoring_config(options or {})}

    @property
    def default_state_dict(self) -> SearchStateDict:
        """Also record the KL measure the scores were taken with, which a fallback can change."""
        return {**super().default_state_dict, "scored_kl_measure": None}

    def _context_recipe(self, hparam):
        """The recipe ``hparam`` holds while other groups are scored; no-quant without a context."""
        level = self.config["context_quant_level"]
        if level is None:
            return QuantRecipe(quant_cfg=None)
        # choices are sorted by compression, so they run from lowest bits up to no-quant.
        quantized = [recipe for recipe in hparam.choices if not recipe.is_no_quant]
        return quantized[min(0 if level == "lowest" else level, len(quantized) - 1)]

    def _shared_calibration_recipes(self, quant_recipe_hparams) -> set:
        if self.config["context_quant_level"] is None:
            return set()
        return {self._context_recipe(h) for h in quant_recipe_hparams if h.is_configurable}

    def _scores_recipe(self, hparam, recipe) -> bool:
        if recipe.is_no_quant and self.config["context_quant_level"] is not None:
            # BF16 is measured in the quantized context; one shard measures it for the merge.
            return self.format_shard is None or self.format_shard[0] == 0
        return super()._scores_recipe(hparam, recipe)

    @torch.inference_mode()
    def estimate_sensitivity_scores(self):
        """Estimate the sensitivity scores for the model.

        Higher score means more sensitive to quantization.
        """
        no_quant = QuantRecipe(quant_cfg=None)
        context = self.config["context_quant_level"]

        context_recipe = self._context_recipe

        def set_to(recipe_of):
            for name, hparam in named_hparams(self.model, unique=True):
                if not isinstance(hparam, QuantRecipeHparam):
                    continue
                if hparam.is_configurable:
                    hparam.active = recipe_of(hparam)

        def set_to_unquantized():
            set_to(lambda hparam: no_quant)

        self.model.eval()
        forward_step = self.config["forward_step"]
        top_k, score_data_loader = scoring_setup(
            self.config,
            "kl_div",
            multi_process=is_distributed_run(),
            format_shard=self.config["format_shard"],
        )
        self.scored_kl_measure = "full_vocab_sum" if top_k is None else "conditional_top_k"
        num_sequences = 0
        num_iters = self.config["num_score_steps"]
        for data in tqdm(
            self._batches(num_iters, data_loader=score_data_loader),
            desc="Estimating KLDivergence loss",
            total=num_iters,
        ):
            set_to_unquantized()
            if top_k is None:
                log_prob_unquant = _get_log_prob(
                    forward_step(self.model, data), lm_head=_get_lm_head(self.model)
                )

                def kl_to_unquantized():
                    logits_quant = forward_step(self.model, data)
                    lm_head = _get_lm_head(self.model)
                    return _get_kl_div_loss(log_prob_unquant, logits_quant, lm_head)

            else:
                data, score_mask = split_score_mask(data)
                reference = TopKReference(forward_step(self.model, data), data, score_mask, top_k)
                num_sequences += reference.num_sequences

                def kl_to_unquantized():
                    return reference.kl(forward_step(self.model, data))

            set_to(context_recipe)
            hparams = [
                hparam
                for _, hparam in named_hparams(self.model, configurable=True)
                if isinstance(hparam, QuantRecipeHparam)
            ]
            # A group at its own context recipe leaves the model in the context, so one forward
            # scores that recipe for every group.
            context_score = None
            if context is not None and any(
                self._scores_recipe(hparam, context_recipe(hparam)) for hparam in hparams
            ):
                context_score = kl_to_unquantized()

            for hparam in tqdm(hparams, desc="Evaluating hparams"):
                for recipe in hparam.solver_choices:
                    if recipe == no_quant and context is None:
                        continue  # scores 0 by construction
                    if not self._scores_recipe(hparam, recipe):
                        continue
                    if context_score is not None and recipe == context_recipe(hparam):
                        score = context_score
                    else:
                        hparam.active = recipe
                        score = kl_to_unquantized()
                    scores = hparam._importance_dict[recipe]
                    previous = scores[hparam.score_modules[0]]
                    scores[hparam.score_modules[0]] = (
                        score if previous is None else previous + score
                    )
                hparam.active = context_recipe(hparam)
            set_to_unquantized()

        if top_k is not None:
            _mean_over_sequences(self.model, num_sequences)

    def run_search_with_stats(self, max_weight_size, verbose=False):
        """Run threshold-based binary search for KLDivergence loss based auto_quantize.

        We use binary search to minimize the max(per-layer score) while meeting the constraint.
        A scoring context adds the same base damage to every candidate of every group, so a
        threshold on raw scores is meaningless; those scores are ranked by their sum instead.
        """
        if self.config["context_quant_level"] is not None:
            return self._run_linear_program_search(max_weight_size, verbose)
        # Collect all sensitivity scores to determine initial threshold bounds
        all_scores = [
            score for name in self.candidate_stats for score in self.candidate_stats[name]["scores"]
        ]

        if not all_scores:
            warnings.warn("No scores available for threshold-based search!")
            is_satisfied = False
            return {}, is_satisfied

        # Initialize binary search bounds
        min_score = min(all_scores)
        max_score = max(all_scores)
        threshold = (min_score + max_score) / 2.0
        lower_bound = min_score
        upper_bound = max_score

        # Run for fixed number of iterations
        max_iterations = 100

        if verbose:
            print_rank_0("AutoQuantize: Starting threshold-based binary search")
            print_rank_0(f"  Score range: [{min_score:.6e}, {max_score:.6e}]")
            print_rank_0(f"  Target weight size: {max_weight_size:.2f}")

        for iteration in range(max_iterations):
            # Select recipes based on current threshold
            best_recipes = {}
            total_weight_size = 0.0

            for name in self.candidate_stats:
                formats = self.candidate_stats[name]["formats"]
                scores = self.candidate_stats[name]["scores"]
                costs = self.candidate_stats[name]["costs"]

                selected_idx = 0
                for idx in range(len(formats)):
                    if scores[idx] <= threshold:
                        selected_idx = idx
                        break

                best_recipes[name] = {
                    "format": formats[selected_idx],
                    "costs": costs[selected_idx],
                    "scores": scores[selected_idx],
                }
                total_weight_size += costs[selected_idx]

            # Check if we meet the constraint
            meets_constraint = total_weight_size <= max_weight_size

            if verbose:
                print_rank_0(
                    f"  Iteration {iteration + 1}: threshold={threshold:.6e}, "
                    f"weight_size={total_weight_size:.2f}, "
                    f"meets_constraint={meets_constraint}"
                )

            # Update binary search bounds
            if meets_constraint:
                upper_bound = threshold  # Threshold was too aggressive, relax it
            else:
                lower_bound = threshold  # Threshold was too lax, tighten it

            # Update threshold for next iteration
            threshold = (lower_bound + upper_bound) / 2.0

        # Final check if constraint is satisfied
        is_satisfied = total_weight_size <= max_weight_size

        if verbose:
            print_rank_0(
                f"AutoQuantize: Search complete. "
                f"Final weight size: {total_weight_size:.2f} "
                f"(target: {max_weight_size:.2f}), "
                f"constraint satisfied: {is_satisfied}"
            )

        return best_recipes, is_satisfied


# Backward compatibility alias (defaults to gradient-based searcher)
AutoQuantizeSearcher = AutoQuantizeGradientSearcher

# Registry of AutoQuantize scoring methods. Optional methods register on import.
AUTO_QUANTIZE_SEARCHERS: dict[str, type[_AutoQuantizeBaseSearcher]] = {
    AutoQuantizeGradientSearcher.method_name: AutoQuantizeGradientSearcher,
    AutoQuantizeKLDivSearcher.method_name: AutoQuantizeKLDivSearcher,
}


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _get_replay_quantizer_attrs(candidate_stat: dict, module_name: str) -> tuple[str, ...]:
    """Return quantizer attrs that a generated config should target for a searched module."""
    quantizer_attrs = candidate_stat.get("quantizer_attrs")
    if isinstance(quantizer_attrs, dict):
        attrs = quantizer_attrs.get(module_name)
        if attrs:
            return tuple(attrs)

    # Backward-compatible fallback for search checkpoints saved before
    # ``quantizer_attrs`` was persisted. Structural HF fused experts are searched
    # as modules named ``...mlp.experts`` and expose gate/up + down quantizers.
    if module_name.endswith((".mlp.experts", ".mixer.experts")):
        return _FUSED_EXPERTS_REPLAY_QUANTIZER_ATTRS
    return _STD_QUANTIZER_ATTRS


def get_auto_quantize_config(search_state, constraints=None, verbose=False, algorithm=None):
    """Build a flat quant config dict from auto_quantize search_state.

    Re-solves for ``constraints`` if provided, otherwise uses the best recipe from the search.

    Args:
        search_state: The state dict returned by :func:`auto_quantize`.
        constraints: Optional dict with ``effective_bits`` key to re-solve for a new target.
        verbose: If True, prints the per-layer recipe assignments.
        algorithm: Calibration algorithm of the returned config; ``"max"`` (with a warning) if None.

    Returns:
        A config dict suitable for :func:`quantize`.
    """
    if constraints is not None:
        best_recipe = _resolve_best_recipe(search_state, constraints, verbose=verbose)
    else:
        best_recipe = search_state["best"]["recipe"]

    def _cfg_to_dict(v):
        if isinstance(v, mtq_config.QuantizerAttributeConfig):
            return {
                "num_bits": v.num_bits,
                **v.model_dump(exclude_defaults=True),
            }
        if isinstance(v, list):
            return [_cfg_to_dict(c) for c in v]
        return v

    fixed_quantization_config = search_state.get("fixed_quantization_config")
    quant_cfg: list[dict] = (
        copy.deepcopy(fixed_quantization_config["quant_cfg"])
        if fixed_quantization_config is not None
        else [{"quantizer_name": "*", "enable": False}]
    )
    quant_cfg.extend(
        {"quantizer_name": pattern, "enable": False}
        for pattern in _as_list(search_state.get("disabled_layers"))
    )
    per_module_entries: list[dict] = []
    _per_module_attrs = (
        *_STD_QUANTIZER_ATTRS,
        *_FUSED_EXPERTS_REPLAY_QUANTIZER_ATTRS,
        *_NON_GATED_FUSED_EXPERTS_REPLAY_QUANTIZER_ATTRS,
    )
    # Track global (non per-module) recipe entries.  Last recipe wins for each pattern.
    global_entries: dict[str, dict] = {}

    for hparam_name, recipe in best_recipe.items():
        candidate_stat = search_state["candidate_stats"][hparam_name]
        if candidate_stat.get("is_fixed", False):
            continue
        if recipe == QuantRecipe(quant_cfg=None):
            continue
        module_names = candidate_stat["module_names"]
        for module_name in module_names:
            for quantizer_attr in _get_replay_quantizer_attrs(candidate_stat, module_name):
                matched_cfg, matched_enable = _match_quantizer_cfg(
                    recipe.config.quant_cfg, quantizer_attr
                )
                if matched_enable is not None:
                    entry: dict[str, Any] = {
                        "quantizer_name": f"{module_name}.{quantizer_attr}",
                        "enable": matched_enable,
                    }
                    if matched_cfg is not None:
                        entry["cfg"] = _cfg_to_dict(matched_cfg)
                    per_module_entries.append(entry)

        # Collect non-per-module entries (e.g. *[kv]_bmm_quantizer) from winning recipes.
        for recipe_entry in recipe.config.quant_cfg:
            pattern = recipe_entry["quantizer_name"]
            if pattern == "*" or any(
                fnmatch.fnmatch(attr, pattern) or pattern.endswith(attr)
                for attr in _per_module_attrs
            ):
                continue
            cfg = recipe_entry.get("cfg")
            enable = recipe_entry.get("enable", True)
            ge: dict[str, Any] = {"quantizer_name": pattern, "enable": enable}
            if cfg is not None:
                ge["cfg"] = _cfg_to_dict(cfg)
            global_entries[pattern] = ge

    # Keep path-scoped recipe entries before explicit module entries so selected
    # modules override default disables such as ``*lm_head*``.
    quant_cfg.extend(global_entries.values())
    quant_cfg.extend(per_module_entries)
    if algorithm is None:
        warnings.warn(
            "get_auto_quantize_config: returned config uses algorithm='max'. "
            "Per-recipe calibration algorithms (e.g. smoothquant, awq) are not preserved. "
            "Pass `algorithm` if a different calibration algorithm is needed (e.g. 'gptq')."
        )
        algorithm = "max"
    return {"quant_cfg": quant_cfg, "algorithm": algorithm}


def _resolve_best_recipe(search_state, constraints, verbose=False):
    effective_bits = constraints["effective_bits"]
    compression = effective_bits / 16.0
    _warn_on_unsized_costs(search_state)
    candidate_stats = search_state["candidate_stats"]
    total_weight_size = search_state.get("cost_denominator") or sum(
        s.get("uncompressed_cost", max(s["costs"])) for s in candidate_stats.values()
    )
    max_weight_size = total_weight_size * compression
    method = search_state["method"]

    if method not in AUTO_QUANTIZE_SEARCHERS:
        raise ValueError(
            f"Unknown autoquant search method: {method!r}. "
            f"Expected one of {sorted(AUTO_QUANTIZE_SEARCHERS)}."
        )
    searcher = AUTO_QUANTIZE_SEARCHERS[method]()
    if unknown := searcher.unknown_scoring_options(search_state):
        raise ValueError(f"Search state scoring options {unknown} are not known to {method!r}.")
    searcher.candidate_stats = candidate_stats
    searcher.cost_model = search_state.get("cost_model", COST_MODEL_WEIGHT)
    searcher.cost = search_state.get("cost", {})
    searcher.active_moe_expert_ratio = search_state.get("active_moe_expert_ratio")
    if (
        searcher.cost_model == COST_MODEL_ACTIVE_MOE
        and not searcher.cost
        and searcher.active_moe_expert_ratio is not None
    ):
        searcher.cost = {ACTIVE_MOE_EXPERT_RATIO_KEY: searcher.active_moe_expert_ratio}
    searcher.config = {
        **searcher.default_search_config,
        "cost_model": searcher.cost_model,
        "cost": searcher.cost,
        "active_moe_expert_ratio": searcher.active_moe_expert_ratio,
        **search_state.get("scoring_config", {}),
    }
    for key in searcher.default_state_dict:
        if key in search_state and not hasattr(searcher, key):
            setattr(searcher, key, search_state[key])
    best_recipe_info, _ = searcher.run_search_with_stats(max_weight_size, verbose=verbose)
    best_recipe = {name: info["format"] for name, info in best_recipe_info.items()}
    if verbose:
        total_cost = sum(info["costs"] for info in best_recipe_info.values())
        _AutoQuantizeBaseSearcher._print_recipe_summary(
            best_recipe, total_cost, total_weight_size, prefix="get_auto_quantize_config"
        )

    return best_recipe


def _match_quantizer_cfg(quant_cfg, quantizer_attr):
    # Last-match-wins to mirror set_quantizer_by_cfg behavior.
    # Patterns may be path-scoped (e.g. "*mlp*weight_quantizer") while quantizer_attr
    # is a bare name like "weight_quantizer".  We match if the bare name matches directly
    # OR if the pattern ends with the bare quantizer_attr (path-scoped match).
    matched = None
    matched_enable = None
    for entry in quant_cfg:
        parent_class = entry.get("parent_class") if hasattr(entry, "get") else entry.parent_class
        if parent_class is not None:
            continue
        pattern = entry["quantizer_name"]
        cfg = entry.get("cfg")
        enable = entry.get("enable", True)
        # Direct match: the bare quantizer_attr matches the whole pattern (e.g. "*weight_quantizer")
        if fnmatch.fnmatch(quantizer_attr, pattern) or pattern.endswith(quantizer_attr):
            matched = cfg
            matched_enable = enable

    return matched, matched_enable


# Late import avoids a circular dependency: the Aumann-Shapley searcher builds on the
# AutoQuantize classes above and registers itself in AUTO_QUANTIZE_SEARCHERS on import.
from . import _auto_quantize_shapley as _auto_quantize_shapley  # noqa: E402
