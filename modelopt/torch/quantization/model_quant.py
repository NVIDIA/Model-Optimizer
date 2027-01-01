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

"""User-facing quantization API."""

import copy
import fnmatch
import hashlib
import inspect
import os
import sys
import warnings
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from typing import Any, cast

import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Shard

import modelopt.torch.quantization as mtq
import modelopt.torch.utils.distributed as dist
from modelopt import env
from modelopt.torch.opt import apply_mode
from modelopt.torch.opt.searcher import ConstraintsDict, ForwardLoop
from modelopt.torch.opt.utils import forward_with_reshard
from modelopt.torch.quantization.config import QuantizeConfig
from modelopt.torch.quantization.conversion import (
    preserve_quantizer_attributes_context,
    set_quantizer_attributes_partial,
    set_quantizer_by_cfg,
)
from modelopt.torch.utils import atomic_print, restore_training_modes, safe_load, safe_save
from modelopt.torch.utils.moe import expert_parallel_mesh

from . import model_calib
from ._auto_quantize_cost import COST_MODEL_KV_CACHE
from .algorithms import (
    AUTO_QUANTIZE_SEARCHERS,
    QuantRecipe,
    _algorithm_methods,
    _configures_static_bias,
    _group_name,
    _parallel_groups,
    _plan_signature,
    _quantizes_weight,
    _refuse_layerwise_dirs,
    _rewrites_weights,
    _shaped_by_routed_tokens,
    merge_auto_quantize_shards,
)
from .algorithms import get_auto_quantize_config as _get_auto_quantize_config
from .config import AWQClipCalibConfig, AWQLiteCalibConfig, QuantizeAlgoCfgType
from .kv_cache_auto_quant import (
    _KV_QUANTIZER_ATTRS,
    AutoQuantizeKVSearcher,
    _has_tensor_parallel_dtensors,
    _validate_parallel_state,
    get_kv_cache_auto_quantize_config,
)
from .kv_cache_auto_quant import _validate_search_inputs as _validate_kv_cache_search_inputs
from .lora import has_quant_lora
from .mode import (
    CalibrateModeRegistry,
    QuantizeModeRegistry,
    _iter_calibration_configs,
    _rank_local_calibrations,
    get_modelike_from_algo_cfg,
)
from .nn import AnyQuantizer, QuantModule, QuantModuleRegistry, SequentialQuantizer, TensorQuantizer
from .qtensor import QTensorWrapper
from .utils import is_quantized, weight_attr_names
from .utils.core_utils import (
    _expert_module_names,
    _get_fsdp2_mesh,
    _group_ranks,
    _routed_expert_dtensors,
)
from .utils.moe_router import _router_weighting, _validate_router_weighting
from .utils.weight_cache import _suspend_weight_cache

__all__ = [
    "auto_quantize",
    "calibrate",
    "compute_quantization_mse",
    "disable_quantizer",
    "enable_quantizer",
    "fold_weight",
    "get_auto_quantize_config",
    "initialize_qdq_weights",
    "merge_auto_quantize_checkpoints",
    "postprocess_amax",
    "print_quant_summary",
    "quantize",
    "temporarily_fold_weights",
]


# A rank's expert-parallel mesh: its ranks, its communicator's name, a digest of the order the model
# walks its modules in, each routed-expert weight's communicator, by name, each process group the
# modules sync their scales over, by its communicator's name: its ranks and a digest of its modules,
# and how many experts each routed experts module counts on the rank, by name.
_ExpertMesh = tuple[
    list[int], str, str, dict[str, str], dict[str, tuple[list[int], str]], dict[str, int]
]


def _expert_parallel_mesh_of(model: nn.Module, ep_mesh) -> _ExpertMesh:
    """The mesh's ranks and communicator, the model's module order, and its experts' weights'.

    The all-to-all forwards re-planted over ``ep_mesh`` pair this rank's experts with its ranks, in
    its order: a mesh over other ranks or in another order than the routed experts' expert-parallel
    group would pair them with other ranks' experts, so it is refused. Every module of the
    expert-parallel load carries a parallel state that calibration syncs its scales over, walking
    the modules in the model's order, dense and routed experts alike, and checking the experts over
    each one's sharded weight's communicator, which DTensor can take from another mesh of the same
    ranks, such as a former load's in this process: the ranks compare the order with every rank's,
    and each weight's communicator with their row's, not with the mesh's. Each experts module's
    projections must hold as many experts on this rank as it counts, which its quantizers index by.
    """
    ranks = ep_mesh.mesh.flatten().tolist()
    names = _expert_module_names(model)
    modules = [name for name, _ in model.named_modules()]
    order = hashlib.sha256("\n".join(modules).encode()).hexdigest()
    usage: dict[str, tuple[list[int], list[str]]] = {}
    for name, module in model.named_modules():
        state = getattr(module, "_parallel_state", None)
        for kind, group in _parallel_groups(state).items() if state is not None else ():
            if group.is_initialized() and group.world_size() > 1:
                usage.setdefault(_group_name(group), (_group_ranks(group), []))[1].append(
                    f"{name} {kind}"
                )
    groups = {
        communicator: (members, hashlib.sha256("\n".join(uses).encode()).hexdigest())
        for communicator, (members, uses) in usage.items()
    }
    weights = {}
    counts = {}
    for name in (name for name in modules if name in names):
        experts = model.get_submodule(name)
        group = experts._parallel_state.expert_model_parallel_group
        if _group_ranks(group) != ranks:
            raise ValueError(
                f"The model's expert-parallel mesh spans ranks {ranks}, not its routed experts' "
                f"expert-parallel group {_group_ranks(group)} ({name}). Pass the model "
                "load_pretrained returned, with its mesh."
            )
        # Their quantizers index this rank's experts, as many as they count: a projection holding
        # another number on this rank would be indexed by global expert instead (_local_experts).
        # One sharded on another dim is refused as such.
        count = getattr(experts, "num_experts", None)
        if count is not None:
            counts[name] = count
        for attr in ("gate_up_proj", "up_proj", "down_proj"):
            weight = getattr(experts, attr, None)
            if count is None or not isinstance(weight, torch.Tensor):
                continue
            if isinstance(weight, DTensor) and weight.placements != (Shard(0),):
                continue
            held = (weight.to_local() if isinstance(weight, DTensor) else weight).shape[0]
            if held != count:
                raise ValueError(
                    f"{name} counts {count} experts on this rank, but its {attr} holds {held}. "
                    "Pass the model load_pretrained returned, whose experts count this rank's own."
                )
        weights.update(
            (f"{name}.{attr}", tensor.device_mesh.get_group().group_name)
            for attr, tensor in (*experts.named_parameters(), *experts.named_buffers())
            if isinstance(tensor, DTensor) and tensor.device_mesh.ndim == 1
        )
    return ranks, ep_mesh.get_group().group_name, order, weights, groups, counts


def _refuse_unlike_meshes(setups: list) -> None:
    """Refuse ranks whose models record other plans, or one expert-parallel mesh over others.

    ``setups`` is every rank's plan (:func:`_plan_signature`) and :func:`_expert_parallel_mesh_of`,
    or ``None``. Every rank must step its batches as one plan has them, and walk the model's modules
    in one order: calibration syncs their scales in that order, dense and routed experts alike,
    within each expert-parallel row and across the rows. The ranks a mesh spans run its all-to-alls
    and calibration's checks on their experts together, so they must all hold the mesh, and each
    expert weight they all shard, over the same communicator. Which weights are DTensors is the
    load's, the same on every rank, so it is not compared. Calibration also syncs each module's
    scales over its own process groups, so every member of a group must sync the same modules over
    it, in the same order. And every rank must hold as many of each routed experts module's experts,
    by which the all-to-all forwards route its tokens.
    """
    if len({plan for plan, _ in setups}) > 1:
        raise ValueError(
            "Ranks hold models of different distribution plans (world size, expert-parallel "
            f"degree, dense layout): {sorted({repr(plan) for plan, _ in setups})}. Pass every rank "
            "the model load_pretrained returned."
        )
    meshes = [mesh for _, mesh in setups]
    if len({mesh[2] for mesh in meshes if mesh is not None}) > 1:
        raise ValueError(
            "Ranks walk their modules in different orders, in which calibration syncs the scales "
            "of dense and routed-expert modules alike, within and across the expert-parallel "
            "rows. Pass every rank the model load_pretrained returned."
        )
    if len({tuple(sorted(mesh[5].items())) for mesh in meshes if mesh is not None}) > 1:
        raise ValueError(
            "Ranks hold different numbers of their routed experts, by which the all-to-all forwards "
            "route each rank's tokens. Pass every rank the model load_pretrained returned."
        )
    for mesh in filter(None, meshes):
        for communicator, used in mesh[4].items():
            if any(
                meshes[other] is None or meshes[other][4].get(communicator) != used
                for other in used[0]
            ):
                raise ValueError(
                    f"Ranks {used[0]} sync different modules over communicator {communicator}, or "
                    "the same modules over different communicators. Pass every rank the model "
                    "load_pretrained returned."
                )
    for ranks, communicator, _, weights, *_ in filter(None, meshes):
        for theirs in (meshes[other] for other in ranks):
            if (
                theirs is None
                or theirs[:2] != (ranks, communicator)
                or any(
                    key in theirs[3] and theirs[3][key] != group for key, group in weights.items()
                )
            ):
                raise ValueError(
                    f"Ranks {ranks} hold their expert-parallel mesh, or one of their experts' "
                    "sharded weights, over different communicators. Pass every rank the model "
                    "load_pretrained returned, with its mesh."
                )


def _names_the_experts_groups(
    state: "dist.ParallelState | None", plan: dist.DistributionPlan
) -> bool:
    """Whether ``state`` names the groups a routed expert of ``plan`` syncs its scales over.

    Those of the ``(edp, ep)`` mesh the expert-parallel load lays the ranks out in: as its
    expert-parallel group, this rank's row, whose ranks hold the experts' shards in row order, and
    as its data-parallel group, its column, the ranks holding the same shard.
    """
    if state is None or not state.expert_model_parallel_group.is_initialized():
        return False
    row, column = divmod(dist.rank(), plan.ep_size)
    expert_parallel = range(row * plan.ep_size, (row + 1) * plan.ep_size)
    data_parallel = range(column, plan.world_size, plan.ep_size)
    return _group_ranks(state.expert_model_parallel_group) == list(expert_parallel) and sorted(
        _group_ranks(state.data_parallel_group)
    ) == list(data_parallel)


def _refuse_unsupported_distributed_calibration(
    model: nn.Module, algorithm: QuantizeAlgoCfgType
) -> None:
    """Refuse a calibration that would come out wrong on a model distributed over several ranks.

    Each rank calibrates on its own data: an algorithm that keeps its statistics on the rank would
    calibrate the ranks' copies or shards of a weight differently, and a module holding routed
    experts must name the experts' expert-parallel group and, for data parallelism, only the ranks
    holding the same experts, or calibration would merge different experts' scales. Called before
    anything changes, so the caller seeds the experts' ``ParallelState`` before quantizing, as the
    expert-parallel load does; their quantized modules are checked again before they calibrate.
    """
    plan = dist.recorded_distribution_plan(model)
    if plan is None or plan.world_size == 1:
        return
    refused = _rank_local_calibrations(algorithm)
    if refused:
        raise NotImplementedError(
            f"Calibrating with {', '.join(refused)} is not supported on a model distributed over "
            f"{plan.world_size} ranks. Each rank calibrates on its own data and this calibration "
            "keeps what it gathers on the rank, or does not declare that it syncs it, so the "
            "ranks could calibrate their copies, or their shards, of a weight differently. "
            "Calibrate with max or MSE with distributed_sync on, GPTQ, SmoothQuant or awq_clip, "
            "or in a single process."
        )
    if algorithm is None or not plan.is_expert_parallel:
        return
    # Routed experts: the modules carrying an expert-parallel group, and the quantized modules under
    # a container named ``experts``, as every expert-parallel plan in transformers names it.
    holders = {}
    for name, module in model.named_modules():
        state = getattr(module, "_parallel_state", None)
        if (state is not None and state.expert_model_parallel_group.is_initialized()) or (
            isinstance(module, QuantModule) and "experts" in name.split(".")
        ):
            holders[name] = state
    if not holders and not any("experts" in name.split(".") for name, _ in model.named_modules()):
        return  # no routed experts here, as in a VLM's vision tower: no experts' scales to merge
    wrong = [name for name, state in holders.items() if not _names_the_experts_groups(state, plan)]
    if not holders or wrong:
        raise NotImplementedError(
            f"Calibrating a model whose experts are sharded over {plan.ep_size} ranks needs each "
            "routed expert's ParallelState to name, as its expert-parallel group, this rank's row "
            f"of the ({plan.edp}, {plan.ep_size}) expert-parallel mesh and, as its data-parallel "
            f"group, its column, the {plan.edp} rank(s) holding the same experts, or calibration "
            "would sync their scales over the wrong ranks. "
            + (
                f"These modules do not: {wrong[:3]}."
                if wrong
                else "None of the model's modules carries an expert-parallel group."
            )
        )


def _refuse_packed_weights_in_calibration(model: nn.Module, algorithm: QuantizeAlgoCfgType) -> None:
    """Run every requested stage's refusal of packed weights (GPTQ, imatrix) before any stage runs.

    A later stage's refusal then finds the model as the caller left it: no earlier stage applied,
    no layer captured, and no calibration-only state such as FSDP2's reshard patch installed.
    """
    for mode, _ in get_modelike_from_algo_cfg(algorithm):
        # The class attribute, unbound, as wrapped_calib_func reads it.
        calib_func = getattr(type(CalibrateModeRegistry[mode]), "_calib_func", None)
        check = getattr(calib_func, "check_before_calibration", None)
        if check is not None:
            check(model)


def _refuse_awq_on_a_sharded_fsdp2_model(
    model: nn.Module, algorithm: QuantizeAlgoCfgType, candidate: str | None = None
) -> None:
    """Refuse AWQ calibration of an FSDP2 model sharded over several ranks, before it starts.

    Each rank calibrates on its own data and folds the AWQ scale it picks into its own weight
    shard, so the shards would not match. Every rank decides alike, from the run and the model.
    """
    if dist.size() == 1 or not dist.is_fsdp2_model(model):
        return
    methods = [mode.removesuffix("_calibrate") for mode, _ in get_modelike_from_algo_cfg(algorithm)]
    awq = [method for method in methods if method in ("awq_lite", "awq_full")]
    if awq:
        # For the message only: the FSDP2 shard mesh can be narrower than the run (HSDP, 2D).
        mesh = _get_fsdp2_mesh(next(m for m in model.modules() if isinstance(m, FSDPModule)))
        ranks = mesh.size(-1) if mesh is not None else dist.size()
        what = f"AutoQuantize candidate {candidate!r} calibrates" if candidate else "Calibrating"
        raise NotImplementedError(
            f"{what} with {', '.join(awq)}, which is not supported yet on an FSDP2 model sharded "
            f"over {ranks} ranks: each rank calibrates on its own data and folds the AWQ scale it "
            "picks into its own weight shard, so the shards would not match. Calibrate in a single "
            "process, or with an algorithm other than AWQ."
        )


def _refuse_a_malformed_variable() -> None:
    """Parse the ``MODELOPT_*`` variables quantizing reads, which raises on a malformed one.

    Their readers (the weight check, module conversion, calibration) run once the model has begun
    to change, so the entry points call this before they change it. In a distributed run each rank
    parses its own environment, and the caller's failure check propagates errors to every rank
    before calibration can start.
    """
    env.skip_weight_quant_check()
    env.tegrouped_compile_weight_loop()
    env.nvfp4_triton_sweep()


def _validate_operand_calibration(model: nn.Module, algorithm: QuantizeAlgoCfgType) -> None:
    """Check the effective settings of configured attention operand quantizers."""
    validators = [
        module.modelopt_validate_calibration
        for module in model.modules()
        if isinstance(module, QuantModule) and hasattr(module, "modelopt_validate_calibration")
    ]
    if not validators:
        return

    rank_local = []
    uses_awq = False
    for _, config in _iter_calibration_configs(algorithm):
        uses_awq |= isinstance(config, (AWQLiteCalibConfig, AWQClipCalibConfig))
        # A later rank-local weight refinement can still start with a synced activation pass.
        distributed_sync = getattr(config, "distributed_sync", True)
        if not distributed_sync:
            rank_local.append(f"{config.method} with distributed_sync={distributed_sync}")

    for validate in validators:
        validate(rank_local=rank_local, uses_awq=uses_awq)


# TODO: Descriptors for the supported algorithms
def calibrate(
    model: nn.Module,
    algorithm: QuantizeAlgoCfgType = "max",
    forward_loop: ForwardLoop | None = None,
) -> nn.Module:
    """Adjusts weights and scaling factors based on selected algorithms.

    In order to calibrate using custom user defined calibration algorithm, refer to
    :ref:`custom calibration algorithm <custom_calibration_algorithm>`

    Args:
        model: A pytorch model with quantizer modules.
        algorithm: A string or dictionary specifying the calibration algorithm to use. Supported
            algorithms are ``"max"``, ``"smoothquant"``, ``"awq_lite"``, ``"awq_full"``, and
            ``"awq_clip"``. If a dictionary is passed, the key ``"method"`` should specify the
            calibration algorithm to use. Other key-value pairs  in this dictionary will be passed
            as kwargs to the algorithm.

            An example dictionary argument:
            ``{"method": "awq_clip", "max_co_batch_size": 4096}``.

            If ``None``, no calibration is performed.
        forward_loop: A callable which takes the model as argument and forwards calibration data
            through the model. This is not required for weight-only quantization with the ``"max"``
            algorithm.

    Returns: The calibrated pytorch model.
    """
    _refuse_awq_on_a_sharded_fsdp2_model(model, algorithm)
    _refuse_unsupported_distributed_calibration(model, algorithm)
    with dist.fail_together("Validate calibration configuration"):
        _refuse_a_malformed_variable()
        _validate_operand_calibration(model, algorithm)
    _refuse_packed_weights_in_calibration(model, algorithm)
    if forward_loop is not None:
        # get the number of arguments of forward_loop
        num_args = len(inspect.signature(forward_loop).parameters)
        if num_args == 0:
            warnings.warn(
                (
                    "forward_loop should take model as argument, but got forward_loop without any"
                    " arguments. This usage will be deprecated in future versions."
                ),
                DeprecationWarning,
            )
            original_forward_loop = forward_loop

            def forward_loop(model):
                return original_forward_loop()  # type: ignore[call-arg]

    # Whether the algorithm actually invoked the loop. `max_calibrate` may skip it
    # (`skip_forward_without_activation_calib`) when no enabled quantizer needs activation
    # statistics, and a post-calibration check that assumed it ran would fire on every
    # weight-only calibration.
    forward_loop_ran = False
    if forward_loop is not None:
        _requested_forward_loop = forward_loop

        def forward_loop(model):
            nonlocal forward_loop_ran
            forward_loop_ran = True
            return _requested_forward_loop(model)

        # The fused-experts interception check below judges this calibration's forwards alone.
        for module in model.modules():
            if hasattr(module, "_intercept_count"):
                module._intercept_count = module._forward_count = 0
                module._weight_input_capture = False

    # move the model to eval mode, remembering each module's mode; quantizers, and plain containers of them,
    # follow the module they quantize instead
    training_modes = {
        module: module.training
        for module in model.modules()
        if module is model or not _holds_only_quantizers(module)
    }
    model.eval()
    try:
        with forward_with_reshard(model), model_calib._calibrating(model):
            apply_mode(
                model,
                mode=get_modelike_from_algo_cfg(algorithm),
                mode_kwargs={"forward_loop": forward_loop},
            )

        for name, module in model.named_modules():
            if isinstance(module, TensorQuantizer):
                for attr_name in ["_amax", "_pre_quant_scale"]:
                    module.validate_attr(attr_name=attr_name, warn_error=True, name=name)

        # TODO: Re-enable when the CUDA error: unspecified launch failure is fixed.
        # clear_cuda_cache()
    finally:
        # Also when calibration refuses the model, so a caller that catches it keeps its modes.
        restore_training_modes(model, training_modes)

    if forward_loop_ran:
        # A fused-experts module whose forward ran past both interception hooks collected
        # nothing. Surface it here rather than let the export emit weight-derived fallback scales
        # under a warning that blames the size of the calibration set. Raised once the model is
        # back in its mode, for a caller that catches it to calibrate again. Only a loaded HF plugin
        # installs fused-experts wrappers; importing it here would rerun one that failed to load,
        # which import_plugin only warns about, and fail every calibration with its error. Both
        # conditions must come out the same on every rank: under expert parallelism the check
        # all-reduces over the experts' group, and a rank that skipped it would leave its peers
        # waiting there.
        huggingface = sys.modules.get("modelopt.torch.quantization.plugins.huggingface")
        if huggingface is not None:
            huggingface.assert_fused_experts_intercepted(model)

    return model


def _holds_only_quantizers(module: nn.Module) -> bool:
    if isinstance(module, AnyQuantizer):
        return True
    # A plain container of quantizers, such as the one some plugins create for fused experts.
    children = list(module.children())
    return (
        isinstance(module, (nn.ModuleList, nn.ModuleDict))
        and bool(children)
        and all(_holds_only_quantizers(child) for child in children)
    )


def postprocess_amax(model: nn.Module, key: str, post_process_fn) -> nn.Module:
    """Experimental API to postprocess the amax values after calibration."""
    assert isinstance(key, str), "key should be a string"
    for name, module in model.named_modules():
        if not isinstance(module, TensorQuantizer):
            continue
        if not hasattr(module, "_amax"):
            continue
        if not fnmatch.fnmatch(name, key):
            continue
        module.amax = post_process_fn(module.amax)

    return model


def _check_weight_quantization_took_effect(model: nn.Module, config: QuantizeConfig) -> None:
    """Raise when a config asks for weight quantization but no weight quantizer is enabled.

    A config whose module patterns do not match the model is not an error to
    :func:`set_quantizer_by_cfg` — every pattern simply matches nothing — so the run
    proceeds through calibration and export and produces a checkpoint that is silently
    unquantized (``"quant_algo": null`` with an empty ``quantized_layers``). That has
    bitten several MoE architectures whose module naming differs from the wildcards in
    the general recipes, and it is only noticed when someone reads the exported config.

    By the time this runs, :func:`set_quantizer_by_cfg` (or the ``apply_mode`` conversion
    that calls it) has already applied ``config`` to ``model``, so each quantizer's
    ``is_enabled`` *is* the true outcome of that application — checking it directly cannot
    diverge from what the config actually did. An earlier version of this check instead
    re-derived "did this pattern match anything?" via a separate matcher call, which missed
    the case of two *different* overlapping patterns (e.g. ``*weight_quantizer`` enabling
    something a later, broader ``*`` then disables): the narrower pattern registered as
    "matched" even though the quantizer it matched ended up disabled.

    A config that never asks for weight quantization (activation-only or KV-cache-only)
    must not raise, so the check first looks at the config's own intent — via each
    pattern's *final* entry, since entries apply in order and the last one for a pattern
    wins — before looking at the model at all.
    """
    if env.skip_weight_quant_check():
        return

    # Later entries override earlier ones, so only each pattern's final state states intent.
    # A pattern naming ``weight_quantizer`` explicitly (the common case, e.g.
    # ``*weight_quantizer``, ``*.experts.*weight_quantizer``) is caught by the substring
    # check. A broad wildcard that never mentions "weight" -- a bare ``"*"`` catch-all, or
    # ``"*_quantizer"`` -- can still match weight quantizers at runtime, so it must count
    # too, or a config built only from patterns like that would never trip the guard
    # regardless of what the model contains. ``fnmatch`` against the literal probe string
    # ``"weight_quantizer"`` catches those (a pattern matching that bare name is, by
    # construction, asking for one) without replacing the substring check: the probe alone
    # would miss ``*.experts.*weight_quantizer`` (there is no ``.experts.`` in the probe
    # string), which is what recognizes model-scoped patterns like the Step / MoE recipes use.
    last_entry_per_pattern = {entry.quantizer_name: entry for entry in config.quant_cfg}
    weight_patterns = [
        pattern
        for pattern, entry in last_entry_per_pattern.items()
        if entry.enable
        and ("weight_quantizer" in pattern or fnmatch.fnmatch("weight_quantizer", pattern))
    ]
    if not weight_patterns:
        return

    # `SequentialQuantizer.is_enabled` delegates to its first member, so a list-valued `cfg`'s
    # quantizers are already covered here without naming `SequentialQuantizer` explicitly:
    # `named_modules()` recurses into the container and yields those children too, individually,
    # named `...weight_quantizer.0` / `.1` (the substring match below still applies to them).
    if any(
        module.is_enabled
        for name, module in model.named_modules()
        if isinstance(module, TensorQuantizer) and "weight_quantizer" in name
    ):
        return

    patterns = "\n  ".join(sorted(weight_patterns))
    raise RuntimeError(
        "The quantization config asks for weight quantization but no weight quantizer is "
        f"enabled, so nothing would be quantized. These patterns asked for it:\n  {patterns}\n"
        "Either the patterns do not match this architecture's module names (check the "
        "model-specific recipes under modelopt_recipes/model_type/<model_type>/), or the "
        "modules holding the weights were never converted to quantized modules (an "
        "unsupported custom module, e.g. a trust_remote_code MoE layout).\n"
        "Under pipeline parallelism, a rank whose local stage genuinely has none of the "
        "targeted modules (e.g. a pure-attention stage under an experts-only recipe) hits "
        "this too, while other ranks proceed into calibration -- a collective hang, not "
        "just a wrong per-rank verdict. Set MODELOPT_SKIP_WEIGHT_QUANT_CHECK=1 to bypass this "
        "check in that situation -- note this is process-global, so it silences the check "
        "on every rank, not only the one with the legitimately empty stage."
    )


_INDEXER_UNITS = "the configs/ptq/units/indexer_*_nvfp4 recipe units"
_MOE_COMM_UNITS = "the configs/ptq/units/moe_*_nvfp4 recipe units"
_LINEAR_ATTENTION_UNITS = "the GDN and KDA state recipes in modelopt_recipes/ptq.md"
_GDN_OWNERS = ("*GatedDeltaNet", "*GatedDeltaNet2*", "*GatedDeltaNetAttention")
# Quantizers that only framework plugins add: (class-name patterns of the modules they belong on,
# what those modules are, where the supported models are listed).
_STATE_QUANTIZERS = {
    "gdn_state_quantizer": (
        _GDN_OWNERS,
        "GDN layer",
        _LINEAR_ATTENTION_UNITS,
    ),
    "kda_state_quantizer": (
        (
            "*KimiDeltaAttention",
            "*KimiK3DeltaAttention",
            "*KimiLinearDeltaAttention",
            "*KimiGatedDeltaNetAttention",
        ),
        "KDA layer",
        _LINEAR_ATTENTION_UNITS,
    ),
}
_PLUGIN_QUANTIZERS = {
    **_STATE_QUANTIZERS,
    "indexer_q_quantizer": (("*Indexer",), "sparse-attention indexer", _INDEXER_UNITS),
    "indexer_k_quantizer": (("*Indexer",), "sparse-attention indexer", _INDEXER_UNITS),
    "indexer_scorer_kwargs_quantizer": (
        ("*Indexer",),
        "sparse-attention indexer",
        'the "Indexer scorer kernel arguments" section of examples/vllm_serve/README.md',
    ),
    "dispatch_quantizer": (("*Experts*", "*FusedMoE"), "MoE experts module", _MOE_COMM_UNITS),
    "combine_quantizer": (("*Experts*", "*FusedMoE"), "MoE experts module", _MOE_COMM_UNITS),
}


def _matches_state_selector(
    name: str, parent: nn.Module, pattern: str, parent_class: str | None
) -> bool:
    return fnmatch.fnmatchcase(name, pattern) and (
        not parent_class or isinstance(parent, QuantModuleRegistry[parent_class])
    )


def _targets_linear_attention_quantizer(
    name: str, parent: nn.Module, config: QuantizeConfig
) -> bool:
    """Apply the last name and parent rule, even if the adapter did not create the quantizer."""
    for entry in reversed(config.quant_cfg):
        if _matches_state_selector(name, parent, entry.quantizer_name, entry.parent_class):
            return entry.enable
    return False


def _names_plugin_quantizer(pattern: str, quantizer_name: str) -> bool:
    """A selector must identify a plugin quantizer more precisely than a catch-all."""
    if quantizer_name in pattern:
        return True
    # ``*`` also matches dots, so the part from any ``*`` on can select the quantizer's own name.
    tails = [pattern.rsplit(".", 1)[-1]]
    tails += [pattern[i:] for i, char in enumerate(pattern) if char == "*"]
    return any(
        tail.strip("*") not in ("", "quantizer", "_quantizer")
        and fnmatch.fnmatchcase(quantizer_name, tail)
        for tail in tails
    )


def _check_plugin_quantization_took_effect(model: nn.Module, config: QuantizeConfig) -> None:
    """Raise when a config enables a plugin-only quantizer that quantizes nothing.

    The quantizers in ``_PLUGIN_QUANTIZERS`` only exist on modules (linear-attention layers,
    sparse-attention indexers, MoE experts) that a framework plugin (vLLM, Megatron-Core) converted.
    When a plugin does not recognize the installed framework's module class, or the patterns match none of the modules,
    the tensors silently stay unquantized. Intent is read like in
    :func:`_check_weight_quantization_took_effect`, but only from patterns naming the quantizer, so
    catch-all patterns do not count. A model without such a module is skipped unless an explicit
    state recipe requires it. Under ``torch.distributed`` the check covers the whole model. A stage may hold
    none of the modules a layer-selective recipe selects. All ranks then raise together instead of
    some waiting in calibration for the others.
    """
    last_entry_per_pattern = {entry.quantizer_name: entry for entry in config.quant_cfg}
    # A shared state selector can target either family. Keep parent scopes separate
    # and check coverage across all ranks before reporting a missing selection.
    state_rules = {(e.quantizer_name, e.parent_class): e for e in config.quant_cfg}
    state_families: dict[tuple[str, str | None], set[str]] = {}
    active_selectors: set[tuple[str, str | None]] = set()
    for quantizer_name, (owner_patterns, owner_kind, supported) in _PLUGIN_QUANTIZERS.items():
        linear_attention = quantizer_name in _STATE_QUANTIZERS
        entries = state_rules.values() if linear_attention else last_entry_per_pattern.values()
        selectors = [
            (entry.quantizer_name, entry.parent_class)
            for entry in entries
            if entry.enable and _names_plugin_quantizer(entry.quantizer_name, quantizer_name)
        ]
        if not selectors:
            continue
        if linear_attention:
            for selector in selectors:
                state_families.setdefault(selector, set()).add(quantizer_name)
        matched = set()
        present = enabled = False
        for name, module in model.named_modules():
            # A list-valued ``cfg`` turns the quantizer into a SequentialQuantizer container.
            if not name.endswith(quantizer_name) or not isinstance(
                module, (TensorQuantizer, SequentialQuantizer)
            ):
                continue
            if linear_attention:
                parent = model.get_submodule(name.rpartition(".")[0])
                if not _targets_linear_attention_quantizer(name, parent, config):
                    continue
                if module.is_enabled:
                    matched.update(
                        selector
                        for selector in selectors
                        if _matches_state_selector(name, parent, *selector)
                    )
            present = True
            enabled = enabled or module.is_enabled
        missing = set()
        if linear_attention or not present:
            for path, module in model.named_modules():
                classes = type(module).__mro__
                if not any(
                    fnmatch.fnmatchcase(cls.__name__, pattern)
                    for cls in classes
                    for pattern in owner_patterns
                ):
                    continue
                if linear_attention:
                    # Kimi's GDN-named layer implements KDA.
                    if owner_patterns == _GDN_OWNERS and any(
                        "Kimi" in cls.__name__ for cls in classes
                    ):
                        continue
                    if hasattr(module, quantizer_name):
                        continue
                    # A converted sibling cannot satisfy a rule for this layer.
                    name = f"{path}.{quantizer_name}" if path else quantizer_name
                    if not _targets_linear_attention_quantizer(name, module, config):
                        continue
                missing.add(type(module).__name__)
        local = (sorted(missing), present, enabled, matched)
        per_rank: list[Any] = [local]
        if dist.size() > 1:  # every rank calls quantize() with the same patterns
            per_rank = [None] * dist.size()
            torch.distributed.all_gather_object(per_rank, local)
        unsupported = sorted({name for names, *_ in per_rank for name in names})
        if unsupported:
            raise RuntimeError(
                f"The quantization config enables {quantizer_name}, but no compatible quantizer "
                f"was found for {owner_kind} types ({', '.join(unsupported)}): the ModelOpt plugins do not support "
                "this model, its runtime backend or the installed vLLM / Megatron-Core version "
                f"(supported models: see {supported})."
            )
        for _, _, _, matches in per_rank:
            active_selectors.update(matches)
        if any(has for _, has, _, _ in per_rank) and not any(on for _, _, on, _ in per_rank):
            raise RuntimeError(
                f"The quantization config enables {quantizer_name}, but no {owner_kind} has an "
                "enabled one: the patterns naming it match none of them, or a later config entry "
                "disabled it."
            )

    if getattr(config, "linear_attention", None):
        for (pattern, parent_class), names in state_families.items():
            if (pattern, parent_class) not in active_selectors:
                scope = f" on {parent_class}" if parent_class else ""
                raise RuntimeError(
                    f"The FP4 state recipe requires a supported layer matching {pattern}{scope} "
                    f"with {' or '.join(sorted(names))}"
                )


def quantize(
    model: nn.Module,
    config: dict[str, Any | QuantizeConfig],
    forward_loop: ForwardLoop | None = None,
) -> nn.Module:
    """Quantizes and calibrates the model in-place.

    This method performs replacement of modules with their quantized counterparts and
    performs calibration as specified by ``quant_cfg``.
    ``forward_loop`` is used to forward data through the model and gather statistics for calibration.

    If the model is already quantized, the provided ``config`` is applied to the existing
    quantizers and calibration is run. Configuration changes are in-place. A validation
    error before calibration may leave the model converted or its quantizers reconfigured.

    Args:
        model: A pytorch model
        config: A dictionary or an instance of
            :class:`QuantizeConfig <modelopt.torch.quantization.config.QuantizeConfig>` specifying the
            values for keys ``"quant_cfg"`` and ``"algorithm"``.
            It is basically a dictionary specifying the values for keys ``"quant_cfg"`` and ``"algorithm"``.
            The ``"quant_cfg"`` key specifies the quantization configurations as an ordered list of
            :class:`QuantizerCfgEntry <modelopt.torch.quantization.config.QuantizerCfgEntry>` dicts.
            The ``"algorithm"`` key specifies the ``algorithm`` argument to
            :meth:`calibrate <modelopt.torch.quantization.model_quant.calibrate>`.

            Each entry in the ``"quant_cfg"`` list has a ``"quantizer_name"`` wildcard matched
            against quantizer module names, an optional ``"cfg"`` dict of quantizer attributes,
            and an optional ``"enable"`` toggle. Entries are applied in list order; later entries
            override earlier ones. The quantizer modules have names ending with
            ``weight_quantizer`` and ``input_quantizer`` and they perform weight quantization and
            input quantization (or activation quantization) respectively. The quantizer modules
            are instances of
            :class:`TensorQuantizer <modelopt.torch.quantization.nn.modules.tensor_quantizer.TensorQuantizer>`.
            The quantizer attributes are defined by :class:`QuantizerAttributeConfig`. See
            :class:`QuantizerAttributeConfig` for details on the quantizer attributes and their values.

            An example ``config`` dictionary is given below:

            .. code-block::python

                config = {
                    "quant_cfg": [
                        # Disable all quantizers by default
                        {"quantizer_name": "*", "enable": False},
                        # "num_bits" specifies the number of bits for quantization
                        # "axis" specifies the axis for quantization
                        {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
                        {"quantizer_name": "*input_quantizer", "cfg": {"num_bits": 8, "axis": -1}},
                    ],
                    "algorithm": "max",
                }

            See :ref:`Quantization Formats <quantization-formats>` to learn more about the supported
            quantization formats. See :ref:`Quantization Configs <quantization-configs>` for more details on
            ``config`` dictionary.

        forward_loop: A callable that forwards all calibration data through the model. This is used
            to gather statistics for calibration. It should take model as the argument. It does not need
            to return anything.

            This argument is not required for weight-only quantization with the ``"max"``
            algorithm.

            Here are a few examples for correct ``forward_loop`` definitions:
            Example 1:

            .. code-block::

                    def forward_loop(model) -> None:
                        # iterate over the data loader and forward data through the model
                        for batch in data_loader:
                            model(batch)

            Example 2:

            .. code-block::

                    def forward_loop(model) -> float:
                        # evaluate the model on the task
                        return evaluate(model, task, ....)

            Example 3:

            .. code-block::

                    def forward_loop(model) -> None:
                        # run evaluation pipeline
                        evaluator.model = model
                        evaluator.evaluate()

            .. note::

                Calibration does not require forwarding the entire dataset through the model.
                Please subsample the dataset or reduce the number of batches if needed.

    Returns: A pytorch model which has been quantized and calibrated.
    """
    quantize_config = QuantizeConfig(**dict(config))
    algorithm = config.get("algorithm")
    _refuse_awq_on_a_sharded_fsdp2_model(model, algorithm)
    _refuse_unsupported_distributed_calibration(model, algorithm)
    with dist.fail_together("Validate quantization configuration"):
        _refuse_a_malformed_variable()
        already_quantized = is_quantized(model)
    if not already_quantized:
        model = apply_mode(model, mode=[("quantize", dict(config))], registry=QuantizeModeRegistry)
    else:
        # Defer shared plugin imports to avoid the plugin/conversion initialization cycle.
        from .plugins.linear_attention import (
            _apply_linear_attention_policy,
            _validate_linear_attention,
        )

        with dist.fail_together("ModelOpt router weighting placement"):
            _validate_router_weighting(model, bool(_router_weighting(model)))
        # Already quantized, so lets apply the quant_cfg from the config
        set_quantizer_by_cfg(model, quantize_config.quant_cfg)
        _apply_linear_attention_policy(model, quantize_config)
        _validate_linear_attention(model)
    # Fail before calibration rather than after exporting an unquantized checkpoint.
    _check_weight_quantization_took_effect(model, quantize_config)
    _check_plugin_quantization_took_effect(model, quantize_config)
    return calibrate(model, algorithm, forward_loop=forward_loop)


# TODO: create a config interface for auto_quantize and expose setting
# quant_grouping_rules and score_module_rules as part of the config.
# This will allow users to customize the grouping and scoring rules for their models.
# This way wecan limit the granularity of quantization search. For example,
#  - limit the quantization format search to decoder block level (instead of each linear layer level)
#  - Same format for all self attention layers of a model etc.

_AUTO_QUANTIZE_SUPPORTED_ALGORITHMS = {
    None,
    "max",
    "mse",
    "local_hessian",
    "smoothquant",
    "awq_lite",
    "awq_full",
    "awq_clip",
    # Rewrite weights; AutoQuantize keeps each candidate's codes in its GGML quantizers.
    "gptq",
    "imatrix",
}


def _process_quantization_formats(formats, custom_name_prefix):
    """Resolve search formats and preserve explicitly supplied display names."""
    processed = []
    for index, item in enumerate(formats):
        if item is None:
            continue
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("Named quantization formats must be (config, name) pairs.")
            quant_cfg, name = item
            if not isinstance(name, str) or not name:
                raise ValueError("Quantization format names must be non-empty strings.")
        else:
            quant_cfg = item
            name = QuantRecipe.get_auto_name_for_config(quant_cfg)
            if name is None:
                name = f"{custom_name_prefix}_{index}"
                warnings.warn(
                    "Received custom quantization formats for search, auto_quantize results may "
                    f"not be optimal. This config will be displayed as {name}"
                )
        processed.append((quant_cfg, name))
    return processed


def _process_search_space(quantization_formats, module_search_spaces, fixed_quantization_config):
    """Validate and name ``auto_quantize``'s candidates as its searcher receives them.

    Returns the global formats, the module search spaces and the fixed config, processed.
    """
    if fixed_quantization_config is None and quantization_formats is None:
        quantization_formats = [mtq.NVFP4_AWQ_LITE_CFG, mtq.FP8_DEFAULT_CFG]
    elif fixed_quantization_config is not None and quantization_formats is None:
        quantization_formats = []

    if fixed_quantization_config is not None and quantization_formats:
        raise ValueError(
            "`fixed_quantization_config` cannot be combined with global "
            "`quantization_formats`; put every searched module in `module_search_spaces`."
        )
    if fixed_quantization_config is None and not quantization_formats:
        raise ValueError("`quantization_formats` must be a non-empty list.")
    processed_quantization_formats = _process_quantization_formats(quantization_formats, "CUSTOM")
    if quantization_formats and not processed_quantization_formats:
        raise ValueError("`quantization_formats` must contain at least one non-None format.")

    processed_module_search_spaces = []
    for idx, search_space in enumerate(module_search_spaces or []):
        if not isinstance(search_space, dict):
            raise TypeError("Each module_search_spaces entry must be a dict.")
        unknown_keys = set(search_space) - {
            "module_name_patterns",
            "quantization_formats",
            "allow_no_quant",
        }
        if unknown_keys:
            raise ValueError(f"Unsupported module_search_spaces keys: {sorted(unknown_keys)}")
        patterns = search_space.get("module_name_patterns")
        if isinstance(patterns, str):
            patterns = [patterns]
        if (
            not isinstance(patterns, list)
            or not patterns
            or not all(isinstance(pattern, str) for pattern in patterns)
        ):
            raise ValueError(
                "module_search_spaces.module_name_patterns must be a non-empty string list."
            )
        raw_formats = search_space.get("quantization_formats")
        if not isinstance(raw_formats, list):
            raise TypeError("module_search_spaces.quantization_formats must be a list.")
        if not raw_formats:
            raise ValueError("module_search_spaces.quantization_formats must be a non-empty list.")
        formats = _process_quantization_formats(raw_formats, f"CUSTOM_MODULE_{idx}")
        if not formats:
            raise ValueError(
                "module_search_spaces.quantization_formats must contain at least one non-None format."
            )
        allow_no_quant = search_space.get("allow_no_quant", True)
        if not isinstance(allow_no_quant, bool):
            raise TypeError("module_search_spaces.allow_no_quant must be a bool.")
        processed_module_search_spaces.append(
            {
                "module_name_patterns": patterns,
                "quantization_formats": formats,
                "allow_no_quant": allow_no_quant,
            }
        )

    if fixed_quantization_config is not None and not processed_module_search_spaces:
        raise ValueError(
            "`fixed_quantization_config` requires at least one explicit "
            "`module_search_spaces` entry."
        )
    processed_fixed_quantization_configs = _process_quantization_formats(
        [fixed_quantization_config] if fixed_quantization_config is not None else [],
        "FIXED",
    )
    assert len(processed_fixed_quantization_configs) <= 1
    processed_fixed_quantization_config = (
        processed_fixed_quantization_configs[0] if processed_fixed_quantization_configs else None
    )
    return (
        processed_quantization_formats,
        processed_module_search_spaces,
        processed_fixed_quantization_config,
    )


def _parse_auto_quantize_method(
    method: str | dict[str, Any] | None,
) -> tuple[str | None, dict[str, Any]]:
    """Split an AutoQuantize method config into its name and method-specific options."""
    if method is None or isinstance(method, str):
        return method, {}
    if not isinstance(method, dict):
        raise TypeError(f"`method` must be a string or dict, got {type(method).__name__}.")
    if "method" not in method:
        raise ValueError("An AutoQuantize method dictionary must contain a 'method' key.")

    method_config = dict(method)
    method_name = method_config.pop("method")
    if not isinstance(method_name, str):
        raise TypeError("The 'method' value in an AutoQuantize method dictionary must be a string.")
    return method_name, method_config


def _auto_quantize_kv_cache(
    model: nn.Module,
    constraints: dict[str, Any],
    quantization_formats: Sequence[dict[str, Any] | str | tuple[dict[str, Any], str]],
    *,
    data_loader: Iterable | None,
    forward_step: Callable[[nn.Module, Any], Any | torch.Tensor] | None,
    loss_func: Callable[[Any, Any], torch.Tensor] | None,
    forward_backward_step: Callable[[nn.Module, Any], Any] | None,
    disabled_layers: list[str] | str | None,
    num_calib_steps: int,
    num_score_steps: int,
    verbose: bool,
    method: str | None,
    checkpoint: str | None,
    module_search_spaces: list[dict[str, Any]] | None,
    fixed_quantization_config: dict[str, Any] | str | None,
):
    """Run the KV-cache-specific AutoQuantize validation and search lifecycle."""
    plan = dist.recorded_distribution_plan(model)
    ep_mesh = None

    def check_layout() -> tuple[tuple | None, _ExpertMesh | None]:
        nonlocal ep_mesh
        # Before anything converts the model: an expert-parallel plan without its mesh raises here.
        ep_mesh = (
            expert_parallel_mesh(model) if plan is not None and plan.is_expert_parallel else None
        )
        mesh = _expert_parallel_mesh_of(model, ep_mesh) if ep_mesh is not None else None
        # The routed experts' DTensors on the expert-parallel load's layout and FSDP2's own are
        # not tensor parallelism; without expert parallelism an FSDP2 model is exempt whole.
        if (
            dist.size() > 1
            and (ep_mesh is not None or not dist.is_fsdp2_model(model))
            and _has_tensor_parallel_dtensors(model)
        ):
            raise NotImplementedError(
                "Distributed KV-cache AutoQuantize supports DP/FSDP2 and EP, not TP."
            )
        _validate_parallel_state(model)
        # The search's forwards run the routed experts' quantizers a weight search or quantization
        # left before it: one the number of tokens routing sends them shapes, or a static bias, which
        # a constant amax, or quantization without calibration, leaves unloaded, would raise on the
        # ranks routing sends tokens alone.
        for name in _expert_module_names(model) if ep_mesh is not None else ():
            for child, quantizer in model.get_submodule(name).named_modules():
                if not isinstance(quantizer, TensorQuantizer) or _quantizes_weight(child):
                    continue
                if (
                    quantizer.is_enabled
                    and quantizer.bias is not None
                    and quantizer.bias_type == "static"
                ):
                    raise NotImplementedError(
                        f"{name}.{child} quantizes the routed experts' inputs with a static bias, "
                        "which each rank calibrated from the tokens routing sent its experts, or "
                        "not at all, and the KV-cache search's forwards read it. Use a dynamic bias "
                        "for the routed experts' inputs."
                    )
                if _shaped_by_routed_tokens(quantizer):
                    raise NotImplementedError(
                        f"{name}.{child} quantizes the routed experts' inputs with a static scale "
                        "or block layout shaped by the tokens routing sends them, which changes "
                        "with each batch and rank on an expert-parallel model, and the KV-cache "
                        "search's forwards run it. Quantize the routed experts' inputs per tensor "
                        "or in dynamic blocks of a fixed size."
                    )
        return _plan_signature(model), mesh

    if dist.is_distributed_run():
        # Each rank checks its own mesh, shards and experts' quantizers in one collective: one
        # refusing alone would leave the others waiting in the search's first collective.
        dist.all_reduce("KV-cache AutoQuantize layout", check_layout, _refuse_unlike_meshes)
    else:
        check_layout()
    if method not in (None, "kl_div"):
        raise ValueError("cost_model='kv_cache' requires method='kl_div'.")
    if fixed_quantization_config is not None or module_search_spaces:
        raise ValueError(
            "KV-cache AutoQuantize does not support fixed_quantization_config or "
            "module_search_spaces."
        )
    if loss_func is not None or forward_backward_step is not None:
        raise ValueError(
            "KV-cache AutoQuantize uses forward KL and does not accept loss_func or "
            "forward_backward_step."
        )
    if not quantization_formats:
        raise ValueError("cost_model='kv_cache' requires a non-empty quantization_formats list.")
    if data_loader is None or forward_step is None:
        raise ValueError("data_loader and forward_step must be provided for KV-cache AutoQuantize.")

    converted_for_search = not is_quantized(model)
    if not converted_for_search:
        enabled_kv_quantizers = [
            name
            for name, module in model.named_modules(remove_duplicate=False)
            if name.endswith(_KV_QUANTIZER_ATTRS) and getattr(module, "is_enabled", False)
        ]
        if enabled_kv_quantizers:
            raise ValueError(
                "The preceding quantization stage left K/V quantizers enabled: "
                f"{enabled_kv_quantizers}. Disable them before running KV-cache AutoQuantize; "
                "clearing them now would not undo prior calibration or sensitivity measurements."
            )

    processed_kv_formats: list[tuple[dict[str, Any], str | None]] = []
    for candidate in quantization_formats:
        if isinstance(candidate, tuple):
            raw_config, name = candidate
            if not isinstance(name, str) or not name:
                raise ValueError("KV-cache AutoQuantize candidate names must be non-empty strings.")
        elif isinstance(candidate, str):
            if not hasattr(mtq, candidate):
                raise ValueError(f"Unknown KV-cache quantization format: {candidate!r}.")
            raw_config, name = getattr(mtq, candidate), candidate
        elif isinstance(candidate, dict):
            raw_config = candidate
            name = QuantRecipe.get_auto_name_for_config(candidate)
        else:
            raise TypeError(
                "KV-cache quantization formats must be config dictionaries, preset names, "
                "or (config, name) tuples."
            )
        if not isinstance(raw_config, dict):
            raise TypeError("KV-cache AutoQuantize formats must resolve to config dictionaries.")
        processed_kv_formats.append((raw_config, name))

    _validate_kv_cache_search_inputs(
        constraints,
        processed_kv_formats,
        num_calib_steps,
        num_score_steps,
    )
    if converted_for_search:
        model = apply_mode(model, mode="auto_quantize", registry=QuantizeModeRegistry)
        set_quantizer_by_cfg(model, [{"quantizer_name": "*", "enable": False}])
    # Quantizer insertion, this search's or an earlier one without a forward loop, dropped the
    # routed experts' all-to-all forwards, which the search's forwards need.
    dist.reinstall_a2a_forwards(model, ep_mesh)
    searcher = AutoQuantizeKVSearcher()
    searcher.search(
        model,
        cast("ConstraintsDict", constraints),
        config={
            "quantization_formats": processed_kv_formats,
            "data_loader": data_loader,
            "forward_step": forward_step,
            "num_calib_steps": num_calib_steps,
            "num_score_steps": num_score_steps,
            "disabled_layers": disabled_layers,
            "verbose": verbose,
            "checkpoint": checkpoint,
            "converted_for_search": converted_for_search,
        },
    )
    return model, searcher.state_dict()


# Module attributes that conversion changes in place, such as hook and submodule dicts and the
# ModelOpt state list. Their contents are saved, so a rollback keeps each object's identity.
_CONTAINERS = (dict, OrderedDict, list, set)


def _save_module_attributes(model: nn.Module) -> Callable[[], None]:
    """Return a callable that hands back the modules of ``model`` as they are now.

    Conversion and the AutoQuantize search change module classes and add quantizers, hparams,
    hooks and ModelOpt state through module attributes; restoring each module's class and
    attributes undoes them. Conversion also sets attributes of the configs modules hold, e.g. the
    HF plugin moves fused experts' ``_experts_implementation`` on the root, nested and experts'
    own configs, so those configs' attributes are restored too. Parameter values are not covered.
    """
    saved = [
        (
            module,
            type(module),
            dict(vars(module)),
            {k: copy.copy(v) for k, v in vars(module).items() if type(v) in _CONTAINERS},
        )
        for module in model.modules()
    ]
    configs: dict[int, tuple[Any, dict]] = {}
    pending = [getattr(module, "config", None) for module in model.modules()]
    while pending:
        config = pending.pop()
        if (
            isinstance(config, nn.Module)
            or not hasattr(config, "__dict__")
            or id(config) in configs
        ):
            continue
        configs[id(config)] = (config, dict(vars(config)))
        # An HF composite config holds its sub-configs, e.g. ``text_config``.
        pending.extend(v for k, v in vars(config).items() if k.endswith("_config"))

    def restore():
        for module, cls, attrs, contents in saved:
            module.__class__ = cls
            vars(module).clear()
            vars(module).update(attrs)
            for key, content in contents.items():
                container = attrs[key]
                container.clear()
                if isinstance(container, list):
                    container.extend(content)
                else:
                    container.update(content)
        for config, attrs in configs.values():
            vars(config).clear()
            vars(config).update(attrs)

    return restore


def auto_quantize(
    model: nn.Module,
    constraints: dict[str, Any] | None = None,
    quantization_formats: Sequence[dict[str, Any] | str | tuple[dict[str, Any], str]] | None = None,
    data_loader: Iterable | None = None,
    forward_step: Callable[[nn.Module, Any], Any | torch.Tensor] | None = None,
    loss_func: Callable[[Any, Any], torch.Tensor] | None = None,
    forward_backward_step: Callable[[nn.Module, Any], Any] | None = None,
    disabled_layers: list[str] | str | None = None,
    num_calib_steps: int = 512,
    num_score_steps: int = 128,
    verbose: bool = False,
    method: str | dict[str, Any] | None = None,
    checkpoint: str | None = None,
    module_search_spaces: list[dict[str, Any]] | None = None,
    fixed_quantization_config: dict[str, Any] | str | None = None,
    format_shard: tuple[int, int] | None = None,
):
    r"""Perform optimal per-layer quantization by searching for the best quantization formats per-layer.

    ``auto_quantize`` uses sensitivity scores to rank the per-layer quantization formats and search
    for the best quantization formats per-layer. The sensitivity score can be computed with
    gradient-based methods (default), KL divergence loss, or Aumann-Shapley path-integral
    attributions, controlled by the ``method`` parameter.

    Internally this API runs two main phases:

    #. Calibrate the quantized model exactly like :func:`quantize` would.
    #. Estimate per-layer sensitivity scores to decide which format to keep.

    The sensitivity scoring phase typically dominates the runtime of ``auto_quantize``, so decreasing the number of
    samples used for scoring (see ``num_score_steps``) is the recommended way for improving overall auto_quantize time
    with minimal accuracy impact.

    Args:
        model: A pytorch model with quantizer modules.
        constraints: Constraints for the search. ``effective_bits`` specifies the effective number
            of bits for the quantized model and defaults to 4.8. ``cost_model`` selects the metric
            used for the effective-bits constraint and supports ``"weight"`` (default),
            ``"active_moe"``, and ``"kv_cache"``. The KV-cache cost model dispatches to isolated
            forward-KL scoring over paired K/V formats; BF16/no-quant is its scoring reference but
            is never solver-selectable. Distributed KV search supports data parallelism, FSDP2 and
            expert parallelism, not tensor parallelism: all ranks must use the same candidates and
            forward-pass count. KL is reduced over all
            scored tokens, and rank 0 selects the shared recipe. Additional cost-model parameters
            are provided through the nested ``cost`` dict.

            Here is an example for valid ``effective_bits`` argument:

            .. code-block:: python

                # For the default AutoQuantize effective-bits target
                constraints = {"effective_bits": 4.8}

                # For active-MoE accounting where 2 of 8 routed experts are active per token
                constraints = {
                    "effective_bits": 4.8,
                    "cost_model": "active_moe",
                    "cost": {
                        "active_moe_expert_ratio": 0.25,
                        "excluded_module_name_patterns": ["*visual*", "*vision_tower*", "*mtp*"],
                    },
                }

                # For paired K/V-cache formats with exact K/V storage accounting
                constraints = {"effective_bits": 5.4, "cost_model": "kv_cache"}

        quantization_formats: A sequence of quantization format config dictionaries or string names to search for.
            Each config dictionary should be valid as a ``config`` argument in
            :meth:`quantize <modelopt.torch.quantization.model_quant.quantize>`.
            The supported quantization format names are as listed by :attr:`modelopt.torch.quantization.config.choices`.

            Internally we always add "do not quantize" as a choice. Therefore, it is possible that a layer is
            not quantized by any of the quantization formats.

            Custom quantization formats can also be defined and used as a quantization format. This is a  experimental
            feature and the results may not be optimal. Here is an example:

            .. code-block:: python

                INT8_CUSTOM_QUANT_CFG = {
                    "quant_cfg": [
                        {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
                        {
                            "quantizer_name": "*input_quantizer",
                            "cfg": {"num_bits": 8, "axis": None},
                        },
                    ],
                    "algorithm": "smoothquant",
                }

                mtq.auto_quantize(
                    model,
                    constraints,
                    quantization_formats=["INT4_AWQ_CFG", INT8_CUSTOM_QUANT_CFG],
                )

            Internally we always add "do not quantize" as a choice. Therefore, it is possible that a layer is
            not quantized by any of the quantization formats.

            .. note::

                The quantization formats will be applied on a per-layer match basis. The global model level name
                based quantizer attribute setting will be ignored. For example, in ``FP8_DEFAULT_CFG`` quantizer
                configuration the key ``"*lm_head*": {"enable": False}`` disables quantization for the ``lm_head``
                layer. However in ``auto_quantize``, the quantization format for the ``lm_head`` layer will be searched.
                This is because the key ``"*lm_head*"`` sets the quantizer attributes based on the global model level
                name, not per-layer basis. The keys ``"*input_quantizer"``, ``"*weight_quantizer"`` etc. in
                ``FP8_DEFAULT_CFG`` match on a per-layer basis  - hence the corresponding quantizers
                will be set as specified.

            Here is an example `quantization_formats` argument:

             .. code-block:: python

                # A valid `quantization_formats` argument
                # This will search for the best per-layer quantization from FP8, W4A8_AWQ_BETA_CFG or No quantization
                quantization_formats = [mtq.FP8_DEFAULT_CFG, mtq.W4A8_AWQ_BETA_CFG]

        data_loader: An iterator that yields data that is to be used for calibrating quantized layers and estimating
            ``auto_quantize`` scores.
        forward_step: A callable that takes the model and a batch of data from ``data_loader`` as input, forwards
            the data through the model and returns the model output.
            This is a required argument.

            Here is an example for a valid ``forward_step``:

            .. code-block:: python

                # Takes the model and a batch of data as input and returns the model output
                def forward_step(model, batch) -> torch.Tensor:
                    output = model(batch)
                    return output

        loss_func: (Optional) A callable that takes the model output and the batch of data as input and computes the
            loss. The model output is the output given by ``forward_step``. `.backward()` will be called on the loss.

            Here is an example for a valid ``loss_func``:

            .. code-block:: python

                # Takes the model output and a batch of data as input and returns the loss
                def loss_func(output, batch) -> torch.Tensor:
                    ...
                    return loss


                # loss should be a scalar tensor such that loss.backward() can be called
                loss = loss_func(output, batch)
                loss.backward()

            If this argument is not provided, ``forward_backward_step`` should be provided.

        forward_backward_step: (Optional) A callable that takes batch of data from ``data_loader``, forwards it
            through the model, computes the loss and runs backward on the loss.

            Here is an example for a valid ``forward_backward_step`` argument:

            .. code-block:: python

                # Takes the model and a batch of data as input and runs forward and backward pass
                def forward_backward_step(model, batch) -> None:
                    output = model(batch)
                    loss = my_loss_func(output, batch)
                    run_custom_backward(loss)

            If this argument is not provided, ``loss_func`` should be provided.

        disabled_layers: (Optional) One or a list of wildcard strings to disable quantization for the layers. Example:

            .. code-block:: python

                disabled_layers = "*lm_head*"
                disabled_layers = ["*lm_head*", "*mlp*"]

        num_calib_steps: Number of batches to use for calibrating each candidate quantization format. Suggested value
            is 512.
        num_score_steps: Number of batches to use for estimating ``auto_quantize`` scores. Suggested value is 128.
            A higher value could increase the time taken for performing ``auto_quantize``; reducing it speeds up the
            sensitivity score estimation phase and typically affects accuracy less than lowering ``num_calib_steps``.
        verbose: If True, prints the search progress/intermediate results.
        method: Method to use for estimating sensitivity loss, either as a string or a dictionary
            whose ``"method"`` entry selects the method and whose remaining entries configure it.
            Higher loss indicates greater sensitivity to quantization. Options are ``"gradient"``
            (default; uses gradient-based loss estimation, linear programming search, and requires
            ``loss_func`` or ``forward_backward_step``), ``"kl_div"`` (uses KL divergence between
            unquantized and quantized outputs, relies on threshold-based binary search, and only
            requires ``forward_step`` returning logits. Its ``"context_quant_level"`` option sets
            the format the other searched groups take while one group's candidates are scored:
            ``None`` (default) leaves them unquantized, ``"lowest"`` puts each at its lowest-bit
            format, and an int ``k`` at its ``k``-th quantized format from the lowest, counting
            from 0 (so ``0`` is ``"lowest"``), not counting BF16 and capped at the highest. With
            such a context, every candidate, BF16 included, is measured in it and the search uses
            linear programming, e.g. ``{"method": "kl_div", "context_quant_level": "lowest"}``),
            and ``"aumann_shapley"`` (path-integral
            damage attributions, calibrated against a directly measured reference point; label-free
            like ``"kl_div"``, and additionally reports a ``predicted_damage`` estimate for the
            selected recipe). For example, use
            ``{"method": "aumann_shapley", "num_path_nodes": 2}`` or
            ``{"method": "aumann_shapley", "max_predicted_damage": 1e-3}``. Scoring passes grow
            with the number of candidate formats and path nodes, not with the number of whole-model
            configurations the search considers -- see
            :mod:`modelopt.torch.quantization._auto_quantize_shapley`.
        checkpoint: (Optional) Path to checkpoint file for saving/restoring auto_quantize search state.
            If the checkpoint file exists, the search state will be restored from it, skipping the
            expensive score estimation step. On several ranks each rank saves and restores a file
            of its own, which a resume needs at the same world size (for the weight search also
            from the same rank, distribution plan, parallel groups and DTensor weight placements,
            and for the KV-cache search after a weight search or quantization quantized routed
            experts sharded expert-parallel, from a rank holding the same experts), or every rank
            refuses it.
            The ranks must search the same layers, with the same arguments, as data, FSDP2 and
            expert parallelism shard them; pipeline-parallel stages, which do not, start over from
            a new path, as the search records no pipeline groups to compare a stage's ranks by. One
            process refuses a weight search's file that a run of several ranks wrote: pass its
            search state and the constraints to :func:`get_auto_quantize_config` to re-solve its
            scores, which a pipeline stage's file holds for its own layers only. So is a file that
            records no layout of a tensor- or expert-parallel DTensor weight's shards, as one written
            before this release, or under a transformers release that loads such weights as plain
            shards, does, refused: start over from a new path, or re-solve its scores as above, with
            the costs it stored, which, in a file written before this release, count a
            tensor-parallel DTensor weight once per rank.
            Weight costs are recomputed from the model on restore (scores are kept), so a
            checkpoint saved before a cost fix solves against the current budget. The cost refresh
            itself does not write the checkpoint; a search may still save it, e.g. to finish
            calibration or scoring, or after solving (``aumann_shapley``, ``cost_model="kv_cache"``).
            The returned search state carries the recomputed costs, so Python callers can finalize
            from it directly. Re-solving a checkpoint saved before the fix without the model
            (:func:`get_auto_quantize_config` with ``constraints``, as HF PTQ's finalize rerun does)
            warns that its costs may be stale; such file-only workflows should rescore into a new
            checkpoint to finalize with corrected costs.
        module_search_spaces: Optional module-specific candidate overrides. Each entry contains
            ``module_name_patterns`` (one or more glob patterns), ``quantization_formats``, and
            optional ``allow_no_quant`` (default True). A matching entry replaces the global
            candidate set for that runtime-grouped decision. Setting ``allow_no_quant=False``
            keeps BF16/no-quant as an internal sensitivity and cost baseline but prevents the
            solver from selecting it. A single candidate with ``allow_no_quant=False`` fixes the
            matching module group to that format while retaining its cost in the effective-bits
            constraint.
        fixed_quantization_config: Optional normal PTQ config applied to modules not matched by
            ``module_search_spaces``. When provided, ``quantization_formats`` must be omitted and
            at least one explicit module search space is required. The fixed baseline remains
            active while searched modules are scored, is calibrated only with its own algorithm,
            and remains part of the effective-bits numerator and denominator. This is one
            integrated AutoQuantize operation, not staged PTQ followed by AutoQuantize.
        format_shard: Optional ``(index, count)`` to calibrate and score only every ``count``-th
            searched format starting at ``index`` (in canonical compression order), so the
            formats can run in ``count`` parallel processes on the same model, data and
            arguments; formats a group holds fixed are calibrated by every shard. Each shard
            saves its scores to ``checkpoint`` without solving; combine the shard checkpoints
            with :func:`merge_auto_quantize_checkpoints` and pass the result as ``checkpoint``
            to solve. Scores are per (group, format), so the merged search is the unsharded
            one. Gradient and KL-divergence methods only.

    Returns: A tuple (model, state_dict) where ``model`` is the searched and quantized model and
        ``state_dict`` contains the history and detailed stats of the search procedure.

    .. note::

        ``auto_quantize`` groups certain layers and restricts the quantization formats for them to be same. For example,
        Q, K, V linear layers belonging to the same transformer layer will have the same quantization format.
        This is to ensure compatibility with TensorRT-LLM which fuses these three linear layers into a single linear
        layer.

        Grouping rules are defined in :attr:`quant_grouping_rules
        <.algorithms.AutoQuantizeSearcher.quant_grouping_rules>`.
        Each rule can be either a regex pattern or a callable function.

        - **Regex patterns**: The first captured group (e.g.,
          ``pattern.match(name).group(1)``) determines the group key.
          Layers with the same group key share the same quantization format.
        - **Functions**: Should take a module name and return a group key
          (or ``None`` if the rule doesn't apply).

        Example regex rule: ``r"^(.*?)\.(q_proj|k_proj|v_proj)$"`` groups the
        `q_proj`, `k_proj`, `v_proj` layers belonging to the same transformer layer.

        You can customize the rules as needed:

        .. code-block:: python

            from modelopt.torch.quantization.algorithms import AutoQuantizeSearcher

            # Add a regex rule to group layers in the same `mlp` module
            AutoQuantizeSearcher.quant_grouping_rules.append(r"^(.*?)\.mlp")

            # Or add a function rule for custom logic
            AutoQuantizeSearcher.quant_grouping_rules.append(
                lambda name: name.rsplit(".", 1)[0] if "expert" in name else None
            )

            # Perform `auto_quantize`
            model, state_dict = auto_quantize(model, ...)

    .. note::

        On a model distributed over several ranks -- data-parallel, FSDP2-sharded, or with its
        routed experts sharded expert-parallel as
        :func:`~modelopt.torch.utils.plugins.model_load_utils.load_pretrained` loads one -- every
        rank calls ``auto_quantize`` on its own share of the data, and must run the same number of
        calibration and scoring batches. On a model ``load_pretrained`` distributed, pass
        ``quantization_formats``: the default's NVFP4 AWQ-Lite candidate keeps its calibration on
        each rank, which such a model refuses, as it refuses imatrix candidates and a format whose
        activation quantizers use a static bias; routed experts sharded expert-parallel refuse GPTQ
        candidates too, which rewrite weights, and static input scales shaped by the tokens routing
        sends them (per token, or in static blocks). A per-channel scale of their inputs needs every
        rank's experts to receive calibration tokens. A search over several processes
        refuses a layerwise ``checkpoint_dir``, which layerwise calibration keeps only in one
        process: ``checkpoint`` resumes the search. The scores are summed over the ranks, so every
        rank picks the same formats. In our tests, where each candidate's calibration synced its
        statistics over the ranks, those matched what one process picks scoring every rank's
        batches as they are, with the same loss, except where the order of floating-point sums
        tipped a near tie, but that is not guaranteed: under expert parallelism a dynamic
        activation scale covers the tokens the all-to-all pools from several ranks, and a process
        that batches the data otherwise, or averages its loss over each batch's tokens, can pick
        other formats. Every rank must pass the same arguments, rules and checkpoint files of one
        run, and a model built alike, its modules registered in the same order, as
        ``load_pretrained`` builds it. On an FSDP2 or expert-parallel model the ranks fetch each
        batch together, so a data loader that fails to start or to give a batch, or runs out first,
        on one rank fails every rank. One rank's non-finite gradients fail every rank, on an FSDP2
        or expert-parallel model at the next step and otherwise once all have scored. Several of the
        search's checks, e.g. of a pipeline stage's budget, also refuse it on every rank when one
        rank fails them. Other failures on one rank, e.g. out of memory in a forward or backward,
        leave the others waiting, in that step's collectives or the search's next one, for the
        launcher (torchrun) to tear the job down.

    .. note::

        The ``auto_quantize`` API and algorithm is experimental and subject to change. ``auto_quantize`` searched models
        might not be readily deployable to TensorRT-LLM yet.

    """
    if quantization_formats is not None:
        if isinstance(quantization_formats, str) or not isinstance(quantization_formats, Sequence):
            raise TypeError("`quantization_formats` must be a sequence of formats.")
        quantization_formats = list(quantization_formats)
    plan = dist.recorded_distribution_plan(model)
    with dist.fail_together("Validate quantization configuration"):
        _refuse_a_malformed_variable()

    method_name, method_config = _parse_auto_quantize_method(method)
    is_kv_search = constraints is not None and constraints.get("cost_model") == COST_MODEL_KV_CACHE
    if is_kv_search and format_shard is not None:
        raise ValueError("format_shard is not supported for KV-cache AutoQuantize.")
    if is_kv_search:
        assert constraints is not None
        assert quantization_formats is not None
        if method_config:
            raise ValueError("cost_model='kv_cache' does not accept method-specific options.")
        return _auto_quantize_kv_cache(
            model,
            constraints,
            quantization_formats,
            data_loader=data_loader,
            forward_step=forward_step,
            loss_func=loss_func,
            forward_backward_step=forward_backward_step,
            disabled_layers=disabled_layers,
            num_calib_steps=num_calib_steps,
            num_score_steps=num_score_steps,
            verbose=verbose,
            method=method_name,
            checkpoint=checkpoint,
            module_search_spaces=module_search_spaces,
            fixed_quantization_config=fixed_quantization_config,
        )

    method_name = method_name or "gradient"

    (
        processed_quantization_formats,
        processed_module_search_spaces,
        processed_fixed_quantization_config,
    ) = _process_search_space(quantization_formats, module_search_spaces, fixed_quantization_config)

    all_processed_formats = [
        *processed_quantization_formats,
        *([processed_fixed_quantization_config] if processed_fixed_quantization_config else []),
        *(
            quant_format
            for search_space in processed_module_search_spaces
            for quant_format in search_space["quantization_formats"]
        ),
    ]
    rewrites_weights = any(
        _rewrites_weights(QuantRecipe(cfg, name=name)) for cfg, name in all_processed_formats
    )
    configures_static_bias = any(
        _configures_static_bias(QuantRecipe(cfg, name=name)) for cfg, name in all_processed_formats
    )
    for quant_cfg, name in all_processed_formats:
        recipe = QuantRecipe(quant_cfg, name=name)
        algo = recipe.config.algorithm
        if unsupported := _algorithm_methods(algo) - _AUTO_QUANTIZE_SUPPORTED_ALGORITHMS:
            algo_method = ", ".join(sorted(map(str, unsupported)))
            raise ValueError(
                f"Algorithm '{algo_method}' in '{name}' is not supported by auto_quantize yet. "
                "Please run auto_quantize with 'max' or 'mse' calibration and use "
                "get_auto_quantize_config() to obtain a config for mtq.quantize()."
            )
        # Every candidate, before the search calibrates any: calibrate() would refuse mid-search.
        _refuse_awq_on_a_sharded_fsdp2_model(model, algo, candidate=name)
        _refuse_layerwise_dirs(recipe, rewrites_weights)

    # Select the appropriate searcher based on method
    if method_name not in AUTO_QUANTIZE_SEARCHERS:
        raise ValueError(
            f"Invalid method: {method_name}. Valid options are {sorted(AUTO_QUANTIZE_SEARCHERS)}."
        )
    searcher = AUTO_QUANTIZE_SEARCHERS[method_name]()

    search_config = {
        "quantization_formats": processed_quantization_formats,
        "fixed_quantization_config": processed_fixed_quantization_config,
        "module_search_spaces": processed_module_search_spaces,
        "data_loader": data_loader,
        "forward_step": forward_step,
        "loss_func": loss_func,
        "forward_backward_step": forward_backward_step,
        "num_calib_steps": num_calib_steps,
        "num_score_steps": num_score_steps,
        "disabled_layers": disabled_layers,
        "verbose": verbose,
        "checkpoint": checkpoint,
        "format_shard": format_shard,
    }
    if method_config:
        # Only the selected method's declared options are accepted; core inputs (loaders,
        # steps, checkpoint, ...) cannot be overridden here.
        invalid = set(method_config) - searcher.method_config_keys
        if invalid:
            raise ValueError(
                f"Invalid options {sorted(invalid)} for method={method_name!r}. "
                f"Supported options: {sorted(searcher.method_config_keys)}."
            )
        search_config.update(method_config)
    # Validate the full search config (including method-option values and cross-field
    # consistency with the constraints) before the model is converted, so a rejected
    # configuration leaves the model untouched. The searcher re-sanitizes the
    # already-sanitized config inside search(), which is a no-op.
    search_config = searcher.sanitize_search_config(search_config)

    ep_mesh = None

    def check_setup() -> tuple[tuple | None, _ExpertMesh | None]:
        nonlocal ep_mesh
        # Every candidate, before the search calibrates any: the groups each rank's routed experts
        # name are that rank's own.
        for quant_cfg, name in all_processed_formats:
            _refuse_unsupported_distributed_calibration(
                model, QuantRecipe(quant_cfg, name=name).config.algorithm
            )
        # Before anything converts the model: an expert-parallel plan without its mesh raises here.
        ep_mesh = (
            expert_parallel_mesh(model) if plan is not None and plan.is_expert_parallel else None
        )
        mesh = _expert_parallel_mesh_of(model, ep_mesh) if ep_mesh is not None else None
        # The all-to-all forward reads each rank's experts along their first dim.
        if ep_mesh is not None and not all(_routed_expert_dtensors(model).values()):
            raise NotImplementedError(
                "Expert-parallel AutoQuantize supports routed experts sharded on their first dim, "
                "the experts', over their expert-parallel group, as load_pretrained loads them; "
                "this rank holds one sharded otherwise."
            )
        return _plan_signature(model), mesh

    # Each rank checks its candidates' calibrations, its plan and its experts' mesh in one
    # collective: a rank refusing alone, e.g. one missing the mesh or whose experts name other
    # groups, would leave the others waiting in the search.
    if dist.is_distributed_run():
        dist.all_reduce("AutoQuantize setup", check_setup, _refuse_unlike_meshes)
    else:
        check_setup()
    search_constraints = cast("ConstraintsDict", constraints or {})
    searcher.validate_search_input(search_constraints, search_config, model)

    # A weight-rewriting candidate's refusals need the converted quantizers to tell which weights it
    # rewrites, as do a format shard's check of its count against the searched formats, a static
    # bias's refusal on several ranks, of whether an enabled quantizer uses it, an
    # expert-parallel search's refusal of the experts' input scales the routed tokens shape, and a
    # resumed file's checks against the search groups. A failure in those checks then hands back the
    # unconverted modules, so the caller can retry on the same model, which a converted model would
    # refuse. The saved modules hold every weight conversion replaces (HF Conv1D's), so other
    # searches save none and the searcher drops them once those checks pass.
    if (
        rewrites_weights
        or format_shard is not None
        or configures_static_bias
        or searcher._preloaded_state
        or (plan is not None and plan.is_expert_parallel)
    ):
        searcher.restore_unconverted = _save_module_attributes(model)
    # Calibration turns pre-quant-scale folding off for the whole process. Hand back the policy
    # found here on every exit, also after a failure while scoring, so later calibrations fold.
    folding_pqs_to_weights = model_calib._ENABLE_FOLDING_PQS_TO_WEIGHTS
    try:
        model = apply_mode(
            model,
            mode="auto_quantize",
            registry=QuantizeModeRegistry,
            mode_kwargs=(
                {"_post_fc2": bool(searcher._preloaded_state.get("moe_router_weight_after_fc2"))}
                if searcher._preloaded_state
                else None
            ),
        )
        # Quantizer insertion dropped the routed experts' all-to-all forwards, which the search's
        # calibration and scoring forwards need.
        dist.reinstall_a2a_forwards(model, ep_mesh)
        # Disable all quantizers; AutoQuantize will enable the needed ones
        set_quantizer_by_cfg(model, [{"quantizer_name": "*", "enable": False}])
        if processed_fixed_quantization_config is not None:
            fixed_cfg, fixed_name = processed_fixed_quantization_config
            fixed_recipe = QuantRecipe(fixed_cfg, name=fixed_name)
            set_quantizer_by_cfg(model, fixed_recipe.config.quant_cfg)
        # Every rank joined the setup collective above, and calibrates the same formats in step.
        with model_calib._every_rank_calibrating():
            searcher.search(model, search_constraints, config=search_config)
    except BaseException:
        if searcher.restore_unconverted is not None:
            searcher.restore_unconverted()
        raise
    finally:
        model_calib._ENABLE_FOLDING_PQS_TO_WEIGHTS = folding_pqs_to_weights

    # The rank that wrote a checkpoint, its parallel layout and the search's ID mark its files, not
    # the search's result, which every rank returns alike but for its own calibrations.
    search_state = searcher.state_dict()
    for key in ("checkpoint_rank", "parallel_layout", "search_id"):
        search_state.pop(key, None)
    return model, search_state


def merge_auto_quantize_checkpoints(shard_checkpoints: Sequence[str], checkpoint: str) -> None:
    """Combine the checkpoints of every ``format_shard`` of one search into one checkpoint.

    Pass ``checkpoint`` to :func:`auto_quantize` with the shards' other arguments (and no
    ``format_shard``) to restore every format's calibration and scores and solve. The shard files
    are memory-mapped on the CPU, so any host can merge them, and the restore moves each
    calibration onto the model's devices. Under distributed scoring, merge each rank's files
    separately. Shards that recorded different search setups (formats, groups, method, scoring
    options such as the KL context, cost, or calibration and scoring step counts) are refused;
    running every shard on the same weights
    and batches is up to the caller.

    Args:
        shard_checkpoints: The checkpoint file of each shard ``0..count-1``, in any order.
        checkpoint: Output file; must not exist.
    """
    if os.path.exists(checkpoint):
        raise FileExistsError(f"{checkpoint} exists; merge into a new checkpoint file.")
    merged = merge_auto_quantize_shards(
        [safe_load(path, map_location="cpu", mmap=True) for path in shard_checkpoints]
    )
    os.makedirs(os.path.dirname(checkpoint) or ".", exist_ok=True)
    # Created exclusively: a file that appeared since the check is refused, not overwritten.
    f = open(checkpoint, "xb")
    try:
        with f:
            safe_save(merged, f)
    except BaseException:
        os.unlink(checkpoint)  # only this call's partial file, so the merge can be retried
        raise


def get_auto_quantize_config(search_state, constraints=None, verbose=False, algorithm=None):
    """Build a flat quant config from auto_quantize search_state.

    Re-solves for ``constraints`` if provided, otherwise uses the stored best recipe.

    Args:
        search_state: The state dict returned by :func:`auto_quantize`. Its scores pick formats
            for the layers it scored alone, a pipeline-parallel rank's its own stage's; the config
            also carries the fixed configuration's patterns and the picked formats' own, such as
            K/V-cache ones, which can match modules outside them.
        constraints: Optional dict, e.g. ``{"effective_bits": 5.5}``, to re-solve for a
            different target without re-running calibration or scoring.
        verbose: If True, prints the per-layer recipe assignments.
        algorithm: Calibration algorithm of the returned config (default ``"max"``). A layerwise
            algorithm such as sequential GPTQ belongs here rather than in the search: the search
            scores each layer on its own, while sequential GPTQ makes each layer depend on the
            formats chosen before it, so it runs once the per-layer formats are frozen, on a
            fresh model with the source weights.

    Returns:
        A config dict suitable for :func:`quantize`.

    Example:

        .. code-block:: python

            model, search_state = mtq.auto_quantize(model, ...)

            # Re-solve for a different effective_bits target (cheap, no GPU needed)
            config = mtq.get_auto_quantize_config(search_state, {"effective_bits": 5.5})

            # Or use the original result
            config = mtq.get_auto_quantize_config(search_state)

            # Reuse on the same model (e.g. run a longer calibration pass)
            model = mtq.quantize(model, config, forward_loop=calibrate_loop)

            # Or apply the same/customized config on a fresh model instance
            # fresh_model = load_model(...)
            # fresh_model = mtq.quantize(fresh_model, config, forward_loop=calibrate_loop)

            # Freeze the formats, then run sequential GPTQ on the source weights
            config = mtq.get_auto_quantize_config(
                search_state, algorithm={"method": "gptq", "layerwise": {"enable": True}}
            )
            fresh_model = mtq.quantize(load_model(...), config, forward_loop=calibrate_loop)
    """
    if search_state.get("cost_model") == COST_MODEL_KV_CACHE:
        if algorithm is not None:
            raise ValueError("KV-cache AutoQuantize configs carry no calibration algorithm.")
        return get_kv_cache_auto_quantize_config(search_state, constraints, verbose=verbose)
    return _get_auto_quantize_config(
        search_state, constraints, verbose=verbose, algorithm=algorithm
    )


def disable_quantizer(model: nn.Module, wildcard_or_filter_func: str | Callable):
    """Disable quantizer by wildcard or filter function."""
    set_quantizer_attributes_partial(model, wildcard_or_filter_func, {"enable": False})


def enable_quantizer(model: nn.Module, wildcard_or_filter_func: str | Callable):
    """Enable quantizer by wildcard or filter function."""
    set_quantizer_attributes_partial(model, wildcard_or_filter_func, {"enable": True})


@atomic_print
def print_quant_summary(model: nn.Module, output_dir: str | None = None):
    """Print summary of all quantizer modules in the model."""
    lines = [
        f"{name:80} {mod}"
        for name, mod in model.named_modules()
        if isinstance(mod, TensorQuantizer)
    ]
    lines.append(f"{len(lines)} TensorQuantizers found in model")

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, ".quant_summary.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\033[1mQuant summary saved to {path}\033[0m")
    else:
        print("\n".join(lines))


def fold_weight(model: nn.Module, keep_attrs: bool = False):
    """Fold weight quantizer for fast evaluation.

    Any weight-quantizer rotation is folded into the weights and disabled so subsequent
    forwards do not re-rotate the already-folded weights.
    """
    _validate_fold_weights(model)
    for name, module in model.named_modules():
        if isinstance(module, QuantModule):
            module.fold_weight(keep_attrs)


def _validate_fold_weights(model: nn.Module) -> None:
    """Refuse a model any of whose modules cannot fold, before anything reads or changes weights."""
    for module in model.modules():
        if isinstance(module, QuantModule):
            module._validate_fold_weight()


@torch.no_grad()
def initialize_qdq_weights(model: nn.Module) -> nn.Module:
    """Initialize floating latent weights from their configured fake-quantized values.

    Call once in the PTQ pipeline after calibration/restoration and before saving an
    uncompressed checkpoint for QAD. Quantizers, calibration buffers, parameter objects
    and dtypes are retained.
    Pre-scales and rotations are inverted before storing values, so subsequent forwards
    continue to apply those transforms exactly once. This is initialization, not folding:
    quantizers remain enabled. Uses already-restored calibration state without rerunning
    calibration or GPTQ. Never call on a resumed training checkpoint. GGML IQ PTQ pins its
    initial super-block scales for QAD; local scale indices, codes and signs can still change.
    Existing GPTQ/imatrix scales and importance buffers are preserved.
    Other dynamic quantizers and low-precision inverse transforms can change the effective weight;
    this API does not guarantee bitwise-identical forwards.

    Args:
        model: Calibrated fake-quantized model with uncompressed floating weights.
    """
    if not is_quantized(model):
        raise ValueError("Weight initialization requires a calibrated fake-quantized model.")
    if has_quant_lora(model):
        raise ValueError("Weight initialization requires an adapter-free model.")
    if any(isinstance(module, FSDPModule) for module in model.modules()):
        raise ValueError("Initialize quantized weights before FSDP wrapping.")
    # Deferred: GGML backend registration imports the quantization API.
    from .ggml.common import pinned_packed_weight

    seen = {}
    storage_ranges = {}
    initialization_owners = {}
    for module in model.modules():
        uses = (
            list(module.iter_weights_for_calibration()) if isinstance(module, QuantModule) else []
        )
        parameters = list(module.named_parameters(recurse=False, remove_duplicate=False))
        parameter_uses = Counter(id(parameter) for _, parameter in parameters)
        weight_names = set(weight_attr_names(module)) if isinstance(module, QuantModule) else set()
        weight_ids = {id(weight) for weight, _ in uses}
        # Fused views are represented by their weight attributes; grouped weights by identity.
        uses.extend(
            (parameter, None)
            for name, parameter in parameters
            if name not in weight_names
            and (id(parameter) not in weight_ids or parameter_uses[id(parameter)] > 1)
        )
        validated = False
        for weight, quantizer in uses:
            members = (
                module._initialization_members(quantizer) if isinstance(module, QuantModule) else ()
            )
            selected = isinstance(module, QuantModule) and module._is_selected_for_initialization(
                weight, quantizer
            )
            if selected and not validated:
                module._validate_fold_weight()
                validated = True
            if (
                isinstance(weight, QTensorWrapper)
                or not weight.is_floating_point()
                or weight.is_meta
            ):
                if selected:
                    raise ValueError(
                        "Weight initialization requires materialized floating weights."
                    )
                continue
            for member in members if selected else []:
                if (
                    member.backend == "ggml"
                    and pinned_packed_weight(member, member.num_bits) is None
                ):
                    if len(members) != 1:
                        raise ValueError(
                            "GGML PTQ initialization needs a single quantizer per weight."
                        )
                    owner = QuantModule._weight_initialization_key(weight)
                    if member in initialization_owners and initialization_owners[member] != owner:
                        raise ValueError(
                            "GGML PTQ initialization needs a separate quantizer for each weight."
                        )
                    initialization_owners[member] = owner
                if not member.fake_quant or member._if_calib:
                    raise ValueError(
                        "Restore calibrated fake quantizers before weight initialization."
                    )
                scale = member.pre_quant_scale
                if scale is not None and (
                    scale.is_meta or not bool((torch.isfinite(scale) & (scale != 0)).all())
                ):
                    raise ValueError("Weight pre-quantization scales must be finite and nonzero.")
                if scale is not None:
                    local = weight.to_local() if hasattr(weight, "to_local") else weight
                    try:
                        if torch.broadcast_shapes(local.shape, scale.shape) != local.shape:
                            raise ValueError("Pre-scale broadcasting changes the weight shape.")
                    except RuntimeError as error:
                        raise ValueError("Pre-scale must broadcast to the weight shape.") from error
            if weight.numel():
                key = QuantModule._weight_initialization_key(weight)
                quantizer = quantizer if selected else None
                if key in seen and seen[key] is not quantizer:
                    raise ValueError("A shared weight has incompatible initialization uses.")
                if key not in seen:
                    device, pointer, offset, shape, stride, _ = key
                    start = offset * weight.element_size()
                    end = (
                        offset + sum((size - 1) * step for size, step in zip(shape, stride)) + 1
                    ) * weight.element_size()
                    spans = storage_ranges.setdefault((device, pointer), [])
                    if any(
                        start < high and low < end and (selected or other is not None)
                        for low, high, other in spans
                    ):
                        raise ValueError(
                            "Overlapping weight views cannot be initialized separately."
                        )
                    spans.append((start, end, quantizer))
                seen[key] = quantizer
    with _suspend_weight_cache(model), preserve_quantizer_attributes_context(model):
        initialized = set()
        for module in model.modules():
            if isinstance(module, QuantModule):
                module._initialize_qdq_weights(initialized)
    return model


@contextmanager
def temporarily_fold_weights(
    model: nn.Module,
    snapshot_device: torch.device | str | None = None,
):
    """Temporarily fold fake-quant weights for a frozen inference region.

    Each :class:`QuantModule` performs its normal module-specific ``fold_weight`` operation.
    Fake-quant weights affected by quantization, pre-quant scaling, or rotation and all fake-quant
    runtime states are restored on exit, including after an exception. Weights are restored in
    place so optimizer and distributed references remain valid.

    This context is intended for repeated no-gradient forwards with no optimizer step, such as
    log-probability recomputation over several microbatches. It retains calibration attributes
    while folded; a retained weight ``pre_quant_scale`` is inactive inside the context because its
    value is already baked into the temporary weight. Sharing a weight or weight quantizer across
    multiple :class:`QuantModule` instances and using :class:`SequentialQuantizer` are not
    supported.

    Example::

        with mtq.temporarily_fold_weights(model, snapshot_device="cpu"):
            outputs = model(inputs)

    Args:
        model: Quantized model whose weights will be temporarily folded.
        snapshot_device: Device used to store parameter snapshots. ``None`` keeps each snapshot
            on the parameter's device; ``"cpu"`` avoids the additional accelerator memory.
    """
    # Before the snapshots, which would hold a dequantized copy of every packed weight first.
    _validate_fold_weights(model)
    fold_pairs = []
    for module in model.modules():
        if not isinstance(module, QuantModule):
            continue
        for weight, quantizer in module.iter_weights_for_calibration():
            if not isinstance(weight, torch.Tensor):
                continue
            if isinstance(quantizer, SequentialQuantizer):
                raise NotImplementedError(
                    "temporarily_fold_weights does not support SequentialQuantizer"
                )
            if not isinstance(quantizer, TensorQuantizer) or not quantizer.fake_quant:
                continue
            local_weight = weight.to_local() if hasattr(weight, "to_local") else weight
            fold_pairs.append((local_weight, quantizer))

    weight_snapshots = {}
    for weight, quantizer in fold_pairs:
        if (
            quantizer.is_enabled
            or quantizer.pre_quant_scale is not None
            or quantizer.rotate_is_enabled
        ):
            weight_id = id(weight)
            if weight_id not in weight_snapshots:
                weight_snapshots[weight_id] = (
                    weight,
                    weight.detach().clone()
                    if snapshot_device is None
                    else weight.detach().to(snapshot_device, copy=True),
                )
    with preserve_quantizer_attributes_context(model):
        try:
            fold_weight(model, keep_attrs=True)
            yield
        finally:
            with torch.no_grad():
                for weight, snapshot in weight_snapshots.values():
                    weight.copy_(snapshot)


@torch.no_grad()
def compute_quantization_mse(
    model: nn.Module,
    forward_loop: ForwardLoop,
    wildcards: str | Callable | list[str | Callable] = "*",
) -> dict[str, float]:
    """Compute the mean-squared quantization error for selected quantizers.

    Runs ``forward_loop`` through the model while recording, for every matching
    :class:`TensorQuantizer`, the MSE between the original float tensor and
    its fake-quantized (Q→DQ) counterpart. Values are averaged over all
    calibration batches.

    Args:
        model: A quantized model (output of :func:`quantize`).
        forward_loop: Callable that takes ``model`` and runs data through it.
        wildcards: One or more fnmatch glob patterns (or callable filters)
            matched against :class:`TensorQuantizer` module names in
            ``model.named_modules()``.  Follows the same convention as
            ``quant_cfg`` wildcard keys.  Defaults to ``"*"`` (all quantizers).

    Returns:
        A dict mapping each matched quantizer's fully-qualified name to its
        mean MSE (float).  Quantizers that are disabled or not in fake-quant
        mode are skipped and absent from the output.

    Example::

        mse = mtq.compute_quantization_mse(
            model,
            forward_loop,
            wildcards=["*k_bmm_quantizer", "*v_bmm_quantizer"],
        )
        for name, err in sorted(mse.items()):
            print(f"{name}: {err:.4e}")
    """
    if not isinstance(wildcards, list):
        wildcards = [wildcards]

    def _matches(name: str) -> bool:
        return any(fnmatch.fnmatch(name, w) if isinstance(w, str) else w(name) for w in wildcards)

    accumulators: dict[str, dict] = {}  # name -> {"sum": float, "count": int}
    hooks = []

    for name, module in model.named_modules():
        if not isinstance(module, TensorQuantizer):
            continue
        if not _matches(name):
            continue
        if not (module._if_quant and module._fake_quant) or module._disabled:
            continue
        accumulators[name] = {"sum": 0.0, "count": 0}

        def _make_hook(acc):
            def hook(mod, inp, out):
                original = inp[0].detach().float()
                quantized = out.detach().float()
                acc["sum"] += torch.mean((original - quantized) ** 2).item()
                acc["count"] += 1

            return hook

        hooks.append(module.register_forward_hook(_make_hook(accumulators[name])))

    try:
        forward_loop(model)
    finally:
        for h in hooks:
            h.remove()

    return {
        name: acc["sum"] / acc["count"] for name, acc in accumulators.items() if acc["count"] > 0
    }
