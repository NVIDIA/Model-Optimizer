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

"""Calibration utilities."""

import fnmatch
import itertools
import math
import sys
import time
import warnings
import weakref
from collections import Counter, defaultdict
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from functools import partial
from typing import Any, TypeAlias

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, Shard
from tqdm import tqdm

from modelopt.torch.models import list_all_possible
from modelopt.torch.opt.config import ModeloptBaseConfig
from modelopt.torch.opt.searcher import ForwardLoop
from modelopt.torch.quantization.utils.layerwise_calib import (
    LayerActivationCollector,
    _CheckpointState,
    _OutsideQuantizerCalibrator,
    _reconcile_export_with_resume,
)
from modelopt.torch.utils import (
    clear_cuda_cache,
    get_available_gpu_memory,
    print_rank_0,
    warn_rank_0,
)
from modelopt.torch.utils.distributed import (
    DistributedProcessGroup,
    ParallelState,
    allgather,
    fail_together,
    is_master,
    recorded_distribution_plan,
)
from modelopt.torch.utils.distributed import is_initialized as dist_is_initialized
from modelopt.torch.utils.distributed import size as dist_size
from modelopt.torch.utils.network import bind_forward_method, unpatch_forward_method

from .calib import MseCalibrator, NVFP4ActHeadroomCalibrator, NVFP4MSECalibrator, _Calibrator
from .conversion import create_and_replace_svdquant_linear_on_the_fly, set_quantizer_by_cfg_context
from .nn import (
    AnyQuantizer,
    GroupedQuantizer,
    QuantModule,
    SequentialQuantizer,
    StaticBlockScaleQuantizer,
    TensorQuantizer,
)
from .nn.modules.tensor_quantizer import _collective_device
from .prq.backend import is_prq_quantizer
from .utils import (
    SHARED_PATTERNS,
    ModuleNames,
    SharedWeightGlobalAmaxState,
    disable_calib,
    enable_fake_quant,
    enable_quant,
    enable_weight_access_and_writeback,
    find_shared_input_groups,
    is_quantized_column_parallel_linear,
    is_quantized_linear,
    is_quantized_parallel_linear,
    is_quantized_row_parallel_linear,
    module_name_maps,
    persistent_materialization,
    promote_static_block_weight_quantizers,
    requires_weight_materialization,
)
from .utils.calib_utils import (
    _GPTQ_HELPER_REGISTRY,
    _IMATRIX_ENCODER_REGISTRY,
    _LOCAL_HESSIAN_ENCODER_REGISTRY,
    _WEIGHT_CACHE_POLICY_REGISTRY,
    GPTQHelper,
    bfloat16_hessian_gemm,
    forward_and_gemm_input,
    run_on_each_gpu,
    track_calib_forward_memory,
    update_expert_weights,
)
from .utils.core_utils import (
    _get_accelerate_offload_hook,
    _get_enclosing_fsdp_module,
    _group_ranks,
    has_accelerate_offload,
)
from .utils.moe_router import _router_weighting

__all__ = [
    "CalibratorFactory",
    "awq",
    "layerwise_calibrate",
    "local_hessian_calibrate",
    "lsq",
    "max_calibrate",
    "max_calibrate_with_cache_policies",
    "mse_calibrate",
    "nvfp4_act_headroom_calibrate",
    "smoothquant",
    "svdquant",
]


def _collect_weight_stats(quantizer: nn.Module, weight: torch.Tensor) -> None:
    quantizer(weight)


def _is_calibrated_nvfp4_static(q) -> bool:
    """True iff ``q`` is an enabled NVFP4-static weight quantizer with ``_amax`` set."""
    return (
        isinstance(q, StaticBlockScaleQuantizer)
        and not q._disabled
        and q.is_nvfp4_static
        and getattr(q, "_amax", None) is not None
    )


def _collect_grouped_linears(model: nn.Module) -> list[list[nn.Module]]:
    """Collect name-based sibling groups (Q/K/V, MLA down, gate/up, w1/w3) of calibrated NVFP4-static linears."""
    patterns: tuple[tuple[str, ...], ...] = (
        *_FUSED_HF_NAMED_PROJECTIONS,
        *_FUSED_MCORE_PROJECTIONS,
        *list_all_possible("gate_up_pairs"),
    )
    groups: list[list[nn.Module]] = []
    for parent in model.modules():
        candidates = [[getattr(parent, n, None) for n in names] for names in patterns]
        for children in candidates + _fused_projection_groups(parent):
            members = [
                child
                for child in children
                if child is not None
                and _is_calibrated_nvfp4_static(getattr(child, "weight_quantizer", None))
            ]
            if len(members) >= 2:
                groups.append(members)
    return groups


@torch.no_grad()
def _check_grouped_weight_global_amax_synced(model: nn.Module) -> None:
    """Verify shared NVFP4 state unified each name-based fusible group's weight global_amax.

    The default name-based grouping (Q/K/V, gate/up, w1/w3) is kept here as a *check*
    rather than performed: after attach/populate/promote, the promoted static-NVFP4 weight
    quantizers in each name group must already share one ``global_amax``. This catches the
    SharedWeightGlobalAmaxState path failing to form or sync a group it should have (e.g. a
    default-pattern regression, or an architecture the regexes miss)
    before the MSE per-block search — computed against ``global_amax`` — bakes in the
    inconsistency. Run only when the default patterns are in effect (custom
    ``shared_states`` may intentionally group differently). Members whose ``global_amax``
    is not materialized (``None``/meta, e.g. an ``init_empty_weights`` model) are skipped.
    """
    for group in _collect_grouped_linears(model):
        amaxes = [m.weight_quantizer.global_amax for m in group]
        amaxes = [a for a in amaxes if a is not None and not a.is_meta]
        if len(amaxes) < 2:
            continue
        ref = amaxes[0]
        assert all(torch.equal(a, ref) for a in amaxes), (
            "A fusible sibling group (e.g. q/k/v, gate/up or MLA down-projections) was not "
            "unified to a shared weight global_amax; SharedWeightGlobalAmaxState failed to sync "
            "it, so the per-block MSE scales would be inconsistent across the group."
        )


# Megatron-Core projections vLLM and TRT-LLM fuse into one GEMM with one scale per tensor: MLA's
# down-projections (``fused_qkv_a_proj``) and DeepSeek-V4's (``fused_wqa_wkv``).
_FUSED_MCORE_PROJECTIONS = (
    ("linear_q_down_proj", "linear_kv_down_proj"),
    ("linear_q_down_proj", "linear_kv_proj"),
)
# HF-named projections deployments fuse, for Megatron-Core modules that keep HF names (e.g. Kimi K3's
# MLA and KDA). HF models get the same ranges at export, which fuses every group sharing an input.
_FUSED_HF_NAMED_PROJECTIONS = (("q_a_proj", "kv_a_proj_with_mqa"), ("q_proj", "k_proj", "v_proj"))
# Kimi K3 also fuses its gates with them (vLLM's ``fused_qkv_a_g_proj`` and ``in_proj_qkvgfab``).
_FUSED_HF_NAMED_GATED_PROJECTIONS = (
    ("q_a_proj", "kv_a_proj_with_mqa", "g_proj"),
    ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj"),
)


def _fused_projection_groups(module: nn.Module) -> list[list[nn.Module]]:
    # Without Megatron imported no module can be a MegatronModule, so HF-only runs don't import it.
    megatron_module = getattr(
        sys.modules.get("megatron.core.transformer.module"), "MegatronModule", None
    )
    is_megatron = megatron_module is not None and isinstance(module, megatron_module)
    fused_names = _FUSED_MCORE_PROJECTIONS
    if is_megatron:
        fused_names += _FUSED_HF_NAMED_PROJECTIONS + _FUSED_HF_NAMED_GATED_PROJECTIONS
    groups = [[getattr(module, name, None) for name in names] for names in fused_names]
    return [members for members in groups if all(member is not None for member in members)]


@torch.no_grad()
def _sync_fused_projection_amax(model: torch.nn.Module) -> None:
    """Give Megatron-Core projections deployments fuse one per-tensor input and weight range each.

    Static NVFP4 weights share their global range in :func:`_sync_fused_projection_global_amax`.
    """
    for module in model.modules():
        for members, quantizer_name in itertools.product(
            _fused_projection_groups(module), ("input_quantizer", "weight_quantizer")
        ):
            quantizers = []
            for member in members:
                quantizer = getattr(member, quantizer_name, None)
                # W4A8 keeps its per-tensor FP8 range in the last quantizer.
                if isinstance(quantizer, SequentialQuantizer):
                    quantizer = quantizer[-1]
                amax = getattr(quantizer, "_amax", None)
                if (
                    quantizer is None
                    or not quantizer.is_enabled
                    or amax is None
                    or amax.numel() != 1
                ):
                    break
                quantizers.append((quantizer, amax))
            else:
                shared = torch.stack([amax.float().reshape(()) for _, amax in quantizers]).max()
                for quantizer, amax in quantizers:
                    quantizer.amax = shared.to(amax).reshape(amax.shape)


@torch.no_grad()
def _sync_fused_projection_global_amax(model: nn.Module) -> None:
    """Give the static NVFP4 weights of each Megatron-Core fused group one global range.

    ``SHARED_PATTERNS`` already ties the q/k/v and MLA down-projection groups. Name patterns can't
    add Kimi K3's ``g_proj``, which KDA fuses with q/k/v and MLA with q_a/kv_a, so this widens those
    groups in place, keeping the existing ties.
    """
    for module in model.modules():
        for members in _fused_projection_groups(module):
            quantizers = [
                member.weight_quantizer
                for member in members
                if _is_calibrated_nvfp4_static(getattr(member, "weight_quantizer", None))
                and member.weight_quantizer.global_amax is not None
                and not member.weight_quantizer.global_amax.is_meta
            ]
            if len(quantizers) < 2:
                continue
            shared = torch.stack([q.global_amax.float().reshape(()) for q in quantizers]).max()
            for quantizer in quantizers:
                quantizer.global_amax = shared


def _finalize_with_shared_state(model: nn.Module, weight_patterns: list[str]) -> None:
    """Finalize calibrated static quantizers and attached shared state.

    Aggregates each fusible group's shared weight ``global_amax`` and promotes it onto the
    member NVFP4-static quantizers, so siblings read the unified value instead of their own
    ``_amax``. Promotes static-block weight quantizers after their ``_amax`` is final. Under
    the default patterns, verifies the name groups were actually synced. Call once ``_amax``
    is final: single-process, or after the distributed amax sync.
    """
    _sync_fused_projection_amax(model)
    SharedWeightGlobalAmaxState.populate(model)
    promote_static_block_weight_quantizers(model)
    # Under the default patterns, add the groups they miss and verify the fusible groups were synced.
    if weight_patterns == list(SHARED_PATTERNS):
        _sync_fused_projection_global_amax(model)
        _check_grouped_weight_global_amax_synced(model)


CalibratorFactory: TypeAlias = Callable[
    [torch.Tensor, int | tuple | list | None, Callable[..., torch.Tensor]], _Calibrator
]

_FP8_SWEEP_CALIBRATOR_REGISTRY: dict[str, CalibratorFactory] = {}


def _register_fp8_sweep_calibrator(backend: str, calibrator_factory: CalibratorFactory) -> None:
    """Register a custom calibrator factory for a quantization backend.

    When ``fp8_scale_sweep=True`` is passed to :func:`mse_calibrate`, any weight
    quantizer whose ``backend`` attribute matches a registered key will use the
    corresponding factory instead of the default :class:`MseCalibrator`.

    Args:
        backend: Backend name string (must match ``TensorQuantizer.backend``).
        calibrator_factory: Callable with signature
            ``(amax: Tensor, axis: int | tuple | list | None, quant_func: Callable)``
            that returns a :class:`_Calibrator` instance.
    """
    _FP8_SWEEP_CALIBRATOR_REGISTRY[backend] = calibrator_factory


def _uses_modelopt_fp8_weight_scales(weight_quantizer: TensorQuantizer) -> bool:
    """Whether the internal ModelOpt FP8-scale MSE sweep applies to this quantizer."""
    return weight_quantizer.backend is None and weight_quantizer.is_nvfp4_static


def weight_only_quantize(model: nn.Module):
    """Just quantize the weights of the model."""
    names = module_name_maps(model)
    seen_modules = set()
    for module in names.name_to_module.values():
        if module in seen_modules:
            continue

        if isinstance(module, QuantModule):
            with enable_weight_access_and_writeback(module, model, names):
                for weight, weight_quantizer in module.iter_weights_for_calibration():
                    weight_quantizer(weight)
        seen_modules.add(module)


def _stop_weight_stats_after_weight_pass(model: nn.Module):
    """Stop the weight quantizers collecting statistics once :func:`weight_only_quantize` has run.

    The forward loop feeds them the same weights again, so collecting there would recompute the
    weight statistics for every calibration batch. Their calibrators keep the weight pass's, which
    :func:`finish_stats_collection` loads. Quantizers fed something else in the forward
    (:meth:`QuantModule.iter_weight_quantizers_calibrated_in_forward`) keep collecting, and so do
    those of modules whose weights the pass could not read.
    """
    modules = [module for module in model.modules() if isinstance(module, QuantModule)]
    in_forward = {
        id(leaf)
        for module in modules
        for quantizer in module.iter_weight_quantizers_calibrated_in_forward()
        for leaf in _iter_leaf_quantizers(quantizer)
    }
    for module in modules:
        # A ZeRO-3 partition is empty outside the forward, so the weight pass collected nothing.
        if any(param.numel() == 0 for param in module.parameters(recurse=False)):
            continue
        for quantizer in module.iter_weight_quantizers_for_calibration():
            for leaf in _iter_leaf_quantizers(quantizer):
                if isinstance(leaf, TensorQuantizer) and id(leaf) not in in_forward:
                    leaf.disable_calib()


def _run_and_load_max_stats(model: nn.Module, forward_loop: ForwardLoop | None = None):
    """Run max-stat collection and load collected stats without post-processing."""
    enable_stats_collection(model)
    if forward_loop is None:
        weight_only_quantize(model)
    else:
        forward_loop(model)
    finish_stats_collection(model)


def _has_expert_parallelism(module: nn.Module) -> bool:
    """Check if module has expert parallelism enabled."""
    ps = getattr(module, "parallel_state", None)
    return ps is not None and ps.expert_model_parallel_group.is_initialized()


def _iter_leaf_quantizers(quantizer):
    if isinstance(quantizer, (SequentialQuantizer, GroupedQuantizer)):
        for _q in quantizer:
            yield from _iter_leaf_quantizers(_q)
        return
    yield quantizer


def _quantizer_state_device(module: nn.Module) -> torch.device | None:
    """The device ``module`` keeps its quantizer state on: that of a weight quantizer's amax.

    Every rank calibrates a weight quantizer from the weight itself before any sync, so a rank that
    saw no tokens for ``module`` knows it too. The module's parameters are no guide: under CPU offload
    they rest off the device its quantizer state is kept on.
    """
    for name, child in module.named_children():
        if "weight_quantizer" not in name:
            continue
        for quantizer in child if isinstance(child, nn.ModuleList) else (child,):
            for leaf in _iter_leaf_quantizers(quantizer):
                amax = getattr(leaf, "_amax", None)
                if isinstance(amax, torch.Tensor):
                    return amax.device
    return None


def _check_moe_calibration_complete(quantizer, parallel_state):
    """Raise error if MoE calibration is incomplete across distributed MoE ranks."""
    for leaf_quantizer in _iter_leaf_quantizers(quantizer):
        has_amax = getattr(leaf_quantizer, "_amax", None) is not None
        for group in [
            parallel_state.data_parallel_group,
            parallel_state.expert_model_parallel_group,
            parallel_state.tensor_parallel_group,
        ]:
            if not group.is_initialized():
                continue
            amax_states = DistributedProcessGroup.get_dist_syncd_obj(
                has_amax, group, lambda objs: objs
            )
            if any(amax_states) and not all(amax_states):
                raise RuntimeError(
                    "MoE calibration incomplete: some experts received no tokens during "
                    "calibration. Increase --calib-size to ensure all experts see calibration "
                    "data."
                )


def _is_routed_expert(parent_name: str) -> bool:
    """Routed-expert FQN contains ``experts`` but not ``shared_experts`` (covers SequentialMLP and TEGroupedMLP)."""
    return "experts" in parent_name and "shared_experts" not in parent_name


def _should_sync_amax_across_ep(
    parent_name: str, child_name: str, sync_expert_weight_amax: bool
) -> bool:
    """Skip EP sync for routed-expert weights (per-rank shards differ).

    SequentialMLP opts in via sync_expert_weight_amax.
    """
    if "weight_quantizer" in child_name and _is_routed_expert(parent_name):
        return sync_expert_weight_amax
    return True


def _needs_activation_forward_for_max_calib(model: nn.Module) -> bool:
    """Return True if any enabled quantizer still needs a calibration forward pass.

    Weight quantizers are calibrated directly on the weight tensors by
    :func:`weight_only_quantize`, so they never need the data forward. An activation-side
    quantizer (input/output/BMM) needs it when it collects data-driven statistics during the
    forward, which :func:`finish_stats_collection` does in two ways:

    - **amax**: loaded for a quantizer that has a calibrator and is not dynamic (top-level
      ``type: dynamic``), MX (MXFP4/MXFP8, whose E8M0 per-block scales are dynamic and which
      carry no per-tensor amax), or pinned to a constant amax
      (``use_constant_amax`` / ``constant_amax``);
    - **static bias**: loaded for a quantizer with a static ``bias_calibrator``. Constant-amax
      quantizers are exempted from calibration entirely (they ``continue`` before the bias
      block), so only non-constant quantizers with a static bias need the forward for it.

    When this returns False (e.g. an experts-only recipe whose activation quantizers all use
    ``constant_amax``), the calibration forward can be skipped entirely and only weight
    calibration is performed.
    """
    for name, module in model.named_modules():
        if not isinstance(module, TensorQuantizer) or module._disabled:
            continue
        # Weight quantizers (incl. SequentialQuantizer stages named ``weight_quantizer.<i>``)
        # are calibrated on the weight tensor directly, not via the data forward.
        if any(
            part.endswith(("weight_quantizer", "weight_quantizers")) for part in name.split(".")
        ):
            continue

        is_constant = (
            module._use_constant_amax or getattr(module, "_constant_amax", None) is not None
        )

        # A static bias calibrator collects data during the forward. Constant-amax quantizers
        # skip bias calibration, so only non-constant quantizers with a static bias need it.
        if not is_constant and module.bias_calibrator is not None and module.bias_type == "static":
            return True

        # amax is data-driven only for a calibrated, non-dynamic, non-MX, non-constant quantizer.
        if is_constant or module._dynamic or module.is_mx_format:
            continue
        if getattr(module, "_calibrator", None) is not None:
            return True
    return False


# Whether every rank of the run calibrates in step, which _every_rank_calibrating sets.
_EVERY_RANK_CALIBRATES = False


@contextmanager
def _every_rank_calibrating() -> Generator[None, None, None]:
    """Promise that, within the block, every rank of the run calibrates the model alike and in step.

    As the AutoQuantize search does, whose setup collective every rank joins. On an expert-parallel
    plan, an expert-parallel group's refusal in sharing its experts' input amax then raises on every
    rank. Elsewhere, as for a calibration only some ranks run, each group refuses on its own ranks.
    """
    global _EVERY_RANK_CALIBRATES
    every_rank_calibrates, _EVERY_RANK_CALIBRATES = _EVERY_RANK_CALIBRATES, True
    try:
        yield
    finally:
        _EVERY_RANK_CALIBRATES = every_rank_calibrates


# The modules of each model being calibrated, as they were when its calibration began: _calibrating holds them
# until the calibration returns or raises.
_CALIBRATING: dict[object, weakref.WeakSet] = {}


@contextmanager
def _calibrating(model: nn.Module) -> Generator[None, None, None]:
    """Mark ``model`` as being calibrated for the block, which ends with it even when it raises.

    A forward that only calibration should trigger, such as the MTP head that a model's forward skips, checks
    :func:`_calibration_running` instead of quantizer state that a failed calibration may leave set.
    """
    key = object()
    _CALIBRATING[key] = weakref.WeakSet(model.modules())
    try:
        yield
    finally:
        del _CALIBRATING[key]


def _calibration_running(module: nn.Module | None = None) -> bool:
    """Whether a calibration (:func:`_calibrating`) is running: of any model, or of one that holds ``module``."""
    if module is None:
        return bool(_CALIBRATING)
    return any(module in modules for modules in tuple(_CALIBRATING.values()))


@torch.no_grad()
def max_calibrate(
    model: nn.Module,
    forward_loop: ForwardLoop | None = None,
    distributed_sync=True,
    sync_expert_weight_amax=False,
    shared_states: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    skip_forward_without_activation_calib: bool = False,
):
    """Calibrate the model using max.

    Args:
        model: Model to be calibrated.
        forward_loop: A callable which takes the model as argument and
            forwards calibration data through the model.
        distributed_sync: Whether to sync input_quantizer amax across distributed processes.
        sync_expert_weight_amax: SequentialMLP only — share one weight amax across all experts
            in a MoE layer (within-rank sync + EP all-reduce when EP>1).
        shared_states: Optional dict keyed by shared-state name. ``"weight_global_amax"`` is
            implemented today and accepts ``{"patterns": [...]}``; omitted patterns use
            ``SHARED_PATTERNS``, while an empty list disables the state.
        skip_forward_without_activation_calib: If True, skip the (potentially expensive)
            ``forward_loop`` when no enabled quantizer needs data-driven activation statistics
            (see :func:`_needs_activation_forward_for_max_calib`). Weight calibration still runs.
            Opted into by the top-level ``max`` path and by GPTQ, imatrix and local Hessian, which
            run their own forward; algorithms that always need activations (MSE, SmoothQuant,
            SVDQuant) call this with the default False.

    See :class:`MaxCalibConfig <modelopt.torch.quantization.config.MaxCalibConfig>` for
    details on the remaining arguments.
    """
    # A previous calibration may have used different groups or ranges.
    for module in model.modules():
        if isinstance(module, TensorQuantizer):
            module._buffers.pop("_fused_amax", None)
    # Discover fusible sibling groups by name regex and attach the (initially empty) shared
    # state up front, so parent-level runtime hooks can be installed by future concrete
    # states. Discovery is structural (a pattern over the module tree), so it needs no
    # ``_amax``; per-member values are aggregated later by
    # SharedWeightGlobalAmaxState.populate, after the forward and any cross-rank ``_amax`` sync.
    weight_patterns = SharedWeightGlobalAmaxState.resolve_patterns(shared_states=shared_states)
    SharedWeightGlobalAmaxState.attach(model, patterns=weight_patterns)

    # Always run weight calibration on the weight tensor directly so every weight
    # quantizer gets ``_amax``, regardless of MoE routing. Downstream algorithms
    # (MSE, AWQ, export) then no longer need to patch in a missing ``_amax``.
    enable_stats_collection(model)
    weight_only_quantize(model)
    _stop_weight_stats_after_weight_pass(model)
    if forward_loop is not None:
        if skip_forward_without_activation_calib and not _needs_activation_forward_for_max_calib(
            model
        ):
            print_rank_0(
                "max_calibrate: all enabled activation quantizers use constant/dynamic amax; "
                "skipping the calibration forward pass (weight-only calibration)."
            )
        else:
            forward_loop(model)
    finish_stats_collection(model)

    # Sync quantizer amax across local experts within each rank (for SequentialMLP)
    for name, module in model.named_modules():
        if hasattr(module, "layer_sync_moe_local_experts_amax"):
            module.layer_sync_moe_local_experts_amax(sync_weight_amax=sync_expert_weight_amax)

    # Fail fast on NVFP4 static-block with TP>1 (sharded_state_dict treats _amax as replicated).
    try:
        from .plugins.megatron import _check_nvfp4_static_tp_supported
    except ImportError:
        pass
    else:
        _check_nvfp4_static_tp_supported(model)

    if not distributed_sync:
        # Single-process: _amax is final.
        _finalize_with_shared_state(model, weight_patterns)
        return

    # Share expert input amax over the expert-parallel group, so experts that received no tokens take
    # the layer's value: a single value (per-tensor, or a dynamic block quantizer's global scale), as a
    # per-channel or static per-block one that some ranks lack raises on every rank instead. Input
    # quantizers only, as expert weight shards differ per rank. Runs before the completeness check
    # below, and only for modules that opt in (``_share_input_amax_across_ep``): Megatron's experts
    # keep main's check-then-sync.
    sharing = [
        module
        for module in model.modules()
        if isinstance(module, QuantModule)
        and getattr(module, "_share_input_amax_across_ep", False)
        and _has_expert_parallelism(module)
    ]

    # A group's refusal, of a per-channel scale some of its ranks lack after routing gave their experts
    # no tokens, would leave the ranks of the other expert-parallel groups waiting in the syncs below:
    # where every rank calibrates in step on an expert-parallel plan, every rank refuses it together.
    # Elsewhere which ranks calibrate together is the caller's to know, as a recorded plan does not.
    plan = recorded_distribution_plan(model)
    every_rank_calibrates = _EVERY_RANK_CALIBRATES and plan is not None and plan.is_expert_parallel
    with fail_together("expert input amax share") if every_rank_calibrates else nullcontext():
        for module in sharing:
            assert module.parallel_state is not None  # _has_expert_parallelism checked it
            ep_group = module.parallel_state.expert_model_parallel_group
            device = _quantizer_state_device(module)
            for child_name, child in module.named_children():
                if isinstance(child, AnyQuantizer) and "input_quantizer" in child_name:
                    for leaf in _iter_leaf_quantizers(child):
                        # Only enabled quantizers, and every rank must agree on which: a quantizer
                        # one rank skips and another syncs pairs mismatched tensors in every later
                        # all_reduce, which NCCL hangs on rather than reporting.
                        if leaf.is_enabled:
                            leaf.sync_amax_across_distributed_group(ep_group, device)

    # Check MoE calibration completeness (after the EP input-amax share above).
    for name, module in model.named_modules():
        if isinstance(module, QuantModule) and _has_expert_parallelism(module):
            for child in module.children():
                if isinstance(child, AnyQuantizer):
                    _check_moe_calibration_complete(child, module.parallel_state)

    def sync_quantizer_amax_across_dp_ep(
        quantizer, parallel_state, parent_name, child_name, device=None
    ):
        """Sync amax across DP (always) and EP (filtered — see _should_sync_amax_across_ep)."""
        if isinstance(quantizer, (SequentialQuantizer, GroupedQuantizer)):
            for _q in quantizer:
                sync_quantizer_amax_across_dp_ep(
                    _q, parallel_state, parent_name, child_name, device
                )
            return
        # A disabled quantizer has nothing to sync, and the config disables it on every rank alike.
        if not quantizer.is_enabled:
            return
        # Do NOT return early on a local None amax: under data-parallel calibration only some ranks may
        # hold one, and a rank that skips a collective its peers join leaves them waiting in it.
        quantizer.sync_amax_across_distributed_group(parallel_state.data_parallel_group, device)
        if _should_sync_amax_across_ep(parent_name, child_name, sync_expert_weight_amax):
            quantizer.sync_amax_across_distributed_group(
                parallel_state.expert_model_parallel_group, device
            )

    # Step 2:Sync amax across data parallelism
    for name, module in model.named_modules():
        if isinstance(module, QuantModule):
            device = _quantizer_state_device(module)
            for child_name, child in module.named_children():
                if isinstance(child, AnyQuantizer):
                    sync_quantizer_amax_across_dp_ep(
                        child, module.parallel_state, name, child_name, device
                    )
    # Step 3: TP sync
    # Objective: the quantization parameters when TP = 8 then changed to TP=4 then back to TP=8 should be the same

    # ColumnParallel: X @ [A_1, A_2] (weights split along Cout)
    #   activations:  TPG should have the same amax if axis in [None, -1]
    #   weights:      TPG should have the same amax if axis in [None, -1] (note: we dont use -1 axis for weights)

    # RowParallel:    [X_1, X_2] @  [A_1
    #                                A_2] (weights split along Cin)
    #   activations:  TPG should have the same amax if axis in [None]
    #   weights:      TPG should have the same amax if axis in [None, 0]

    def sync_quantizer_amax_across_tp(
        quantizer: TensorQuantizer | SequentialQuantizer,
        linear_name: str,
        quantizer_type: str,
        axes_for_sync: list,
        parallel_state: ParallelState,
        device: torch.device | None = None,
    ):
        # Syncing amax across TP for sequential quantizer
        if isinstance(quantizer, (SequentialQuantizer, GroupedQuantizer)):
            for _q in quantizer:
                sync_quantizer_amax_across_tp(
                    _q, linear_name, quantizer_type, axes_for_sync, parallel_state, device
                )
            return
        # sync is not needed for block quantization. Judged alike on every rank: a rank whose forward
        # turned per-channel block sizes into an axis keeps them aside, as that axis reads per-tensor
        # when they span every dimension, and a rank that never ran the forward still holds them.
        if getattr(quantizer, "_consumed_block_sizes", None) is not None:
            return
        block_sizes = quantizer.block_sizes
        if block_sizes is not None:
            if hasattr(quantizer, "_padding"):
                warnings.warn(
                    f"Found block-quantized padded {quantizer_type} for {linear_name}, amax will"
                    " not be synced correctly."
                )
            # Skip amax sync for INT4 / W4A8 block quantization and per-channel block sizes
            # Sync amax for NVFP4 (dynamic per-block, static per-tensor quantized scale)
            per_channel = all(v is None for k, v in block_sizes.items() if isinstance(k, int))
            if per_channel or block_sizes.get("type", "static") != "dynamic":
                return

        # As in the DP/EP sync above: an enabled quantizer is synced on every rank, with or without
        # a local amax, and a disabled one on none, which the config makes the same on every rank.
        if quantizer.axis in axes_for_sync and quantizer.is_enabled:
            quantizer.sync_amax_across_distributed_group(
                parallel_state.tensor_parallel_group, device
            )

    # Step 2: Sync amax across relevant parallelism (such as TP / EP)
    for name, module in model.named_modules():
        if getattr(module, "_parallel_state", None) is None:
            continue
        device = _quantizer_state_device(module)

        if is_quantized_column_parallel_linear(module):
            sync_quantizer_amax_across_tp(
                module.input_quantizer,
                name,
                "input_quantizer",
                axes_for_sync=[None, -1],
                parallel_state=module.parallel_state,
                device=device,
            )
            sync_quantizer_amax_across_tp(
                module.weight_quantizer,
                name,
                "weight_quantizer",
                axes_for_sync=[None, -1],
                parallel_state=module.parallel_state,
                device=device,
            )

        if is_quantized_row_parallel_linear(module):
            sync_quantizer_amax_across_tp(
                module.input_quantizer,
                name,
                "input_quantizer",
                axes_for_sync=[None],
                parallel_state=module.parallel_state,
                device=device,
            )

            sync_quantizer_amax_across_tp(
                module.weight_quantizer,
                name,
                "weight_quantizer",
                axes_for_sync=[None, 0],
                parallel_state=module.parallel_state,
                device=device,
            )

        # KV Cache Quantization
        if hasattr(module, "k_bmm_quantizer") and hasattr(module, "v_bmm_quantizer"):
            # We only support KVCache quantization with scalar per-tensor states for now (NVFP4 & FP8 KV cache)
            # So we should sync amax across DP and TP for these quantizers (DP is already synced from above)
            for quantizer in [module.k_bmm_quantizer, module.v_bmm_quantizer]:
                if isinstance(quantizer, TensorQuantizer) and quantizer.is_enabled:  # as above
                    quantizer.sync_amax_across_distributed_group(
                        module.parallel_state.tensor_parallel_group, device
                    )

    # _amax is now cross-rank consistent across ranks.
    _finalize_with_shared_state(model, weight_patterns)


def _offloaded_by_ancestor(module: nn.Module, names) -> bool:
    """Whether an ancestor's accelerate hook offloads ``module``'s weights with its own.

    Accelerate's ``preload_module_classes`` hooks the parent with ``place_submodules`` and leaves
    the child unhooked.
    """
    parts = names.module_to_name.get(id(module), "").split(".")
    ancestors = [names.name_to_module.get(".".join(parts[:i])) for i in range(len(parts))]
    try:
        hooks = [
            _get_accelerate_offload_hook(getattr(a, "_hf_hook", None), include_suspended=True)
            for a in ancestors
        ]
    except ImportError:
        return False
    return any(getattr(hook, "place_submodules", False) for hook in hooks)


@torch.no_grad()
def max_calibrate_with_cache_policies(
    model: nn.Module, forward_loop: ForwardLoop | None = None, **kwargs
):
    """The ``max`` algorithm: :func:`max_calibrate`, then share fused amaxes and cache policies.

    Each registered :class:`~.utils.calib_utils.WeightCachePolicy` decides which quantizers may cache.
    """
    names = module_name_maps(model)
    target_modules, policies = _encoder_target_modules(names, _WEIGHT_CACHE_POLICY_REGISTRY)
    # A configured PRQ range holds 0, the identity of every max calibration takes (fused projections,
    # MoE experts, expert parallelism), so it neither raises nor takes its peers' range.
    configured = [
        q
        for q in model.modules()
        if is_prq_quantizer(q)
        and q._constant_amax is not None
        and getattr(q, "_amax", None) is not None
    ]
    for quantizer in configured:
        quantizer._amax.zero_()
    try:
        max_calibrate(model, forward_loop, **kwargs)
    finally:
        for quantizer in configured:
            quantizer.amax = float(quantizer._constant_amax)
    _share_weight_amax(model, policies, kwargs.get("shared_states"))
    # A multi-rank job may shard or offload the model after quantizing it (FSDP2, ZeRO), so there
    # only Megatron parallel linears, whose weights stay resident, keep pins.
    multi_rank = dist_is_initialized() and dist_size() > 1
    for _, module in target_modules:
        # ZeRO-3 leaves an empty partition outside the forward.
        resident = not (
            requires_weight_materialization(module, model, names)
            or _get_enclosing_fsdp_module(module, model, names) is not None
            or has_accelerate_offload(module, include_suspended=True)
            or _offloaded_by_ancestor(module, names)
            or any(p.numel() == 0 for p in module.parameters(recurse=False))
            or (multi_rank and not is_quantized_parallel_linear(module))
        )
        for quantizer in module.iter_weight_quantizers_for_calibration():
            if id(quantizer) in policies:
                policies[id(quantizer)].enable_cache(quantizer, resident)


# vLLM fuses Qwen linear attention's in_proj_qkv/in_proj_z and in_proj_a/in_proj_b (shared inputs).
_LINEAR_ATTN_FUSED_PATTERNS = (
    r"(?:(.*)\.)?(?:in_proj_qkv|in_proj_z)",
    r"(?:(.*)\.)?(?:in_proj_a|in_proj_b)",
)
# Cross-attention q reads other states than its k/v, so export fuses k/v alone; listed first to win.
_CROSS_ATTN = r"(.*(?:encoder_attn|cross_?attn|crossattention))"
_CROSS_ATTN_FUSED_PATTERNS = (_CROSS_ATTN + r"\.(?:k_proj|v_proj)", _CROSS_ATTN + r"\.q_proj")


def _share_weight_amax(model: nn.Module, policies, shared_states=None) -> None:
    """Record each fused group's largest weight amax as its quantizers' ``_fused_amax``.

    For policies with ``share_fused_amax``; each quantizer keeps its own ``amax``, and configured
    ranges keep out of the maximum. Groups come from module names only (``SHARED_PATTERNS`` or the
    ``shared_states`` override; the defaults add Qwen linear attention and keep cross-attention q
    apart, as export does), so neither the calibration forward, routing nor rank changes them.
    """
    patterns = SharedWeightGlobalAmaxState.resolve_patterns(shared_states=shared_states)
    if patterns == list(SharedWeightGlobalAmaxState.default_patterns):
        patterns = [*_CROSS_ATTN_FUSED_PATTERNS, *patterns, *_LINEAR_ATTN_FUSED_PATTERNS]
    if not patterns:
        return
    for _, members in find_shared_input_groups(model, patterns=patterns):
        quantizers = [
            quantizer
            for member in members
            if isinstance(quantizer := getattr(member, "weight_quantizer", None), TensorQuantizer)
            and getattr(policies.get(id(quantizer)), "share_fused_amax", False)
            and not (quantizer._use_constant_amax or quantizer._constant_amax is not None)
        ]
        amaxes = [quantizer.amax for quantizer in quantizers]
        if len(quantizers) < 2 or any(a is None or a.numel() != 1 for a in amaxes):
            continue
        device = amaxes[0].device
        shared = torch.stack([a.detach().reshape(()).to(device).float() for a in amaxes]).amax()
        for quantizer, amax in zip(quantizers, amaxes):
            quantizer._set_buffer("_fused_amax", shared.to(amax.device, copy=True).reshape_as(amax))


def _is_nvfp4_dynamic_activation_quantizer(module: nn.Module) -> bool:
    """True for an enabled NVFP4 (E2M1 + E4M3 scale) dynamic-block quantizer leaf.

    These carry their per-tensor global scale in ``_amax`` and are calibrated like plain max
    (the quantizer itself is not ``_dynamic``; only its per-block scales are).
    """
    if not isinstance(module, TensorQuantizer):
        return False
    if getattr(module, "_disabled", False) or getattr(module, "_dynamic", False):
        return False
    block_sizes = module.block_sizes
    return (
        block_sizes is not None
        and block_sizes.get("type", None) == "dynamic"
        and module.num_bits == (2, 1)
        and block_sizes.get("scale_bits", None) == (4, 3)
    )


def _is_nvfp4_dynamic_input_quantizer(name: str, module: nn.Module) -> bool:
    """True for a plain NVFP4 dynamic-block *input* quantizer.

    :class:`SequentialQuantizer` activation quantizers are not supported by this algorithm and
    are rejected in :func:`_swap_in_nvfp4_act_headroom_calibrators` rather than matched here.
    """
    return name.endswith("input_quantizer") and _is_nvfp4_dynamic_activation_quantizer(module)


def _swap_in_nvfp4_act_headroom_calibrators(
    model: nn.Module, *, anchor_percentile: float, upper_percentile: float, rho: float
) -> list[tuple[nn.Module, Any]]:
    """Swap in an :class:`NVFP4ActHeadroomCalibrator` for each qualifying NVFP4 input quantizer.

    Returns ``(quantizer, original_calibrator)`` pairs so the caller can restore them.
    """
    # Validate before mutating anything, so a rejected model is left untouched. A
    # SequentialQuantizer wraps several quantizers over one activation; this algorithm derives a
    # single global scale per tensor and has no defined behavior for that composition, so reject
    # it explicitly instead of silently leaving those activations on plain max.
    for name, module in model.named_modules():
        if not name.endswith("input_quantizer") or not isinstance(module, SequentialQuantizer):
            continue
        if any(_is_nvfp4_dynamic_activation_quantizer(q) for q in _iter_leaf_quantizers(module)):
            raise NotImplementedError(
                f"nvfp4_act_headroom does not support SequentialQuantizer activation quantizers, "
                f"but {name!r} is one wrapping an NVFP4 dynamic-block quantizer. Use a single "
                f"activation quantizer config for these modules, or calibrate with 'max'."
            )

    swapped: list[tuple[nn.Module, Any]] = []
    for name, module in model.named_modules():
        if not _is_nvfp4_dynamic_input_quantizer(name, module):
            continue
        swapped.append((module, module._calibrator))
        module._calibrator = NVFP4ActHeadroomCalibrator(
            module.num_bits,
            None,
            module._unsigned,
            block_size=module.block_sizes.get(-1, 16),
            anchor_percentile=anchor_percentile,
            upper_percentile=upper_percentile,
            rho=rho,
        )
    return swapped


@torch.no_grad()
def nvfp4_act_headroom_calibrate(
    model: nn.Module,
    forward_loop: ForwardLoop | None = None,
    *,
    anchor_percentile: float = 1.0,
    upper_percentile: float = 99.99,
    rho: float = 16384.0,
    weight_scale_algorithm: Any = None,
):
    """Calibrate NVFP4 activation global scales with headroom.

    For NVFP4 dynamic-block *input* quantizers, the per-tensor global scale is derived from
    the distribution of per-block activation amaxes so that headroom is left above the
    calibrated range (see :class:`NVFP4ActHeadroomCalibrator
    <modelopt.torch.quantization.calib.NVFP4ActHeadroomCalibrator>`).

    Weight scales are an orthogonal concern and are delegated to ``weight_scale_algorithm``,
    so a recipe can combine this activation policy with ``max``, ``mse`` or ``local_hessian``
    weights. Each of those runs max calibration first, so the activation collectors installed
    here are populated in that pass and any later refinement touches only weights.

    Args:
        model: model to be calibrated.
        forward_loop: callable that runs calibration data through the model.
        anchor_percentile: percentile of the per-block amaxes used as the anchor.
        upper_percentile: percentile of the per-block amaxes used as the top of the calibrated
            range; ``100`` uses the literal observed max.
        rho: headroom factor; ``amax = rho * anchor``. Must be in ``(0, 28672)``.
        weight_scale_algorithm: config for the algorithm that calibrates the *weight* scales --
            ``{"method": "max"}`` (the default), ``"mse"`` or ``"local_hessian"``, plus that
            algorithm's own options such as ``distributed_sync`` and ``shared_states``.
            ``None`` is treated as ``{"method": "max"}``.

    Raises:
        NotImplementedError: if an NVFP4 activation quantizer is a ``SequentialQuantizer``,
            which this algorithm does not support.

    .. note::
        Under data parallelism the per-rank scales are combined with a ``MAX`` all-reduce, so
        the result is the largest per-rank headroom scale rather than the scale implied by
        pooling every rank's per-block distribution.
    """
    swapped = _swap_in_nvfp4_act_headroom_calibrators(
        model, anchor_percentile=anchor_percentile, upper_percentile=upper_percentile, rho=rho
    )
    if not swapped:
        warn_rank_0(
            "nvfp4_act_headroom: no NVFP4 dynamic-block input quantizer matched, so this is "
            "equivalent to plain max calibration. Check that the recipe enables NVFP4 "
            "activation quantizers."
        )
    print_rank_0(
        f"nvfp4_act_headroom: calibrating {len(swapped)} NVFP4 activation quantizer(s) "
        f"(anchor_percentile={anchor_percentile}, upper_percentile={upper_percentile}, "
        f"rho={rho})."
    )
    # max_calibrate runs the forward loop once: the swapped-in calibrators accumulate their
    # per-block histograms in the same pass that collects max stats for every other quantizer.
    # The calibrators are restored afterwards so this algorithm does not leak into a later
    # calibration of the same model, and so a repeat run starts from a fresh histogram.
    # Default to max rather than the helper's own default, so selecting this activation policy
    # never silently changes how weights are calibrated.
    try:
        _run_weight_scale_calibration(
            model, forward_loop, weight_scale_algorithm or {"method": "max"}
        )
    finally:
        for quantizer, original_calibrator in swapped:
            quantizer._calibrator = original_calibrator


def _mse_quant_func(x, amax, quantizer):
    """Quantization function for MSE calibration."""
    original_amax = quantizer._amax.clone() if hasattr(quantizer, "_amax") else None
    quantizer._amax = amax

    try:
        with (
            enable_quant(quantizer),
            disable_calib(quantizer),
            enable_fake_quant(quantizer),
        ):
            if hasattr(quantizer, "_original_shape"):
                x = quantizer._reset_to_original_shape(x)
            xq = quantizer(x)
            if hasattr(quantizer, "_block_reshape_size"):
                # Reapply static block padding before returning to the calibration block layout.
                xq = quantizer._process_for_blockquant(xq)
    finally:
        if original_amax is not None:
            quantizer._amax = original_amax
        else:
            delattr(quantizer, "_amax")

    return xq


def _make_weight_mse_calibrator(
    weight_quantizer: TensorQuantizer,
    step_size: float,
    start_multiplier: float,
    stop_multiplier: float,
    fp8_scale_sweep: bool,
    error_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    hessian: torch.Tensor | None = None,
) -> _Calibrator | None:
    """Create the MSE calibrator for one eligible weight quantizer (``None`` if ineligible).

    ``error_func`` overrides the squared-error metric (local-Hessian's per-block weighting).
    ``hessian`` (the same per-cin-block metric as a raw tensor) enables NVFP4's Hessian-weighted
    Triton fast path; ``error_func`` then serves only as the reference fallback.
    """
    if (
        not isinstance(weight_quantizer, TensorQuantizer)
        or not weight_quantizer.is_enabled
        or weight_quantizer._dynamic
        or weight_quantizer.is_mx_format  # MX formats do not use a global scale
        or weight_quantizer._calibrator is None
        or getattr(weight_quantizer, "_amax", None) is None
    ):
        return None

    initial_amax = weight_quantizer._amax.clone().detach()
    axis = weight_quantizer._calibrator._axis
    quant_func = partial(_mse_quant_func, quantizer=weight_quantizer)

    if fp8_scale_sweep:
        backend: str | None = getattr(weight_quantizer, "backend", None)
        backend_factory = (
            _FP8_SWEEP_CALIBRATOR_REGISTRY.get(backend) if backend is not None else None
        )
        if backend is not None and backend_factory is not None:
            if error_func is not None:
                # Registered backend factories don't accept a custom error_func.
                warnings.warn(
                    f"backend '{backend}' does not support a custom error function; skipping "
                    "error-function-weighted MSE calibration for this quantizer."
                )
                return None
            return backend_factory(initial_amax, axis, quant_func)
        if _uses_modelopt_fp8_weight_scales(weight_quantizer):
            return NVFP4MSECalibrator(
                amax=initial_amax,
                axis=axis,
                global_amax=weight_quantizer.global_amax,
                quant_func=quant_func,
                error_func=error_func,
                hessian=hessian,
            )
        # fp8_scale_sweep applies only to registered backends and static NVFP4; skip others.
        return None

    # No fp8_scale_sweep: multiplier-search MSE for all quantizers.
    return MseCalibrator(
        amax=initial_amax,
        axis=axis,
        step_size=step_size,
        start_multiplier=start_multiplier,
        stop_multiplier=stop_multiplier,
        quant_func=quant_func,
        error_func=error_func,
    )


@torch.no_grad()
def mse_calibrate(
    model: nn.Module,
    forward_loop: ForwardLoop | None = None,
    distributed_sync=True,
    step_size: float = 0.1,
    start_multiplier: float = 0.25,
    stop_multiplier: float = 4.0,
    fp8_scale_sweep: bool = False,
    shared_states: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
):
    """Calibrate weight quantizers using MSE-based amax search.

    This calibration method first uses max calibration to initialize amax values for
    all quantizers, then searches for better weight amax values by minimizing the MSE
    between original and quantized weights.

    Args:
        model: Model to be calibrated.
        forward_loop: A callable which takes the model as argument and
            forwards calibration data through the model.
        distributed_sync: Whether to sync amax across distributed processes.
        step_size: Step size for amax search (default: 0.1).
        start_multiplier: Starting multiplier for amax search (default: 0.25).
        stop_multiplier: Ending multiplier for amax search (default: 4.0).
        fp8_scale_sweep: If True, only ModelOpt static NVFP4 weights and registered
            custom backends are MSE-calibrated (via FP8 E4M3 scale-value sweep); all
            other weight quantizers (INT8, plain FP8, unregistered backends, etc.) are
            skipped and left at their max-calibrated amax. If False, all weight
            quantizers use the multiplier search.

    See :class:`MseCalibConfig <modelopt.torch.quantization.config.MseCalibConfig>` for
    details on the remaining arguments.
    """
    # max_calibrate initializes activations and weights; MSE only refines weights below.
    max_calibrate(model, forward_loop, distributed_sync, shared_states=shared_states)
    names = module_name_maps(model)
    _mse_calibrate_weights(
        model,
        names,
        step_size=step_size,
        start_multiplier=start_multiplier,
        stop_multiplier=stop_multiplier,
        fp8_scale_sweep=fp8_scale_sweep,
    )


@torch.no_grad()
def _mse_calibrate_weights(
    model: nn.Module,
    names: ModuleNames,
    step_size: float,
    start_multiplier: float,
    stop_multiplier: float,
    fp8_scale_sweep: bool,
    error_func_for: Callable[[TensorQuantizer], Callable | None] | None = None,
    hessian_for: Callable[[TensorQuantizer], torch.Tensor | None] | None = None,
    skip: Callable[[TensorQuantizer], bool] | None = None,
):
    """Run MSE weight calibration over all eligible quantizers (shared by mse / local-Hessian).

    ``error_func_for`` maps a weight quantizer to an optional per-weight error function
    (local-Hessian's Hessian metric); ``None`` means plain squared error. ``hessian_for``
    maps a weight quantizer to the same metric as a raw per-cin-block Hessian tensor,
    enabling the Hessian-weighted Triton fast path. Quantizers ``skip`` returns True for are left
    alone.
    """
    seen_modules: set[int] = set()
    pbar = tqdm(desc="MSE weight calibration")
    for parent_module in names.name_to_module.values():
        if id(parent_module) in seen_modules or not isinstance(parent_module, QuantModule):
            continue
        seen_modules.add(id(parent_module))
        with enable_weight_access_and_writeback(parent_module, model, names):
            for weight, weight_quantizer in parent_module.iter_weights_for_calibration():
                if skip is not None and skip(weight_quantizer):
                    continue
                error_func = error_func_for(weight_quantizer) if error_func_for else None
                hessian = hessian_for(weight_quantizer) if hessian_for else None
                cal = _make_weight_mse_calibrator(
                    weight_quantizer,
                    step_size,
                    start_multiplier,
                    stop_multiplier,
                    fp8_scale_sweep,
                    error_func=error_func,
                    hessian=hessian,
                )
                if cal is None:
                    continue
                weight_quantizer._calibrator = cal
                _run_and_load_max_stats(
                    weight_quantizer, partial(_collect_weight_stats, weight=weight)
                )
                if hasattr(cal, "reset"):
                    cal.reset()

                pbar.update(1)
    pbar.close()
    # The search refines each weight's range on its own; share the fused projections' again.
    _sync_fused_projection_amax(model)


class _LocalHessianAccumulator:
    """Per-block local Hessian ``H = ΣXᵀX`` for one weight quantizer.

    Partitioned over ``cin`` into ``cin // block_size`` blocks to match the NVFP4 per-block
    scale; the buffer is allocated lazily so never-routed experts cost nothing.
    """

    def __init__(
        self, cout: int, cin: int, block_size: int, input_dtype: torch.dtype = torch.float32
    ):
        self.cout = cout
        self.cin = cin
        self.block_size = block_size
        self.input_dtype = input_dtype
        self.num_blocks_per_cin = cin // block_size
        # Not block-divisible -> no Hessian (falls back to plain MSE).
        self.is_enabled = cin % block_size == 0
        self.hessian_per_block: torch.Tensor | None = None
        self._normalized_hessian: torch.Tensor | None = None
        self.num_samples = 0

    @torch.no_grad()
    def accumulate(self, input_tensor: torch.Tensor) -> None:
        """Accumulate ``XᵀX`` per block from an activation of shape ``(..., cin)``."""
        if not self.is_enabled:
            return
        # (cin, tokens) -> (n_blocks, bs, tokens). A float32 GEMM avoids bf16/fp16 precision loss;
        # a bfloat16 one, accumulating in float32, is faster and needs no float32 copy.
        bf16 = bfloat16_hessian_gemm(self.input_dtype, input_tensor)
        x = input_tensor.reshape(-1, self.cin).to(torch.bfloat16 if bf16 else torch.float32).T
        x = x.reshape(self.num_blocks_per_cin, self.block_size, -1)
        # Outside any autocast the forward runs under, which would run the float32 GEMM in its own
        # dtype and leave a bfloat16 or float16 Hessian: less precise, and not the float32 one a
        # rank that never fed this weight adds to the same sum (see _sync_local_hessians).
        with torch.autocast(input_tensor.device.type, enabled=False):
            if bf16:
                hessian_batch = torch.bmm(x, x.transpose(-1, -2), out_dtype=torch.float32)
            else:
                hessian_batch = x @ x.transpose(-1, -2)
        if self.hessian_per_block is None:
            self.hessian_per_block = hessian_batch
        else:
            self.hessian_per_block += hessian_batch
        self.num_samples += input_tensor.numel() // self.cin

    def normalized_hessian(self) -> torch.Tensor | None:
        """Per-cin-block Hessian ``H / num_samples`` (``None`` if no samples).

        Shared by both the Triton fast path and the reference ``error_func`` so the two
        consume one tensor; cached because the accumulated buffer may be freed afterwards.
        """
        if (
            self._normalized_hessian is None
            and self.hessian_per_block is not None
            and self.num_samples
        ):
            self._normalized_hessian = self.hessian_per_block / self.num_samples
        return self._normalized_hessian

    def build_error_func(
        self, keep_buffer: bool = False
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None:
        """Hessian-weighted error function (``None`` if no samples).

        Frees the raw Hessian buffer unless ``keep_buffer`` (kept for debug inspection).
        """
        hessian = self.normalized_hessian()
        if hessian is None:
            return None
        cout = self.cout
        bs = self.block_size
        if not keep_buffer:
            self.hessian_per_block = None

        def local_hessian_error(x: torch.Tensor, xq: torch.Tensor) -> torch.Tensor:
            original_shape = x.shape
            # Per-block weighted error: dw (cout,n,bs) · H (n,bs,bs) -> (cout,n).
            dw = (x - xq).view(cout, -1, bs)
            block_loss = torch.einsum("cnb,nbd,cnd->cn", dw, hessian, dw).reshape(-1)
            return block_loss.unsqueeze(-1).expand(-1, bs).reshape(original_shape)

        return local_hessian_error


def _has_local_hessian_encoder(quantizer) -> bool:
    """Whether ``quantizer``'s backend registered a local-Hessian encoder, so has no amax to search."""
    backend = getattr(quantizer, "backend", None)
    return isinstance(backend, str) and backend in _LOCAL_HESSIAN_ENCODER_REGISTRY


def _warn_if_block_size_mismatch(weight_quantizer: TensorQuantizer, block_size: int, name: str):
    """Warn if the Hessian block_size differs from the quantizer's scale block (misaligns)."""
    block_sizes = getattr(weight_quantizer, "block_sizes", None)
    quant_block = block_sizes.get(-1) if block_sizes else None
    if quant_block is not None and quant_block != block_size:
        warn_rank_0(
            f"local_hessian: block_size ({block_size}) != quantizer scale block "
            f"({quant_block}) for {name}; Hessian weighting will not align with the scale blocks."
        )


def _warn_local_hessian_fallback(name, weight, weight_quantizer, block_size, warned: set):
    """Warn once per ``(name, cin)`` when a captured layer falls back to plain MSE."""
    if weight.dim() < 2:
        return
    cin = weight.shape[1]
    if (name, cin) in warned:
        return
    warned.add((name, cin))
    if cin % block_size != 0:
        warn_rank_0(
            f"local_hessian: {name} input features ({cin}) not divisible by block_size "
            f"({block_size}); falling back to plain MSE for these weights."
        )
    _warn_if_block_size_mismatch(weight_quantizer, block_size, name)


def _is_quant_fused_experts(module: nn.Module) -> bool:
    """Whether ``module`` is a converted HF fused-MoE-experts wrapper with per-expert quantizers."""
    first_proj_attr = getattr(module, "_first_proj_attr", "gate_up_proj")
    return hasattr(module, "_current_expert_idx") and hasattr(
        module,
        getattr(
            module, "_first_proj_weight_quantizers_attr", f"{first_proj_attr}_weight_quantizers"
        ),
    )


def _fused_expert_projections(module: nn.Module):
    """Yield ``(weight_name, weight, weight_quantizers, input_quantizer)`` per fused-experts projection.

    ``weight`` is the 3-D ``(num_experts, out, in)`` parameter, ``weight_quantizers`` holds one
    quantizer per expert, and ``input_quantizer`` is shared by the experts. Under eager it runs once
    per expert forward with ``module._current_expert_idx`` set to that expert; under grouped_mm
    and torch_a2a once per projection, on a batch sorted by expert (``module._grouped_offs``).
    """
    first_proj_attr = getattr(module, "_first_proj_attr", "gate_up_proj")
    for weight_name, quantizers_name, input_q_name in (
        (
            first_proj_attr,
            getattr(
                module, "_first_proj_weight_quantizers_attr", f"{first_proj_attr}_weight_quantizers"
            ),
            f"{first_proj_attr}_input_quantizer",
        ),
        ("down_proj", "down_proj_weight_quantizers", "down_proj_input_quantizer"),
    ):
        weight = getattr(module, weight_name, None)
        quantizers = getattr(module, quantizers_name, None)
        input_quantizer = getattr(module, input_q_name, None)
        if weight is not None and quantizers is not None and input_quantizer is not None:
            yield weight_name, weight, quantizers, input_quantizer


def _warn_if_fused_experts_skipped(model: nn.Module, algorithm: str) -> None:
    """Warn that a linear-layer algorithm (AWQ, SmoothQuant, SVDQuant) skips fused experts.

    These algorithms only process 2-D quantized linears, so quantized experts keep max
    calibration. FP8 experts need no such algorithm and are not reported.
    """
    for name, module in model.named_modules():
        if not _is_quant_fused_experts(module):
            continue
        for _, _, quantizers, input_quantizer in _fused_expert_projections(module):
            for q in (*quantizers, input_quantizer):
                for stage in q if isinstance(q, SequentialQuantizer) else [q]:
                    if stage.is_enabled and stage.num_bits != (4, 3):
                        warn_rank_0(
                            f"{algorithm} does not apply to fused MoE experts "
                            f"(e.g. {name}); they keep max calibration."
                        )
                        return


def _refuse_packed_weights(name, module, method, updates):
    """Refuse a linear or fused experts that store a weight ``method`` updates in 8 bits.

    Such modules (native FP8 linears and experts) hand calibration dequantized copies of their
    weights, so an in-place update would land in a temporary and be lost. ``updates(quantizer)``
    says whether ``method`` writes the weight that quantizer belongs to.
    """
    if _is_quant_fused_experts(module):
        stored = [(n, w, qs) for n, w, qs, _ in _fused_expert_projections(module)]
    else:
        quantizer = getattr(module, "weight_quantizer", None)
        stored = [("weight", getattr(module, "weight", None), [quantizer])]
    for weight_name, weight, quantizers in stored:
        if weight is not None and weight.element_size() == 1 and any(map(updates, quantizers)):
            raise ValueError(
                f"{method} updates {name}.{weight_name} in place, but it is stored in 8 bits "
                f"({weight.dtype}), so the update would be lost. Call unpack_weight() on the "
                "module, or load the checkpoint dequantized, before calibrating."
            )


def _refuse_packed_gptq_weights(model: nn.Module) -> None:
    """Refuse the packed weights GPTQ would update, before any calibration state changes."""
    for name, module in model.named_modules():
        if _is_quant_fused_experts(module) or is_quantized_linear(module):
            _refuse_packed_weights(name, module, "GPTQ", lambda q: q.is_enabled)


def _expert_slices(offs: torch.Tensor, num_experts: int, rows: int):
    """``(expert, start, end)`` for the rows of each expert in a batch sorted by expert.

    ``offs`` is the cumulative token count per expert (``_grouped_offs``): exclusive ends, one per
    expert, as transformers' grouped_mm forward and ``a2a_moe`` build them. An expert without rows is
    skipped, and rows beyond ``offs[-1]`` (expert-parallel sentinels) belong to no expert. Offsets of
    another form raise (the inclusive ``[0, c0, c0 + c1, ...]`` form, which carries one end too many,
    or ends out of order), since they would credit experts with other experts' rows.
    """
    ends = offs.tolist()
    if (
        len(ends) != num_experts
        or (ends and ends[-1] > rows)
        or any(end < prev for prev, end in zip([0, *ends], ends))
    ):
        raise RuntimeError(
            f"Grouped experts offsets {ends} do not split {rows} rows over {num_experts} experts."
        )
    start = 0
    for idx, end in enumerate(ends):
        if end > start:
            yield idx, start, end
        start = end


class _WeightInputHook:
    """Identify active input collectors so auxiliary modules can request a calibration forward.

    Wraps a forward pre-hook or forward hook and discards its result, so it never replaces inputs or outputs.
    """

    def __init__(self, hook: Callable):
        self.hook = hook

    def __call__(self, module, *args):
        self.hook(module, *args)


def _register_weight_input_hooks(model, names, capture, on_weight=None, owners=None):
    """Register forward hooks feeding each weight's input activations to ``capture``.

    ``capture(weight_quantizer, weight, inputs)`` runs on every forward of a weight whose quantizer
    is enabled: dense quantized linears hook the layer input; HF fused-MoE experts hook the shared
    input quantizers, keyed by the active expert (``_current_expert_idx``) when eager, or split per
    expert by ``_grouped_offs`` under ``grouped_mm``. Weights without a hook (conv,
    SequentialQuantizer) are never captured. ``on_weight(name, weight, weight_quantizer)``, if
    given, is called once per hooked weight. ``owners``, if given, maps the id of every weight
    quantizer a hook can capture to the module holding its weight, whether or not tokens reach it.
    Returns removable handles.
    """
    handles: list = []

    def _make_expert_hook(expert_module, weight_name, quantizers, enabled):
        """Per-expert capture for whichever forward ran.

        The eager forward feeds the input quantizer one call per expert (``_current_expert_idx``);
        the grouped ones (``grouped_mm``, ``torch_a2a``) feed it one expert-sorted batch per
        projection, which ``_grouped_offs`` (set by the grouped interceptor, cleared by the eager one)
        splits back per expert. Rows beyond ``offs[-1]`` (EP sentinels) belong to no expert.
        """

        def _expert_hook(_input_quantizer, args):
            if not args:
                return
            # Read the weight fresh (valid under accelerate/FSDP re-materialization), indexed by this
            # rank's own experts: an expert-parallel weight is a DTensor whose index names a global
            # expert (see ``_local_experts``).
            offs = expert_module._grouped_offs
            if offs is None:
                idx = expert_module._current_expert_idx
                if idx in enabled:
                    weight = expert_module._local_experts(getattr(expert_module, weight_name))
                    capture(quantizers[idx], weight[idx], args[0])
                return
            weight = expert_module._local_experts(getattr(expert_module, weight_name))
            for idx, start, end in _expert_slices(
                offs, expert_module.num_experts, args[0].shape[0]
            ):
                if idx in enabled:
                    capture(quantizers[idx], weight[idx], args[0][start:end])

        return _expert_hook

    for name, module in names.name_to_module.items():
        if is_quantized_linear(module) and isinstance(module.weight_quantizer, TensorQuantizer):
            with enable_weight_access_and_writeback(module, model, names):
                # ``weight`` may be absent (e.g. TE GroupedLinear exposes weight0..N, not weight);
                # such modules have no single 2-D weight to pair and fall back to plain MSE.
                weight = getattr(module, "weight", None)
                if weight is None or weight.dim() != 2 or not module.weight_quantizer.is_enabled:
                    continue
                if on_weight is not None:
                    on_weight(name, weight, module.weight_quantizer)
            if owners is not None:
                owners[id(module.weight_quantizer)] = module

            if getattr(module, "_fused_input_norm", False):
                # The GEMM reads the normalized input, which the forward's first call of the
                # input quantizer receives (see ``forward_and_gemm_input``).
                armed = [False]

                def _arm(_linear, _args, armed=armed):
                    armed[0] = True

                def _gemm_input_hook(_input_quantizer, args, linear=module, armed=armed):
                    if armed[0] and args:
                        armed[0] = False
                        capture(linear.weight_quantizer, linear.weight, args[0])

                handles.append(module.register_forward_pre_hook(_WeightInputHook(_arm)))
                handles.append(module.input_quantizer.register_forward_pre_hook(_gemm_input_hook))
                continue

            def _dense_hook(linear, args):
                if args:
                    capture(linear.weight_quantizer, linear.weight, args[0])

            handles.append(module.register_forward_pre_hook(_WeightInputHook(_dense_hook)))
        elif _is_quant_fused_experts(module):
            with enable_weight_access_and_writeback(module, model, names):
                for weight_name, weight, quantizers, input_quantizer in _fused_expert_projections(
                    module
                ):
                    if on_weight is not None:
                        # This rank's first expert, the one quantizers[0] quantizes: indexing an
                        # expert-parallel DTensor names a global expert and all-gathers every expert.
                        on_weight(
                            f"{name}.{weight_name}", module._local_experts(weight)[0], quantizers[0]
                        )
                    # Snapshot which experts are enabled now, before the caching forward silences
                    # all weight quantizers — so we don't capture (and discard) disabled experts.
                    enabled = {i for i, q in enumerate(quantizers) if q.is_enabled}
                    if not enabled:
                        continue
                    if owners is not None:
                        owners.update((id(quantizers[i]), module) for i in enabled)
                    module._weight_input_capture = True
                    handles.append(
                        input_quantizer.register_forward_pre_hook(
                            _WeightInputHook(
                                _make_expert_hook(module, weight_name, quantizers, enabled)
                            )
                        )
                    )
    return handles


def _ranks_holding_other_experts(module: nn.Module, weight: torch.Tensor):
    """The ranks holding other experts than this rank's shard of ``weight``, and what names them.

    Transformers 5.16 and later keep an expert-parallel weight as a DTensor sharded over the
    experts, whose mesh names those ranks. Earlier releases keep a plain tensor of this rank's
    experts, which only a seeded expert-parallel group tells from a whole weight: its other ranks
    hold the other shards. ``None`` for a weight holding every expert, which has nothing to mix up.
    """
    if isinstance(weight, DTensor):
        if weight.shape[0] == module.num_experts:  # every expert, as FSDP2 shards them
            return None
        mesh, here = weight.device_mesh.mesh, weight.device_mesh.get_coordinate()
        sharded = [
            dim
            for dim, placement in enumerate(weight.placements)
            if isinstance(placement, Shard) and placement.dim == 0
        ]
        others = {
            rank
            for rank in mesh.flatten().tolist()
            if any((mesh == rank).nonzero()[0].tolist()[dim] != here[dim] for dim in sharded)
        }
        return others, "its device mesh"
    group = module.parallel_state.expert_model_parallel_group
    if not group.is_initialized() or group.world_size() == 1:
        return None
    return set(_group_ranks(group)) - {dist.get_rank()}, "its expert-parallel group"


def _refuse_expert_shards_pooled_over_ranks(names: ModuleNames) -> None:
    """Refuse fused experts sharded over the ranks whose data-parallel group holds several ranks.

    Under expert parallelism each rank holds a shard of the experts, so the same quantizer slot
    quantizes a different expert on each rank holding another shard, and those Hessians must not be
    summed; :func:`_ranks_holding_other_experts` names those ranks for either form a shard takes.
    local_hessian sums each weight's Hessian over its module's data-parallel group, which is every
    rank unless the experts' ``ParallelState`` was seeded, as the expert-parallel load does; such a
    group is refused before anything is calibrated.

    A group seeded with the replicas of one shard would sum the right Hessians, and is refused for
    now all the same. With only the experts quantized the groups of replicas share no rank, so a
    group that refused for want of memory (see :func:`_sync_local_hessians`) would leave the others
    calibrating on, to wait for it in a later collective over the experts' mesh. Every rank decides
    alike, from the layout alone.
    """
    for name, module in names.name_to_module.items():
        if not _is_quant_fused_experts(module):
            continue
        group = module.parallel_state.data_parallel_group
        if not group.is_initialized() or group.world_size() == 1:
            continue
        members = set(_group_ranks(group))
        for weight_name, weight, quantizers, _ in _fused_expert_projections(module):
            if not any(q.is_enabled for q in quantizers):
                continue
            shards = _ranks_holding_other_experts(module, weight)
            if shards is None:
                continue
            others, where = shards
            sharded = f"its experts are sharded over the ranks of {where}"
            if pooled := sorted(members & others):
                raise NotImplementedError(
                    f"local_hessian cannot sum the Hessians of {name}.{weight_name}: {sharded}, "
                    "and its data-parallel group, over which each weight's Hessian is summed, "
                    f"holds rank {pooled[0]}, which holds other experts. Set the experts' "
                    "ParallelState to name, as their data-parallel group, only the ranks holding "
                    "the same experts, as the expert-parallel load does, or calibrate with "
                    "distributed_sync off."
                )
            raise NotImplementedError(
                f"local_hessian cannot yet sum the Hessians of {name}.{weight_name}: {sharded}, "
                "and each shard is replicated over the ranks of its data-parallel group, "
                f"{sorted(members)}. A group of replicas that refused for want of memory would "
                "not reach the other groups, which would wait for it. Load the model with as many "
                "expert shards as ranks, so that no shard is replicated."
            )


def _staging_buffer(numel: int, device: torch.device, buffer_numel: int) -> torch.Tensor | None:
    """The buffer :func:`_all_reduce_through` stages ``numel`` elements through, if there are any.

    At most ``buffer_numel`` elements, and float32 whatever the tensors staged through it hold, so
    every rank of a group passes the same dtype to the same collective.
    """
    if numel == 0:
        return None
    return torch.empty(min(numel, buffer_numel), dtype=torch.float32, device=device)


def _new_hessian(acc: _LocalHessianAccumulator, device: torch.device) -> torch.Tensor:
    """A zero Hessian for a weight this rank never fed: float32, as ``accumulate()`` makes it."""
    return torch.zeros(
        acc.num_blocks_per_cin, acc.block_size, acc.block_size, dtype=torch.float32, device=device
    )


@torch.no_grad()
def _all_reduce_through(tensors: list[torch.Tensor], group, buffer: torch.Tensor | None) -> None:
    """Sum each of ``tensors`` over ``group`` in place, through the staging ``buffer``.

    Staging never takes more memory than the buffer (see :func:`_staging_buffer`), however many
    tensors there are or however large one is: a tensor larger than the free space is
    split across flushes. The chunks depend only on the tensors' sizes, which every rank of the
    group agrees on, so every rank issues the same collectives wherever its tensors are stored
    and whatever their dtype.
    """
    if buffer is None:
        return
    pending: list[tuple[torch.Tensor, int, int, int]] = []  # (flat tensor, start, offset, length)
    filled = 0

    def flush():
        dist.all_reduce(buffer[:filled], group=group)
        for flat, start, offset, length in pending:
            flat[start : start + length].copy_(buffer[offset : offset + length])
        pending.clear()

    for tensor in tensors:
        flat, start = tensor.view(-1), 0
        while start < flat.numel():
            length = min(flat.numel() - start, buffer.numel() - filled)
            buffer[filled : filled + length].copy_(flat[start : start + length])
            pending.append((flat, start, filled, length))
            filled, start = filled + length, start + length
            if filled == buffer.numel():
                flush()
                filled = 0
    if filled:
        flush()


def _free_bytes(device: torch.device) -> int | None:
    """Bytes a new tensor can take on ``device``, or ``None`` where that is not known (the CPU)."""
    if device.type != "cuda":
        return None
    return get_available_gpu_memory(device.index)


def _hessian_bytes_short(plans: list[tuple], buffer_numel: int) -> tuple[int, str]:
    """Bytes this rank lacks to sum its groups' Hessians, 0 if it has room, and its need in words.

    ``plans`` holds, for each data-parallel group this rank sums over, the group, its collective
    device, its weights' accumulators and those whose Hessian this rank must create because only
    other ranks fed the weight, each with the device the Hessian goes to. A rank keeps the
    Hessians it creates until their weights are encoded or searched, on top of the ones it
    captured: with sparsely routed experts that can be most of the model's. It also stages each
    group's sum through a buffer of at most ``buffer_numel`` floats on the group's collective
    device, one group at a time (see :func:`_all_reduce_through`).
    """
    created: dict[torch.device, int] = defaultdict(int)
    staging: dict[torch.device, int] = defaultdict(int)
    count = 0
    for _, device, ordered, missing in plans:
        numel = sum(acc.num_blocks_per_cin * acc.block_size**2 for acc in ordered)
        staging[device] = max(staging[device], 4 * min(numel, buffer_numel))
        for acc, home in missing:
            created[home] += 4 * acc.num_blocks_per_cin * acc.block_size**2
            count += 1
    short = 0
    for home in created.keys() | staging.keys():
        free = _free_bytes(home)
        if free is not None:
            short = max(short, created.get(home, 0) + staging.get(home, 0) - free)
    return short, (
        f"{count} Hessians its calibration data never reached, "
        f"{math.ceil(sum(created.values()) / 2**20)} MiB, next to a buffer of "
        f"{math.ceil(max(staging.values(), default=0) / 2**20)} MiB"
    )


@torch.no_grad()
def _sync_local_hessians(
    names: ModuleNames,
    accumulators: dict,
    owners: dict[int, nn.Module],
    input_dtype: torch.dtype,
    buffer_numel: int = 1 << 24,
) -> None:
    """Sum every weight quantizer's per-block Hessian and sample count over the ranks holding it.

    ``owners`` maps each hooked weight quantizer's id to the module holding its weight (see
    :func:`_register_weight_input_hooks`). A weight is reduced over the data-parallel group of that
    module, as GPTQ's ``sync_hessian_across_dp`` does: every rank under data parallelism or FSDP2,
    and otherwise only the replicas of a tensor-parallel shard, a pipeline stage or an
    expert-parallel shard of the experts, whose same-named weights on other ranks are different
    weights (fused experts so sharded are refused before this while a shard has replicas,
    see :func:`_refuse_expert_shards_pooled_over_ranks`). Only the groups of hooked weights are
    reduced, whether or not tokens reached them, so a module whose quantizers are all disabled joins
    no collective, as in max calibration's amax sync, and no Hessian sum leaves one pipeline stage
    waiting for another. Groups are reduced in the order of their ranks, so every rank issues them
    alike. Within a group, the ranks agree on the weights and their order through quantizer names
    gathered with tensor collectives (loaded ``weights_only``); a rank that never fed a weight (an
    expert none of its tokens reached) adds a zero Hessian, so every rank issues the same
    collectives. Hessians are summed through a staging buffer of at most ``buffer_numel`` floats on
    the group's collective device (see :func:`_all_reduce_through`); a rank keeps each Hessian where
    it accumulated it, and creates a missing one where the weight quantizer's calibrated amax lives,
    the device its weight search runs on.

    Every group is planned before any Hessian is created or summed, so a rank knows whether it has
    room for the Hessians it creates and the buffers over all its groups (see
    :func:`_hessian_bytes_short`). Each group then agrees on a verdict, in one collective before
    it creates or sums a Hessian, and refuses together if a rank of it is short. That verdict is an
    estimate, so the group's ranks then create their missing Hessians and the staging buffer, and
    agree in a second collective that every one of them could, before the sum: a rank whose
    allocation fails all the same (out of memory, say) raises that error, and its peers refuse
    instead of waiting for it. A rank that
    refuses reports so in the verdict of every group it has left and sums none of them, so the
    ranks of those groups refuse with it instead of waiting for it in a sum. No collective here
    spans groups: ranks that share no group with a refusing rank calibrate on, and a calibration
    only some ranks run waits for no other rank.
    """
    groups: dict[tuple[int, ...], DistributedProcessGroup] = {}
    owner_keys: dict[int, tuple[int, ...] | None] = {}  # id(owner) -> its group's key
    for owner in owners.values():
        if id(owner) in owner_keys:
            continue
        group, key = owner.parallel_state.data_parallel_group, None
        if group.is_initialized() and group.world_size() > 1:
            key = tuple(sorted(_group_ranks(group)))
            groups.setdefault(key, group)
        owner_keys[id(owner)] = key
    local: dict[tuple[int, ...], dict[str, tuple[int, int, int]]] = defaultdict(dict)
    for qid, acc in accumulators.items():
        name = names.module_to_name.get(qid)
        key = owner_keys[id(owners[qid])] if qid in owners else None
        if name is not None and key is not None and acc.is_enabled:
            local[key][name] = (acc.cout, acc.cin, acc.block_size)

    # Per group: its process group, its collective device, its weights in the order the ranks agree
    # on, and those whose Hessian this rank has to create, each with the device it goes to.
    plans: list[tuple] = []
    for key in sorted(groups):
        group = groups[key]
        device = _collective_device(group.group)
        shapes: dict[str, tuple[int, int, int]] = {}
        for rank_shapes in allgather(local.get(key, {}), group=group.group):
            shapes.update(rank_shapes)
        if not shapes:
            continue
        ordered = []
        missing: list[tuple[_LocalHessianAccumulator, torch.device]] = []
        for name in sorted(shapes):
            quantizer = names.name_to_module[name]
            acc = accumulators.get(id(quantizer))
            if acc is None:
                acc = _LocalHessianAccumulator(*shapes[name], input_dtype)
                accumulators[id(quantizer)] = acc
            if acc.hessian_per_block is None:
                amax = getattr(quantizer, "_amax", None)
                home = amax.device if isinstance(amax, torch.Tensor) else None
                if home is None and id(quantizer) in owners:
                    home = _quantizer_state_device(owners[id(quantizer)])
                missing.append((acc, home or device))
            ordered.append(acc)
        plans.append((group.group, device, ordered, missing))

    short, need = _hessian_bytes_short(plans, buffer_numel)
    failed = 0.0  # whether an allocation failed, here or on a rank of a group this rank has summed
    error: Exception | None = None
    for process_group, device, ordered, missing in plans:
        # The group's verdict: this rank's shortfall and whether an allocation failed, or what a
        # peer reported of either in an earlier group.
        worst = torch.tensor([float(short), failed], dtype=torch.float64, device=device)
        dist.all_reduce(worst, op=dist.ReduceOp.MAX, group=process_group)
        short, failed = int(worst[0].item()), worst[1].item()
        if short > 0 or failed:
            continue
        buffer = None
        try:
            for acc, home in missing:
                acc.hessian_per_block = _new_hessian(acc, home)
            numel = sum(a.hessian_per_block.numel() for a in ordered)
            buffer = _staging_buffer(numel, device, buffer_numel)
        except Exception as e:  # out of memory, whatever the estimate said
            error = e
            for acc, _ in missing:
                acc.hessian_per_block = None
        # Whether every rank of the group has what the sum needs, in the tensor of the verdict
        # above: a rank that could not allocate has no room for another.
        worst[0], worst[1] = 0.0, float(error is not None)
        dist.all_reduce(worst, op=dist.ReduceOp.MAX, group=process_group)
        failed = worst[1].item()
        if failed:
            continue

        _all_reduce_through([a.hessian_per_block for a in ordered], process_group, buffer)
        del buffer
        counts = torch.tensor(
            [float(a.num_samples) for a in ordered], device=device, dtype=torch.float64
        )
        dist.all_reduce(counts, group=process_group)
        for acc, count in zip(ordered, counts.tolist()):
            acc.num_samples = int(count)
            acc._normalized_hessian = None
    if error is not None:
        raise error
    if failed:
        raise RuntimeError(
            "local_hessian: a rank sharing a data-parallel group with this one could not allocate "
            "the Hessians or the staging buffer to sum the group's Hessians (see its error; most "
            "likely it ran out of memory). Enable layerwise calibration to hold one layer's "
            "Hessians at a time, or give each rank more memory."
        )
    if short > 0:
        raise RuntimeError(
            f"local_hessian: a rank is {math.ceil(short / 2**20)} MiB short of the memory to sum "
            "the Hessians over its data-parallel groups. Every rank holds the Hessian of each "
            "weight a rank of the weight's group fed, until that weight is encoded or searched, "
            f"and stages each sum through a buffer; this rank has to create {need}. Enable "
            "layerwise calibration to hold one layer's Hessians at a time, or give each rank more "
            "memory."
        )


@torch.no_grad()
def local_hessian_calibrate(
    model: nn.Module,
    forward_loop: ForwardLoop | None = None,
    distributed_sync: bool = True,
    step_size: float = 0.1,
    start_multiplier: float = 0.25,
    stop_multiplier: float = 4.0,
    fp8_scale_sweep: bool = True,
    block_size: int = 16,
    debug: bool = False,
    shared_states: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    hessian_input_dtype: str = "float32",
    perc_damp: float = 0.3,
):
    """Calibrate weight quantizers by minimizing the Hessian-weighted error.

    Minimizes ``(W - Wq)ᵀ H (W - Wq)`` with per-block Hessian ``H = ΣXᵀX`` (approximating the
    output error ``||WX - WqX||²``), built from a forward with weight fake-quant disabled
    (input quantizers untouched) and fed to :func:`mse_calibrate`'s weight search via ``error_func``.

    Like :func:`mse_calibrate`, TensorQuantizer weights are calibrated — with the Hessian
    metric where a weight pairs with its input activations (dense linears and HF fused-MoE
    experts), plain MSE otherwise. Other quantizer types (e.g. SequentialQuantizer) are
    unsupported and left at their max-calibrated scale.

    Weights whose quantizer backend registered a local-Hessian encoder (see
    :func:`~modelopt.torch.quantization.utils.calib_utils.register_local_hessian_encoder`), such as
    the GGML IQ formats, are instead encoded once from their Hessian over the encoder's own block
    size: their codes are pinned to the quantizer and the weight is left as is. ``block_size`` and
    the amax-search options do not apply to them. As with imatrix, a quantizer that already holds final codes is left
    alone, so ``[gptq, local_hessian]`` runs GPTQ where it applies and this on any weight it leaves.
    Each such weight holds ``in_features * block_size`` float32 Hessian entries on its input's device
    until it is encoded (1 KiB per input feature for GGML's 256-wide blocks), so all of them are
    held at once unless layerwise calibration bounds it to one layer's.

    For the amax search, we recommend layerwise calibration (``"layerwise": {"enable": True}``) and
    a calibration batch size of 1. Encoded weights need layerwise calibration only when their
    Hessians do not fit at once.

    Args:
        model: Model to be calibrated.
        forward_loop: A callable which takes the model as argument and
            forwards calibration data through the model. Required for this algorithm.
        distributed_sync: Whether to sync amax across distributed processes.
        step_size: Step size for amax search (default: 0.1).
        start_multiplier: Starting multiplier for amax search (default: 0.25).
        stop_multiplier: Ending multiplier for amax search (default: 4.0).
        fp8_scale_sweep: If True, sweep over all 128 possible FP8 E4M3 scale values
            for NVFP4 per-block quantization (default: True).
        block_size: Block size for local Hessian computation (default: 16).
        debug: If True, retain the per-quantizer Hessian accumulators on the model
            (``model._local_hessian_accumulators``) for inspection.
        hessian_input_dtype: ``"float32"`` or ``"bfloat16"``, the dtype the Hessian GEMM reads
            the activations in.
        perc_damp: Fraction of the mean Hessian diagonal added to the diagonal of the Hessian an
            encoder scores by (default: 0.3); unused by the amax search.

    See :class:`LocalHessianCalibConfig <modelopt.torch.quantization.config.LocalHessianCalibConfig>`
    for details on the configuration options.
    """
    if forward_loop is None:
        warnings.warn("forward_loop must be provided for local_hessian; skipping local_hessian")
        return

    names = module_name_maps(model)
    if distributed_sync and dist_is_initialized() and dist_size() > 1:
        _refuse_expert_shards_pooled_over_ranks(names)
    encoded_modules, encoders = _encoder_targets(
        names, _LOCAL_HESSIAN_ENCODER_REGISTRY, "local_hessian"
    )

    # Phase 1: max-calibrate (also bootstraps dead experts + promotes/syncs NVFP4 static). The
    # Hessian pass below runs the forward loop; max only runs one too if activations need amax.
    print_rank_0("local_hessian: Running max calibration for all quantizers...")
    max_calibrate(
        model,
        forward_loop,
        distributed_sync,
        shared_states=shared_states,
        skip_forward_without_activation_calib=True,
    )

    names = module_name_maps(model)

    # Hessians keyed by id(weight_quantizer); modules pair weights<->activations via the hook.
    accumulators: dict[int, _LocalHessianAccumulator] = {}

    def capture(weight_quantizer, weight, input_tensor):
        encoder = encoders.get(id(weight_quantizer))
        if encoder is None and _has_local_hessian_encoder(weight_quantizer):
            return  # declined by its encoder, e.g. already holding GPTQ's codes
        input_local = input_tensor.to_local() if hasattr(input_tensor, "to_local") else input_tensor
        acc = accumulators.get(id(weight_quantizer))
        if acc is None:
            acc = _LocalHessianAccumulator(
                weight.shape[0],
                weight.shape[1],
                block_size if encoder is None else encoder.block_size,
                getattr(torch, hessian_input_dtype),
            )
            accumulators[id(weight_quantizer)] = acc
        acc.accumulate(input_local)

    def warn_fallback(name, weight, quantizer):
        """Warn about a weight the amax search cannot block; encoders validate their own."""
        if not _has_local_hessian_encoder(quantizer):  # validated against the encoder's own block
            _warn_local_hessian_fallback(name, weight, quantizer, block_size, warned)

    # Phase 2: capture each weight's input activations during a forward with weight fake-quant
    # disabled (so H = ΣXᵀX reflects full-precision weights); input quantizers are left as-is.
    warned: set = set()
    owners: dict[int, nn.Module] = {}  # id(weight_quantizer) -> module holding its weight
    handles = _register_weight_input_hooks(
        model, names, capture, on_weight=warn_fallback, owners=owners
    )
    print_rank_0("local_hessian: Caching activations and computing local Hessian...")
    try:
        with set_quantizer_by_cfg_context(
            model, [{"quantizer_name": "*weight_quantizer", "enable": False}]
        ):
            forward_loop(model)
    finally:
        for handle in handles:
            handle.remove()

    # Each rank accumulated H over its own data: sum H and the sample counts over each weight's
    # data-parallel replicas, so the weight search below sees the Hessian of all their calibration
    # data and picks the same scales on every replica.
    if dist_is_initialized() and dist_size() > 1:
        if distributed_sync:
            _sync_local_hessians(names, accumulators, owners, getattr(torch, hessian_input_dtype))
        else:
            warn_rank_0(
                "local_hessian: distributed_sync=False leaves each rank's Hessian local; refined "
                "weight amaxes may diverge across ranks."
            )

    # Phase 3a: encode the weights an encoder takes, freeing each Hessian once it is used.
    def encode(weight, quantizer):
        """Encode one weight from its Hessian, then free the Hessian unless debugging."""
        acc = accumulators.get(id(quantizer))
        hessian = None if acc is None else acc.normalized_hessian()
        kept = encoders[id(quantizer)].encode(weight, quantizer, hessian, perc_damp)
        if kept is not weight:
            weight.copy_(kept)
        if acc is not None and not debug:
            acc.hessian_per_block = acc._normalized_hessian = None

    if encoders:
        encoded = _encode_weights(model, names, encoded_modules, encoders, encode)
        print_rank_0(f"local_hessian: encoded {encoded} weights")

    # Phase 3b: weight search. Build error_funcs first so build_error_func caches the normalized
    # Hessian (freeing the raw buffer) before normalized_hessian() reuses it; the fast path
    # (tensor) and reference fallback (error_func) then share that one tensor.
    searched = {qid: acc for qid, acc in accumulators.items() if qid not in encoders}
    error_funcs = {qid: acc.build_error_func(keep_buffer=debug) for qid, acc in searched.items()}
    hessians = {qid: acc.normalized_hessian() for qid, acc in searched.items()}
    print_rank_0("local_hessian: Running MSE calibration with local Hessian loss...")
    _mse_calibrate_weights(
        model,
        names,
        step_size=step_size,
        start_multiplier=start_multiplier,
        stop_multiplier=stop_multiplier,
        fp8_scale_sweep=fp8_scale_sweep,
        error_func_for=lambda q: error_funcs.get(id(q)),
        hessian_for=lambda q: hessians.get(id(q)),
        skip=_has_local_hessian_encoder,
    )

    # Release the per-block Hessians (held by the error_func closures, calibrators, and the
    # accumulators' cache) before empty_cache so export starts defragmented; keep only for debug.
    error_funcs.clear()
    hessians.clear()
    for module in names.name_to_module.values():
        if isinstance(module, TensorQuantizer) and isinstance(module._calibrator, MseCalibrator):
            module._calibrator._error_func = None
            if isinstance(module._calibrator, NVFP4MSECalibrator):
                module._calibrator._hessian = None
    if debug:
        model._local_hessian_accumulators = accumulators
    else:
        accumulators.clear()
    clear_cuda_cache()

    print_rank_0("local_hessian: Calibration complete.")


def enable_stats_collection(model: nn.Module):
    """Enable stats collection for all quantizers in the model."""
    for name, module in model.named_modules():
        if isinstance(module, TensorQuantizer) and not module._disabled:
            if module._use_constant_amax or module._constant_amax is not None:
                # Quantizers with a constant amax use a fixed amax and don't need calibration.
                # Disable quantization during calibration so it doesn't affect other quantizers.
                module.disable_quant()
                continue
            elif module._calibrator is not None:
                module.disable_quant()
                module.enable_calib()
            else:
                module.disable()


def finish_stats_collection(model: nn.Module, method: str | None = None, **kwargs):
    """Finish stats collection for all quantizers in the model."""
    for _, module in model.named_modules():
        if not isinstance(module, TensorQuantizer) or module._disabled:
            continue

        if module._use_constant_amax or module._constant_amax is not None:
            # Re-enable quantization for constant-amax quantizers disabled in enable_stats_collection.
            module.enable_quant()
            continue

        cal = getattr(module, "_calibrator", None)
        if cal and not getattr(module, "_dynamic", False):
            if method == "entropy":
                if cal.compute_amax(method) is not None:
                    module.load_calib_amax("entropy", **kwargs)
            elif cal.compute_amax(**kwargs) is not None:
                module.load_calib_amax(**kwargs)

        if module.bias_calibrator is not None and module.bias_type == "static":
            module.load_calib_bias()

        module.enable_quant()
        module.disable_calib()


@torch.no_grad()
def disable_pre_quant_scale_and_resmooth(linear: nn.Module, delete_pre_quant_scale: bool = False):
    """Disable pre_quant_scale and resmooth the quantized linear weights."""
    assert is_quantized_linear(linear), "Only quantized linear modules are supported"
    assert linear.input_quantizer._enable_pre_quant_scale, (
        "pre_quant_scale should be enabled first!"
    )
    assert hasattr(linear.input_quantizer, "_pre_quant_scale"), (
        "pre_quant_scale should be available"
    )

    pre_quant_scale = linear.input_quantizer._pre_quant_scale.to(torch.float32)

    linear.weight.copy_(
        (linear.weight * pre_quant_scale.squeeze()[None, :]).to(linear.weight.dtype)
    )
    linear.weight_quantizer.reset_amax()
    max_calibrate(linear, lambda linear: linear.weight_quantizer(linear.weight))

    # Lets not delete the _pre_quant_scale, it might useful later; Instead we will disable it
    linear.input_quantizer._enable_pre_quant_scale = False

    if linear.input_quantizer.amax is not None:
        assert hasattr(linear.input_quantizer, "_amax_for_smoothing")
        device, dtype = linear.weight.device, linear.weight.dtype
        linear.input_quantizer.amax = linear.input_quantizer._amax_for_smoothing.amax().to(
            device=device, dtype=dtype
        )

    if delete_pre_quant_scale:
        delattr(linear.input_quantizer, "_pre_quant_scale")
        linear.input_quantizer._enable_pre_quant_scale = False


# A global variable used during auto_quantize to avoid folding pre_quant_scale to weights
_ENABLE_FOLDING_PQS_TO_WEIGHTS = True


@torch.no_grad()
def _apply_weight_pre_quant_scale(linear, pre_quant_scale):
    if _ENABLE_FOLDING_PQS_TO_WEIGHTS:
        linear.weight.data.copy_(
            (linear.weight * pre_quant_scale.to(linear.weight.device).squeeze()[None, :]).to(
                linear.weight.dtype
            )
        )
    else:
        linear.weight_quantizer._enable_pre_quant_scale = True
        linear.weight_quantizer.pre_quant_scale = pre_quant_scale.squeeze()[None, :].to(
            linear.weight.dtype
        )

    linear.weight_quantizer.reset_amax()
    max_calibrate(linear, lambda linear: linear.weight_quantizer(linear.weight))


@torch.no_grad()
def apply_pre_quant_scale_and_smooth(
    linear: nn.Module, pre_quant_scale: torch.Tensor | None = None
):
    """Apply pre_quant_scale and smooth the quantized linear weights.

    If pre_quant_scale is not provided, the existing pre_quant_scale of input_quantizer will be used.
    """
    assert is_quantized_linear(linear), "Only quantized linear modules are supported"
    assert linear.input_quantizer.pre_quant_scale is None, "pre_quant_scale should be None first!"

    if pre_quant_scale is None:
        pre_quant_scale = (
            linear.input_quantizer._pre_quant_scale
            if hasattr(linear.input_quantizer, "_pre_quant_scale")
            else None
        )

    assert pre_quant_scale is not None, "pre_quant_scale should be provided or already set"

    assert torch.all(pre_quant_scale > 0), "pre_quant_scale should be positive"

    # pre_quant_scale should be in fp32 for the scaling math to be numerically safe
    pre_quant_scale = pre_quant_scale.to(torch.float32)

    linear.input_quantizer._enable_pre_quant_scale = True
    linear.input_quantizer.pre_quant_scale = pre_quant_scale.to(linear.weight.dtype)

    inv_scale = 1.0 / pre_quant_scale
    _apply_weight_pre_quant_scale(linear, inv_scale)

    if linear.input_quantizer.amax is not None:
        assert hasattr(linear.input_quantizer, "_amax_for_smoothing")
        device, dtype = linear.weight.device, linear.weight.dtype
        _amax_for_smoothing = linear.input_quantizer._amax_for_smoothing.to(
            device=device, dtype=dtype
        )
        linear.input_quantizer.amax = (
            (_amax_for_smoothing * pre_quant_scale.to(device)).amax().to(dtype)
        )

        if is_quantized_column_parallel_linear(linear) or is_quantized_row_parallel_linear(linear):
            linear.input_quantizer.sync_amax_across_distributed_group(
                linear.parallel_state.tensor_parallel_group
            )


@torch.no_grad()
def smoothquant(model: nn.Module, forward_loop: ForwardLoop | None = None, alpha=1.0):
    """Smooth-Quant variant with per-channel weight scaling.

    Args:
        model: Model to be calibrated.
        forward_loop: A callable which takes the model as argument and
            forwards calibration data through the model.

    See :class:`SmoothQuantCalibConfig <modelopt.torch.quantization.config.SmoothQuantCalibConfig>` for
    details on the remaining arguments.
    """
    _warn_if_fused_experts_skipped(model, "smoothquant")

    # distributed synchronization
    # max_calibrate performs amax sync for data parallel

    # Column parallel:
    # activations:  TPG should have the same pre_quant_scale
    #               This is achieved by syncing act_amax and weight_scale across TPG which is used to
    #               compute pre_quant_scale
    # weights:      no-op

    # Row parallel:
    # activations:  TPG should have same activation amax
    # weights:      TPG should have the same weight amax

    assert forward_loop is not None, "forward_loop must be provided for smoothquant"
    for name, module in model.named_modules():
        if (
            is_quantized_linear(module)
            and module.input_quantizer.is_enabled
            and module.input_quantizer.axis is None
        ):
            module.input_quantizer.axis = -1

    max_calibrate(model, forward_loop)

    def postprocess(module):
        # It is important to keep scaling math in fp32 to be numerically safe
        act_amax = module.input_quantizer.amax.float()
        weight_scale = module.weight.abs().amax(dim=0, keepdim=True)
        device, dtype = module.weight.device, module.weight.dtype

        parallel_group = module.parallel_state.tensor_parallel_group
        if is_quantized_column_parallel_linear(module) and parallel_group.is_initialized():
            dist.all_reduce(act_amax, op=dist.ReduceOp.MAX, group=parallel_group.group)
            dist.all_reduce(weight_scale, op=dist.ReduceOp.MAX, group=parallel_group.group)

        scale_a = (weight_scale.pow(1 - alpha) / act_amax.pow(alpha)).squeeze()

        # Now that activation per-channel amax have been collected, use per-tensor quantization for activation
        # TODO: make this a buffer after we support only heterogeneous checkpointing for MCore
        module.input_quantizer._amax_for_smoothing = act_amax.cpu()
        module.input_quantizer.reset_amax()
        module.input_quantizer.axis = None
        module.input_quantizer.amax = act_amax.amax().to(dtype=dtype, device=device)

        # Some channel could have 0 amax which causes scale_a to overflow. Explicitly mask them out here
        epsilon = 1.0 / (1 << 31)
        if scale_a.min() <= epsilon:
            zero_mask = act_amax <= epsilon
            scale_a[zero_mask] = 1
        scale_a = scale_a.clamp(min=1e-4, max=1e4)
        apply_pre_quant_scale_and_smooth(module, scale_a)

    names = module_name_maps(model)
    smoothed_modules = 0
    for name, module in names.name_to_module.items():
        if is_quantized_linear(module):
            if not hasattr(module.input_quantizer, "_amax"):
                warnings.warn(f"{name} is not calibrated, skip smoothing")
                continue
            if module.input_quantizer.num_bits != 8 or module.weight_quantizer.num_bits != 8:
                warnings.warn(f"Only int8 smoothing is supported, skip {name}")
                continue
            if module.input_quantizer.axis != -1:
                warnings.warn(f"Only per-channel smoothing is supported, skip {name}")
                continue

            assert module.input_quantizer._amax.numel() > 1, (
                f"Error: {name} has only one channel to smooth"
            )

            with enable_weight_access_and_writeback(module, model, names):
                postprocess(module)

            smoothed_modules += 1
    print_rank_0(f"Smoothed {smoothed_modules} modules")


def awq(
    model: nn.Module,
    forward_loop: ForwardLoop | None = None,
    algorithm: str = "awq_lite",
    **kwargs,
):
    """Apply AWQ to the model.

    Args:
        model: Model to be calibrated.
        forward_loop: A callable which takes the model as argument and
            forwards calibration data through the model.

    See :class:`AWQFullCalibConfig <modelopt.torch.quantization.config.AWQFullCalibConfig>` for
    details on the remaining arguments.
    """
    _warn_if_fused_experts_skipped(model, algorithm)
    with SequentialQuantizer.convert_to_single_quantizer(model):
        if algorithm in ["awq_full", "awq_lite"]:
            awq_lite(model, forward_loop, **kwargs)

        if algorithm in ["awq_full", "awq_clip"]:
            awq_clip(model, forward_loop, **kwargs)

    # Special handling for SequentialQuantizer
    # Pre-compute the name maps to avoid O(n^2) complexity in enable_weight_access_and_writeback
    names = module_name_maps(model)
    for name, module in model.named_modules():
        if is_quantized_linear(module) and isinstance(module.weight_quantizer, SequentialQuantizer):
            with enable_weight_access_and_writeback(module, model, names):
                max_calibrate(module, lambda linear: linear.weight_quantizer(module.weight))


def _finish_awq_stats_collection(model: nn.Module) -> None:
    # Load local stats before syncing activation amax so they cannot overwrite the shared values.
    finish_stats_collection(model)
    with set_quantizer_by_cfg_context(
        model,
        [{"quantizer_name": "*weight_quantizer", "enable": False}],
    ):
        max_calibrate(model, lambda model: None, distributed_sync=True)


@torch.no_grad()
def awq_lite(
    model: nn.Module,
    forward_loop: ForwardLoop,
    alpha_step: float = 0.1,
    debug: bool = False,
    use_weight_scale: bool = True,
    **kwargs,
):
    """Lite version of AWQ.

    Args:
        model: Model to be calibrated.
        forward_loop: A callable which takes the model as argument and
            forwards calibration data through the model.

    See :class:`AWQLiteCalibConfig <modelopt.torch.quantization.config.AWQLiteCalibConfig>` for
    details on the remaining arguments.
    """
    if forward_loop is None:
        warnings.warn("forward_loop must be provided for awq_lite; skipping awq_lite")
        return

    class AWQLiteHelper:
        cache_mode: bool = False

        def __init__(self, module, name):
            self.name = name
            self.act_scale = 0.0
            self.num_cache_steps = 0
            self.num_search_steps = 0
            self.block_size = _get_awq_quantizer_block_size(module.weight, module.weight_quantizer)
            self.weight_scale = (
                get_weight_scale(module.weight, self.block_size) if use_weight_scale else None
            )
            self.loss = {
                k.item(): torch.zeros((), device=module.weight.device, dtype=torch.float32)
                for k in torch.arange(0, 1.0 + alpha_step, alpha_step)
            }
            self.best_scale = None
            self.best_alpha = None
            self.is_input_quantized = module.input_quantizer.is_enabled
            self.num_tokens = 0
            self.module = module
            self.is_enabled = True

        def setup(self):
            module = self.module
            bind_forward_method(module, forward, "_forward_no_awq")
            if module.input_quantizer.is_enabled:
                module.input_quantizer.disable()
                if module.input_quantizer.axis not in [None, -1]:
                    self.is_enabled = False
                    return
                module.input_quantizer.axis = -1

        def cleanup(self):
            module = self.module
            if hasattr(module, "_if_calib"):
                delattr(module, "_if_calib")
            unpatch_forward_method(module, "_forward_no_awq")

    def get_weight_scale(weight, block_size=None):
        org_shape = weight.shape
        slice_after_padding = None
        if block_size:
            if org_shape[-1] % block_size != 0:
                slice_after_padding = slice(org_shape[-1])
                weight = F.pad(weight, (0, block_size - org_shape[-1] % block_size), "constant", 0)
                org_shape = weight.shape
            weight = weight.contiguous().view(-1, block_size)
        weight_abs = weight.abs()  # Cache to avoid redundant computation
        weight_abs_amax = weight_abs.amax(dim=1, keepdim=True)
        scale = weight_abs / (weight_abs_amax + torch.finfo(weight.dtype).tiny)
        scale = scale.view(org_shape)
        if slice_after_padding is not None:
            scale = scale[..., slice_after_padding]
        scale = scale.mean(0).to(torch.float32)
        return scale

    def get_act_scale(x):
        return x.abs().contiguous().view(-1, x.shape[-1]).mean(0).to(torch.float32)

    def get_scale(x_max, w_max, alpha, tensor_parallel_group=None):
        scales = x_max.pow(alpha)
        if use_weight_scale:
            scales = scales / (
                w_max.to(x_max.device).pow(1 - alpha) + torch.finfo(torch.float32).tiny
            )
        scales = scales.clamp(min=1e-4, max=1e4).view(-1)
        scales = (scales / (scales.max() * scales.min()).sqrt()).view(-1)
        if tensor_parallel_group and tensor_parallel_group.is_initialized():
            dist.all_reduce(scales, op=dist.ReduceOp.SUM, group=tensor_parallel_group.group)
            scales /= tensor_parallel_group.world_size()
        return scales

    def update_loss(self, out, out_actual, alpha):
        out_actual = out_actual[0] if isinstance(out_actual, tuple) else out_actual
        out = out[0] if isinstance(out, tuple) else out
        out = out.to_local() if hasattr(out, "to_local") else out
        out_actual = out_actual.to_local() if hasattr(out_actual, "to_local") else out_actual
        loss = (out - out_actual).float().pow(2).mean()
        self.awq_lite.loss[alpha] += loss.to(self.awq_lite.loss[alpha].device)

    def update_best_params(self):
        if not self.awq_lite.is_enabled:
            return
        self.awq_lite.loss.update({k: float(v) for k, v in self.awq_lite.loss.items()})
        self.awq_lite.best_alpha = min(self.awq_lite.loss, key=self.awq_lite.loss.get)
        self.awq_lite.best_scale = get_scale(
            self.awq_lite.act_scale,
            self.awq_lite.weight_scale,
            self.awq_lite.best_alpha,
            (
                self.parallel_state.tensor_parallel_group
                if is_quantized_column_parallel_linear(self)
                else None
            ),
        )

    def forward(self, input, *args, **kwargs):
        # Collect actual output without quantization
        self.weight_quantizer.disable()
        if hasattr(self.input_quantizer, "_pre_quant_scale"):
            delattr(self.input_quantizer, "_pre_quant_scale")
        if hasattr(self.weight_quantizer, "_pre_quant_scale"):
            delattr(self.weight_quantizer, "_pre_quant_scale")
        out_actual, gemm_input = forward_and_gemm_input(
            self, self._forward_no_awq, input, *args, **kwargs
        )
        self.weight_quantizer.enable()

        if input.numel() == 0 or not self.awq_lite.is_enabled:
            # For MoEs, some experts might see 0 tokens
            return out_actual

        if AWQLiteHelper.cache_mode:
            # Get local tensor from Dtensor
            gemm_input = gemm_input.to_local() if hasattr(gemm_input, "to_local") else gemm_input

            self.awq_lite.act_scale += get_act_scale(self.input_quantizer(gemm_input))
            self.awq_lite.num_cache_steps += 1
            self.awq_lite.num_tokens += gemm_input.numel() / gemm_input.shape[-1]
            if self.awq_lite.is_input_quantized:
                with set_quantizer_by_cfg_context(
                    self.input_quantizer, [{"quantizer_name": "*", "enable": True}]
                ):
                    max_calibrate(
                        self.input_quantizer, lambda quantizer: quantizer(gemm_input), False
                    )
            return out_actual

        for alpha in self.awq_lite.loss:
            awq_scale = get_scale(
                self.awq_lite.act_scale,
                self.awq_lite.weight_scale,
                alpha,
                (
                    self.parallel_state.tensor_parallel_group
                    if is_quantized_column_parallel_linear(self)
                    else None
                ),
            )
            self.input_quantizer.pre_quant_scale = (1 / awq_scale).to(self.weight.dtype)
            self.weight_quantizer.pre_quant_scale = awq_scale.to(self.weight.dtype)
            out = self._forward_no_awq(input, *args, **kwargs)
            update_loss(self, out, out_actual, alpha)

        self.awq_lite.num_search_steps += 1

        # Now forward the actual output without any quantization
        return out_actual

    # Pre-compute the name maps ONCE to avoid O(n^2) complexity in enable_weight_access_and_writeback
    names = module_name_maps(model)
    for name, module in names.name_to_module.items():
        if is_quantized_linear(module) and module.weight_quantizer.is_enabled:
            with enable_weight_access_and_writeback(module, model, names):
                module.awq_lite = AWQLiteHelper(module, name)
            module.awq_lite.setup()

    # Collect activation scale values
    AWQLiteHelper.cache_mode = True
    print_rank_0("awq_lite: Caching activation statistics...")

    # Lets enable stats collection
    # This will collect amax for input_quantizers and KV quantizers during the caching mode forward pass
    enable_stats_collection(model)
    forward_loop(model)

    _finish_awq_stats_collection(model)

    def sync_act_scale_across_dp(module, data_parallel_group):
        """Sync activation scale across Data Parallel (DP)."""
        if data_parallel_group.is_initialized():
            dist.all_reduce(
                module.awq_lite.act_scale, op=dist.ReduceOp.AVG, group=data_parallel_group.group
            )

    for name, module in model.named_modules():
        if (
            is_quantized_linear(module)
            and hasattr(module, "awq_lite")
            and module.awq_lite.num_cache_steps > 0
        ):
            # Hack: MoEs forward all tokens through all experts if _if_calib is True
            module._if_calib = True
            module.awq_lite.act_scale = module.awq_lite.act_scale / module.awq_lite.num_cache_steps

            has_nan_local = torch.any(torch.isnan(module.awq_lite.act_scale))
            if use_weight_scale:
                has_nan_local = has_nan_local or torch.any(
                    torch.isnan(module.awq_lite.weight_scale)
                )
            has_nan = DistributedProcessGroup.get_dist_syncd_obj(
                has_nan_local, module.parallel_state.data_parallel_group, lambda objs: any(objs)
            )

            if has_nan:
                module.awq_lite.is_enabled = False
            else:
                sync_act_scale_across_dp(
                    module,
                    module.parallel_state.data_parallel_group,
                )

    # Disable AWQ search for uncalibrated experts (num_cache_steps == 0) to
    # prevent get_scale() crash on float act_scale. Max calibration and neutral
    # pre_quant_scale are applied in the postprocessing loop below.
    for name, module in model.named_modules():
        if (
            is_quantized_linear(module)
            and hasattr(module, "awq_lite")
            and module.awq_lite.num_cache_steps == 0
        ):
            module.awq_lite.is_enabled = False

    AWQLiteHelper.cache_mode = False
    print_rank_0("awq_lite: Searching parameters...")
    with torch.no_grad():
        forward_loop(model)

    def postprocess(module, name):
        update_best_params(module)
        if hasattr(module.weight_quantizer, "_pre_quant_scale"):
            delattr(module.weight_quantizer, "_pre_quant_scale")
        if hasattr(module.input_quantizer, "_pre_quant_scale"):
            delattr(module.input_quantizer, "_pre_quant_scale")
        if module.awq_lite.is_input_quantized:
            if module.input_quantizer.amax is not None:
                act_amax = module.input_quantizer.amax
                # TODO: make this a buffer after we support only heterogeneous checkpointing for MCore
                module.input_quantizer._amax_for_smoothing = act_amax.cpu()
                module.input_quantizer.reset_amax()
                module.input_quantizer.axis = None
                module.input_quantizer.amax = act_amax.amax()
                module.input_quantizer.enable()
            # for dynamic quantization, there is no amax, so we just enable the quantizer
            else:
                module.input_quantizer.enable()

        if module.awq_lite.is_enabled:
            apply_pre_quant_scale_and_smooth(module, 1.0 / module.awq_lite.best_scale)
        else:
            warnings.warn(f"awq_lite: Disabling for {name}, quantizing with max calibration.")
            max_calibrate(module, lambda module: module.weight_quantizer(module.weight))

    for name, module in model.named_modules():
        if hasattr(module, "awq_lite"):
            # Flag modules whose search pass missed them despite cache hits, so
            # they fall through to the neutral-scale path below.
            if module.awq_lite.num_cache_steps > 0 and module.awq_lite.num_search_steps == 0:
                module.awq_lite.is_enabled = False
                warnings.warn(
                    "awq_lite: Calling `forward_loop(model)` the second time did not forward"
                    f" data through the {name}. Please provide a valid `forward_loop` function"
                    " that can be used to forward data through the model many times."
                )

            if not module.awq_lite.is_enabled:
                # Expert is disabled — uncalibrated (no cache-pass tokens, set
                # at the pre-search pass above), had NaN in act/weight scales,
                # or saw no search-pass tokens. Max-calibrate weights and apply
                # a neutral (all-ones) pre_quant_scale so the exporter sees a
                # consistent nvfp4_awq format across all expert linears in an
                # MoE group.
                # NOTE: ones-scale must be registered OUTSIDE enable_weight_access_and_writeback
                # because HF accelerate post_forward drops newly-registered submodule buffers.
                warnings.warn(
                    f"awq_lite: Forcing pre_quant_scale=1 for {name} because the expert "
                    "was not properly exercised during calibration. This may degrade accuracy; "
                    "consider increasing calibration size or using a more diverse dataset."
                )
                with enable_weight_access_and_writeback(module, model, names):
                    max_calibrate(module, lambda module: module.weight_quantizer(module.weight))
                    w_shape, w_dtype, w_device = (
                        module.weight.shape[1],
                        module.weight.dtype,
                        module.weight.device,
                    )
                module.input_quantizer._enable_pre_quant_scale = True
                module.input_quantizer.pre_quant_scale = torch.ones(
                    w_shape,
                    dtype=w_dtype,
                    device=w_device,
                )
                # Mirror the calibrated postprocess path, gated on
                # is_input_quantized so weight-only AWQ configs (where
                # setup() never disabled input_quantizer) stay untouched.
                # Collapse any per-channel _amax left over from cache_mode
                # max_calibrate into a per-tensor scalar so
                # preprocess_linear_fusion's numel==1 assertion passes, and
                # re-enable the quantizer (awq_lite.setup disabled it).
                if module.awq_lite.is_input_quantized:
                    if module.input_quantizer.amax is not None:
                        act_amax = module.input_quantizer.amax
                        module.input_quantizer._amax_for_smoothing = act_amax.cpu()
                        module.input_quantizer.reset_amax()
                        module.input_quantizer.axis = None
                        module.input_quantizer.amax = act_amax.amax()
                    module.input_quantizer.enable()
            else:
                with enable_weight_access_and_writeback(module, model, names):
                    postprocess(module, name)

            module.awq_lite.cleanup()
            if not debug:
                delattr(module, "awq_lite")


@torch.no_grad()
def awq_clip(
    model: nn.Module,
    forward_loop: ForwardLoop,
    max_co_batch_size: int = 1024,
    max_tokens_per_batch: int = 64,
    min_clip_ratio: float = 0.5,
    shrink_step: float = 0.05,
    debug: bool = False,
    **kwargs,
):
    """AWQ-Clip variant.

    Args:
        model: Model to calibrate.
        forward_loop: A callable that runs the forward pass of the model.

    See :class:`AWQClipCalibConfig <modelopt.torch.quantization.config.AWQClipCalibConfig>` for
    details on the remaining arguments.
    """
    assert forward_loop is not None, "forward_loop must be provided for awq_clip"

    class AWQClipHelper:
        def __init__(self, module):
            self.num_tokens = 0
            self.block_size = _get_awq_quantizer_block_size(module.weight, module.weight_quantizer)

            # Cache the original amax
            module.weight_quantizer.reset_amax()
            enable_stats_collection(module.weight_quantizer)
            module.weight_quantizer(module.weight)
            finish_stats_collection(module.weight_quantizer)
            self.w_amax = module.weight_quantizer.amax.clone()

            co, ci = module.weight.shape
            clip_ratios = [
                round(float(k), 2) for k in torch.arange(min_clip_ratio, 1.0, shrink_step)
            ] + [1.0]
            shape = () if self.is_per_tensor_clip(module) else (co, math.ceil(ci / self.block_size))
            # One buffer for every candidate's loss, which the data-parallel sync reduces in place.
            self.loss_buffer = torch.zeros(len(clip_ratios), *shape, device=module.weight.device)
            self.loss = dict(zip(clip_ratios, self.loss_buffer))
            self.best_clip_val = None
            self.best_loss = None

            self.is_input_quantized = module.input_quantizer.is_enabled
            module.weight_quantizer.disable()

        def is_per_tensor_clip(self, module):
            quantizer = module.weight_quantizer
            is_dynamic_w_per_tensor = (
                hasattr(quantizer, "block_sizes")
                and quantizer.block_sizes.get("type", None) == "dynamic"
                and quantizer.axis is None
            )
            is_per_tensor = quantizer.axis is None and quantizer.block_sizes is None
            return is_dynamic_w_per_tensor or is_per_tensor

    def update_best_params(self):
        self.awq_clip.best_loss = torch.ones_like(self.awq_clip.w_amax) * float("inf")
        self.awq_clip.best_clip_val = torch.zeros_like(self.awq_clip.w_amax)

        for shrink, loss in self.awq_clip.loss.items():
            loss = loss.view_as(self.awq_clip.w_amax)
            indices = loss < self.awq_clip.best_loss
            self.awq_clip.best_loss = torch.where(indices, loss, self.awq_clip.best_loss)
            self.awq_clip.best_clip_val = torch.where(
                indices, self.awq_clip.w_amax * shrink, self.awq_clip.best_clip_val
            )

    def sync_across_dp(module):
        """Average the clip search over the data-parallel ranks, so every replica picks one clip.

        Once, after the forwards: a module's forward count, as an MoE expert's, can differ by rank.
        """
        group = module.parallel_state.data_parallel_group
        if not group.is_initialized():
            return
        losses = module.awq_clip.loss_buffer
        dist.all_reduce(losses, op=dist.ReduceOp.SUM, group=group.group)
        losses /= group.world_size()
        tokens = torch.tensor(module.awq_clip.num_tokens, device=losses.device)
        dist.all_reduce(tokens, op=dist.ReduceOp.SUM, group=group.group)
        module.awq_clip.num_tokens = int(tokens.item())

    def _clip_search(self, inputs, co_bsz=256, max_tokens=16):
        if inputs.numel() == 0:  # no tokens to search with; their loss, a mean over none, is NaN
            return
        weight = self.weight
        self.weight_quantizer.enable()

        if self.awq_clip.is_per_tensor_clip(self):
            # In NVFP4, only the per-tensor amax is clipped
            out_actual = inputs @ self.weight.T
            original_amax = self.weight_quantizer.amax.clone()
            self.awq_clip.num_tokens += inputs.shape[0]
            for shrink in self.awq_clip.loss:
                self.weight_quantizer.amax = original_amax * shrink
                out = inputs @ self.weight_quantizer(self.weight).T
                loss = (out - out_actual).float().pow(2).mean()
                self.awq_clip.loss[shrink] += loss
        else:
            # weight  [co, ci] -> [co, 1, n_block, block_size]
            # inputs  [..., ci] -> [1, max_tokens, n_block, block_size]

            inputs = inputs.view(-1, inputs.shape[-1])  # _, ci
            # Select max_tokens from the total input tokens of count batch * n_token
            inputs = inputs[0 :: max(1, inputs.shape[0] // max_tokens)]  # max_tokens, ci
            self.awq_clip.num_tokens += inputs.shape[0]

            block_size = self.awq_clip.block_size
            co, ci = weight.shape
            if ci % block_size != 0:
                weight = F.pad(weight, (0, block_size - ci % block_size), "constant", 0)
                inputs = F.pad(inputs, (0, block_size - ci % block_size), "constant", 0)
                ci = weight.shape[-1]

            weight = weight.reshape(co, 1, -1, block_size)  # co, 1, n_block, block_size

            # 1, max_tokens, n_block, block_size
            inputs = inputs.reshape(1, inputs.shape[0], -1, block_size)

            for co_batch in range(math.ceil(co / co_bsz)):
                w = weight[co_batch * co_bsz : min((co_batch + 1) * co_bsz, co)]

                org_out = (inputs * w).sum(dim=-1)  # co_bsz, max_tokens, n_block

                for shrink in self.awq_clip.loss:
                    self.weight_quantizer.amax = self.awq_clip.w_amax * shrink
                    quantized_clipped_weight = self.weight_quantizer(self.weight)
                    cur_w = quantized_clipped_weight[
                        co_batch * co_bsz : min((co_batch + 1) * co_bsz, co)
                    ]
                    if cur_w.shape[-1] % block_size != 0:
                        cur_w = F.pad(
                            cur_w,
                            (0, block_size - cur_w.shape[-1] % block_size),
                            "constant",
                            0,
                        )
                    cur_w = cur_w.reshape(w.shape)
                    cur_out = (inputs * cur_w).sum(dim=-1)  # co_bsz, max_tokens, n_block

                    # co_bsz, n_block
                    loss = (cur_out - org_out).float().pow(2).mean(dim=1)

                    del cur_out, cur_w
                    self.awq_clip.loss[shrink][
                        co_batch * co_bsz : min((co_batch + 1) * co_bsz, co)
                    ] += loss
                del org_out

    def forward(name, self, input, *args, **kwargs):
        # input shape : (..., cin)
        # weight shape : (cout, cin)
        # The forward runs first: a fused-norm linear's GEMM input is known only after it.
        out, input = forward_and_gemm_input(self, self._forward_no_awq, input, *args, **kwargs)
        if self.awq_clip.is_input_quantized:
            self.input_quantizer.enable()
            max_calibrate(self.input_quantizer, lambda input_quantizer: input_quantizer(input))
            self.input_quantizer.disable()
        try:
            _clip_search(
                self,
                self.input_quantizer(input),
                max_co_batch_size,
                max_tokens_per_batch,
            )
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                raise RuntimeError(
                    f"Clip search on {name} failed due to CUDA out of memory, try reducing"
                    " max_co_batch_size"
                ) from e
            raise RuntimeError(e)

        # Disable quantization
        self.weight_quantizer.disable()
        return out

    # Pre-compute the name maps to avoid O(n^2) complexity in enable_weight_access_and_writeback
    names = module_name_maps(model)
    for name, module in model.named_modules():
        if (
            is_quantized_linear(module)
            and module.weight_quantizer.is_enabled
            and module.weight_quantizer.block_sizes is not None
        ):
            bind_forward_method(module, partial(forward, name), "_forward_no_awq")
            with enable_weight_access_and_writeback(module, model, names):
                module.awq_clip = AWQClipHelper(module)

    print_rank_0("awq_clip: Estimating parameters...")
    # Lets enable stats collection
    # This will collect amax for input_quantizers and KV quantizers during the caching mode forward pass
    enable_stats_collection(model)
    forward_loop(model)
    _finish_awq_stats_collection(model)

    def postprocess(module):
        update_best_params(module)

        # Load the best clip value (amax)
        module.weight_quantizer.amax = module.awq_clip.best_clip_val
        module.weight_quantizer.enable()
        if module.awq_clip.is_input_quantized:
            module.input_quantizer.enable()

    # Every module's reduction before any weight gather, which an FSDP2 model's postprocess runs.
    for module in model.modules():
        if is_quantized_linear(module) and hasattr(module, "awq_clip"):
            sync_across_dp(module)

    for name, module in model.named_modules():
        if is_quantized_linear(module) and hasattr(module, "awq_clip"):
            if module.awq_clip.num_tokens > 0:
                with enable_weight_access_and_writeback(module, model, names):
                    postprocess(module)

            if not debug:
                delattr(module, "awq_clip")

            unpatch_forward_method(module, "_forward_no_awq")


def _get_awq_quantizer_block_size(tensor: torch.Tensor, quantizer: TensorQuantizer):
    if quantizer.block_sizes is None:
        return None
    if -1 in quantizer.block_sizes:
        blocksize = quantizer.block_sizes[-1]
    elif 1 in quantizer.block_sizes:
        blocksize = quantizer.block_sizes[1]
    else:
        raise ValueError("AWQ requires block quantization along -1 axis")
    return blocksize


def svd(weight, rank):
    original_device = weight.device
    original_dtype = weight.dtype
    # float32 is enough because the factors are cast back to the weight dtype, while float64 is
    # over 20x slower on GPUs with low float64 throughput, such as GB300.
    compute_dtype = torch.float64 if original_dtype == torch.float64 else torch.float32
    u, s, vt = torch.linalg.svd(weight.to(compute_dtype), full_matrices=False)
    us = u[:, :rank] * s[:rank]
    vt = vt[:rank]
    us = us.to(device=original_device, dtype=original_dtype)
    vt = vt.to(device=original_device, dtype=original_dtype)
    if us.shape[1] < rank or vt.shape[0] < rank:
        warnings.warn(
            "The low-rank dimensions do not match the layer dimensions. "
            "Please verify your configuration and model settings. "
            f"Rank is {us.shape[1]} and {vt.shape[0]}"
        )
        us_temp = torch.zeros((us.shape[0], rank), dtype=us.dtype, device=us.device)
        vt_temp = torch.zeros((rank, vt.shape[1]), dtype=vt.dtype, device=vt.device)
        us_temp[:, : us.shape[1]] = us
        vt_temp[: vt.shape[0], :] = vt
        us = us_temp
        vt = vt_temp
    return us, vt


@torch.no_grad()
def svdquant(
    model: nn.Module,
    forward_loop: ForwardLoop | None = None,
    lowrank: int = 32,
    skip_layers: list[str] | None = None,
    **kwargs,
):
    """Lite version of SVDQuant.

    Args:
        model: Model to be calibrated.
        forward_loop: A callable which takes the model as argument and
            forwards calibration data through the model.

    See :class:`SVDQuantConfig <modelopt.torch.quantization.config.SVDQuantConfig>` for
    details on the remaining arguments.
    """

    def is_skipped(name):
        return any(fnmatch.fnmatch(name, pattern) for pattern in skip_layers or [])

    def postprocess(module, name):
        print_rank_0(f"SVD {name}")
        weight = module.weight.data
        us, vt = svd(weight, lowrank)
        module.weight_quantizer.svdquant_lora_a = vt
        module.weight_quantizer.svdquant_lora_b = us
        module.weight.data.sub_(
            module.weight_quantizer.svdquant_lora_b @ module.weight_quantizer.svdquant_lora_a
        )
        module.weight_quantizer.reset_amax()
        module.input_quantizer.reset_amax()

    create_and_replace_svdquant_linear_on_the_fly(model=model)

    # Modules matching `skip_layers` opt out of the SVDQuant algorithm but stay
    # quantized: temporarily disable their quantizers so awq_lite neither smooths
    # their weights nor attaches a pre_quant_scale, then re-enable them so the
    # final max calibration collects their amax like a plain max recipe.
    skipped_quantizers = []
    if skip_layers:
        for name, module in model.named_modules():
            if (
                is_quantized_linear(module)
                and module.weight_quantizer.is_enabled
                and is_skipped(name)
            ):
                print_rank_0(f"SVDQuant skips {name}; quantizing with max calibration.")
                for quantizer in (module.weight_quantizer, module.input_quantizer):
                    if quantizer.is_enabled:
                        quantizer.disable()
                        skipped_quantizers.append(quantizer)

    awq(model, forward_loop, "awq_lite", **kwargs)

    for quantizer in skipped_quantizers:
        quantizer.enable()

    names = module_name_maps(model)
    for name, module in names.name_to_module.items():
        if (
            is_quantized_linear(module)
            and module.weight_quantizer.is_enabled
            and not is_skipped(name)
        ):
            with enable_weight_access_and_writeback(module, model, names):
                postprocess(module, name)
    max_calibrate(model, forward_loop)


@torch.no_grad()
def layerwise_calibrate(
    model: nn.Module,
    forward_loop: ForwardLoop,
    calib_func: Callable,
    **calib_kwargs,
):
    """Layerwise calibration - a layer-by-layer calibration algorithm.

    Runs the full model forward per layer but patches decoder layers with a
    skip / run / capture strategy so that inter-layer logic in parent modules
    (e.g. mask construction) executes naturally without model-specific hooks.

    Every knob arrives through ``calib_kwargs`` from
    :class:`LayerwiseConfig <modelopt.torch.quantization.config.LayerwiseConfig>`, which
    documents them; ``export_dir`` additionally leaves the model in export form, so it
    must not be used for inference afterwards.
    """
    checkpoint_dir = calib_kwargs.pop("checkpoint_dir", None)
    export_dir = calib_kwargs.pop("export_dir", None)
    qdq_from_prev = calib_kwargs.pop("get_qdq_activations_from_prev_layer", True)
    save_every = calib_kwargs.pop("save_every", 1)
    calib_mutates_weights = calib_kwargs.pop("calib_mutates_weights", True)

    if forward_loop is None:
        raise ValueError(
            "forward_loop must not be None for layerwise calibration. "
            "Please provide a valid forward_loop callable."
        )

    transformer_layers = LayerActivationCollector.get_decoder_layers(model)
    if transformer_layers is None or len(transformer_layers) == 0:
        raise ValueError(
            "Could not find transformer layers in model. "
            "Layerwise calibration requires a model with identifiable transformer layers."
        )

    outside_calibrator = _OutsideQuantizerCalibrator(
        model,
        transformer_layers,
        forward_loop,
        calib_func,
        calib_kwargs,
        qdq_from_prev,
    )
    if export_dir is not None and outside_calibrator.enabled:
        raise ValueError(
            "Layerwise export does not support enabled quantizers outside transformer layers. "
            "Calibrate without export_dir, then export the completed model separately."
        )

    num_layers = len(transformer_layers)
    print_rank_0(f"Layerwise calibration: Found {num_layers} transformer layers")

    from modelopt.torch.export.layerwise_export import LAYERWISE_EXPORTER_ATTR, LayerwiseExporter

    exporter = None
    finalize_hint = ""
    if export_dir is not None:
        exporter = getattr(model, LAYERWISE_EXPORTER_ATTR, None)
        if exporter is None:
            exporter = LayerwiseExporter(model, export_dir)
            finalize_hint = (
                f" Call finalize() on model.{LAYERWISE_EXPORTER_ATTR} to write the tail "
                "shard, the index and the config artifacts; it does not load until then."
            )
        # Before calibration, so unsupported models fail in seconds not hours.
        exporter.bind(calibrated_layers=list(transformer_layers))

    ckpt = _CheckpointState.from_folder(
        checkpoint_dir,
        num_layers,
        save_every=save_every,
        calib_mutates_weights=calib_mutates_weights,
        save_layer_state=exporter is None,
        moe_router_weight_after_fc2=bool(_router_weighting(model)),
    )
    start_layer = ckpt.start_layer if ckpt else 0

    if exporter is not None and _reconcile_export_with_resume(
        exporter, checkpoint_dir, start_layer, num_layers
    ):
        warn_rank_0(
            f"Layerwise export: every layer shard in {exporter.export_dir} is already "
            f"written.{finalize_hint}"
        )
        return

    layer_pbar = tqdm(
        total=num_layers,
        initial=start_layer,
        desc="Layerwise calibration",
        disable=not is_master(),
        dynamic_ncols=True,
    )

    def _set_layer_status(status: str):
        layer_pbar.set_postfix_str(status, refresh=True)

    input_getter = LayerActivationCollector(model, status_callback=_set_layer_status)

    try:
        input_getter._patch_all_layers(decoder_layers=transformer_layers)
        resumed_inputs = ckpt.setup_resume(transformer_layers) if ckpt and start_layer > 0 else None

        # Bootstrap: get first layer's inputs (or use resumed inputs).
        layer_inputs = input_getter.get_first_layer_inputs(
            start_layer, resumed_inputs, forward_loop
        )

        for layer_idx in range(start_layer, num_layers):
            layer = transformer_layers[layer_idx]

            def _layer_forward_loop(m, _inputs=layer_inputs):
                for args, kwargs_input in _inputs:
                    # Reset past_key_values to prevent the KV cache from
                    # accumulating across multiple forward replays (e.g.
                    # max_calibrate then Hessian collection in GPTQ).
                    # The layer doesn't need stale KV data — each replay
                    # should start with a fresh cache.
                    if (
                        "past_key_values" in kwargs_input
                        and kwargs_input["past_key_values"] is not None
                    ):
                        kwargs_input = dict(kwargs_input)
                        cache = kwargs_input["past_key_values"]
                        if hasattr(cache, "reset"):
                            cache.reset()
                        else:
                            kwargs_input["past_key_values"] = None
                    m(*args, **kwargs_input)

            is_last = layer_idx + 1 >= num_layers

            with persistent_materialization(layer, writeback=calib_mutates_weights):
                # qdq_from_prev=False: capture before calib_func so the forward
                # replay uses the original FP weights. Disable quantizers too in
                # case any pre-calibration observer behavior would perturb the
                # captured activations.
                if not is_last and not qdq_from_prev:
                    with set_quantizer_by_cfg_context(
                        layer, [{"quantizer_name": "*", "enable": False}]
                    ):
                        next_inputs = input_getter.cache_outputs_for_next_layer_calib(
                            layer, forward_loop
                        )
                    # cache_outputs left this layer in "run" mode with an empty
                    # deque; reset so calib_func's replay hits the real forward.
                    layer._layerwise_calib.mode = "original"

                calib_func(layer, _layer_forward_loop, **calib_kwargs)

                # qdq_from_prev=True: capture after calib_func so the next layer
                # sees QDQ error and any in-place weight updates from this layer.
                if not is_last and qdq_from_prev:
                    next_inputs = input_getter.cache_outputs_for_next_layer_calib(
                        layer, forward_loop
                    )
                    if exporter is not None:
                        # As above, for the fusion probe. Only when one runs: without an
                        # exporter nothing touches the layer before _set_layer_states does.
                        layer._layerwise_calib.mode = "original"
                elif is_last:
                    next_inputs = None

                # After the next-layer capture in both orderings: final state.
                if exporter is not None:
                    exporter.export_layer(layer_idx, layer, layer_inputs)

                if ckpt:
                    ckpt.save(layer_idx, model, transformer_layers, next_inputs)

            layer_pbar.update(1)
            del layer_inputs
            clear_cuda_cache()
            layer_inputs = next_inputs  # noqa: F841 (used in next iteration's closure)
    finally:
        input_getter._unpatch_all_layers()
        layer_pbar.close()

    if ckpt:
        ckpt.full_restore(transformer_layers, model)

    outside_calibrator.calibrate()

    if exporter is not None:
        warn_rank_0(
            f"Layerwise export: wrote every layer shard to {exporter.export_dir}.{finalize_hint}"
        )
        if start_layer > 0:
            warn_rank_0(
                f"This run resumed at layer {start_layer}, so layers 0..{start_layer - 1} "
                "were never re-calibrated; their shards come from the earlier run."
            )

    print_rank_0("Layerwise calibration completed")


@torch.no_grad()
def gptq(
    model: nn.Module,
    forward_loop: ForwardLoop,
    perc_damp: float = 0.01,
    block_size: int = 128,
    fused: bool = True,
    importance_weighted: bool = False,
    hessian_input_dtype: str = "float32",
    local_hessian_scales: bool = False,
):
    """GPTQ quantization.

    Works in two modes depending on ``layerwise.enable`` in the config:

    * **Layerwise** (``layerwise.enable=True``): ``layerwise_calibrate`` calls
      this function once per decoder layer with updated activations, producing
      more accurate Hessian estimates.
    * **Non-layerwise** (``layerwise.enable=False``): called once on the full
      model. All layers are quantized in parallel from the original activations.

    We recommend enabling layerwise calibration (``"layerwise": {"enable": True}``). The
    calibration batch size only trades memory for speed: each forward of an HF fused-MoE layer
    loops over its experts, so batch 1 pays that loop once per sample.

    Per-module steps:

    1. ``max_calibrate`` to set weight amax, running a forward only when an enabled activation
       quantizer needs data-driven amax.
    2. Promote eligible quantizers to ``StaticBlockScaleQuantizer`` (two-level scaling).
    3. Collect Hessian matrices via forward hooks: one per quantized linear layer, and one per
       expert and projection of HF fused-MoE experts, over the tokens routed to that expert.
    4. Blockwise weight updates using the inverse Hessian to compensate for
       rounding error (the core GPTQ column-wise update). An expert no calibration token
       reached has a zero Hessian and gets the plain search, as a dense layer would.

    Each expert Hessian is ``in_features x in_features`` float32, so a large MoE needs
    layerwise calibration to hold only one layer's expert Hessians at a time.

    Args:
        model: The module to quantize — either the full model or a single decoder
            layer when invoked by ``layerwise_calibrate``.
        forward_loop: Callable that replays calibration inputs through *model*.
        perc_damp: Percentage of avg Hessian diagonal for damping (default: 0.01).
        block_size: Block size for GPTQ weight update.
        fused: If True, use fused Triton kernel for NVFP4 static quantization.
        importance_weighted: If True, formats whose codebook search takes a per-input-column
            importance weight it by the square root of the Hessian diagonal.
        hessian_input_dtype: ``"float32"`` or ``"bfloat16"``, the dtype the Hessian GEMM reads
            the activations in; see :class:`GPTQCalibConfig <modelopt.torch.quantization.config.GPTQCalibConfig>`.
        local_hessian_scales: If True, formats with per-group choices pick them by the
            GPTQ-compensated block Hessian; see ``GPTQCalibConfig``.
    """
    total_start = time.time()

    fused_experts = [(n, m) for n, m in model.named_modules() if _is_quant_fused_experts(m)]
    _refuse_packed_gptq_weights(model)

    # TODO: Add support for other scale setting strateiges like weight-mse or local-hessian
    # The Hessian pass below is GPTQ's own forward; max only runs one if activations need amax.
    max_calibrate(model, forward_loop=forward_loop, skip_forward_without_activation_calib=True)

    quantized_layers = [
        (n, m)
        for n, m in model.named_modules()
        if is_quantized_linear(m) and m.weight_quantizer.is_enabled
    ]
    if not quantized_layers and not fused_experts:
        print_rank_0("No quantized linear layers or fused experts found, skipping GPTQ")
        return

    # Every expert Hessian lives from now until its update; a whole large MoE's does not fit.
    expert_hessian_bytes = 0
    expert_devices = set()
    for _, module in fused_experts:
        for _, weight, quantizers, _ in _fused_expert_projections(module):
            expert_hessian_bytes += (
                4 * weight.shape[-1] ** 2 * sum(q.is_enabled for q in quantizers)
            )
            expert_devices.add(weight.device)
    gpus = [d for d in expert_devices if d.type == "cuda"]
    if gpus and expert_hessian_bytes > sum(torch.cuda.mem_get_info(d)[0] for d in gpus):
        warn_rank_0(
            f"GPTQ: the fused-MoE expert Hessians need {expert_hessian_bytes / 2**30:.1f} GiB, more "
            "than the GPUs holding the experts have free, so they spill to host memory and can "
            "exhaust it. Enable layerwise calibration to hold one layer's Hessians at a time."
        )

    def _make_gptq_handle(name, m, weight_quantizer=None, weight=None, log_mse=True):
        quantizer = m.weight_quantizer if weight_quantizer is None else weight_quantizer
        backend = getattr(quantizer, "backend", None)
        if backend is None:
            cls = GPTQHelper
        else:
            cls = _GPTQ_HELPER_REGISTRY.get(backend, GPTQHelper)
        return cls(
            m,
            name,
            offload_to_cpu=True,
            fused=fused,
            importance_weighted=importance_weighted,
            local_hessian_scales=local_hessian_scales,
            hessian_input_dtype=hessian_input_dtype,
            weight_quantizer=weight_quantizer,
            weight=weight,
            log_mse=log_mse,
        )

    names = module_name_maps(model)
    gptq_handles: dict[str, GPTQHelper] = {}
    expert_handles: dict[int, GPTQHelper] = {}  # id(expert weight quantizer) -> helper
    helpers: list[GPTQHelper] = []  # every helper made, freed however the run ends
    hooks = []

    # HF fused-MoE experts: one helper per expert and projection, fed only the tokens routed to that
    # expert. The projection's shared input quantizer runs once per expert forward, so its output is
    # exactly what the expert's F.linear consumes, the input-quantized input dense GPTQ also uses.
    def _make_expert_hook(experts, per_expert):
        def _expert_hook(_input_quantizer, _args, output):
            if experts._grouped_offs is not None:
                # grouped_mm and torch_a2a quantize one expert-sorted batch per projection: split
                # it back per expert by the cumulative token counts, as the eager loop feeds it.
                for idx, start, end in _expert_slices(
                    experts._grouped_offs, experts.num_experts, output.shape[0]
                ):
                    handle = per_expert.get(idx)
                    if handle is not None:
                        handle.accumulate(output[start:end])
                return
            handle = per_expert.get(experts._current_expert_idx)
            if handle is not None:
                handle.accumulate(output)

        return _expert_hook

    def _restore_forwards():
        for hook in hooks:
            hook.remove()
        hooks.clear()
        for handle in gptq_handles.values():
            handle.cleanup()

    # One scope from the first patched forward to the last update: any failure, Ctrl-C included,
    # leaves no linear feeding an abandoned helper and no Hessian alive with the traceback.
    try:
        for name, m in quantized_layers:
            handle = gptq_handles[name] = _make_gptq_handle(name, m)
            helpers.append(handle)
            handle.setup()

        for name, module in fused_experts:
            with enable_weight_access_and_writeback(module, model, names):
                for weight_name, weight, quantizers, input_quantizer in _fused_expert_projections(
                    module
                ):
                    # This rank's experts, in quantizer order: an expert-parallel weight is a
                    # DTensor whose index names a global expert and all-gathers every expert. An
                    # expert's logged error would cost two full matmuls; gptq() logs a summary.
                    local = module._local_experts(weight)
                    per_expert = {
                        idx: _make_gptq_handle(
                            f"{name}.{weight_name}.{idx}", module, q, local[idx], log_mse=False
                        )
                        for idx, q in enumerate(quantizers)
                        if q.is_enabled
                    }
                    helpers.extend(per_expert.values())
                    if per_expert:
                        module._weight_input_capture = True
                        expert_handles.update((id(quantizers[i]), h) for i, h in per_expert.items())
                        hooks.append(
                            input_quantizer.register_forward_hook(
                                _WeightInputHook(_make_expert_hook(module, per_expert))
                            )
                        )

        placement = Counter(str(h.hessian.device) for h in helpers)
        print_rank_0(
            f"Computing Hessians for {len(gptq_handles)} linear layers and "
            f"{len(expert_handles)} fused-expert weights ({expert_hessian_bytes / 2**30:.1f} GiB, "
            f"on {', '.join(f'{d} x{n}' for d, n in sorted(placement.items()))})..."
        )

        with (
            set_quantizer_by_cfg_context(
                model, [{"quantizer_name": "*weight_quantizer", "enable": False}]
            ),
            track_calib_forward_memory(),
        ):
            forward_loop(model)
        _restore_forwards()

        for handle in helpers:
            handle.sync_hessian_across_dp()

        print_rank_0("Updating weights using GPTQ algorithm...")
        # Linears whose weights are readable as they are, such as a layerwise run's materialized
        # layer, whose sequential-MoE experts are each a linear, update spread over the GPUs as
        # fused experts do below; the rest, tensor-parallel shards included, each open their weight
        # window.
        readable = {
            name: handle
            for name, handle in gptq_handles.items()
            if not requires_weight_materialization(handle.module, model, names)
            and not is_quantized_parallel_linear(handle.module)
        }
        # A weight left to its window may also be a later linear's, which the batch would update
        # first, and before the window opens its storage cannot be compared: all then update in
        # turn.
        if len(readable) < len(gptq_handles):
            readable = {}
        # Weights in one storage, tied ones or views that may overlap, update in turn, each reading
        # the last one's result; a sequential MoE's experts each have their own storage and stay
        # spread.
        storage = {
            name: (handle.module.weight.device, handle.module.weight.untyped_storage().data_ptr())
            for name, handle in readable.items()
        }
        shared = Counter(storage.values())
        readable = {n: h for n, h in readable.items() if shared[storage[n]] == 1}
        update_expert_weights(
            [(handle, handle.module.weight) for handle in readable.values()], block_size, perc_damp
        )
        for name, handle in gptq_handles.items():
            if name in readable:
                continue
            with enable_weight_access_and_writeback(handle.module, model, names):
                handle.update_weights(block_size, perc_damp)
        for name, module in fused_experts:
            with enable_weight_access_and_writeback(module, model, names):
                work = [
                    (expert_handles.pop(id(quantizer)), weight)
                    for weight, quantizer in module.iter_weights_for_calibration()
                    if id(quantizer) in expert_handles
                ]
                updated = len(work)
                unreached = sum(handle.n_samples == 0 for handle, _ in work)
                update_expert_weights(work, block_size, perc_damp)
                # Its weight slices would keep this module's onloaded weights alive past the window.
                del work
            if updated:
                print_rank_0(
                    f"[{name}] GPTQ updated {updated} expert weights, {unreached} of them never "
                    "reached by calibration"
                )
    finally:
        _restore_forwards()  # nothing left to restore after a successful calibration
        for handle in helpers:
            handle.free()  # each update frees its own helper; this frees those a failure left

    clear_cuda_cache()
    print_rank_0(f"GPTQ time: {time.time() - total_start:.2f}s")


# calibrate() runs it on the whole model before any requested stage, layerwise or not, runs.
gptq.check_before_calibration = _refuse_packed_gptq_weights


# Calibration rows squared at a time, bounding imatrix's float32 temporaries to this slice of an
# input rather than twice the whole of it.
_IMATRIX_ROW_CHUNK = 1024
# CUDA reductions over about 1,024 rows or more stage partial sums in a global buffer that grows
# with the input, so longer GPU inputs are reduced in groups of this many rows.
_IMATRIX_GPU_GROUP = 512


def _imatrix_sum_of_squares(x: torch.Tensor) -> torch.Tensor:
    """Per-column sum of squares of the rows of ``x``, in float32."""
    if not (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32)):
        # On a CPU vector_norm copies the whole input to float32 first, and it rejects float64,
        # so square float32 slices of the input instead.
        return sum(rows.float().square().sum(dim=0) for rows in x.split(_IMATRIX_ROW_CHUNK))
    if x.shape[0] > _IMATRIX_GPU_GROUP**2:
        # Bound the group sums, and the reduction over them, to _IMATRIX_GPU_GROUP rows too.
        return sum(_imatrix_sum_of_squares(rows) for rows in x.split(_IMATRIX_GPU_GROUP**2))
    # On a GPU vector_norm squares and sums in float32 inside the kernel, without a float32 copy.
    if x.shape[0] <= 3 * _IMATRIX_GPU_GROUP:
        # Launches dominate at this size, so one reduction is fastest, and up to here it stages no
        # more than squaring float32 slices would.
        return torch.linalg.vector_norm(x, 2, dim=0, dtype=torch.float32).square_()
    full = x.shape[0] // _IMATRIX_GPU_GROUP * _IMATRIX_GPU_GROUP
    groups = x[:full].reshape(-1, _IMATRIX_GPU_GROUP, x.shape[1])
    sum_sq = torch.linalg.vector_norm(groups, 2, dim=1, dtype=torch.float32).square_().sum(dim=0)
    if full < x.shape[0]:
        sum_sq += torch.linalg.vector_norm(x[full:], 2, dim=0, dtype=torch.float32).square_()
    return sum_sq


def _accepting_encoder(registry, quantizer):
    """The encoder ``registry`` holds for ``quantizer``'s backend, if it accepts ``quantizer``."""
    backend = getattr(quantizer, "backend", None)
    encoder = registry.get(backend) if isinstance(backend, str) else None
    return encoder if encoder is not None and encoder.accepts(quantizer) else None


def _imatrix_encodes(quantizer) -> bool:
    """Whether imatrix calibration encodes the weight ``quantizer`` quantizes."""
    return _accepting_encoder(_IMATRIX_ENCODER_REGISTRY, quantizer) is not None


@torch.no_grad()
def imatrix_calibrate(model: nn.Module, forward_loop: ForwardLoop | None = None):
    """Encode weights once with their inputs' per-column second moments, llama.cpp's imatrix.

    After ``max_calibrate``, one forward with weight fake-quant disabled accumulates
    ``E[x_j^2]`` over the inputs of every weight whose quantizer backend registered an imatrix
    encoder (see :func:`~modelopt.torch.quantization.utils.calib_utils.register_imatrix_encoder`)
    and accepts the quantizer. Each such weight is then encoded once, its search weighted by that
    statistic, and replaced by its fake-quantized value. Dense quantized linears and HF fused-MoE
    experts (one statistic per expert, over the tokens routed to it) are both covered. Encoders
    skip a quantizer that already holds final codes, so ``[gptq, imatrix]`` runs GPTQ where it
    applies and imatrix on any weight it leaves.
    """
    if forward_loop is None:
        warn_rank_0("imatrix: no forward_loop given; skipping imatrix calibration")
        return
    names = module_name_maps(model)
    target_modules, encoders = _encoder_targets(names, _IMATRIX_ENCODER_REGISTRY, "imatrix")
    # id(weight quantizer) -> [sum of x^2 per column, token count]
    targets: dict[int, list] = {qid: [None, 0] for qid in encoders}

    # TODO: sum the statistics across data-parallel ranks, as max_calibrate syncs amax.
    if targets and dist_is_initialized() and dist_size() > 1:
        warn_rank_0(
            "imatrix: statistics are not synced across ranks, so ranks that calibrate on "
            "different data may encode different codes. Treat imatrix as single-rank for now."
        )

    # The forward below collects what imatrix needs; max only runs one if activations need it.
    max_calibrate(model, forward_loop, skip_forward_without_activation_calib=True)
    if not targets:
        print_rank_0("imatrix: no weight quantizer has an imatrix encoder, skipping")
        return

    def capture(quantizer, _weight, inputs):
        entry = targets.get(id(quantizer))
        if entry is None:
            return
        inputs = inputs.to_local() if hasattr(inputs, "to_local") else inputs
        x = inputs.detach().reshape(-1, inputs.shape[-1])
        if x.shape[0] == 0:
            return
        sum_sq = _imatrix_sum_of_squares(x)
        entry[0] = sum_sq if entry[0] is None else entry[0] + sum_sq
        entry[1] += x.shape[0]

    handles = _register_weight_input_hooks(model, names, capture)
    try:
        with set_quantizer_by_cfg_context(
            model, [{"quantizer_name": "*weight_quantizer", "enable": False}]
        ):
            forward_loop(model)
    finally:
        for handle in handles:
            handle.remove()

    def encode(weight, quantizer):
        """Encode one weight weighted by its inputs' per-column second moments."""
        sum_sq, count = targets[id(quantizer)]
        second_moments = None if count == 0 else sum_sq.to(weight.device) / count
        kept = encoders[id(quantizer)].encode(weight, quantizer, second_moments)
        if kept is not weight:
            weight.copy_(kept)

    encoded = _encode_weights(model, names, target_modules, encoders, encode)
    print_rank_0(f"imatrix: encoded {encoded} weights")


def _encoder_target_modules(names, registry):
    """The modules holding weights a registered encoder accepts, and ``{id(quantizer): encoder}``."""
    encoders: dict[int, Any] = {}
    target_modules = []
    for name, module in names.name_to_module.items():
        if not isinstance(module, QuantModule):
            continue
        accepted = {
            id(q): encoder
            for q in module.iter_weight_quantizers_for_calibration()
            if (encoder := _accepting_encoder(registry, q)) is not None
        }
        if accepted:
            target_modules.append((name, module))
            encoders.update(accepted)
    return target_modules, encoders


def _encoder_targets(names, registry, algorithm: str):
    """The modules holding weights a registered encoder accepts, and ``{id(quantizer): encoder}``.

    Taken before a forward disables every weight quantizer. A weight an encoder cannot take is
    refused here, before any forward or calibration state changes; otherwise it would fail only
    after calibration, with the earlier weights already encoded.
    """
    target_modules, encoders = _encoder_target_modules(names, registry)
    for name, module in target_modules:
        _refuse_packed_weights(name, module, algorithm, lambda q: id(q) in encoders)
        for weight, quantizer in module.iter_weights_for_calibration():
            if id(quantizer) in encoders:
                try:
                    encoders[id(quantizer)].validate(weight, quantizer)
                except (ValueError, TypeError) as e:
                    raise type(e)(f"{algorithm} cannot encode a weight of {name}: {e}") from e
    return target_modules, encoders


def _refuse_packed_imatrix_weights(model: nn.Module) -> None:
    """Refuse the packed weights imatrix would encode, before any calibration state changes."""
    target_modules, encoders = _encoder_target_modules(
        module_name_maps(model), _IMATRIX_ENCODER_REGISTRY
    )
    for name, module in target_modules:
        _refuse_packed_weights(name, module, "imatrix", lambda q: id(q) in encoders)


# calibrate() runs it on the whole model before any requested stage, layerwise or not, runs.
imatrix_calibrate.check_before_calibration = _refuse_packed_imatrix_weights


def _encode_weights(model, names, target_modules, targets, encode) -> int:
    """Call ``encode(weight, quantizer)`` on every weight of ``target_modules`` in ``targets``.

    Weights readable as they stand are grouped by device and encoded by one thread per GPU: a
    model that device_map spreads over GPUs would otherwise keep all but one of them idle.
    Offloaded or sharded weights are encoded in turn, each inside its materialization window.
    Returns how many weights were encoded.
    """
    by_device: dict[torch.device, list] = defaultdict(list)
    encoded = 0
    for _, module in target_modules:
        in_window = requires_weight_materialization(
            module, model, names
        ) or is_quantized_parallel_linear(module)
        with (
            enable_weight_access_and_writeback(module, model, names) if in_window else nullcontext()
        ):
            for weight, quantizer in module.iter_weights_for_calibration():
                if id(quantizer) not in targets:
                    continue
                if in_window:
                    encode(weight, quantizer)
                else:
                    by_device[weight.device].append((weight, quantizer))
                encoded += 1
    _encode_on_each_gpu(by_device, encode)
    return encoded


def _encode_on_each_gpu(by_device, encode):
    """Call ``encode(weight, quantizer)`` on every item, one thread per GPU when several hold items."""
    gpus = [device for device in by_device if device.type == "cuda"]
    if len(gpus) < 2:
        gpus = []
    for device, items in by_device.items():
        if device not in gpus:
            for item in items:
                encode(*item)
    if gpus:
        pending = {device: iter(by_device[device]) for device in gpus}
        run_on_each_gpu(
            gpus, lambda device: next(pending[device], None), lambda item, _: encode(*item)
        )


def _run_weight_scale_calibration(model, forward_loop, scale_algorithm):
    """Run the weight-scale calibration algorithm.

    These algorithms set *weight* scales; activation scales are the caller's concern.
    """
    if scale_algorithm is None:
        scale_algorithm = {"method": "mse"}

    if isinstance(scale_algorithm, ModeloptBaseConfig):
        scale_algorithm = scale_algorithm.model_dump(exclude_unset=True)

    method = scale_algorithm.get("method")
    algo_kwargs = {k: v for k, v in scale_algorithm.items() if k != "method"}
    calib_funcs = {
        "mse": mse_calibrate,
        "local_hessian": local_hessian_calibrate,
        "max": max_calibrate,
    }
    calib_funcs[method](model, forward_loop=forward_loop, **algo_kwargs)


@torch.no_grad()
def lsq(
    model: nn.Module,
    forward_loop: ForwardLoop | None = None,
    scale_algorithm: dict | None = None,
    learnable_amax: list | str = ("post",),
    tied_amax: bool = False,
    quantize_pre_scale: bool = True,
    **kwargs,
):
    """Run scale calibration then convert to LSQ mode.

    Uses separate pre (quant) and post (dequant) amax values.
    Forward: ``w_q = Q_STE(w / s_pre) * s_post`` where ``s = amax / Q_max``.

    Args:
        model: Quantized model.
        forward_loop: Calibration data forward loop.
        scale_algorithm: Calibration algorithm config to run first.
            Dict with 'method' key: 'mse', 'local_hessian', or 'max'.
            Defaults to {'method': 'mse'} if None.
        learnable_amax: Which amax params are learnable: 'pre', 'post',
            ['pre', 'post'], or [].
        tied_amax: If True, pre and post share a single tensor.
        quantize_pre_scale: If False, skip FP8 quantization for the LSQ pre scale.
    """
    _run_weight_scale_calibration(model, forward_loop, scale_algorithm)

    names = module_name_maps(model)
    seen_modules: set[int] = set()
    seen_quantizers: set[int] = set()
    for module in names.name_to_module.values():
        if id(module) in seen_modules or not isinstance(module, QuantModule):
            continue
        seen_modules.add(id(module))
        with enable_weight_access_and_writeback(module, model, names):
            for weight, quantizer in module.iter_weights_for_calibration():
                if id(quantizer) in seen_quantizers:
                    continue
                seen_quantizers.add(id(quantizer))
                if not isinstance(quantizer, StaticBlockScaleQuantizer) or not hasattr(
                    quantizer, "_amax"
                ):
                    continue
                quantizer.enable_lsq(
                    learnable_amax=learnable_amax,
                    tied_amax=tied_amax,
                    quantize_pre_scale=quantize_pre_scale,
                    dtype=weight.dtype,
                )
