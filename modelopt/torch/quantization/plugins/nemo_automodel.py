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

"""Quantization of NeMo AutoModel's grouped MoE experts.

AutoModel's ``GroupedExperts`` stores each projection of its routed experts as one
``[experts, in, out]`` parameter and computes it with one grouped GEMM, which no ``nn.Linear``
quantizer reaches. Its quantized version gives each expert a weight quantizer per projection and
each projection an input quantizer shared by its experts, named as for Hugging Face fused experts
so that the same configs apply. It quantizes the ``experts="torch_mm"`` backend, with the experts
sharded over expert-parallel ranks or not: ``GroupedExperts`` and the DeepEP/HybridEP
``GroupedExpertsDeepEP``. Every rank holds the quantizers of all experts, numbered as in the
checkpoint, and calibrates those of its own.

NVFP4 uses dynamic block scales by default. :func:`load_nvfp4_expert_scales` can restore global
ranges alone or also freeze the checkpoint's block scales. :func:`export_hf_experts` packs the
local projections for HF. Under pipeline parallelism, call :func:`set_data_parallel_group`
before quantizing.
"""

import warnings
from collections.abc import Mapping
from functools import partial

import torch
import torch.distributed
import torch.nn as nn
from nemo_automodel.components.moe import experts as automodel_experts
from nemo_automodel.components.moe.experts import GroupedExperts, GroupedExpertsDeepEP
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Replicate

from ...utils.distributed import DistributedProcessGroup, ParallelState
from ..nn import QuantModuleRegistry, StaticBlockScaleQuantizer, TensorQuantizer
from ..nn.modules.tensor_quantizer import _is_plain_fake_quant, _try_stacked_fake_quant
from ..tensor_quant import static_blockwise_fp4_fake_quant
from ..utils.core_utils import _fsdp2_persistent_parameters
from ..utils.numeric_utils import E2M1_MAX, E4M3_MAX
from .custom import _QuantFunctionalMixin

__all__ = ["export_hf_experts", "load_nvfp4_expert_scales", "set_data_parallel_group"]

# E2M1 max times E4M3 max: an NVFP4 global scale is the amax divided by it.
_NVFP4_AMAX_PER_SCALE = E2M1_MAX * E4M3_MAX


def _quantize_expert_weights(weight: torch.Tensor, quantizers: nn.ModuleList) -> torch.Tensor:
    """Fake-quantize ``[experts, in, out]`` weights per expert, in blocks along ``in``."""
    transposed = weight.transpose(-1, -2).contiguous()
    # One kernel launch for every expert where the format has one.
    quantized = _try_stacked_fake_quant(transposed, quantizers)
    if quantized is None:
        quantized = _try_stacked_fixed_nvfp4(transposed, quantizers)
    if quantized is None:
        quantized = torch.stack([q(w) for q, w in zip(quantizers, transposed, strict=True)])
    return quantized.transpose(-1, -2)


def _try_stacked_fixed_nvfp4(
    weight: torch.Tensor, quantizers: nn.ModuleList
) -> torch.Tensor | None:
    """What each quantizer gives on its slice of ``weight``, when all hold fixed NVFP4 block scales."""
    if not weight.is_cuda or not all(
        type(q) is StaticBlockScaleQuantizer and _is_plain_expert_fake_quant(q) for q in quantizers
    ):
        return None
    pass_through_bwd = {q._pass_through_bwd for q in quantizers}
    if len(pass_through_bwd) > 1:
        return None
    amax = torch.cat([q.amax.reshape(-1, 1) for q in quantizers])
    # Each block's scale is quantized to FP8 relative to its own expert's global amax.
    global_amax = torch.cat(
        [q.global_amax.float().reshape(1, 1).expand(q.amax.numel(), 1) for q in quantizers]
    )
    blocks = weight.reshape(len(amax), -1)
    quantized = static_blockwise_fp4_fake_quant(
        blocks, amax, global_amax, True, E4M3_MAX, weight.dtype, pass_through_bwd.pop()
    )
    return quantized.view_as(weight)


class _FakeQuantWeightGroupedMM(torch.autograd.Function):
    """``grouped_mm(input, fake_quant(weight))`` that recomputes ``fake_quant(weight)`` in backward.

    Slower than saving it, but no copy of every expert's weights stays alive from the forward to the
    backward, which FSDP2 cannot free with the weights it reshards after the forward.
    """

    @staticmethod
    def forward(ctx, input, weight, offs, quantizers, grouped_mm):
        ctx.save_for_backward(input, weight, offs)
        ctx.quantizers, ctx.grouped_mm = quantizers, grouped_mm
        return grouped_mm(input, _quantize_expert_weights(weight, quantizers), offs)

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, offs = ctx.saved_tensors
        with torch.enable_grad():
            weight = weight.detach().requires_grad_()
            quantized = _quantize_expert_weights(weight, ctx.quantizers)
        grad_input = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_input = ctx.grouped_mm(grad_output, quantized.detach().transpose(-1, -2), offs)
        if ctx.needs_input_grad[1]:
            grad_quantized = ctx.grouped_mm(input.transpose(0, 1), grad_output, offs)
            # Through the quantizers' own backward (straight-through, or clipped at the amax).
            (grad_weight,) = torch.autograd.grad(quantized, weight, grad_quantized)
        return grad_input, grad_weight, None, None, None


@QuantModuleRegistry.register({GroupedExperts: "nemo_automodel_GroupedExperts"})
class _QuantGroupedExperts(_QuantFunctionalMixin):
    """``GroupedExperts`` with per-expert weight quantizers and per-projection input quantizers.

    ``recompute_fake_quant_weights`` chooses whether backward quantizes the weights again (less memory)
    or reuses their fake-quantized copy from the forward (faster). By default, ``None``, it quantizes
    them again only under FSDP2, where every rank would otherwise keep a full copy of the experts.
    """

    recompute_fake_quant_weights: bool | None = None

    def _setup(self):
        # GroupedExpertsDeepEP sets n_routed_experts only once expert parallelism is applied.
        n = self.config.n_routed_experts
        self.gate_up_proj_input_quantizer = TensorQuantizer()
        self.gate_up_proj_weight_quantizers = nn.ModuleList(TensorQuantizer() for _ in range(n))
        self.down_proj_input_quantizer = TensorQuantizer()
        self.down_proj_weight_quantizers = nn.ModuleList(TensorQuantizer() for _ in range(n))
        # The weights the grouped GEMMs of the forward in flight multiply, with their quantizers.
        self._register_temp_attribute("_projections", ())

    # ModelOpt discovers export metadata by parameter name. Properties expose AutoModel's
    # native names without registering duplicate modules or changing the HF quantizer paths.
    @property
    def gate_and_up_projs_weight_quantizers(self):
        return self.gate_up_proj_weight_quantizers

    @property
    def gate_and_up_projs_input_quantizer(self):
        return self.gate_up_proj_input_quantizer

    @property
    def down_projs_weight_quantizers(self):
        return self.down_proj_weight_quantizers

    @property
    def down_projs_input_quantizer(self):
        return self.down_proj_input_quantizer

    @property
    def functionals_to_replace(self):
        select_grouped_mm = automodel_experts.select_grouped_mm

        def quantized_select_grouped_mm(use_mxfp8):
            return partial(self._quantized_grouped_mm, grouped_mm=select_grouped_mm(use_mxfp8))

        return [(automodel_experts, "select_grouped_mm", quantized_select_grouped_mm)]

    def forward(self, x, *args, **kwargs):
        # Refuse before AutoModel's forward issues its expert-parallel collectives.
        if any(q.is_enabled for q in self._quantizers()):
            self._check_quantizable()
        try:
            return super().forward(x, *args, **kwargs)
        finally:
            self._projections = ()

    def _forward_grouped_mm(self, x, token_mask, weights, indices, gate_up, down, *args, **kwargs):
        self._set_projections(gate_up, down)
        return super()._forward_grouped_mm(
            x, token_mask, weights, indices, gate_up, down, *args, **kwargs
        )

    def _set_projections(self, gate_up, down):
        """Pair the weights this rank's grouped GEMMs multiply with the quantizers of its experts."""
        experts = self._local_experts()
        self._projections = (
            (
                gate_up,
                self.gate_up_proj_input_quantizer,
                self.gate_up_proj_weight_quantizers[experts],
            ),
            (down, self.down_proj_input_quantizer, self.down_proj_weight_quantizers[experts]),
        )

    def _local_experts(self) -> slice:
        """The experts this rank holds: all of them, or its shard under expert parallelism."""
        n = self.config.n_routed_experts
        weight = self.gate_and_up_projs
        # FSDP2 calibration temporarily exposes a plain tensor of just the local experts.
        # Its persistent parameter still carries the EP mesh and global expert numbering.
        if not isinstance(weight, DTensor) and weight.shape[0] != n:
            weight = _fsdp2_persistent_parameters(self).get((self, "gate_and_up_projs"))
            if not isinstance(weight, DTensor):
                raise RuntimeError("Cannot determine global expert IDs without EP placements.")
        if not isinstance(weight, DTensor):
            return slice(0, n)
        # Each placement describes one mesh axis. For a (2, 4) mesh with (Shard(1), Shard(0)),
        # only mesh axis 1 splits the expert dimension, so its four ranks divide the expert IDs.
        dims = [i for i, p in enumerate(weight.placements) if p.is_shard(0)]
        if not dims:
            return slice(0, n)
        if len(dims) > 1:
            raise NotImplementedError(
                f"{type(self).__name__} supports experts sharded over one mesh dimension, got "
                f"{weight.placements}."
            )
        ep_axis = dims[0]
        if n % weight.device_mesh.size(ep_axis):
            raise NotImplementedError("AutoModel requires evenly sharded experts.")
        per_rank = n // weight.device_mesh.size(ep_axis)
        start = weight.device_mesh.get_local_rank(ep_axis) * per_rank
        return slice(start, start + per_rank)

    def _recomputes_weights(self) -> bool:
        """Whether backward quantizes the weights again: the user's choice, else only under FSDP2."""
        if self.recompute_fake_quant_weights is not None:
            return self.recompute_fake_quant_weights
        if isinstance(self, FSDPModule):
            return True
        # Wrapped with its block, FSDP2 gathers these weights into plain tensors for the forward. It
        # marks the module too when only expert parallelism shards them, but they stay DTensors.
        return getattr(self, "_is_fsdp_managed_module", False) and not isinstance(
            self.gate_and_up_projs, DTensor
        )

    def _quantized_grouped_mm(self, input, weight, offs, *, grouped_mm):
        """``grouped_mm`` on the fake-quantized input and weight of one projection."""
        # The forward casts the stored weights to the activation dtype and hands the GEMMs these.
        for projection_weight, input_quantizer, weight_quantizers in self._projections:
            if weight is projection_weight:
                break
        else:
            raise RuntimeError(f"{type(self).__name__} ran a grouped GEMM on none of its weights.")
        input = input_quantizer(input)
        if not any(q.is_enabled for q in weight_quantizers):
            return grouped_mm(input, weight, offs)
        # Quantizers that calibrate or run hooks must run once per forward, as they would unfused.
        if (
            torch.is_grad_enabled()
            and self._recomputes_weights()
            and all(_is_plain_expert_fake_quant(q) for q in weight_quantizers)
        ):
            return _FakeQuantWeightGroupedMM.apply(
                input, weight, offs, weight_quantizers, grouped_mm
            )
        return grouped_mm(input, _quantize_expert_weights(weight, weight_quantizers), offs)

    def _quantizers(self):
        yield self.gate_up_proj_input_quantizer
        yield from self.gate_up_proj_weight_quantizers
        yield self.down_proj_input_quantizer
        yield from self.down_proj_weight_quantizers

    def _check_backend(self):
        if not self.use_torch_mm or self.use_mxfp8:
            raise NotImplementedError(
                f"{type(self).__name__} quantizes the experts' torch._grouped_mm GEMMs only: "
                "build the model with BackendConfig(experts='torch_mm')."
            )

    def _localize_replicated_scales(self):
        """Undo EP's replication of existing quantizer buffers before local GEMMs or export."""
        # distribute_module wraps every buffer present at EP setup, including preloaded scales.
        # Check one quantizer per projection and role, including weight-only configurations.
        if not any(
            isinstance(getattr(q, "_amax", None), DTensor)
            for q in (
                self.gate_up_proj_input_quantizer,
                self.down_proj_input_quantizer,
                self.gate_up_proj_weight_quantizers[0],
                self.down_proj_weight_quantizers[0],
            )
        ):
            return
        for q in self._quantizers():
            for name, scale in q.named_buffers(recurse=False):
                if isinstance(scale, DTensor) and all(p.is_replicate() for p in scale.placements):
                    setattr(q, name, scale.to_local())

    def _check_expert_layout(self):
        """Require contiguous gate and up rows for the checkpoint's two projections."""
        if self.config.expert_activation == "quick_geglu":
            raise NotImplementedError("quick_geglu experts interleave gate and up rows.")

    def _export_hf_experts(self, dtype):
        """Build the HF per-expert subtree without modifying the training weights."""
        # Deferred because modelopt.torch.export imports quantization during initialization.
        from modelopt.torch.export.moe_utils import _export_fused_experts

        self._check_expert_layout()
        if self.expert_bias:
            raise NotImplementedError("Exporting biased AutoModel experts is unsupported.")
        self._localize_replicated_scales()
        local = self._local_experts()
        view = _HFExpertView(self, local)
        _export_fused_experts(view, dtype)
        return {str(local.start + i): expert for i, expert in enumerate(view.children())}

    def _check_quantizable(self):
        """Check routing and sharding before AutoModel starts EP collectives."""
        self._check_backend()
        self._check_expert_layout()
        self._local_experts()
        self._localize_replicated_scales()
        if (
            self.down_proj_input_quantizer.is_enabled
            and not self.config.apply_router_weight_after_down
        ):
            # Serving multiplies the routing weights into the down projection's output.
            raise ValueError(
                "Quantizing the down projection's input needs the routing weights applied after it: "
                "set apply_router_weight_after_down=True in the MoE config."
            )

    def layer_sync_moe_local_experts_amax(self, sync_weight_amax=False):
        """Give every rank each expert's weight amax, one shared by all of them with ``sync_weight_amax``.

        Max calibration calls this on every rank before it syncs the ranks' amaxes, which it does
        for direct quantizer children only. Under expert parallelism each rank calibrated the
        weights of its own experts: they are max-reduced over the data-parallel group, whose ranks
        hold the same layers.
        """
        experts = self._local_experts()
        sharded = experts.stop - experts.start < self.config.n_routed_experts
        for quantizers in (self.gate_up_proj_weight_quantizers, self.down_proj_weight_quantizers):
            # MX formats use dynamic E8M0 block scales without a global amax to synchronize.
            if quantizers[0].is_mx_format:
                continue
            if not quantizers[0].is_enabled or not (sharded or sync_weight_amax):
                continue
            local = [q.amax for q in quantizers[experts]]
            if sharded:
                device = self.gate_and_up_projs.device
                assert self.parallel_state is not None  # set when the module was converted
                group = self.parallel_state.data_parallel_group.group
                # Agreed on before raising, so that no rank is left waiting in the reduce below.
                missing = torch.tensor(float(any(a is None for a in local)), device=device)
                torch.distributed.all_reduce(missing, torch.distributed.ReduceOp.MAX, group)
                if missing:
                    raise RuntimeError(
                        "Some expert-parallel rank ran no grouped GEMM during calibration, so its "
                        "experts' weights have no amax: calibrate on more tokens."
                    )
                amax = local[0].new_zeros(self.config.n_routed_experts, *local[0].shape)
                amax[experts] = torch.stack(local)
                torch.distributed.all_reduce(amax, torch.distributed.ReduceOp.MAX, group)
            else:
                amax = torch.stack(local)
            if sync_weight_amax:
                amax = amax.amax(0, keepdim=True).expand_as(amax)
            for quantizer, expert_amax in zip(quantizers, amax, strict=True):
                quantizer.amax = expert_amax.clone()

    def iter_weights_for_calibration(self):
        """Yield each local expert's ``[out, in]`` weight with its quantizer, for weight-only calibration."""
        experts = self._local_experts()
        for weight, quantizers in (
            (self.gate_and_up_projs, self.gate_up_proj_weight_quantizers),
            (self.down_projs, self.down_proj_weight_quantizers),
        ):
            local = weight.to_local() if isinstance(weight, DTensor) else weight
            for expert_weight, quantizer in zip(local, quantizers[experts], strict=True):
                yield expert_weight.transpose(-1, -2), quantizer

    def iter_weight_quantizers_for_calibration(self):
        """Yield the local weight quantizers without slicing the weights, which collectives under FSDP2."""
        experts = self._local_experts()
        yield from self.gate_up_proj_weight_quantizers[experts]
        yield from self.down_proj_weight_quantizers[experts]


@QuantModuleRegistry.register({GroupedExpertsDeepEP: "nemo_automodel_GroupedExpertsDeepEP"})
class _QuantGroupedExpertsDeepEP(_QuantGroupedExperts):
    """``GroupedExpertsDeepEP``, the experts of the DeepEP and HybridEP dispatchers, quantized."""

    @property
    def functionals_to_replace(self):
        torch_mm_experts_fwd = automodel_experts._torch_mm_experts_fwd

        def quantized_torch_mm_experts_fwd(hidden_states, gate_up, down, *args, **kwargs):
            self._set_projections(gate_up, down)
            return torch_mm_experts_fwd(hidden_states, gate_up, down, *args, **kwargs)

        return [
            *super().functionals_to_replace,
            (automodel_experts, "_torch_mm_experts_fwd", quantized_torch_mm_experts_fwd),
        ]

    def _check_backend(self):
        if self.use_mxfp8:
            raise NotImplementedError(
                f"{type(self).__name__} requires experts='torch_mm' for ModelOpt fake quantization."
            )
        if self.expert_bias:
            # Its biased path runs the GEMMs outside _torch_mm_experts_fwd, in recomputed chunks.
            raise NotImplementedError(
                f"{type(self).__name__} does not quantize experts with biases."
            )
        if self.dispatcher_recompute_cache == "moe_tail":
            # Its recompute skips the down projection's GEMM, through torch._grouped_mm directly.
            raise NotImplementedError(
                f"{type(self).__name__} cannot quantize with dispatcher_recompute_cache='moe_tail'."
            )


def set_data_parallel_group(model: nn.Module, device_mesh: DeviceMesh) -> None:
    """Sync calibration only over the ranks that hold the same layers as this one.

    Calibration max-reduces each quantizer's statistics, quantizer by quantizer, over its module's
    data-parallel group, every rank by default. Under pipeline parallelism the ranks of other stages
    hold other layers, so that would merge the statistics of different layers, or hang. This sets the
    group to the ranks of this rank's pipeline stage in ``device_mesh``, AutoModel's device mesh, on
    every module of ``model`` that keeps the default. Call it on each stage's model before
    :func:`mtq.quantize <modelopt.torch.quantization.quantize>`; every rank of the mesh must call it.
    """
    ranks = device_mesh.mesh
    names = device_mesh.mesh_dim_names or ()
    if "pp" in names:
        ranks = ranks.movedim(names.index("pp"), 0)[device_mesh.get_local_rank("pp")]
    group = torch.distributed.new_group(ranks.flatten().tolist(), use_local_synchronization=True)
    for module in model.modules():
        # A module not quantized yet keeps it through its conversion.
        state = getattr(module, "_parallel_state", None)
        if state is None:
            module._parallel_state = ParallelState(data_parallel_group=group)
        elif state.data_parallel_group.group is None:
            state.data_parallel_group = DistributedProcessGroup(group)


def load_nvfp4_expert_scales(
    experts: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    prefix: str = "",
    *,
    freeze_block_scales: bool = True,
) -> None:
    """Load the scales of a Hugging Face NVFP4 checkpoint into quantized AutoModel experts.

    Reads ``{prefix}.{expert}.{projection}.weight_scale_2`` and ``.input_scale`` as global ranges.
    By default, also load and freeze the local experts' per-block ``.weight_scale`` tensors.
    Set ``freeze_block_scales=False`` on dynamic NVFP4 quantizers to recompute the block scales
    from the current weights using the checkpoint's global ranges on every forward. Gate
    and up share their expert's weight quantizer, and the experts share each projection's input
    quantizer, as in serving, so each quantizer takes the largest global scale it covers. Gate's and
    up's block scales are kept exactly when their global scales are equal, as ModelOpt exports them.
    """
    if not isinstance(experts, _QuantGroupedExperts):
        raise TypeError(
            f"Expected quantized AutoModel GroupedExperts, got {type(experts).__name__}."
        )
    experts._check_expert_layout()
    if not all(_supports_nvfp4_checkpoint_scales(q) for q in experts._quantizers()):
        raise ValueError(
            f"{prefix}: expected enabled NVFP4 with 16-element blocks, without four_over_six or fp8_upcast."
        )
    if not freeze_block_scales and not all(q.is_nvfp4_dynamic for q in experts._quantizers()):
        raise ValueError("Loading global ranges alone requires dynamic NVFP4 quantizers.")
    first = ("gate_proj", "up_proj") if experts.is_gated else ("up_proj",)
    stem = f"{prefix}." if prefix else ""
    local = experts._local_experts()
    device = experts.gate_and_up_projs.device

    def scales(projections, name):
        """The ``[experts, projections]`` scales called ``name``."""
        return torch.tensor(
            [
                [_global_scale(state_dict, f"{stem}{e}.{p}.{name}") for p in projections]
                for e in range(experts.config.n_routed_experts)
            ],
            dtype=torch.float32,
        )

    # Read every scale before setting any.
    mismatches = []
    amaxes = {}
    for quantizer, projections in (
        (experts.gate_up_proj_input_quantizer, first),
        (experts.down_proj_input_quantizer, ("down_proj",)),
    ):
        inputs = scales(projections, "input_scale")
        if inputs.amin() != inputs.amax():
            mismatches.append(f"{'/'.join(projections)} input_scale")
        amaxes[quantizer] = inputs.amax()
    block_amaxes = {}
    for quantizers, projections, weight in (
        (experts.gate_up_proj_weight_quantizers, first, experts.gate_and_up_projs),
        (experts.down_proj_weight_quantizers, ("down_proj",), experts.down_projs),
    ):
        global_scales = scales(projections, "weight_scale_2")
        if len(projections) == 2 and not torch.equal(global_scales[:, 0], global_scales[:, 1]):
            mismatches.append("gate_proj/up_proj weight_scale_2")
        out_features, in_features = weight.shape[-1] // len(projections), weight.shape[-2]
        for e in range(local.start, local.stop):
            amaxes[quantizers[e]] = global_scales[e].amax()
            if not freeze_block_scales:
                continue
            block_amaxes[quantizers[e]] = torch.cat(
                [
                    _block_scales(
                        state_dict, f"{stem}{e}.{p}.weight_scale", out_features, in_features
                    )
                    * global_scale
                    for p, global_scale in zip(projections, global_scales[e].tolist(), strict=True)
                ]
            )
    if mismatches:
        warnings.warn(
            f"{prefix or 'experts'} has different values for shared {', '.join(mismatches)}. "
            "Using the maximum within each group may change checkpoint numerics.",
            stacklevel=2,
        )
    for quantizer in experts._quantizers():
        # Clear any previous calibration on nonlocal experts too. A scalar amax on one EP
        # rank and block amaxes under the same key on another break distributed checkpointing.
        quantizer.reset_amax()
    for quantizer, scale in amaxes.items():
        quantizer.amax = (scale * _NVFP4_AMAX_PER_SCALE).to(device)
    for quantizer, block_scales in block_amaxes.items():
        quantizer.block_sizes = {**quantizer.block_sizes, "type": "static"}
        StaticBlockScaleQuantizer.from_tensor_quantizer(quantizer, global_amax=quantizer.amax)
        quantizer.reset_amax()
        quantizer.amax = (block_scales * E2M1_MAX).reshape(-1, 1).to(device)


def export_hf_experts(
    experts: nn.Module, prefix: str = "", dtype: torch.dtype = torch.bfloat16
) -> dict[str, torch.Tensor]:
    """Export quantized AutoModel experts as the per-expert tensors of a Hugging Face checkpoint.

    Returns ``{prefix}.{expert}.{projection}.{weight,weight_scale,weight_scale_2,input_scale}``, as
    the quantizers' format has them, for ``gate_proj``, ``up_proj`` and ``down_proj`` (``up_proj``
    and ``down_proj`` without gating). The weights are packed from ``dtype``, the dtype the forward
    quantizes them in. Under expert parallelism it returns the experts this rank holds, numbered as
    in the checkpoint. Weights sharded otherwise, as by FSDP2, are gathered: every rank must call this
    in turn.
    """
    if not isinstance(experts, _QuantGroupedExperts):
        raise TypeError(
            f"Expected quantized AutoModel GroupedExperts, got {type(experts).__name__}."
        )
    packed = nn.ModuleDict(experts._export_hf_experts(dtype))
    return dict(packed.state_dict(prefix=f"{prefix}." if prefix else ""))


class _HFExpertView(nn.Module):
    """Present AutoModel's local [in, out] weights to ModelOpt's fused HF expert exporter."""

    def __init__(self, experts, local):
        super().__init__()
        self.num_experts = local.stop - local.start
        self._is_gated = experts.is_gated
        self.gate_up_proj = _local_experts_tensor(experts.gate_and_up_projs).detach().mT
        self.down_proj = _local_experts_tensor(experts.down_projs).detach().mT
        self.gate_up_proj_weight_quantizers = experts.gate_up_proj_weight_quantizers[local]
        self.down_proj_weight_quantizers = experts.down_proj_weight_quantizers[local]
        self.gate_up_proj_input_quantizer = experts.gate_up_proj_input_quantizer
        self.down_proj_input_quantizer = experts.down_proj_input_quantizer

    def get_expert_weight(self, projection, index, dtype):
        """Match the dtype used by the forward before packing a projection."""
        return getattr(self, projection)[index].to(dtype)


def _supports_nvfp4_checkpoint_scales(quantizer: TensorQuantizer) -> bool:
    """Require standard NVFP4 block-16 normalization (448, versus 256 for four-over-six)."""
    return (
        quantizer.is_enabled
        and (quantizer.is_nvfp4_dynamic or quantizer.is_nvfp4_static)
        and quantizer.block_sizes.get(-1) == 16
        and not quantizer.is_nvfp4_fp8_upcast
        and not quantizer.block_sizes.get("four_over_six")
    )


def _global_scale(state_dict: Mapping[str, torch.Tensor], key: str) -> float:
    """Read a positive scalar multiplier without rounding it to the model dtype."""
    if key not in state_dict:
        raise KeyError(f"{key} is missing from the checkpoint.")
    scale = state_dict[key]
    if scale.dtype != torch.float32:
        raise ValueError(f"{key} must be float32, got {scale.dtype}.")
    if scale.numel() != 1 or not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError(f"{key} must be one finite positive scale, got {scale}.")
    return scale.item()


def _block_scales(
    state_dict: Mapping[str, torch.Tensor], key: str, out_features: int, in_features: int
) -> torch.Tensor:
    """Validate one HF projection's E4M3 scales before converting them to FP32 for training."""
    if key not in state_dict:
        raise KeyError(f"{key} is missing from the checkpoint.")
    if state_dict[key].dtype != torch.float8_e4m3fn:
        raise ValueError(f"{key} must be float8_e4m3fn, got {state_dict[key].dtype}.")
    if in_features % 16:
        raise ValueError(f"{key} needs a multiple of 16 input features, got {in_features}.")
    scales = state_dict[key].float()
    if scales.shape != (out_features, in_features // 16):
        raise ValueError(
            f"{key} must have shape {(out_features, in_features // 16)}, got {tuple(scales.shape)}."
        )
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError(f"{key} must hold finite positive scales.")
    return scales


def _is_plain_expert_fake_quant(q: nn.Module) -> bool:
    """Allow plain fake quantization and the fixed NVFP4 path supported by AutoModel."""
    if type(q) is not StaticBlockScaleQuantizer:
        return _is_plain_fake_quant(q)
    # The shared predicate excludes subclasses. Batching skips forward and recomputation
    # runs it twice, so fixed scales need the same safeguards against hooks and calibration.
    return (
        not q._lsq
        and q.amax is not None
        and q.global_amax is not None
        and _supports_nvfp4_checkpoint_scales(q)
        and "forward" not in q.__dict__
        and "_fake_quantize" not in q.__dict__
        and q._compiled_call_impl is None
        and q._if_quant
        and q._fake_quant
        and not q._if_calib
        and not q._use_constant_amax
        and q.backend is None
        and q.pre_quant_scale is None
        and q.bias is None
        and not q.rotate_is_enabled
        and not q.rotate_back_is_enabled
        and not (q._forward_hooks or q._backward_hooks or q._backward_pre_hooks)
        and not q._forward_pre_hooks_with_kwargs
        and not q._forward_pre_hooks
    )


def _local_experts_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """This rank's experts of an expert weight, gathered over any sharding of its other dimensions."""
    if not isinstance(tensor, DTensor):
        return tensor
    placements = [p if p.is_shard(0) else Replicate() for p in tensor.placements]
    return tensor.redistribute(placements=placements).to_local()
