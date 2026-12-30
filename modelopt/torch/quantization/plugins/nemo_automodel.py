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

:func:`load_nvfp4_expert_scales` and :func:`export_hf_experts` map its quantizers from and to the
per-expert tensors of a Hugging Face NVFP4 checkpoint, whose weight block scales training then
keeps. Under pipeline parallelism, call :func:`set_data_parallel_group` before quantizing.
"""

import copy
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
from ..utils.numeric_utils import E4M3_MAX
from .custom import _QuantFunctionalMixin

__all__ = ["export_hf_experts", "load_nvfp4_expert_scales", "set_data_parallel_group"]

# E2M1 max times E4M3 max: an NVFP4 global scale is the amax divided by it.
_NVFP4_AMAX_PER_SCALE = 6.0 * 448.0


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
        _is_plain_fake_quant(q, static_block=True) and _has_fixed_nvfp4_scales(q)
        for q in quantizers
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
        if not isinstance(weight, DTensor):
            return slice(0, n)
        # FSDP2 shards another dimension; expert parallelism shards dimension 0 over one mesh dim.
        dims = [i for i, p in enumerate(weight.placements) if p.is_shard(0)]
        if not dims:
            return slice(0, n)
        if len(dims) > 1:
            raise NotImplementedError(
                f"{type(self).__name__} supports experts sharded over one mesh dimension, got "
                f"{weight.placements}."
            )
        size = weight.device_mesh.size(dims[0])
        start = weight.device_mesh.get_local_rank(dims[0]) * (n // size)
        return slice(start, start + n // size)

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
            and all(_is_plain_fake_quant(q, static_block=True) for q in weight_quantizers)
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

    def _check_quantizable(self):
        if not self.use_torch_mm or self.use_mxfp8:
            raise NotImplementedError(
                f"{type(self).__name__} quantizes the experts' torch._grouped_mm GEMMs only: "
                "build the model with BackendConfig(experts='torch_mm')."
            )
        self._local_experts()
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

    def _check_quantizable(self):
        if self.use_mxfp8:
            raise NotImplementedError(
                f"{type(self).__name__} quantizes the experts' torch._grouped_mm GEMMs only, not MXFP8."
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
        self._local_experts()
        if (
            self.down_proj_input_quantizer.is_enabled
            and not self.config.apply_router_weight_after_down
        ):
            raise ValueError(
                "Quantizing the down projection's input needs the routing weights applied after it: "
                "set apply_router_weight_after_down=True in the MoE config."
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
    experts: nn.Module, state_dict: Mapping[str, torch.Tensor], prefix: str = ""
) -> None:
    """Load the scales of a Hugging Face NVFP4 checkpoint into quantized AutoModel experts.

    Reads ``{prefix}.{expert}.{projection}.weight_scale``, ``.weight_scale_2`` and ``.input_scale``,
    as :func:`export_hf_experts` writes them. The experts this rank holds then quantize their weights
    with the checkpoint's per-block scales, which training leaves fixed and export writes back. Gate
    and up share their expert's weight quantizer, and the experts share each projection's input
    quantizer, as in serving, so each quantizer takes the largest global scale it covers. Gate's and
    up's block scales are kept exactly when their global scales are equal, as ModelOpt exports them.
    """
    if not isinstance(experts, _QuantGroupedExperts):
        raise TypeError(
            f"Expected quantized AutoModel GroupedExperts, got {type(experts).__name__}."
        )
    if not all(_is_nvfp4(q) for q in experts._quantizers()):
        raise ValueError(
            f"{prefix}: every expert quantizer must be enabled NVFP4 with 16-element blocks."
        )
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
    amaxes = {
        experts.gate_up_proj_input_quantizer: scales(first, "input_scale").amax(),
        experts.down_proj_input_quantizer: scales(("down_proj",), "input_scale").amax(),
    }
    block_amaxes = {}
    for quantizers, projections, weight in (
        (experts.gate_up_proj_weight_quantizers, first, experts.gate_and_up_projs),
        (experts.down_proj_weight_quantizers, ("down_proj",), experts.down_projs),
    ):
        global_scales = scales(projections, "weight_scale_2")
        amaxes.update(zip(quantizers, global_scales.amax(1)))
        out_features, in_features = weight.shape[-1] // len(projections), weight.shape[-2]
        for e in range(local.start, local.stop):
            block_amaxes[quantizers[e]] = torch.cat(
                [
                    _block_scales(
                        state_dict, f"{stem}{e}.{p}.weight_scale", out_features, in_features
                    )
                    * global_scale
                    for p, global_scale in zip(projections, global_scales[e].tolist(), strict=True)
                ]
            )
    for quantizer, scale in amaxes.items():
        # Replaced rather than copied into, which would round it to the dtype it was calibrated in.
        quantizer.reset_amax()
        quantizer.amax = (scale * _NVFP4_AMAX_PER_SCALE).to(device)
    for quantizer, block_scales in block_amaxes.items():
        quantizer.block_sizes = {**quantizer.block_sizes, "type": "static"}
        StaticBlockScaleQuantizer.from_tensor_quantizer(quantizer, global_amax=quantizer.amax)
        quantizer.reset_amax()
        quantizer.amax = (block_scales * 6.0).reshape(-1, 1).to(device)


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
    # Deferred: modelopt.torch.export imports modelopt.torch.quantization.
    from modelopt.torch.export.unified_export_hf import _export_quantized_weight

    if not isinstance(experts, _QuantGroupedExperts):
        raise TypeError(
            f"Expected quantized AutoModel GroupedExperts, got {type(experts).__name__}."
        )
    first = ("gate_proj", "up_proj") if experts.is_gated else ("up_proj",)
    if experts.is_gated:
        if experts.config.expert_activation == "quick_geglu":
            raise NotImplementedError(
                "quick_geglu experts interleave gate and up; cannot split them."
            )
        if any(
            not isinstance(q, StaticBlockScaleQuantizer)
            and q.amax is not None
            and q.amax.numel() > 1
            for q in experts.gate_up_proj_weight_quantizers
        ):
            raise NotImplementedError("Splitting gate from up needs per-tensor weight scales.")
    local = experts._local_experts()
    gate_up = _local_experts_tensor(experts.gate_and_up_projs).detach().to(dtype)
    down = _local_experts_tensor(experts.down_projs).detach().to(dtype)
    stem = f"{prefix}." if prefix else ""
    exported = {}
    for i, e in enumerate(range(local.start, local.stop)):
        projections = [
            (
                name,
                weight,
                _rows_quantizer(experts.gate_up_proj_weight_quantizers[e], j, len(first)),
                experts.gate_up_proj_input_quantizer,
            )
            for j, (name, weight) in enumerate(
                zip(first, gate_up[i].T.chunk(len(first)), strict=True)
            )
        ]
        projections.append(
            (
                "down_proj",
                down[i].T,
                experts.down_proj_weight_quantizers[e],
                experts.down_proj_input_quantizer,
            )
        )
        for name, weight, weight_quantizer, input_quantizer in projections:
            projection = nn.Module()
            projection.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
            projection.weight_quantizer = weight_quantizer
            projection.input_quantizer = input_quantizer
            _export_quantized_weight(projection, dtype)
            for attr in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                tensor = getattr(projection, attr, None)
                if tensor is not None:
                    exported[f"{stem}{e}.{name}.{attr}"] = tensor.detach()
    return exported


def _rows_quantizer(quantizer: TensorQuantizer, part: int, parts: int) -> TensorQuantizer:
    """The quantizer of one of ``parts`` equal row ranges of its weight, such as gate or up."""
    if parts == 1 or not isinstance(quantizer, StaticBlockScaleQuantizer):
        return quantizer
    rows = copy.deepcopy(quantizer)
    rows.reset_amax()
    rows.amax = quantizer.amax.reshape(parts, -1)[part].reshape(-1, 1)
    return rows


def _is_nvfp4(quantizer: TensorQuantizer) -> bool:
    return (
        quantizer.is_enabled
        and (quantizer.is_nvfp4_dynamic or quantizer.is_nvfp4_static)
        and quantizer.block_sizes.get(-1) == 16
        and not quantizer.block_sizes.get("four_over_six")
    )


def _global_scale(state_dict: Mapping[str, torch.Tensor], key: str) -> float:
    if key not in state_dict:
        raise KeyError(f"{key} is missing from the checkpoint.")
    scale = state_dict[key]
    if scale.numel() != 1 or not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError(f"{key} must be one finite positive scale, got {scale}.")
    return scale.item()


def _block_scales(
    state_dict: Mapping[str, torch.Tensor], key: str, out_features: int, in_features: int
) -> torch.Tensor:
    if key not in state_dict:
        raise KeyError(f"{key} is missing from the checkpoint.")
    scales = state_dict[key].float()
    if scales.shape != (out_features, in_features // 16):
        raise ValueError(
            f"{key} must have shape {(out_features, in_features // 16)}, got {tuple(scales.shape)}."
        )
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError(f"{key} must hold finite positive scales.")
    return scales


def _has_fixed_nvfp4_scales(quantizer: TensorQuantizer) -> bool:
    return quantizer.is_nvfp4_static and quantizer.global_amax is not None and _is_nvfp4(quantizer)


def _local_experts_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """This rank's experts of an expert weight, gathered over any sharding of its other dimensions."""
    if not isinstance(tensor, DTensor):
        return tensor
    placements = [p if p.is_shard(0) else Replicate() for p in tensor.placements]
    return tensor.redistribute(placements=placements).to_local()
