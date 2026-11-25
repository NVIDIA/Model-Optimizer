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
so that the same configs apply. It quantizes the ``experts="torch_mm"`` backend.

:func:`load_nvfp4_expert_scales` and :func:`export_hf_experts` map its quantizers from and to the
per-expert tensors of a Hugging Face NVFP4 checkpoint.
"""

from collections.abc import Mapping
from functools import partial

import torch
import torch.nn as nn
from nemo_automodel.components.moe import experts as automodel_experts
from nemo_automodel.components.moe.experts import GroupedExperts
from torch.distributed.tensor import DTensor

from ..nn import QuantModuleRegistry, TensorQuantizer
from ..nn.modules.tensor_quantizer import _is_plain_fake_quant, _try_stacked_fake_quant
from .custom import _QuantFunctionalMixin

__all__ = ["export_hf_experts", "load_nvfp4_expert_scales"]

# E2M1 max times E4M3 max: an NVFP4 global scale is the amax divided by it.
_NVFP4_AMAX_PER_SCALE = 6.0 * 448.0


def _quantize_expert_weights(weight: torch.Tensor, quantizers: nn.ModuleList) -> torch.Tensor:
    """Fake-quantize ``[experts, in, out]`` weights per expert, in blocks along ``in``."""
    transposed = weight.transpose(-1, -2).contiguous()
    # One kernel launch for every expert where the format has one.
    quantized = _try_stacked_fake_quant(transposed, quantizers)
    if quantized is None:
        quantized = torch.stack([q(w) for q, w in zip(quantizers, transposed, strict=True)])
    return quantized.transpose(-1, -2)


class _FakeQuantWeightGroupedMM(torch.autograd.Function):
    """``grouped_mm(input, fake_quant(weight))`` that recomputes ``fake_quant(weight)`` in backward.

    Saving it instead would keep a copy of every expert's weights alive from the forward to the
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
    """``GroupedExperts`` with per-expert weight quantizers and per-projection input quantizers."""

    def _setup(self):
        n = self.n_routed_experts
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
        return super().forward(x, *args, **kwargs)

    def _forward_grouped_mm(self, x, token_mask, weights, indices, gate_up, down, *args, **kwargs):
        self._projections = (
            (gate_up, self.gate_up_proj_input_quantizer, self.gate_up_proj_weight_quantizers),
            (down, self.down_proj_input_quantizer, self.down_proj_weight_quantizers),
        )
        try:
            return super()._forward_grouped_mm(
                x, token_mask, weights, indices, gate_up, down, *args, **kwargs
            )
        finally:
            self._projections = ()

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
        if torch.is_grad_enabled() and all(_is_plain_fake_quant(q) for q in weight_quantizers):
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
        if isinstance(self.gate_and_up_projs, DTensor):
            raise NotImplementedError(f"{type(self).__name__} does not support expert parallelism.")
        if (
            self.down_proj_input_quantizer.is_enabled
            and not self.config.apply_router_weight_after_down
        ):
            # Serving multiplies the routing weights into the down projection's output.
            raise ValueError(
                "Quantizing the down projection's input needs the routing weights applied after it: "
                "set apply_router_weight_after_down=True in the MoE config."
            )

    def iter_weights_for_calibration(self):
        """Yield each expert's ``[out, in]`` weight with its quantizer, for weight-only calibration."""
        for weight, quantizers in (
            (self.gate_and_up_projs, self.gate_up_proj_weight_quantizers),
            (self.down_projs, self.down_proj_weight_quantizers),
        ):
            for expert_weight, quantizer in zip(weight, quantizers, strict=True):
                yield expert_weight.transpose(-1, -2), quantizer

    def iter_weight_quantizers_for_calibration(self):
        """Yield the weight quantizers without slicing the weights, which collectives under FSDP2."""
        yield from self.gate_up_proj_weight_quantizers
        yield from self.down_proj_weight_quantizers


def load_nvfp4_expert_scales(
    experts: nn.Module, state_dict: Mapping[str, torch.Tensor], prefix: str = ""
) -> None:
    """Load the global scales of a Hugging Face NVFP4 checkpoint into quantized AutoModel experts.

    Reads ``{prefix}.{expert}.{projection}.weight_scale_2`` and ``.input_scale``, as
    :func:`export_hf_experts` writes them. Gate and up share their expert's weight quantizer, and
    the experts share each projection's input quantizer, as in serving, so each quantizer takes the
    largest scale it covers. Per-block weight scales are computed from the weights, as in QAT.
    """
    if not isinstance(experts, _QuantGroupedExperts):
        raise TypeError(
            f"Expected quantized AutoModel GroupedExperts, got {type(experts).__name__}."
        )
    if not all(_is_nvfp4(q) for q in experts._quantizers()):
        raise ValueError(
            f"{prefix}: every expert quantizer must be enabled NVFP4 with dynamic 16-element blocks."
        )
    first = ("gate_proj", "up_proj") if experts.is_gated else ("up_proj",)
    stem = f"{prefix}." if prefix else ""

    def scales(projections, name):
        """The ``[experts, projections]`` scales called ``name``."""
        return torch.tensor(
            [
                [_global_scale(state_dict, f"{stem}{e}.{p}.{name}") for p in projections]
                for e in range(experts.n_routed_experts)
            ]
        )

    # Read every scale before setting any.
    amaxes = {
        experts.gate_up_proj_input_quantizer: scales(first, "input_scale").amax(),
        experts.down_proj_input_quantizer: scales(("down_proj",), "input_scale").amax(),
    }
    for quantizers, projections in (
        (experts.gate_up_proj_weight_quantizers, first),
        (experts.down_proj_weight_quantizers, ("down_proj",)),
    ):
        amaxes.update(zip(quantizers, scales(projections, "weight_scale_2").amax(1)))
    device = experts.gate_and_up_projs.device
    for quantizer, scale in amaxes.items():
        # Replaced rather than copied into, which would round it to the dtype it was calibrated in.
        quantizer.reset_amax()
        quantizer.amax = (scale * _NVFP4_AMAX_PER_SCALE).to(device)


def export_hf_experts(
    experts: nn.Module, prefix: str = "", dtype: torch.dtype = torch.bfloat16
) -> dict[str, torch.Tensor]:
    """Export quantized AutoModel experts as the per-expert tensors of a Hugging Face checkpoint.

    Returns ``{prefix}.{expert}.{projection}.{weight,weight_scale,weight_scale_2,input_scale}``, as
    the quantizers' format has them, for ``gate_proj``, ``up_proj`` and ``down_proj`` (``up_proj``
    and ``down_proj`` without gating). The weights are packed from ``dtype``, the dtype the forward
    quantizes them in. Weights held as DTensors are gathered: every rank must call this in turn.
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
            q.amax is not None and q.amax.numel() > 1
            for q in experts.gate_up_proj_weight_quantizers
        ):
            raise NotImplementedError("Splitting gate from up needs per-tensor weight scales.")
    gate_up = _full_tensor(experts.gate_and_up_projs).detach().to(dtype)
    down = _full_tensor(experts.down_projs).detach().to(dtype)
    stem = f"{prefix}." if prefix else ""
    exported = {}
    for e in range(experts.n_routed_experts):
        projections = [
            (
                name,
                weight,
                experts.gate_up_proj_weight_quantizers[e],
                experts.gate_up_proj_input_quantizer,
            )
            for name, weight in zip(first, gate_up[e].T.chunk(len(first)), strict=True)
        ]
        projections.append(
            (
                "down_proj",
                down[e].T,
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


def _is_nvfp4(quantizer: TensorQuantizer) -> bool:
    return (
        quantizer.is_enabled
        and quantizer.is_nvfp4_dynamic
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


def _full_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
