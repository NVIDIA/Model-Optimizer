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

"""Shared helpers for linear-attention quantization."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..nn import TensorQuantizer

__all__ = []


def validate_gdn_quantizer(quantizer: TensorQuantizer, *, name: str) -> None:
    """Check the dynamic E4M3 contract and the custom backward's identity STE."""
    from ..nn import TensorQuantizer

    if not isinstance(quantizer, TensorQuantizer):
        raise ValueError(f"{name} requires a single TensorQuantizer")
    if not (
        quantizer._dynamic
        and quantizer.num_bits == (4, 3)
        and quantizer.block_sizes is None
        and quantizer.fake_quant
        and quantizer._pass_through_bwd
        and not quantizer.rotate_is_enabled
        and quantizer.pre_quant_scale is None
        and quantizer.backend is None
        and not quantizer._bias
        and not quantizer._use_constant_amax
    ):
        raise ValueError(
            f"{name} supports only dynamic E4M3 fake quantization with "
            "pass_through_bwd=True, no block_sizes, rotation, pre-scaling, bias, constant "
            "amax, or custom backend. Other gradient rules and formats are not implemented."
        )


class _ForwardValue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, rounded):
        return rounded.to(value.dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def forward_value(value, rounded):
    # Unlike value + (rounded - value).detach(), this cannot lose low bits by cancellation.
    return _ForwardValue.apply(value, rounded)


def _validate_gate_inputs(g, beta, gate_inputs):
    """Check raw projection shapes and types before dispatching native kernels."""
    if gate_inputs is None:
        return
    if not isinstance(gate_inputs, (tuple, list)) or len(gate_inputs) != 4:
        raise ValueError("gate_inputs must contain raw gate, raw beta, A_log, and bias")
    raw_g, raw_beta, rate, bias = gate_inputs
    for value in (raw_g, raw_beta, rate, bias):
        if value is not None and (
            not isinstance(value, torch.Tensor)
            or value.device != g.device
            or value.dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError("Raw gate inputs must be BF16/FP32 tensors on the gate device")
    if raw_g is None or raw_beta is None or raw_g.shape != g.shape or raw_beta.shape != beta.shape:
        raise ValueError("Raw gate and beta shapes must match their prepared operands")
    heads = beta.shape[-1]
    channels = g.shape[-1] if g.ndim == beta.ndim + 1 else 1
    if rate is None or rate.numel() != heads or rate.ndim not in (1, 2):
        raise ValueError("Raw gate A_log must contain one rate per value head")
    if (bias is None and g.ndim == beta.ndim) or (
        bias is not None and (bias.ndim != 1 or bias.numel() != heads * channels)
    ):
        raise ValueError("Raw gate bias must contain one value per gate channel")


def validate_fp4_state(quantizer):
    """The handle configures the fused state kernel. It never quantizes a weight."""
    from ..nn import TensorQuantizer

    if not (
        isinstance(quantizer, TensorQuantizer)
        and quantizer._dynamic
        and quantizer.num_bits == (2, 1)
        and quantizer.block_sizes == {-1: 128}
        and quantizer.fake_quant
        and quantizer._pass_through_bwd
        and not quantizer.rotate_is_enabled
        and quantizer.pre_quant_scale is None
        and quantizer.backend is None
        and not quantizer._bias
        and not quantizer._use_constant_amax
    ):
        raise ValueError("FP4 state requires dynamic E2M1, 128 keys, FP32 scale and identity STE")
