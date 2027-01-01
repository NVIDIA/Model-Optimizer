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

"""Single-scale E2M1 state writes shared by recurrent training and serving."""

import torch
import triton
import triton.language as tl

__all__ = []


def _rounding_seeds(device, steps, rounding):
    # Capture the random operation so replay refreshes the draws without a host sync.
    if rounding == "zbsr":
        return torch.randint(2**31 - 1, (steps,), device=device, dtype=torch.int64)
    if rounding != "rne_norm":
        raise ValueError(f"Unknown FP4 state rounding {rounding!r}")
    return torch.empty(0, device=device, dtype=torch.int64)


@triton.jit
def _state_qdq(x, Seed, offsets, ZBSR: tl.constexpr):
    """Quantize a [128, values] tile independently along each key column."""
    peak = tl.max(tl.abs(x), axis=0)
    # Keep the 128-term sum of squares in FP32 range. A power-of-two
    # shift preserves ordinary rows and exact rounding ties.
    if not ZBSR:
        high = peak > 2.0**59
        low = peak < 2.0**-48
        shift = tl.where(high, 2.0**-96, tl.where(low, 2.0**96, 1.0))
        restore = tl.where(high, 2.0**96, tl.where(low, 2.0**-96, 1.0))
        x = x * shift[None, :]
        peak = peak * shift
    scale = peak * 0.1666666716337204
    scale = tl.where(scale > 0, scale, 1.0)
    # Preserve subnormal ratios even on Triton versions that flush div_rn inputs to zero.
    a = tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[tl.abs(x), tl.broadcast_to(scale[None, :], x.shape)],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    # A corrupted state must stay visible instead of becoming the top level.
    a = tl.minimum(a, 6.0, propagate_nan=tl.PropagateNan.ALL)
    # E2M1 spacing doubles at 2 and 4. Midpoints belong to the upper half.
    width = tl.where(a < 2.0, 0.5, tl.where(a < 4.0, 1.0, 2.0))
    low = tl.floor(a / width) * width
    fraction = (a - low) / width
    up = fraction >= 0.5
    if ZBSR:
        up = up & (tl.rand(tl.load(Seed), offsets, n_rounds=5) < fraction)
    level = tl.where(up, low + width, low)
    rounded = tl.where(x < 0, -level, level) * scale[None, :]
    if ZBSR:
        return rounded
    else:
        before = tl.sum(x * x, axis=0)
        after = tl.sum(rounded * rounded, axis=0)
        gain = tl.sqrt(before / tl.where(after > 0, after, 1.0))
        corrected = rounded * tl.where(after > 0, gain, 1.0)[None, :]
        # Norm restoration can exceed the largest finite input magnitude.
        limit: tl.constexpr = 3.4028234663852886e38
        return tl.clamp(
            corrected * restore[None, :], -limit, limit, propagate_nan=tl.PropagateNan.ALL
        )


@triton.jit
def _cache_write(
    State, Indices, Seed, slots, stride_s, stride_h, stride_v, stride_k,
    V: tl.constexpr, ZBSR: tl.constexpr,
):  # fmt: skip
    slot = tl.load(Indices + tl.program_id(0)).to(tl.int64)
    if slot <= 0 or slot >= slots:
        return
    head = tl.program_id(1)
    rows = tl.program_id(2) * 16 + tl.arange(0, 16)
    keys = tl.arange(0, 128)
    offsets = (
        slot * stride_s + head * stride_h + rows[None, :] * stride_v + keys[:, None] * stride_k
    )
    mask = rows[None, :] < V
    x = tl.load(State + offsets, mask=mask, other=0.0)
    tl.store(State + offsets, _state_qdq(x, Seed, offsets, ZBSR), mask=mask)


def state_fp4_cache_qdq_(state: torch.Tensor, indices: torch.Tensor, rounding: str) -> None:
    """Round unique live slots of an FP32 [slot,head,value,128] cache after readout.

    Slot zero is reserved for padding. Invalid scheduler slots are ignored.
    The caller must provide non-overlapping cache storage and unique live
    indices. The cache retains its storage dtype and strides.
    """
    if (
        state.ndim != 4
        or state.shape[-1] != 128
        or state.dtype != torch.float32
        or not state.is_cuda
        or indices.ndim != 1
        or indices.dtype not in (torch.int32, torch.int64)
        or not indices.is_contiguous()
        or indices.device != state.device
    ):
        raise ValueError("Expected a CUDA FP32 K128 state and contiguous device slot indices")
    if not indices.numel() or not state.numel():
        return
    slots, heads, values, _ = state.shape
    seeds = _rounding_seeds(state.device, 1, rounding)
    with torch.cuda.device(state.device):
        _cache_write[(indices.numel(), heads, triton.cdiv(values, 16))](
            state, indices, seeds, slots, *state.stride(), V=values, ZBSR=rounding == "zbsr"
        )
