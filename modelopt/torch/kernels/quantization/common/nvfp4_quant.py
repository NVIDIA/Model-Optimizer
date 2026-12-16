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

"""Composable Triton JIT functions for NVFP4 (E2M1) fake quantization.

Single source of truth for FP4 decision-boundary rounding.  Used by:
  - ``../gemm/fp4_kernel.py``         (standalone blockwise fake quant)
  - ``../gemm/fp4_kernel_hopper.py``  (2D-tiled variant, compute >= 8.9)
  - ``../gemm/gptq_fused_kernel.py``  (fused GPTQ scalar path)
  - ``../attention/bmm2_qdq.py``      (P/V operand qdq in the attention BMM2 kernel)

FP4 (E2M1) representable magnitudes: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .fp8_quant import fp8_e4m3_round


@triton.jit
def fp4_normalize_magnitude(x_abs, scale):
    """Express ``|x|`` in units of a positive ``scale`` for ``fp4_round_magnitude``.

    Multiplies by the correctly rounded reciprocal, as the export packer
    (``NVFP4QTensor.quantize``) does, so packed weights reproduce the fake quant: Triton
    lowers fp32 ``/`` to approximate division, which can pick a different E2M1 code at a
    rounding boundary. The clamp keeps the reciprocal of a tiny scale finite, so zeros stay
    zero.
    """
    return x_abs * tl.minimum(libdevice.rcp_rn(scale), 3.4028234663852886e38)


@triton.jit
def unpack_e2m1_pairs(packed_data):
    """Decode four E2M1 bytes at a time on Blackwell, returning low and high FP32 values."""
    x_f16x2_packed = tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b8 byte0, byte1, byte2, byte3;
            mov.b32 {byte0, byte1, byte2, byte3}, $4;
            cvt.rn.f16x2.e2m1x2 $0, byte0;
            cvt.rn.f16x2.e2m1x2 $1, byte1;
            cvt.rn.f16x2.e2m1x2 $2, byte2;
            cvt.rn.f16x2.e2m1x2 $3, byte3;
        }
        """,
        constraints="=r,=r,=r,=r,r",
        args=[packed_data],
        dtype=tl.uint32,
        is_pure=True,
        pack=4,
    )
    val_low = (
        (x_f16x2_packed & 0xFFFF).cast(tl.uint16).cast(tl.float16, bitcast=True).cast(tl.float32)
    )
    val_high = (
        (x_f16x2_packed >> 16).cast(tl.uint16).cast(tl.float16, bitcast=True).cast(tl.float32)
    )
    return val_low, val_high


@triton.jit
def fp4_round_magnitude(abs_scaled):
    """Round a scale-normalized magnitude to the nearest FP4 (E2M1) magnitude.

    Works with any tensor shape — the caller is responsible for normalizing
    ``abs_scaled`` with ``fp4_normalize_magnitude`` beforehand.

    Returns:
        Tensor of same shape as *abs_scaled* with values in
        {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
    """
    return tl.where(
        abs_scaled <= 0.25,
        0.0,
        tl.where(
            abs_scaled < 0.75,
            0.5,
            tl.where(
                abs_scaled <= 1.25,
                1.0,
                tl.where(
                    abs_scaled < 1.75,
                    1.5,
                    tl.where(
                        abs_scaled <= 2.5,
                        2.0,
                        tl.where(abs_scaled < 3.5, 3.0, tl.where(abs_scaled <= 5.0, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )


@triton.jit
def nvfp4_scalar_quant(
    x,  # [N] float32, already loaded
    scale,  # float32 scalar: pre-computed block scale (amax / 6.0)
    N: tl.constexpr,
):
    """NVFP4 scalar fake quantization for a group of elements sharing one scale.

    Quantizes each element independently: multiply by the correctly rounded
    reciprocal of scale, round to nearest FP4 (E2M1) value via
    ``fp4_round_magnitude``, multiply by scale.
    A zero scale produces an all-zero block.

    All ops are element-wise, so any shape works with a broadcastable
    ``scale`` (e.g. a [M, B, 16] tile with [M, B, 1] per-block scales, as
    used by the attention softmax-P qdq).

    Args:
        x:     [N] float32 tensor of values to quantize (already in registers).
        scale: float32 scalar block scale (or broadcastable tensor of scales).
        N:     Compile-time number of elements.

    Returns:
        x_quant: [N] float32, fake-quantized values.
    """
    x_abs = tl.abs(x)
    zero_scale = scale == 0.0
    scale_safe = tl.where(
        zero_scale | libdevice.isnan(scale) | (tl.abs(scale) == float("inf")),
        1.0,
        scale,
    )
    abs_scaled = fp4_normalize_magnitude(x_abs, scale_safe)
    q_val = fp4_round_magnitude(abs_scaled)
    x_rescaled = q_val * scale_safe
    x_quant = tl.where(x >= 0, x_rescaled, -x_rescaled)
    return tl.where(zero_scale, 0.0, x_quant)


@triton.jit
def fp8_quantize_scale(block_amax, global_scale):
    """FP8 E4M3 fake-quantize the per-block NVFP4 scale.

    Computes ``scale = block_amax / 6.0``, then round-trips it through
    FP8 E4M3 using ``global_scale`` for the second-level scaling. Values above
    the E4M3 maximum saturate; values below its rounding range may become zero.

    Works with any tensor shape (scalar, 1-D, or higher) since all ops
    are element-wise.

    Args:
        block_amax:   Per-block amax value(s).
        global_scale: Pre-computed ``global_amax / (6.0 * 448.0)``.

    Returns:
        FP8-quantized per-block scale(s), same shape as ``block_amax``.
    """
    FP8_E4M3_MAX: tl.constexpr = 448.0
    # Correctly rounded, as the export packer computes it: approximate division can round to a
    # different FP8 block scale.
    scale_in_fp8_range = libdevice.div_rn(block_amax, 6.0 * global_scale)
    scale_saturated = tl.minimum(scale_in_fp8_range, FP8_E4M3_MAX)
    return fp8_e4m3_round(scale_saturated) * global_scale


@triton.jit
def _rcp_approx_ftz(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def nvfp4_fp8_upcast_qdq(x, block_amax, k_scale):
    """NVFP4 fake quantization read back as FP8 E4M3, as engines that upcast NVFP4 to FP8 compute it.

    Reproduces the rounding of vLLM's NVFP4 KV-cache writer, including its approximate
    reciprocals, which decide E2M1 codes at rounding boundaries. ``k_scale`` is the FP8 tensor scale
    ``amax / 448``; the writer's global scale is its reciprocal, so block scales stay at most
    ``448 / 6`` and each E2M1 x block-scale product is rounded once to E4M3 when read.
    """
    global_scale = libdevice.div_rn(tl.full(k_scale.shape, 1.0, tl.float32), k_scale)
    block_scale = global_scale * (block_amax * _rcp_approx_ftz(tl.full((), 6.0, tl.float32)))
    block_scale = fp8_e4m3_round(tl.minimum(block_scale, 448.0))
    out_scale = tl.where(
        block_scale != 0.0, _rcp_approx_ftz(block_scale * _rcp_approx_ftz(global_scale)), 0.0
    )
    q = fp4_round_magnitude(tl.abs(x) * out_scale)
    q = tl.where(x >= 0, q, -q)
    # E2M1 x E4M3 products are exact in float32; the saturating E4M3 cast models the FP8 upcast.
    q = tl.minimum(tl.maximum(q * block_scale, -448.0), 448.0)
    return fp8_e4m3_round(q) * k_scale


@triton.jit
def nvfp4_scalar_qdq(
    x,  # [N] float32, already loaded
    block_amax,  # float32 scalar: per-block amax
    global_scale,  # float32 scalar: pre-computed global_amax / (6.0 * 448.0)
    N: tl.constexpr,
):
    """NVFP4 scalar fake quantization with inline two-level scale computation.

    Computes the per-block FP8-quantized scale from ``block_amax`` via
    :func:`fp8_quantize_scale`, then quantizes each element to the nearest
    FP4 (E2M1) value.

    All ops are element-wise, so any shape works with a broadcastable
    ``block_amax``.

    Args:
        x:            [N] float32 tensor of values to quantize.
        block_amax:   Per-block amax (absolute maximum of the block);
                      scalar or broadcastable tensor.
        global_scale: Pre-computed ``global_amax / (6.0 * 448.0)``.
        N:            Compile-time number of elements.

    Returns:
        x_quant: [N] float32, fake-quantized values.
    """
    scale = fp8_quantize_scale(block_amax, global_scale)
    return nvfp4_scalar_quant(x, scale, N)
