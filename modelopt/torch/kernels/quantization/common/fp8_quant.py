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

"""Composable Triton JIT functions for FP8 (E4M3) fake quantization.

Counterpart of ``nvfp4_quant.py`` for per-tensor FP8. Used by the unified
flash-attention kernel's softmax-P qdq (``common/attention/triton_fa.py``).
"""

import triton
import triton.language as tl
from packaging.version import Version
from triton.language.target_info import cuda_capability_geq

# Before Triton 3.9 (triton-lang/triton#11924), an FP32 -> E4M3 cast on sm_89 truncates to fp16
# precision first, so values just above a rounding midpoint round down (e.g. 100.04 -> 96, not 104).
_NATIVE_E4M3_RN = tl.constexpr(Version(triton.__version__).release >= (3, 9))


@triton.jit
def fp8_e4m3_round(x):
    """Round ``x`` to the nearest E4M3 value, saturating to +-448, and return it as float32."""
    x = x.to(tl.float32)
    if _NATIVE_E4M3_RN or cuda_capability_geq(9, 0):
        e4m3 = x.to(tl.float8e4nv)
    else:
        bits = tl.inline_asm_elementwise(
            "{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, 0f00000000, $1; cvt.u32.u16 $0, t; }",
            "=r,r",
            [x],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        e4m3 = bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True)
    return e4m3.to(tl.float32)


@triton.jit
def fp8_scalar_qdq(x, scale, EMULATE: tl.constexpr = False):
    """Per-tensor FP8 E4M3 fake quant-dequant: ``cast(x / scale) * scale``.

    Standard quantizer convention with ``scale = amax / 448``. Works with any
    tensor shape and sign (all ops are element-wise); out-of-range values
    saturate to +-448 like a real quantizer.

    Args:
        x:     Tensor of values to fake-quantize.
        scale: Per-tensor scale (runtime scalar or broadcastable tensor).
        EMULATE: Use FP32 arithmetic on GPUs without an E4M3 conversion instruction.

    Returns:
        Fake-quantized tensor of the same shape as ``x``, in float32.
    """
    FP8_E4M3_MAX: tl.constexpr = 448.0
    x_scaled = tl.clamp(x / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    if EMULATE:
        # E4M3 has three mantissa bits and a minimum subnormal spacing of 2**-9.
        exponent = ((tl.abs(x_scaled).to(tl.int32, bitcast=True) >> 23) & 255) - 127
        spacing = tl.extra.cuda.libdevice.ldexp(1.0, tl.maximum(exponent - 3, -9))
        return tl.extra.cuda.libdevice.rint(x_scaled / spacing) * spacing * scale
    else:
        return fp8_e4m3_round(x_scaled) * scale
