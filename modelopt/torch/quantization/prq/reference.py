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

"""Pure-PyTorch PRQ fake quantization, the specification the CUDA kernels are tested against.

It follows the kernels' algorithm step by step -- per-vector error sums in butterfly order, the
first codeword of minimum error, and the per-block sign choice. The kernels are built without fast
math or FMA contraction, so run on the same device the two agree bit for bit. Inputs must be
finite, and small enough that squared errors do not overflow float32.
"""

import math
from functools import cache

import numpy as np
import torch

from .codebook import PRQFormat, codebook, get_format

__all__ = [
    "check_block_size",
    "codebook_dmax",
    "prq_encode_reference",
    "prq_fake_quant_reference",
    "validate_args",
]

_E4M3_MAX = 448.0
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_CTA_SIZE = 256
# Elements of one [vectors, entries, vector_size] candidate tensor in the reference search.
_SEARCH_CHUNK_ELEMENTS = 1 << 24


def check_block_size(fmt: str | PRQFormat, block_size: int) -> PRQFormat:
    """Raise unless ``block_size`` is a multiple of the vector size that divides the CTA size."""
    fmt = get_format(fmt)
    vs = fmt.vector_size
    if block_size < vs or block_size % vs or _CTA_SIZE % block_size:
        raise ValueError(f"block_size must be a multiple of {vs} that divides {_CTA_SIZE}")
    return fmt


def validate_args(x: torch.Tensor, fmt: str | PRQFormat, block_size: int) -> PRQFormat:
    """Check PRQ fake-quant arguments and return the format."""
    fmt = get_format(fmt)
    if x.dtype not in _DTYPES:
        raise ValueError(f"x must be float32, float16 or bfloat16, got {x.dtype}")
    check_block_size(fmt, block_size)
    if x.numel() % block_size:
        raise ValueError(f"x has {x.numel()} elements, not a multiple of block_size {block_size}")
    return fmt


@cache
def codebook_dmax(name: str) -> float:
    """Largest magnitude in the codebook, read from the CPU copy so no device sync is needed."""
    return float(codebook(name).abs().max())


@cache
def _e4m3_positive_grid() -> torch.Tensor:
    """The 126 positive finite E4M3 values, ascending."""
    codes = torch.arange(1, 127, dtype=torch.uint8)
    return codes.view(torch.float8_e4m3fn).float()


def _f32(v: float) -> float:
    return float(np.float32(v))


def _two_level(dmax: float, global_amax: float) -> float:
    # The kernels form 448 * (dmax / gmax) in float32 and widen it to double.
    return _f32(_E4M3_MAX * _f32(dmax / global_amax))


def _grid_scale(dmax: float, global_amax: float) -> float:
    """``grid_scale`` in the kernels: the float32 scale that an E4M3 code is multiplied by."""
    return _f32(1.0 / _two_level(dmax, global_amax))


def _mul(t: torch.Tensor, v: float) -> torch.Tensor:
    # Multiply by a float32 one-element tensor, which rounds the product once as the kernels do.
    return t * torch.full((), v, dtype=t.dtype, device=t.device)


def _div(t: torch.Tensor, v: float) -> torch.Tensor:
    # On CUDA, dividing by a Python scalar multiplies by its rounded reciprocal; divide by a
    # one-element tensor instead, which rounds the quotient once as the kernels do.
    return t / torch.full((), v, dtype=t.dtype, device=t.device)


def _pow2_shift(amax: float) -> int:
    """``pow2_shift`` in the kernels: the exponent of ``amax``, clamped to [-126, 126]."""
    if not (amax > 0 and math.isfinite(amax)):
        return 0
    return max(-126, min(126, math.frexp(amax)[1] - 1))


def _valid(v: float) -> bool:
    return v != 0.0 and math.isfinite(v)


def _e4m3_block_scales(amax: torch.Tensor, dmax: float, global_amax: float) -> torch.Tensor:
    """Two-level E4M3 decode scale of each block: ``amax / dmax`` on the ``global_amax`` grid."""
    # A zero scale makes an all-zero block decode to zeros whichever codeword it picks.
    if not _valid(global_amax):
        return torch.where(amax == 0, 0.0, 1.0)
    two_level = _two_level(dmax, global_amax)
    scale = _div(amax, dmax).double() * two_level
    scale = scale.float().clamp(max=_E4M3_MAX).to(torch.float8_e4m3fn).float()
    scale = _mul(scale, _grid_scale(dmax, global_amax))
    return torch.where(amax == 0, 0.0, torch.where(amax.isfinite(), scale, 1.0))


def _refit_amax(
    x_amax: torch.Tensor, q_amax: torch.Tensor, scale: torch.Tensor, dmax: float, global_amax: float
) -> torch.Tensor:
    """Largest E4M3 scale not above ``x_amax / q_amax``, keeping the sign of ``scale``.

    A zero scale (an all-zero block, or one too small for the E4M3 grid) stays zero.
    """
    fitted = x_amax / q_amax
    keep = scale == 0
    keep |= ~((x_amax > 0) & (q_amax > 0) & x_amax.isfinite() & q_amax.isfinite())
    keep |= ~((fitted > 0) & fitted.isfinite())
    if not (_valid(global_amax) and global_amax > 0):
        return scale
    candidates = _mul(_e4m3_positive_grid(), _grid_scale(dmax, global_amax))
    candidates = candidates.to(fitted.device)
    # Index of the largest candidate <= fitted, clamped to the smallest one.
    idx = (torch.searchsorted(candidates, fitted.contiguous(), right=True) - 1).clamp(min=0)
    snapped = torch.copysign(candidates[idx], scale)
    return torch.where(keep, scale, snapped)


def _lane_sum(t: torch.Tensor) -> torch.Tensor:
    """Sum the last dim in warp-shuffle butterfly order, as every lane of the kernels does."""
    width = t.shape[-1]
    lanes = torch.arange(width, device=t.device)
    off = width // 2
    while off:
        t = t + t[..., lanes ^ off]
        off //= 2
    return t[..., 0]


def _block_sum(t: torch.Tensor) -> torch.Tensor:
    """Sum ``[blocks, block_size]`` left to right in float32, as ``block_sse`` does."""
    acc = torch.zeros(t.shape[0], dtype=torch.float32, device=t.device)
    for j in range(t.shape[1]):
        acc = acc + t[:, j]
    return acc


def _search(
    vectors: torch.Tensor, vec_scales: torch.Tensor, values: torch.Tensor, sign_scale: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Best codeword rows of each vector under its decode scale, and under its negation."""
    x = vectors[:, None, :]
    best_pos = _lane_sum((values[None] * vec_scales[:, None, None] - x) ** 2).argmin(dim=1)
    best_neg = None
    if sign_scale:
        xq_neg = values[None] * (-vec_scales)[:, None, None]
        best_neg = _lane_sum((xq_neg - x) ** 2).argmin(dim=1)
    return best_pos, best_neg


def prq_fake_quant_reference(
    x: torch.Tensor, fmt: str | PRQFormat, *, block_size: int, sign_scale: bool = True
) -> torch.Tensor:
    """PRQ-quantize and dequantize ``x``, whose element count is a multiple of ``block_size``.

    Blocks are consecutive runs of ``block_size`` elements of the flattened tensor. Each block is
    scaled by its amax on the E4M3 grid anchored at ``x``'s amax.
    """
    fmt = validate_args(x, fmt, block_size)
    if x.numel() == 0:
        return x.detach().clone()
    return _quantize(x, fmt, block_size, sign_scale)[0]


def prq_encode_reference(
    x: torch.Tensor,
    fmt: str | PRQFormat,
    *,
    block_size: int,
    sign_scale: bool = True,
    global_amax: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PRQ quantization of ``x`` as values, seeds and signed block scales.

    Returns :func:`prq_fake_quant_reference`'s output, the int32 seed chosen for each vector, and
    each block's float32 signed decode scale, so that the output is ``codebook[seed] * scale``.
    The scale grid is anchored at ``global_amax``, by default ``x``'s amax.
    """
    fmt = validate_args(x, fmt, block_size)
    if x.numel() == 0:
        empty = torch.empty(0, device=x.device)
        return x.detach().clone(), empty.int(), empty
    return _quantize(x, fmt, block_size, sign_scale, global_amax)


def _quantize(
    x: torch.Tensor,
    fmt: PRQFormat,
    block_size: int,
    sign_scale: bool,
    global_amax: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The values, chosen codebook rows and signed block scales of validated arguments."""
    vs = fmt.vector_size
    blocks = x.detach().reshape(-1, block_size).float()
    nblocks = blocks.shape[0]
    values = codebook(fmt, x.device)
    dmax = codebook_dmax(fmt.name)
    gmax = float(blocks.abs().max()) if global_amax is None else _f32(global_amax)
    if not math.isfinite(gmax):
        raise ValueError("PRQ fake quantization requires finite inputs")
    # Search on x scaled by the power of two that brings gmax to [1, 2), as the kernels do. The
    # scaling is exact, so codeword choices are unchanged, but squared errors and the two-level
    # scale cannot underflow or overflow for tiny or huge weights.
    shift = _pow2_shift(gmax)
    blocks = blocks * 2.0**-shift
    gmax *= 2.0**-shift
    amax = blocks.abs().amax(dim=1)
    scales = _e4m3_block_scales(amax, dmax, gmax)
    vectors = blocks.reshape(-1, vs)
    vec_scales = scales.repeat_interleave(block_size // vs)
    # Bound the [vectors, entries, vector_size] candidate tensors whatever the codebook size.
    chunk = max(1, _SEARCH_CHUNK_ELEMENTS // values.numel())
    best_pos, best_neg = [], []
    for start in range(0, vectors.shape[0], chunk):
        pos, neg = _search(
            vectors[start : start + chunk], vec_scales[start : start + chunk], values, sign_scale
        )
        best_pos.append(pos)
        best_neg.append(neg)

    rows = torch.cat(best_pos)
    q_pos = values[rows].reshape(nblocks, block_size)
    q = q_pos
    out_scale = scales
    if sign_scale:
        rows_neg = torch.cat(best_neg)
        q_neg = -values[rows_neg].reshape(nblocks, block_size)
        err_pos = _block_sum((q_pos * scales[:, None] - blocks) ** 2)
        err_neg = _block_sum((q_neg * scales[:, None] - blocks) ** 2)
        use_neg = err_neg < err_pos
        q = torch.where(use_neg[:, None], q_neg, q_pos)
        out_scale = torch.where(use_neg, -scales, scales)
        rows = torch.where(use_neg.repeat_interleave(block_size // vs), rows_neg, rows)

    out_scale = _refit_amax(amax, q.abs().amax(dim=1), out_scale, dmax, gmax)
    out = ((q * out_scale.abs()[:, None]) * 2.0**shift).to(x.dtype).reshape(x.shape)
    return out, rows.int(), (out_scale.double() * 2.0**shift).float()
