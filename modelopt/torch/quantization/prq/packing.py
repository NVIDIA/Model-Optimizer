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

"""Packed PRQ weights: seeds, signed E4M3 block scales and a per-tensor FP32 scale.

The layout mirrors NVFP4's checkpoint tensors, with seeds in place of FP4 nibbles. A weight
``[..., K]`` is stored as

* ``weight``: uint8 ``[..., Kp * seed_bits / (8 * vector_size)]``, the seeds of each row as a
  dense LSB-first bitstream: a 16-bit seed is two little-endian bytes, and two 12-bit seeds share
  three bytes.
* ``weight_scale``: float8_e4m3fn ``[..., Kp / block_size]``, one signed scale per block; the sign
  negates the block.
* ``weight_scale_2``: float32 scalar, so that a weight decodes as
  ``codebook[seed] * weight_scale * weight_scale_2``.

Rows are zero-padded to ``Kp``, the next multiple of ``block_size``, before encoding, exactly as
the fake quantizer pads them. Padding weights do not decode to zero, so consumers slice decoded
rows back to ``K``.
"""

import math
from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..nn import GroupedQuantizer, SequentialQuantizer, TensorQuantizer
from ..utils import weight_attr_names
from ..utils.core_utils import _weight_quantizer_container
from .backend import is_prq_quantizer
from .codebook import PRQFormat, codebook, get_format
from .quantize import prq_encode
from .reference import _pow2_shift, _two_level, codebook_dmax

__all__ = [
    "check_packable",
    "checkpoint_metadata",
    "decode_weight",
    "encode_weight",
    "iter_prq_weights",
    "pack_weight",
]


def _check_seed_bits(fmt: PRQFormat) -> None:
    if fmt.seed_bits not in (12, 16):
        raise NotImplementedError(f"{fmt.name}: no packing for {fmt.seed_bits}-bit seeds")


def check_packable(fmt: str | PRQFormat, k: int, block_size: int) -> None:
    """Raise ``ValueError`` unless rows of ``k`` weights, padded to ``block_size``, pack whole."""
    fmt = get_format(fmt)
    _check_seed_bits(fmt)
    seeds_per_row = -(-k // block_size) * block_size // fmt.vector_size
    if fmt.seed_bits == 12 and seeds_per_row % 2:
        raise ValueError(
            f"{fmt.name}: 12-bit seeds pack two per three bytes, but a padded row has "
            f"{seeds_per_row} seeds; use a block size that is a multiple of {2 * fmt.vector_size}"
        )


def pack_seeds(seeds: torch.Tensor, fmt: str | PRQFormat) -> torch.Tensor:
    """Pack integer seeds ``[..., n]`` as uint8 ``[..., n * seed_bits / 8]``, LSB first."""
    fmt = get_format(fmt)
    check_packable(fmt, seeds.shape[-1] * fmt.vector_size, fmt.vector_size)
    s = seeds.to(torch.int32)
    if fmt.seed_bits == 16:
        packed = torch.stack([s & 0xFF, s >> 8], dim=-1)
        return packed.flatten(-2).to(torch.uint8)
    a, b = s[..., 0::2], s[..., 1::2]
    packed = torch.stack([a & 0xFF, (a >> 8) | ((b & 0xF) << 4), b >> 4], dim=-1)
    return packed.flatten(-2).to(torch.uint8)


def unpack_seeds(packed: torch.Tensor, fmt: str | PRQFormat) -> torch.Tensor:
    """Inverse of :func:`pack_seeds`: int32 seeds ``[..., n]``."""
    fmt = get_format(fmt)
    _check_seed_bits(fmt)
    if packed.dtype != torch.uint8:
        raise TypeError(f"{fmt.name}: packed seeds are uint8 bytes, got {packed.dtype}")
    p = packed.to(torch.int32)
    if fmt.seed_bits == 16:
        p = p.unflatten(-1, (-1, 2))
        return p[..., 0] | (p[..., 1] << 8)
    p = p.unflatten(-1, (-1, 3))
    a = p[..., 0] | ((p[..., 1] & 0xF) << 8)
    b = (p[..., 1] >> 4) | (p[..., 2] << 4)
    return torch.stack([a, b], dim=-1).flatten(-2)


def checkpoint_metadata(fmt: str | PRQFormat, block_size: int) -> dict:
    """The quantization config entry describing a layer packed by :func:`encode_weight`."""
    fmt = get_format(fmt)
    _check_seed_bits(fmt)
    return {
        "quant_algo": fmt.name.upper(),
        "group_size": block_size,
        "vector_size": fmt.vector_size,
        "seed_bits": fmt.seed_bits,
        "generator": fmt.generator,
        "effective_bits": fmt.seed_bits / fmt.vector_size + 8 / block_size,
        "packing": "prq",
        "k_padding": "zero_to_block",
    }


def encode_weight(
    weight: torch.Tensor,
    fmt: str | PRQFormat,
    block_size: int,
    *,
    sign_scale: bool = True,
    global_amax: float | None = None,
) -> dict[str, torch.Tensor]:
    """Encode ``weight [..., K]`` as the PRQ fake quantizer quantizes it.

    Returns ``weight``, ``weight_scale`` and ``weight_scale_2`` (see the module docstring). The
    scale grid is anchored at ``global_amax``, by default the weight's own amax as in the ``prq``
    backend. Weights a serving engine fuses (q/k/v, gate/up) pass their shared amax, so they get
    one ``weight_scale_2``. Raises if the packed weight does not decode to the PRQ quantization
    on that grid.
    """
    fmt = get_format(fmt)
    # Check before the search, which is long.
    check_packable(fmt, weight.shape[-1], block_size)
    pad = -weight.shape[-1] % block_size
    padded = F.pad(weight.detach(), (0, pad)) if pad else weight.detach()
    own_amax = float(padded.abs().amax().float()) if padded.numel() else 0.0
    if not math.isfinite(own_amax):
        raise ValueError(f"{fmt.name}: the weight is not finite")
    gmax = own_amax if global_amax is None else float(global_amax)
    if not gmax >= own_amax:
        raise ValueError(f"{fmt.name}: global_amax {gmax} is below the weight's amax {own_amax}")
    if gmax > 0:
        # The kernels pick E4M3 scales on the grid of gmax normalized to [1, 2); store them there.
        shift = _pow2_shift(gmax)
        two_level = _two_level(codebook_dmax(fmt.name), gmax * 2.0**-shift)
        scale_2 = 2.0**shift / two_level
        if not torch.finfo(torch.float32).tiny <= scale_2 <= torch.finfo(torch.float32).max:
            raise ValueError(f"{fmt.name}: weight_scale_2 {scale_2} is out of float32 range")
    values, seeds, scales = prq_encode(
        padded, fmt, block_size=block_size, sign_scale=sign_scale, global_amax=gmax
    )
    rows = padded.shape[:-1]
    if gmax > 0:
        e4m3 = (scales.double() * (two_level * 2.0**-shift)).float().to(torch.float8_e4m3fn)
        # Max scales are E4M3 grid points by construction; a mismatch means a broken encoder.
        if not torch.equal((e4m3.double() * scale_2).float(), scales):
            raise RuntimeError(f"{fmt.name}: block scales are off the E4M3 grid")
    else:
        e4m3 = torch.zeros_like(scales).to(torch.float8_e4m3fn)
        scale_2 = 0.0
    seeds = seeds.reshape(-1, padded.shape[-1] // fmt.vector_size)
    packed_seeds = pack_seeds(seeds, fmt)
    _check_decode(packed_seeds, scales.reshape(len(seeds), -1), values.reshape(len(seeds), -1), fmt)
    return {
        "weight": packed_seeds.reshape(*rows, -1),
        "weight_scale": e4m3.reshape(*rows, -1),
        "weight_scale_2": torch.tensor(scale_2, dtype=torch.float32, device=weight.device),
    }


def iter_prq_weights(module: nn.Module) -> Iterator[tuple[str, list[TensorQuantizer], bool]]:
    """Yield ``(weight name, quantizers, per expert)`` for each PRQ-quantized weight of ``module``.

    Not recursive. A fused-experts weight has one quantizer per expert (``per expert``); any other
    weight has one quantizer, or a ``GroupedQuantizer``'s.
    """
    for name in weight_attr_names(module):
        container = _weight_quantizer_container(module, name)
        per_expert = isinstance(container, nn.ModuleList) and not isinstance(
            container, GroupedQuantizer
        )
        quantizers = list(container) if isinstance(container, nn.ModuleList) else [container]
        if any(is_prq_quantizer(q) for q in quantizers):
            yield name, quantizers, per_expert


def pack_weight(
    weight: torch.Tensor, quantizer: TensorQuantizer, input_quantizer=None
) -> dict[str, torch.Tensor]:
    """Encode ``weight`` as ``quantizer`` quantizes it, anchored at the quantizer's scalar amax.

    Returns the tensors of :func:`encode_weight`. The amax is the one max calibration records,
    which export shares across the weights a serving engine fuses (q/k/v, gate/up).
    """
    inputs = (
        list(input_quantizer)
        if isinstance(input_quantizer, SequentialQuantizer)
        else [input_quantizer]
    )
    if any(isinstance(q, TensorQuantizer) and q.is_enabled for q in inputs):
        raise NotImplementedError("PRQ export is weight-only.")
    # Even a disabled quantizer applies these, and the checkpoint does not record them.
    if any(
        getattr(q, "pre_quant_scale", None) is not None or getattr(q, "rotate_is_enabled", False)
        for q in [quantizer, *inputs]
    ):
        raise NotImplementedError("PRQ export does not support pre-scaled or rotated tensors.")
    amax = quantizer.amax
    if amax is None or amax.numel() != 1:
        raise RuntimeError(
            "The PRQ weight quantizer has no per-tensor amax; calibrate it with max."
        )
    return encode_weight(
        weight,
        quantizer.num_bits,
        quantizer.block_sizes[-1],
        sign_scale=(quantizer.backend_extra_args or {}).get("sign_scale", True),
        global_amax=float(amax),
    )


def _check_decode(
    packed: torch.Tensor, scales: torch.Tensor, values: torch.Tensor, fmt: PRQFormat
) -> None:
    """Raise unless the packed seeds and the kernel's scales reproduce the quantized ``values``.

    Uses the kernel's float32 scales: ``weight_scale * weight_scale_2`` can differ from them by an
    ulp. Chunked over rows to bound the decode temporaries.
    """
    cb = codebook(fmt, packed.device)
    step = max(1, (1 << 24) // values.shape[-1])
    for i in range(0, len(values), step):
        decoded = cb[unpack_seeds(packed[i : i + step], fmt).long()].flatten(-2)
        decoded *= scales[i : i + step].repeat_interleave(decoded.shape[-1] // scales.shape[-1], -1)
        if not torch.equal(decoded.to(values.dtype), values[i : i + step]):
            raise RuntimeError(f"{fmt.name}: packed weights do not decode to the fake quant")


def decode_weight(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    *,
    fmt: str | PRQFormat,
    in_features: int,
) -> torch.Tensor:
    """Decode packed PRQ tensors to float32 ``[..., in_features]``."""
    fmt = get_format(fmt)
    seeds = unpack_seeds(weight, fmt)
    values = codebook(fmt, weight.device)[seeds.long()].flatten(-2)
    scale = weight_scale.float() * weight_scale_2.float()
    block_size = values.shape[-1] // weight_scale.shape[-1]
    return (values * scale.repeat_interleave(block_size, dim=-1))[..., :in_features]
