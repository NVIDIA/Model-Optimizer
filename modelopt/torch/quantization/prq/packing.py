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
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..nn import GroupedQuantizer, SequentialQuantizer, TensorQuantizer
from ..utils import weight_attr_names
from ..utils.core_utils import _weight_quantizer_container
from .backend import is_prq_quantizer
from .codebook import PRQFormat, codebook, get_format
from .quantize import prq_encode
from .reference import _grid_scale, _pow2_shift, check_block_size, codebook_dmax

__all__ = [
    "check_weight_packable",
    "decode_weight",
    "encode_weight",
    "iter_prq_weights",
    "pack_in_background",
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


def _scale_2(fmt: PRQFormat, gmax: float) -> float:
    """The ``weight_scale_2`` of a weight anchored at ``gmax``, 0 for an all-zero weight."""
    if not gmax > 0:
        return 0.0
    # The kernels pick E4M3 scales on the grid of gmax normalized to [1, 2); store them there.
    shift = _pow2_shift(gmax)
    # Block scales are E4M3 codes times this float32 grid scale, so they decode exactly.
    scale_2 = math.ldexp(_grid_scale(codebook_dmax(fmt.name), gmax * 2.0**-shift), shift)
    if not torch.finfo(torch.float32).tiny <= scale_2 <= torch.finfo(torch.float32).max:
        raise ValueError(f"{fmt.name}: weight_scale_2 {scale_2} is out of float32 range")
    return scale_2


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
    scale_2 = _scale_2(fmt, gmax)
    values, seeds, scales = prq_encode(
        padded, fmt, block_size=block_size, sign_scale=sign_scale, global_amax=gmax
    )
    if gmax > 0:
        e4m3 = (scales.double() / scale_2).float().to(torch.float8_e4m3fn)
    else:
        e4m3 = torch.zeros_like(scales).to(torch.float8_e4m3fn)
    kp = padded.shape[-1]
    packed = {
        "weight": pack_seeds(seeds.reshape(-1, kp // fmt.vector_size), fmt),
        "weight_scale": e4m3.reshape(-1, kp // block_size),
        "weight_scale_2": torch.tensor(scale_2, dtype=torch.float32, device=weight.device),
    }
    # A consumer must decode the stored tensors to the fake quant; chunked to bound temporaries.
    values = values.reshape(-1, kp)
    step = max(1, (1 << 24) // kp)
    for i in range(0, len(values), step):
        chunk = {k: v[i : i + step] if v.dim() else v for k, v in packed.items()}
        if not torch.equal(
            decode_weight(**chunk, fmt=fmt, in_features=kp).to(values.dtype), values[i : i + step]
        ):
            raise RuntimeError(f"{fmt.name}: packed weights do not decode to the fake quant")
    rows = padded.shape[:-1]
    return {k: v.reshape(*rows, -1) if v.dim() else v for k, v in packed.items()}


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


def check_weight_packable(
    k: int, quantizer: TensorQuantizer, input_quantizer=None, output_quantizer=None
) -> None:
    """Raise unless :func:`pack_weight` can write a weight with rows of ``k`` for these quantizers."""
    activations = [
        leaf
        for q in (input_quantizer, output_quantizer)
        for leaf in (q if isinstance(q, SequentialQuantizer) else [q])
    ]
    if any(isinstance(q, TensorQuantizer) and q.is_enabled for q in activations):
        raise NotImplementedError("PRQ export is weight-only.")
    # Even a disabled quantizer applies these, and the checkpoint does not record them.
    if any(
        getattr(q, "pre_quant_scale", None) is not None or getattr(q, "rotate_is_enabled", False)
        for q in [quantizer, *activations]
    ):
        raise NotImplementedError("PRQ export does not support pre-scaled or rotated tensors.")
    check_block_size(quantizer.num_bits, quantizer.block_sizes[-1])
    check_packable(quantizer.num_bits, k, quantizer.block_sizes[-1])


def pack_weight(
    weight: torch.Tensor, quantizer: TensorQuantizer, input_quantizer=None
) -> dict[str, torch.Tensor]:
    """Encode ``weight`` as ``quantizer`` quantizes it, anchored at the quantizer's scalar amax.

    Returns the tensors of :func:`encode_weight`. The amax is the one max calibration records,
    which export shares across the weights a serving engine fuses (q/k/v, gate/up).
    """
    check_weight_packable(weight.shape[-1], quantizer, input_quantizer)
    amax = quantizer.amax
    if amax is None or amax.numel() != 1:
        raise RuntimeError(
            "The PRQ weight quantizer has no per-tensor amax; calibrate it with max."
        )
    args = (weight, quantizer.num_bits, quantizer.block_sizes[-1])
    kwargs = {
        "sign_scale": (quantizer.backend_extra_args or {}).get("sign_scale", True),
        "global_amax": float(amax),
    }
    if _background is not None and weight.is_cuda:
        return _background.submit(*args, **kwargs)
    return encode_weight(*args, **kwargs)


class _BackgroundPacker:
    """Encodes on a worker thread and side stream per CUDA device, so devices search at once."""

    def __init__(self):
        self._workers: dict[torch.device, tuple[ThreadPoolExecutor, torch.cuda.Stream]] = {}
        self._jobs: list[Future] = []

    def submit(
        self, weight, fmt, block_size, *, sign_scale, global_amax
    ) -> dict[str, torch.Tensor]:
        """Return :func:`encode_weight`'s tensors, empty until a worker fills them."""
        fmt = get_format(fmt)
        check_packable(fmt, weight.shape[-1], block_size)
        kp, rows, device = (
            -(-weight.shape[-1] // block_size) * block_size,
            weight.shape[:-1],
            weight.device,
        )
        out = {
            "weight": torch.empty(
                *rows, kp // fmt.vector_size * fmt.seed_bits // 8, dtype=torch.uint8, device=device
            ),
            "weight_scale": torch.empty(
                *rows, kp // block_size, dtype=torch.float8_e4m3fn, device=device
            ),
            "weight_scale_2": torch.tensor(
                _scale_2(fmt, global_amax), dtype=torch.float32, device=device
            ),
        }
        # The worker's stream waits for the weight as this thread's stream has it.
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(device))
        if device not in self._workers:
            self._workers[device] = (ThreadPoolExecutor(1), torch.cuda.Stream(device))
        executor, stream = self._workers[device]
        job = executor.submit(
            self._encode_into, out, ready, stream, weight, fmt, block_size, sign_scale, global_amax
        )
        self._jobs.append(job)
        return out

    @staticmethod
    def _encode_into(out, ready, stream, weight, fmt, block_size, sign_scale, global_amax):
        with torch.cuda.device(stream.device), torch.cuda.stream(stream):
            stream.wait_event(ready)
            packed = encode_weight(
                weight, fmt, block_size, sign_scale=sign_scale, global_amax=global_amax
            )
            for name in ("weight", "weight_scale"):
                # The caller may drop the tensor before this copy runs.
                out[name].record_stream(stream)
                out[name].copy_(packed[name])

    def join(self) -> None:
        """Wait for every job and raise the first error."""
        try:
            for job in self._jobs:
                job.result()
        finally:
            for executor, stream in self._workers.values():
                executor.shutdown(cancel_futures=True)
                stream.synchronize()


_background: _BackgroundPacker | None = None


@contextmanager
def pack_in_background():
    """Within the block, :func:`pack_weight` of a CUDA weight returns at once and encodes later.

    A worker per device encodes, so a model spread over several GPUs encodes on all of them at
    once. The returned tensors hold their values only once the block exits, which waits for the
    workers and raises the first error; nothing in the block may read them. Source weights stay
    alive until their encode finishes.
    """
    global _background
    if _background is not None:
        yield
        return
    packer = _background = _BackgroundPacker()
    try:
        yield
    except BaseException:
        _background = None
        # The caller's error is the one to report.
        with suppress(Exception):
            packer.join()
        raise
    _background = None
    packer.join()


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
