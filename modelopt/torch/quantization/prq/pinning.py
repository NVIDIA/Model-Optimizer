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

"""Pinned PRQ encodings: a weight's searched seeds and scales, cached on its weight quantizer.

A pin holds one weight's :func:`~.packing.encode_weight` tensors, its anchor, format, block size,
``sign_scale`` and a hash of each row. While the quantizer sees those values, forwards decode the
pin and export packs it instead of searching; a missing pin costs only time. Max calibration pins
CUDA-resident PRQ weights while :data:`PIN_HEADROOM` of the device stays free.
"""

import torch

from ..ggml.common import _row_keys
from ..nn.modules.tensor_quantizer import register_state_dict_only_buffers
from ..utils.calib_utils import MaxEncoder, register_max_encoder
from .backend import is_prq_quantizer, scale_anchor
from .packing import check_packable, encode_weight

__all__ = ["pinned_encoding", "slice_pin"]

PINNED_PREFIX = "_prq_pinned_"
register_state_dict_only_buffers(PINNED_PREFIX)
PIN_HEADROOM = 0.1  # fraction of a device's memory that pinning leaves free
# Peak device memory of encode_weight per weight, measured at 5.6-6.7 bytes for PRQ1-3 on bf16.
ENCODE_BYTES_PER_WEIGHT = 7
_KEY_CHUNK = 1 << 24  # weight values hashed at a time, bounding their float32 copy
_TENSORS = ("weight", "weight_scale", "weight_scale_2", "amax", "layout", "sign_scale", "row_keys")


def _sign_scale(quantizer) -> bool:
    return (quantizer.backend_extra_args or {}).get("sign_scale", True)


def _layout(quantizer, weight: torch.Tensor) -> torch.Tensor:
    # Element counts cannot tell layouts apart: [2, 128] packs to 64 bytes as prq1 in blocks of 256
    # and as prq2 in blocks of 128. Nor can row hashes tell widths apart that pad to one block, as
    # all-zero [2, 16] and [2, 32] rows do in blocks of 16: keep the logical width.
    name = quantizer.num_bits.encode()
    return torch.tensor(
        [*name, quantizer.block_sizes[-1], weight.shape[-1]],
        dtype=torch.int32,
        device=weight.device,
    )


def _weight_keys(weight: torch.Tensor) -> torch.Tensor:
    # Hash the values, not the dtype's bits: export may hand over a float32 copy of a bf16 weight.
    # A chunk of rows at a time, so the float32 copy stays bounded for any weight size.
    rows = weight.detach().reshape(-1, weight.shape[-1])
    keys = torch.empty(rows.shape[0], dtype=torch.int64, device=weight.device)
    step = max(1, _KEY_CHUNK // max(rows.shape[-1], 1))
    for i in range(0, rows.shape[0], step):
        keys[i : i + step] = _row_keys(rows[i : i + step].float())
    return keys


def _float_bits(x: float, device) -> torch.Tensor:
    return torch.tensor([x], dtype=torch.float32, device=device).view(torch.int32)


def _bits_float(bits: torch.Tensor) -> float:
    return float(bits.view(torch.float32))


def _anchor(quantizer, weight: torch.Tensor) -> float:
    anchor = scale_anchor(quantizer, weight)
    return float(weight.detach().abs().amax().float() if anchor is None else anchor)


def pin_weight(weight: torch.Tensor, quantizer) -> None:
    """Pin ``weight`` encoded as ``quantizer`` fake-quantizes it."""
    gmax, sign_scale = _anchor(quantizer, weight), _sign_scale(quantizer)
    fmt, block = quantizer.num_bits, quantizer.block_sizes[-1]
    packed = encode_weight(weight, fmt, block, sign_scale=sign_scale, global_amax=gmax)
    device = weight.device
    pin = {
        "weight": packed["weight"],
        "weight_scale": packed["weight_scale"].view(torch.uint8),
        "weight_scale_2": _float_bits(float(packed["weight_scale_2"]), device),
        "amax": _float_bits(gmax, device),
        "layout": _layout(quantizer, weight),
        "sign_scale": torch.tensor([sign_scale], dtype=torch.uint8, device=device),
        "row_keys": _weight_keys(weight),
    }
    for name, value in pin.items():
        quantizer._set_buffer(PINNED_PREFIX + name, value)


def pinned_encoding(
    quantizer, weight: torch.Tensor, global_amax: float | None = None
) -> dict[str, torch.Tensor] | None:
    """The :func:`~.packing.encode_weight` tensors pinned to ``quantizer`` for ``weight``, if any.

    ``None`` unless ``weight`` has the values the pin was encoded from, ``global_amax``, by default
    the fake quantizer's anchor, is the amax it is anchored at, and the quantizer's format, block
    size and ``sign_scale`` are the ones it was searched with.
    """
    pin = {name: getattr(quantizer, PINNED_PREFIX + name, None) for name in _TENSORS}
    keys = pin["row_keys"]
    if any(v is None for v in pin.values()) or keys.numel() != weight.shape[:-1].numel():
        return None
    if keys.device != weight.device or not torch.equal(pin["layout"], _layout(quantizer, weight)):
        return None
    anchor = _anchor(quantizer, weight) if global_amax is None else float(global_amax)
    if anchor != _bits_float(pin["amax"]) or bool(pin["sign_scale"]) != _sign_scale(quantizer):
        return None
    if not torch.equal(keys, _weight_keys(weight).reshape(keys.shape)):
        return None
    return {
        "weight": pin["weight"].reshape(*weight.shape[:-1], -1),
        "weight_scale": pin["weight_scale"]
        .view(torch.float8_e4m3fn)
        .reshape(*weight.shape[:-1], -1),
        "weight_scale_2": pin["weight_scale_2"].view(torch.float32).reshape(()),
    }


def slice_pin(source, target, weight: torch.Tensor, start: int, stop: int) -> None:
    """Give ``target`` rows ``start:stop`` of ``source``'s pin for ``weight``, if that pin is valid.

    For export, which packs each part of a fused weight (an expert's gate/up) with a quantizer copy.
    """
    if pinned_encoding(source, weight) is None:
        return
    for name in _TENSORS:
        value = getattr(source, PINNED_PREFIX + name)
        if name in ("weight", "weight_scale", "row_keys"):
            value = value.reshape(weight.shape[:-1].numel(), -1)[start:stop]
        target._set_buffer(PINNED_PREFIX + name, value.clone())


def _pin_fits(weight: torch.Tensor) -> bool:
    free, total = torch.cuda.mem_get_info(weight.device)
    return free - ENCODE_BYTES_PER_WEIGHT * weight.numel() >= PIN_HEADROOM * total


class _PRQMaxEncoder(MaxEncoder):
    """Pins each CUDA PRQ weight after max calibration, so forwards and export skip the search."""

    share_fused_amax = True  # PRQ shares weight_scale_2 across fused weights, as NVFP4 does

    def accepts(self, quantizer) -> bool:
        return is_prq_quantizer(quantizer)

    def encode(self, weight, quantizer) -> None:
        # A pin only saves time: skip CPU weights, whose reference search is too slow to run ahead,
        # ZeRO-3 partitions, empty outside the forward, and weights the packed layout cannot hold.
        if not weight.is_cuda or weight.numel() == 0 or not _pin_fits(weight):
            return
        try:
            check_packable(quantizer.num_bits, weight.shape[-1], quantizer.block_sizes[-1])
            pin_weight(weight, quantizer)
        except ValueError:  # e.g. a non-finite weight, which its fake quantizer still searches
            return


register_max_encoder("prq", _PRQMaxEncoder())
