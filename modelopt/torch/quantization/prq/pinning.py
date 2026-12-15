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

"""Pinned PRQ encodings: a weight's searched seeds and scales kept on its weight quantizer.

A pin holds the :func:`~.packing.encode_weight` tensors of one weight, the amax they are anchored
at, and a hash of each row of the weight they were encoded from. The anchor is the fake quantizer's
(:func:`~.backend.scale_anchor`), which max calibration shares across fused weights as export does,
so while the quantizer is handed that same weight, its forwards decode the pin instead of
searching and export packs it. Max calibration pins every PRQ weight on a CUDA device, and
an algorithm that picks codes by another criterion pins its own with :func:`pin_weight`.

The pin is a set of integer buffers, so it moves with offloading, is saved by
``mto.save``/``restore``, and survives casts of the model such as ``model.bfloat16()``.
"""

import torch

from ..ggml.common import _row_keys
from ..utils.calib_utils import MaxEncoder, register_max_encoder
from .backend import is_prq_quantizer, scale_anchor
from .codebook import get_format
from .packing import check_packable, encode_weight

__all__ = ["pin_weight", "pinned_encoding"]

_PREFIX = "_prq_pinned_"
_TENSORS = ("weight", "weight_scale", "weight_scale_2", "amax", "row_keys")


def _sign_scale(quantizer) -> bool:
    return (quantizer.backend_extra_args or {}).get("sign_scale", True)


def _weight_keys(weight: torch.Tensor) -> torch.Tensor:
    return _row_keys(weight.detach().reshape(-1, weight.shape[-1]))


def _float_bits(x: float, device) -> torch.Tensor:
    return torch.tensor([x], dtype=torch.float32, device=device).view(torch.int32)


def _bits_float(bits: torch.Tensor) -> float:
    return float(bits.view(torch.float32))


def _anchor(quantizer, weight: torch.Tensor) -> float:
    anchor = scale_anchor(quantizer, weight)
    return float(weight.detach().abs().amax().float() if anchor is None else anchor)


def pin_weight(weight: torch.Tensor, quantizer, packed: dict[str, torch.Tensor] | None = None):
    """Pin ``packed``, by default ``weight`` encoded as ``quantizer`` fake-quantizes it.

    ``packed`` takes :func:`~.packing.encode_weight`'s tensors for ``weight``, anchored where the
    fake quantizer anchors it (:func:`~.backend.scale_anchor`).
    """
    gmax = _anchor(quantizer, weight)
    if packed is None:
        packed = encode_weight(
            weight,
            quantizer.num_bits,
            quantizer.block_sizes[-1],
            sign_scale=_sign_scale(quantizer),
            global_amax=gmax,
        )
    device = weight.device
    pin = {
        "weight": packed["weight"],
        "weight_scale": packed["weight_scale"].view(torch.uint8),
        "weight_scale_2": _float_bits(float(packed["weight_scale_2"]), device),
        "amax": _float_bits(gmax, device),
        "row_keys": _weight_keys(weight),
    }
    for name, value in pin.items():
        quantizer._set_buffer(_PREFIX + name, value)


def pinned_encoding(
    quantizer, weight: torch.Tensor, global_amax: float | None = None
) -> dict[str, torch.Tensor] | None:
    """The :func:`~.packing.encode_weight` tensors pinned to ``quantizer`` for ``weight``, if any.

    ``None`` unless ``weight`` is the weight the pin was encoded from and ``global_amax``, by
    default the fake quantizer's anchor, is the amax it is anchored at.
    """
    pin: dict[str, torch.Tensor] = {}
    for name in _TENSORS:
        value = getattr(quantizer, _PREFIX + name, None)
        if value is None:
            return None
        pin[name] = value
    keys = pin["row_keys"]
    rows = weight.shape[:-1].numel()
    if keys.numel() != rows or keys.device != weight.device:
        return None
    # A pin encoded under another format or block size (the quantizer was reconfigured).
    fmt, block = get_format(quantizer.num_bits), quantizer.block_sizes[-1]
    blocks = -(-weight.shape[-1] // block)
    if (
        pin["weight"].numel() != rows * blocks * block // fmt.vector_size * fmt.seed_bits // 8
        or pin["weight_scale"].numel() != rows * blocks
    ):
        return None
    if not torch.equal(keys, _weight_keys(weight).reshape(keys.shape)):
        return None
    if global_amax is None:
        global_amax = _anchor(quantizer, weight)
    if float(global_amax) != _bits_float(pin["amax"]):
        return None
    return {
        "weight": pin["weight"].reshape(*weight.shape[:-1], -1),
        "weight_scale": pin["weight_scale"]
        .view(torch.float8_e4m3fn)
        .reshape(*weight.shape[:-1], -1),
        "weight_scale_2": pin["weight_scale_2"].view(torch.float32).reshape(()),
    }


class _PRQMaxEncoder(MaxEncoder):
    """Pins each CUDA PRQ weight after max calibration, so forwards and export skip the search."""

    share_fused_amax = True  # PRQ shares weight_scale_2 across fused weights, as NVFP4 does

    def accepts(self, quantizer) -> bool:
        return is_prq_quantizer(quantizer)

    def encode(self, weight, quantizer) -> None:
        # A pin only saves time: the CPU reference search is too slow to run ahead, and a weight
        # the packed layout cannot hold keeps being searched by its fake quantizer.
        if not weight.is_cuda:
            return
        try:
            check_packable(quantizer.num_bits, weight.shape[-1], quantizer.block_sizes[-1])
        except ValueError:
            return
        try:
            pin_weight(weight, quantizer)
        except ValueError:  # e.g. a non-finite weight, which its fake quantizer still searches
            return


register_max_encoder("prq", _PRQMaxEncoder())
