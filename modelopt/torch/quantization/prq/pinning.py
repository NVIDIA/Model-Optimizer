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

A pin holds one weight's :func:`~.packing.encode_weight` tensors with the anchor, format, block
size, ``sign_scale`` and row hashes they were searched under. While the quantizer sees those values,
forwards decode the pin and export packs it instead of searching; a missing pin costs only time.

A pin is a cache, so it lives only in the process: a plain attribute, never a buffer or state-dict
entry, which DDP, FSDP2, ZeRO, offloading and checkpoints therefore never see. Any module transform
(``.to()``, casts, wrapping) drops it. It is filled lazily, by forwards of a weight whose quantizer
max calibration found resident, so it holds what a consumer asked for, in its layout.
"""

import torch

from ..ggml.common import _row_keys
from ..utils.calib_utils import MaxEncoder, register_max_encoder
from .backend import is_prq_quantizer, scale_anchor
from .packing import check_packable, encode_weight

__all__ = ["pin_weight", "pinned_encoding"]

PIN_ATTR = "_prq_pin"
PIN_HEADROOM = 0.1  # fraction of a device's memory that pinning leaves free
# Peak device memory of encode_weight per weight, measured at 5.6-6.7 bytes for PRQ1-3 on bf16.
ENCODE_BYTES_PER_WEIGHT = 7
_KEY_CHUNK = 1 << 24  # weight values hashed at a time, bounding their float32 copy


def _sign_scale(quantizer) -> bool:
    return (quantizer.backend_extra_args or {}).get("sign_scale", True)


def _layout(quantizer, weight: torch.Tensor) -> tuple:
    # Sizes cannot tell layouts apart ([2, 128] packs to 64 bytes as prq1/256 and prq2/128), nor row
    # hashes widths that pad to one block (all-zero [2, 16] and [2, 32] in blocks of 16).
    return quantizer.num_bits, quantizer.block_sizes[-1], weight.shape[-1], _sign_scale(quantizer)


def _weight_keys(weight: torch.Tensor) -> torch.Tensor:
    # Hash the values, not the dtype's bits: export may hand over a float32 copy of a bf16 weight.
    # A chunk of rows at a time, so the float32 copy stays bounded for any weight size.
    rows = weight.detach().reshape(-1, weight.shape[-1])
    keys = torch.empty(rows.shape[0], dtype=torch.int64, device=weight.device)
    step = max(1, _KEY_CHUNK // max(rows.shape[-1], 1))
    for i in range(0, rows.shape[0], step):
        keys[i : i + step] = _row_keys(rows[i : i + step].float())
    return keys


def _anchor(quantizer, weight: torch.Tensor) -> float:
    anchor = scale_anchor(quantizer, weight)
    return float(
        torch.linalg.vector_norm(weight.detach(), float("inf")) if anchor is None else anchor
    )


def pin_weight(weight: torch.Tensor, quantizer, keys: torch.Tensor | None = None) -> dict:
    """Pin ``weight`` encoded as ``quantizer`` fake-quantizes it; returns the encoding."""
    amax = _anchor(quantizer, weight)
    fmt, block = quantizer.num_bits, quantizer.block_sizes[-1]
    packed = encode_weight(weight, fmt, block, sign_scale=_sign_scale(quantizer), global_amax=amax)
    keys = _weight_keys(weight) if keys is None else keys
    setattr(quantizer, PIN_ATTR, {**packed, **_seen(quantizer, weight, keys, amax)})
    return packed


def _seen(quantizer, weight, keys, amax) -> dict:
    return {"amax": amax, "layout": _layout(quantizer, weight), "row_keys": keys}


def pinned_encoding(
    quantizer, weight: torch.Tensor, global_amax: float | None = None, keys=None
) -> dict[str, torch.Tensor] | None:
    """The :func:`~.packing.encode_weight` tensors pinned to ``quantizer`` for ``weight``, if any.

    ``None`` unless ``weight`` has the values the pin was encoded from, or a block of its rows (an
    expert or gate/up half as export and vLLM fold them), ``global_amax`` (by default the fake
    quantizer's anchor) is the pin's, and format, block size and ``sign_scale`` are unchanged.
    """
    pin = quantizer.__dict__.get(PIN_ATTR)
    rows = weight.shape[:-1].numel()
    if pin is None or "weight" not in pin or not rows or pin["row_keys"].numel() % rows:
        return None
    pinned = pin["row_keys"]
    if pinned.device != weight.device or pin["layout"] != _layout(quantizer, weight):
        return None
    anchor = _anchor(quantizer, weight) if global_amax is None else float(global_amax)
    if anchor != pin["amax"]:
        return None
    keys = _weight_keys(weight) if keys is None else keys
    match = (pinned.reshape(-1, rows) == keys).all(dim=1).nonzero()
    if not match.numel():
        return None
    block = slice(int(match[0]) * rows, (int(match[0]) + 1) * rows)
    return {
        name: pin[name].reshape(pinned.numel(), -1)[block].reshape(*weight.shape[:-1], -1)
        for name in ("weight", "weight_scale")
    } | {"weight_scale_2": pin["weight_scale_2"]}


def cached_encoding(quantizer, weight: torch.Tensor) -> dict[str, torch.Tensor] | None:
    """:func:`pinned_encoding`, else a new pin if max calibration let ``quantizer`` keep one.

    A weight is pinned the second time its forward sees the same values, at the cost of the search
    that forward runs anyway; one that changes each step, as in QAT, is never pinned. A weight that
    would leave its device short of memory is searched without pinning.
    """
    if not getattr(quantizer, "_prq_cacheable", False) or not weight.is_cuda:
        return pinned_encoding(quantizer, weight)
    keys = _weight_keys(weight)
    pinned = pinned_encoding(quantizer, weight, keys=keys)
    if pinned is not None:
        return pinned
    seen = quantizer.__dict__.get(PIN_ATTR)
    now = _seen(quantizer, weight, keys, _anchor(quantizer, weight))
    stable = seen is not None and seen["layout"] == now["layout"] and seen["amax"] == now["amax"]
    if not (stable and torch.equal(seen["row_keys"], keys)):
        setattr(quantizer, PIN_ATTR, now)  # also frees a pin of values this weight no longer has
        return None
    free, total = torch.cuda.mem_get_info(weight.device)
    if free - ENCODE_BYTES_PER_WEIGHT * weight.numel() < PIN_HEADROOM * total:
        return None
    try:
        check_packable(quantizer.num_bits, weight.shape[-1], quantizer.block_sizes[-1])
        return pin_weight(weight, quantizer, keys)
    except ValueError:  # e.g. a non-finite weight, which its fake quantizer still searches
        return None


class _PRQMaxEncoder(MaxEncoder):
    """Lets each resident PRQ weight keep the encoding its forwards search."""

    share_fused_amax = True  # PRQ shares weight_scale_2 across fused weights, as NVFP4 does

    def accepts(self, quantizer) -> bool:
        return is_prq_quantizer(quantizer)

    def enable_cache(self, quantizer, enabled: bool) -> None:
        quantizer.__dict__.pop(PIN_ATTR, None)
        quantizer._prq_cacheable = enabled


register_max_encoder("prq", _PRQMaxEncoder())
