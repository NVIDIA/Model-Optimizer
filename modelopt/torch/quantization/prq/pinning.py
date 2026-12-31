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

A pin holds a weight's :func:`~.packing.encode_weight` tensors with the anchor, layout and row
hashes they were searched under; while the quantizer sees those values, forwards decode it and
export packs it instead of searching. GPTQ stores its choices in persistent buffers.
Max search uses a process-local cache in the ``_quantizer_cache`` slot,
so no state dict, checkpoint or ModelOpt state carries it, and offload hooks and module transforms
drop it. Unlike GGML's cache it matches values, not the parameter: consumers hand over float32
copies, experts of a fused weight, or the weight of a copied quantizer.
"""

import torch

from ..ggml.common import _row_keys
from ..utils.calib_utils import MaxEncoder, register_max_encoder
from .backend import is_prq_quantizer, scale_anchor
from .packing import check_packable, encode_weight

__all__ = ["pin_encoding", "pin_weight", "pinned_encoding"]

PIN_HEADROOM = 0.1  # fraction of a device's memory that pinning leaves free
# Peak device memory of encode_weight per weight, measured at 5.6-6.7 bytes for PRQ1-3 on bf16.
ENCODE_BYTES_PER_WEIGHT = 7
_KEY_CHUNK = 1 << 24  # weight values hashed at a time, bounding their float32 copy


class _PRQCache:
    """A quantizer's ``_quantizer_cache``: its pin, or the values its weight last had."""

    def __init__(self, enabled: bool):
        self.enabled = enabled  # whether forwards may pin; set by max calibration
        self.entry: dict | None = None

    def invalidate(self) -> None:
        self.entry = None

    def __deepcopy__(self, memo) -> "_PRQCache":
        # Copies share the pin, which nothing writes: export copies a fused gate/up quantizer for
        # each half, and each copy would otherwise hold the whole pin again.
        copy = _PRQCache(self.enabled)
        copy.entry = self.entry
        return copy


def release_if_trainable(quantizer, weight: torch.Tensor) -> bool:
    """Whether this forward can train ``weight``; if so, frees the pin forwards made for it.

    A caller that quantizes a copy of ``weight`` with grad disabled (as an ``autograd.Function``
    does) calls it with the original weight first.
    """
    trainable = weight.requires_grad and torch.is_grad_enabled()
    cache = getattr(quantizer, "_quantizer_cache", None)
    if trainable and isinstance(cache, _PRQCache) and cache.enabled:
        cache.invalidate()
    return trainable


def _entry(quantizer) -> dict | None:
    if hasattr(quantizer, "_prq_gptq_layout"):
        fmt, block, width, signed = quantizer._prq_gptq_layout.tolist()
        return {
            "layout": (f"prq{fmt}", block, width, bool(signed)),
            "row_keys": quantizer._prq_gptq_keys,
            "amax": float(quantizer._prq_gptq_amax.view(torch.float32)),
            "weight": quantizer._prq_gptq_weight,
            "weight_scale": quantizer._prq_gptq_codes.view(torch.float8_e4m3fn),
            "weight_scale_2": quantizer._prq_gptq_scale.view(torch.float32),
        }
    cache = getattr(quantizer, "_quantizer_cache", None)
    return cache.entry if isinstance(cache, _PRQCache) else None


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
    if not isinstance(quantizer._quantizer_cache, _PRQCache):
        quantizer._quantizer_cache = _PRQCache(enabled=False)
    quantizer._quantizer_cache.entry = {**packed, **_seen(quantizer, weight, keys, amax)}
    return packed


def pin_encoding(quantizer, weight: torch.Tensor, packed: dict, amax: float) -> None:
    """Keep GPTQ choices across offload and checkpoint restore, independent of the max cache.

    Integer buffers preserve the FP8 and FP32 bits across module dtype conversions.
    Row keys still reject a payload when the actual weight values change.
    """
    fmt, block, width, signed = _layout(quantizer, weight)
    payload = {
        "layout": torch.tensor(
            [int(fmt.removeprefix("prq")), block, width, signed], device=weight.device
        ),
        "keys": _weight_keys(weight),
        "amax": torch.tensor(amax, dtype=torch.float32, device=weight.device).view(torch.int32),
        "weight": packed["weight"],
        "codes": packed["weight_scale"].view(torch.uint8),
        "scale": packed["weight_scale_2"].view(torch.int32),
    }
    for name, value in payload.items():
        quantizer._set_buffer("_prq_gptq_" + name, value)


def _seen(quantizer, weight, keys, amax) -> dict:
    return {"amax": amax, "layout": _layout(quantizer, weight), "row_keys": keys}


def pinned_encoding(
    quantizer, weight: torch.Tensor, global_amax: float | None = None
) -> dict[str, torch.Tensor] | None:
    """The :func:`~.packing.encode_weight` tensors pinned to ``quantizer`` for ``weight``, if any.

    ``None`` unless ``weight`` has the values the pin was encoded from, or a block of its rows (an
    expert or gate/up half as export and vLLM fold them), ``global_amax`` (by default the fake
    quantizer's anchor) is the pin's, and format, block size and ``sign_scale`` are unchanged. The
    tensors are the caller's own, holding only ``weight``'s rows: changing them changes no pin.
    """
    views = _pinned_views(quantizer, weight, global_amax)
    return None if views is None else {name: t.clone() for name, t in views.items()}


def _pinned_views(quantizer, weight, global_amax=None, keys=None) -> dict | None:
    pin = _entry(quantizer)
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

    A weight is pinned the second time a forward that cannot train it (``no_grad``, as generation,
    evaluation and export run) sees the same values, at the cost of the search that forward runs
    anyway. A forward that can train it frees the pin forwards made, so QAT steps search as before
    and hold none; so does a weight that would leave its device short of memory.
    """
    cache = getattr(quantizer, "_quantizer_cache", None)
    if weight.is_cuda and torch.cuda.is_current_stream_capturing():
        return None  # the search runs without host syncs; matching a pin does not
    if not (isinstance(cache, _PRQCache) and cache.enabled and weight.is_cuda):
        return _pinned_views(quantizer, weight)
    if release_if_trainable(quantizer, weight):
        return None
    keys = _weight_keys(weight)
    pinned = _pinned_views(quantizer, weight, keys=keys)
    if pinned is not None:
        return pinned
    seen = cache.entry
    now = _seen(quantizer, weight, keys, _anchor(quantizer, weight))
    stable = seen is not None and (
        seen["row_keys"].device == keys.device  # nn.DataParallel replicas share one cache
        and (seen["layout"], seen["amax"]) == (now["layout"], now["amax"])
        and torch.equal(seen["row_keys"], keys)
    )
    if not stable:
        cache.entry = now  # also frees a pin of values this weight no longer has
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
        quantizer._quantizer_cache = _PRQCache(enabled)


register_max_encoder("prq", _PRQMaxEncoder())
