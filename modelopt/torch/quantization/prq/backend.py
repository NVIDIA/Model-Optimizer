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


"""TensorQuantizer backend for PRQ weight fake quantization."""

import torch

from ..nn.modules.tensor_quantizer import TensorQuantizer, register_quant_backend
from .codebook import PRQ_FORMATS
from .quantize import prq_fake_quant

__all__ = ["fused_amax", "is_prq_quantizer", "prq_backend", "scale_anchor"]

_EXTRA_ARGS = {"sign_scale"}


def fused_amax(quantizer, device=None) -> torch.Tensor | None:
    """The calibrated per-tensor amax, raised to its fused group's ``_fused_amax``; ``None`` if unset.

    A configured ``constant_amax`` is returned as set, whatever calibration or a sync wrote since.
    """
    if quantizer._use_constant_amax:
        return torch.full((), torch.finfo(torch.float8_e4m3fn).max, device=device)
    amax = getattr(quantizer, "amax", None)
    if getattr(quantizer, "_constant_amax", None) is not None:
        if device is None and amax is not None:
            device = amax.device
        return torch.full((), float(quantizer._constant_amax), device=device)
    if amax is None or amax.numel() != 1:
        return None
    amax = amax.detach().float().reshape(())
    shared = getattr(quantizer, "_fused_amax", None)
    return amax if shared is None else torch.maximum(amax, shared.detach().to(amax).reshape(()))


def scale_anchor(quantizer, weight: torch.Tensor) -> torch.Tensor | None:
    """:func:`fused_amax`, never below ``weight``'s own amax: the anchor of its scale grid."""
    amax = fused_amax(quantizer, weight.device)
    if amax is None:
        return None
    own = torch.linalg.vector_norm(weight.detach(), float("inf")).float()  # no full-size abs()
    return torch.maximum(amax.to(own.device), own)


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, kwargs):
        return prq_fake_quant(inputs, **kwargs)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class _PinnedStraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, values):
        return values

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def prq_backend(inputs: torch.Tensor, quantizer) -> torch.Tensor:
    """Fake-quantize ``inputs`` to the PRQ format named by ``quantizer.num_bits``.

    The quantizer's ``block_sizes[-1]`` sets the E4M3 scale block; ``backend_extra_args`` may set
    ``sign_scale``. Scales are anchored at :func:`scale_anchor`: the calibrated per-tensor amax,
    shared across fused weights, or before calibration the tensor's own amax. A weight whose
    encoding is pinned to ``quantizer`` (see :mod:`.pinning`) is decoded from the pin instead.

    Rows are zero-padded at their end to whole blocks, as the packed export pads them. With
    ``"type": "dynamic"`` block sizes, as NVFP4 uses, max calibration records the per-tensor amax
    that the packed export shares across fused weights; static ones calibrate an amax per block.
    """
    num_bits = getattr(quantizer, "num_bits", None)
    if not isinstance(num_bits, str) or num_bits not in PRQ_FORMATS:
        raise ValueError(f"The prq backend requires num_bits in {sorted(PRQ_FORMATS)}")
    block_sizes = quantizer.block_sizes or {}
    block_size = block_sizes.get(-1)
    if block_size is None or set(block_sizes) - {-1, "type"}:
        raise ValueError("The prq backend requires block_sizes {-1: block_size}")
    kwargs = dict(quantizer.backend_extra_args or {})
    unknown = set(kwargs) - _EXTRA_ARGS
    if unknown:
        raise ValueError(f"Unsupported prq backend_extra_args: {sorted(unknown)}")
    kwargs.update(fmt=num_bits, block_size=block_size)
    # Static block sizes hand over whole blocks; dynamic ones whole rows.
    k = inputs.shape[-1]
    # Local: the pinning module imports this one.
    from .packing import decode_weight
    from .pinning import cached_encoding

    pinned = cached_encoding(quantizer, inputs)
    if pinned is not None:
        values = decode_weight(**pinned, fmt=num_bits, in_features=k, dtype=inputs.dtype)
        return _PinnedStraightThrough.apply(inputs, values)
    kwargs["global_amax"] = scale_anchor(quantizer, inputs)
    pad = -k % block_size
    padded = torch.nn.functional.pad(inputs, (0, pad)) if pad else inputs
    return _StraightThrough.apply(padded, kwargs)[..., :k]


def is_prq_quantizer(quantizer) -> bool:
    """Whether ``quantizer`` is an enabled quantizer of the ``prq`` backend."""
    return (
        isinstance(quantizer, TensorQuantizer)
        and quantizer.is_enabled
        and getattr(quantizer, "backend", None) == "prq"
    )


register_quant_backend("prq", prq_backend)
