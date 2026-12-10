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

from ..nn.modules.tensor_quantizer import register_quant_backend
from .codebook import PRQ_FORMATS
from .quantize import prq_fake_quant

__all__ = ["prq_backend"]

_EXTRA_ARGS = {"sign_scale"}


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, kwargs):
        return prq_fake_quant(inputs, **kwargs)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def prq_backend(inputs: torch.Tensor, quantizer) -> torch.Tensor:
    """Fake-quantize ``inputs`` to the PRQ format named by ``quantizer.num_bits``.

    The quantizer's ``block_sizes[-1]`` sets the E4M3 scale block; ``backend_extra_args`` may set
    ``sign_scale``. Scales are anchored at the tensor's own amax, so a weight sharded by tensor or
    FSDP2 parallelism is anchored per shard, as the internal kernels do.
    """
    num_bits = getattr(quantizer, "num_bits", None)
    if not isinstance(num_bits, str) or num_bits not in PRQ_FORMATS:
        raise ValueError(f"The prq backend requires num_bits in {sorted(PRQ_FORMATS)}")
    block_sizes = quantizer.block_sizes or {}
    block_size = block_sizes.get(-1)
    if (
        block_size is None
        or set(block_sizes) - {-1, "type"}
        or block_sizes.get("type", "static") != "static"
    ):
        raise ValueError("The prq backend requires static block_sizes {-1: block_size}")
    kwargs = dict(quantizer.backend_extra_args or {})
    unknown = set(kwargs) - _EXTRA_ARGS
    if unknown:
        raise ValueError(f"Unsupported prq backend_extra_args: {sorted(unknown)}")
    kwargs.update(fmt=num_bits, block_size=block_size)
    return _StraightThrough.apply(inputs, kwargs)


register_quant_backend("prq", prq_backend)
