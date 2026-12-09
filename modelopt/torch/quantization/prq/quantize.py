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

"""PRQ fake quantization: CUDA kernels for CUDA tensors, the PyTorch reference otherwise."""

import warnings

import torch

from ..extensions import get_cuda_ext_prq
from .codebook import PRQFormat, codebook
from .reference import codebook_dmax, prq_fake_quant_reference, validate_args

__all__ = ["prq_fake_quant"]

# Above this many elements the reference search takes minutes, so falling back to it is announced.
_SLOW_REFERENCE_ELEMENTS = 1 << 16


def prq_fake_quant(
    x: torch.Tensor, fmt: str | PRQFormat, *, block_size: int, sign_scale: bool = True
) -> torch.Tensor:
    """Quantize ``x`` to PRQ codewords and dequantize, over blocks of its flattened elements.

    Each block gets a signed E4M3 scale from its amax, on the grid anchored at ``x``'s amax, and
    every codeword is searched. CUDA tensors run the CUDA kernel without host syncs, apart from
    the one-time codebook upload on each device; others run the much slower PyTorch reference,
    which implements the same algorithm. The result is
    detached: this function is not differentiable, and the ``prq`` TensorQuantizer backend adds a
    straight-through gradient.

    Args:
        x: Finite float32, float16 or bfloat16 tensor whose element count is a multiple of
            ``block_size``.
        fmt: An :data:`~.codebook.PRQ_FORMATS` name or format.
        block_size: Elements sharing one E4M3 scale; a multiple of the vector size dividing 256.
        sign_scale: Also try the negated scale per block, keeping the lower-error sign.
    """
    fmt = validate_args(x, fmt, block_size)
    if x.numel() == 0:
        return x.detach().clone()
    if not x.is_cuda:
        if x.numel() > _SLOW_REFERENCE_ELEMENTS:
            warnings.warn(
                f"PRQ fake quantization of a {x.device} tensor with {x.numel()} elements runs the "
                "PyTorch reference search, which is far slower than the CUDA kernel; move the "
                "weight to a CUDA device to use it.",
                stacklevel=2,
            )
        return prq_fake_quant_reference(x, fmt, block_size=block_size, sign_scale=sign_scale)

    ext = get_cuda_ext_prq(raise_if_failed=True)
    flat = x.detach().contiguous().reshape(-1)
    # A float32 device scalar read by the kernel on the device, so no host sync is needed.
    gmax = torch.linalg.vector_norm(flat, float("inf")).float()
    # A non-finite amax would give every block a unit scale; fail on the device, without a sync.
    torch._assert_async(gmax.isfinite(), "PRQ fake quantization requires finite inputs")
    out = ext.fake_quant_exhaustive(
        flat,
        block_size,
        codebook(fmt, x.device),
        codebook_dmax(fmt.name),
        gmax,
        sign_scale,
    )
    return out.reshape(x.shape)
