# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Implements MXFP4 quantization for efficient tensor storage and computation."""

import functools

import torch

from ..qtensor.base_qtensor import BaseQuantizedTensor, _refuse_dtensor

__all__ = ["MXFP4QTensor"]


class MXFP4QTensor(BaseQuantizedTensor):
    """Implements the MXFP4 quantization on tensors for more efficient storage or computation.

    Attributes:
        quantized_data (torch.Tensor): The quantized data stored as a packed fp8 tensor.
    """

    E2M1_max = 6.0

    E2M1_values = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    E2M1_bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5])

    @classmethod
    def quantize(cls, input: torch.Tensor, block_size: int | None) -> tuple:
        """Converting a tensor to a quantized format based on MXFP4 quantization. Only E4M3 is supported.

        Args:
            input (torch.Tensor): The input tensor to be quantized.
            block_sizes (dict | None): The block sizes for quantization.
        """

        def cast_fp4(x):
            sign = torch.sign(x)
            sign_bit = (2 - sign) // 2
            ord_ = torch.sum(
                (x.abs().unsqueeze(-1) - MXFP4QTensor.E2M1_bounds.to(x.device)) > 0, dim=-1
            )
            fp4_val = (sign_bit * 0b1000 + ord_).to(torch.uint8)
            return fp4_val

        def fuse_uint4_to_uint8(x):
            # If the last dimension is odd, pad with zeros
            # If this behavior is not desired, please modify the code accordingly
            left_side = x[..., 0::2]  # Even indices (0, 2, 4...)
            right_side = x[..., 1::2]  # Odd indices (1, 3, 5...)
            # Put odd indices (higher addresses) in high bits
            new_data = torch.bitwise_left_shift(right_side, 4)
            new_data[..., : left_side.shape[-1]] += left_side  # Put even indices in low bits
            return new_data

        _refuse_dtensor(input, cls.__name__)
        if block_size is None:
            block_size = 32

        original_shape = input.shape
        original_dtype = input.dtype
        input = input.view(-1, block_size)
        # get scales
        # Casting scales to float yields better match with fakequant kernel (needs further investigation)
        input_amax = input.float().abs().max(dim=-1, keepdim=True).values
        descale = input_amax / cls.E2M1_max
        min_value = torch.tensor(-127.0, device=descale.device)
        e8m0_scale = torch.ceil(torch.maximum(torch.log2(descale), min_value))

        input = (input / torch.exp2(e8m0_scale)).view(original_shape)
        input_q = cast_fp4(input)
        input_q = fuse_uint4_to_uint8(input_q)
        e8m0_scale = (e8m0_scale + 127).to(torch.uint8)
        return cls(original_shape, original_dtype, input_q), e8m0_scale

    @staticmethod
    @functools.cache
    def _e2m1_pairs(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        positive = [float(v) for v in MXFP4QTensor.E2M1_values]
        levels = positive + [-v for v in positive]  # Code 8 must decode to negative zero.
        return torch.tensor(
            [(lo, hi) for hi in levels for lo in levels], device=device, dtype=dtype
        )

    def dequantize(self, dtype: torch.dtype = None, **kwarg):
        """Decode pairs of MXFP4 values and apply the E8M0 block scales."""
        packed = self._quantized_data
        original_shape = (*packed.shape[:-1], packed.shape[-1] * 2)
        if dtype is None:
            dtype = self.metadata["dtype"]

        table_dtype = torch.promote_types(torch.get_default_dtype(), torch.float32)
        pairs = self._e2m1_pairs(packed.device, table_dtype)
        decoded = pairs.index_select(0, packed.byte().reshape(-1).int())
        blocks = decoded.view(-1, kwarg["block_sizes"][-1])
        scale = torch.exp2(kwarg["scale"].float() - 127).reshape(-1, 1)
        return blocks.mul_(scale).view(original_shape).to(dtype)
