# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Quantization kernels: conv (implicit GEMM) and gemm (tensor_quant + Triton FP4/FP8)."""

__all__ = ["apply_block_scales", "decode_iq_levels", "iq_linear"]


# Defer the optional Triton dependency until a kernel is called.
def iq_linear(inputs, packed, steps, format_name, weight_shape, bias=None):
    """Apply a native GGML matrix with first-order input, scale and bias gradients."""
    from .iq_gemm import iq_linear as project

    return project(inputs, packed, steps, format_name, weight_shape, bias)


def apply_block_scales(levels, scales, dtype):
    """Apply differentiable FP32 block scales to immutable integer levels on CUDA."""
    from .repair import apply_block_scales as apply

    return apply(levels, scales, dtype)


def decode_iq_levels(packed, format_name, shape):
    """Decode immutable GGML levels for a block-aligned logical shape on CUDA."""
    from .repair import decode_iq_levels as decode

    return decode(packed, format_name, shape)
