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

"""Shared operations for block-scaled weight matrices."""

from collections.abc import Callable

import torch
from torch.nn import functional as F

__all__ = ["apply_block_scales"]


def apply_block_scales(
    weight: torch.Tensor,
    scales: torch.Tensor,
    block_shape: tuple[int, int],
    *,
    combine: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.mul,
) -> torch.Tensor:
    """Apply one scale per block, including partial trailing blocks.

    Callers choose the input dtypes to preserve their original rounding. For
    exponent-encoded scales, pass ``torch.ldexp`` instead of multiplication.
    Broadcasting within blocks avoids materializing a full-size scale matrix.
    """
    rows, cols = weight.shape
    block_rows, block_cols = block_shape
    if block_rows <= 0 or block_cols <= 0:
        raise ValueError(f"Block dimensions must be positive, got {block_shape}")
    grid_rows = (rows + block_rows - 1) // block_rows
    grid_cols = (cols + block_cols - 1) // block_cols
    if scales.ndim != 2 or scales.shape[0] < grid_rows or scales.shape[1] < grid_cols:
        raise ValueError(
            f"Expected a scale grid covering {(grid_rows, grid_cols)}, got {tuple(scales.shape)}"
        )

    padded_rows, padded_cols = grid_rows * block_rows, grid_cols * block_cols
    has_padding = (rows, cols) != (padded_rows, padded_cols)
    if has_padding:
        weight = F.pad(weight, (0, padded_cols - cols, 0, padded_rows - rows))
    blocks = weight.reshape(grid_rows, block_rows, grid_cols, block_cols)
    scales = scales[:grid_rows, :grid_cols][:, None, :, None]
    result = combine(blocks, scales).reshape(padded_rows, padded_cols)
    if has_padding:
        # Don't keep the larger padded storage alive when only rows were cropped.
        return result[:rows, :cols].clone(memory_format=torch.contiguous_format)
    return result
