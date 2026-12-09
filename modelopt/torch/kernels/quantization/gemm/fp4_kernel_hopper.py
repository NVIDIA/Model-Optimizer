#!/usr/bin/env python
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

"""NVFP4 Fake Quantization Triton kernels requiring compute capability >= 8.9 (Hopper+).

These kernels use tl.float8e4nv which requires native FP8 hardware support.
"""

import torch
import triton
import triton.language as tl

from ..common.nvfp4_quant import fp8_quantize_scale, nvfp4_fp8_upcast_qdq, nvfp4_scalar_quant
from .fp4_kernel import _torch_dtype_to_tl

__all__ = ["fp4_fake_quant_block"]


@triton.jit
def fp4_fake_quant_kernel(
    x_ptr,
    y_ptr,
    M,
    N,
    global_scale_ptr,
    ROWS_PER_SCALE,
    stride_xm,
    stride_xn,
    stride_ym,
    stride_yn,
    block_scales_ptr,
    rounding_bits_ptr,
    valid_rows_ptr,
    row_scale_multiplier_ptr,
    token_scales_ptr,
    BLOCK_SIZE: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    NUM_FP4_BLOCKS: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    FP8_UPCAST: tl.constexpr,
    PER_TOKEN: tl.constexpr,
    HAS_REPLAY: tl.constexpr,
    HAS_ROW_SCALE_MULTIPLIER: tl.constexpr,
):
    """Applies FP4 fake quantization to one ``(TILE_M, TILE_N)`` tile.

    Each run of ``ROWS_PER_SCALE`` rows uses its own global scale: all ``M`` rows share one for a
    single tensor, and each slice of a stacked tensor (e.g. one expert) has its own.
    """
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    # Plain masked pointers, not tl.make_block_ptr: Triton 3.9 removed block pointers.
    # int64 row offsets keep addresses valid past 2**31 elements (e.g. stacked expert weights).
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_n[None, :] * stride_xn
    y_ptrs = y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :] * stride_yn

    if not PER_TOKEN:
        rows = tl.minimum(offs_m, M - 1)  # padding rows reuse the last one
        global_scale = tl.load(global_scale_ptr + rows // ROWS_PER_SCALE).to(tl.float32)
        global_scale = tl.reshape(global_scale, (TILE_M, 1, 1))
        global_scale_valid = (global_scale > 0.0) & (global_scale < float("inf"))  # False for NaN
        global_scale_safe = tl.where(global_scale_valid, global_scale, 1.0)

    tile = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

    tile_reshaped = tl.reshape(tile, (TILE_M, NUM_FP4_BLOCKS, BLOCK_SIZE))
    block_max = tl.max(tl.abs(tile_reshaped), axis=2, keep_dims=True)
    if FP8_UPCAST:
        x_quant = nvfp4_fp8_upcast_qdq(tile_reshaped, block_max, global_scale_safe)
    else:
        if PER_TOKEN:
            # One tile spans a row. Match the operation order of row-scaled NVFP4
            # when the BF16 inputs land on an E4M3 rounding boundary.
            row_amax = tl.max(block_max, axis=1, keep_dims=True)
            max_float: tl.constexpr = 3.4028234663852886e38
            encode = tl.minimum(
                tl.math.div_rn(tl.full((), 2688.0, tl.float32), row_amax), max_float
            )
            encode = tl.where(encode == 0.0, 1.0, encode)
            decode = tl.math.div_rn(tl.full((), 1.0, tl.float32), encode)
            block_scale = tl.minimum(block_max * (encode * 0.1666666716337204), 448.0)
            block_max_quant = block_scale.to(tl.float8e4nv).to(tl.float32) * decode
        else:
            block_max_quant = fp8_quantize_scale(block_max, global_scale_safe)
            # Like the CUDA extension, a zero, inf or NaN global amax uses a unit block scale.
            block_max_quant = tl.where(global_scale_valid, block_max_quant, 1.0)

        if HAS_REPLAY:
            valid = tl.load(valid_rows_ptr + offs_m, offs_m < M, other=False).to(tl.int1)
            blocks = pid_n * NUM_FP4_BLOCKS + tl.arange(0, NUM_FP4_BLOCKS)
            block_offsets = offs_m[:, None].to(tl.int64) * (N // BLOCK_SIZE) + blocks[None, :]
            recorded = tl.load(
                block_scales_ptr + block_offsets,
                valid[:, None] & (blocks[None, :] < N // BLOCK_SIZE),
                other=0,
            )
            if PER_TOKEN:
                replay_scale = tl.load(token_scales_ptr + offs_m, valid, other=0.0)[:, None, None]
            else:
                replay_scale = global_scale_safe
            if HAS_ROW_SCALE_MULTIPLIER:
                multiplier = tl.load(row_scale_multiplier_ptr + offs_m, valid, other=1.0).to(
                    tl.float32
                )
                replay_scale = replay_scale * multiplier[:, None, None]
            scales = recorded.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            block_max_quant = tl.where(
                valid[:, None, None], scales[:, :, None] * replay_scale, block_max_quant
            )

            bit_offsets = offs_m[:, None].to(tl.int64) * (N // 8) + offs_n[None, :] // 8
            packed = tl.load(
                rounding_bits_ptr + bit_offsets, valid[:, None] & (offs_n[None, :] < N), other=0
            ).to(tl.int32)
            bits = tl.reshape(
                (packed >> (offs_n[None, :] % 8)) & 1, (TILE_M, NUM_FP4_BLOCKS, BLOCK_SIZE)
            )
            x_quant = nvfp4_scalar_quant(
                tile_reshaped, block_max_quant, BLOCK_SIZE, bits, valid[:, None, None]
            )
        else:
            # Only a zero block scale zeroes the block; small nonzero scales quantize normally.
            x_quant = nvfp4_scalar_quant(tile_reshaped, block_max_quant, BLOCK_SIZE)
        if PER_TOKEN:
            x_quant = tl.where(x_quant == 0.0, 0.0, x_quant)
    tile_quant = tl.reshape(x_quant, (TILE_M, TILE_N))

    tl.store(y_ptrs, tile_quant.to(OUT_DTYPE), mask=mask)


def fp4_fake_quant_block(
    x: torch.Tensor,
    global_amax: torch.Tensor | None,
    block_size: int = 16,
    tile_rows: int = 16,
    tile_cols: int = 64,
    num_warps: int | None = None,
    num_stages: int | None = None,
    fp8_upcast: bool = False,
    *,
    block_scales: torch.Tensor | None = None,
    rounding_bits: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
    row_scale_multiplier: torch.Tensor | None = None,
    token_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP4 fake quantization implementation using 2D tiling.

    Args:
        x (torch.Tensor): Input tensor of shape ``(M, N)`` or higher.
        global_amax (torch.Tensor | None): Global maximum value for scaling: one value, or one per index
            of ``x``'s first dimension (e.g. per expert of a stacked ``(E, N, K)`` weight), which
            quantizes each slice exactly as a separate call with its own amax would. Use ``None``
            to compute a global scale independently for each row.
        block_size (int): Number of elements per FP4 block.
        tile_rows (int, optional): Row tile size. Defaults to 16.
        tile_cols (int, optional): Column tile size. Defaults to 64. Rounded up to
            the nearest multiple of ``block_size`` internally.
        num_warps (int | None, optional): Override for Triton warps. Autotuned when ``None``.
        num_stages (int | None, optional): Override for pipeline stages. Autotuned when ``None``.
        fp8_upcast (bool, optional): Use the FP8 tensor scale ``global_amax / 448`` as the global
            scale and round the dequantized values to E4M3, as engines that upcast NVFP4 to FP8 do.
        block_scales: Recorded E4M3 bytes, one per 16-value block.
        rounding_bits: Packed E2M1 low bits in input column order.
        valid_rows: Boolean mask identifying rows with replay metadata.
        row_scale_multiplier: Optional decode-scale multiplier per guided row.
        token_scales: Recorded FP32 decode scales for per-token replay.

    Returns:
        torch.Tensor: Fake-quantized tensor matching the input shape and dtype.
    """
    x_shape = x.shape
    x_dtype = x.dtype
    per_token = global_amax is None
    has_replay = any(
        t is not None
        for t in (block_scales, rounding_bits, valid_rows, row_scale_multiplier, token_scales)
    )
    if per_token or has_replay:
        if fp8_upcast:
            raise ValueError("Per-token quantization and activation replay require plain NVFP4.")
        if block_size != 16 or x.ndim == 0 or x_shape[-1] == 0 or x_shape[-1] % 16:
            raise ValueError(
                "NVFP4 activation quantization requires a positive width divisible by 16."
            )
    if has_replay:
        if block_scales is None or rounding_bits is None or valid_rows is None:
            raise ValueError("Replay requires block_scales, rounding_bits, and valid_rows.")
        if per_token != (token_scales is not None):
            raise ValueError("Replay requires either token_scales or a single global_amax.")
        if global_amax is not None and (
            global_amax.numel() != 1 or not global_amax.is_floating_point()
        ):
            raise ValueError("NVFP4 replay requires a single floating-point global_amax.")

        rows_shape = x_shape[:-1]
        width = x_shape[-1]
        if token_scales is not None and (
            token_scales.dtype != torch.float32 or token_scales.shape != rows_shape
        ):
            raise ValueError("token_scales must contain one FP32 decode scale per input row.")
        if block_scales.dtype != torch.uint8 or block_scales.shape != (*rows_shape, width // 16):
            raise ValueError("block_scales must contain one uint8 E4M3 byte per 16 input values.")
        if rounding_bits.dtype != torch.uint8 or rounding_bits.shape != (*rows_shape, width // 8):
            raise ValueError("rounding_bits must contain one uint8 byte per 8 input values.")
        if valid_rows.dtype != torch.bool or valid_rows.shape != rows_shape:
            raise ValueError("valid_rows must contain one boolean per input row.")
        if row_scale_multiplier is not None and (
            not row_scale_multiplier.is_floating_point() or row_scale_multiplier.shape != rows_shape
        ):
            raise ValueError("row_scale_multiplier must contain one float per input row.")
        if any(
            t is not None and t.device != x.device
            for t in (
                global_amax,
                block_scales,
                rounding_bits,
                valid_rows,
                row_scale_multiplier,
                token_scales,
            )
        ):
            raise ValueError("NVFP4 replay inputs must be on the same device.")

    x = x.reshape(-1, x_shape[-1]).contiguous()

    M, N = x.shape
    if M == 0:
        return torch.empty_like(x).view(x_shape)
    y = torch.empty_like(x)

    stride_xm, stride_xn = x.stride()
    stride_ym, stride_yn = y.stride()

    global_scale = None
    rows_per_scale = 1
    if global_amax is None:
        tile_rows = 1
        tile_cols = triton.next_power_of_2(N)
    else:
        global_scale = (global_amax.float() / (448.0 if fp8_upcast else 6.0 * 448.0)).to(x.device)
        global_scale = global_scale.reshape(-1)
        if global_scale.numel() == 1:
            rows_per_scale = M
        elif len(x_shape) > 1 and global_scale.numel() == x_shape[0]:
            rows_per_scale = M // x_shape[0]
        else:
            raise ValueError(
                f"global_amax must hold 1 value or one per index of dim 0 ({x_shape[0]}), "
                f"got {global_scale.numel()}."
            )

    tile_cols = max(tile_cols, block_size)
    tile_cols_aligned = ((tile_cols + block_size - 1) // block_size) * block_size
    num_fp4_blocks = tile_cols_aligned // block_size

    grid = lambda *_: (triton.cdiv(M, tile_rows), triton.cdiv(N, tile_cols_aligned))

    launch_kwargs = {
        "BLOCK_SIZE": block_size,
        "TILE_M": tile_rows,
        "TILE_N": tile_cols_aligned,
        "NUM_FP4_BLOCKS": num_fp4_blocks,
        "OUT_DTYPE": _torch_dtype_to_tl(x_dtype),
        "FP8_UPCAST": fp8_upcast,
        "PER_TOKEN": per_token,
        "HAS_REPLAY": has_replay,
        "HAS_ROW_SCALE_MULTIPLIER": row_scale_multiplier is not None,
    }
    if num_warps is not None:
        launch_kwargs["num_warps"] = num_warps
    if num_stages is not None:
        launch_kwargs["num_stages"] = num_stages
    with torch.cuda.device(x.device):
        fp4_fake_quant_kernel[grid](
            x,
            y,
            M,
            N,
            global_scale,
            rows_per_scale,
            stride_xm,
            stride_xn,
            stride_ym,
            stride_yn,
            block_scales.contiguous() if block_scales is not None else None,
            rounding_bits.contiguous() if rounding_bits is not None else None,
            valid_rows.contiguous() if valid_rows is not None else None,
            row_scale_multiplier.contiguous() if row_scale_multiplier is not None else None,
            token_scales.contiguous() if token_scales is not None else None,
            **launch_kwargs,
        )

    y = y.view(*x_shape)
    return y
