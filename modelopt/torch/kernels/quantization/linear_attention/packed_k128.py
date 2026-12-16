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


"""Inference-only GDN with a packed E2M1 cache and FP32 factors per 128 keys.

The first decode consumes an unrounded prefill state. Subsequent tokens read
only the code bytes, row scales and optional norm gains. Updates use FP32.
"""

from contextlib import contextmanager

import torch
import triton
import triton.language as tl

from ..common.nvfp4_quant import fp4_round_magnitude, unpack_e2m1_pairs
from .reference_k128 import _block_scale, _divide_by_scale, _grid_value

__all__ = []


@triton.jit
def _encode_blackwell(scaled, TILE: tl.constexpr):
    low, high = tl.split(tl.reshape(scaled, (TILE, 64, 2)))
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b8 p0,p1,p2,p3;
            cvt.rn.satfinite.e2m1x2.f32 p0,$5,$1;
            cvt.rn.satfinite.e2m1x2.f32 p1,$6,$2;
            cvt.rn.satfinite.e2m1x2.f32 p2,$7,$3;
            cvt.rn.satfinite.e2m1x2.f32 p3,$8,$4;
            mov.b32 $0,{p0,p1,p2,p3};
        }""",
        constraints="=r,f,f,f,f,f,f,f,f",
        args=[low, high],
        dtype=tl.uint8,
        is_pure=True,
        pack=4,
    )


@triton.jit
def _pack_blackwell(work, sigma, TILE: tl.constexpr):
    # A bare reciprocal multiply can cross an E2M1 midpoint. Use the residual
    # to correct the quotient before conversion. Avoid infinite reciprocals.
    sigma = tl.where(sigma < 1.17549435e-38, 1.0, sigma)
    inv = 1.0 / sigma
    approx = work * inv[:, None]
    scaled = tl.fma(tl.fma(-approx, sigma[:, None], work), inv[:, None], approx)
    packed = _encode_blackwell(scaled, TILE)
    # Keep each byte's contribution in its own row. Triton may group bytes
    # from different rows in one lane when packing contiguous FP32 updates.
    low, high = unpack_e2m1_pairs(packed)
    return packed, tl.sum(low * low + high * high, 1)


@triton.jit
def _pack_portable(work, sigma, TILE: tl.constexpr):
    level = fp4_round_magnitude(tl.div_rn(tl.abs(work), sigma[:, None]))
    # Exact E2M1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 map to codes 0 through 7.
    code = tl.where(level <= 2, level * 2, tl.minimum(level + 2, 7)).to(tl.uint8)
    code = code | tl.where(work < 0, 8, 0).to(tl.uint8)
    low, high = tl.split(tl.reshape(code, (TILE, 64, 2)))
    return low | (high << 4), tl.sum(level * level, 1)


@triton.jit
def _simulator_norm_squared(y, TILE: tl.constexpr):
    # GB300 Triton 3.7.1 reduces lane-local groups of four with two FMAs.
    # The last square is separately rounded before the final addition.
    even, odd = tl.split(tl.reshape(y, (TILE, 64, 2)))
    a, c = tl.split(tl.reshape(even, (TILE, 32, 2)))
    b, d = tl.split(tl.reshape(odd, (TILE, 32, 2)))
    partial = tl.inline_asm_elementwise(
        asm="""{
            .reg .f32 acc, last;
            mul.rn.f32 acc, $2, $2;
            fma.rn.f32 acc, $1, $1, acc;
            fma.rn.f32 acc, $3, $3, acc;
            mul.rn.f32 last, $4, $4;
            add.rn.f32 $0, acc, last;
        }""",
        constraints="=f,f,f,f,f",
        args=[a, b, c, d],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return tl.sum(partial, 1)


@triton.jit
def _normalize_gdn_rows(work):
    # Nonnegative FP32 bit patterns preserve order. An integer max lets the
    # warp reduce each finite row in one instruction.
    bits = tl.abs(work).to(tl.int32, bitcast=True)
    sigma = _block_scale(tl.max(bits, 1).to(tl.float32, bitcast=True))

    # Shift by a power of two to keep the reciprocal and the residual near
    # every E2M1 midpoint in range, even for subnormal scales.
    shift = tl.where(sigma < 1.0, 2.0**64, 2.0**-64)
    den = sigma * shift
    num = work * shift[:, None]
    # Share the refined reciprocal across the row. Correcting each quotient
    # separately preserves the simulator's rounding at the E2M1 thresholds.
    inv = 1.0 / den
    inv = tl.fma(tl.fma(-den, inv, 1.0), inv, inv)
    x = num * inv[:, None]
    return sigma, tl.fma(tl.fma(-den[:, None], x, num), inv[:, None], x)


@triton.jit
def _pack_simulator_blackwell(
    work, TILE: tl.constexpr, NATIVE_DIVISION: tl.constexpr, GDN_DECODE: tl.constexpr
):
    if GDN_DECODE:
        sigma, x = _normalize_gdn_rows(work)
    else:
        sigma = _block_scale(tl.max(tl.abs(work), 1))
        x = work / sigma[:, None] if NATIVE_DIVISION else _divide_by_scale(work, sigma[:, None])

    # Each FP4 midpoint has an even FP32 bit pattern. Setting the low bit
    # breaks exact ties away from zero without moving a predecessor across a
    # threshold. The simulator also maps both signs of a zero code to +0.
    adjusted = (x.to(tl.int32, bitcast=True) | 1).to(tl.float32, bitcast=True)
    pairs = _encode_blackwell(tl.where(tl.abs(x) < 0.25, 0.0, adjusted), TILE)
    low, high = unpack_e2m1_pairs(pairs)
    rounded = tl.reshape(tl.join(low, high), (TILE, 128)) * sigma[:, None]
    xx = tl.sum(work * work, 1)
    yy = _simulator_norm_squared(rounded, TILE)
    return pairs, sigma, tl.where(yy > 0, tl.sqrt(xx / tl.where(yy > 0, yy, 1.0)), 1.0)


@triton.jit
def _pack_simulator(work, sigma, TILE: tl.constexpr, NATIVE_DIVISION: tl.constexpr):
    """Match the two FP32 multiplications and midpoint rule of norm_k128_cache_qdq_."""
    a = (
        tl.abs(work) / sigma[:, None]
        if NATIVE_DIVISION
        else _divide_by_scale(tl.abs(work), sigma[:, None])
    )
    index = (
        (a >= 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a >= 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a >= 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a >= 5.0).to(tl.int32)
    )
    # Use the simulator's positive zero for negative values rounded to zero.
    codes = (index | tl.where((work < 0) & (index != 0), 8, 0)).to(tl.uint8)
    low, high = tl.split(tl.reshape(codes, (TILE, 64, 2)))
    rounded = _grid_value(index) * sigma[:, None]
    xx = tl.sum(work * work, 1)
    oo = tl.sum(rounded * rounded, 1)
    gain = tl.where(oo > 0, tl.sqrt(xx / tl.where(oo > 0, oo, 1.0)), 1.0)
    return low | (high << 4), gain


@triton.jit
def _read_rows(code_ptr, scale_ptr, gain_ptr, TILE: tl.constexpr, NATIVE_FP4: tl.constexpr):
    pair = tl.load(code_ptr)
    if NATIVE_FP4:
        low, high = unpack_e2m1_pairs(pair)
        levels = tl.reshape(tl.join(low, high), (TILE, 128))
    else:
        pair32 = pair.to(tl.int32)
        code = tl.reshape(tl.join(pair32 & 15, pair32 >> 4), (TILE, 128))
        mag = _grid_value(code & 7)
        levels = tl.where(code < 8, mag, -mag)
    state = levels * tl.load(scale_ptr)[:, None]
    if gain_ptr is not None:
        state = state * tl.load(gain_ptr)[:, None]
    return state


@triton.jit
def _write_rows(
    code_ptr,
    scale_ptr,
    gain_ptr,
    work,
    TILE: tl.constexpr,
    NATIVE_FP4: tl.constexpr,
    GLM_KDA: tl.constexpr,
    GDN_DECODE: tl.constexpr = False,
):
    if gain_ptr is not None:
        if NATIVE_FP4:
            packed, sigma, gain = _pack_simulator_blackwell(work, TILE, GLM_KDA, GDN_DECODE)
        else:
            sigma = _block_scale(tl.max(tl.abs(work), 1))
            packed, gain = _pack_simulator(work, sigma, TILE, GLM_KDA)
        tl.store(code_ptr, packed)
        tl.store(scale_ptr, sigma)
        tl.store(gain_ptr, gain)
        return
    sigma = _block_scale(tl.max(tl.abs(work), 1))
    if NATIVE_FP4:
        packed, norm2 = _pack_blackwell(work, sigma, TILE)
    else:
        packed, norm2 = _pack_portable(work, sigma, TILE)
    tl.store(code_ptr, packed)
    tau = tl.sqrt_rn(tl.div_rn(tl.sum(work * work, 1), tl.where(norm2 > 0, norm2, 1.0)))
    tl.store(scale_ptr, tau)


@triton.jit
def _transfer_selected(
    Codes,
    Scales,
    Gains,
    Slots,
    Dense,
    num_slots,
    code_stride,
    scale_stride,
    gain_stride,
    H: tl.constexpr,
    TILE: tl.constexpr,
    NATIVE_FP4: tl.constexpr,
    PACK: tl.constexpr,
    GLM_KDA: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = (pid // (H * 128 // TILE)).to(tl.int64)
    slot = tl.load(Slots + batch).to(tl.int64)
    if (slot <= 0) | (slot >= num_slots):
        return
    rows = pid % (H * 128 // TILE) * TILE + tl.arange(0, TILE)
    codes = Codes + slot * code_stride + rows[:, None] * 64 + tl.arange(0, 64)[None, :]
    scales = Scales + slot * scale_stride + rows
    gains = None if Gains is None else Gains + slot * gain_stride + rows
    offset = batch * H * 128 * 128 + rows[:, None] * 128 + tl.arange(0, 128)[None, :]
    if PACK:
        _write_rows(codes, scales, gains, tl.load(Dense + offset), TILE, NATIVE_FP4, GLM_KDA)
    else:
        tl.store(Dense + offset, _read_rows(codes, scales, gains, TILE, NATIVE_FP4))


@triton.jit
def _stage_mixed(
    Conv,
    Pages,
    Prompts,
    ConvStage,
    StateStage,
    Slots,
    Src,
    Dst,
    count,
    conv_stride,
    page_stride,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    STORE: tl.constexpr,
    GLM_KDA: tl.constexpr,
    SEPARATE_NORM: tl.constexpr,
):
    tile = tl.program_id(0)
    i = tl.program_id(1).to(tl.int64)
    slot = tl.load(Slots + i).to(tl.int64)
    if (slot <= 0) | (slot >= count):
        return
    src = tl.load(Src + i).to(tl.int64)
    dst = tl.load(Dst + i).to(tl.int64)
    # Reserve scratch slot zero for padding, as in the engine cache.
    if tile < tl.cdiv(WIDTH, 512):
        offsets = tile * 512 + tl.arange(0, 512)
        history = Conv + slot * conv_stride + offsets
        stage = ConvStage + (i + 1) * WIDTH + offsets
        if STORE:
            tl.store(history, tl.load(stage, offsets < WIDTH, 0.0), offsets < WIDTH)
        else:
            keep = (src >= 0) | (dst < 0)
            tl.store(stage, tl.load(history, (offsets < WIDTH) & keep, 0.0), offsets < WIDTH)
        return

    rows = (tile - tl.cdiv(WIDTH, 512)) * TILE + tl.arange(0, TILE)
    offsets = rows[:, None] * 128 + tl.arange(0, 128)[None, :]
    scratch = StateStage + (i + 1) * ROWS * 128 + offsets
    if STORE:
        if dst >= 0:
            tl.store(Prompts + dst * ROWS * 128 + offsets, tl.load(scratch))
            return
    else:
        if src >= 0:
            tl.store(scratch, tl.load(Prompts + src * ROWS * 128 + offsets))
            return
        if dst >= 0:
            tl.store(scratch, tl.full((TILE, 128), 0, tl.float32))
            return

    # Each page stores all FP4 bytes, then an FP32 scale and optional gain per row.
    page = Pages + slot * page_stride
    codes = page.to(tl.pointer_type(tl.uint8)) + rows[:, None] * 64 + tl.arange(0, 64)[None, :]
    scales = page + 16 * ROWS + rows
    gains = scales + ROWS if SEPARATE_NORM else None
    if STORE:
        _write_rows(codes, scales, gains, tl.load(scratch), TILE, False, GLM_KDA)
    else:
        tl.store(scratch, _read_rows(codes, scales, gains, TILE, False))


@triton.jit
def _advance(
    state,
    QKV,
    A,
    B,
    Rate,
    Bias,
    output,
    rows,
    head,
    batch,
    KH: tl.constexpr,
    H: tl.constexpr,
    MATCH_VLLM: tl.constexpr,
    KEYWISE: tl.constexpr,
    GLM_KDA: tl.constexpr,
    MATCH_MIXED: tl.constexpr = False,
):
    keys = tl.arange(0, 128)
    key_head = head // (H // KH)
    token = QKV + batch * (2 * KH + H) * 128
    q = tl.load(token + key_head * 128 + keys).to(tl.float32)
    k = tl.load(token + (KH + key_head) * 128 + keys).to(tl.float32)
    v = tl.load(token + 2 * KH * 128 + rows).to(tl.float32)
    if KEYWISE:
        # KDA applies independent decay to each key channel.
        channel = head * 128 + keys
        gate = tl.load(A + batch * H * 128 + channel).to(tl.float32) + tl.load(Bias + channel)
    else:
        gate = tl.load(A + batch * H + head).to(tl.float32) + tl.load(Bias + head)
    if MATCH_VLLM:
        # Reproduce the vLLM 0.30 packed-QKV recurrence for numerical comparisons.
        q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6) * 0.08838834764831845
        k = k / tl.sqrt(tl.sum(k * k, 0) + 1e-6)
    else:
        q = q * tl.rsqrt(tl.sum(q * q, 0) + 1e-6) * 0.08838834764831845
        k = k * tl.rsqrt(tl.sum(k * k, 0) + 1e-6)
    rate = tl.exp(tl.load(Rate + head))
    if GLM_KDA:
        # Use the bounded gate and division order from GLM-5.3-Flash.
        decay = tl.exp(-5.0 / (1.0 + tl.exp(-(rate * gate))))
    elif MATCH_VLLM or MATCH_MIXED:
        # Mixed batches use reciprocal square root above but the same gate.
        decay = tl.exp(-rate * tl.where(gate <= 20.0, tl.log(1.0 + tl.exp(gate)), gate))
    else:
        # Stable softplus, including the negative tail where 1 + exp(gate) rounds to 1.
        z = tl.exp(-tl.abs(gate))
        softplus = tl.maximum(gate, 0.0) + tl.where(z < 1e-4, z, tl.log(1.0 + z))
        decay = tl.exp(-rate * softplus)
    beta = tl.sigmoid(tl.load(B + batch * H + head).to(tl.float32))
    state = state * decay[None, :] if KEYWISE else state * decay
    residual = beta * (v - tl.sum(state * k[None, :], 1))
    work = state + residual[:, None] * k[None, :]
    tl.store(output, tl.sum(work * q[None, :], 1))
    return work


@triton.jit
def _prompt_tails(
    Pool,
    Requests,
    Sources,
    Slots,
    QKV,
    A,
    B,
    Rate,
    Bias,
    Out,
    batch_size,
    KEYWISE: tl.constexpr,
    KH: tl.constexpr,
    H: tl.constexpr,
    TILE: tl.constexpr,
    GLM_KDA: tl.constexpr,
    MATCH_MIXED: tl.constexpr,
):
    row, head, tile = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)
    batch = tl.load(Requests + row).to(tl.int64)
    if (batch < 0) | (batch >= batch_size):
        return
    source = tl.load(Sources + batch).to(tl.int64)
    if (tl.load(Slots + batch) != 0) | ((source != -1) & (source != row)):
        return
    rows = head * 128 + tile * TILE + tl.arange(0, TILE)
    ptr = Pool + (row * H * 128 + rows[:, None]) * 128 + tl.arange(0, 128)[None, :]
    state = tl.load(ptr, mask=source >= 0, other=0.0)
    output = Out + batch * H * 128 + rows
    # Prompt tails must normalize Q/K exactly like other tokens in the same page format.
    work = _advance(
        state,
        QKV,
        A,
        B,
        Rate,
        Bias,
        output,
        rows,
        head,
        batch,
        KH,
        H,
        not MATCH_MIXED,
        KEYWISE,
        GLM_KDA,
        MATCH_MIXED,
    )
    tl.store(ptr, work)


@triton.jit
def _packed_step(
    Codes,
    Scales,
    Gains,
    QKV,
    A,
    B,
    Rate,
    Bias,
    Slots,
    Out,
    Initial,
    Sources,
    num_slots,
    num_initial,
    code_stride,
    scale_stride,
    gain_stride,
    initial_stride,
    KEYWISE: tl.constexpr,
    KH: tl.constexpr,
    H: tl.constexpr,
    TILE: tl.constexpr,
    NATIVE_FP4: tl.constexpr,
    GLM_KDA: tl.constexpr,
    MATCH_MIXED: tl.constexpr,
):
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    slot = tl.load(Slots + batch).to(tl.int64)
    source = tl.full((), -1, tl.int64)
    if Sources is not None:
        source = tl.load(Sources + batch).to(tl.int64)
    rows = head * 128 + tile * TILE + tl.arange(0, TILE)
    output = Out + batch * H * 128 + rows
    if (slot <= 0) | (slot >= num_slots) | (source < -1) | (source >= num_initial):
        tl.store(output, 0.0)
        return

    keys = tl.arange(0, 128)
    code_ptr = Codes + slot * code_stride + rows[:, None] * 64 + tl.arange(0, 64)[None, :]
    gain_ptr = None
    if Gains is not None or MATCH_MIXED:
        # Two code bytes per lane give the same four-key reduction groups as
        # vLLM's FP32 state. A wider vector load can change even the first output.
        code_ptr = tl.multiple_of(code_ptr, (1, 2))
    if Gains is not None:
        gain_ptr = Gains + slot * gain_stride + rows
    scale_ptr = Scales + slot * scale_stride + rows
    if source >= 0:
        state = tl.load(Initial + source * initial_stride + rows[:, None] * 128 + keys[None, :])
    else:
        state = _read_rows(code_ptr, scale_ptr, gain_ptr, TILE, NATIVE_FP4)

    work = _advance(
        state,
        QKV,
        A,
        B,
        Rate,
        Bias,
        output,
        rows,
        head,
        batch,
        KH,
        H,
        Gains is not None,
        KEYWISE,
        GLM_KDA,
        MATCH_MIXED,
    )
    _write_rows(
        code_ptr, scale_ptr, gain_ptr, work, TILE, NATIVE_FP4, GLM_KDA, GDN_DECODE=not KEYWISE
    )


class _PackedK128Cache:
    """Bind caller-owned [slots,H,128,64] bytes and [slots,H,128] FP32 row scales.

    Only the slot stride may include padding. Slot zero is reserved. The caller
    must supply distinct active slots per call, as in vLLM's decode scheduler.
    Supply a separate FP32 ``norm_gains`` view with the same shape as scales
    to reproduce the vLLM 0.30 K128 simulator's arithmetic and midpoint rule.
    """

    @staticmethod
    def page_shape(heads, *, separate_norm):
        """Return the storage shape in FP32 words for one recurrent page."""
        # 128 nibbles take 16 words, followed by a scale and optional norm gain.
        return (heads, 128, 18 if separate_norm else 17)

    @classmethod
    def _check_pages(cls, pages, *, separate_norm):
        if (
            pages.ndim != 4
            or pages.dtype != torch.float32
            or pages.shape[0] < 2
            or pages.shape[1] < 1
            or pages.shape[1:] != cls.page_shape(pages.shape[1], separate_norm=separate_norm)
            or not pages[0].is_contiguous()
            or pages.stride(0) < pages[0].numel()
        ):
            raise ValueError("Invalid packed K128 recurrent page layout")

    @classmethod
    def from_pages(cls, pages, key_heads, *, separate_norm, glm_kda=False):
        """Alias a paged allocation, keeping each slot's code, scale and gain planes separate.

        The allocator may pad slots or place convolution state before the recurrent
        data. Bind again when the profiling allocation is replaced by live pages.
        """
        cls._check_pages(pages, separate_norm=separate_norm)
        slots, heads, values, _ = pages.shape
        rows = heads * values
        # A reshape that copies would silently detach writes from the serving cache.
        flat = pages.view(slots, -1)
        codes = flat[:, : 16 * rows].view(torch.uint8).view(slots, heads, values, 64)
        scales = flat[:, 16 * rows : 17 * rows].view(slots, heads, values)
        gains = flat[:, 17 * rows :].view_as(scales) if separate_norm else None
        cache = cls(codes, scales, key_heads, norm_gains=gains, glm_kda=glm_kda)
        if not separate_norm:
            # Paged single-scale decode must use the same recurrence and codec as
            # vLLM's mixed batches. The FP32 page provides two-byte code alignment.
            cache._match_mixed = True
            cache._native_fp4 = False
        return cache

    def __init__(self, codes, scales, key_heads, *, norm_gains=None, glm_kda=False):
        slots, heads, values, pairs = codes.shape
        if (
            (values, pairs) != (128, 64)
            or slots < 2
            or key_heads < 1
            or heads < 1
            or heads % key_heads
            or codes.dtype != torch.uint8
            or scales.shape != (slots, heads, values)
            or scales.dtype != torch.float32
            or scales.device != codes.device
            or any(not x[0].is_contiguous() or x.stride(0) < x[0].numel() for x in (codes, scales))
        ):
            raise ValueError("Invalid E2M1 K128 cache layout or head grouping")
        if norm_gains is not None:
            if (
                norm_gains.shape != scales.shape
                or norm_gains.device != codes.device
                or norm_gains.dtype != torch.float32
                or not norm_gains[0].is_contiguous()
                or norm_gains.stride(0) < heads * values
                or norm_gains.data_ptr() == scales.data_ptr()
            ):
                raise ValueError("Expected independent FP32 row gains matching the scale shape")
            if codes.data_ptr() % 2 or codes.stride(0) % 2:
                raise ValueError("The simulator requires two-byte alignment for every code slot")
        self.codes, self.scales, self.key_heads = codes, scales, key_heads
        if glm_kda and (norm_gains is None or heads != key_heads):
            raise ValueError("GLM packed KDA requires per-key gates and separate norm gains")
        self.glm_kda = glm_kda
        self.norm_gains = norm_gains
        self._match_mixed = False
        self._native_fp4 = (
            norm_gains is None
            and codes.is_cuda
            and torch.version.cuda is not None
            and torch.cuda.get_device_capability(codes.device)[0] >= 10
        )

        # The FP32 reduction order depends on the compiler and architecture.
        # Keep the reference write on unverified combinations and in transfers.
        self._native_norm_step = (
            norm_gains is not None
            and codes.is_cuda
            and torch.version.cuda is not None
            and triton.__version__ == "3.7.1"
            and torch.cuda.get_device_capability(codes.device) == (10, 3)
        )

    @classmethod
    @contextmanager
    def stage_mixed(
        cls,
        pages,
        slots,
        conv,
        prompts,
        conv_stage,
        state_stage,
        sources,
        destinations,
        *,
        separate_norm=True,
        glm_kda=False,
    ):
        """Gather native FP32 scratch and scatter it after a successful mixed forward.

        Gather every retiring prompt before a new request can write to the same row.
        The scheduler supplies distinct valid slots and validated prompt row indices.
        """
        cls._check_pages(pages, separate_norm=separate_norm)
        if glm_kda and not separate_norm:
            raise ValueError("GLM packed KDA requires separate norm gains")
        count, heads = pages.shape[:2]
        n = slots.numel()
        if any(
            t.device != pages.device
            or not t.is_contiguous()
            or t.dtype != torch.int32
            or t.shape != (n,)
            for t in (slots, sources, destinations)
        ):
            raise ValueError("Expected one contiguous int32 index per request")
        if (
            len(conv) != count
            or not conv[0].is_contiguous()
            or conv.stride(0) < conv[0].numel()
            or conv_stage.shape[1:] != conv.shape[1:]
            or len(conv_stage) <= n
            or state_stage.shape[1:] != (heads, 128, 128)
            or len(state_stage) <= n
            or prompts.shape[1:] != (heads, 128, 128)
            or any(
                t.device != pages.device or t.dtype != torch.float32
                for t in (conv, prompts, conv_stage, state_stage)
            )
            or any(not t.is_contiguous() for t in (prompts, conv_stage, state_stage))
        ):
            raise ValueError("Expected FP32 convolution, prompt and mixed-batch buffers")
        if not n:
            yield
            return
        width, rows, tile = conv[0].numel(), heads * 128, 16
        grid = (triton.cdiv(width, 512) + rows // tile, n)

        def transfer(store):
            _stage_mixed[grid](
                conv,
                pages,
                prompts,
                conv_stage,
                state_stage,
                slots,
                sources,
                destinations,
                count,
                conv.stride(0),
                pages.stride(0),
                width,
                rows,
                tile,
                store,
                glm_kda,
                separate_norm,
            )

        transfer(False)
        yield
        transfer(True)

    @torch.no_grad()
    def unpack_into(self, slots, out):
        """Restore selected slots into compact FP32 state for a mixed prefill/decode batch.

        Row ``i`` receives slot ``slots[i]``. Nonpositive and out-of-range slots leave the
        corresponding row untouched so the caller can preserve unrounded prefill rows.
        Use a separate output buffer before reusing a packed page as FP32 storage.
        """
        self._transfer(slots, out, pack=False)

    @torch.no_grad()
    def pack_from(self, slots, state):
        """Quantize FP32 updates from a mixed batch into distinct active cache slots.

        Row ``i`` replaces slot ``slots[i]``. Pass zero for prompt rows to retain FP32
        state until their first decode. Nonpositive and out-of-range slots are skipped.
        """
        self._transfer(slots, state, pack=True)

    def _transfer(self, slots, state, *, pack):
        batch = slots.numel()
        count, heads = self.codes.shape[:2]
        if (
            slots.shape != (batch,)
            or slots.dtype not in (torch.int32, torch.int64)
            or state.shape != (batch, heads, 128, 128)
            or state.dtype != torch.float32
            or any(x.device != self.codes.device or not x.is_contiguous() for x in (slots, state))
        ):
            raise ValueError("Expected contiguous slot IDs and FP32 state rows on the cache device")
        if not batch:
            return
        buffers = (self.codes, self.scales, self.norm_gains, slots)
        storage = state.untyped_storage().data_ptr()
        if any(x is not None and x.untyped_storage().data_ptr() == storage for x in buffers):
            raise ValueError("FP32 state must use separate storage from the cache and slot IDs")
        tile = 16
        _transfer_selected[(batch * heads * 128 // tile,)](
            self.codes,
            self.scales,
            self.norm_gains,
            slots,
            state,
            count,
            self.codes.stride(0),
            self.scales.stride(0),
            self.norm_gains.stride(0) if self.norm_gains is not None else 0,
            heads,
            tile,
            self._native_fp4,
            pack,
            self.glm_kda,
        )

    @torch.no_grad()
    def step(
        self, qkv, a, b, rate, bias, slots, out, *, initial=None, sources=None, prompt_requests=None
    ):
        """Update one token per active slot, producing [batch,H,128] outputs.

        GDN uses a scalar gate per head with a [batch,H] input and [H] bias.
        KDA uses [batch,H,128] gates with [H,128] bias, equal key and
        value head counts and separate norm gains. GLM KDA uses a bounded
        gate and the serving kernel's native division before FP4 rounding.

        Optional FP32 initial states [N,H,128,128] live only through handoff.
        sources[i] selects the prefill row for a new request or -1 to continue
        from packed state. Padding and invalid indices produce zero output and
        leave the cache unchanged. Inputs, outputs and cache must not overlap.

        For one-token prompt chunks, pass one batch index per FP32 pool row
        in ``prompt_requests`` (-1 for unused rows). These indices must be
        distinct, with slot zero and source -1 (fresh) or the same pool row
        (continuation). The updated prompt stays in ``initial`` at full precision.
        """
        batch = slots.numel()
        count, heads = self.codes.shape[:2]
        keywise = a.ndim == 3
        if (
            slots.shape != (batch,)
            or slots.dtype not in (torch.int32, torch.int64)
            or qkv.shape != (batch, (2 * self.key_heads + heads) * 128)
            or (self.glm_kda and not keywise)
            or (keywise and (self.key_heads != heads or self.norm_gains is None))
            or a.shape != ((batch, heads, 128) if keywise else (batch, heads))
            or b.shape != (batch, heads)
            or rate.shape != (heads,)
            or bias.shape != a.shape[1:]
            or out.shape != (batch, heads, 128)
            or out.dtype not in (torch.bfloat16, torch.float32)
            or any(x.dtype != torch.bfloat16 for x in (qkv, a, b))
            or any(x.dtype != torch.float32 for x in (rate, bias))
            or any(
                x.device != self.codes.device or not x.is_contiguous()
                for x in (qkv, a, b, rate, bias, slots, out)
            )
        ):
            raise ValueError("Invalid linear attention decode inputs for packed K128")
        if (initial is None) != (sources is None) or (
            initial is not None
            and (
                initial.ndim != 4
                or initial.shape[1:] != (heads, 128, 128)
                or initial.dtype != torch.float32
                or initial.device != self.codes.device
                or not initial.is_contiguous()
                or sources.shape != slots.shape
                or sources.dtype not in (torch.int32, torch.int64)
                or sources.device != slots.device
                or not sources.is_contiguous()
            )
        ):
            raise ValueError("Expected FP32 prefill states and one integer source per request")
        if prompt_requests is not None and (
            initial is None
            or prompt_requests.shape != (len(initial),)
            or prompt_requests.dtype not in (torch.int32, torch.int64)
            or prompt_requests.device != slots.device
            or not prompt_requests.is_contiguous()
        ):
            raise ValueError("Expected one integer request index per FP32 prompt row")
        if not batch:
            return
        # Preserve vLLM's reduction order. A different normalized key can
        # push the recurrent state across an E2M1 quantization boundary.
        if self.glm_kda:
            tile, warps = 8, 1
        elif keywise or self._match_mixed:
            tile, warps = 16, 4
        else:
            tile, warps = (4 if self._native_norm_step else 16), 1
        _packed_step[(128 // tile, heads, batch)](
            self.codes,
            self.scales,
            self.norm_gains,
            qkv,
            a,
            b,
            rate,
            bias,
            slots,
            out,
            initial if initial is not None else self.scales,
            sources,
            count,
            0 if initial is None else len(initial),
            self.codes.stride(0),
            self.scales.stride(0),
            self.norm_gains.stride(0) if self.norm_gains is not None else 0,
            heads * 128 * 128,
            keywise,
            self.key_heads,
            heads,
            tile,
            self._native_fp4 or self._native_norm_step,
            self.glm_kda,
            self._match_mixed,
            num_warps=warps,
        )
        if prompt_requests is not None and len(initial):
            # A new prompt may reuse a row just consumed by a first decode.
            # Launch separately so every head has finished reading the old row.
            _prompt_tails[(len(initial), heads, 128 // tile)](
                initial,
                prompt_requests,
                sources,
                slots,
                qkv,
                a,
                b,
                rate,
                bias,
                out,
                batch,
                keywise,
                self.key_heads,
                heads,
                tile,
                self.glm_kda,
                self._match_mixed,
                num_warps=warps,
            )
