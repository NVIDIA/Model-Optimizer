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

"""GDN and KDA decode windows with per-token FP4 state quantization.

Adapted from NVIDIA's qwen38-27b-state-qat, commit e91a87685c7470aade3e9aac44ffc318f567d940.
"""

import torch
import triton
import triton.language as tl

from .state_fp4 import _rounding_seeds, _state_qdq

__all__ = ["decode_window"]


@triton.jit
def _write_state(working, Seeds, t, offsets, ROUNDING: tl.constexpr):
    if ROUNDING == "teacher":
        return working
    else:
        return _state_qdq(working, Seeds + t, offsets, ROUNDING == "zbsr")


@triton.jit
def _window_fwd(
    Q, Kk, V, G, B, H0, Out, CK, Lengths, Seeds, scale, T, NCH,
    HEADS: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr, CHUNK: tl.constexpr,
    PER_KEY: tl.constexpr, ROUNDING: tl.constexpr,
):  # fmt: skip
    # G has one value per token and head for GDN, or one per key channel for KDA.
    # CK: [N, NCH, HEADS, DK, DV], the state read by the first token of every CHUNK tokens (backward
    # recomputes the others).
    tile = tl.program_id(0) % (DV // BV)
    seq_head = tl.program_id(0) // (DV // BV)
    seq = seq_head // HEADS
    head = seq_head % HEADS
    ks = tl.arange(0, DK)
    vs = tile * BV + tl.arange(0, BV)
    cell = ks[:, None] * DV + vs[None, :]
    state = tl.load(H0 + (seq * HEADS + head) * DK * DV + cell)
    length = tl.minimum(T, tl.maximum(0, tl.load(Lengths + seq)))
    for t in range(length):
        if t % CHUNK == 0:
            slot = (seq * NCH + t // CHUNK) * HEADS + head
            tl.store(CK + slot.to(tl.int64) * DK * DV + cell, state)
        row = (seq * T + t) * HEADS + head
        working = _step(Kk, V, G, B, row, state, ks, vs, DK, DV, PER_KEY)
        q = tl.load(Q + row * DK + ks)
        tl.store(Out + row * DV + vs, tl.sum(working * (q * scale)[:, None], axis=0))
        state = _write_state(working, Seeds, t, (seq * HEADS + head) * DK * DV + cell, ROUNDING)


@triton.jit
def _decay(G, row, ks, DK: tl.constexpr, PER_KEY: tl.constexpr):
    if PER_KEY:
        return tl.exp(tl.load(G + row * DK + ks))[:, None]
    else:
        return tl.exp(tl.load(G + row))


@triton.jit
def _step(
    Kk, V, G, B, row, state, ks, vs, DK: tl.constexpr, DV: tl.constexpr, PER_KEY: tl.constexpr
):
    """The working state after one token (before its QDQ)."""
    k = tl.load(Kk + row * DK + ks)
    decayed = state * _decay(G, row, ks, DK, PER_KEY)
    update = tl.load(B + row) * (tl.load(V + row * DV + vs) - tl.sum(decayed * k[:, None], axis=0))
    return decayed + k[:, None] * update[None, :]


@triton.jit
def _window_bwd(
    Q, Kk, V, G, B, Qr, Kr, Vr, Gr, Br, CK, SCR, DO, DQ, DKk, DVv, DG, DB, DH0, Lengths, Seeds,
    scale, T, N, NCH, scratch_stride,
    HEADS: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr, CHUNK: tl.constexpr,
    PER_KEY: tl.constexpr, ROUNDING: tl.constexpr,
):  # fmt: skip
    # Q..B are the differentiated values, Qr..Br the values the forward read. Each chunk's read states are
    # recomputed from its checkpoint into this program's SCR slab [min(T, CHUNK), DK, BV], then walked in reverse.
    # DQ, DKk, DG and DB prepend a tile dimension to their corresponding inputs.
    tile = tl.program_id(0) % (DV // BV)
    seq_head = tl.program_id(0) // (DV // BV)
    seq = seq_head // HEADS
    head = seq_head % HEADS
    ks = tl.arange(0, DK)
    vs = tile * BV + tl.arange(0, BV)
    cell = ks[:, None] * DV + vs[None, :]
    slab = SCR + tl.program_id(0).to(tl.int64) * scratch_stride
    local = ks[:, None] * BV + tl.arange(0, BV)[None, :]
    part = tile * N * T * HEADS
    dh = tl.zeros((DK, BV), dtype=tl.float32)
    length = tl.minimum(T, tl.maximum(0, tl.load(Lengths + seq)))
    chunks = tl.cdiv(length, CHUNK)
    for c in range(chunks):
        start = (chunks - 1 - c) * CHUNK
        stop = tl.minimum(start + CHUNK, length)
        slot = (seq * NCH + start // CHUNK) * HEADS + head
        state = tl.load(CK + slot.to(tl.int64) * DK * DV + cell)
        for t in range(start, stop):
            tl.store(slab + (t - start) * DK * BV + local, state)
            row = (seq * T + t) * HEADS + head
            working = _step(Kr, Vr, Gr, Br, row, state, ks, vs, DK, DV, PER_KEY)
            state = _write_state(working, Seeds, t, (seq * HEADS + head) * DK * DV + cell, ROUNDING)
        for i in range(stop - start):
            t = stop - 1 - i
            row = (seq * T + t) * HEADS + head
            q = tl.load(Q + row * DK + ks) * scale
            k = tl.load(Kk + row * DK + ks)
            v = tl.load(V + row * DV + vs)
            do = tl.load(DO + row * DV + vs)
            beta = tl.load(B + row)
            decay = _decay(G, row, ks, DK, PER_KEY)
            decayed = tl.load(slab + (t - start) * DK * BV + local) * decay
            residual = v - tl.sum(decayed * k[:, None], axis=0)
            update = beta * residual
            working = decayed + k[:, None] * update[None, :]
            # The QDQ is the identity in backward: dh is the gradient of this token's working state.
            dw = dh + q[:, None] * do[None, :]
            d_update = tl.sum(dw * k[:, None], axis=0)
            d_residual = beta * d_update
            d_decayed = dw - k[:, None] * d_residual[None, :]
            tl.store(DQ + (part + row) * DK + ks, scale * tl.sum(working * do[None, :], axis=1))
            tl.store(
                DKk + (part + row) * DK + ks,
                tl.sum(dw * update[None, :], axis=1)
                - tl.sum(decayed * d_residual[None, :], axis=1),
            )
            tl.store(DVv + row * DV + vs, d_residual)
            tl.store(DB + part + row, tl.sum(d_update * residual, axis=0))
            d_gate = tl.sum(d_decayed * decayed, axis=1)
            if PER_KEY:
                tl.store(DG + (part + row) * DK + ks, d_gate)
            else:
                tl.store(DG + part + row, tl.sum(d_gate, axis=0))
            dh = d_decayed * decay
    tl.store(DH0 + (seq * HEADS + head) * DK * DV + cell, dh)


_BV = 32
_CHUNK = 64


@torch.library.custom_op("modelopt::fp4_window_forward", mutates_args=())
def _forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    lengths: torch.Tensor,
    seeds: torch.Tensor,
    rounding: str,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, t, heads, dk = q.shape
    dv = v.shape[-1]
    out = torch.zeros_like(v)
    chunks = triton.cdiv(max(t, 1), _CHUNK)
    checkpoints = q.new_empty(n, chunks, heads, dk, dv)
    # Flatten the grid so batches with more than 65,535 sequence/head pairs fit.
    with torch.cuda.device(q.device):
        _window_fwd[(n * heads * (dv // _BV),)](
            q,
            k,
            v,
            g,
            beta,
            state,
            out,
            checkpoints,
            lengths,
            seeds,
            scale,
            t,
            chunks,
            HEADS=heads,
            DK=dk,
            DV=dv,
            BV=_BV,
            CHUNK=_CHUNK,
            PER_KEY=g.ndim == 4,
            ROUNDING=rounding,
            num_warps=4,
        )
    return out.to(torch.bfloat16).float(), checkpoints


@_forward.register_fake
def _forward_fake(q, k, v, g, beta, state, lengths, seeds, rounding, scale):
    n, t, heads, dk = q.shape
    return (
        v.new_empty(v.shape),
        q.new_empty(n, (max(t, 1) + _CHUNK - 1) // _CHUNK, heads, dk, v.shape[-1]),
    )


@torch.library.custom_op("modelopt::fp4_window_backward", mutates_args=())
def _backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    qr: torch.Tensor,
    kr: torch.Tensor,
    vr: torch.Tensor,
    gr: torch.Tensor,
    br: torch.Tensor,
    checkpoints: torch.Tensor,
    lengths: torch.Tensor,
    seeds: torch.Tensor,
    grad_out: torch.Tensor,
    rounding: str,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n, t, heads, dk = q.shape
    dv = v.shape[-1]
    tiles = dv // _BV
    programs = n * heads * tiles
    scratch = q.new_empty(programs, min(t, _CHUNK), dk, _BV)
    dq = q.new_zeros(tiles, n, t, heads, dk)
    dk_ = torch.zeros_like(dq)
    dg = g.new_zeros((tiles, *g.shape))
    db = beta.new_zeros((tiles, *beta.shape))
    dv_ = torch.zeros_like(v)
    dh0 = q.new_empty(n, heads, dk, dv)
    with torch.cuda.device(q.device):
        _window_bwd[(programs,)](
            q,
            k,
            v,
            g,
            beta,
            qr,
            kr,
            vr,
            gr,
            br,
            checkpoints,
            scratch,
            grad_out,
            dq,
            dk_,
            dv_,
            dg,
            db,
            dh0,
            lengths,
            seeds,
            scale,
            t,
            n,
            checkpoints.shape[1],
            scratch.stride(0),
            HEADS=heads,
            DK=dk,
            DV=dv,
            BV=_BV,
            CHUNK=_CHUNK,
            PER_KEY=g.ndim == 4,
            ROUNDING=rounding,
            num_warps=4,
        )
    return dq.sum(0), dk_.sum(0), dv_, dg.sum(0), db.sum(0), dh0


@_backward.register_fake
def _backward_fake(
    q, k, v, g, beta, qr, kr, vr, gr, br, checkpoints, lengths, seeds, grad_out, rounding, scale
):
    return (
        q.new_empty(q.shape),
        k.new_empty(k.shape),
        v.new_empty(v.shape),
        g.new_empty(g.shape),
        beta.new_empty(beta.shape),
        q.new_empty(q.shape[0], q.shape[2], q.shape[3], v.shape[3]),
    )


class _DecodeWindow(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, state, lengths, scale, read, seeds, rounding):
        q, k, v, g, beta, state = (x.float().contiguous() for x in (q, k, v, g, beta, state))
        read = [x.float().contiguous() for x in read]
        out, checkpoints = _forward(*read, state, lengths, seeds, rounding, scale)
        ctx.save_for_backward(q, k, v, g, beta, *read, checkpoints, lengths, seeds)
        ctx.rounding = rounding
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        grads = _backward(
            *ctx.saved_tensors, grad_out.float().contiguous(), ctx.rounding, ctx.scale
        )
        return *grads, None, None, None, None, None


@torch.library.custom_op("modelopt::fp4_window_bf16_read", mutates_args=())
def _bf16_read(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # AOT can otherwise elide the BF16 round trip before the native recurrence.
    return tuple(x.bfloat16().float() for x in (q, k, v))


@_bf16_read.register_fake
def _bf16_read_fake(q, k, v):
    return tuple(torch.empty_like(x, dtype=torch.float32) for x in (q, k, v))


def decode_window(q, k, v, g, beta, state, lengths, scale, *, read=None, rounding="rne_norm"):
    """Decode [N,T,H,K] inputs with per-token state QDQ and an identity STE.

    GDN uses one log gate per head [N,T,H]. KDA uses one per key [N,T,H,K].
    Both use scalar beta per head. K must be 128 and V a multiple of 32.
    Use ``rne_norm`` or ``zbsr`` for FP4 and ``None`` for the unquantized teacher.
    Lengths are device int32 values in [0,T].
    Optional detached ``read`` operands reproduce native BF16 forward arithmetic.
    Gradients differentiate the caller's FP32 operands at the quantized read states.
    """
    if q.ndim != 4 or q.shape[-1] != 128 or k.shape != q.shape:
        raise ValueError("FP4 decode window requires q/k [N,T,H,128]")
    n, t, heads, dk = q.shape
    if (
        not q.is_cuda
        or any(x.device != q.device for x in (v, k, state, beta, g))
        or not n
        or not heads
        or v.ndim != 4
        or not v.shape[-1]
        or v.shape[:3] != q.shape[:3]
        or v.shape[-1] % _BV
        or g.shape not in (beta.shape, q.shape)
        or beta.shape != (n, t, heads)
        or state.shape != (n, heads, dk, v.shape[-1])
        or lengths.shape != (n,)
        or lengths.dtype != torch.int32
        or lengths.device != q.device
        or not lengths.is_contiguous()
    ):
        raise ValueError("Incompatible window inputs, state or lengths")
    if max(v.shape[-1] // _BV * q.numel(), v.numel(), state.numel()) >= 2**31:
        raise ValueError("Decode window exceeds int32 offsets; use a smaller batch/window")
    if read is None:
        read = (*_bf16_read(q.detach(), k.detach(), v.detach()), g.detach(), beta.detach())
    elif len(read) != 5 or any(
        value.shape != x.shape or value.device != q.device
        for value, x in zip(read, (q, k, v, g, beta))
    ):
        raise ValueError("Decode read operands must match the input shapes and device")
    # Drawing outside the custom ops lets CUDA graphs and checkpointing manage RNG state.
    seeds = _rounding_seeds(q.device, t, "rne_norm" if rounding is None else rounding)
    return _DecodeWindow.apply(
        q,
        k,
        v,
        g,
        beta,
        state,
        lengths,
        scale,
        read,
        seeds,
        "teacher" if rounding is None else rounding,
    )
