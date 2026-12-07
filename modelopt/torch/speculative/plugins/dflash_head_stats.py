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

"""Per-row statistics of an lm_head's logits, computed without materializing them.

Under ``dflash_fused_loss`` the DFlash-family loss reads the draft's vocab-wide logits only
through per-row statistics: distillation cross-entropy against a teacher, label
cross-entropy, logsumexp, argmax and top-k. A :class:`HeadRequest` names the ones it reads.
:func:`fused_head_stats` projects row chunks through the head's weight and reduces each to
those statistics in the same pass, writing the hidden-space gradient of every differentiable
one, so no ``[rows, vocab]`` tensor outlives its chunk or is recomputed in backward.
"""

import functools
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

try:  # ships with torch's CUDA builds; without it the statistics run through torch.compile
    import triton
    import triton.language as tl
except ImportError:
    triton = None

__all__ = [
    "TERMS",
    "HeadRequest",
    "HeadStats",
    "fused_head_stats",
    "fused_projection",
]

# Per-row statistics that can carry a gradient back to the head's input.
TERMS = ("kd_ce", "hard_ce", "lse")


class HeadRequest(NamedTuple):
    """The statistics of the head's logits a loss reads.

    ``grads`` come back differentiable. ``values`` come back detached, for weights and
    metrics: a loss term built on one trains nothing, so whatever the loss differentiates
    belongs in ``grads``. ``top_k`` also returns each row's ``top_k`` ids and their logits,
    differentiable. Each row's argmax is always returned.
    """

    grads: frozenset[str] = frozenset()
    values: frozenset[str] = frozenset()
    top_k: int = 0

    def extend(self, *, grads=(), values=(), top_k=0) -> "HeadRequest":
        """This request and more; one head pass serves a single ``top_k``."""
        if top_k and self.top_k and top_k != self.top_k:
            raise ValueError(f"One head pass serves one top_k; got {self.top_k} and {top_k}.")
        return HeadRequest(self.grads | set(grads), self.values | set(values), top_k or self.top_k)


class HeadStats(NamedTuple):
    """Per-row statistics of the head's logits; a statistic not requested is ``None``."""

    kd_ce: torch.Tensor | None  # -sum(p * log q) against the teacher distribution p
    hard_ce: torch.Tensor | None  # -log q[target]
    lse: torch.Tensor | None  # logsumexp of the logits, in fp32
    top1: torch.Tensor  # argmax
    top_ids: torch.Tensor | None  # top-k ids, descending
    top_logits: torch.Tensor | None  # their logits, differentiable


def _check_request(request, *, vocab, teacher, targets):
    """Refuse a request the inputs cannot serve."""
    named = request.grads | request.values
    if unknown := named - set(TERMS):
        raise ValueError(f"Unknown statistics {sorted(unknown)}; choose from {TERMS}.")
    if "kd_ce" in named and teacher is None:
        raise ValueError("kd_ce needs the teacher's logits or hidden states.")
    if "hard_ce" in named and targets is None:
        raise ValueError("hard_ce needs targets.")
    if request.top_k > vocab:
        raise ValueError(f"top_k={request.top_k} exceeds the vocabulary size {vocab}.")


def fused_projection(head: nn.Module) -> tuple[torch.Tensor, float | None, float | None]:
    """``(weight, logit_scale, soft_cap)`` with which :func:`fused_head_stats` reproduces ``head``.

    The fused pass reads ``head.weight`` alone, so it reproduces a bias-free ``nn.Linear``
    without forward hooks whose forward is either ``nn.Linear``'s own, or applies after the
    projection exactly the transform its ``logit_transform()`` returns as
    ``(logit_scale, soft_cap)``. Anything else, such as a bias, a quantizer or a hook, would be
    skipped silently, so it is refused.
    """
    hooked = bool(head._forward_hooks or head._forward_pre_hooks) or "forward" in vars(head)
    if isinstance(head, nn.Linear) and head.bias is None and not hooked:
        if type(head).forward is nn.Linear.forward:
            return head.weight, None, None
        if hasattr(type(head), "logit_transform"):
            return (head.weight, *head.logit_transform())
    raise ValueError(
        "The fused pass projects with the head's weight alone, so it needs a bias-free "
        "nn.Linear head with no forward hooks, running nn.Linear's forward or one whose "
        f"transform logit_transform() declares; got {type(head).__name__}."
    )


def _transform(raw, scale, cap):
    """``cap * tanh(scale * raw / cap)`` computed in fp32 and returned in ``raw``'s dtype."""
    if scale is None and cap is None:
        return raw
    out = raw.float()
    if scale is not None:
        out = out * scale
    if cap is not None:
        out = cap * torch.tanh(out / cap)
    return out.to(raw.dtype)


def _chunk_stats(raw, teacher, targets, teacher_is_logits, scale, cap, want, grads, top_k):
    """Statistics of one chunk of rows, and each differentiable one's gradient w.r.t. ``raw``."""
    logits = _transform(raw, scale, cap)
    z = logits.float()
    lse = torch.logsumexp(z, dim=-1, keepdim=True)
    log_q = z - lse
    q = torch.exp(log_q)
    vals, dz = {}, {}
    if "kd_ce" in want:
        zt = (teacher if teacher_is_logits else _transform(teacher, scale, cap)).float()
        p = torch.softmax(zt, dim=-1)
        vals["kd_ce"] = -(p * log_q).sum(dim=-1)
        if "kd_ce" in grads:
            dz["kd_ce"] = q - p
    if "hard_ce" in want:
        vals["hard_ce"] = -log_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        if "hard_ce" in grads:
            label = torch.arange(z.shape[-1], device=z.device) == targets.unsqueeze(-1)
            dz["hard_ce"] = q - label.float()
    if "lse" in want:
        vals["lse"] = lse.squeeze(-1)
        if "lse" in grads:
            dz["lse"] = q

    # d logits / d raw through the transform; its dtype casts pass gradients through unchanged.
    factor = 1.0 if scale is None else scale
    if cap is not None:
        th = torch.tanh(raw.float() * (factor / cap))
        factor = factor * (1.0 - th * th)
    top_ids = top_logits = top_factor = None
    if top_k:
        top_logits, top_ids = logits.topk(top_k, dim=-1)
        if isinstance(factor, torch.Tensor):
            top_factor = factor.gather(-1, top_ids)
        elif scale is not None:
            top_factor = torch.full(top_ids.shape, scale, device=raw.device)
    jac_inputs = tuple((dz[t] * factor).to(raw.dtype) for t in grads)
    stats = tuple(vals.get(t) for t in TERMS)
    return jac_inputs, stats, logits.argmax(dim=-1), top_ids, top_logits, top_factor


@functools.cache
def _compiled_chunk_stats():
    return torch.compile(_chunk_stats)


_STATS_BLOCK = 2048

if triton is not None:

    @triton.jit
    def _head_stats_kernel(
        logits_ptr,
        teacher_ptr,
        targets_ptr,
        lse_ptr,
        kd_ce_ptr,
        hard_ce_ptr,
        top1_ptr,
        kd_grad_ptr,
        hard_grad_ptr,
        lse_grad_ptr,
        vocab,
        stride_logits,
        stride_teacher,
        want_kd: tl.constexpr,
        want_hard: tl.constexpr,
        grad_kd: tl.constexpr,
        grad_hard: tl.constexpr,
        grad_lse: tl.constexpr,
        block: tl.constexpr,
    ):
        # One row per program and two passes over its vocab: online softmax statistics of the
        # logits and of the teacher's, then the gradients, which need both normalizers.
        row = tl.program_id(0).to(tl.int64)
        logits_row = logits_ptr + row * stride_logits
        teacher_row = teacher_ptr + row * stride_teacher
        cols = tl.arange(0, block)
        max_z = tl.full([], float("-inf"), tl.float32)
        sum_z = tl.zeros([], tl.float32)
        best = tl.full([], float("-inf"), tl.float32)
        best_idx = tl.zeros([], tl.int64)
        max_t = tl.full([], float("-inf"), tl.float32)
        sum_t = tl.zeros([], tl.float32)
        sum_tz = tl.zeros([], tl.float32)  # sum over the vocab of exp(t - max_t) * z
        for start in range(0, vocab, block):
            idx = start + cols
            mask = idx < vocab
            z = tl.load(logits_row + idx, mask=mask, other=float("-inf")).to(tl.float32)
            tile_max = tl.max(z, axis=0)
            tile_idx = (start + tl.argmax(z, axis=0)).to(tl.int64)
            best_idx = tl.where(tile_max > best, tile_idx, best_idx)  # the first maximum wins
            best = tl.maximum(best, tile_max)
            new_max = tl.maximum(max_z, tile_max)
            sum_z = sum_z * tl.exp(max_z - new_max) + tl.sum(tl.exp(z - new_max), axis=0)
            max_z = new_max
            if want_kd:
                t = tl.load(teacher_row + idx, mask=mask, other=float("-inf")).to(tl.float32)
                new_max_t = tl.maximum(max_t, tl.max(t, axis=0))
                rescale = tl.exp(max_t - new_max_t)
                e = tl.exp(t - new_max_t)
                sum_t = sum_t * rescale + tl.sum(e, axis=0)
                sum_tz = sum_tz * rescale + tl.sum(tl.where(mask, e * z, 0.0), axis=0)
                max_t = new_max_t
        lse = max_z + tl.log(sum_z)
        lse_t = max_t + tl.log(sum_t)
        tl.store(lse_ptr + row, lse)
        tl.store(top1_ptr + row, best_idx)
        if want_kd:  # -sum(p * log q) = lse - sum(p * z)
            tl.store(kd_ce_ptr + row, lse - sum_tz / sum_t)
        target = tl.load(targets_ptr + row)
        if want_hard:
            tl.store(hard_ce_ptr + row, lse - tl.load(logits_row + target).to(tl.float32))
        if grad_kd or grad_hard or grad_lse:
            for start in range(0, vocab, block):
                idx = start + cols
                mask = idx < vocab
                out = row * stride_logits + idx
                q = tl.exp(tl.load(logits_row + idx, mask=mask, other=0.0).to(tl.float32) - lse)
                if grad_kd:
                    t = tl.load(teacher_row + idx, mask=mask, other=0.0).to(tl.float32)
                    grad = q - tl.exp(t - lse_t)
                    tl.store(kd_grad_ptr + out, grad.to(kd_grad_ptr.dtype.element_ty), mask=mask)
                if grad_hard:
                    grad = q - (idx == target).to(tl.float32)
                    tl.store(
                        hard_grad_ptr + out, grad.to(hard_grad_ptr.dtype.element_ty), mask=mask
                    )
                if grad_lse:
                    tl.store(lse_grad_ptr + out, q.to(lse_grad_ptr.dtype.element_ty), mask=mask)


def _triton_chunk_stats(raw, teacher, targets, teacher_is_logits, scale, cap, want, grads, top_k):
    """``_chunk_stats`` for untransformed logits and no top-k, in one memory-bound kernel."""
    rows = raw.shape[0]
    dz = {t: torch.empty_like(raw) for t in grads}
    vals = {t: torch.empty(rows, device=raw.device, dtype=torch.float32) for t in TERMS}
    top1 = torch.empty(rows, device=raw.device, dtype=torch.long)
    teacher = raw if teacher is None else teacher
    _head_stats_kernel[(rows,)](
        raw,
        teacher,
        top1 if targets is None else targets,
        vals["lse"],
        vals["kd_ce"],
        vals["hard_ce"],
        top1,
        dz.get("kd_ce", raw),
        dz.get("hard_ce", raw),
        dz.get("lse", raw),
        raw.shape[1],
        raw.stride(0),
        teacher.stride(0),
        want_kd="kd_ce" in want,
        want_hard="hard_ce" in want,
        grad_kd="kd_ce" in grads,
        grad_hard="hard_ce" in grads,
        grad_lse="lse" in grads,
        block=_STATS_BLOCK,
        num_warps=4,
    )
    stats = tuple(vals[t] if t in want else None for t in TERMS)
    return tuple(dz[t] for t in grads), stats, top1, None, None, None


def _cat(parts):
    return None if parts[0] is None else torch.cat(parts)


class _FusedHead(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        teacher,
        targets,
        teacher_is_logits,
        scale,
        cap,
        want,
        grads,
        top_k,
        chunk,
    ):
        stats_fn = _compiled_chunk_stats() if hidden.device.type == "cuda" else _chunk_stats
        if (
            triton is not None
            and hidden.device.type == "cuda"
            and (scale, cap, top_k) == (None, None, 0)
        ):
            stats_fn = _triton_chunk_stats
        # The head runs in its own dtype and the statistics in fp32, whatever autocast says.
        with torch.autocast(hidden.device.type, enabled=False):
            h = hidden.to(weight.dtype)
            jac = {t: torch.empty_like(h) for t in grads}
            parts = []
            for s in range(0, h.shape[0], chunk):
                e = min(s + chunk, h.shape[0])
                rows = None
                if teacher is not None:
                    rows = teacher[s:e]
                    if not teacher_is_logits:
                        rows = F.linear(rows.to(weight.dtype), weight)
                jac_inputs, *outs = stats_fn(
                    F.linear(h[s:e], weight),
                    rows,
                    None if targets is None else targets[s:e],
                    teacher_is_logits,
                    scale,
                    cap,
                    want,
                    grads,
                    top_k,
                )
                for t, dz in zip(grads, jac_inputs):
                    torch.mm(dz, weight, out=jac[t][s:e])
                parts.append(outs)
        stats = [_cat([part[0][i] for part in parts]) for i in range(len(TERMS))]
        top1, top_ids, top_logits, top_factor = (
            _cat([part[i] for part in parts]) for i in range(1, 5)
        )
        ctx.save_for_backward(*(jac[t] for t in grads), top_ids, top_factor, weight)
        ctx.set_materialize_grads(False)  # statistics the loss never reads cost nothing in backward
        ctx.grads, ctx.chunk, ctx.hidden_dtype = grads, chunk, hidden.dtype
        ctx.mark_non_differentiable(
            *(v for t, v in zip(TERMS, stats) if v is not None and t not in grads),
            top1,
            *(() if top_ids is None else (top_ids,)),
        )
        return (*stats, top1, top_ids, top_logits)

    @staticmethod
    def backward(ctx, *grad_outs):
        *jacs, top_ids, top_factor, weight = ctx.saved_tensors
        grad = None
        for t, jac in zip(ctx.grads, jacs):
            g = grad_outs[TERMS.index(t)]
            if g is not None:
                part = g.float().unsqueeze(-1) * jac.float()
                grad = part if grad is None else grad + part
        g_top = grad_outs[-1]
        if g_top is not None:
            g_top = g_top.float() if top_factor is None else g_top.float() * top_factor
            # sum_k g[r, k] * weight[id[r, k]], gathering the head rows one chunk at a time.
            part = torch.cat(
                [
                    torch.bmm(
                        g_top[s : s + ctx.chunk].unsqueeze(1).to(weight.dtype),
                        weight[top_ids[s : s + ctx.chunk]],
                    ).squeeze(1)
                    for s in range(0, g_top.shape[0], ctx.chunk)
                ]
            ).float()
            grad = part if grad is None else grad + part
        return (None if grad is None else grad.to(ctx.hidden_dtype), *([None] * 10))


def fused_head_stats(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    request: HeadRequest,
    *,
    targets: torch.Tensor | None = None,
    teacher_hidden: torch.Tensor | None = None,
    teacher_logits: torch.Tensor | None = None,
    logit_scale: float | None = None,
    soft_cap: float | None = None,
    chunk: int = 2048,
) -> HeadStats:
    """The requested statistics of the head's logits ``hidden @ weight.T``, never materialized whole.

    On CUDA the per-chunk statistics run through ``torch.compile``.

    Args:
        hidden: ``[R, H]`` rows. The ``request.grads`` statistics and ``top_logits``
            backpropagate into them, and nothing into ``weight``, which must be frozen.
        weight: ``[V, H]`` head weight.
        request: The statistics to return.
        targets: ``[R]`` label ids, needed for ``hard_ce``.
        teacher_hidden: ``[R, H]`` teacher rows to project through the same head. ``kd_ce``
            needs this or ``teacher_logits``.
        teacher_logits: ``[R, V]`` teacher logits, used as given.
        logit_scale: Multiplier the head applies to its projection, if any.
        soft_cap: ``c`` of a ``c * tanh(x / c)`` cap the head applies after ``logit_scale``.
        chunk: Rows per projection; bounds the vocab-wide temporaries.
    """
    if weight.requires_grad:
        raise ValueError("fused_head_stats computes no gradient for the head weight; freeze it.")
    if teacher_hidden is not None and teacher_logits is not None:
        raise ValueError("Pass teacher_hidden or teacher_logits, not both.")
    teacher = teacher_hidden if teacher_logits is None else teacher_logits
    _check_request(request, vocab=weight.shape[0], teacher=teacher, targets=targets)
    want = request.grads | request.values
    grads = request.grads if torch.is_grad_enabled() and hidden.requires_grad else frozenset()
    return HeadStats(
        *_FusedHead.apply(
            hidden,
            weight,
            teacher,
            targets,
            teacher_logits is not None,
            logit_scale,
            soft_cap,
            tuple(t for t in TERMS if t in want),
            tuple(t for t in TERMS if t in grads),
            request.top_k,
            chunk,
        )
    )
