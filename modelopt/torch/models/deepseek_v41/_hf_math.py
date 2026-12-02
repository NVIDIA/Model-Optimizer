# Architecture reference: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/kernel.py
# Copyright (c) 2023 DeepSeek. MIT License.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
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


"""Differentiable tensor expressions for published V4.1 kernel mathematics."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable

from .moe import _fp8_inputs

__all__ = []

_SPARSE_ATTENTION_ELEMENTS = 8 * 1024 * 1024
_LM_HEAD_ELEMENTS = 128 * 1024 * 1024


def fp4_inputs(value, group_size=32, e4m3_scale=False):
    shape = value.shape
    grouped = value.float().unflatten(-1, (-1, group_size))
    maximum = grouped.abs().amax(-1, keepdim=True)
    if e4m3_scale:
        scale = (maximum.clamp_min(6 * 2**-9) / 6).to(torch.float8_e4m3fn).float()
    else:
        scale = torch.exp2(torch.ceil(torch.log2(maximum.clamp_min(6 * 2**-126) / 6)))
    scaled = (grouped / scale).clamp(-6, 6)
    magnitude = scaled.abs().contiguous()
    levels = value.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    boundaries = (levels[1:] + levels[:-1]) / 2
    lower = torch.bucketize(magnitude, boundaries)
    at_tie = magnitude == boundaries[lower.clamp_max(6)]
    index = lower + (at_tie & (lower % 2 == 1)).long()
    rounded = torch.copysign(levels[index], scaled) * scale
    return (grouped + (rounded - grouped).detach()).reshape(shape).to(value.dtype)


class V41Linear(nn.Linear):
    def __init__(self, in_features, out_features, *, fp32=False):
        super().__init__(
            in_features, out_features, bias=False, dtype=torch.float32 if fp32 else None
        )
        self.checkpoint_quantized = False
        self.compute_in_fp32 = fp32

    def forward(self, value):
        if self.checkpoint_quantized:
            value = _fp8_inputs(value)
        if self.compute_in_fp32:
            with torch.autocast(value.device.type, enabled=False):
                return F.linear(value.float(), self.weight.float())
        return F.linear(value.to(self.weight.dtype), self.weight)


def _lm_head_rows(weight):
    rows = max(1, _LM_HEAD_ELEMENTS // weight.shape[1])
    # Unaligned tile heights select much slower GEMM kernels (3.7x on GB300).
    return rows - rows % 128 if rows >= 128 else rows


class _FP32Logits(torch.autograd.Function):
    """FP32 logits that cast one vocabulary tile of a low-precision head at a time."""

    @staticmethod
    def forward(ctx, hidden, weight):
        ctx.save_for_backward(hidden, weight)
        logits = hidden.new_empty(*hidden.shape[:-1], weight.shape[0])
        start = 0
        for tile in weight.split(_lm_head_rows(weight)):
            logits[..., start : start + tile.shape[0]] = F.linear(hidden, tile.float())
            start += tile.shape[0]
        return logits

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        hidden, weight = ctx.saved_tensors
        grad_hidden = torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None
        grad_weight = torch.empty_like(weight) if ctx.needs_input_grad[1] else None
        start = 0
        for tile in weight.split(_lm_head_rows(weight)):
            tile_grad = grad[..., start : start + tile.shape[0]]
            if grad_hidden is not None:
                grad_hidden += tile_grad @ tile.float()
            if grad_weight is not None:
                grad_weight[start : start + tile.shape[0]] = (
                    tile_grad.flatten(0, -2).T @ hidden.flatten(0, -2)
                ).to(weight.dtype)
            start += tile.shape[0]
        return grad_hidden, grad_weight


class V41LMHead(nn.Linear):
    def forward(self, hidden_states):
        if getattr(self, "checkpoint_quantized", False):
            hidden_states = _fp8_inputs(hidden_states)
        with torch.autocast(hidden_states.device.type, enabled=False):
            hidden_states = hidden_states.float()
            if self.weight.dtype == torch.float32:
                return F.linear(hidden_states, self.weight)
            return _FP32Logits.apply(hidden_states, self.weight)


class V41GroupedProjection(nn.Module):
    def __init__(self, in_features, out_features, groups):
        super().__init__()
        self.groups = groups
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

    def forward(self, hidden_states):
        weight = self.weight.reshape(self.groups, -1, self.weight.shape[-1])
        return torch.einsum("bsgd,grd->bsgr", hidden_states, weight.to(hidden_states.dtype))


class V41RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, value):
        normalized = value.float() * torch.rsqrt(
            value.float().square().mean(-1, keepdim=True) + self.eps
        )
        return (normalized * self.weight).to(value.dtype)


def rotary(value, positions, config, compressed, inverse=False):
    width = config.qk_rope_head_dim
    base = config.compress_rope_theta if compressed else config.rope_theta
    frequency = base ** (
        -torch.arange(0, width, 2, device=value.device, dtype=torch.float32) / width
    )
    scaling = config.rope_scaling if compressed else None
    original = scaling.get("original_max_position_embeddings", 0) if scaling else 0
    if original and scaling is not None:

        def correction(rotations):
            return width * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(correction(scaling.get("beta_fast", 32))), 0)
        high = min(math.ceil(correction(scaling.get("beta_slow", 1))), width - 1)
        ramp = (
            (torch.arange(width // 2, device=value.device) - low) / max(high - low, 1e-3)
        ).clamp(0, 1)
        frequency = frequency * (1 - ramp) + frequency / scaling["factor"] * ramp
    angles = positions.float().unsqueeze(-1) * frequency
    if value.ndim == 4:
        angles = angles.unsqueeze(-2)
    if inverse:
        angles = -angles
    pairs = value[..., -width:].float().unflatten(-1, (-1, 2))
    real, imaginary = pairs.unbind(-1)
    cosine, sine = angles.cos(), angles.sin()
    rotated = torch.stack(
        (
            real * cosine - imaginary * sine,
            imaginary * cosine + real * sine,
        ),
        -1,
    ).flatten(-2)
    return torch.cat((value[..., :-width], rotated.to(value.dtype)), -1)


def hyper_mixes(value, projection, scale, bias, config):
    flat = value.flatten(-2).float()
    with torch.autocast(value.device.type, enabled=False):
        mixes = F.linear(flat, projection.float()) * torch.rsqrt(
            flat.square().mean(-1, keepdim=True) + config.rms_norm_eps
        )
    count = config.hc_mult
    pre = torch.sigmoid(mixes[..., :count] * scale[0] + bias[:count]) + config.hc_eps
    post = 2 * torch.sigmoid(mixes[..., count : 2 * count] * scale[1] + bias[count : 2 * count])
    comb = (mixes[..., 2 * count :] * scale[2] + bias[2 * count :]).unflatten(-1, (count, count))
    comb = comb.softmax(-1) + config.hc_eps
    comb = comb / (comb.sum(-2, keepdim=True) + config.hc_eps)
    for _ in range(config.hc_sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + config.hc_eps)
        comb = comb / (comb.sum(-2, keepdim=True) + config.hc_eps)
    return pre, post, comb


def hyper_pre(value, pre):
    return (value.float() * pre.unsqueeze(-1)).sum(-2).to(value.dtype)


def hyper_post(value, residual, post, comb):
    with torch.autocast(value.device.type, enabled=False):
        mixed = torch.einsum("bsij,bsid->bsjd", comb, residual.float())
    return (post.unsqueeze(-1) * value.float().unsqueeze(-2) + mixed).to(value.dtype)


def stable_topk(scores, k):
    """Return ascending top-k indices; cutoff ties prefer lower indices regardless of row width."""
    # Order-preserving int32 view of the FP32 score (+0.0 folds -0.0 into 0.0) in the
    # high half and the reversed index in the low half makes every key unique.
    bits = (scores.float() + 0.0).view(torch.int32).long()
    order = torch.arange(scores.shape[-1] - 1, -1, -1, device=scores.device)
    keys = (torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits) << 32) | order
    return keys.topk(k, -1).indices.sort(-1).values


def select_candidates(scores, lengths, topk, block_size):
    width = scores.shape[-1]
    blocked = (
        F.pad(scores, (0, -width % block_size), value=-torch.inf)
        .unflatten(-1, (-1, block_size))
        .amax(-1)
    )
    newest = (lengths - 1) // block_size
    blocked = blocked.masked_fill(
        torch.arange(blocked.shape[-1], device=scores.device) == newest, torch.inf
    )
    indices = stable_topk(blocked, min(topk, blocked.shape[-1]))
    return indices.masked_fill(blocked.gather(-1, indices) == -torch.inf, -1)


def sparse_attention(query, kv, sink, indices):
    batch, sequence, heads, width = query.shape
    chunk = max(
        1, _SPARSE_ATTENTION_ELEMENTS // max(1, batch * indices.shape[-1] * max(heads, width))
    )
    if sequence <= chunk:
        return _sparse_attention_tile(query, kv, sink, indices)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, kv, sink)):
        return _TiledSparseAttention.apply(query, kv, sink, indices, chunk)
    return torch.cat(
        [
            _sparse_attention_tile(
                query[:, start : start + chunk], kv, sink, indices[:, start : start + chunk]
            )
            for start in range(0, sequence, chunk)
        ],
        dim=1,
    )


class _TiledSparseAttention(torch.autograd.Function):
    """Recompute each tile's gathered keys in backward and accumulate one KV gradient."""

    @staticmethod
    def forward(ctx, query, kv, sink, indices, chunk):
        ctx.save_for_backward(query, kv, sink, indices)
        ctx.chunk = chunk
        return torch.cat(
            [
                _sparse_attention_tile(
                    query[:, start : start + chunk], kv, sink, indices[:, start : start + chunk]
                )
                for start in range(0, query.shape[1], chunk)
            ],
            dim=1,
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        query, kv, sink, indices = ctx.saved_tensors
        needs = ctx.needs_input_grad[:3]
        grad_query = torch.empty_like(query) if needs[0] else None
        # Accumulate KV rows in FP32 across tiles; per-tile low-precision sums lose updates.
        grad_kv = torch.zeros_like(kv, dtype=torch.float32) if needs[1] else None
        grad_sink = torch.zeros_like(sink) if needs[2] else None
        rows = torch.arange(kv.shape[0], device=kv.device)[:, None, None]
        for start in range(0, query.shape[1], ctx.chunk):
            tile = slice(start, start + ctx.chunk)
            selected = indices[:, tile].clamp_min(0)
            with torch.enable_grad():
                inputs = [
                    value.detach().requires_grad_(need)
                    for value, need in zip(
                        (query[:, tile], kv[rows, selected], sink), needs, strict=True
                    )
                ]
                output = _attend(inputs[0], inputs[1], inputs[2], indices[:, tile])
                grads = iter(
                    torch.autograd.grad(
                        output, [t for t in inputs if t.requires_grad], grad[:, tile]
                    )
                )
            if grad_query is not None:
                grad_query[:, tile] = next(grads)
            if grad_kv is not None:
                grad_kv.index_put_((rows, selected), next(grads).float(), accumulate=True)
            if grad_sink is not None:
                grad_sink += next(grads)
        if grad_kv is not None:
            grad_kv = grad_kv.to(kv.dtype)
        return grad_query, grad_kv, grad_sink, None, None


def _sparse_attention_tile(query, kv, sink, indices):
    selected = kv[torch.arange(kv.shape[0], device=kv.device)[:, None, None], indices.clamp_min(0)]
    return _attend(query, selected, sink, indices)


def _attend(query, selected, sink, indices):
    with torch.autocast(query.device.type, enabled=False):
        selected = selected.float()
        scores = torch.einsum("bshd,bskd->bshk", query.float(), selected) / math.sqrt(
            query.shape[-1]
        )
        scores = scores.masked_fill(indices[:, :, None, :] < 0, -torch.inf)
        maximum = torch.maximum(scores.amax(-1, keepdim=True), sink[None, None, :, None].float())
        numerator = (scores - maximum).exp()
        denominator = numerator.sum(-1, keepdim=True) + (sink[None, None, :, None] - maximum).exp()
        probabilities = numerator / denominator
        return torch.einsum("bshk,bskd->bshd", probabilities, selected).to(query.dtype)
