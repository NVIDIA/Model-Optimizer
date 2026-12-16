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

"""Independent recurrence and graph checks for norm-preserving state QAD."""

import pytest
import torch

from modelopt.torch.kernels.quantization.linear_attention.decode_window import decode_window
from modelopt.torch.kernels.quantization.linear_attention.reference_k128 import (
    norm_k128_cache_qdq_,
    norm_k128_qdq,
)
from modelopt.torch.quantization.linear_attention._compiled_decode import compiled_window
from modelopt.torch.quantization.linear_attention.decode import _fused_window_decode
from modelopt.torch.quantization.linear_attention.utils import forward_value


def _qdq(state):
    scale = state.abs().amax(-2, keepdim=True) / 6
    scale = torch.where(scale > 0, scale, 1)
    thresholds = state.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    grid = state.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    rounded = grid[torch.bucketize((state / scale).abs().contiguous(), thresholds, right=True)]
    rounded = rounded.copysign(state) * scale
    norm = rounded.square().sum(-2, keepdim=True)
    gain = torch.where(
        norm > 0, (state.square().sum(-2, keepdim=True) / norm.clamp_min(1e-30)).sqrt(), 1
    )
    return rounded * gain


def _reference(q, k, v, g, beta, state, lengths, scale):
    outputs = []
    for b, length in enumerate(lengths.tolist()):
        row = []
        s = state[b]
        for t in range(length):
            gate = g[b, t].reshape(s.shape[0], -1, 1).exp()
            decay = s * gate
            residual = beta[b, t, :, None] * (v[b, t] - (decay * k[b, t, :, :, None]).sum(-2))
            working = decay + k[b, t, :, :, None] * residual[:, None, :]
            with torch.no_grad():
                qr, kr, vr = [x[b, t].bfloat16().float() for x in (q, k, v)]
                actual_residual = beta[b, t, :, None] * (vr - (decay * kr[:, :, None]).sum(-2))
                actual = decay + kr[:, :, None] * actual_residual[:, None, :]
                actual_out = (actual * (qr * scale)[:, :, None]).sum(-2).bfloat16().float()
                next_state = _qdq(actual)
            row.append(forward_value((working * (q[b, t] * scale)[:, :, None]).sum(-2), actual_out))
            s = forward_value(working, next_state)
        zero = sum(x[b].sum() * 0 for x in (q, k, v, g, beta, state))
        outputs.append(
            torch.cat(
                (
                    torch.stack(row) if row else v.new_empty(0, *v.shape[2:]),
                    v.new_zeros(v.shape[1] - length, *v.shape[2:]) + zero,
                )
            )
        )
    return torch.stack(outputs)


@pytest.mark.parametrize(
    ("lengths", "per_key"), [((17, 0), False), ((17, 9), False), ((67, 5), True)]
)
def test_norm_window_matches_independent_recurrence(lengths, per_key):
    torch.manual_seed(2)
    steps, width = max(lengths), 128 if per_key else 32
    q, k = [
        torch.nn.functional.normalize(torch.randn(2, steps, 2, 128, device="cuda"), dim=-1)
        for _ in range(2)
    ]
    v = torch.randn(2, steps, 2, width, device="cuda") * 0.2
    beta = q.new_full(q.shape[:3], 0.25)
    g = -torch.rand_like(q) * 0.2 if per_key else torch.full_like(beta, -0.1)
    state = torch.randn(2, 2, 128, width, device="cuda") * 0.05
    lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    probe = torch.randn_like(v)
    outputs, gradients = [], []
    for fn in (decode_window, _reference):
        args = [x.detach().clone().requires_grad_() for x in (q, k, v, g, beta, state)]
        output = fn(*args, lens, 128**-0.5)
        outputs.append(output)
        gradients.append(torch.autograd.grad((output * probe).sum(), args))
    for actual, expected in zip((outputs[0], *gradients[0]), (outputs[1], *gradients[1])):
        assert (actual - expected).norm() < 0.02 * expected.norm() + 1e-6

    if per_key:
        suffixes = [
            tuple(t[i, :length] for t in (q, k, v, g, beta)) for i, length in enumerate(lengths)
        ]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = _fused_window_decode(suffixes, list(state), None, False, 128**-0.5)
        for _ in range(2):
            graph.replay()
            expected = decode_window(q, k, v, g, beta, state, lens, 128**-0.5)
            for i, row in enumerate(replayed):
                torch.testing.assert_close(row, expected[i, : lengths[i]], rtol=0, atol=0)
            v.neg_()


def test_norm_window_contracts_a_repeated_erase_across_checkpoints():
    """Two tied maxima give an analytic instability test without model weights."""
    # Each state column starts at s = (1, 1, 0, ...). For the unit key below,
    # k^T s = 1/2. With no write or decay and beta = 1/4, the erase gives
    # w = (33, 29, -1, -1, -1, -1, -1, -1, 0, ...) / 32. Only the two
    # largest entries survive E2M1 rounding and both round to the same code.
    # Plain rounding grows by 33/32 each step. Restoring the working norm
    # gives s * ||w|| / ||s||, shrinking by sqrt(121/128) each step.
    steps = 273
    q = torch.zeros(1, steps, 1, 128, device="cuda")
    k = torch.zeros_like(q)
    q[..., 0] = 1
    k[..., :8] = 0.25
    k[..., 0] = -0.25
    k[..., 1] = 0.75
    state = q.new_zeros(1, 1, 128, 32)
    state[..., :2, :] = 1
    v = q.new_zeros(1, steps, 1, 32)
    g = q.new_zeros(1, steps, 1)
    beta = torch.full_like(g, 0.25)
    lengths = torch.tensor([steps], dtype=torch.int32, device=q.device)
    q.requires_grad_()
    output = decode_window(q, k, v, g, beta, state, lengths, 1.0)
    powers = (121 / 128) ** (torch.arange(steps, device=q.device) / 2)
    # Readout precedes rounding. Allow the final BF16 store.
    torch.testing.assert_close(output[0, :, 0, 0], powers * (33 / 32), atol=0, rtol=0.004)
    # The last query gradient reads a state recomputed 16 steps past a checkpoint.
    (dq,) = torch.autograd.grad(output[0, -1, 0, 0], q)
    expected = (state[0, 0, :, 0] - k[0, 0, 0] / 8) * powers[-1]
    torch.testing.assert_close(dq[0, -1, 0], expected, atol=0, rtol=1e-4)


def test_norm_codec_preserves_norm_and_state_ste():
    torch.manual_seed(3)
    state = torch.randn(2, 3, 128, 96, device="cuda", requires_grad=True)
    with torch.no_grad():
        state[1, 0] = 0
    result = norm_k128_qdq(state)
    torch.testing.assert_close(result, _qdq(state.detach()), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(result.norm(dim=-2), state.norm(dim=-2), atol=1e-5, rtol=1e-5)
    probe = torch.randn_like(state)
    torch.testing.assert_close(
        torch.autograd.grad((result * probe).sum(), state)[0], probe, atol=0, rtol=0
    )


def test_compiled_window_preserves_bf16_reads_and_gradients(monkeypatch):
    torch.manual_seed(5)
    q, k = [
        torch.nn.functional.normalize(torch.randn(1, 17, 2, 128, device="cuda"), dim=-1)
        for _ in range(2)
    ]
    v = torch.randn_like(q) * 0.2
    g = torch.full((1, 17, 2), -0.1, device="cuda")
    beta = torch.full_like(g, 0.25)
    state = torch.randn(1, 2, 128, 128, device="cuda") * 0.05
    lengths = torch.tensor([17], device="cuda", dtype=torch.int32)
    probe = torch.randn_like(v)
    replays = []
    replay = torch.cuda.CUDAGraph.replay

    def counted_replay(graph):
        replays.append(1)
        return replay(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", counted_replay)
    for _ in range(3):
        torch.compiler.cudagraph_mark_step_begin()
        results = []
        for fn in (compiled_window(q.device), decode_window):
            args = [x.detach().clone().requires_grad_() for x in (q, k, v, g, beta, state)]
            out = fn(*args, lengths, 128**-0.5)
            grads = torch.autograd.grad((out * probe).sum(), args)
            results.append((out, *grads))
        for actual, expected in zip(*results):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert replays


def test_norm_cache_graph_tracks_live_slots():
    torch.manual_seed(9)
    initial = torch.randn(6, 2, 96, 128, device="cuda")
    cache = initial.clone()
    indices = torch.tensor([-1, 0, 2, 5, 9], dtype=torch.int32, device="cuda")
    norm_k128_cache_qdq_(cache, indices)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        norm_k128_cache_qdq_(cache, indices)
    for slots in ((2, 5), (1, 4)):
        cache.copy_(initial)
        indices.copy_(torch.tensor([-1, 0, *slots, 9], dtype=torch.int32, device="cuda"))
        graph.replay()
        expected = initial.clone()
        for slot in slots:
            expected[slot] = norm_k128_qdq(initial[slot].transpose(-1, -2)).transpose(-1, -2)
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)


def test_kda_norm_cache_native_division():
    # The largest magnitude is six. Scales are powers of two, so the test
    # covers exact midpoints without relying on a particular CUDA compiler.
    block = torch.tensor(
        [
            0.0,
            0.25,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5.0,
            6.0,
            -0.25,
            -1.25,
            -3.5,
            -5.0,
            -6.0,
            0.24,
            0.76,
        ],
        device="cuda",
    ).repeat(8)
    codes = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 6.0, -0.5, -1.5, -4.0, -6.0, -6.0, 0.0, 1.0],
        device="cuda",
    ).repeat(8)
    factors = torch.tensor([0.0, 0.125, 4.0], device="cuda").view(1, 1, 3, 1)
    original = (block * factors).expand(5, 2, 3, 128).contiguous()
    cache = original.clone()
    live = torch.tensor([-1, 0, 1, 3, 5], dtype=torch.int32, device="cuda")
    norm_k128_cache_qdq_(cache, live, native_division=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        norm_k128_cache_qdq_(cache, live, native_division=True)
    for slots in ((1, 3), (2, 4)):
        cache.copy_(original)
        live.copy_(torch.tensor([-1, 0, *slots, 5], dtype=torch.int32, device="cuda"))
        graph.replay()
        expected = original.clone()
        expected[list(slots)] = codes * (block.norm() / codes.norm()) * factors
        torch.testing.assert_close(cache, expected, atol=0, rtol=2e-6)


def test_gdn_k128_reads_full_precision_then_quantizes_every_token():
    from modelopt.torch.quantization.config import QuantizerAttributeConfig
    from modelopt.torch.quantization.linear_attention.config import LinearAttentionConfig
    from modelopt.torch.quantization.linear_attention.gdn import gdn_state_qat
    from modelopt.torch.quantization.nn import TensorQuantizer

    # A fixed zero key leaves the incoming state unchanged except for QDQ.
    # Its first coefficient rounds to zero in a K128 row containing six.
    base = torch.zeros(2, 3, 1, 128, dtype=torch.bfloat16, device="cuda")
    q = base.clone()
    q[..., 0] = 1
    state = base.new_zeros((2, 1, 128, 128), dtype=torch.float32)
    state[:, :, 0] = 0.125
    state[:, :, 1] = 6
    state.requires_grad_()
    raw = q.new_full((2, 3, 1), -100)
    rate = state.new_zeros(1)
    policy = LinearAttentionConfig(
        backend="serving", experimental_state_format="e2m1_k128_fp32_rne_norm"
    )
    quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            num_bits=(2, 1), type="dynamic", pass_through_bwd=True, block_sizes={-1: 128}
        )
    ).cuda()
    out, _ = gdn_state_qat(
        q,
        base,
        base,
        -torch.nn.functional.softplus(raw.float()),
        raw.float().sigmoid(),
        policy=policy,
        state_quantizer=quantizer,
        initial_state=state,
        scale=1.0,
        prefill_lengths=[0, 0],
        sequence_lengths=[3, 2],
        gate_inputs=(raw, raw, rate, rate),
    )
    assert torch.all(out[:, 0] == 0.125)
    assert not out[:, 1:].count_nonzero()
    (grad,) = torch.autograd.grad(out[:, 1].float().sum(), state)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
