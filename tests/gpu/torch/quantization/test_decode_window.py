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

"""Independent recurrence and graph checks for FP4 state QAD."""

import pytest
import torch

from modelopt.torch.kernels.quantization.linear_attention.decode_window import decode_window
from modelopt.torch.quantization.linear_attention._compiled_decode import compiled_window
from modelopt.torch.quantization.linear_attention.decode import _fused_window_decode
from modelopt.torch.quantization.linear_attention.utils import forward_value


@pytest.fixture(scope="module", autouse=True)
def _release_compiled_windows():
    yield
    # Captured graphs hold private CUDA pools that later allocator tests cannot reuse.
    compiled_window.cache_clear()
    torch.compiler.reset()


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
    ("lengths", "per_key"), [((1, 1), True), ((17, 0), False), ((17, 9), False), ((67, 5), True)]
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


def test_bf16_read_preserves_transposed_strides_under_fake_tensor():
    q = torch.randn(2, 3, 5, 128, device="cuda").transpose(1, 2)
    op = torch.ops.modelopt.fp4_window_bf16_read.default
    actual = op(q, q, q)
    with torch._subclasses.fake_tensor.FakeTensorMode() as mode:
        fake = mode.from_tensor(q)
        expected = op(fake, fake, fake)
    assert [x.stride() for x in expected] == [x.stride() for x in actual]


def test_short_window_rejects_int32_state_offset_overflow():
    # A single token fits the Q/V offset limits, but the last state's first
    # element is at offset 2**31. Fake tensors avoid allocating an 8 GiB state.
    with torch._subclasses.fake_tensor.FakeTensorMode():
        n = 2**15 + 1
        q = torch.empty(n, 1, 1, 128, device="cuda")
        v = q.new_empty(n, 1, 1, 512)
        beta = q.new_empty(n, 1, 1)
        state = q.new_empty(n, 1, 128, 512)
        lengths = q.new_ones(n, dtype=torch.int32)
        with pytest.raises(ValueError, match="int32 offsets"):
            decode_window(q, q, v, beta, beta, state, lengths, 1.0)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_decode_uses_input_device():
    q = torch.randn(1, 2, 1, 128, device="cuda:1")
    v = q.new_ones(1, 2, 1, 32)
    gate = q.new_full((1, 2, 1), -0.1)
    state = q.new_zeros(1, 1, 128, 32)
    lengths = torch.tensor([2], dtype=torch.int32, device=q.device)
    inputs = [x.requires_grad_() for x in (q, q.clone(), v, gate, gate.sigmoid(), state)]

    def evaluate():
        out = decode_window(*inputs, lengths, 128**-0.5)
        return out, *torch.autograd.grad(out.sum(), inputs)

    with torch.cuda.device(1):
        expected = evaluate()
    with torch.cuda.device(0):
        actual = evaluate()
        assert torch.cuda.current_device() == 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_window_preserves_fp32_recurrence_with_bf16_default():
    torch.manual_seed(7)
    q = torch.randn(1, 4, 1, 128, device="cuda", dtype=torch.float32)
    k = torch.nn.functional.normalize(q, dim=-1)
    v = torch.randn_like(q[..., :32])
    gate = q.new_full((1, 4, 1), -0.1)
    state = q.new_empty(1, 1, 128, 32).normal_()
    lengths = torch.tensor([4], dtype=torch.int32, device="cuda")
    inputs = [x.requires_grad_() for x in (q, k, v, gate, gate.sigmoid(), state)]

    def evaluate():
        y = decode_window(*inputs, lengths, 128**-0.5)
        return y, *torch.autograd.grad(y.sum(), inputs)

    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        baseline = evaluate()
        torch.set_default_dtype(torch.bfloat16)
        actual = evaluate()
    finally:
        torch.set_default_dtype(original)
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)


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


@pytest.mark.parametrize("per_key", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_zbsr_window_reuses_forward_draws(per_key, compiled):
    # Even steps replace the first key row. An odd step and its query gradient read the
    # sampled state exactly. Test padding and recomputation over a chunk boundary.
    torch.manual_seed(53)
    steps = 67
    q = torch.zeros(2, steps, 2, 128, device="cuda")
    q[..., 0] = 1
    q.requires_grad_()
    k = torch.zeros_like(q)
    v = q.new_zeros(2, steps, 2, 32)
    beta = q.new_zeros(2, steps, 2)
    g = torch.zeros_like(q) if per_key else torch.zeros_like(beta)
    state = q.new_zeros(2, 2, 128, 32)
    k[:, ::2, :, 0] = 1
    beta[:, ::2] = 1
    v[:, ::2] = 0.375
    state[:, :, 1] = 6
    lengths = torch.tensor([steps, 3], device=q.device, dtype=torch.int32)
    fn = compiled_window(q.device) if compiled else decode_window

    def sample():
        torch.compiler.cudagraph_mark_step_begin()
        out = fn(q, k, v, g, beta, state, lengths, 1.0, rounding="zbsr")
        (dq,) = torch.autograd.grad(out.sum(), q)
        torch.testing.assert_close(dq[..., 0], out.sum(-1), rtol=0, atol=0)
        return out.detach().clone()

    out = sample()
    assert (out[:, 0] == 0.375).all()
    assert set(out[:, 1].unique().tolist()) == {0, 0.5}
    assert not torch.equal(out[0, 1], out[0, -2])
    assert not out[1, 3:].count_nonzero()
    teacher = decode_window(q.detach(), k, v, g, beta, state, lengths, 1.0, rounding=None)
    assert (teacher[0] == 0.375).all()
    # Warm up graph capture before simulating the RNG checkpoint boundary.
    sample()
    sample()
    rng = torch.cuda.get_rng_state()
    expected = sample()
    assert not torch.equal(expected, sample())
    torch.cuda.set_rng_state(rng)
    assert torch.equal(expected, sample())
