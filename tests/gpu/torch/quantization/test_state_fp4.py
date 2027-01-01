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

"""Independent checks of the two recurrent-state rounding policies."""

import pytest
import torch

from modelopt.torch.kernels.quantization.linear_attention.state_fp4 import state_fp4_cache_qdq_


def test_norm_cache_graph_tracks_live_slots():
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
    # Distinct slot and head magnitudes expose accidental batch reductions.
    factors = factors * block.new_tensor([1, 16, 0.5, 4, 0.125])[:, None, None, None]
    factors = factors * block.new_tensor([1, 8])[None, :, None, None]
    original = block * factors
    cache = original.clone()
    live = torch.tensor([-1, 0, 1, 3, 5], dtype=torch.int32, device="cuda")
    state_fp4_cache_qdq_(cache, live, "rne_norm")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state_fp4_cache_qdq_(cache, live, "rne_norm")
    for slots in ((1, 3), (2, 4)):
        cache.copy_(original)
        live.copy_(torch.tensor([-1, 0, *slots, 5], dtype=torch.int32, device="cuda"))
        graph.replay()
        expected = original.clone()
        expected[list(slots)] = codes * (block.norm() / codes.norm()) * factors[list(slots)]
        torch.testing.assert_close(cache, expected, atol=0, rtol=2e-6)


def test_zbsr_probabilities_and_graph_replay():
    # Exercise every E2M1 bin at 25%, 50% and 75% of its width, at both signs.
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    lo, hi = grid[:-1], grid[1:]
    frac = grid.new_tensor([0.25, 0.5, 0.75])
    probes = (lo[:, None] + (hi - lo)[:, None] * frac).flatten()
    block = torch.nn.functional.pad(torch.cat([grid, probes, -probes]), (0, 14)).repeat(2)
    scales = grid.new_tensor([0.125, 4.0]).view(1, 2, 1, 1)
    scales = (
        scales
        * torch.exp2(torch.arange(-16, 17, device="cuda", dtype=grid.dtype))[:, None, None, None]
    )
    initial = (block * scales).expand(33, 2, 128, 128).contiguous()
    cache = initial.clone()
    slots = torch.arange(33, dtype=torch.int32, device="cuda")
    state_fp4_cache_qdq_(cache, slots, "zbsr")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state_fp4_cache_qdq_(cache, slots, "zbsr")
    previous = None
    for _ in range(2):
        cache.copy_(initial)
        graph.replay()
        assert torch.equal(cache[0], initial[0])
        rows = (cache[1:] / scales[1:]).reshape(-1, 64)
        assert (rows[:, :8] == grid).all()
        y = rows[:, 8:50].reshape(-1, 2, 7, 3) * grid.new_tensor([1, -1])[:, None, None]
        assert ((y == lo[:, None]) | (y == hi[:, None])).all()
        assert (y[..., 0] == lo).all()
        rates = (y == hi[:, None]).float().mean(0)
        torch.testing.assert_close(
            rates, grid.new_tensor([0, 0.5, 0.75]).expand_as(rates), rtol=0, atol=0.025
        )
        assert previous is None or not torch.equal(y, previous)
        previous = y


def test_norm_cache_preserves_extreme_finite_rows():
    # Compare in float64 so the reference itself cannot overflow or underflow.
    block = torch.linspace(-6, 6, 128, device="cuda", dtype=torch.float32)
    sizes = block.new_tensor([0, 2.0**-124, 2.0**-80, 1, 2.0**64, 2.0**125])
    original = (sizes[:, None] * block).expand(2, 2, -1, -1).contiguous()
    original[1, 1] = sizes[:, None]
    cache = original.clone()
    state_fp4_cache_qdq_(cache, torch.tensor([1], device="cuda"), "rne_norm")
    assert torch.isfinite(cache).all()
    torch.testing.assert_close(cache[0], original[0], rtol=0, atol=0)
    torch.testing.assert_close(
        cache[1].double().norm(dim=-1), original[1].double().norm(dim=-1), rtol=2e-6, atol=0
    )


@pytest.mark.parametrize("rounding", ["rne_norm", "zbsr"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_cache_keeps_corrupted_states_visible(rounding, bad):
    cache = torch.randn(2, 2, 16, 128, device="cuda")
    cache[1, 0, 3, 5] = bad
    state_fp4_cache_qdq_(cache, torch.tensor([1], device="cuda"), rounding)
    assert not cache[1, 0, 3, 5].isfinite()
    # Other rows have their own scale and stay valid.
    cache[1, 0, 3] = 0
    assert cache.isfinite().all()
