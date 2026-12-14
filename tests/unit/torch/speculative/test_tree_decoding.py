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

"""Tests of tree decoding on a model-free backend whose verifier's stream is known exactly."""

import heapq
import itertools

import numpy as np
import pytest
import torch
from _test_utils.torch.speculative.tree import (
    TREE,
    BigramBackend,
    RandomHead,
    bigram_stream,
    record_bigram_steps,
)

from modelopt.torch.speculative.tree_decoding import (
    _bf16_bits,
    _uniform,
    accepted_depth,
    build_trees,
    gumbel_noise,
    node_tokens,
    sample_and_match,
    stock_scores,
    tree_generate,
    truncate_probs,
)


@pytest.mark.parametrize(
    ("seed", "key", "token", "u"),
    [
        # From the reference serving stack's noise (murmur3 of seed, key and token).
        (0, 0, 0, 0.5047119855880737),
        (1234, 4095, 30, 0.5566487908363342),
        (2**40 + 7, 123456, 131071, 0.9179456830024719),
        (987654321, 17, 5, 0.2120259553194046),
    ],
)
def test_noise_is_the_serving_stacks(seed, key, token, u):
    assert float(_uniform(seed, torch.tensor(key), token + 1)[token]) == u
    assert float(gumbel_noise(seed, torch.tensor(key), token + 1)[token]) == pytest.approx(
        -np.log(-np.log1p(-u)), rel=1e-6
    )


def test_sample_and_match_draws_the_processed_distribution():
    """Over positions, S&M samples the verifier's distribution at the temperature, cut by top-k
    and top-p."""
    logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0, -3.0])
    draws = sample_and_match(
        logits.expand(20000, 6), torch.arange(20000), 7, 0.8, top_k=5, top_p=0.9
    )
    want = truncate_probs(torch.softmax(logits / 0.8, -1), 5, 0.9)
    got = torch.bincount(draws, minlength=6) / len(draws)
    assert (got - want).abs().max() < 0.012
    assert got[want == 0].sum() == 0
    assert int(sample_and_match(logits, torch.tensor(7), 3, 0.0)) == 0  # greedy at temperature 0


def _heap_trees(scores, n_nodes):
    """Reference best-first builder: a heap of (-path score, push counter)."""
    depth, slots, k = scores.shape
    rank, parent, node_depth = [k], [-1], [0]
    path_score = [0.0]
    heap, counter = [], itertools.count()

    def offer(node):
        d = node_depth[node]
        if d < depth:
            for c in range(k):
                score = path_score[node] + float(scores[d, rank[node], c])
                heapq.heappush(heap, (-score, next(counter), node, c, score))

    offer(0)
    while heap and len(rank) < n_nodes:
        _, _, node, c, score = heapq.heappop(heap)
        if score == -float("inf"):
            break
        rank.append(c), parent.append(node), node_depth.append(node_depth[node] + 1)
        path_score.append(score)
        offer(len(rank) - 1)
    return rank, parent, node_depth


@pytest.mark.parametrize("coarse", [False, True])
def test_build_trees_pops_as_a_heap(coarse):
    """Ties, frequent with coarse scores, go to the earliest offered child, as in a heap."""
    torch.manual_seed(0)
    scores = torch.randn(64, 5, 7, 6, dtype=torch.float64).log_softmax(-1)
    if coarse:
        scores = scores.round(decimals=0)
    rank, parent, depth = build_trees(scores, 12)
    for b in range(len(scores)):
        want = _heap_trees(scores[b], 12)
        assert (rank[b].tolist(), parent[b].tolist(), depth[b].tolist()) == want


def test_build_trees_stops_on_a_dry_frontier():
    scores = stock_scores(torch.randn(1, 2, 4).sort(-1, descending=True).values, 1)
    rank, parent, depth = build_trees(scores, 5)
    assert depth[0].tolist() == [0, 1, 2, -1, -1]
    assert parent[0].tolist() == [-1, 0, 1, -1, -1]


def test_accepted_depth_follows_the_committed_stream():
    # root 5 -> 7 -> 8 and root 5 -> 6 -> 9
    tokens = torch.tensor([[5, 7, 6, 8, 9]] * 4)
    parents = torch.tensor([[-1, 0, 0, 1, 2]] * 4)
    window = torch.tensor([[7, 8, 1], [6, 9, 2], [6, 8, 0], [7, 8, 1]])
    n_known = torch.tensor([3, 3, 3, 1])
    assert accepted_depth(tokens, parents, window, n_known).tolist() == [2, 2, 1, 1]


def test_tree_decoding_is_lossless():
    """Any trees decode the verifier's own stream, greedy or sampled, and stop where it stops: at
    a root, whose step drafts nothing, as chain decoding counts it, or inside a step.

    The toy's verify rows past a branch's end are NaN, so reading one would break the stream.
    """
    backend, prompt = BigramBackend(), [3, 1, 4]
    greedy = tree_generate(backend, torch.tensor(prompt), 40, seed=0, temperature=0, **TREE)
    assert greedy.tokens == bigram_stream(backend, prompt, 40, 0, temperature=0)
    sampling = {"temperature": 1.0, "top_p": 0.95}
    want = bigram_stream(backend, prompt, 60, 5, **sampling)
    stock = tree_generate(backend, torch.tensor(prompt), 40, seed=5, **sampling, **TREE)
    head = RandomHead(TREE["candidates"], backend.max_depth)
    scored = tree_generate(backend, torch.tensor(prompt), 40, seed=5, head=head, **sampling, **TREE)
    for out in (stock, scored):
        assert out.tokens == want[:40]
        assert len(out.stream) > 40 and out.stream == want[: len(out.stream)]
        assert max(out.block_tokens) >= 2
    # Up to a stop, stock trees decode as above, with roots at these indices of the stream.
    roots = set(itertools.accumulate(stock.block_tokens, initial=0))
    first = {}
    for i, token in enumerate(want[:40]):
        first.setdefault(token, i)
    for at_root in (True, False):
        stop = next(token for token, i in first.items() if i and (i in roots) == at_root)
        out = tree_generate(
            backend, torch.tensor(prompt), 40, seed=5, stop_token_ids=(stop,), **sampling, **TREE
        )
        assert out.tokens == want[: first[stop]] and out.stream == want[: first[stop] + 1]
        assert (out.block_tokens[-1] == 0) == at_root


def test_recorded_steps_replay_exactly(tmp_path):
    """The recorded trees rebuild from the recorded candidates, and replaying them against the
    recorded streams accepts what decoding accepted."""
    backend, generations = record_bigram_steps(tmp_path, requests=8, length=40, chunk_steps=40)
    for out in generations:  # a step per draft pass: the one after a stopping root drafts nothing
        assert len(out.steps) == len(out.block_tokens) - (out.block_tokens[-1] == 0)
    chunks = sorted(tmp_path.glob("steps_*[0-9].npz"))
    assert len(chunks) > 1
    steps, hidden = {}, []
    for chunk in chunks:
        with np.load(chunk) as z:
            for key in z.files:
                steps.setdefault(key, []).append(z[key])
        hidden.append(np.load(chunk.with_name(f"{chunk.stem}_hidden.npy")))
    steps = {k: torch.as_tensor(np.concatenate(v)) for k, v in steps.items()}
    hidden = np.concatenate(hidden)
    assert hidden.dtype == np.uint16
    for i in range(0, len(hidden), 17):  # the BF16 bits of the rows that drafted the step
        assert np.array_equal(hidden[i], _bf16_bits(backend.draft(int(steps["root"][i]), 5)[1]))
    ids, lp = steps["draft_ids"][..., :8].long(), steps["draft_logprobs"][..., :8]
    rank, parent, depth = build_trees(stock_scores(lp, 4), 8)
    tokens = node_tokens(ids, steps["root"], rank, depth)
    assert torch.equal(tokens, steps["tree_tokens"].long())
    assert torch.equal(parent, steps["tree_parents"].long())
    accepted = accepted_depth(tokens, parent, steps["window"].long(), steps["n_known"].long())
    complete = steps["n_known"] == 5
    assert complete.sum() > 50
    assert torch.equal(accepted[complete], steps["accepted"][complete].long())
    # The verifier's distribution at each node is the one S&M sampled, its kept tokens first.
    assert (steps["node_logprobs"][..., 0] <= 0).all()
