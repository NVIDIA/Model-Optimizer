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

"""Tests of the tree re-scorer head on steps a model-free backend records."""

import numpy as np
import pytest
import torch
from _test_utils.torch.speculative.tree import TREE, BigramBackend, record_bigram_steps

from modelopt.torch.speculative.tree_decoding import tree_generate
from modelopt.torch.speculative.tree_head import TreeHead, node_targets


def test_head_starts_at_the_drafters_logprobs():
    torch.manual_seed(0)
    head = TreeHead(16, 24, 5, num_candidates=8, rank=8, mlp_dim=16).eval()
    lp = torch.randn(3, 5, 40).log_softmax(-1).topk(8, -1).values
    ids = torch.stack([torch.randperm(40)[:8] for _ in range(15)]).view(3, 5, 8)
    with torch.no_grad():
        scores, none = head(
            ids, lp, torch.tensor([1, 2, 3]), torch.randn(40, 16), torch.randn(3, 5, 24)
        )
    assert scores.shape == (3, 5, 9, 8) and none.shape == (3, 5, 9)
    torch.testing.assert_close(scores, lp[:, :, None, :].expand_as(scores), atol=1e-5, rtol=0)
    torch.testing.assert_close(none.exp() + scores.exp().sum(-1), torch.ones_like(none))


def test_node_targets_are_the_verifiers_conditionals(tmp_path):
    """Per node, by a direct walk: the verifier's probabilities of the node's candidate children
    and of the rest, weighted by the probability that S&M reaches the node."""
    record_bigram_steps(tmp_path, requests=12, length=40)
    with np.load(tmp_path / "steps_00000.npz") as z:
        steps = {k: z[k] for k in z.files}
    ids = steps["draft_ids"][..., :8].astype(np.int64)
    row, slot, q, w = node_targets(
        ids, steps["tree_tokens"], steps["tree_parents"], steps["node_ids"], steps["node_logprobs"]
    )

    def prob(i, node, token):
        hits = steps["node_ids"][i, node] == token
        return float(np.exp(steps["node_logprobs"][i, node][hits]).sum())

    checked = 0
    for i in range(0, len(ids), 7):
        tokens, parents = steps["tree_tokens"][i].tolist(), steps["tree_parents"][i].tolist()
        depth, reach = [0], [1.0]
        for t in range(1, len(tokens)):
            if parents[t] < 0:
                break
            depth.append(depth[parents[t]] + 1)
            reach.append(reach[parents[t]] * prob(i, parents[t], tokens[t]))
        for t, d in enumerate(depth):
            own = 8 if t == 0 else ids[i, d - 1].tolist().index(tokens[t])
            if d == ids.shape[1]:
                assert row[i, t] == -1
                continue
            assert (row[i, t], slot[i, t]) == (d, own)
            children = [prob(i, t, c) for c in ids[i, d].tolist()]
            np.testing.assert_allclose(q[i, t, :8], children, rtol=1e-6, atol=1e-9)
            assert q[i, t, 8] == pytest.approx(max(0.0, 1 - sum(children)), abs=1e-6)
            assert w[i, t] == pytest.approx(reach[t], rel=1e-5)
            checked += 1
    assert checked > 100


def test_decoding_refuses_a_head_of_another_backend():
    backend = BigramBackend()
    head = TreeHead(8, 12, 5, num_candidates=TREE["candidates"], rank=8, backend="other").eval()
    with pytest.raises(ValueError):
        tree_generate(backend, torch.tensor([1, 2]), 5, seed=0, head=head, **TREE)
    head.backend = backend.name  # all that differs from the refused call
    tree_generate(backend, torch.tensor([1, 2]), 5, seed=0, head=head, **TREE)
