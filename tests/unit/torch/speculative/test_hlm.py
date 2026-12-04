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

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from modelopt.torch.speculative.hlm import (
    HierarchicalRouter,
    balanced_spherical_kmeans,
    export_hlm_draft,
    hierarchical_distillation_loss,
    token_ordering_from_token_to_cluster,
    token_to_cluster_from_token_ordering,
    validate_hlm_draft,
)

VOCAB, HIDDEN, CLUSTERS = 64, 16, 8


def _clustered_head(seed=0):
    """An LM head whose rows form CLUSTERS tight, well-separated groups."""
    gen = torch.Generator().manual_seed(seed)
    directions = torch.nn.functional.normalize(torch.randn(CLUSTERS, HIDDEN, generator=gen), dim=-1)
    true_cluster = torch.randperm(VOCAB, generator=gen) % CLUSTERS
    weight = 4 * directions[true_cluster] + 0.05 * torch.randn(VOCAB, HIDDEN, generator=gen)
    return weight, true_cluster


def _same_partition(a, b):
    """Two cluster labelings agree up to renaming of the clusters."""
    pairs = set(zip(a.tolist(), b.tolist()))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


def test_token_ordering_round_trip():
    token_to_cluster = torch.arange(VOCAB) % CLUSTERS
    ordering = token_ordering_from_token_to_cluster(token_to_cluster)
    # Reshaped as vLLM reshapes it, row c holds exactly cluster c's tokens.
    for cluster, row in enumerate(ordering.view(CLUSTERS, -1)):
        assert torch.all(token_to_cluster[row] == cluster)
    assert torch.equal(token_to_cluster_from_token_ordering(ordering, CLUSTERS), token_to_cluster)


def test_unequal_clusters_rejected():
    with pytest.raises(ValueError, match="equal-sized"):
        token_ordering_from_token_to_cluster(torch.tensor([0, 0, 0, 1]))


def test_kmeans_recovers_planted_clusters_with_equal_sizes():
    weight, true_cluster = _clustered_head()
    ordering, history = balanced_spherical_kmeans(weight, CLUSTERS, iterations=10, top_m=CLUSTERS)
    found = token_to_cluster_from_token_ordering(ordering, CLUSTERS)
    assert torch.all(torch.bincount(found) == VOCAB // CLUSTERS)
    assert _same_partition(found, true_cluster)
    assert history[-1]["fallback_tokens"] == 0


def test_kmeans_rejects_indivisible_vocab():
    with pytest.raises(ValueError, match="divisible"):
        balanced_spherical_kmeans(torch.randn(10, 4), 3)


def test_init_from_lm_head_is_cluster_mean():
    weight, _ = _clustered_head()
    ordering, _ = balanced_spherical_kmeans(weight, CLUSTERS, top_m=CLUSTERS)
    router = HierarchicalRouter(ordering, CLUSTERS, HIDDEN)
    router.init_from_lm_head(weight)
    for cluster, tokens in enumerate(ordering.view(CLUSTERS, -1)):
        torch.testing.assert_close(router.centroids.weight[cluster], weight[tokens].mean(0))


def test_teacher_mass_is_complete_at_full_top_k():
    weight, _ = _clustered_head()
    router = HierarchicalRouter(
        token_ordering_from_token_to_cluster(torch.arange(VOCAB) % CLUSTERS), CLUSTERS, HIDDEN
    )
    _, metrics = hierarchical_distillation_loss(
        router, torch.randn(32, HIDDEN), weight, top_ks=(CLUSTERS,)
    )
    # Selecting every cluster must keep all mass and always contain the argmax.
    assert metrics[f"argmax_recall@{CLUSTERS}"] == 1.0
    torch.testing.assert_close(metrics[f"mass@{CLUSTERS}"], torch.tensor(1.0))


def test_training_raises_recall_on_a_random_clustering():
    """Fitting matters most when clustering and hidden states disagree with init."""
    torch.manual_seed(0)
    weight = torch.randn(VOCAB, HIDDEN)
    # An arbitrary clustering: cluster means are poor routers, so init alone is weak.
    router = HierarchicalRouter(
        token_ordering_from_token_to_cluster(torch.randperm(VOCAB) % CLUSTERS), CLUSTERS, HIDDEN
    )
    router.init_from_lm_head(weight)
    train, held_out = torch.randn(4096, HIDDEN), torch.randn(1024, HIDDEN)

    def held_out_metrics():
        loss, metrics = hierarchical_distillation_loss(router, held_out, weight, top_ks=(1,))
        return float(loss), float(metrics["argmax_recall@1"])

    loss_before, recall_before = held_out_metrics()
    optimizer = torch.optim.Adam(router.parameters(), lr=0.05)
    for _ in range(200):
        loss, _ = hierarchical_distillation_loss(router, train, weight)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    loss_after, recall_after = held_out_metrics()
    # A linear router cannot carve random clusters exactly, so the ceiling is low;
    # across seeds 0-5 held-out loss fell 12-22% and recall rose 4-8 points.
    assert loss_after < 0.9 * loss_before
    assert recall_after > recall_before


def test_lm_head_receives_no_gradient():
    weight = torch.randn(VOCAB, HIDDEN, requires_grad=True)
    router = HierarchicalRouter(
        token_ordering_from_token_to_cluster(torch.arange(VOCAB) % CLUSTERS), CLUSTERS, HIDDEN
    )
    loss, _ = hierarchical_distillation_loss(router, torch.randn(8, HIDDEN), weight)
    loss.backward()
    assert weight.grad is None
    assert router.centroids.weight.grad is not None


def _fake_target(path, vocab=VOCAB, hidden=HIDDEN):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"vocab_size": vocab, "hidden_size": hidden}))
    save_file(
        {"mtp.layers.0.w": torch.ones(2, 2), "backbone.w": torch.ones(3)},
        path / "model-00001-of-00002.safetensors",
    )
    save_file(
        {"lm_head.weight": torch.ones(vocab, hidden)}, path / "model-00002-of-00002.safetensors"
    )
    (path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "mtp.layers.0.w": "model-00001-of-00002.safetensors",
                    "backbone.w": "model-00001-of-00002.safetensors",
                    "lm_head.weight": "model-00002-of-00002.safetensors",
                }
            }
        )
    )


def test_export_writes_vllm_contract(tmp_path):
    _fake_target(tmp_path / "target")
    ordering = token_ordering_from_token_to_cluster(torch.arange(VOCAB) % CLUSTERS)
    router = HierarchicalRouter(ordering, CLUSTERS, HIDDEN)
    out = export_hlm_draft(
        router, tmp_path / "target", tmp_path / "draft", top_k=2, weight_prefixes=("mtp.",)
    )

    config = json.loads((out / "config.json").read_text())
    assert config["use_ordered_embeddings"] is True
    assert config["num_centroids"] == CLUSTERS
    assert config["centroid_intermediate_top_k"] == 2
    tensors = load_file(out / "model.safetensors")
    # Only the MTP layers and the router; never the backbone or the dense head.
    assert set(tensors) == {
        "mtp.layers.0.w",
        "masked_embedding.centroids.weight",
        "masked_embedding.token_ordering",
    }
    assert tensors["masked_embedding.token_ordering"].dtype == torch.long
    assert torch.equal(tensors["masked_embedding.token_ordering"], ordering)


def test_export_rejects_vocab_mismatch(tmp_path):
    _fake_target(tmp_path / "target", vocab=VOCAB * 2)
    router = HierarchicalRouter(
        token_ordering_from_token_to_cluster(torch.arange(VOCAB) % CLUSTERS), CLUSTERS, HIDDEN
    )
    with pytest.raises(ValueError, match="vocab_size"):
        export_hlm_draft(router, tmp_path / "target", tmp_path / "draft", top_k=2)


def test_validate_rejects_non_permutation(tmp_path):
    _fake_target(tmp_path / "target")
    router = HierarchicalRouter(
        token_ordering_from_token_to_cluster(torch.arange(VOCAB) % CLUSTERS), CLUSTERS, HIDDEN
    )
    out = export_hlm_draft(router, tmp_path / "target", tmp_path / "draft", top_k=2)
    tensors = load_file(out / "model.safetensors")
    tensors["masked_embedding.token_ordering"][0] = 1  # duplicate id
    save_file(tensors, out / "model.safetensors")
    with pytest.raises(ValueError, match="permutation"):
        validate_hlm_draft(out)
