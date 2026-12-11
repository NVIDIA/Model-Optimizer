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

"""Multi-step router training for the hierarchical LM head."""

import pytest
import torch

from modelopt.torch.speculative.hlm import (
    HierarchicalRouter,
    hierarchical_distillation_loss,
    token_ordering_from_token_to_cluster,
)

VOCAB, HIDDEN, CLUSTERS = 64, 16, 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_training_raises_recall_on_a_random_clustering():
    """Fitting matters most when clustering and hidden states disagree with init."""
    torch.manual_seed(0)
    device = "cuda"
    weight = torch.randn(VOCAB, HIDDEN, device=device)
    # An arbitrary clustering: cluster means are poor routers, so init alone is weak.
    router = HierarchicalRouter(
        token_ordering_from_token_to_cluster(torch.randperm(VOCAB) % CLUSTERS), CLUSTERS, HIDDEN
    )
    router.to(device)
    router.init_from_lm_head(weight)
    train = torch.randn(4096, HIDDEN, device=device)
    held_out = torch.randn(1024, HIDDEN, device=device)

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
