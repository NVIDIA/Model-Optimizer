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

"""Cluster router for a hierarchical LM head, and its distillation loss.

At serving time the router scores ``num_clusters`` learned vectors against the
draft hidden state, keeps the top-K clusters, and the frozen LM head scores only
those clusters' tokens. Training fits the router to the frozen dense head it
replaces, so the teacher needs no data beyond the hidden state itself: its
logits are ``hidden @ lm_head_weight.T``.

Parameter and buffer names match vLLM's ``HierarchicalLMHead`` so that the state
dict exports under ``masked_embedding.`` without renaming.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .clustering import token_to_cluster_from_token_ordering, validate_token_ordering

__all__ = ["HierarchicalRouter", "hierarchical_distillation_loss"]


class HierarchicalRouter(nn.Module):
    """Learned cluster vectors over a fixed, equal-sized vocabulary clustering."""

    def __init__(self, token_ordering: torch.Tensor, num_clusters: int, hidden_size: int) -> None:
        """Create a router for a clustering given in vLLM's ``token_ordering`` form."""
        super().__init__()
        token_ordering = validate_token_ordering(token_ordering.detach().cpu().long(), num_clusters)
        self.num_clusters = num_clusters
        self.vocab_size = token_ordering.numel()
        self.centroids = nn.Linear(hidden_size, num_clusters, bias=False)
        self.register_buffer("token_ordering", token_ordering)
        # Derived, so not saved: the exported contract carries token_ordering only.
        self.register_buffer(
            "token_to_cluster",
            token_to_cluster_from_token_ordering(token_ordering, num_clusters),
            persistent=False,
        )
        self.register_load_state_dict_post_hook(_rebuild_token_to_cluster)

    @torch.no_grad()
    def init_from_lm_head(self, lm_head_weight: torch.Tensor) -> None:
        """Start each cluster vector at the mean of its tokens' LM-head rows.

        A cluster's mean row scores the hidden states that favour its tokens, so
        routing is already reasonable before any training step.
        """
        weight = lm_head_weight[: self.vocab_size].to(self.centroids.weight)
        sums = torch.zeros_like(self.centroids.weight).index_add_(
            0, self.token_to_cluster.to(weight.device), weight
        )
        self.centroids.weight.copy_(sums / (self.vocab_size // self.num_clusters))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Cluster logits, ``[num_tokens, num_clusters]``."""
        return self.centroids(hidden_states)


def _rebuild_token_to_cluster(router: HierarchicalRouter, incompatible_keys) -> None:
    """Re-derive the cluster lookup after a load replaced ``token_ordering``.

    Without this, a state dict from a router with another partition would update
    the ordering and centroids but leave the loss scoring the old partition.
    """
    with torch.no_grad():
        router.token_to_cluster.copy_(
            token_to_cluster_from_token_ordering(router.token_ordering, router.num_clusters)
        )


def hierarchical_distillation_loss(
    router: HierarchicalRouter,
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_ks: tuple[int, ...] = (),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """KL from the dense head's cluster distribution to the router's.

    The teacher distribution over clusters is the dense softmax summed within
    each cluster, which is exactly the probability mass a top-K selection keeps
    or loses.

    Args:
        router: The router being trained.
        hidden_states: Draft-head inputs, ``[num_tokens, hidden_size]``.
        lm_head_weight: The frozen dense head, ``[>=vocab_size, hidden_size]``.
        temperature: Softens both distributions; the loss is rescaled by its square.
        top_ks: Selection sizes to report diagnostics for.

    Returns:
        ``(loss, metrics)``. For each ``k`` in ``top_ks``, ``metrics`` holds
        ``argmax_recall@k`` (how often the dense argmax lands in a selected
        cluster, i.e. how often top-K reproduces greedy drafting) and
        ``mass@k`` (dense probability mass inside the selected clusters).
    """
    with torch.no_grad():
        teacher_logits = hidden_states.float() @ lm_head_weight[: router.vocab_size].float().T
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        token_to_cluster = router.token_to_cluster.to(hidden_states.device)
        teacher_cluster_probs = torch.zeros(
            hidden_states.shape[0], router.num_clusters, device=hidden_states.device
        ).index_add_(1, token_to_cluster, teacher_probs)

    student_logits = router(hidden_states).float()
    loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        teacher_cluster_probs,
        reduction="batchmean",
    ) * (temperature**2)

    metrics = {"loss": loss.detach()}
    if top_ks:
        with torch.no_grad():
            argmax_cluster = token_to_cluster[teacher_logits.argmax(dim=-1)]
            selected = student_logits.topk(max(top_ks), dim=-1).indices
            for k in top_ks:
                metrics[f"argmax_recall@{k}"] = (
                    (selected[:, :k] == argmax_cluster[:, None]).any(-1).float().mean()
                )
                metrics[f"mass@{k}"] = (
                    teacher_cluster_probs.gather(1, selected[:, :k]).sum(-1).mean()
                )
    return loss, metrics
