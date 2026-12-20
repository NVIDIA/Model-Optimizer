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

"""Balanced spherical k-means over the rows of a dense LM head.

The hierarchical head scores clusters, then only the token rows of the selected
clusters. vLLM stores the clustering as ``token_ordering``: a vocabulary
permutation that, reshaped to ``[num_clusters, vocab_size // num_clusters]``,
lists each cluster's token ids. Clusters must therefore be exactly equal-sized,
which plain k-means does not give; assignment here is a capacity-constrained
greedy over each token's ``top_m`` nearest centres.
"""

import torch

__all__ = [
    "balanced_spherical_kmeans",
    "token_ordering_from_token_to_cluster",
    "token_to_cluster_from_token_ordering",
    "validate_token_ordering",
]


def _normalize_rows(x: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def validate_token_ordering(token_ordering: torch.Tensor, num_clusters: int) -> torch.Tensor:
    """Check ``token_ordering`` against the contract vLLM enforces at load time."""
    if token_ordering.ndim != 1:
        raise ValueError(f"token_ordering must be 1-D, got shape {tuple(token_ordering.shape)}")
    if token_ordering.dtype != torch.long:
        raise ValueError(f"token_ordering must be int64, got {token_ordering.dtype}")
    vocab_size = token_ordering.numel()
    if num_clusters <= 0 or vocab_size % num_clusters:
        raise ValueError(f"vocab_size={vocab_size} is not divisible by num_clusters={num_clusters}")
    expected = torch.arange(vocab_size, device=token_ordering.device)
    if not torch.equal(token_ordering.sort().values, expected):
        raise ValueError("token_ordering must be a permutation of the vocabulary")
    return token_ordering


def token_ordering_from_token_to_cluster(token_to_cluster: torch.Tensor) -> torch.Tensor:
    """Group token ids by cluster; within a cluster, ids stay ascending."""
    token_to_cluster = token_to_cluster.detach().cpu().long()
    num_clusters = int(token_to_cluster.max()) + 1
    counts = torch.bincount(token_to_cluster, minlength=num_clusters)
    if not torch.all(counts == counts[0]):
        raise ValueError("clusters must be equal-sized")
    # A stable sort on cluster id is exactly "group by cluster, keep token order".
    ordering = torch.sort(token_to_cluster, stable=True).indices
    return validate_token_ordering(ordering, num_clusters)


def token_to_cluster_from_token_ordering(
    token_ordering: torch.Tensor, num_clusters: int
) -> torch.Tensor:
    """Inverse of :func:`token_ordering_from_token_to_cluster`."""
    validate_token_ordering(token_ordering, num_clusters)
    cluster_size = token_ordering.numel() // num_clusters
    token_to_cluster = torch.empty_like(token_ordering)
    token_to_cluster[token_ordering] = torch.arange(
        token_ordering.numel(), device=token_ordering.device
    ).div(cluster_size, rounding_mode="floor")
    return token_to_cluster


def _balanced_assign(
    x: torch.Tensor, centers: torch.Tensor, top_m: int, batch_size: int
) -> tuple[torch.Tensor, int]:
    """Assign every row to a centre with exactly ``n / num_clusters`` rows per centre.

    Candidate (row, centre) pairs are taken from each row's ``top_m`` nearest
    centres and accepted in descending similarity while the centre has room.
    Rows left over once all their candidates are full fill the remaining slots
    in index order; the count is returned so callers can see when ``top_m`` is
    too small for the capacity constraint.
    """
    n, num_clusters = x.shape[0], centers.shape[0]
    capacity = n // num_clusters
    top_m = min(top_m, num_clusters)

    scores = torch.empty(n, top_m, dtype=torch.float32)
    ids = torch.empty(n, top_m, dtype=torch.long)
    for start in range(0, n, batch_size):
        values, indices = torch.topk(x[start : start + batch_size] @ centers.T, k=top_m, dim=1)
        scores[start : start + batch_size] = values.float().cpu()
        ids[start : start + batch_size] = indices.cpu()

    labels = [-1] * n
    remaining = [capacity] * num_clusters
    flat_ids = ids.reshape(-1).tolist()
    assigned = 0
    for flat in torch.argsort(scores.reshape(-1), descending=True).tolist():
        row = flat // top_m
        if labels[row] != -1:
            continue
        cluster = flat_ids[flat]
        if remaining[cluster] == 0:
            continue
        labels[row] = cluster
        remaining[cluster] -= 1
        assigned += 1

    leftovers = [row for row, label in enumerate(labels) if label == -1]
    slots = [cluster for cluster, count in enumerate(remaining) for _ in range(count)]
    for row, cluster in zip(leftovers, slots, strict=True):
        labels[row] = cluster
    return torch.tensor(labels, dtype=torch.long), len(leftovers)


def _centers_from_labels(x: torch.Tensor, labels: torch.Tensor, num_clusters: int) -> torch.Tensor:
    sums = torch.zeros(num_clusters, x.shape[1], device=x.device, dtype=torch.float32)
    sums.index_add_(0, labels.to(x.device), x.float())
    # Clusters are equal-sized by construction, so the mean's denominator is a
    # constant and normalisation alone gives the spherical centre.
    return _normalize_rows(sums)


def balanced_spherical_kmeans(
    weight: torch.Tensor,
    num_clusters: int,
    *,
    iterations: int = 8,
    top_m: int = 128,
    batch_size: int = 2048,
    seed: int = 0,
    center: bool = True,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, list[dict]]:
    """Cluster LM-head rows into ``num_clusters`` equal-sized groups by cosine similarity.

    Args:
        weight: Dense LM-head weight, ``[vocab_size, hidden_size]``.
        num_clusters: Number of clusters; must divide ``vocab_size``.
        iterations: Lloyd iterations after the initial assignment.
        top_m: Candidate centres considered per token during balanced assignment.
        batch_size: Rows scored against the centres at a time.
        seed: Seed for choosing the initial centres among the token rows.
        center: Subtract the mean row before normalising. LM-head rows share a
            large common component that otherwise dominates cosine similarity.
        device: Where similarity search runs.

    Returns:
        ``(token_ordering, history)``: the vLLM-format vocabulary permutation and
        one diagnostics dict per assignment pass.
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be [vocab_size, hidden_size], got {tuple(weight.shape)}")
    vocab_size = weight.shape[0]
    if num_clusters <= 0 or vocab_size % num_clusters:
        raise ValueError(f"vocab_size={vocab_size} is not divisible by num_clusters={num_clusters}")
    if iterations < 0:
        raise ValueError("iterations must be non-negative")

    x = weight.detach().to(device=device, dtype=torch.float32)
    if center:
        x = x - x.mean(dim=0, keepdim=True)
    x = _normalize_rows(x)

    generator = torch.Generator().manual_seed(seed)
    centers = x[torch.randperm(vocab_size, generator=generator)[:num_clusters].to(x.device)]

    history: list[dict] = []
    previous = None
    for iteration in range(iterations + 1):
        labels, fallback = _balanced_assign(x, centers, top_m, batch_size)
        assigned_centers = centers[labels.to(x.device)]
        record = {
            "iteration": iteration,
            "mean_assigned_cosine": float((x * assigned_centers).sum(-1).mean()),
            "fallback_tokens": fallback,
        }
        if previous is not None:
            record["changed_fraction"] = float((labels != previous).float().mean())
        history.append(record)
        if iteration == iterations:
            break
        centers = _centers_from_labels(x, labels, num_clusters)
        previous = labels

    return token_ordering_from_token_to_cluster(labels), history
