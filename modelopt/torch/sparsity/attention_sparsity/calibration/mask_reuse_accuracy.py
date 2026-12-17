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

"""Refit a frozen mask-reuse layout under per-head accuracy constraints."""

import json
import math
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .checkpoint_manifest import stable_file_sha256
from .mask_reuse import (
    MaskReuseCalibrationError,
    _integer,
    _normalize_topology,
    _number,
    _validate_donor_head_mode,
    _validate_shared_prefix_provenance,
    canonical_prefill_threshold_scale_factor,
)
from .mask_reuse_compact import _reject_duplicate_json_keys
from .mask_reuse_contracts import _eligible_tiles
from .mask_reuse_topology import TopologyDiscoveryCapture, load_topology_discovery_captures

__all__ = ["protect_mask_reuse", "refit_mask_reuse_for_accuracy"]

_BAND = 8192
_PPM = 1_000_000


class _HeadMap:
    """Accumulate costs for one range without storing a matrix per prompt."""

    def __init__(self, heads: int, consumers: dict[int, int], same_index: bool):
        self.consumers = consumers
        self.loss = np.zeros((len(consumers), heads, heads))
        self.allowed = np.ones(self.loss.shape, dtype=bool)
        if same_index:
            self.allowed[:] = np.eye(heads, dtype=bool)
        self.savings = np.zeros((len(consumers), heads), dtype=np.int64)
        self.max_ppm: dict[int, np.ndarray] = {}

    def observe(self, row: TopologyDiscoveryCapture, absolute: float, excess: float) -> None:
        index = (row.geometry["kv_tokens"] - 1) // _BAND
        if index not in self.max_ppm:
            self.max_ppm[index] = np.zeros_like(self.savings)
        rates = self.max_ppm[index]
        stats = row.anchor_stats_by_layer
        for i, (layer, anchor) in enumerate(self.consumers.items()):
            candidates = row.consumer_candidates_by_layer[layer]
            if anchor not in candidates:
                raise MaskReuseCalibrationError("donor is outside the captured reuse span")
            mass = np.asarray(candidates[anchor])
            own = np.asarray(stats[layer].dropped_mass)
            self.allowed[i] &= (mass <= absolute) & (mass - own[:, None] <= excess)
            self.loss[i] += mass
            eligible = row.eligible_tiles
            skipped = eligible - np.asarray(stats[anchor].retained_tiles)
            self.savings[i] += skipped
            ppm = (skipped * _PPM + eligible - 1) // eligible
            np.maximum(rates[i], ppm, out=rates[i])

    def export(
        self, lo: int, hi: int, target: float
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        savings = np.where(self.allowed, self.savings[:, None, :], 0)
        best = savings.max(axis=-1, keepdims=True)
        # Break equal savings by lower mean loss, then donor index. With no
        # savings use all tiles, even if a donor would meet both limits.
        possible = self.allowed & (savings == best)
        donors = np.argmin(np.where(possible, self.loss, np.inf), axis=-1)
        fallback = best[..., 0] == 0
        names = list(map(str, self.consumers))
        context = {
            "min_kv_tokens": lo,
            "max_kv_tokens": hi,
            "target_sparsity": target,
            "headmaps": dict(zip(names, donors.tolist(), strict=True)),
            "fallback_heads": dict(
                zip(names, [np.flatnonzero(row).tolist() for row in fallback], strict=True)
            ),
        }
        bands = []
        while lo <= hi:
            index = (lo - 1) // _BAND
            end = min(hi, (index + 1) * _BAND)
            limits = np.zeros_like(self.savings)
            if index in self.max_ppm:
                limits = np.take_along_axis(self.max_ppm[index], donors, axis=1)
                limits[fallback] = 0
            bands.append(
                {"lo": lo, "hi": end, "ppm": dict(zip(names, limits.tolist(), strict=True))}
            )
            lo = end + 1
        return context, bands


def refit_mask_reuse_for_accuracy(
    policy_bytes: bytes,
    discovery_captures: str | Path,
    *,
    through: int = 32768,
    max_loss: float = 0.10,
    max_excess: float = 0.01,
) -> dict[str, Any]:
    """Fit experimental replacement maps and skip limits for an existing schema-v3 candidate.

    Use the same whole-prefill discovery JSONL that supplied the fixed-topology refit.
    The result applies only to the returned intervals of the pinned parent. The parent
    keeps its thresholds, anchors, exact ranges and dense decode. Its work target and
    quality results do not apply to the replacement maps.
    """
    through = _integer(through, "through", minimum=1)
    max_loss = _number(max_loss, "max_loss", minimum=0, maximum=1)
    max_excess = _number(max_excess, "max_excess", minimum=0, maximum=1)
    parent = json.loads(policy_bytes, object_pairs_hook=_reject_duplicate_json_keys)
    if (
        not isinstance(parent, dict)
        or parent.get("version") != 3
        or parent.get("promotion_status") != "candidate_only"
        or parent.get("deployment_geometry_validated") is not False
        or parent.get("phase") != "prefill"
        or parent.get("decode") != {"mode": "dense"}
    ):
        raise MaskReuseCalibrationError(
            "expected a candidate-only prefill policy with dense decode"
        )
    provenance = parent["provenance"]
    source_info = provenance.get("source", {})
    _validate_shared_prefix_provenance(True, source_info)
    mode = provenance.get("candidate_restrictions", {}).get("donor_head_mode", "calibrated")
    _validate_donor_head_mode(mode)
    _, nearest = _normalize_topology({k: parent[k] for k in ("anchors", "nearest")})
    consumers = {k: a for k, a in nearest.items() if k != a}
    if not consumers:
        raise MaskReuseCalibrationError("the layout has no consumer layers")
    source = load_topology_discovery_captures(discovery_captures)
    digest = stable_file_sha256(source.path, label="discovery captures")
    if parent["evidence"]["reuse_bundle_sha256"] != digest:
        raise MaskReuseCalibrationError("discovery captures differ from the refit input")
    fit_params = canonical_prefill_threshold_scale_factor(parent)
    data = source.validated_dataset(fit=fit_params, allow_same_group_prefixes=True)
    contexts = parent["context_policies"]
    ranges = tuple((p["min_kv_tokens"], p["max_kv_tokens"]) for p in contexts)
    if (
        data.model != parent["model"]
        or data.checkpoint_manifest_sha256 != parent["checkpoint_manifest_sha256"]
        or data.global_num_heads != parent["global_num_heads"]
        or data.attention_layers != tuple(nearest)
        or ranges != data.buckets
        or any(hi is None for _, hi in ranges)
    ):
        raise MaskReuseCalibrationError("candidate does not match the capture layout or checkpoint")

    scale = fit_params["prefill"]
    assert isinstance(scale, dict)
    selected = {}
    starts = {}
    for bucket, context in zip(ranges, contexts, strict=True):
        if context.get("exact") or bucket[0] > through:
            continue
        target = context["target_sparsity"]
        if target not in data.menus[bucket]:
            raise MaskReuseCalibrationError("uncaptured target sparsity")
        # A threshold >= 1 uses exact attention, even inside a sparse range.
        first_sparse = math.floor(scale["a"] * math.exp(scale["b"] * target)) + 1
        if first_sparse <= min(bucket[1], through):
            selected[bucket] = target
            starts[bucket] = max(bucket[0], first_sparse)
    if not selected:
        raise MaskReuseCalibrationError("no sparse range intersects the requested prefix")

    fits = {b: _HeadMap(data.global_num_heads, consumers, mode == "same_index") for b in selected}
    for row in source:
        if row.split == "calibration" and selected.get(row.bucket) == row.target_sparsity:
            fits[row.bucket].observe(row, max_loss, max_excess)
    if stable_file_sha256(source.path, label="discovery captures") != digest:
        raise MaskReuseCalibrationError("discovery captures changed during refit")

    replacements = []
    limits = []
    for bucket, fit in fits.items():
        context, bands = fit.export(starts[bucket], min(bucket[1], through), selected[bucket])
        replacements.append(context)
        limits.extend(bands)
    return {
        "parent_policy_sha256": sha256(policy_bytes).hexdigest(),
        "capture_sha256": digest,
        "through": through,
        "limits": {"max_loss": max_loss, "max_excess": max_excess},
        "context_policies": replacements,
        "skip_limits": limits,
    }


def protect_mask_reuse(
    keep: torch.Tensor,
    *,
    q_tokens: int,
    kv_tokens: int,
    skip_limit_ppm: torch.Tensor | None = None,
    protect_query_tokens: int = 256,
) -> torch.Tensor:
    """Return a private keep mask for one prefill layer in an accuracy reference.

    Pass an anchor's raw mask for its own attention. Publish the original mask to
    consumers. For consumers, pass the remapped mask after static fallback and the
    band's per-head limits. Limits apply before protecting the trailing query tiles.
    The reference uses one sequence, 128-token tiles and all heads on one device.
    """
    q = _integer(q_tokens, "q_tokens", minimum=1)
    kv = _integer(kv_tokens, "kv_tokens", minimum=q)
    tail = _integer(protect_query_tokens, "protect_query_tokens", minimum=0)
    if q > _BAND or (kv - q) % 128:
        raise MaskReuseCalibrationError("expected an aligned prefill chunk of at most 8192 tokens")
    rows, cols = (q + 127) // 128, (kv + 127) // 128
    if (
        keep.ndim not in (3, 4)
        or (keep.ndim == 4 and keep.shape[0] != 1)
        or not keep.shape[-3]
        or keep.shape[-2:] != (rows, cols)
        or keep.dtype not in (torch.bool, torch.int8, torch.uint8)
    ):
        raise MaskReuseCalibrationError("expected a single-sequence tile mask aligned to the input")
    causal = torch.ones((rows, cols), device=keep.device, dtype=torch.bool).tril_(cols - rows)
    if skip_limit_ppm is None:
        result = keep.clone()
    else:
        if (
            skip_limit_ppm.shape != (keep.shape[-3],)
            or skip_limit_ppm.dtype != torch.int64
            or skip_limit_ppm.device != keep.device
        ):
            raise MaskReuseCalibrationError(
                "expected an int64 skip limit per head on the mask device"
            )
        eligible = _eligible_tiles({"q_tokens": q, "q_start_tokens": kv - q})
        # Promote the per-head counts for the ppm comparison, avoiding an int64 copy of every tile.
        dtype = torch.int32 if eligible <= torch.iinfo(torch.int32).max else torch.int64
        skipped = ((keep == 0) & causal).sum(dim=(-2, -1), dtype=dtype).long()
        # Invalid limits also force all-keep without a device-to-host synchronization.
        invalid = (skip_limit_ppm < 0) | (skip_limit_ppm > _PPM)
        guard = invalid | (skipped * _PPM > eligible * skip_limit_ppm)
        result = keep.masked_fill(guard[..., None, None] & causal, 1)
    if tail:
        start = max(0, q - tail) // 128
        result[..., start:, :].masked_fill_(causal[start:], 1)
    return result
