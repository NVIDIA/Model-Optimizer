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

"""Guarded refit using the same discovery data as a fixed-topology calibration."""

import json
from hashlib import sha256

import pytest
import torch
from _test_utils.torch.mask_reuse import FIT, captures, checkpoint

from modelopt.torch.sparsity.attention_sparsity.calibration import (
    MaskReuseCalibrationError,
    calibrate_compact_mask_reuse_policy,
    load_compact_mask_reuse_captures,
    protect_mask_reuse,
    refit_mask_reuse_for_accuracy,
)


def test_guarded_refit_preserves_topology_and_uses_only_calibration_rows(tmp_path):
    cp = checkpoint(tmp_path, layer_types=["full_attention", "linear_attention", "full_attention"])
    path = tmp_path / "discovery.jsonl"
    train, held = captures(cp, layers=2, buckets=((129, 32768, 256),))
    train["anchor_stats_by_layer"]["0"]["retained_tiles"] = [1, 2]
    train["anchor_stats_by_layer"]["1"]["dropped_mass"] = [0.01, 0.10]
    train["consumer_candidates_by_layer"]["1"]["0"]["dropped_mass"] = [
        [0.03, 0.015],  # The best saving exceeds the head's own loss by too much.
        [0.105, 0.11],  # Both donors exceed the absolute limit.
    ]
    # An adverse held-out observation cannot veto donor 1 or relax its skip limit.
    held["consumer_candidates_by_layer"] = {"1": {"0": {"dropped_mass": [[0.0, 0.9], [0.0, 0.0]]}}}
    held["anchor_stats_by_layer"] = {
        **held["anchor_stats_by_layer"],
        "0": {"retained_tiles": [1, 1], "dropped_mass": [0.0, 0.0]},
    }
    # A linear layer between the two attention layers does not extend the reuse span.
    for row in (train, held):
        row["attention_layers"] = [0, 2]
        for key in ("anchor_stats_by_layer", "consumer_candidates_by_layer"):
            row[key]["2"] = row[key].pop("1")
    path.write_text("".join(json.dumps(row) + "\n" for row in (train, held)))
    topology = {"anchors": [0], "nearest": {"0": 0, "2": 0}}
    parent = calibrate_compact_mask_reuse_policy(
        load_compact_mask_reuse_captures(path, topology=topology, discovery_span=1),
        vanilla_calibration=FIT,
        topology=topology,
        checkpoint_manifest=cp,
        source_provenance={
            "capture_scope": "whole_prefill",
            "whole_prefill_plan_sha256": "b" * 64,
            "capture_manifest_sha256": "c" * 64,
            "coverage_ranges": [[129, 32768]],
        },
        evidence={
            "reuse_bundle_sha256": sha256(path.read_bytes()).hexdigest(),
            "vanilla_fit_sha256": "a" * 64,
        },
        anchor_dropped_mass_report_threshold=0.02,
        reuse_dropped_mass_report_threshold=0.02,
        target_bmm1_skip_ratio=0.1,
    )
    payload = json.dumps(parent).encode()
    overlay = refit_mask_reuse_for_accuracy(payload, path, through=12345)
    assert overlay["parent_policy_sha256"] == sha256(payload).hexdigest()
    assert overlay["context_policies"] == [
        {
            "min_kv_tokens": 129,
            "max_kv_tokens": 12345,
            "target_sparsity": 0.5,
            "headmaps": {"2": [1, 0]},
            "fallback_heads": {"2": [1]},
        }
    ]
    assert overlay["skip_limits"] == [
        {"lo": 129, "hi": 8192, "ppm": {"2": [333334, 0]}},
        {"lo": 8193, "hi": 12345, "ppm": {"2": [0, 0]}},
    ]
    assert "calibration_report" not in overlay and "target_bmm1_skip_ratio" not in overlay

    parent["provenance"]["candidate_restrictions"] = {"donor_head_mode": "same_index"}
    same_index = refit_mask_reuse_for_accuracy(json.dumps(parent).encode(), path)
    assert same_index["context_policies"][0]["fallback_heads"] == {"2": [0, 1]}

    # Captures are pinned even when the new bytes describe valid records.
    path.write_text(path.read_text() + "\n")
    with pytest.raises(MaskReuseCalibrationError):
        refit_mask_reuse_for_accuracy(payload, path)


def test_guard_checks_raw_causal_fraction_before_rounding_the_protected_tail():
    # 513 queries after a 128-token prefix. The five query rows have 2..6
    # causal blocks, and only the last three rows touch the protected tail.
    keep = torch.ones((1, 2, 5, 6), dtype=torch.int8).tril(diagonal=1)
    keep[..., 0] = 0
    original = keep.clone()
    options = {"q_tokens": 513, "kv_tokens": 641}
    anchor = protect_mask_reuse(keep, **options)
    consumer = protect_mask_reuse(keep, skip_limit_ppm=torch.tensor([250000, 249999]), **options)
    expected = torch.ones_like(keep).tril(diagonal=1)
    assert torch.equal(consumer[:, 1], expected[:, 1])
    expected[:, :, :2, 0] = 0
    assert torch.equal(consumer[:, 0], expected[:, 0])
    assert torch.equal(anchor, expected)
    assert torch.equal(keep, original)

    with pytest.raises(MaskReuseCalibrationError):
        protect_mask_reuse(keep, q_tokens=513, kv_tokens=640)
