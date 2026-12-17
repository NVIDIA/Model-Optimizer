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


"""Solver integration checks; CBC spawns subprocesses, no GPU required."""

import copy
import json
import math
from fractions import Fraction
from hashlib import sha256

import pytest
from _test_utils.torch.mask_reuse import FIT, captures, checkpoint, solve

from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_benchmark import (
    assess_mask_reuse_benchmark_gates,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_compact import (
    calibrate_compact_mask_reuse_policy,
    load_compact_mask_reuse_captures,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_contracts import (
    required_skipped_tiles,
    threshold_pair_matches,
    validate_context_buckets,
    validate_manifest_counts,
)


@pytest.mark.parametrize("backend", ["highs", "cbc"])
def test_per_bucket_target_chooses_feasible_topology(tmp_path, backend):
    cp = checkpoint(tmp_path)
    rows = captures(cp, buckets=((129, 512, 256), (513, 4096, 1024)))
    for row in rows:
        for a, stats in row["anchor_stats_by_layer"].items():
            stats["retained_tiles"] = [
                row["eligible_tiles"]
                if a == "0" and row["invocation"]["sample_length"] == 256
                else 0
            ] * 2
            stats["dropped_mass"] = [0.01] * 2
        for by_anchor in row["consumer_candidates_by_layer"].values():
            for a, stats in by_anchor.items():
                stats["dropped_mass"] = [[0.001 if a == "0" else 0.01] * 2 for _ in range(2)]
    result = solve(tmp_path, cp, rows, 0.3, backend)
    assert result["anchors"] == [0, 1]
    assert all(
        b["bmm1_skip_objective"]["target_met"] for b in result["calibration_report"]["by_bucket"]
    )


def test_duplicate_source_and_layer_mismatch_fail_cleanly(tmp_path):
    cp = checkpoint(tmp_path)
    with pytest.raises(ValueError, match="full-attention"):
        solve(tmp_path, cp, captures(cp, layers=2), 0.1, "highs")
    rows = captures(cp)
    duplicate = copy.deepcopy(rows[0])
    duplicate["invocation"]["prompt_id"] += "-copy"
    with pytest.raises(ValueError, match="fingerprint"):
        solve(tmp_path, cp, [*rows, duplicate], 0.1, "highs")
    rows[1]["max_reuse_span"] = 1
    rows[1]["consumer_candidates_by_layer"]["2"].pop("0")
    with pytest.raises(ValueError, match="span"):
        solve(tmp_path, cp, rows, 0.1, "highs")


def test_decimal_target_and_one_ulp_threshold_contract():
    assert required_skipped_tiles(0.14, 50) == 7
    assert required_skipped_tiles(0.5, 2**61 + 1) == 2**60 + 1
    log2 = -7.123
    value = 2.0**log2
    adjacent = math.nextafter(value, math.inf)
    assert threshold_pair_matches(log2, adjacent)
    assert not threshold_pair_matches(log2, math.nextafter(adjacent, math.inf))


def test_touching_buckets_and_negative_manifest_counts_rejected():
    with pytest.raises(ValueError, match="non-overlapping"):
        validate_context_buckets([(129, 512), (512, 1024)])
    with pytest.raises(ValueError, match="nonnegative"):
        validate_manifest_counts(
            {
                "capture_count": 2,
                "candidate_cell_count": 4,
                "captures": [{"candidate_cell_count": -1}, {"candidate_cell_count": 5}],
            }
        )


@pytest.mark.timeout(120)
def test_94_layers_64_heads_bounded_ties(tmp_path):
    cp = checkpoint(tmp_path, layers=94, heads=64)
    rows = captures(cp, layers=94, heads=64, dense=True, span=1)
    result = solve(tmp_path, cp, rows, 0.0, "highs")
    assert result["anchors"] == list(range(0, 94, 2))
    assert result["bmm1_skip_objective"]["target_met"]
    assert all(
        len(v) == 64 for v in result["discovery_context_policies"][0]["fallback_heads"].values()
    )


@pytest.mark.parametrize("all_anchor", [False, True])
def test_discovery_captures_can_be_refit_without_recapture(tmp_path, all_anchor):
    cp = checkpoint(tmp_path)
    topology = solve(tmp_path, cp, captures(cp), 0.1, "highs")
    proposal = json.dumps(topology).encode()
    with pytest.raises(ValueError, match="refit"):
        assess_mask_reuse_benchmark_gates(
            proposal,
            expected_policy_sha256=sha256(proposal).hexdigest(),
            search_scope="joint_topology_and_donors",
            required_benchmarks=["task"],
            matched_scores={},
        )
    topology = {key: topology[key] for key in ("anchors", "nearest")}
    if all_anchor:
        topology = {"anchors": [0, 1, 2], "nearest": {"0": 0, "1": 1, "2": 2}}
    path = tmp_path / "captures.jsonl"
    policy = calibrate_compact_mask_reuse_policy(
        load_compact_mask_reuse_captures(path, topology=topology),
        topology=topology,
        vanilla_calibration=FIT,
        checkpoint_manifest=cp,
        evidence={
            "vanilla_fit_sha256": "a" * 64,
            "reuse_bundle_sha256": sha256(path.read_bytes()).hexdigest(),
        },
        target_bmm1_skip_ratio=0 if all_anchor else 0.1,
        reuse_dropped_mass_report_threshold=0.02,
    )
    assert policy["calibration_report"]["overall"]["bmm1_skip_objective"]["all_context_buckets_met"]
    assert policy["anchors"] == topology["anchors"]
    assert policy["provenance"]["input_capture_count"] == 2


def test_fixed_refit_respects_the_exact_band_for_small_losses(tmp_path):
    cp = checkpoint(tmp_path)
    rows = []
    # Two targets per prompt. The loss units cover two anchor heads and the
    # two possible donors for each of four consumer heads.
    unit = 5.913e-9
    for i, target, anchor, losses in (
        (0, 0.5, [9, 8], [[6, 7], [2, 14], [7, 19], [29, 30]]),
        (0, 0.7, [10, 13], [[31, 25], [3, 38], [38, 21], [30, 31]]),
        (1, 0.5, [25, 12], [[3, 9], [12, 28], [16, 5], [16, 1]]),
        (1, 0.7, [29, 26], [[17, 13], [35, 32], [27, 14], [17, 24]]),
    ):
        for row in captures(cp, buckets=((129, 2048, 1152),)):
            inv = row["invocation"]
            name = f"{inv['split']}-{i}"
            digest = sha256(name.encode()).hexdigest()
            log2 = target * math.log2(math.e) - math.log2(1152)
            inv.update(
                prompt_id=name,
                source_capture_sha256=digest,
                source_group_sha256=digest,
                target_sparsity_hex=target.hex(),
                threshold_log2_hex=log2.hex(),
                threshold_lambda_hex=(2.0**log2).hex(),
            )
            row["anchor_stats_by_layer"]["0"].update(
                retained_tiles=[20, 40] if target == 0.5 else [10, 30],
                dropped_mass=[v * unit for v in anchor],
            )
            for layer in (1, 2):
                row["consumer_candidates_by_layer"][str(layer)]["0"]["dropped_mass"] = [
                    [v * unit for v in pair] for pair in losses[2 * layer - 2 : 2 * layer]
                ]
            rows.append(row)
    rows.sort(key=lambda row: row["invocation"]["prompt_id"])
    path = tmp_path / "tiny.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    topology = {"anchors": [0], "nearest": {"0": 0, "1": 0, "2": 0}}
    result = calibrate_compact_mask_reuse_policy(
        load_compact_mask_reuse_captures(path, topology=topology),
        topology=topology,
        vanilla_calibration=FIT,
        checkpoint_manifest=cp,
        evidence={
            "vanilla_fit_sha256": "a" * 64,
            "reuse_bundle_sha256": sha256(path.read_bytes()).hexdigest(),
        },
        target_bmm1_skip_ratio=0.1,
        reuse_dropped_mass_report_threshold=0.02,
    )
    # At target 0.5, [donor 0, keep, donor 1, keep] saves 60 tiles out
    # of 540 and drops at most 45 units. This bounds any valid certificate.
    proof = result["calibration_report"]["by_bucket"][0]["selection_result"]
    assert proof["status"] == "within_tolerance"
    assert proof["risk_lower_bound"] <= 45 * unit / 6 + 1e-15
    assert float(Fraction(proof["worst_prompt_risk_exact"])) <= 45 * unit / 6 + 1e-7
