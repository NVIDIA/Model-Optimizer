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

"""Tests for streaming compact-capture policy selection."""

import json
import math
from hashlib import sha256

import numpy as np
import pytest
from _test_utils.torch.mask_reuse import FIT, checkpoint, compact_record, records, write_records

from modelopt.torch.sparsity.attention_sparsity.calibration import (
    assess_mask_reuse_benchmark_gates,
    mask_reuse_compact,
    mask_reuse_solver,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse import (
    MaskReuseCalibrationError,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_compact import (
    calibrate_compact_mask_reuse_policy,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_solver import (
    MaskReuseSolverError,
)

_TOPOLOGY = {"anchors": [0], "nearest": {"0": 0, "1": 0}}


def _inputs(cp, path, rows, *, target=0.1, topology=_TOPOLOGY):
    evidence = {
        key + "_sha256": sha256(key.encode()).hexdigest()
        for key in (
            "calibration_plan",
            "family_registry",
            "vanilla_fit",
            "grouped_fit",
            "outer_report",
        )
    }
    evidence["reuse_bundle_sha256"] = write_records(path, rows)
    return {
        "vanilla_calibration": FIT,
        "checkpoint_manifest": cp,
        "topology": topology,
        "evidence": evidence,
        "reuse_dropped_mass_report_threshold": 0.02,
        "target_bmm1_skip_ratio": target,
    }


@pytest.fixture
def case(tmp_path):
    cp = checkpoint(tmp_path, layers=2)
    return cp, tmp_path / "compact.jsonl", records(compact_record, cp.sha256)


def test_compact_capture_reader_verifies_each_record(tmp_path):
    path = tmp_path / "capture.jsonl"
    rows = records(compact_record, "a" * 64)
    digest = write_records(path, rows)
    source = mask_reuse_compact.load_compact_mask_reuse_captures(path)
    assert source.sha256() == digest
    assert [row.prompt_id for row in source] == [row["invocation"]["prompt_id"] for row in rows]
    with path.open("a") as handle:
        handle.write("{}\n")
    with pytest.raises(MaskReuseCalibrationError):
        list(source)


def test_anchor_inclusive_objective_and_legacy_cap_are_explicit_variants(case):
    cp, path, rows = case
    for row in rows:
        low = row["invocation"]["target_sparsity_hex"] == (0.5).hex()
        row["anchor_stats_by_layer"]["0"]["dropped_mass"] = [0.4 if low else 0.41] * 2
    kwargs = _inputs(cp, path, rows)
    current = calibrate_compact_mask_reuse_policy(
        path, anchor_dropped_mass_report_threshold=0.02, **kwargs
    )
    permissive_report = calibrate_compact_mask_reuse_policy(
        path, anchor_dropped_mass_report_threshold=0.9, **kwargs
    )
    legacy = calibrate_compact_mask_reuse_policy(path, max_anchor_dropped_mass=0.03, **kwargs)
    assert current["objective_variant"] == "anchor_inclusive_v1"
    assert current["context_policies"] == permissive_report["context_policies"]
    assert current["calibration_report"]["by_bucket"][0]["risk_selection_objective"][
        "worst_development_prompt_model_wide_total_dropped_mass"
    ] == pytest.approx((0.8 + 0.002) / 4)
    assert legacy["objective_variant"] == "legacy_anchor_cap_v1"
    assert legacy["context_policies"][0]["exact"] is True
    assert (
        current["calibration_report"]["overall"]["anchor_calibration"][
            "report_threshold_exceedance_count"
        ]
        == 1
    )
    with pytest.raises(MaskReuseCalibrationError, match="choose the legacy"):
        calibrate_compact_mask_reuse_policy(
            path, max_anchor_dropped_mass=0.03, anchor_dropped_mass_report_threshold=0.02, **kwargs
        )


@pytest.mark.parametrize(
    "invalid", ["geometry", "checkpoint", "overlap", "digest", "eligible", "retained", "loss"]
)
def test_reject_inconsistent_captures(tmp_path, invalid):
    cp = checkpoint(tmp_path, layers=3 if invalid == "geometry" else 2)
    rows = records(compact_record, cp.sha256)
    if invalid == "checkpoint":
        rows[0]["invocation"]["checkpoint_manifest_sha256"] = "0" * 64
    elif invalid == "overlap":
        for row in rows:
            row["invocation"]["source_group_sha256"] = "a" * 64
    elif invalid == "eligible":
        rows[0]["eligible_tiles"] = 4
    elif invalid == "retained":
        rows[1]["anchor_stats_by_layer"]["0"]["retained_tiles"][0] = 3
    elif invalid == "loss":
        rows[1]["consumer_layers"]["1"]["dropped_mass"][0][0] = 0.0
    path = tmp_path / "inputs.jsonl"
    kwargs = _inputs(cp, path, rows)
    if invalid == "digest":
        kwargs["evidence"]["reuse_bundle_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        calibrate_compact_mask_reuse_policy(path, **kwargs)


def test_compact_selector_rejects_file_changed_during_evaluation(case, monkeypatch):
    cp, path, rows = case
    kwargs = _inputs(cp, path, rows)
    real_evaluation_pass = mask_reuse_compact._evaluation_pass

    def mutate_after_evaluation(*args, **kwargs):
        result = real_evaluation_pass(*args, **kwargs)
        with path.open("ab") as handle:
            handle.write(b"\n")
        return result

    monkeypatch.setattr(mask_reuse_compact, "_evaluation_pass", mutate_after_evaluation)

    with pytest.raises(MaskReuseCalibrationError, match="changed during calibration"):
        calibrate_compact_mask_reuse_policy(path, **kwargs)


def test_selector_meets_bmm1_target_before_minimizing_reuse_risk(tmp_path):
    cp = checkpoint(tmp_path, layers=3)
    path = tmp_path / "compact.jsonl"
    rows = records(compact_record, cp.sha256)
    for row in rows:
        low = row["invocation"]["target_sparsity_hex"] == (0.5).hex()
        anchors = row["anchor_stats_by_layer"]
        for key, kept in (("0", [1, 3] if low else [0, 2]), ("2", [3, 3] if low else [0, 0])):
            anchors[key] = {"retained_tiles": kept, "dropped_mass": [0.001 if low else 0.002] * 2}
        if not low:
            row["consumer_layers"]["1"]["dropped_mass"] = [[0.03, 0.01]] * 2
    args = _inputs(
        cp,
        path,
        rows,
        target=0.25,
        topology={"anchors": [0, 2], "nearest": {"0": 0, "1": 0, "2": 2}},
    )
    candidate = calibrate_compact_mask_reuse_policy(path, max_anchor_dropped_mass=0.03, **args)
    assert candidate["context_policies"][0]["target_sparsity"] == 0.7
    frontier = candidate["calibration_report"]["by_bucket"][0]["target_sparsity_frontier"]
    assert [row["target_bmm1_skip_ratio_feasible"] for row in frontier] == [False, True]
    assert frontier[1]["combined_tile_cost"] == 2


def test_cost_pass_spends_one_shared_risk_band_across_targets(case):
    cp, path, captures = case
    for row in captures:
        expensive = float.fromhex(row["invocation"]["target_sparsity_hex"]) == 0.5
        row["anchor_stats_by_layer"]["0"]["dropped_mass"] = [0.0 if expensive else 8e-8] * 2
        row["consumer_layers"]["1"]["dropped_mass"] = [[0.0 if expensive else 1.6e-7] * 2] * 2

    result = calibrate_compact_mask_reuse_policy(path, **_inputs(cp, path, captures, target=0.05))
    row = result["calibration_report"]["by_bucket"][0]
    chosen = next(
        t
        for t in row["target_sparsity_frontier"]
        if t["target_sparsity"] == row["selected_target_sparsity"]
    )
    # The 0.5 target costs 13. At 0.7 one reused head costs 11;
    # reusing both costs 7 but exceeds the single shared ceiling.
    assert (chosen["target_sparsity"], chosen["combined_tile_cost"]) == (0.7, 11)
    assert row["fallback_head_count"] == 1


def test_benchmark_replays_sub_ulp_winner_and_gates_quality(case):
    cp, path, captures = case
    # Both targets qualify under the same risk ceiling. The cheaper target wins.
    for row in captures:
        target = float.fromhex(row["invocation"]["target_sparsity_hex"])
        row["anchor_stats_by_layer"]["0"]["dropped_mass"] = [0.5, 0.5]
        diff = 2**-60 if target == 0.5 else 2**-59
        row["consumer_layers"]["1"]["dropped_mass"] = [[diff, diff], [diff, diff]]

    kwargs = _inputs(cp, path, captures, target=0.05)
    kwargs["source_provenance"] = {
        "capture_scope": "whole_prefill",
        "whole_prefill_plan_sha256": "b" * 64,
        "capture_manifest_sha256": "c" * 64,
        "coverage_ranges": [[129, 512]],
    }
    candidate = calibrate_compact_mask_reuse_policy(path, **kwargs)
    assert candidate["context_policies"][0]["target_sparsity"] == 0.7
    assert candidate["context_policies"][0]["fallback_heads"] == {"1": []}
    proof = candidate["calibration_report"]["by_bucket"][0]["selection_result"]
    assert proof["status"] == "within_tolerance"
    assert proof["worst_prompt_risk_exact"] == f"{2**58 + 1}/{2**60}"
    candidate_bytes = json.dumps(candidate).encode()
    digest = sha256(candidate_bytes).hexdigest()
    common = {"evaluation_sha256": "a" * 64, "checkpoint_manifest_sha256": cp.sha256}
    pair = {
        "candidate": dict(common, accuracy_percent=79.1, policy_sha256=digest),
        "dense": dict(common, accuracy_percent=80.1, attention_mode="dense"),
    }
    gate = {
        "expected_policy_sha256": digest,
        "search_scope": proof["scope"],
        "required_benchmarks": ["AA-LCR"],
        "matched_scores": {"AA-LCR": pair},
    }
    assert assess_mask_reuse_benchmark_gates(candidate_bytes, **gate)["selection_and_accuracy_pass"]
    for field in ("whole_prefill_plan_sha256", "capture_manifest_sha256", "coverage_ranges"):
        source = dict(candidate["provenance"]["source"])
        del source[field]
        with pytest.raises(ValueError):
            calibrate_compact_mask_reuse_policy(path, **(kwargs | {"source_provenance": source}))
    # A range ending in a native-dense chunk must not vanish from qualification.
    source = dict(candidate["provenance"]["source"], coverage_ranges=[[129, 512], [513, 1024]])
    with pytest.raises(ValueError, match="planned context ranges"):
        calibrate_compact_mask_reuse_policy(path, **(kwargs | {"source_provenance": source}))
    incomplete = json.dumps({**candidate, "provenance": {"source": source}}).encode()
    digest_incomplete = sha256(incomplete).hexdigest()
    incomplete_gate = gate | {
        "expected_policy_sha256": digest_incomplete,
        "matched_scores": {
            "AA-LCR": {
                "candidate": dict(pair["candidate"], policy_sha256=digest_incomplete),
                "dense": pair["dense"],
            }
        },
    }
    assert not assess_mask_reuse_benchmark_gates(incomplete, **incomplete_gate)[
        "selection_and_accuracy_pass"
    ]
    assert not assess_mask_reuse_benchmark_gates(
        candidate_bytes, **(gate | {"search_scope": "joint_topology_and_donors"})
    )["selection_and_accuracy_pass"]
    assert not assess_mask_reuse_benchmark_gates(
        candidate_bytes, **(gate | {"required_benchmarks": ["AA-LCR", "HLE"]})
    )["selection_and_accuracy_pass"]
    pair["candidate"]["accuracy_percent"] = 79.099
    assert not assess_mask_reuse_benchmark_gates(candidate_bytes, **gate)[
        "selection_and_accuracy_pass"
    ]
    pair["candidate"]["policy_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="unmatched"):
        assess_mask_reuse_benchmark_gates(candidate_bytes, **gate)
    bad_prior = {**candidate, "checkpoint_manifest_sha256": "c" * 64}
    with pytest.raises(MaskReuseCalibrationError, match="prior candidate"):
        calibrate_compact_mask_reuse_policy(path, previous_candidate=bad_prior, **kwargs)
    unmet = calibrate_compact_mask_reuse_policy(path, **(kwargs | {"target_bmm1_skip_ratio": 1}))
    assert not unmet["calibration_report"]["overall"]["bmm1_skip_objective"][
        "all_context_buckets_met"
    ]


def _layered_captures(checkpoint_sha256, seed, heads=3):
    """Two anchors with two reuse layers each: random tiles and dropped mass that grow with the target."""
    rng = np.random.default_rng(seed)
    captures = []
    for split, prompt in (*(("calibration", f"cal-{i}") for i in range(3)), ("heldout", "held-0")):
        tiles = rng.integers(4, 9, size=(2, heads))
        anchor = rng.uniform(0.001, 0.01, size=(2, heads))
        reuse = rng.uniform(0.001, 0.05, size=(4, heads, heads))
        for target in (0.5, 0.7):
            capture = compact_record(split, prompt, target, checkpoint_sha256)
            geometry = {"q_tokens": 512, "kv_tokens": 512, "q_start_tokens": 0}
            log2 = math.log2(1.0) + target * math.log2(math.e) - math.log2(512)
            capture["invocation"].update(
                sample_length=512,
                expected_geometry=geometry,
                threshold_log2_hex=log2.hex(),
                threshold_lambda_hex=(2.0**log2).hex(),
            )
            capture.update(geometry=geometry, global_num_heads=heads, eligible_tiles=10)
            capture["anchor_stats_by_layer"] = {
                str(3 * i): {
                    "retained_tiles": tiles[i].tolist(),
                    "dropped_mass": anchor[i].tolist(),
                }
                for i in range(2)
            }
            capture["consumer_layers"] = {
                str(layer): {"anchor_layer": 3 * (i // 2), "dropped_mass": reuse[i].tolist()}
                for i, layer in enumerate((1, 2, 4, 5))
            }
            captures.append(capture)
            tiles = tiles - rng.integers(0, 3, size=tiles.shape)
            anchor = anchor + rng.uniform(0, 0.01, size=anchor.shape)
            reuse = reuse + rng.uniform(0, 0.05, size=reuse.shape)
    return captures


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reduced_refit_keeps_the_optimum_and_bounds_an_unresolved_run(tmp_path, monkeypatch, seed):
    pytest.importorskip("highspy")
    cp = checkpoint(tmp_path, layers=6, heads=3)
    path = tmp_path / "layered.jsonl"

    kwargs = _inputs(
        cp,
        path,
        _layered_captures(cp.sha256, seed),
        target=0.3,
        topology={"anchors": [0, 3], "nearest": {str(k): 3 * (k // 3) for k in range(6)}},
    )

    def refit():
        return calibrate_compact_mask_reuse_policy(path, **kwargs)["calibration_report"][
            "by_bucket"
        ][0]

    def risk(row):
        return row["risk_selection_objective"][
            "worst_development_prompt_model_wide_total_dropped_mass"
        ]

    def cost(row):
        return next(
            t["combined_tile_cost"]
            for t in row["target_sparsity_frontier"]
            if t["target_sparsity"] == row["selected_target_sparsity"]
        )

    reduced = refit()
    with monkeypatch.context() as patch:
        patch.setattr(mask_reuse_compact, "_PRICE_REDUCTION", False)
        full = refit()
    # Both answers are the cheapest policy within the same risk tolerance.
    for row in (reduced, full):
        assert row["selection_result"]["status"] == "within_tolerance"
    assert risk(reduced) == pytest.approx(risk(full), abs=1e-7)
    assert (reduced["selected_target_sparsity"], cost(reduced)) == (
        full["selected_target_sparsity"],
        cost(full),
    )

    def unresolved(self, problem, expression, phase):
        raise MaskReuseSolverError(f"unresolved calibration solve in {phase}", self.records)

    monkeypatch.setattr(mask_reuse_solver._SolverSession, "minimize", unresolved)
    # No solve finishes, yet the priced policy meets the target and its bound holds.
    outcome = (timed_out := refit())["selection_result"]
    assert outcome["status"] == "feasible"
    assert timed_out["bmm1_skip_objective"]["target_met"]
    assert outcome["risk_lower_bound"] <= risk(full) <= outcome["risk_upper_bound"] + 1e-7
