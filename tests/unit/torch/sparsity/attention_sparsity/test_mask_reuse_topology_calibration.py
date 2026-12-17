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

"""Tests for development-only mask-reuse topology discovery."""

import pulp
import pytest
from _test_utils.torch.mask_reuse import FIT, checkpoint, discovery_record, records, write_records

import modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_topology as topology
from modelopt.torch.sparsity.attention_sparsity.calibration import mask_reuse_solver
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse import (
    MaskReuseCalibrationError,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_solver import (
    MaskReuseSolverConfig,
    MaskReuseSolverError,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_topology import (
    calibrate_mask_reuse_topology,
)


def test_discovery_reader_rejects_missing_candidate_edge(tmp_path):
    path = tmp_path / "topology.jsonl"
    row = discovery_record("calibration", "cal-0", 0.5, "a" * 64)
    write_records(path, [row])
    source = topology.load_topology_discovery_captures(path)
    assert next(iter(source)).attention_layers == (0, 1, 2, 3)
    del row["consumer_candidates_by_layer"]["3"]["1"]
    write_records(path, [row])
    with pytest.raises(MaskReuseCalibrationError):
        list(source)


@pytest.fixture
def case(tmp_path):
    cp = checkpoint(tmp_path, layers=4)
    return cp, tmp_path / "topology.jsonl", records(discovery_record, cp.sha256)


def _select(case, target=0.3, *, fit=FIT, report_threshold=0.025, **options):
    cp, path, rows = case
    evidence = {
        "topology_discovery_capture_sha256": write_records(path, rows),
        "vanilla_fit_sha256": "a" * 64,
        "prompt_plan_sha256": "b" * 64,
    }
    if "anchor_dropped_mass_report_threshold" not in options:
        options["max_anchor_dropped_mass"] = 0.03
    return calibrate_mask_reuse_topology(
        path,
        vanilla_calibration=fit,
        checkpoint_manifest=cp,
        evidence=evidence,
        reuse_dropped_mass_report_threshold=report_threshold,
        target_bmm1_skip_ratio=target,
        **options,
    )


def test_unresolved_topology_does_not_export_a_dense_maximum(case, monkeypatch):
    def interrupted(problem, solver):
        problem.assignStatus(pulp.LpStatusNotSolved, pulp.LpSolutionIntegerFeasible)
        return pulp.LpStatusNotSolved

    monkeypatch.setattr(pulp.LpProblem, "solve", interrupted)
    with pytest.raises(MaskReuseSolverError, match="unresolved"):
        _select(case, solver_config=MaskReuseSolverConfig(backend="cbc"))


def test_unresolved_solver_keeps_a_priced_policy_within_the_bound(case, monkeypatch):
    def unresolved(self, problem, expression, phase):
        raise MaskReuseSolverError(f"unresolved calibration solve in {phase}", self.records)

    monkeypatch.setattr(mask_reuse_solver._SolverSession, "minimize", unresolved)
    # The priced relaxation supplies an exactly replayed policy and a bound on the optimum.
    result = _select(case)
    outcome = result["provenance"]["selection_result"]
    assert outcome["status"] == "feasible"
    assert result["bmm1_skip_objective"]["target_met"]
    assert result["anchors"] == [0, 2]
    # No optimum was proved, yet the bound places the policy within the risk tolerance.
    assert outcome["risk_certificate"] == "lower_bound"
    assert 0 <= outcome["risk_upper_bound"] - outcome["risk_lower_bound"] <= 1e-7
    assert outcome["risk_ceiling"] == pytest.approx(outcome["risk_lower_bound"] + 1e-7, abs=1e-12)


def test_joint_selector_recovers_anchor_placement_target_and_consumers(case):
    result = _select(case)
    assert result["anchors"] == [0, 2]
    assert result["nearest"] == {"0": 0, "1": 0, "2": 2, "3": 2}
    policy = result["discovery_context_policies"][0]
    assert policy["target_sparsity"] == 0.7
    assert policy["headmaps"] == {"1": [0, 0], "3": [0, 0]}
    assert policy["fallback_heads"] == {"1": [], "3": []}
    assert result["provenance"]["selection_split"] == "calibration"
    assert result["provenance"]["evaluation_split"] == "heldout"
    assert result["promotion_status"] == "topology_candidate_only"
    assert result["target_bmm1_skip_ratio"] == 0.3

    work = result["bmm1_skip_objective"]
    assert work["target_met"] and work["calibration_eligible_tiles"] == 24
    assert work["minimum_required_skipped_tiles"] == work["calibration_skipped_tiles"] == 8
    assert work["achieved"] == pytest.approx(1 / 3)


def test_unmet_target_returns_the_structural_maximum_policy(case):
    result = _select(case, 0.8)
    objective = result["bmm1_skip_objective"]
    assert objective["target_met"] is False
    assert objective["achieved"] == objective["maximum_pooled_skip_ratio"]
    assert objective["achieved"] < 0.8
    assert result["calibration_report"]["selection_status"] == (
        "target_bmm1_skip_ratio_unmet_maximum_feasible"
    )


@pytest.mark.parametrize("invalid", [True, -0.1, 1.1, float("nan")])
def test_target_bmm1_skip_ratio_rejects_invalid_values(case, invalid):
    with pytest.raises(MaskReuseCalibrationError, match="target_bmm1_skip_ratio"):
        _select(case, invalid)


def test_target_bmm1_skip_ratio_can_override_equal_bmm_cost(case):
    # Dense execution is cheaper here until both safe reuse edges are required.
    for row in case[2]:
        for layer, stats in row["anchor_stats_by_layer"].items():
            stats["retained_tiles"] = [2, 2] if layer in {"0", "2"} else [0, 0]
    assert _select(case, 0.0)["anchors"] == [0, 1, 2, 3]
    targeted = _select(case, 0.15)
    assert targeted["anchors"] == [0, 2]
    assert targeted["bmm1_skip_objective"]["achieved"] == pytest.approx(1 / 6)


def test_heldout_and_reporting_cannot_retune_the_policy(case):
    cp, path, _ = case
    base = _select(case)
    hostile = (cp, path, records(discovery_record, cp.sha256, hostile_heldout=True))
    for other in (_select(hostile), _select(case, report_threshold=0.001)):
        for key in ("anchors", "nearest", "discovery_context_policies"):
            assert base[key] == other[key]
        assert (
            other["calibration_report"]["overall"]["reuse_heldout"][
                "report_threshold_exceedance_count"
            ]
            == 4
        )


def test_selector_uses_exact_fallback_for_unneeded_higher_risk_heads(case):
    for capture in case[2]:
        low = capture["invocation"]["target_sparsity_hex"] == (0.5).hex()
        if low:
            for stats in capture["anchor_stats_by_layer"].values():
                stats["retained_tiles"] = [3, 3]
        consumers = capture["consumer_candidates_by_layer"]
        for candidates in consumers.values():
            for stats in candidates.values():
                stats["dropped_mass"] = [[0.0001 if low else 0.8] * 2] * 2
        if not low:
            consumers["1"]["0"]["dropped_mass"] = [[0.001] * 2, [0.1] * 2]
            consumers["3"]["2"]["dropped_mass"] = [[0.002] * 2, [0.2] * 2]
    result = _select(case, 0.1)
    policy = result["discovery_context_policies"][0]
    assert result["anchors"] == [0, 2]
    assert policy["fallback_heads"] == {"1": [1], "3": [1]}
    assert result["bmm1_skip_objective"]["achieved"] == pytest.approx(1 / 6)
    objective = result["reuse_selection_objective"]
    assert objective["hard_maximum"] is None
    assert objective["optimization"] == ["minimum_worst_prompt"]
    assert objective["worst_development_prompt_model_wide_dropped_mass"] == pytest.approx(0.003 / 8)


def test_candidate_discovery_accepts_historical_fit_without_observed_bounds(case):
    result = _select(case, fit={"formula": FIT["formula"], "prefill": {"a": 1.0, "b": 1.0}})
    assert result["provenance"]["vanilla_fit_bounds_available"] is False
    assert result["promotion_status"] == "topology_candidate_only"
