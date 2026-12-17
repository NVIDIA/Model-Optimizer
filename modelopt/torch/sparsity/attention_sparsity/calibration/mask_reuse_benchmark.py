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

"""Evaluate paired benchmark results for a pinned mask reuse policy."""

import json
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from fractions import Fraction
from hashlib import sha256
from statistics import fmean
from typing import Any

from .mask_reuse import _integer, _number, _sha256
from .mask_reuse_contracts import required_skipped_tiles

__all__ = ["assess_mask_reuse_benchmark_gates", "summarize_mask_reuse_accuracy"]


def assess_mask_reuse_benchmark_gates(
    policy_bytes: bytes,
    *,
    expected_policy_sha256: str,
    search_scope: str,
    required_benchmarks,
    matched_scores,
):
    """Check whole-prefill replay and paired accuracy evidence of one pinned candidate.

    Scores are percentages. The caller supplies the preregistered benchmark names and
    trusted paired evaluation receipts. Other deployment gates remain independent.
    """
    _sha256(expected_policy_sha256, "expected_policy_sha256")
    if sha256(policy_bytes).hexdigest() != expected_policy_sha256:
        raise ValueError("candidate policy SHA-256 differs from the pinned policy")
    if search_scope not in {
        "joint_topology_and_donors",
        "fixed_topology_all_targets_and_permitted_donors",
    }:
        raise ValueError("unknown selection scope")
    if isinstance(required_benchmarks, str):
        raise ValueError("required_benchmarks must contain individual benchmark names")
    benchmarks = tuple(required_benchmarks)
    if (
        not benchmarks
        or len(set(benchmarks)) != len(benchmarks)
        or any(not isinstance(name, str) or not name.strip() for name in benchmarks)
    ):
        raise ValueError("specify each required benchmark once")
    policy = json.loads(policy_bytes)
    if (
        policy.get("version") != 3
        or policy.get("promotion_status") != "candidate_only"
        or policy.get("deployment_geometry_validated") is not False
    ):
        raise ValueError("expected a schema-v3 candidate, refit the discovered topology first")
    report = policy["calibration_report"]
    reasons = []
    source = policy["provenance"].get("source", {})
    policies = [(p["min_kv_tokens"], p["max_kv_tokens"]) for p in policy["context_policies"]]
    if source.get("capture_scope") != "whole_prefill":
        reasons.append("whole-prefill benchmark replay is missing")
    else:
        for field in ("whole_prefill_plan_sha256", "capture_manifest_sha256"):
            _sha256(source.get(field), field)
        if source.get("coverage_ranges") != [list(b) for b in policies]:
            reasons.append("replay does not cover the planned context ranges")
    reports = [(p["min_kv_tokens"], p["max_kv_tokens"]) for p in report["by_bucket"]]
    if not policies or policies != reports or len(policies) != len(set(policies)):
        raise ValueError("incomplete per-range replay report")
    if not report["overall"]["bmm1_skip_objective"]["all_context_buckets_met"]:
        reasons.append("work target is unmet")
    for row in report["by_bucket"]:
        replay = row.get("selection_result", {})
        if replay.get("scope") != search_scope or not replay.get("worst_prompt_risk_exact"):
            reasons.append("missing frozen assignment replay for the declared search space")
        work = row["bmm1_skip_objective"]
        eligible, skipped = work["eligible_tiles"], work["skipped_tiles"]
        if (
            type(skipped) is not int
            or skipped > eligible
            or work["target_met"] is not True
            or skipped < required_skipped_tiles(policy["target_bmm1_skip_ratio"], eligible)
        ):
            reasons.append("work target is unmet in a calibrated range")
    regressions = {}
    for name in benchmarks:
        if name not in matched_scores:
            reasons.append(f"missing matched accuracy for {name}")
            continue
        candidate, dense = (matched_scores[name][arm] for arm in ("candidate", "dense"))
        if (
            candidate.get("policy_sha256") != expected_policy_sha256
            or dense.get("attention_mode") != "dense"
            or any(
                row.get("checkpoint_manifest_sha256") != policy["checkpoint_manifest_sha256"]
                for row in (candidate, dense)
            )
            or _sha256(candidate.get("evaluation_sha256"), "evaluation_sha256")
            != dense.get("evaluation_sha256")
        ):
            raise ValueError(f"unmatched policy, checkpoint or evaluation for {name}")
        values = [row["accuracy_percent"] for row in (dense, candidate)]
        if any(type(v) not in (int, float) or not 0 <= v <= 100 for v in values):
            raise ValueError(f"invalid percentage for {name}")
        regression = Fraction(str(values[0])) - Fraction(str(values[1]))
        regressions[name] = float(regression)
        if regression > 1:
            reasons.append(f"{name} exceeds one percentage point of regression")
    return {
        "policy_sha256": expected_policy_sha256,
        "search_scope": search_scope,
        "selection_and_accuracy_pass": not reasons,
        "regression_pp": regressions,
        "reasons": reasons,
    }


def _matched_rows(rows, expected):
    indexed = {}
    for row in rows:
        key = row["record_id"]
        if key not in expected or key in indexed:
            raise ValueError("unexpected or repeated benchmark ID")
        if row["finish_reason"] not in ("stop", "length"):
            raise ValueError("failed benchmark response")
        _sha256(row["prompt_hash"], "prompt_hash")
        _integer(row["prompt_tokens"], "prompt_tokens", minimum=1)
        _integer(row["budget"], "budget", minimum=1)
        _number(row["score"], "score", minimum=0, maximum=100)
        if not all(isinstance(row[k], str) and row[k].strip() for k in ("model", "dataset", "arm")):
            raise ValueError("expected a model, task and arm for each result")
        indexed[key] = row
    if indexed.keys() != expected:
        raise ValueError("incomplete benchmark coverage")
    if len({(r["model"], r["arm"]) for r in indexed.values()}) != 1:
        raise ValueError("mixed models or arms in one result set")
    return indexed


def summarize_mask_reuse_accuracy(
    baseline: Iterable[Mapping[str, Any]],
    candidate: Iterable[Mapping[str, Any]],
    *,
    expected_ids: Iterable[str],
) -> dict[str, Any]:
    """Compare two sets of scored generations for the same planned prompts.

    Scores are trusted per-prompt percentages. Each arm identifies a single model
    revision and configuration. Keep capped and blank responses in the input.
    Resample pairs within tasks, then average the task differences with equal weight.
    These diagnostics do not certify a policy or replace the benchmark gates.
    """
    if isinstance(expected_ids, str):
        raise ValueError("expected individual record IDs")
    ids = list(expected_ids)
    if (
        not ids
        or any(not isinstance(k, str) or not k.strip() for k in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("expected unique, nonempty record IDs")
    expected = set(ids)
    base = _matched_rows(baseline, expected)
    trial = _matched_rows(candidate, expected)
    tasks: dict[str, list[str]] = defaultdict(list)
    for key in sorted(ids):
        if any(
            base[key][field] != trial[key][field]
            for field in ("model", "dataset", "prompt_hash", "prompt_tokens", "budget")
        ):
            raise ValueError(f"unmatched benchmark inputs for {key}")
        tasks[base[key]["dataset"]].append(key)

    rng = random.Random(42)
    draws = [0.0] * 5000
    summaries = {}
    for task, keys in sorted(tasks.items()):
        n = len(keys)
        delta = [trial[k]["score"] - base[k]["score"] for k in keys]
        if min(delta) == max(delta):
            draws = [d + delta[0] for d in draws]
        else:
            for i in range(len(draws)):
                draws[i] += sum(rng.choices(delta, k=n)) / n
        summaries[task] = {
            "count": n,
            "baseline": fmean(base[k]["score"] for k in keys),
            "candidate": fmean(trial[k]["score"] for k in keys),
            "change": fmean(delta),
            "lower": sum(d < 0 for d in delta),
            "higher": sum(d > 0 for d in delta),
            "baseline_at_limit": sum(base[k]["finish_reason"] == "length" for k in keys),
            "candidate_at_limit": sum(trial[k]["finish_reason"] == "length" for k in keys),
        }

    draws.sort()
    return {
        "tasks": summaries,
        "macro_average": {
            k: fmean(s[k] for s in summaries.values()) for k in ("baseline", "candidate", "change")
        },
        "change_interval_95": [draws[125] / len(tasks), draws[4874] / len(tasks)],
    }
