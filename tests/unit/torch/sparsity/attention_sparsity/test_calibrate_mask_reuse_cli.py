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

"""Focused tests for fail-closed mask-reuse candidate publication."""

import importlib.util
import json
import os
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from _test_utils.torch.mask_reuse import (
    FIT,
    captures,
    checkpoint,
    compact_record,
    records,
    solve,
    write_records,
)


def _load(name):
    path = Path(__file__).parents[5] / "examples/vllm_serve" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


refit = _load("calibrate_mask_reuse")
discover = _load("calibrate_mask_reuse_topology")


@pytest.fixture
def case(tmp_path):
    cp = checkpoint(tmp_path, layers=2)
    data = tmp_path / "compact.jsonl"
    digest = write_records(data, records(compact_record, cp.sha256))
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps(FIT))
    topology = tmp_path / "topology.json"
    topology.write_text('{"anchors":[0],"nearest":{"0":0,"1":0}}')
    raw = {
        "capture_manifest_schema_version": 4,
        "capture_protocol": "modelopt_vllm_mask_reuse_target_sparsity_v4",
        "model": "test-model",
        "checkpoint_manifest_sha256": cp.sha256,
        "checkpoint_manifest_path": str(cp.manifest_path),
        "checkpoint_file_count": cp.file_count,
        "checkpoint_total_size_bytes": cp.total_size_bytes,
        "plan": "test_stride2",
        "fa4_source": "/source",
        "fa4_source_commit": "a" * 40,
        "fa4_source_git_tree": "b" * 40,
        "fa4_source_git_archive_sha256": "c" * 64,
        "fa4_source_manifest_path": "/source-manifest.json",
        "fa4_source_manifest_sha256": "d" * 64,
        "fa4_source_directory_count": 4,
        "fa4_source_file_count": 2,
        "fa4_source_total_size_bytes": 42,
        "engine_kwargs": {"tensor_parallel_size": 2},
        "dense_shadow_validation_requested": True,
        "target_sparsity_hex": [(0.5).hex(), (0.7).hex()],
        "vanilla_threshold_scale_factor": {"formula": "unused"},
        "vanilla_fit_sha256": sha256(b"normalized-fit").hexdigest(),
        "vanilla_config_file_sha256": sha256(fit.read_bytes()).hexdigest(),
        "prompt_plan_file_sha256": sha256(b"prompts").hexdigest(),
        "compact_capture_file_sha256": digest,
        "capture_count": 4,
        "candidate_cell_count": 16,
        "captures": [{"candidate_cell_count": 4}] * 4,
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(raw))
    policy = tmp_path / "policy.json"
    report = tmp_path / "report.json"
    args = [
        "--diagnostic-final-chunk",
        f"--checkpoint={cp.checkpoint_root}",
        f"--compact-captures={data}",
        f"--capture-manifest={manifest}",
        f"--vanilla-config={fit}",
        f"--topology={topology}",
        "--reuse-dropped-mass-report-threshold=0.03",
        "--target-bmm1-skip-ratio=0.1",
        f"--output-policy={policy}",
        f"--output-report={report}",
    ]
    for name in ("calibration-plan", "family-registry", "grouped-fit", "outer-report"):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"artifact": name}))
        args.append(f"--{name}={path}")
    return SimpleNamespace(
        cp=cp,
        data=data,
        fit=fit,
        topology=topology,
        raw=raw,
        manifest=manifest,
        policy=policy,
        report=report,
        args=args,
    )


def _reference(raw, page):
    raw.update(
        provider_kind="triton-reference",
        evidence_level="accuracy-reference-only",
        dense_shadow_validation_requested=False,
    )
    if page != 16:
        raw["observed_kv_page_tokens"] = page
    for key in list(raw):
        if key.startswith("fa4_source"):
            raw[key.replace("fa4_source", "provider_source", 1)] = raw.pop(key)


@pytest.mark.parametrize("page", [None, 16, 2096])
def test_real_refit_preserves_provider_and_evidence(case, page, tmp_path):
    if page:
        _reference(case.raw, page)
        case.raw.update(
            capture_manifest_schema_version=6 if page == 16 else 8,
            capture_protocol="modelopt_vllm_mask_reuse_reference_target_sparsity_v1",
        )
        case.manifest.write_text(json.dumps(case.raw))
    else:
        layout = solve(tmp_path, case.cp, captures(case.cp, layers=2, seed=1), 0.1, "highs")
        case.topology.write_text(json.dumps(layout))
        case.args.append(f"--topology-sha256={sha256(case.topology.read_bytes()).hexdigest()}")
    assert refit.main(case.args) == 0
    policy = json.loads(case.policy.read_bytes())
    assert policy["anchors"] == [0] and policy["nearest"] == {"0": 0, "1": 0}
    assert policy["promotion_status"] == "candidate_only"
    source = policy["provenance"]["source"]["capture_provider"]
    assert source["provider_kind"] == ("triton-reference" if page else "fa4")
    assert source.get("observed_kv_page_tokens", 16) == (page or 16)
    assert (
        policy["provenance"]["canonical_input_sha256"] == sha256(case.data.read_bytes()).hexdigest()
    )
    assert json.loads(case.report.read_bytes()) == {
        **policy["calibration_report"],
        "candidate_policy_sha256": sha256(case.policy.read_bytes()).hexdigest(),
    }


@pytest.mark.parametrize("page", [None, 16, 2096])
def test_topology_manifest_rejects_mixed_evidence(case, page):
    raw = case.raw
    if page:
        _reference(raw, page)
    raw["capture_manifest_schema_version"] = {None: 5, 16: 7, 2096: 9}[page]
    reference = page is not None
    raw["capture_protocol"] = (
        "modelopt_vllm_mask_reuse_reference_topology_discovery_v1"
        if reference
        else "modelopt_vllm_mask_reuse_topology_discovery_v1"
    )
    raw["capture_mode"] = "topology_discovery"
    raw["max_reuse_span"] = 1
    raw["plan"] = "test_topology_discovery"
    raw["topology_discovery_capture_file_sha256"] = raw.pop("compact_capture_file_sha256")

    raw["vanilla_fit_sha256"] = discover.canonical_json_sha256(FIT)
    kwargs = {
        "checkpoint_sha256": raw["checkpoint_manifest_sha256"],
        "model": raw["model"],
        "capture_sha256": raw["topology_discovery_capture_file_sha256"],
        "vanilla_sha256": raw["vanilla_config_file_sha256"],
        "prompt_sha256": raw["prompt_plan_file_sha256"],
        "fit": FIT,
    }
    discover._validate_manifest(raw, **kwargs)
    # The discovery manifest is valid, but the underlying file contains compact rows.
    case.manifest.write_text(json.dumps(raw))
    with pytest.raises(SystemExit, match="2"):
        refit.main(case.args)
    assert not case.policy.exists() and not case.report.exists()
    raw["provider_kind"] = "fa4" if reference else "triton-reference"
    with pytest.raises(ValueError, match=r"provider_kind|extra="):
        discover._validate_manifest(raw, **kwargs)


@pytest.mark.parametrize(
    "bad_input", ["scope", "evidence", "duplicate", "capture", "changed_fit", "changed_plan"]
)
def test_invalid_inputs_cannot_publish(case, tmp_path, monkeypatch, bad_input):
    if bad_input == "scope":
        case.args.remove("--diagnostic-final-chunk")
    elif bad_input == "evidence":
        (tmp_path / "outer-report.json").write_text("{}")
    elif bad_input == "duplicate":
        case.topology.write_text('{"anchors":[0],"anchors":[1]}')
    elif bad_input == "capture":
        case.data.write_bytes(case.data.read_bytes() + b" ")
    elif bad_input == "changed_plan":
        load = refit._load_json_snapshot

        def revise_plan(path, *, label):
            snapshot = load(path, label=label)
            if label == "calibration_plan_sha256":
                path.write_text(json.dumps({"checkpoint_manifest_sha256": "7" * 64}))
            return snapshot

        monkeypatch.setattr(refit, "_load_json_snapshot", revise_plan)
    else:
        calibrate = refit.calibrate_compact_mask_reuse_policy

        def change_fit(*args, **kw):
            candidate = calibrate(*args, **kw)
            case.fit.write_text("{}")
            return candidate

        monkeypatch.setattr(refit, "calibrate_compact_mask_reuse_policy", change_fit)
    with pytest.raises(SystemExit, match="2"):
        refit.main(case.args)
    assert not case.policy.exists() and not case.report.exists()


@pytest.mark.parametrize("unresolved", [False, True])
def test_failed_selection_only_publishes_report(case, monkeypatch, unresolved):
    if unresolved:

        def timeout(*args, **kwargs):
            raise refit.MaskReuseSolverError("time limit", [{"status": "Not Solved"}])

        monkeypatch.setattr(refit, "calibrate_compact_mask_reuse_policy", timeout)
    else:
        case.args.append("--target-bmm1-skip-ratio=1")
    assert refit.main(case.args) == (3 if unresolved else 2)
    assert case.report.exists() and not case.policy.exists()


@pytest.mark.parametrize("racing", [True, False])
def test_candidate_publication_preserves_existing_output(case, monkeypatch, racing):
    link = os.link

    def compete(source, target, **kw):
        if Path(target) == case.policy:
            case.policy.write_bytes(b"other")
        return link(source, target, **kw)

    if racing:
        monkeypatch.setattr(os, "link", compete)
    else:
        case.policy.write_bytes(b"other")
    with pytest.raises(FileExistsError):
        refit._publish_candidate_outputs(case.policy, b"ours", case.report, b"report")
    assert case.policy.read_bytes() == b"other" and not case.report.exists()
