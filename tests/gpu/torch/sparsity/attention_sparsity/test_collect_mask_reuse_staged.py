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

"""CPU stage differentials; only the vLLM/model boundary is mocked."""

import json
import os
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest
import test_collect_mask_reuse_cli as fixtures

from modelopt.torch.sparsity.attention_sparsity.calibration.staged_capture import (
    CaptureStageFiles,
    verify_controller_bridge,
)

resume_case = fixtures.resume_case
whole_resume_case = fixtures.whole_resume_case
collector = fixtures.collect_mask_reuse_cli


def _next_phase(args, phase, receipt):
    args.phase = phase
    args.resume_from = None
    args.source_bridge = args.source_bridge_sha256 = None
    args.stage_receipt = receipt
    args.stage_receipt_sha256 = sha256(receipt.read_bytes()).hexdigest()
    return collector.run(args)


def _prepare(args):
    before = len(fixtures._LLM.instances)
    args.phase = "prepare"
    _, receipt = collector.run(args)
    assert len(fixtures._LLM.instances) == before
    return receipt


def _collect(args, monkeypatch, *, interrupted):
    prepared = _prepare(args)
    if not interrupted:
        return _next_phase(args, "collect", prepared)[1]
    with monkeypatch.context() as patch:
        patch.setattr(fixtures._StreamLLM, "fail_after_chunk", 0)
        with pytest.raises(RuntimeError, match="interrupted"):
            _next_phase(args, "collect", prepared)
    return prepared.parent / "capture.collected.json"


@pytest.mark.parametrize("interrupted", [False, True])
def test_staged_matches_monolithic_bytes(whole_resume_case, tmp_path, monkeypatch, interrupted):
    args = whole_resume_case
    args.output = str(tmp_path / "monolithic/captures.jsonl")
    expected, expected_manifest = collector.run(args)
    journal_bytes = (expected.parent / "capture.progress.jsonl").read_bytes()
    args.output = str(tmp_path / "staged/captures.jsonl")

    collected = _collect(args, monkeypatch, interrupted=interrupted)
    assert not Path(args.output).exists()
    before = len(fixtures._LLM.instances)
    actual, manifest = _next_phase(args, "finalize", collected)
    assert len(fixtures._LLM.instances) == before
    if interrupted:
        assert manifest.name == "capture.partial.json"
        args.stage_receipt = args.stage_receipt_sha256 = None
        args.resume_from = collected.parent
        args.output = str(tmp_path / "resumed/captures.jsonl")
        actual, manifest = _next_phase(
            args, "finalize", _collect(args, monkeypatch, interrupted=False)
        )
    assert actual.read_bytes() == expected.read_bytes()
    assert manifest.read_bytes() == expected_manifest.read_bytes()
    assert (actual.parent / "capture.progress.jsonl").read_bytes() == journal_bytes
    assert json.loads(manifest.read_bytes())["whole_prefill"]["dense_exclusion_count"] == 4


@pytest.mark.parametrize(
    "mutation", ["journal", "normalized", "request", "receipt_pin", "runtime", "targets"]
)
def test_stage_rejects_changed_prepared_input(whole_resume_case, mutation):
    args = whole_resume_case
    receipt = _prepare(args)
    args.phase = "collect"
    args.stage_receipt = receipt
    args.stage_receipt_sha256 = sha256(receipt.read_bytes()).hexdigest()
    if mutation == "receipt_pin":
        args.stage_receipt_sha256 = "0" * 64
    elif mutation == "targets":
        args.target_sparsities = [0.5]
    elif mutation == "runtime":
        # Independently test a trusted producer receipt with a conflicting expected runtime.
        data = json.loads(receipt.read_bytes())
        data["expected_runtime"] = {"kv_page_tokens": 4160}
        receipt.write_bytes(collector._canonical_capture_line(data))
        args.stage_receipt_sha256 = sha256(receipt.read_bytes()).hexdigest()
    else:
        name = {
            "journal": "capture.progress.jsonl",
            "normalized": CaptureStageFiles.NORMALIZED,
            "request": "capture.request.json",
        }[mutation]
        with (receipt.parent / name).open("ab") as handle:
            handle.write(b" ")
    before = len(fixtures._LLM.instances)
    with pytest.raises(ValueError):
        collector.run(args)
    assert len(fixtures._LLM.instances) == before + int(mutation == "runtime")
    assert not (receipt.parent / "capture.complete.json").exists()


@pytest.mark.parametrize(
    "path",
    [
        "examples/vllm_serve/collect_mask_reuse.py",
        "modelopt/torch/sparsity/attention_sparsity/calibration/mask_reuse.py",
        "modelopt/torch/sparsity/attention_sparsity/plugins/mask_reuse_capture.py",
    ],
)
def test_migration_requires_exact_controller_bridge(whole_resume_case, tmp_path, monkeypatch, path):
    args = whole_resume_case
    args.output = str(tmp_path / "old/captures.jsonl")
    old_output, _ = collector.run(args)
    old_request = json.loads((old_output.parent / "capture.request.json").read_bytes())
    changed = deepcopy(old_request["controller"])
    changed["files"][path] = "f" * 64
    monkeypatch.setattr(collector, "_controller_identity", lambda: deepcopy(changed))
    args.phase = "prepare"
    args.resume_from = old_output.parent
    args.output = str(tmp_path / "new/captures.jsonl")
    with pytest.raises(ValueError, match="pinned source bridge"):
        collector.run(args)
    inputs = collector._prepare_capture_inputs(args)
    request, _ = collector._capture_request(args, inputs, changed)
    bridge = {
        "schema_version": 1,
        "old_request_sha256": sha256(collector._canonical_capture_line(old_request)).hexdigest(),
        "new_request_sha256": sha256(collector._canonical_capture_line(request)).hexdigest(),
        "controller_file_changes": [
            {
                "path": path,
                "before": old_request["controller"]["files"][path],
                "after": changed["files"][path],
            }
        ],
    }
    args.source_bridge = tmp_path / "bridge.json"
    args.source_bridge.write_bytes(collector._canonical_capture_line(bridge))
    args.source_bridge_sha256 = sha256(args.source_bridge.read_bytes()).hexdigest()
    if path.startswith("modelopt/"):
        with pytest.raises(ValueError, match="non-host controller changes"):
            collector.run(args)
        return
    _, receipt = collector.run(args)
    normalized = receipt.parent / CaptureStageFiles.NORMALIZED
    # The journal preserves execution order; publication sorts calibration rows.
    assert sorted(normalized.read_bytes().splitlines()) == sorted(
        old_output.read_bytes().splitlines()
    )
    new_journal = (receipt.parent / "capture.progress.jsonl").read_bytes()
    assert new_journal != (old_output.parent / "capture.progress.jsonl").read_bytes()
    assert (
        json.loads(receipt.read_bytes())["migration"]["bridge_receipt_sha256"]
        == args.source_bridge_sha256
    )
    altered = deepcopy(request)
    altered["engine_kwargs"]["seed"] = 999
    with pytest.raises(ValueError, match="capture semantics"):
        verify_controller_bridge(
            old_request,
            altered,
            args.source_bridge,
            args.source_bridge_sha256,
            parse=collector._strict_progress_json,
            serialize=collector._canonical_capture_line,
        )


def test_collection_contract_failure_cannot_finalize(whole_resume_case, monkeypatch):
    args = whole_resume_case
    prepared = _prepare(args)
    monkeypatch.setattr(fixtures._StreamLLM, "tamper_completion", True)
    with pytest.raises(ValueError, match="completion receipt"):
        _next_phase(args, "collect", prepared)
    collected = prepared.parent / "capture.collected.json"
    with pytest.raises(ValueError, match="runtime contract"):
        _next_phase(args, "finalize", collected)
    assert not (prepared.parent / "capture.partial.json").exists()


def test_interrupted_append_and_recovery_are_retryable(whole_resume_case, monkeypatch):
    args = whole_resume_case
    prepared = _prepare(args)

    def interrupted_append(self, capture):
        with self.normalized.open("ab") as handle:
            handle.write(b'{"partial":')
        raise OSError("interrupted normalized append")

    with monkeypatch.context() as context:
        context.setattr(CaptureStageFiles, "append_normalized", interrupted_append)
        with pytest.raises(OSError, match="interrupted normalized"):
            _next_phase(args, "collect", prepared)
    collected = prepared.parent / "capture.collected.json"

    original = (prepared.parent / CaptureStageFiles.NORMALIZED).read_bytes()
    real_publish = CaptureStageFiles.publish_derived

    def interrupted_recovery(self, path, chunks, expected_sha256):
        if Path(path).name == "capture.normalized.recovered.jsonl":

            def partial_chunks():
                yield next(iter(chunks))[:20]
                raise OSError("CPU recovery interrupted")

            return real_publish(self, path, partial_chunks(), expected_sha256)
        return real_publish(self, path, chunks, expected_sha256)

    with monkeypatch.context() as context:
        context.setattr(CaptureStageFiles, "publish_derived", interrupted_recovery)
        with pytest.raises(OSError, match="CPU recovery interrupted"):
            _next_phase(args, "finalize", collected)
    failed = list(prepared.parent.glob(".capture.normalized.recovered.jsonl.*.partial"))
    assert len(failed) == 1 and len(failed[0].read_bytes()) == 20
    failed_bytes = failed[0].read_bytes()
    actual, typed = _next_phase(args, "finalize", collected)
    assert typed.name == "capture.partial.json"
    assert len(actual.read_bytes().splitlines()) == 1
    assert failed[0].read_bytes() == failed_bytes
    # Reuse only complete, exact recovered bytes; the retry is idempotent.
    assert _next_phase(args, "finalize", collected) == (actual, typed)

    assert (prepared.parent / CaptureStageFiles.NORMALIZED).read_bytes() == original
    sidecar = json.loads((prepared.parent / "capture.finalized.json").read_bytes())
    assert sidecar["typed_receipt_sha256"] == sha256(typed.read_bytes()).hexdigest()
    assert sidecar["collected_receipt_sha256"] == sha256(collected.read_bytes()).hexdigest()


@pytest.mark.parametrize("mutation", ["append", "symlink", "same_size"])
def test_changed_journal_cannot_publish(whole_resume_case, monkeypatch, mutation):
    args = whole_resume_case
    collected = _collect(args, monkeypatch, interrupted=True)
    finish = collector._CaptureJournal.finish

    def mutate(self, *a, **kw):
        path = self.path
        payload, before = path.read_bytes(), path.stat()
        if mutation == "symlink":
            saved = path.rename(path.with_suffix(".saved"))
            path.symlink_to(saved)
        elif mutation == "same_size":
            path.write_bytes(b"[" + payload[1:])
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        else:
            path.write_bytes(payload + b" ")
        return finish(self, *a, **kw)

    monkeypatch.setattr(collector._CaptureJournal, "finish", mutate)
    with pytest.raises(ValueError):
        _next_phase(args, "finalize", collected)
    for name in ("capture.partial.json", "capture.complete.json", "capture.finalized.json"):
        assert not (collected.parent / name).exists()


@pytest.mark.parametrize("name", ["capture.progress.jsonl", CaptureStageFiles.NORMALIZED])
def test_finalization_rechecks_files_after_validation(whole_resume_case, monkeypatch, name):
    args = whole_resume_case
    collected = _collect(args, monkeypatch, interrupted=True)
    verify = collector._verify_capture_inputs

    def change_after_check(*a, **kw):
        result = verify(*a, **kw)
        file = collected.parent / name
        file.write_bytes(file.read_bytes()[:-1])
        return result

    monkeypatch.setattr(collector, "_verify_capture_inputs", change_after_check)
    with pytest.raises(ValueError):
        _next_phase(args, "finalize", collected)
    assert not (collected.parent / "capture.finalized.json").exists()
