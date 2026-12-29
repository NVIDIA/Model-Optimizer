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

import hashlib
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch
from _test_utils.torch.transformers_models import get_tiny_qwen3_5_vl_offline, get_tiny_tokenizer

_HF_PTQ_DIR = Path(__file__).resolve().parents[3] / "examples" / "hf_ptq"
if str(_HF_PTQ_DIR) not in sys.path:
    sys.path.insert(0, str(_HF_PTQ_DIR))

import gsq_iq
from accelerate import cpu_offload
from gsq_iq import get_model, prepare_data, source_identity

from modelopt.eval.kld import load_prompts
from modelopt.torch.quantization.ggml.gsq import IQGSQResult

REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def prompts(tmp_path, monkeypatch):
    """Local calibration documents and benchmark prompts; returns the prompt dataset."""
    calibration = tmp_path / "calibration.jsonl"
    _write_jsonl(calibration, [{"text": f"calibration document {i} " * 8} for i in range(64)])
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    rows = [{"messages": [{"role": "user", "content": f"question {i}"}]} for i in range(5)]
    _write_jsonl(prompts / "test.jsonl", rows)
    monkeypatch.setattr(gsq_iq, "CALIBRATION_DATASET", str(calibration))
    monkeypatch.setattr(gsq_iq, "CALIBRATION_SEQUENCES", 4)
    monkeypatch.setattr(gsq_iq, "SEQUENCE_LENGTH", 16)
    return prompts


def _tiny_snapshot(tmp_path):
    """A tiny Qwen3.5 checkpoint in the Hub cache's layout."""
    cache = tmp_path / "models--Qwen--Qwen3.8-27B"
    snapshot = cache / "snapshots" / REVISION
    tokenizer = get_tiny_tokenizer()
    tokenizer.save_pretrained(snapshot)
    model = get_tiny_qwen3_5_vl_offline(
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        max_position_embeddings=256,
    )
    model.save_pretrained(snapshot)
    (cache / "blobs").mkdir()
    for shard in snapshot.glob("*.safetensors"):
        blob = cache / "blobs" / hashlib.sha256(shard.read_bytes()).hexdigest()
        shard.rename(blob)
        shard.symlink_to(blob)
    return snapshot, tokenizer


def test_driver_selects_on_validation_and_resumes_to_the_same_scores(
    tmp_path, prompts, monkeypatch
):
    snapshot, tokenizer = _tiny_snapshot(tmp_path)
    output = tmp_path / "output"
    argv = ["gsq_iq.py", "--model-path", str(snapshot), "--model-revision", REVISION]
    argv += ["--output-dir", str(output), "--formats", "iq2_s", "--num-steps", "200", "500"]
    argv += ["--kld_dataset", str(prompts), "--kld_num_examples", "1", "--kld_max_new_tokens", "4"]
    monkeypatch.setattr(sys, "argv", argv)
    # The one part a CPU run replaces, besides the size of the model and data.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    with monkeypatch.context() as patch:
        patch.setattr(gsq_iq, "get_model", lambda *a, **k: cpu_offload(get_model(*a, **k), "cpu"))
        with pytest.raises(RuntimeError, match="whole model"):
            gsq_iq.main()

    # Offsets far above the real scores: validation favors 500 updates, the test prompts 200.
    test_prompt = load_prompts(tokenizer, str(prompts), 1, 4)[0]
    offsets = {"validation": {0: 3e3, 200: 2e3, 500: 1e3}, "test": {0: 3e3, 200: 1e3, 500: 2e3}}
    active, interrupt = [], True
    activate, score = IQGSQResult.activate, gsq_iq.kld_eval.score

    def tracked_activate(self, model, num_steps):
        active.append(num_steps)
        activate(self, model, num_steps)

    def steered_score(model, reference):
        split = "test" if reference[0].prompt == test_prompt else "validation"
        if interrupt and split == "test" and active[-1]:
            raise KeyboardInterrupt
        return offsets[split][active[-1]] + score(model, reference)

    monkeypatch.setattr(IQGSQResult, "activate", tracked_activate)
    monkeypatch.setattr(gsq_iq.kld_eval, "score", steered_score)

    with pytest.raises(KeyboardInterrupt):
        gsq_iq.main()
    report_path = output / "results.json"
    before = json.loads(report_path.read_text())["formats"]["iq2_s"]
    assert before["quantization_seconds"] > 0

    interrupt = False
    gsq_iq.main()  # Loads the model again and restores the saved states.
    complete = report_path.read_bytes()
    after = json.loads(complete)["formats"]["iq2_s"]
    assert after["selected_updates"] == 500
    assert after["test_kld"]["gsq"] >= offsets["test"][500]
    # Same scores for every budget, and the first run's measurements.
    assert after["test_kld"].pop("gsq") and before["test_kld"] == after["test_kld"]
    assert before.items() <= {**after, "test_kld": before["test_kld"]}.items()

    # A finished run and a dry run change nothing; other libraries or recipes are refused.
    gsq_iq.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--dry-run"])
    gsq_iq.main()
    for target, name in ((gsq_iq.importlib.metadata, "version"), (gsq_iq, "_quantization_config")):
        with monkeypatch.context() as patch:
            patch.setattr(target, name, lambda _: "changed")
            with pytest.raises(ValueError, match="different data, settings"):
                gsq_iq.main()
    assert report_path.read_bytes() == complete
    report_path.unlink()
    with pytest.raises(ValueError, match=r"no results\.json"):
        gsq_iq.main()


def test_validation_prompts_are_disjoint_from_the_test_prompts(prompts):
    tokenizer = get_tiny_tokenizer()
    options = {"kld_dataset": str(prompts), "kld_num_examples": 2, "kld_max_new_tokens": 8}
    args = Namespace(seed=42, num_steps=[200, 500], **options)

    data, splits, metadata = prepare_data(tokenizer, args)
    expected = load_prompts(tokenizer, str(prompts), 4, 8)
    assert splits == {"test": expected[:2], "validation": expected[2:]}
    assert data.shape == (4, 16)

    # One budget leaves nothing to choose; another seed draws other calibration rows.
    _, single, reseeded = prepare_data(
        tokenizer, Namespace(**{**vars(args), "num_steps": [200], "seed": 43})
    )
    assert single == {"test": expected[:2], "validation": []}
    assert reseeded["calibration_sha256"] != metadata["calibration_sha256"]


@pytest.mark.parametrize("shared_store", [False, True])
def test_source_identity_covers_weights_and_tokenizer(tmp_path, monkeypatch, shared_store):
    revision = REVISION
    cache = tmp_path / "models--Qwen--Qwen3.8-27B"
    snapshot = cache / "snapshots" / revision
    snapshot.mkdir(parents=True)
    blobs = cache / "blobs"
    blobs.mkdir()
    digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    blob = blobs / digest
    (snapshot / "model-00001-of-00001.safetensors").symlink_to(blob)
    if shared_store:  # huggingface_hub 1.32 links a repo's blobs into a store the cache shares.
        monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
        stored = tmp_path / "store" / "object"
        stored.parent.mkdir()
        blob.symlink_to(stored)
        blob = stored
    blob.write_bytes(b"abc")
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.weight": "model-00001-of-00001.safetensors"}})
    )
    (snapshot / "config.json").write_text("{}")
    (snapshot / "tokenizer_config.json").write_text("{}")
    tokenizer = snapshot / "tokenizer.json"
    tokenizer.write_text("{}")

    identity = source_identity(snapshot, revision)
    assert identity["files"]["model-00001-of-00001.safetensors"]["sha256"] == digest
    with pytest.raises(ValueError):
        source_identity(snapshot, "0" * 40)
    blob.write_bytes(b"abd")
    with pytest.raises(ValueError):
        source_identity(snapshot, revision)
    blob.write_bytes(b"abc")
    tokenizer.write_text('{"changed":true}')
    assert source_identity(snapshot, revision) != identity
