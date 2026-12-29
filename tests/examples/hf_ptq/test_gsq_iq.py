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

import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest
from _test_utils.torch.transformers_models import get_tiny_tokenizer

_HF_PTQ_DIR = Path(__file__).resolve().parents[3] / "examples" / "hf_ptq"
if str(_HF_PTQ_DIR) not in sys.path:
    sys.path.insert(0, str(_HF_PTQ_DIR))

import gsq_iq
from gsq_iq import prepare_data, source_identity, source_revision

from modelopt.eval.kld import load_prompts


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_validation_prompts_are_disjoint_from_the_test_prompts(tmp_path, monkeypatch):
    calibration = tmp_path / "calibration.jsonl"
    _write_jsonl(calibration, [{"text": f"calibration document {i} " * 8} for i in range(64)])
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    rows = [{"messages": [{"role": "user", "content": f"question {i}"}]} for i in range(5)]
    _write_jsonl(prompts / "test.jsonl", rows)
    monkeypatch.setattr(gsq_iq, "CALIBRATION_DATASET", str(calibration))
    monkeypatch.setattr(gsq_iq, "CALIBRATION_SEQUENCES", 4)
    monkeypatch.setattr(gsq_iq, "SEQUENCE_LENGTH", 16)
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


def test_source_identity_verifies_revision_weight_bytes_and_tokenizer(tmp_path):
    revision = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    cache = tmp_path / "models--Qwen--Qwen3.8-27B"
    snapshot = cache / "snapshots" / revision
    snapshot.mkdir(parents=True)
    blobs = cache / "blobs"
    blobs.mkdir()
    digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    blob = blobs / digest
    blob.write_bytes(b"abc")
    (snapshot / "model-00001-of-00001.safetensors").symlink_to(blob)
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


@pytest.mark.parametrize("layout", ["loose", "detached", "packed", "worktree"])
def test_source_revision_reads_git_metadata_without_git_executable(tmp_path, layout):
    revision = "4f08a12bb4246f8fb05fc3dc0fc5df5484ab801b"
    repository = tmp_path / "repository"
    repository.mkdir()
    metadata = repository / ".git"
    common = metadata
    if layout == "worktree":
        metadata = tmp_path / "metadata" / "worktree"
        common = tmp_path / "common"
        (repository / ".git").write_text("gitdir: ../metadata/worktree\n")
    metadata.mkdir(parents=True)
    common.mkdir(exist_ok=True)
    if layout == "worktree":
        (metadata / "commondir").write_text("../../common\n")
    if layout == "detached":
        target = metadata / "HEAD"
    else:
        (metadata / "HEAD").write_text("ref: refs/heads/main\n")
        if layout == "loose":
            target = common / "refs" / "heads" / "main"
            target.parent.mkdir(parents=True)
        else:
            target = common / "packed-refs"
    suffix = " refs/heads/main" if target.name == "packed-refs" else ""
    target.write_text(revision + suffix + "\n")
    assert source_revision(repository) == revision
    target.write_text("invalid" + suffix + "\n")
    with pytest.raises(ValueError):
        source_revision(repository)
