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

"""Tests for exact, Git-free source-tree witnesses."""

import json
import os
from hashlib import sha256
from pathlib import Path

import pytest

from modelopt.torch.sparsity.attention_sparsity.calibration import source_manifest
from modelopt.torch.sparsity.attention_sparsity.calibration.source_manifest import (
    SourceManifestError,
    verify_source_manifest,
)

_COMMIT = "a" * 40
_TREE = "b" * 40
_ARCHIVE_SHA256 = "c" * 64


@pytest.fixture
def witness(tmp_path):
    root = tmp_path / "source"
    manifest = tmp_path / "source-manifest.json"
    (root / "flash_attn/cute").mkdir(parents=True)
    (root / "flash_attn/empty-dir").mkdir()
    (root / "flash_attn/cute/interface.py").write_text("# interface\n", encoding="utf-8")
    (root / "flash_attn/cute/block_sparsity.py").write_text("# sparse\n", encoding="utf-8")
    snapshot = source_manifest._source_tree_snapshot(root)
    raw = {
        "source_manifest_schema_version": 1,
        "source_kind": "flash-attention-4",
        "git_commit": _COMMIT,
        "git_tree": _TREE,
        "git_archive_sha256": _ARCHIVE_SHA256,
        "archive_scope": "flash_attn",
        "directories": list(snapshot.directories),
        "files": list(snapshot.files),
    }
    payload = (
        json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode()
    manifest.write_bytes(payload)
    return root, manifest, sha256(payload).hexdigest()


def _verify(source: Path, manifest: Path, digest: str, *, commit=_COMMIT):
    return verify_source_manifest(
        source,
        manifest,
        expected_manifest_sha256=digest,
        expected_commit=commit,
        expected_source_kind="flash-attention-4",
    )


@pytest.mark.parametrize(
    "change",
    [
        "mutated",
        "missing",
        "extra",
        "link",
        "extra_link",
        pytest.param(
            "mode",
            marks=pytest.mark.skipif(os.name == "nt", reason="Windows has no POSIX execute bit"),
        ),
    ],
)
def test_source_witness_rejects_file_tree_changes(witness, change):
    source, manifest, digest = witness
    interface = source / "flash_attn/cute/interface.py"
    if change == "mutated":
        interface.write_text("# modified\n", encoding="utf-8")
    elif change == "missing":
        interface.unlink()
    elif change == "extra":
        (source / "flash_attn/cute/shadow.py").write_text("# extra\n", encoding="utf-8")
    elif change in {"link", "extra_link"}:
        if change == "link":
            interface.unlink()
        else:
            interface = interface.with_name("extra.py")
        try:
            interface.symlink_to("block_sparsity.py")
        except OSError as error:
            pytest.skip(f"symbolic links unavailable: {error}")
    else:
        interface.chmod(interface.stat().st_mode | 0o111)

    with pytest.raises(SourceManifestError):
        _verify(source, manifest, digest)


def test_source_witness_requires_independent_manifest_and_commit_pins(witness):
    source, manifest, digest = witness
    with pytest.raises(SourceManifestError, match="expected SHA256"):
        _verify(source, manifest, "0" * 64)
    with pytest.raises(SourceManifestError, match="expected Git commit"):
        _verify(source, manifest, digest, commit="0" * 40)


def test_source_witness_rejects_boolean_schema_version(witness):
    source, manifest, _ = witness
    raw = json.loads(manifest.read_bytes())
    raw["source_manifest_schema_version"] = True
    payload = (
        json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode()
    manifest.write_bytes(payload)

    with pytest.raises(SourceManifestError, match="schema_version must be 1"):
        _verify(source, manifest, sha256(payload).hexdigest())


def test_source_artifact_temporary_is_cleaned_when_write_setup_fails(tmp_path, monkeypatch):
    destination = tmp_path / "source.tar"
    real_dup = source_manifest.os.dup

    def fail_dup(descriptor):
        assert descriptor >= 0
        raise OSError("injected dup failure")

    monkeypatch.setattr(source_manifest.os, "dup", fail_dup)

    with pytest.raises(OSError, match="injected dup failure"):
        source_manifest._temporary_payload(destination, b"archive")

    monkeypatch.setattr(source_manifest.os, "dup", real_dup)
    assert list(tmp_path.iterdir()) == []


def test_source_artifact_publication_preserves_post_publish_replacement(tmp_path, monkeypatch):
    archive = tmp_path / "source.tar"
    manifest = tmp_path / "source-manifest.json"
    real_stable_hash = source_manifest.stable_file_sha256

    def replace_archive_before_rehash(path, *, label):
        if label == "published source archive":
            Path(path).unlink()
            Path(path).write_bytes(b"racer")
        return real_stable_hash(path, label=label)

    monkeypatch.setattr(source_manifest, "stable_file_sha256", replace_archive_before_rehash)

    with pytest.raises(SourceManifestError, match="failed stable rehash"):
        source_manifest._publish_source_artifacts(archive, b"archive", manifest, b"manifest")

    assert archive.read_bytes() == b"racer"
    assert not manifest.exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == [archive.name]
