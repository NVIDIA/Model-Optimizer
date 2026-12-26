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

"""Tests for content-addressed checkpoint identity."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from modelopt.torch.sparsity.attention_sparsity.calibration import checkpoint_manifest
from modelopt.torch.sparsity.attention_sparsity.calibration.checkpoint_manifest import (
    CheckpointManifestError,
    create_checkpoint_manifest,
    read_stable_file_snapshot,
    verify_checkpoint_manifest,
)


def _toy_checkpoint(path: Path) -> Path:
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"toy"}\n', encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"toy-weights")
    (path / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("external", [False, True])
def test_manifest_identity_verification_and_no_clobber(tmp_path, external):
    internal = create_checkpoint_manifest(_toy_checkpoint(tmp_path / "first"), model="toy-model")
    root = _toy_checkpoint(tmp_path / "second")
    path = tmp_path / "outside.json" if external else None
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    created = create_checkpoint_manifest(root, model="toy-model", manifest_path=path)
    assert created.sha256 == internal.sha256
    assert created.manifest_path.read_bytes() == internal.manifest_path.read_bytes()
    if external:
        assert created.manifest_path == path
        assert before == {p.name: p.read_bytes() for p in root.iterdir()}
    assert (
        verify_checkpoint_manifest(root, expected_model="toy-model", manifest_path=path) == created
    )
    with pytest.raises(CheckpointManifestError, match="refusing to overwrite"):
        create_checkpoint_manifest(root, model="toy-model", manifest_path=path)
    with pytest.raises(CheckpointManifestError, match="does not match requested model"):
        verify_checkpoint_manifest(root, expected_model="other", manifest_path=path)


@pytest.mark.parametrize("mutation", ["changed", "missing", "extra"])
def test_external_manifest_still_checks_every_checkpoint_byte(tmp_path, mutation):
    root = _toy_checkpoint(tmp_path / "checkpoint")
    manifest = tmp_path / "external.json"
    create_checkpoint_manifest(root, model="toy-model", manifest_path=manifest)
    if mutation == "changed":
        (root / "model.safetensors").write_bytes(b"changed")
    elif mutation == "missing":
        (root / "model.safetensors").unlink()
    else:
        (root / "extra.safetensors").write_bytes(b"extra")
    with pytest.raises(CheckpointManifestError, match=r"does not match|does not exactly cover"):
        verify_checkpoint_manifest(root, manifest_path=manifest)


def test_external_manifest_rejects_symlink_and_in_tree_output(tmp_path):
    root = _toy_checkpoint(tmp_path / "checkpoint")
    actual = tmp_path / "external.json"
    create_checkpoint_manifest(root, model="toy-model", manifest_path=actual)
    alias = tmp_path / "alias.json"
    alias.symlink_to(actual)
    with pytest.raises(CheckpointManifestError, match="without following symlinks"):
        verify_checkpoint_manifest(root, manifest_path=alias)
    with pytest.raises(CheckpointManifestError, match="outside the checkpoint"):
        create_checkpoint_manifest(root, model="toy-model", manifest_path=root / "other.json")
    with pytest.raises(CheckpointManifestError, match="outside the checkpoint"):
        verify_checkpoint_manifest(root, manifest_path=root / "model.safetensors")
    assert not (root / "other.json").exists()


def test_external_manifest_rejects_ambiguous_internal_manifest(tmp_path):
    root = _toy_checkpoint(tmp_path / "checkpoint")
    create_checkpoint_manifest(root, model="toy-model")
    with pytest.raises(CheckpointManifestError, match="already has an internal manifest"):
        create_checkpoint_manifest(
            root, model="toy-model", manifest_path=tmp_path / "external.json"
        )


def test_verifier_rejects_content_mutation_and_symlinks(tmp_path):
    root = _toy_checkpoint(tmp_path / "checkpoint")
    create_checkpoint_manifest(root, model="toy-model")
    (root / "model.safetensors").write_bytes(b"mutated")
    with pytest.raises(CheckpointManifestError, match="does not match"):
        verify_checkpoint_manifest(root)

    other = _toy_checkpoint(tmp_path / "symlinked")
    (other / "alias.bin").symlink_to(other / "model.safetensors")
    with pytest.raises(CheckpointManifestError, match="forbidden symlink"):
        create_checkpoint_manifest(other, model="toy-model")


def test_portable_open_rejects_path_swap_before_read(tmp_path, monkeypatch):
    path = tmp_path / "input.dat"
    replacement = tmp_path / "replacement.dat"
    path.write_bytes(b"expected")
    replacement.write_bytes(b"attacker")
    real_open = checkpoint_manifest.os.open
    swapped = False
    monkeypatch.delattr(checkpoint_manifest.os, "O_NOFOLLOW", raising=False)

    def swapping_open(source, flags, *args, **kwargs):
        nonlocal swapped
        if Path(source) == path and not swapped:
            swapped = True
            path.unlink()
            replacement.rename(path)
        return real_open(source, flags, *args, **kwargs)

    monkeypatch.setattr(checkpoint_manifest.os, "open", swapping_open)

    with pytest.raises(CheckpointManifestError, match="stable regular file"):
        read_stable_file_snapshot(path, label="swapped input")


def test_windows_reparse_attribute_is_link_like():
    observed = SimpleNamespace(
        st_mode=0,
        st_file_attributes=checkpoint_manifest._FILE_ATTRIBUTE_REPARSE_POINT,
    )

    assert checkpoint_manifest._is_link_like(observed)


def test_manifest_creation_without_directory_fsync_support(tmp_path, monkeypatch):
    root = _toy_checkpoint(tmp_path / "checkpoint")
    monkeypatch.delattr(checkpoint_manifest.os, "O_DIRECTORY", raising=False)

    created = create_checkpoint_manifest(root, model="toy-model")

    assert verify_checkpoint_manifest(root, expected_model="toy-model") == created
