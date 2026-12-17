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

"""Git-free verification of runtime source extracted from an exact Git archive."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess  # nosec B404 - used only by the explicit outside-container generator
import tarfile
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import cast

from . import _artifacts
from ._artifacts import (
    _canonical_json_bytes,
    _check_fields,
    _manifest_text,
    _published_files,
    _unique_object,
)
from ._artifacts import _temporary_payload as _temporary_payload
from .checkpoint_manifest import (
    CheckpointManifestError,
    read_stable_file_snapshot,
    stable_file_sha256,
)

__all__ = [
    "GeneratedSourceManifest",
    "SourceManifestError",
    "VerifiedSourceManifest",
    "create_source_manifest_from_git_archive",
    "verify_source_manifest",
]

_ARCHIVE_SCOPE = "flash_attn"
_MANIFEST_FIELDS = frozenset(
    {
        "source_manifest_schema_version",
        "source_kind",
        "git_commit",
        "git_tree",
        "git_archive_sha256",
        "archive_scope",
        "directories",
        "files",
    }
)
_FILE_FIELDS = frozenset({"path", "mode", "size_bytes", "sha256"})
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


class SourceManifestError(ValueError):
    """Raised when source bytes do not match their sealed Git-archive witness."""


_strict_object = _unique_object(SourceManifestError, "source manifest repeats JSON key {key!r}")
_exact_fields = partial(_check_fields, error=SourceManifestError)
_canonical_text = partial(_manifest_text, error=SourceManifestError)


_hex_digest = partial(_artifacts._hex_digest, error=SourceManifestError)
_relative_path = partial(_artifacts._manifest_path, error=SourceManifestError, exclude_git=True)


def _archive_scope(source_kind: str) -> str:
    return "src/attention_backend" if source_kind == "mask-reuse-reference" else _ARCHIVE_SCOPE


def _scoped_path(
    value: object, label: str, *, scope: str = _ARCHIVE_SCOPE, directory: bool = False
) -> str:
    text = _relative_path(value, label)
    path, scoped_root = PurePosixPath(text), PurePosixPath(scope)
    # Git archives include parent directory entries for a multipart scope.
    if not path.is_relative_to(scoped_root) and not (
        directory and scoped_root.is_relative_to(path)
    ):
        raise SourceManifestError(f"{label} must be within {scope!r}")
    return text


def _is_reparse_point(value: os.stat_result) -> bool:
    return bool(getattr(value, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


def _file_mode(value: os.stat_result) -> str:
    return "100755" if value.st_mode & 0o111 else "100644"


@dataclass(frozen=True, slots=True)
class _TreeSnapshot:
    directories: tuple[str, ...]
    files: tuple[dict[str, object], ...]


def _source_tree_snapshot(root: Path) -> _TreeSnapshot:
    directories: set[str] = set()
    files: dict[str, dict[str, object]] = {}
    pending: list[tuple[Path, str]] = [(root, "")]
    while pending:
        directory, directory_relative = pending.pop()
        try:
            observed_directory = directory.stat(follow_symlinks=False)
            if not stat.S_ISDIR(observed_directory.st_mode) or _is_reparse_point(
                observed_directory
            ):
                raise SourceManifestError(
                    f"source directory {directory_relative or '.'!r} is not stable"
                )
            with os.scandir(directory) as iterator:
                children = sorted(iterator, key=lambda entry: entry.name)
        except OSError as error:
            raise SourceManifestError(
                f"could not traverse source directory {directory_relative or '.'!r}"
            ) from error
        for child in children:
            if not directory_relative and child.name == ".git":
                continue
            relative = _relative_path(
                f"{directory_relative}/{child.name}".lstrip("/"), "source path"
            )
            path = Path(child.path)
            try:
                observed = child.stat(follow_symlinks=False)
            except OSError as error:
                raise SourceManifestError(f"could not inspect source path {relative!r}") from error
            if stat.S_ISLNK(observed.st_mode) or _is_reparse_point(observed):
                raise SourceManifestError(f"source path {relative!r} must not be a link")
            if stat.S_ISDIR(observed.st_mode):
                directories.add(relative)
                pending.append((path, relative))
            elif stat.S_ISREG(observed.st_mode):
                try:
                    digest = stable_file_sha256(path, label=f"source file {relative!r}")
                except CheckpointManifestError as error:
                    raise SourceManifestError(
                        f"could not hash stable source file {relative!r}"
                    ) from error
                files[relative] = {
                    "path": relative,
                    "mode": _file_mode(observed),
                    "size_bytes": observed.st_size,
                    "sha256": digest,
                }
            else:
                raise SourceManifestError(f"source path {relative!r} is not regular")
    return _TreeSnapshot(
        directories=tuple(sorted(directories)),
        files=tuple(files[path] for path in sorted(files)),
    )


def _parse_manifest(payload: bytes) -> dict[str, object]:
    try:
        raw = json.loads(payload, object_pairs_hook=_strict_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SourceManifestError("source manifest is not strict UTF-8 JSON") from error
    if not isinstance(raw, dict):
        raise SourceManifestError("source manifest must be a JSON object")
    _exact_fields(raw, _MANIFEST_FIELDS, "source manifest")
    if (
        type(raw["source_manifest_schema_version"]) is not int
        or raw["source_manifest_schema_version"] != 1
    ):
        raise SourceManifestError("source_manifest_schema_version must be 1")
    if payload != _canonical_json_bytes(raw):
        raise SourceManifestError("source manifest bytes are not canonical JSON")
    source_kind = _canonical_text(raw["source_kind"], "source manifest.source_kind")
    _hex_digest(raw["git_commit"], 40, "source manifest.git_commit")
    _hex_digest(raw["git_tree"], 40, "source manifest.git_tree")
    _hex_digest(raw["git_archive_sha256"], 64, "source manifest.git_archive_sha256")
    scope = _archive_scope(source_kind)
    if raw["archive_scope"] != scope:
        raise SourceManifestError(f"source manifest.archive_scope must be {scope!r}")

    raw_directories = raw["directories"]
    if not isinstance(raw_directories, list):
        raise SourceManifestError("source manifest.directories must be a list")
    directories = [
        _scoped_path(value, f"source manifest.directories[{index}]", scope=scope, directory=True)
        for index, value in enumerate(raw_directories)
    ]
    if directories != sorted(set(directories)):
        raise SourceManifestError("source manifest directories must be unique and sorted")

    raw_files = raw["files"]
    if not isinstance(raw_files, list) or not raw_files:
        raise SourceManifestError("source manifest.files must be a non-empty list")
    paths: list[str] = []
    for index, item in enumerate(raw_files):
        label = f"source manifest.files[{index}]"
        if not isinstance(item, dict):
            raise SourceManifestError(f"{label} must be an object")
        _exact_fields(item, _FILE_FIELDS, label)
        paths.append(_scoped_path(item["path"], f"{label}.path", scope=scope))
        if item["mode"] not in {"100644", "100755"}:
            raise SourceManifestError(f"{label}.mode must be 100644 or 100755")
        size = item["size_bytes"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise SourceManifestError(f"{label}.size_bytes must be an integer >= 0")
        _hex_digest(item["sha256"], 64, f"{label}.sha256")
    if paths != sorted(set(paths)):
        raise SourceManifestError("source manifest file paths must be unique and sorted")
    if set(paths) & set(directories):
        raise SourceManifestError("source manifest paths cannot be both files and directories")
    return raw


@dataclass(frozen=True, slots=True)
class VerifiedSourceManifest:
    """Identity of an exact, fully enumerated runtime source tree."""

    source_root: Path
    manifest_path: Path
    source_kind: str
    git_commit: str
    git_tree: str
    git_archive_sha256: str
    manifest_sha256: str
    directory_count: int
    file_count: int
    total_size_bytes: int


def verify_source_manifest(
    source: str | Path,
    manifest: str | Path,
    *,
    expected_manifest_sha256: str,
    expected_commit: str,
    expected_source_kind: str,
) -> VerifiedSourceManifest:
    """Verify every non-``.git`` source path without invoking Git."""
    root = Path(source).expanduser().resolve()
    if not root.is_dir():
        raise SourceManifestError("source root must be a local directory")
    expected_digest = _hex_digest(expected_manifest_sha256, 64, "expected source manifest SHA256")
    expected_git_commit = _hex_digest(expected_commit, 40, "expected source Git commit")
    expected_kind = _canonical_text(expected_source_kind, "expected source kind")
    try:
        manifest_snapshot = read_stable_file_snapshot(manifest, label="source manifest")
    except CheckpointManifestError as error:
        raise SourceManifestError("could not read stable source manifest") from error
    if manifest_snapshot.sha256 != expected_digest:
        raise SourceManifestError("source manifest does not match its expected SHA256")
    raw = _parse_manifest(manifest_snapshot.payload)
    if raw["source_kind"] != expected_kind:
        raise SourceManifestError("source manifest kind does not match the expected source kind")
    if raw["git_commit"] != expected_git_commit:
        raise SourceManifestError("source manifest commit does not match the expected Git commit")

    actual = _source_tree_snapshot(root)
    if list(actual.directories) != raw["directories"] or list(actual.files) != raw["files"]:
        raise SourceManifestError("source tree does not exactly match its sealed manifest")
    if _source_tree_snapshot(root) != actual:
        raise SourceManifestError("source tree changed during verification")
    return VerifiedSourceManifest(
        source_root=root,
        manifest_path=manifest_snapshot.path.resolve(),
        source_kind=expected_kind,
        git_commit=expected_git_commit,
        git_tree=str(raw["git_tree"]),
        git_archive_sha256=str(raw["git_archive_sha256"]),
        manifest_sha256=manifest_snapshot.sha256,
        directory_count=len(actual.directories),
        file_count=len(actual.files),
        total_size_bytes=sum(cast("int", item["size_bytes"]) for item in actual.files),
    )


@dataclass(frozen=True, slots=True)
class GeneratedSourceManifest:
    """Hashes emitted by the outside-container Git-archive generator."""

    git_commit: str
    git_tree: str
    git_archive_sha256: str
    manifest_sha256: str


def _run_git(checkout: Path, arguments: list[str]) -> bytes:
    executable = shutil.which("git")
    if executable is None:
        raise SourceManifestError("Git is required by the outside-container generator")
    try:
        return subprocess.run(
            [executable, "-C", str(checkout), *arguments],  # nosec B603
            check=True,
            capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise SourceManifestError(f"Git command failed: {' '.join(arguments)}") from error


def _publish_source_artifacts(
    archive_path: Path,
    archive: bytes,
    manifest_path: Path,
    manifest: bytes,
) -> None:
    try:
        with _published_files((archive_path, archive), (manifest_path, manifest)):
            if (
                stable_file_sha256(archive_path, label="published source archive")
                != sha256(archive).hexdigest()
                or stable_file_sha256(manifest_path, label="published source manifest")
                != sha256(manifest).hexdigest()
            ):
                raise SourceManifestError("published source artifacts failed stable rehash")
    except FileExistsError as error:
        raise SourceManifestError(
            "source artifact destination appeared during publication"
        ) from error
    except CheckpointManifestError as error:
        raise SourceManifestError("could not rehash published source artifacts") from error
    except RuntimeError as error:
        raise SourceManifestError(str(error)) from error


def _manifest_from_git_archive(
    archive: bytes, *, source_kind: str, git_commit: str, git_tree: str
) -> bytes:
    directories: set[str] = set()
    files: dict[str, dict[str, object]] = {}
    try:
        with tarfile.open(fileobj=BytesIO(archive), mode="r:") as handle:
            for member in handle.getmembers():
                relative = _relative_path(member.name.rstrip("/"), "Git archive path")
                if member.isdir():
                    directories.add(relative)
                elif member.isfile():
                    extracted = handle.extractfile(member)
                    if extracted is None:
                        raise SourceManifestError(f"could not read Git archive file {relative!r}")
                    payload = extracted.read()
                    if len(payload) != member.size:
                        raise SourceManifestError(f"Git archive file {relative!r} is truncated")
                    files[relative] = {
                        "path": relative,
                        "mode": "100755" if member.mode & 0o111 else "100644",
                        "size_bytes": len(payload),
                        "sha256": sha256(payload).hexdigest(),
                    }
                else:
                    raise SourceManifestError(
                        f"Git archive path {relative!r} is not a regular file or directory"
                    )
    except (tarfile.TarError, OSError) as error:
        raise SourceManifestError("could not parse exact Git archive") from error
    if not files:
        raise SourceManifestError("Git archive contains no source files")
    return _canonical_json_bytes(
        {
            "source_manifest_schema_version": 1,
            "source_kind": _canonical_text(source_kind, "source kind"),
            "git_commit": _hex_digest(git_commit, 40, "Git commit"),
            "git_tree": _hex_digest(git_tree, 40, "Git tree"),
            "git_archive_sha256": sha256(archive).hexdigest(),
            "archive_scope": _archive_scope(source_kind),
            "directories": sorted(directories),
            "files": [files[path] for path in sorted(files)],
        }
    )


def create_source_manifest_from_git_archive(
    checkout: str | Path,
    *,
    expected_commit: str,
    source_kind: str,
    archive_output: str | Path,
    manifest_output: str | Path,
) -> GeneratedSourceManifest:
    """Create a sealed runtime-source witness and its exact scoped Git archive."""
    root = Path(checkout).expanduser().resolve()
    if not root.is_dir():
        raise SourceManifestError("Git checkout must be a local directory")
    commit = _hex_digest(expected_commit, 40, "expected Git commit")
    top_level = _run_git(root, ["rev-parse", "--show-toplevel"]).decode().strip()
    if Path(top_level).resolve() != root:
        raise SourceManifestError("Git checkout must be the repository root")
    if _run_git(root, ["rev-parse", "HEAD"]).decode().strip() != commit:
        raise SourceManifestError("Git checkout HEAD does not match the expected commit")
    status_arguments = ["status", "--porcelain=v1", "--untracked-files=all"]
    if _run_git(root, status_arguments).strip():
        raise SourceManifestError("Git checkout has tracked or untracked modifications")
    tree = _hex_digest(
        _run_git(root, ["rev-parse", "HEAD^{tree}"]).decode().strip(), 40, "Git tree"
    )
    archive = _run_git(root, ["archive", "--format=tar", commit, "--", _archive_scope(source_kind)])
    manifest = _manifest_from_git_archive(
        archive, source_kind=source_kind, git_commit=commit, git_tree=tree
    )
    if (
        _run_git(root, ["rev-parse", "HEAD"]).decode().strip() != commit
        or _run_git(root, ["rev-parse", "HEAD^{tree}"]).decode().strip() != tree
        or _run_git(root, status_arguments).strip()
    ):
        raise SourceManifestError("Git checkout changed while its archive was generated")

    archive_path = Path(archive_output).expanduser().resolve()
    manifest_path = Path(manifest_output).expanduser().resolve()
    if archive_path == manifest_path:
        raise SourceManifestError("archive and source-manifest outputs must differ")
    _publish_source_artifacts(archive_path, archive, manifest_path, manifest)
    return GeneratedSourceManifest(
        git_commit=commit,
        git_tree=tree,
        git_archive_sha256=sha256(archive).hexdigest(),
        manifest_sha256=sha256(manifest).hexdigest(),
    )
