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


"""Strict JSON and no-clobber publication for calibration artifacts."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unicodedata
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePosixPath


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode()


def _fsync_directory(path: Path) -> None:
    directory_flag = getattr(os, "O_DIRECTORY", None)
    if directory_flag is None:
        # Python on Windows cannot portably open and fsync a directory. The
        # complete temporary file is still fsynced before its no-clobber link.
        return
    descriptor = os.open(path, os.O_RDONLY | directory_flag)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _unique_object(error=ValueError, message="duplicate JSON key {key!r}"):
    """Build a JSON object-pairs hook preserving the caller's error contract."""

    def decode(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise error(message.format(key=key))
            result[key] = value
        return result

    return decode


_reject_duplicate_json_keys = _unique_object()


def _check_fields(raw, expected, label, *, error) -> None:
    missing = expected - raw.keys()
    extra = raw.keys() - expected
    if missing or extra:
        raise error(
            f"{label} fields do not match the schema; "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )


def _hex_digest(value: object, length: int, label: str, *, error: type[ValueError]) -> str:
    if (
        not isinstance(value, str)
        or len(value) != length
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise error(f"{label} must be {length} lowercase hexadecimal characters")
    return value


def _manifest_text(value: object, label: str, *, error: type[ValueError]) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or unicodedata.normalize("NFC", value) != value
        or any(ord(character) < 32 for character in value)
    ):
        raise error(f"{label} must be non-empty canonical NFC text")
    return value


def _manifest_path(value, label, *, error, reserved_file=None, exclude_git=False):
    text = _manifest_text(value, label, error=error)
    path = PurePosixPath(text)
    if (
        not path.parts
        or path.is_absolute()
        or text != path.as_posix()
        or "\\" in text
        or ".." in path.parts
        or text == reserved_file
        or (exclude_git and path.parts[0] == ".git")
    ):
        raise error(f"{label} must be a canonical relative POSIX path")
    return text


def _json_object(payload: bytes, *, label: str) -> dict[str, object]:
    try:
        raw = json.loads(payload, object_pairs_hook=_reject_duplicate_json_keys)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{label} is invalid JSON: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return raw


def _identity(info):
    if (
        not info.st_ino
        or not stat.S_ISREG(info.st_mode)
        or getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    ):
        return None
    return info.st_dev, info.st_ino


def _unlink_if_identity(path: Path, identity: tuple[int, int], *, sync=True) -> None:
    """Leave any replacement created by a competing writer alone."""
    try:
        observed = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return
    if _identity(observed) == identity:
        path.unlink()
        if sync:
            _fsync_directory(path.parent)


def _temporary_payload(destination: Path, payload: bytes) -> tuple[Path, tuple[int, int], int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    path = Path(name)
    identity = None
    try:
        identity = _identity(os.fstat(fd))
        if identity is None:
            raise RuntimeError("temporary file has no stable identity")
        with os.fdopen(os.dup(fd), "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        return path, identity, fd
    except BaseException:
        os.close(fd)
        if identity is not None:
            _unlink_if_identity(path, identity)
        raise


def _link_output(temporary: Path, destination: Path, *, expected=None, sync=_fsync_directory):
    identity = _identity(temporary.stat(follow_symlinks=False))
    if identity is None or (expected is not None and identity != expected):
        raise RuntimeError("temporary file changed before publication")
    os.link(temporary, destination, follow_symlinks=False)
    try:
        if _identity(destination.stat(follow_symlinks=False)) != identity:
            raise RuntimeError("destination changed during publication")
        _unlink_if_identity(temporary, identity, sync=False)
        sync(destination.parent)
    except BaseException:
        _unlink_if_identity(destination, identity)
        raise
    return identity


@contextmanager
def _published_files(*outputs: tuple[Path, bytes]):
    """Stage all bytes first and roll back the linked files if a later check fails."""
    with ExitStack() as resources, ExitStack() as rollback:
        staged = []
        for path, payload in outputs:
            temporary, identity, fd = _temporary_payload(path, payload)
            # Keep the inode pinned through verification where open files can be unlinked.
            if os.name == "nt":
                os.close(fd)
            else:
                resources.callback(os.close, fd)
            resources.callback(_unlink_if_identity, temporary, identity)
            staged.append((path, temporary, identity))
        for path, temporary, identity in staged:
            _link_output(temporary, path, expected=identity)
            rollback.callback(_unlink_if_identity, path, identity)
        yield
        rollback.pop_all()


def _publish_bytes(path: Path, payload: bytes) -> None:
    with _published_files((path, payload)):
        pass
