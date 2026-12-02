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

"""Committed rank-local repair generations, without duplicating frozen models."""

import hashlib
import io
import json
import logging
import os
import random
import shutil
import time
import uuid
from collections.abc import Sequence
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_map

from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.quantization.utils.core_utils import (
    enable_weight_access_and_writeback,
    module_name_maps,
    requires_weight_materialization,
)

__all__ = ["BypassCheckpoint"]

_LOG = logging.getLogger(__name__)


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_hash(digest, value):
    if isinstance(value, DTensor):
        digest.update(str((value.device_mesh.mesh.tolist(), value.placements)).encode())
        value = value.to_local()
    if hasattr(value, "get_qtensor"):
        native = value.get_qtensor()
        digest.update(f"{type(native).__module__}.{type(native).__qualname__}".encode())
        digest.update(_batch_hash(_semantic_config(native.metadata)).encode())
        value = native._quantized_data
    value = value.detach()
    if value.numel() * value.element_size() <= 8 * 1024 * 1024:
        digest.update(memoryview(value.contiguous().reshape(-1).view(torch.uint8).cpu().numpy()))
        return
    rows = max(1, (8 * 1024 * 1024) // (value[0].numel() * value.element_size()))
    for chunk in value.split(rows, dim=0):
        _tensor_hash(digest, chunk.squeeze(0) if chunk.shape[0] == 1 else chunk)


def _model_hash(model, *, buffers_only=False):
    digest = hashlib.sha256()
    names = module_name_maps(model)

    def visit(name, module):
        # Resident DTensors retain their rank-local identity; do not gather them.
        # Accelerate access is limited to this registering owner and its quantizers,
        # with recursive hashing inside the window before placement is restored.
        materialize = any(
            value is not None and value.is_meta
            for value in (*module._parameters.values(), *module._buffers.values())
        )
        if buffers_only and not any(
            value is not None and value.is_meta
            for child in module.modules()
            if child is module or isinstance(child, TensorQuantizer)
            for value in child._buffers.values()
        ):
            # Ordinary offloaded parameter owners without meta buffers need no
            # access window for this check. Quantizer buffers still load with
            # their weight owner rather than acquiring independent ownership.
            materialize = False
        if materialize and (
            not requires_weight_materialization(module, model, names)
            or any(
                value is not None and value.is_meta
                for child in module.modules()
                if child is not module
                for value in (
                    *child._parameters.values(),
                    *(
                        buffer
                        for key, buffer in child._buffers.items()
                        if not isinstance(child, TensorQuantizer)
                    ),
                )
            )
        ):
            # Quantizer buffers belong with this weight owner. Other
            # descendant state needs its own bounded access window.
            # The canonical context walks descendants; do not silently onload a
            # frozen model under a composite/ancestor owner, even without preloading.
            raise ValueError(
                "Checkpoint identity requires individually accessible offload weight owners; "
                "composite/ancestor ownership, including non-preload hooks, is unsupported."
            )
        context = (
            enable_weight_access_and_writeback(module, model, names, writeback=False)
            if materialize
            else nullcontext()
        )
        with context:
            # Own state only: state_dict() here would traverse offloaded descendants
            # before their access windows and retain a full model of stale meta refs.
            state = {}
            if buffers_only:
                state.update(
                    (key, value)
                    for key, value in module._buffers.items()
                    if value is not None and key not in module._non_persistent_buffers_set
                )
                if type(module).get_extra_state is not torch.nn.Module.get_extra_state:
                    state["_extra_state"] = module.get_extra_state()
            else:
                module._save_to_state_dict(state, prefix="", keep_vars=True)
            state.update(
                ("_non_persistent_buffer." + key, value)
                for key, value in module._buffers.items()
                if not buffers_only
                and key in module._non_persistent_buffers_set
                and value is not None
            )
            for local_name, value in state.items():
                digest.update(str((name, local_name)).encode())
                if isinstance(value, torch.Tensor):
                    digest.update(str((tuple(value.shape), value.dtype)).encode())
                    _tensor_hash(digest, value)
                else:
                    digest.update(_batch_hash(value, ordered=True).encode())
            if not buffers_only:
                if isinstance(module, TensorQuantizer):
                    settings = module.attribute_config_from_modelopt_state(
                        module.get_modelopt_state(properties_only=True)
                    )
                    # Calibration objects are not execution configuration. Their
                    # live collection flags are bound separately below.
                    settings.pop("calibrator", None)
                    settings.update(if_quant=module._if_quant, if_calib=module._if_calib)
                    digest.update(_batch_hash(_semantic_config(settings)).encode())
                # Ordinary options are not always present in extra_repr (e.g. MHA
                # num_heads). Bind public scalars without serializing arbitrary objects.
                scalar = (str, int, float, bool, torch.dtype, type(None))
                options = {
                    key: value
                    for key, value in vars(module).items()
                    if not key.startswith("_")
                    and key not in {"training", "name_or_path", "transformers_version"}
                    and (
                        isinstance(value, scalar)
                        or (
                            isinstance(value, (tuple, list))
                            and all(isinstance(item, scalar) for item in value)
                        )
                    )
                }
                # Existing semantic protocols cover custom execution state. Original
                # Python implementations and external state must remain unchanged.
                digest.update(
                    _batch_hash(
                        [
                            name,
                            f"{type(module).__module__}.{type(module).__qualname__}",
                            module.extra_repr(),
                            _semantic_config(options),
                        ]
                    ).encode()
                )
                native = getattr(module, "_native_weight_meta", None)
                if native is not None:
                    digest.update(_batch_hash(_semantic_config(native)).encode())
                config = getattr(module, "config", None)
                if isinstance(config, dict) or callable(getattr(config, "to_dict", None)):
                    digest.update(b"module_config:")
                    digest.update(_batch_hash(_semantic_config(config)).encode())
            # _modules retains registration order and shared-module paths.
            for child_name, child in module._modules.items():
                if child is not None:
                    visit(f"{name}.{child_name}" if name else child_name, child)

    visit("", model)
    return digest.hexdigest()


def _semantic_config(value):
    if callable(getattr(value, "to_dict", None)):
        original, value = value, value.to_dict()
        # Keep live subconfigs so their omitted execution choices are included too.
        for name in value:
            nested = getattr(original, name, None)
            if callable(getattr(nested, "to_dict", None)):
                value[name] = nested
        # HF omits these when saving, although they affect execution precision/math.
        for name in ("distributed_config", "_attn_implementation", "_experts_implementation"):
            if hasattr(original, name):
                value[name] = getattr(original, name)
    if isinstance(value, dict):
        return {
            key: _semantic_config(item)
            for key, item in value.items()
            if key not in {"_name_or_path", "_commit_hash", "transformers_version"}
        }
    if isinstance(value, (list, tuple)):
        return [_semantic_config(item) for item in value]
    if isinstance(value, (torch.dtype, Path)):
        return str(value)
    return value


def _batch_hash(batch, *, ordered=False):
    digest = hashlib.sha256()

    def update(value):
        if isinstance(value, torch.Tensor):
            digest.update(str((tuple(value.shape), value.dtype, value.stride())).encode())
            _tensor_hash(digest, value)
        elif isinstance(value, dict):
            digest.update(str(("dict", len(value))).encode())
            keys = (
                value if ordered else sorted(value, key=lambda key: (type(key).__name__, str(key)))
            )
            for key in keys:
                update(key)
                update(value[key])
        elif isinstance(value, (tuple, list)):
            digest.update(str((type(value).__name__, len(value))).encode())
            for item in value:
                update(item)
        elif value is None or isinstance(value, (str, int, float, bool)):
            digest.update(json.dumps([type(value).__name__, value]).encode())
        else:
            raise ValueError(
                "Checkpoint identity requires tensor or JSON-compatible leaves; "
                f"got {type(value).__name__}"
            )

    update(batch)
    return digest.hexdigest()


def _data_identity(loader, max_batches):
    if isinstance(loader, Sequence):
        length = len(loader)
        count = min(length, max_batches)
        digest = hashlib.sha256(str(length).encode())
        for index in range(count):
            digest.update(_batch_hash(loader[index], ordered=True).encode())
        return {
            "kind": "sequence",
            "length": length,
            "prefix_batches": count,
            "sha256": digest.hexdigest(),
        }
    if (
        callable(getattr(loader, "state_dict", None))
        and callable(getattr(loader, "load_state_dict", None))
        and getattr(loader, "data_identity", None) is not None
    ):
        # Match the committed shard's safe reader before any batches or updates.
        # The save path repeats this check because cursor types can change later.
        with io.BytesIO() as stream:
            torch.save(loader.state_dict(), stream)
            try:
                stream.seek(0)
                torch.load(stream, map_location="meta", weights_only=True)
            except Exception:
                stream.seek(0)
                torch.load(stream, map_location="cpu", weights_only=True)
        return {
            "kind": "stateful",
            "identity": loader.data_identity,
            # JSON coerces integer keys to strings; retain the caller's typed
            # identity so coercion cannot collapse distinct data revisions.
            "sha256": _batch_hash(loader.data_identity),
        }
    raise ValueError(
        "Checkpointing needs a replayable Sequence or a stateful loader with data_identity"
    )


def _rng_state(devices):
    state = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "numpy": (state[0], state[1].tolist(), *state[2:]),
        "cuda": {device: torch.cuda.get_rng_state(device) for device in devices},
    }


def _restore_rng_state(state):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy[0], np.array(numpy[1], dtype=np.uint32), *numpy[2:]))
    for device, value in state["cuda"].items():
        torch.cuda.set_rng_state(value, device)


def _optimizer_state(optimizer, fields):
    names = {id(value): name for name, value in fields.items()}
    groups = [
        {
            **{key: value for key, value in group.items() if key != "params"},
            "params": [names[id(parameter)] for parameter in group["params"]],
        }
        for group in optimizer.param_groups
    ]
    state = {
        names[id(parameter)]: tree_map(
            lambda v: v.detach().cpu() if isinstance(v, torch.Tensor) else v, values
        )
        for parameter, values in optimizer.state.items()
    }
    return {"groups": groups, "state": state}


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sync_directory_ancestry(path, boundary):
    directory = Path(path).resolve()
    device = directory.stat().st_dev
    while True:
        _sync_directory(directory)
        parent = directory.parent
        if directory in (boundary, parent) or parent.stat().st_dev != device:
            return
        directory = parent


def _write_json(path, value):
    with path.open("w") as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())


class _CheckpointRanks:
    def __init__(self, group=None, *, distributed=False):
        self.group = group
        self.distributed = distributed
        self.rank = dist.get_rank(group) if distributed else 0
        self.size = dist.get_world_size(group) if distributed else 1
        self.coordinator = dist.get_global_rank(group, 0) if group is not None else 0

    def _gather(self, value):
        if self.size == 1:
            return [value]
        values: list[Any] = [None] * self.size
        dist.all_gather_object(values, value, group=self.group)
        return values

    def _coordinate(self, operation):
        result: list[dict[str, Any]] = [{}]
        if self.rank == 0:
            try:
                result[0] = {"value": operation()}
            except Exception as exc:
                result[0] = {"error": f"{type(exc).__name__}: {exc}"}
        if self.size > 1:
            dist.broadcast_object_list(result, src=self.coordinator, group=self.group)
        if "error" in result[0]:
            raise ValueError("Bypass checkpoint transaction failed: " + result[0]["error"])
        return result[0]["value"]


class BypassCheckpoint(_CheckpointRanks):
    """Commit every rank's auxiliary state before retiring the prior generation.

    Persistent teacher execution state must remain immutable. Nonpersistent buffers
    must be derived caches; mutable semantic state belongs in persistent buffers
    or extra state so save-time admission can reject an unsupported teacher.
    """

    def __init__(
        self, student, teacher, config, runtime=None, *, dataloader, devices, dependencies=()
    ):
        """Bind committed state to immutable inputs, the recipe and realized owners."""
        super().__init__(
            runtime.checkpoint_group() if runtime is not None else None,
            distributed=runtime is not None,
        )
        self.directory = config.checkpoint_dir
        self.num_steps = config.num_steps
        self.identity = None
        error = None
        try:
            if self.directory is not None:
                if not hasattr(os, "O_DIRECTORY"):
                    raise ValueError("Bypass checkpointing requires POSIX directory sync support")
                root = Path(self.directory).resolve()
                digest = hashlib.sha256(os.fsencode(root)).hexdigest()
                self._creation_marker = f".bypass-creating-{digest}"
                ancestor = root
                while not ancestor.exists():
                    ancestor = ancestor.parent
                # A previous process may have made these entries visible before
                # syncing them. Its marker identifies the original durable parent.
                # Testing an exact name needs only search permission on ancestors.
                _sync_directory(ancestor)
                self._durable_directory = ancestor
                for parent in (ancestor, *ancestor.parents):
                    try:
                        (parent / self._creation_marker).lstat()
                    except FileNotFoundError:
                        continue
                    self._durable_directory = parent
                    break
            model_identities = {}
            for role, model in (("student", student), ("teacher", teacher)):
                _LOG.info("Bypass checkpoint: reading all %s model bytes for identity", role)
                started = time.perf_counter()
                model_identities[role] = _model_hash(model)
                _LOG.info(
                    "Bypass checkpoint: %s identity completed in %.3f seconds",
                    role,
                    time.perf_counter() - started,
                )
            self.teacher = teacher
            self.teacher_buffers = _model_hash(teacher, buffers_only=True)
            batch_size = config.global_batch_size if runtime is None else runtime.local_batch_size
            self.identity = {
                **model_identities,
                "config": config.model_dump(
                    exclude={"checkpoint_dir", "resume_from", "checkpoint_interval"}
                ),
                "topology": runtime.checkpoint_topology() if runtime is not None else None,
                "cuda_devices": sorted(devices),
                # Positive batches consume at most one item per sample; include
                # the priming window even for zero updates, and one saved lookahead.
                "data": _data_identity(dataloader, max(1, config.num_steps) * batch_size + 1),
                "runtime": {
                    "bypass_recipe": 1,
                    "torch": str(torch.__version__),
                    "matmul_precision": torch.get_float32_matmul_precision(),
                    "tf32": torch.backends.cuda.matmul.allow_tf32,
                    "deterministic": torch.are_deterministic_algorithms_enabled(),
                },
            }
            for dependency in dependencies:
                self.identity["runtime"][dependency] = version(dependency)
            # Fail before training on unsupported leaves and compare the exact
            # representation written to every JSON receipt on the first save.
            self.identity = json.loads(json.dumps(self.identity, allow_nan=False))
        except Exception as exc:
            error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
        errors = [value for value in self._gather(error) if value]
        if errors:
            raise ValueError("Bypass checkpoint identity failed: " + "; ".join(errors))

    def restore_data_cursor(self, restore):
        """Validate every rank's next-sample cursor before any training collective."""
        result, error = None, None
        try:
            result = restore()
        except Exception as exc:
            error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
        errors = [value for value in self._gather(error) if value is not None]
        if errors:
            raise ValueError("Bypass checkpoint sample order differs: " + "; ".join(errors))
        return result

    def save(self, step, *, fields, optimizers, data_position, rng_state):
        """Write/fsync all shards, commit a manifest, then retire the old state."""
        root = Path(self.directory)
        state, error = None, None
        try:
            # Persistent execution state must remain immutable when it is not
            # restored here. Derived nonpersistent caches (e.g. RoPE frequencies)
            # may refresh during forward; the full startup identity still binds them.
            if _model_hash(self.teacher, buffers_only=True) != self.teacher_buffers:
                raise ValueError(
                    "Bypass checkpoint teacher persistent buffers or extra state changed during training"
                )
            state = {
                "step": step,
                "fields": {name: value.detach().cpu() for name, value in fields.items()},
                "optimizers": {
                    name: _optimizer_state(optimizer, fields)
                    for name, optimizer in optimizers.items()
                },
                "data_position": data_position,
                "rng_state": rng_state,
            }
        except Exception as exc:
            error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
        reports = self._gather({"error": error, "identity": self.identity})
        errors = [value["error"] for value in reports if value["error"]]
        if errors:
            raise ValueError("; ".join(errors))

        def begin():
            destination = root.resolve()
            if destination != self._durable_directory:
                marker = self._durable_directory / self._creation_marker
                # Persist the boundary before creating anything that a fresh
                # process might otherwise mistake for an already durable root.
                marker.mkdir(exist_ok=True)
                _sync_directory(self._durable_directory)
                root.mkdir(parents=True, exist_ok=True)
                _sync_directory_ancestry(root, self._durable_directory)
                marker.rmdir()
                _sync_directory(self._durable_directory)
                self._durable_directory = destination
            else:
                _sync_directory(destination)
            previous = None
            if (root / "latest").exists():
                previous = (root / "latest").read_text().strip()
                if previous in {"", ".", ".."} or Path(previous).name != previous:
                    raise ValueError("Invalid Bypass latest pointer")
                manifest = json.loads((root / previous / "COMMITTED.json").read_text())
                identities = {str(rank): value["identity"] for rank, value in enumerate(reports)}
                if manifest["step"] >= step or json.dumps(
                    manifest["identities"], sort_keys=True
                ) != json.dumps(identities, sort_keys=True):
                    raise ValueError(
                        "Checkpoint directory contains another or newer run; resume it or choose a new directory"
                    )
            name = f"step-{step:06d}-{uuid.uuid4().hex}"
            (root / (".pending-" + name)).mkdir(mode=0o700)
            return name, previous

        name, previous = self._coordinate(begin)
        pending = root / (".pending-" + name)
        shard = pending / f"rank-{self.rank}.pt"
        temporary = root / (".latest-" + name)
        receipt = None
        try:
            with shard.open("wb") as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            # Use the actual safe reader before committing arbitrary caller state.
            # Meta mapping avoids tensor allocation when supported; the CPU
            # reader is authoritative when meta cannot rebuild the payload.
            try:
                torch.load(shard, map_location="meta", weights_only=True)
            except Exception:
                torch.load(shard, map_location="cpu", weights_only=True)
            receipt = {"step": step, "identity": self.identity, "sha256": _file_hash(shard)}
            _write_json(pending / f"rank-{self.rank}.json", receipt)
            _sync_directory(pending)
        except Exception as exc:
            receipt = {"error": f"rank {self.rank}: {type(exc).__name__}: {exc}"}
        receipts = self._gather(receipt)
        errors = [value["error"] for value in receipts if "error" in value]

        def retire_previous():
            if previous and previous not in {".", "..", name} and Path(previous).name == previous:
                old = root / previous
                try:
                    if not old.is_symlink() and (old / "COMMITTED.json").is_file():
                        shutil.rmtree(old)
                except OSError as exc:
                    _LOG.warning(
                        "Bypass checkpoint committed but could not retire %s: %s", old, exc
                    )

        def recover():
            current = (root / "latest").read_text().strip() if (root / "latest").is_file() else None
            if current == name:
                # The pointer advanced. Only a failed recovery sync makes this
                # published generation's durability uncertain.
                try:
                    _sync_directory(root)
                except Exception as exc:
                    return True, f"{type(exc).__name__}: {exc}"
                retire_previous()
                return True, None
            for path in (pending, root / name):
                if path.exists():
                    shutil.rmtree(path)
            temporary.unlink(missing_ok=True)
            _sync_directory(root)
            return False, None

        def commit():
            for rank, expected in enumerate(receipts):
                actual = json.loads((pending / f"rank-{rank}.json").read_text())
                if (
                    json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True)
                    or actual["step"] != step
                ):
                    raise ValueError("Bypass checkpoint rank receipts disagree.")
            manifest = {
                "step": step,
                "world_size": self.size,
                "identities": {str(rank): value["identity"] for rank, value in enumerate(receipts)},
                "shards": {
                    f"rank-{rank}.pt": value["sha256"] for rank, value in enumerate(receipts)
                },
            }
            _write_json(pending / "COMMITTED.json", manifest)
            _sync_directory(pending)
            os.replace(pending, root / name)
            _sync_directory(root)
            with temporary.open("w") as stream:
                stream.write(name + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, root / "latest")
            _sync_directory(root)
            retire_previous()
            return str(root / name)

        try:
            if errors:
                raise ValueError("Bypass checkpoint shards failed: " + "; ".join(errors))
            return Path(self._coordinate(commit))
        except Exception as primary:
            try:
                published, sync_error = self._coordinate(recover)
            except Exception as cleanup:
                primary.add_note(f"Bypass checkpoint cleanup also failed: {cleanup}")
            else:
                if published:
                    if sync_error is None:
                        return root / name
                    raise ValueError(
                        f"Bypass checkpoint durability uncertain for {root / name}: {primary}; "
                        f"recovery sync failed: {sync_error}. After storage recovers, inspect latest "
                        "and resume its validated generation; do not retry an unrelated same-step save."
                    ) from primary
            raise

    def load(self, directory):
        """Validate collectively before restoring; callers must serialize loads and saves.

        Saving may retire the generation a concurrent reader has resolved. This directory
        supports one writer and no overlapping loads, including resume-only readers.
        """

        def resolve():
            root = Path(directory).resolve()
            if (root / "latest").is_file():
                name = (root / "latest").read_text().strip()
                if name in {"", ".", ".."} or Path(name).name != name:
                    raise ValueError("Invalid Bypass checkpoint latest pointer.")
                root = (root / name).resolve()
            if root.name.startswith(".pending-"):
                raise ValueError("Cannot resume an unpublished pending checkpoint generation.")
            if not (root / "COMMITTED.json").is_file():
                raise ValueError("Bypass checkpoint generation is incomplete.")
            return str(root)

        root = Path(self._coordinate(resolve))
        error = None
        state = None
        manifest = None
        try:
            manifest = json.loads((root / "COMMITTED.json").read_text())
            identities: dict[str, Any] = manifest["identities"]
            if manifest["world_size"] != self.size or json.dumps(
                identities[str(self.rank)], sort_keys=True
            ) != json.dumps(self.identity, sort_keys=True):
                raise ValueError(
                    "Bypass checkpoint identity differs for input, topology, CUDA device scope or configuration."
                )
            if set(manifest["shards"]) != {f"rank-{rank}.pt" for rank in range(self.size)}:
                raise ValueError("Bypass checkpoint does not contain every rank.")
            shard = root / f"rank-{self.rank}.pt"
            if _file_hash(shard) != manifest["shards"][shard.name]:
                raise ValueError("Bypass checkpoint shard failed integrity validation.")
            state = torch.load(shard, map_location="cpu", weights_only=True)
            step = manifest["step"]
            if (
                type(step) is not int
                or not 0 <= step <= self.num_steps
                or type(state.get("step")) is not int
                or state["step"] != step
            ):
                raise ValueError("Checkpoint manifest/shard step differs or is outside the recipe.")
        except Exception as exc:
            error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
        errors = [value for value in self._gather(error) if value is not None]
        if errors:
            raise ValueError("Bypass checkpoint validation failed: " + "; ".join(errors))
        assert manifest is not None
        return manifest["step"], state

    def restore_training_state(self, state, fields, optimizers):
        """Validate every owner before changing masters or name-keyed Lion state."""
        error = None
        names = {id(parameter): name for name, parameter in fields.items()}
        try:
            if (
                state["fields"].keys() != fields.keys()
                or state["optimizers"].keys() != optimizers.keys()
            ):
                raise ValueError("Bypass native field ownership differs")
            for name, parameter in fields.items():
                saved = state["fields"][name]
                if saved.shape != parameter.shape or saved.dtype != torch.float32:
                    raise ValueError("Bypass native field shape or precision differs")
            for name, optimizer in optimizers.items():
                saved = state["optimizers"][name]
                current = optimizer.param_groups
                if len(current) != len(saved["groups"]):
                    raise ValueError("Bypass optimizer groups differ")
                for group, previous in zip(current, saved["groups"], strict=True):
                    if {names[id(p)] for p in group["params"]} != set(previous["params"]):
                        raise ValueError("Bypass optimizer field ownership differs")
                owned = {names[id(parameter)] for group in current for parameter in group["params"]}
                for field, values in saved["state"].items():
                    if field not in owned or set(values) != {"exp_avg"}:
                        raise ValueError("Bypass Lion state contains an unknown native field")
                    if (
                        values["exp_avg"].shape != fields[field].shape
                        or values["exp_avg"].dtype != torch.float32
                    ):
                        raise ValueError("Bypass Lion moment shape or precision differs")
        except Exception as exc:
            error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
        errors = [value for value in self._gather(error) if value]
        if errors:
            raise ValueError("; ".join(errors))
        with torch.no_grad():
            for name, parameter in fields.items():
                parameter.copy_(state["fields"][name])
        for name, optimizer in optimizers.items():
            saved = state["optimizers"][name]
            current = optimizer.state_dict()
            restored: dict[str, Any] = {"state": {}, "param_groups": []}
            for group, index_group, previous in zip(
                optimizer.param_groups, current["param_groups"], saved["groups"], strict=True
            ):
                restored["param_groups"].append({**previous, "params": index_group["params"]})
                for parameter, index in zip(group["params"], index_group["params"], strict=True):
                    field = names[id(parameter)]
                    if field in saved["state"]:
                        restored["state"][index] = saved["state"][field]
            optimizer.load_state_dict(restored)
