# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Megatron core distributed checkpointing plugin for sharded ``modelopt_state``."""

# TODO: Add unit tests for this plugin
import copy
import hashlib
import os
import re
import warnings
from contextlib import contextmanager
from functools import partial, wraps
from pathlib import Path
from typing import Any

import torch
from megatron.core import dist_checkpointing, mpu
from megatron.core.dist_checkpointing.mapping import ShardedTensorFactory
from megatron.core.dist_checkpointing.strategies.common import COMMON_STATE_FNAME
from megatron.core.dist_checkpointing.strategies.torch import TorchDistLoadShardedStrategy
from megatron.core.dist_checkpointing.validation import StrictHandling
from megatron.core.transformer.module import Float16Module

import modelopt
import modelopt.torch.opt as mto
import modelopt.torch.utils.distributed as dist
from modelopt.torch.opt.conversion import _validate_modelopt_state
from modelopt.torch.utils import safe_load
from modelopt.torch.utils.network import SUPPORTED_WRAPPERS

SUPPORTED_WRAPPERS[Float16Module] = "module"

_MLM_CHECKPOINTING = "megatron.core.post_training.modelopt.checkpointing"


def _deprecated(replacement: str, until: str = ""):
    """Warn on each call that the decorated function is deprecated in favour of ``replacement``."""

    def decorate(fn):
        @wraps(fn)
        def deprecated_fn(*args, **kwargs):
            # FutureWarning, not DeprecationWarning: the callers are libraries (Megatron-LM,
            # Megatron-Bridge), where Python hides DeprecationWarning by default.
            warnings.warn(
                f"modelopt.torch.opt.plugins.mcore_dist_checkpointing.{fn.__name__} is deprecated "
                f"and will be removed in a future release. Use {replacement} instead{until}.",
                FutureWarning,
                stacklevel=2,
            )
            return fn(*args, **kwargs)

        return deprecated_fn

    return decorate


@_deprecated(f"{_MLM_CHECKPOINTING}.remove_per_module_state")
def remove_per_module_state(
    modelopt_state: dict[str, Any],
) -> None:
    """Remove metadata from the modelopt_state.

    The metadata of the modelopt_state contains keys which may change with different pipeline
    and expert parallelism. As a result, the metadata must be stored as several ShardedObject with
    global and local layer offset mapping.

    Args:
        modelopt_state: the state_dict that contains all algorithms that have been applied
            to the given model.
    """
    if "modelopt_state_dict" not in modelopt_state:
        return

    for mode, config in modelopt_state["modelopt_state_dict"]:
        metadata = config.get("metadata", None)
        if metadata is not None:
            _ = metadata.pop("quantizer_state", None)
            _ = metadata.pop("subnet_config", None)
            _ = metadata.pop("real_quantizer_state", None)
            _ = metadata.pop("q_tensor_state", None)
        else:
            config["metadata"] = {}


@_deprecated(f"{_MLM_CHECKPOINTING}.save_modelopt_state")
def save_modelopt_state(model: list[torch.nn.Module], state_dict: dict[str, Any]) -> None:
    """Save modelopt_state as a part of the per rank state_dict.

    NOTE: Only used for Megatron-LM.

    Args:
        model: the modelopt optimized model
        state_dict: the current modelopt optimized model state_dict to store
    """
    if not mto.ModeloptStateManager.is_converted(model[0]):
        return
    if len(model) == 1:
        state_dict["modelopt_state"] = mto.modelopt_state(model[0])
    else:
        for i in range(len(model)):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            state_dict[f"modelopt_state_{i}"] = mto.modelopt_state(model[i])


@_deprecated("modelopt.torch.opt.restore_from_modelopt_state on each model chunk")
def restore_modelopt_state(model: list[torch.nn.Module], state_dict: dict[str, Any]) -> None:
    """Restore modelopt_state from the per rank state_dict.

    NOTE: Only used for Megatron-LM.

    Args:
        model: the model to restore the modelopt optimization
        state_dict: the loaded state_dict to extract
    """
    if (
        len(model) == 1
        and "modelopt_state" in state_dict
        and not mto.ModeloptStateManager.is_converted(model[0])
    ):
        model[0] = mto.restore_from_modelopt_state(model[0], state_dict["modelopt_state"])
    else:
        for i in range(len(model)):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            if f"modelopt_state_{i}" in state_dict and not mto.ModeloptStateManager.is_converted(
                model[i]
            ):
                model[i] = mto.restore_from_modelopt_state(
                    model[i], state_dict[f"modelopt_state_{i}"]
                )


@_deprecated(f"{_MLM_CHECKPOINTING}.save_sharded_modelopt_state")
def save_sharded_modelopt_state(
    model: list[torch.nn.Module],
    checkpoint_name: str | Path,
    sharded_strategy: tuple[str, int] | None = None,
    prefix: str = "",
) -> None:
    """Save modelopt_state in the sharded state_dict format.

    Args:
        model: the model to restore the modelopt optimization
        checkpoint_name: the checkpoint folder path
        sharded_strategy: configures sharded tensors saving behavior and backend
        prefix: the prefix to add to the modelopt_state keys ("model." for NeMo)
    """
    modelopt_state = None

    def prepare():
        nonlocal modelopt_state
        if not mto.ModeloptStateManager.is_converted(model[0]):
            return False
        if len(model) > 1:
            raise ValueError("sharded_modelopt_state does not support virtual pipeline parallel!")
        modelopt_state = copy.deepcopy(mto.modelopt_state(model[0]))
        remove_per_module_state.__wrapped__(modelopt_state)
        return True

    def agree(prepared):
        if any(prepared) and not all(prepared):
            raise RuntimeError("ModelOpt checkpoint state is present on only some ranks.")
        return all(prepared)

    # Exchange readiness only. Each rank keeps its own prepared metadata for the writer.
    if not dist.all_reduce("Prepare sharded ModelOpt state", prepare, agree):
        return
    assert modelopt_state is not None
    modelopt_checkpoint_name = f"{checkpoint_name}/modelopt_state"
    dist.broadcast_from(
        "Create sharded ModelOpt state directory",
        lambda: os.makedirs(modelopt_checkpoint_name, exist_ok=True),
    )
    dist_checkpointing.save(modelopt_state, modelopt_checkpoint_name, sharded_strategy)


def _load_extra_state(
    model: torch.nn.Module,
    checkpoint_name: str | Path,
    prefix: str,
    *,
    metadata: dict[str, Any] | None = None,
):
    """``model``'s extra state from the checkpoint, and its sharded objects, by state-dict name."""
    # Planning is local: a rank whose plan fails must not leave its peers in the load.
    with dist.fail_together("ModelOpt's extra-state plan"):
        sharded_state_dict = model.sharded_state_dict(prefix=prefix, metadata=metadata)
        # Tell each module that asks whether Megatron shards its weight through a factory (e.g.
        # by component), which its own sharded_state_dict() can't see.
        for name, module in model.named_modules():
            note_weight_sharding = getattr(module, "modelopt_note_weight_sharding", None)
            weight = sharded_state_dict.get(f"{prefix}{_checkpoint_name(name)}.weight")
            if callable(note_weight_sharding) and weight is not None:
                note_weight_sharding(by_factory=isinstance(weight, ShardedTensorFactory))
    extra_sharded_state_dict = {k: v for k, v in sharded_state_dict.items() if "_extra_state" in k}
    extra_state_dict = dist_checkpointing.load(
        extra_sharded_state_dict,
        checkpoint_name,
        TorchDistLoadShardedStrategy(),
        strict=StrictHandling.LOG_UNEXPECTED,
    )
    shards = {
        k[len(prefix) :]: v
        for k, v in extra_sharded_state_dict.items()
        if k.startswith(prefix) and hasattr(v, "key")
    }
    return shards, {
        k[len(prefix) :]: v for k, v in extra_state_dict.items() if k.startswith(prefix)
    }


def _load_extra_state_from_sharded_checkpoint(
    model: torch.nn.Module,
    checkpoint_name: str | Path,
    prefix: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Load extra state from sharded checkpoint.

    Note: since extra_state is a subset of full the sharded_state_dict, we use
        strict=StrictHandling.LOG_UNEXPECTED instead of LOG_ALL.

    Args:
        model: the model to load extra state into
        checkpoint_name: the checkpoint folder path
        prefix: the prefix to add to the modelopt_state keys
        metadata: the metadata for distributed checkpointing

    Note:
        The metadata includes several breaking changes. For example, `singleton_local_shards`
        is set to `True` (was not set before) in megatron-core-0.15.0. This flag affects the
        sharded state_dict format and must be consistent between saving and loading.
    """
    modules = [m for m in model.modules() if hasattr(m, "modelopt_set_extra_state_callbacks")]
    try:
        shards, extra_state_dict_no_prefix = _load_extra_state(
            model,
            checkpoint_name,
            prefix,
            metadata=metadata,
        )

        # Tells the modules whose plan differs (grouped experts' _extra_state<i>) it's this pass.
        for module in modules:
            module._modelopt_sharded_extra_state_restore = True
        # A module may reject its state (e.g. GGML pins or per-row state at a tensor-parallel size
        # they can't load at), or peers may rebuild or read a module's state differently: every
        # rank then raises, so none enters the weight load alone, and no module notes a layout it
        # read.
        with dist.fail_together("ModelOpt's per-module state"):
            with _deferring_layouts() as deferred:
                model.load_state_dict(extra_state_dict_no_prefix, strict=False)

                # PyTorch load_state_dict calls set_extra_state only when the CLASS overrides it;
                # modelopt registers it at instance level, so bare output_layer/ColumnParallelLinear
                # is skipped -> saved static amax not applied. Invoke it explicitly here
                # (idempotent via allow_post_restore).
                for name, module in model.named_modules():
                    key = f"{name}._extra_state" if name else "_extra_state"
                    if key in extra_state_dict_no_prefix and hasattr(
                        module, "modelopt_set_extra_state_callbacks"
                    ):
                        module.set_extra_state(extra_state_dict_no_prefix[key])
            for module in model.modules():
                post_load_extra_state = getattr(module, "modelopt_post_load_extra_state", None)
                if callable(post_load_extra_state):
                    post_load_extra_state()
            for apply_layout, _, _ in deferred:
                if isinstance(apply_layout, Exception):
                    raise apply_layout
            read = {id(module): layout for _, module, layout in deferred}
            checked = set()
            saved = _saved_quantizer_tensors(checkpoint_name)
            # The checks a converted model's layout read makes too (e.g. a recorded shape for each
            # tensor saved under a module, whose state could rebuild that buffer from another's).
            for name, module in model.named_modules():
                check = getattr(module, "modelopt_read_checkpoint_layout", None)
                shard = shards.get(f"{name}._extra_state")
                if callable(check) and shard is not None:
                    state = _decoded_extra_state(
                        extra_state_dict_no_prefix.get(f"{name}._extra_state")
                    )
                    if state is not None:
                        start = shard.key[: -len("_extra_state")]
                        read[id(module)] = check(state, check_only=True, saved=saved.get(start, {}))
                        checked.add(id(module))
            _check_saved_tensors(model, shards, saved, layouts=read)
            # What each module rebuilt from its saved metadata (its buffers, and how each per-row
            # one is shaped and sharded) and the layout it read, for _agree_layouts; also a module
            # whose state this rank lacks, so its peers that read one disagree.
            layouts = {
                _checkpoint_object(shard): (
                    sorted(n for n, _ in module.named_buffers() if "_quantizer." in n),
                    _geometry(module),
                    _comparable(read.get(id(module))),
                )
                for name, module in model.named_modules()
                if (shard := shards.get(f"{name}._extra_state")) is not None
            }
        _agree_layouts(layouts)
    except BaseException:
        # The model is already converted, so a retry's restore would skip it (as Megatron-Bridge's
        # and Megatron-LM's do): it and its modules refuse a load instead (see _refuse_partly_restored).
        for module in [model, *modules]:
            module._modelopt_partly_restored = True
        raise
    finally:
        for module in modules:
            module._modelopt_sharded_extra_state_restore = False
    for apply_layout, module, _ in deferred:
        if id(module) in checked:
            module.modelopt_apply_checkpoint_layout(read[id(module)])
        else:
            apply_layout()


def _checkpoint_object(shard) -> str:
    """The checkpoint object a module's extra state ``shard`` is: the same on every rank holding it.

    Its key and global offset (a layer's, an expert's) name it whatever parallelism replicates it,
    e.g. a dense module replicated across expert-parallel ranks.
    """
    return f"{shard.key}@{tuple(getattr(shard, 'global_offset', ()))}"


def _saved_quantizer_tensors(checkpoint_name) -> dict[str, dict[str, tuple]]:
    """The checkpoint's quantizer tensors' global shapes, indexed once by the module they're under.

    E.g. ``{"...linear_fc1.": {"weight_quantizer._amax": (rows, 1), ...}}``.
    """
    index: dict[str, dict[str, tuple]] = {}
    for key, meta in dist_checkpointing.load_tensors_metadata(str(checkpoint_name)).items():
        if match := re.match(r"(.*?\.)([^.]*_quantizer\..*)", key):
            index.setdefault(match[1], {})[match[2]] = tuple(meta.global_shape)
    return index


def _check_saved_tensors(model, model_shards, saved, rename=lambda name: name, layouts=None):
    """Raise if the checkpoint saves a tensor under one of ``model``'s modules its load won't request.

    E.g. per-row state whose metadata its saved state lacks, or that a failed restore left out, or
    saved under other keys than the layout the module read (``layouts``, by module id) selects: a
    non-strict weight load would skip it. Checked whether or not the module reads a layout, against
    ``saved`` (see :func:`_saved_quantizer_tensors`).
    """
    layouts = layouts or {}
    for name, module in model.named_modules():
        name = rename(name)
        shard = model_shards.get(f"{name}._extra_state" if name else "_extra_state")
        check = getattr(module, "modelopt_check_saved_tensors", None)
        if shard is not None and callable(check):
            start = shard.key[: -len("_extra_state")]
            check(set(saved.get(start, ())), layouts.get(id(module)))


def _geometry(module, state=None):
    """How ``module`` shapes and shards its per-row state (and ``state`` saved it), for _agree_layouts."""
    geometry = getattr(module, "modelopt_row_state_geometry", None)
    return geometry(state) if callable(geometry) else None


def _comparable(layout):
    """A module's checkpoint layout (see ``_defer_layout``), comparable across ranks."""
    if not isinstance(layout, tuple):
        return layout
    return tuple(tuple(sorted(x.items())) if isinstance(x, dict) else x for x in layout)


_deferred_layouts: list | None = None


@contextmanager
def _deferring_layouts():
    """Collect the layouts modules read in the block (see :func:`_defer_layout`), to note later."""
    global _deferred_layouts
    _deferred_layouts = deferred = []
    try:
        yield deferred
    finally:
        _deferred_layouts = None


def _defer_layout(apply_layout, module=None, layout=None) -> bool:
    """Hand ``module``'s ``layout`` (or the error reading it) to the restore in progress, if any."""
    if _deferred_layouts is None:
        return False
    _deferred_layouts.append((apply_layout, module, layout))
    return True


def _peers_agree(results: list[dict[str, Any]]) -> None:
    """Raise unless every rank holding a module (its TP and DP peers) read its state alike.

    That is, rebuilt the same buffers and read the same layout (or skipped it alike): a buffer whose
    metadata one rank's saved state lacks is not rebuilt there, and a layout one rank reads
    differently plans that module's keys differently, so its ranks would load (and save) the same
    tensors differently.
    """
    seen: dict[str, Any] = {}
    for by_module in results:
        for module, read in by_module.items():
            if seen.setdefault(module, read) != read:
                raise ValueError(
                    f"The checkpoint's state for {module} reads differently on different ranks "
                    f"({seen[module]} and {read}): its saved state is inconsistent."
                )


_LAYOUT_BUCKETS = 1 << 16
_NOT_HELD = torch.iinfo(torch.int64).max


def _digest64(text: str) -> int:
    """A stable 56-bit digest of ``text`` (below ``_NOT_HELD``)."""
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:7], "big")


def _reduction_device() -> torch.device:
    """Where this run's process group reduces tensors (NCCL's on this rank's GPU)."""
    if torch.distributed.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _agree_layouts(layouts: dict[str, Any]) -> None:
    """Raise on every rank unless every rank holding a checkpoint object read its layout alike.

    ``layouts`` maps this rank's checkpoint objects to the layout it read (``None`` for a skipped
    read). The ranks reduce each object's layout digest, by a bucket of its name, to a minimum and a
    maximum; only objects in a bucket where those differ (a disagreement, or a name collision) have
    their names and layouts gathered, for :func:`_peers_agree` to check and name.
    """
    low = torch.full((_LAYOUT_BUCKETS,), _NOT_HELD, dtype=torch.int64)
    high = torch.full((_LAYOUT_BUCKETS,), -1, dtype=torch.int64)
    buckets = {obj: _digest64(obj) % _LAYOUT_BUCKETS for obj in layouts}
    lows: dict[int, int] = {}
    highs: dict[int, int] = {}
    for obj, layout in layouts.items():
        bucket, code = buckets[obj], _digest64(repr(layout))
        lows[bucket] = min(lows.get(bucket, code), code)
        highs[bucket] = max(highs.get(bucket, code), code)
    if lows:
        low[list(lows)] = torch.tensor(list(lows.values()), dtype=torch.int64)
        high[list(highs)] = torch.tensor(list(highs.values()), dtype=torch.int64)
    if dist.is_distributed_run():
        low, high = low.to(_reduction_device()), high.to(_reduction_device())
        torch.distributed.all_reduce(low, op=torch.distributed.ReduceOp.MIN)
        torch.distributed.all_reduce(high, op=torch.distributed.ReduceOp.MAX)
    suspect = set(((low != _NOT_HELD) & (low != high)).nonzero().flatten().tolist())
    if suspect:  # alike on every rank

        def checked(results: list[dict[str, Any]]) -> dict[str, Any]:
            _peers_agree(results)
            return {}

        dist.all_reduce(
            "Checkpoint objects whose layouts may differ",
            lambda: {obj: layout for obj, layout in layouts.items() if buckets[obj] in suspect},
            combine=checked,
        )


def _checkpoint_name(name: str) -> str:
    """Module ``name`` as checkpoints key it: without an adapter's ``to_wrap`` (e.g. Bridge LoRA's)."""
    return re.sub(r"\.to_wrap(?=\.|$)", "", name)


def _decoded_extra_state(state) -> dict | None:
    """ModelOpt's saved extra state ``state``, decoded; None for none, or Transformer Engine's.

    Transformer Engine pickles its FP8 metadata (a pickle starts with byte 0x80), e.g. for a module
    ModelOpt didn't convert: no layout to read. ModelOpt saves its own with torch.save (a zip);
    anything else can't be decoded and raises.
    """
    payload = state.detach().cpu().numpy().tobytes() if isinstance(state, torch.Tensor) else b""
    return safe_load(payload) if payload and not payload.startswith(b"\x80") else None


def _read_checkpoint_layout(
    models: list[torch.nn.Module],
    checkpoint_name: str | Path,
    prefix: str,
    *,
    metadata: dict[str, Any] | None = None,
):
    """Have converted ``models``' modules (e.g. model chunks) read the checkpoint's layout only."""
    loaded = [
        _load_extra_state(
            model,
            checkpoint_name,
            prefix,
            metadata=metadata,
        )
        for model in models
    ]
    readers = []
    # Every rank decodes and checks every model first, so a failure on any rank (or peers that read
    # a module's layout differently) leaves every module's layout as it was, and no rank enters the
    # weight load alone.
    with dist.fail_together("ModelOpt's per-module state"):
        layouts: dict[str, Any] = {}
        saved = _saved_quantizer_tensors(checkpoint_name)
        for model, (shards, extra_state_dict) in zip(models, loaded):
            read: dict[int, Any] = {}  # the layout each module reads, by id
            for name, module in model.named_modules():
                name = _checkpoint_name(name)
                key = f"{name}._extra_state" if name else "_extra_state"
                if key not in shards:
                    continue
                read_layout = getattr(module, "modelopt_read_checkpoint_layout", None)
                if not callable(read_layout):
                    # Reported too: a peer holding the same checkpoint object that reads a layout
                    # disagrees with it (e.g. a replica this rank doesn't convert).
                    layouts.setdefault(_checkpoint_object(shards[key]), "no reader")
                    continue
                # Reported even with no layout to read, so peers that read one disagree with it.
                layouts[_checkpoint_object(shards[key])] = None
                state = _decoded_extra_state(extra_state_dict.get(key))
                if state is None:
                    continue
                start = shards[key].key[: -len("_extra_state")]
                layout = read_layout(state, check_only=True, saved=saved.get(start, {}))
                read[id(module)] = layout
                layouts[_checkpoint_object(shards[key])] = (
                    _comparable(layout),
                    _geometry(module, state),
                )
                # Applying notes the layout the check decided: nothing is decoded again.
                readers.append(partial(module.modelopt_apply_checkpoint_layout, layout))
            _check_saved_tensors(model, shards, saved, _checkpoint_name, read)
    _agree_layouts(layouts)
    # This checkpoint's layout replaces any earlier one, also in modules it holds no state for.
    for model in models:
        _forget_checkpoint_layout(model)
    for apply_layout in readers:
        apply_layout()


def _forget_checkpoint_layout(model: torch.nn.Module):
    """Have ``model``'s modules plan their keys in their own layout again.

    A read checkpoint layout stays until this or the next read: no plan or load clears it, as one
    can stop on one rank only. Call it on every rank, e.g. after the load the layout was read for.
    """
    for module in model.modules():
        forget = getattr(module, "modelopt_forget_checkpoint_layout", None)
        if callable(forget):
            forget()


def _converted_alike(model: torch.nn.Module) -> bool:
    """Whether ``model`` is converted by ModelOpt, on every rank alike: a mix raises on all."""

    def converted_alike(converted: list[bool]) -> bool:
        if len(set(converted)) > 1:
            raise ValueError(
                "The model is converted by ModelOpt on some ranks only: restore its ModelOpt state "
                "on every rank alike."
            )
        return converted[0]

    return dist.all_reduce(
        "Whether the model is converted",
        lambda: mto.ModeloptStateManager.is_converted(model),
        combine=converted_alike,
    )


def forget_megatron_checkpoint_layout(model: torch.nn.Module | list[torch.nn.Module]) -> None:
    """Drop the checkpoint layout a restore noted, so ``model`` saves in its own layout again.

    Call it on every rank right after the load that used the layout, e.g. after loading the weights
    restore_sharded_modelopt_state restored the quantizer state for, before saving again.
    """
    for chunk in model if isinstance(model, list) else [model]:
        _forget_checkpoint_layout(chunk)


def _refuse_partly_restored(
    models: list[torch.nn.Module], single_chunk: bool = False, equal_chunk_count: bool = False
) -> None:
    """Raise on every rank if a restore into ``models`` failed partway on any rank (stage).

    With ``single_chunk``, also if any rank passes other than exactly one chunk; else if none. With
    ``equal_chunk_count``, also if ranks pass different numbers of chunks (read one at a time).
    """
    with dist.fail_together("Whether the model is partly restored"):
        if single_chunk and len(models) != 1:
            raise ValueError(
                f"sharded_modelopt_state takes exactly one model chunk (got {len(models)}): it "
                "does not support virtual pipeline parallel!"
            )
        if not models:
            raise ValueError("ModelOpt's restore takes at least one model chunk (got none).")
        if any(getattr(m, "_modelopt_partly_restored", False) for c in models for m in c.modules()):
            raise RuntimeError(
                "A ModelOpt restore into this model failed after converting it, leaving it partly "
                "restored: build the model again before restoring or loading."
            )
    if equal_chunk_count:

        def alike(counts: list[int]) -> int:
            if len(set(counts)) > 1:
                raise ValueError(f"Ranks pass different numbers of model chunks {set(counts)}.")
            return counts[0]

        dist.all_reduce("How many model chunks to read into", lambda: len(models), combine=alike)


@_deprecated(
    f"{_MLM_CHECKPOINTING}.restore_sharded_modelopt_state",
    until=" once your Megatron-LM version has ModelOpt's restore fixes (e.g. restoring at another "
    "tensor-parallel size); until then, keep using this function for checkpoints that need them",
)
def restore_sharded_modelopt_state(
    model: list[torch.nn.Module],
    checkpoint_name: str | Path,
    prefix: str = "",
    metadata: dict[str, Any] | None = None,
) -> None:
    """Restore modelopt_state from the sharded state_dict format.

    Args:
        model: the model to restore the modelopt optimization
        checkpoint_name: the checkpoint folder path
        prefix: the prefix to add to the modelopt_state keys ("model." for NeMo)
        metadata: the metadata for distributed checkpointing

    Note:
        The metadata includes several breaking changes. For example, `singleton_local_shards`
        is set to `True` (was not set before) in megatron-core-0.15.0. This flag affects the
        sharded state_dict format and must be consistent between saving and loading.
    """
    _refuse_partly_restored(model, single_chunk=True)

    modelopt_checkpoint_name = f"{checkpoint_name}/modelopt_state"

    converted = _converted_alike(model[0])

    def alike(found: list[bool]) -> bool:
        if len(set(found)) > 1:
            raise ValueError(f"Some ranks see {modelopt_checkpoint_name}, others don't.")
        return found[0]

    # Early return if the checkpoint does not exist, on every rank alike.
    if not dist.all_reduce(
        f"Whether {modelopt_checkpoint_name} exists",
        lambda: os.path.exists(modelopt_checkpoint_name),
        combine=alike,
    ):
        if converted:
            _read_checkpoint_layout(
                [model[0]],
                checkpoint_name,
                prefix,
                metadata=metadata,
            )
        return

    # Loading the common modelopt_state (replicated on all ranks).
    # Detect format: legacy checkpoints store common state in a standalone common.pt file;
    # newer sharded checkpoints store it as a ShardedObject inside the torch_dist checkpoint.
    # Read locally: a rank that fails must not leave its peers in the extra state's load.
    with dist.fail_together(f"Reading {modelopt_checkpoint_name}"):
        legacy_common_path = os.path.join(modelopt_checkpoint_name, COMMON_STATE_FNAME)
        if os.path.exists(legacy_common_path):
            common_modelopt_state = safe_load(legacy_common_path)
        else:
            common_modelopt_state = dist_checkpointing.load_common_state_dict(
                modelopt_checkpoint_name
            )
        _validate_modelopt_state(common_modelopt_state)
        modelopt_load_version = common_modelopt_state["modelopt_version"]

    if converted:
        with dist.fail_together("ModelOpt router weighting placement"):
            for mode, state in common_modelopt_state["modelopt_state_dict"]:
                if mode in ("quantize", "auto_quantize"):
                    # Quantization is optional for this checkpointing plugin.
                    from modelopt.torch.quantization.utils.moe_router import (
                        _validate_router_weighting,
                    )

                    _validate_router_weighting(
                        model[0],
                        state["metadata"].get("moe_router_weight_after_fc2", False),
                    )
        _read_checkpoint_layout(
            [model[0]],
            checkpoint_name,
            prefix,
            metadata=metadata,
        )
        return

    print(f"nvidia-modelopt ckpt/inst version: {modelopt_load_version}/{modelopt.__version__}")

    # After 0.29, we no longer store (or shard) any quantizer_state in the modelopt_state.
    # quantizer_state (or other per-module state) is stored with the main distributed
    # checkpoint as extra_state at the QuantModule level.
    #
    # The process of resuming modelopt_state becomes 2-phase:
    # 1. Load the global modelopt_state and call mto.restore_from_modelopt_state.
    #    Modes are restored in order. Modes with per-module state stored as
    #    extra_state are partially restored (stop at DynamicModule replacement)
    #
    # A mode's check may refuse on one rank alone (e.g. MoE router weighting on one pipeline stage):
    # every rank then raises, and a retry refuses the model this may have converted partway.
    try:
        with dist.fail_together("Restoring the modelopt_state's modes"):
            model[0] = mto.restore_from_modelopt_state(model[0], common_modelopt_state)
    except BaseException:
        for module in model[0].modules():
            module._modelopt_partly_restored = True
        raise

    _load_extra_state_from_sharded_checkpoint(model[0], checkpoint_name, prefix, metadata=metadata)
