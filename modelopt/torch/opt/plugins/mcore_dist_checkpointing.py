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
from collections.abc import Callable
from functools import partial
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
    if not mto.ModeloptStateManager.is_converted(model[0]):
        return
    if len(model) > 1:
        raise ValueError("sharded_modelopt_state does not support virtual pipeline parallel!")
    modelopt_checkpoint_name = f"{checkpoint_name}/modelopt_state"
    if dist.is_master():
        os.makedirs(modelopt_checkpoint_name, exist_ok=True)
    modelopt_state = copy.deepcopy(mto.modelopt_state(model[0]))
    remove_per_module_state(modelopt_state)
    dist_checkpointing.save(modelopt_state, modelopt_checkpoint_name, sharded_strategy)


def _plan_extra_state(
    model: torch.nn.Module, prefix: str, weighted: set[str] | None = None
) -> dict[str, Any]:
    """The sharded plan of ``model``'s modules' extra state.

    With ``weighted``, also add the modules (by checkpoint key) whose weight the same plan loads.
    """
    sharded_state_dict = model.sharded_state_dict(prefix=prefix)
    if weighted is not None:
        weighted.update(
            key[: -len(".weight")]
            for value in sharded_state_dict.values()
            if (key := getattr(value, "key", "")).endswith(".weight")
        )
    # Tell each module that asks whether Megatron shards its weight through a factory (e.g. split by
    # component), which its own sharded_state_dict() can't see.
    for name, module in model.named_modules():
        weight = sharded_state_dict.get(f"{prefix}{_checkpoint_name(name)}.weight")
        note_weight_sharding = getattr(module, "modelopt_note_weight_sharding", None)
        if callable(note_weight_sharding) and weight is not None:
            note_weight_sharding(by_factory=isinstance(weight, ShardedTensorFactory))
    return {k: v for k, v in sharded_state_dict.items() if "_extra_state" in k}


# Set on a model whose fresh restore failed after converting it (see restore_sharded_modelopt_state).
_PARTLY_RESTORED = "_modelopt_partly_restored"


def _refuse_partly_restored(models: list[torch.nn.Module]) -> None:
    """Raise for a model a failed restore left converted but not restored: no load may take it.

    Checks every module of ``models`` (e.g. every chunk, and a VLM's language model within one).
    """
    if any(getattr(m, _PARTLY_RESTORED, False) for model in models for m in model.modules()):
        raise ValueError(
            "An earlier restore_sharded_modelopt_state into this model failed after converting it, "
            "leaving it partly restored: build the model again before restoring or loading."
        )


def _load_sharded_extra_state(
    models: list[torch.nn.Module],
    checkpoint_name: str | Path,
    prefix: str,
    shards: list[dict[str, Any]] | None = None,
    weighted: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Load the extra state of each of ``models``' modules from the checkpoint, by state-dict name.

    With ``shards``, also add each model's sharded object of each extra state, by name; with
    ``weighted``, the modules whose weight the same plans load (see :func:`_plan_extra_state`).
    """
    plans: list[dict[str, Any]] = []

    def plan_chunks() -> int:
        _refuse_partly_restored(models)
        plans.extend(_plan_extra_state(m, prefix, weighted) for m in models)
        return len(plans)

    def same_count(counts: list[int]) -> int:
        # One collective load per chunk: ranks with different numbers of chunks would load out of
        # step. (Their keys may differ, e.g. by pipeline stage.)
        if len(set(counts)) > 1:
            raise ValueError(
                f"The ranks load ModelOpt's extra state into different numbers of model chunks "
                f"({counts}): pass every rank's own chunks, alike in number."
            )
        return counts[0]

    # Planning is local: a rank whose plan fails, or that plans a different number of loads, must
    # not leave its peers in the checkpoint's load.
    dist.all_reduce("ModelOpt's extra-state plan", plan_chunks, combine=same_count)
    extra_state_dicts = []
    for plan in plans:
        if shards is not None:
            shards.append({k[len(prefix) :]: v for k, v in plan.items() if hasattr(v, "key")})
        extra_state_dict = dist_checkpointing.load(
            plan,
            checkpoint_name,
            TorchDistLoadShardedStrategy(),
            strict=StrictHandling.LOG_UNEXPECTED,
        )
        extra_state_dicts.append(
            {k[len(prefix) :]: v for k, v in extra_state_dict.items() if k.startswith(prefix)}
        )
    return extra_state_dicts


def _no_state_for(checkpoint_keys: list[str]) -> ValueError:
    return ValueError(
        f"This checkpoint has GGML pins for {', '.join(checkpoint_keys)} but no ModelOpt state to "
        "restore them with (its saved extra state is missing or not ModelOpt's): its saved state "
        "is inconsistent."
    )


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
    shards: list[dict[str, Any]] = []
    (extra_state_dict_no_prefix,) = _load_sharded_extra_state(
        [model], checkpoint_name, prefix, shards
    )

    def check_pin_states():
        # Saved pins would load without the state that restores them, also when every peer lacks
        # it alike: rejected before any module restores its state.
        for name, module in model.named_modules():
            num_gemms = getattr(module, "num_gemms", None)
            lacking = []
            # Grouped experts: each local expert's state, under its global expert's key.
            for i in range(num_gemms or 1):
                key = f"{name}._extra_state{i or ''}"
                if key not in shards[0] or _is_zip(extra_state_dict_no_prefix.get(key)):
                    continue
                if (checkpoint_key := shards[0][key].key.rsplit("._extra_state", 1)[0]) in pinned:
                    lacking.append(
                        f"{checkpoint_key} (local expert {i})" if num_gemms else checkpoint_key
                    )
            if lacking:
                raise _no_state_for(lacking)

    def set_extra_state():
        model.load_state_dict(extra_state_dict_no_prefix, strict=False)

        # PyTorch load_state_dict calls set_extra_state only when the CLASS overrides it; modelopt registers it at
        # instance level, so bare output_layer/ColumnParallelLinear is skipped -> saved static amax not applied.
        # Invoke it explicitly here (idempotent via allow_post_restore).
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

        def read(name, module):
            key = f"{name}._extra_state"
            states = [
                extra_state_dict_no_prefix.get(f"{key}{i or ''}")
                for i in range(getattr(module, "num_gemms", None) or 1)
            ]
            # A module that got no ModelOpt state here (absent, or Transformer Engine's) read
            # nothing: a peer that read a layout for it disagrees.
            if not any(_is_zip(state) for state in states):
                return None
            return getattr(module, "_legacy_ggml_pin_layout", False)

        # The layout each module read, for _agree_layouts: also one whose state this rank lacks.
        return {
            _checkpoint_object(shard): read(name, module)
            for name, module in model.named_modules()
            if hasattr(module, "modelopt_set_extra_state_callbacks")
            and (shard := shards[0].get(f"{name}._extra_state")) is not None
        }

    # A pinned module no rank holds (e.g. a layer this model lacks) has nowhere to load: every rank
    # raises before any module restores its state.
    held = {shard.key.rsplit("._extra_state", 1)[0] for shard in shards[0].values()}
    pinned_order = _pinned_module_keys([model], checkpoint_name, prefix)
    pinned = set(pinned_order)
    _check_pins_held(pinned_order, held)
    dist.all_reduce("The pinned modules' ModelOpt state", check_pin_states, combine=lambda _: None)
    # Tells the modules whose sharded plan differs (grouped experts' _extra_state<i>) it's this pass.
    modules = [m for m in model.modules() if hasattr(m, "modelopt_set_extra_state_callbacks")]
    for module in modules:
        module._modelopt_sharded_extra_state_restore = True
    # A module may reject its state (e.g. at another TP size), or its peers read its layout
    # differently: every rank then raises, so none enters the weight load alone (e.g. a pipeline
    # stage without that module), and forgets the layouts its modules read before that, so no
    # rank's next save plans differently.
    try:
        layouts: dict[str, Any] = {}
        dist.all_reduce(
            "ModelOpt's per-module state",
            lambda: layouts.update(set_extra_state()),
            combine=lambda _: None,
        )
        _agree_layouts(layouts)
    except BaseException:
        _forget_checkpoint_layout(model)
        raise
    finally:
        for module in modules:
            module._modelopt_sharded_extra_state_restore = False


def _checkpoint_object(shard) -> str:
    """The checkpoint object a module's extra state ``shard`` is: the same on every rank holding it.

    Its key and global offset (a layer's, an expert's) name it whatever parallelism replicates it,
    e.g. a dense module replicated across expert-parallel ranks.
    """
    return f"{shard.key}@{tuple(getattr(shard, 'global_offset', ()))}"


def _peers_agree(results: list[dict[str, Any]]) -> None:
    """Raise unless every rank holding a module (its TP and DP peers) read its state alike.

    A layout one rank reads differently (or skips) plans that module's keys differently, so its
    ranks would load (and save) the same tensors differently.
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


def _is_zip(extra_state) -> bool:
    """Whether ``extra_state`` is a tensor of a torch.save payload (a zip), as ModelOpt saves it."""
    return isinstance(extra_state, torch.Tensor) and (
        extra_state.detach().cpu().numpy().tobytes().startswith(b"PK")
    )


def _checkpoint_name(name: str) -> str:
    """Module ``name`` as checkpoints key it: without an adapter's ``to_wrap`` (e.g. Bridge LoRA's)."""
    return re.sub(r"\.to_wrap(?=\.|$)", "", name)


# Recognizers of saved tensors that only their module's layout reader loads (e.g. GGML pins), by key:
# a checkpoint's are found whether or not the target model holds such a module.
_TENSOR_OWNERS: list[Callable[[str], str | None]] = []


def register_checkpoint_tensor_owner(
    owner: Callable[[str], str | None],
) -> Callable[[str], str | None]:
    """Register ``owner(tensor_key)``: the module (by checkpoint key) that alone reads it, or None.

    The sharded restores reject a checkpoint whose such tensors no module of the model can read.
    """
    if owner not in _TENSOR_OWNERS:
        _TENSOR_OWNERS.append(owner)
    return owner


def _pinned_module_keys(
    models: list[torch.nn.Module], checkpoint_name: str | Path, prefix: str
) -> list[str]:
    """The modules (by checkpoint key, sorted) whose saved tensors (e.g. GGML pins) only they read.

    Each rank reads its own inventory of the checkpoint (through the registered owners, and its
    modules' ``modelopt_tensor_owner``) and the ranks agree on its digest; a rank with no owner to
    read it with (e.g. one that never imported the quantization plugin) is sent a peer's.
    """
    local: list[list[str]] = []

    def digest() -> list[str | None]:
        owners = set(_TENSOR_OWNERS) | {
            module.modelopt_tensor_owner
            for model in models
            for module in model.modules()
            if callable(getattr(module, "modelopt_tensor_owner", None))
        }
        if not owners:
            return [None]
        keys = dist_checkpointing.load_tensors_metadata(str(checkpoint_name))
        local.append(
            sorted(
                {
                    o
                    for key in keys
                    if key.startswith(prefix)
                    for owner in owners
                    if (o := owner(key))
                }
            )
        )
        return [hashlib.sha256("\n".join(local[0]).encode()).hexdigest()]

    def shared(digests: list[list[str | None]]) -> list[str | None]:
        if len({d for (d,) in digests if d is not None}) > 1:
            raise ValueError("The ranks read different inventories of this checkpoint's tensors.")
        return [d for (d,) in digests]

    digests = dist.all_reduce("The checkpoint's reader-only tensors", digest, combine=shared)
    if all(d is None for d in digests):
        return []
    if any(d is None for d in digests):
        # Rare: only then is the inventory itself sent, from the first rank that read it.
        src = next(rank for rank, d in enumerate(digests) if d is not None)
        return dist.broadcast_from(
            "The checkpoint's reader-only tensors", lambda: local[0], src=src
        )
    return local[0]


def _check_pins_held(pinned: list[str], held: set[str]) -> None:
    """Raise on every rank if a pinned module is held on no rank (e.g. a layer the model lacks).

    The ranks reduce, by maximum, one byte per entry of the agreed (sorted) ``pinned``: held or not.
    """
    if not pinned:
        return
    mask = torch.tensor([key in held for key in pinned], dtype=torch.uint8)
    if dist.is_distributed_run():
        mask = mask.to(_reduction_device())
        torch.distributed.all_reduce(mask, op=torch.distributed.ReduceOp.MAX)
    if missing := [key for key, anywhere in zip(pinned, mask.tolist()) if not anywhere]:
        raise ValueError(
            f"This checkpoint has GGML pins for {', '.join(missing)}, which no module of this "
            "model holds on any rank (e.g. it has fewer layers), so they wouldn't load."
        )


def _read_checkpoint_layout(
    models: list[torch.nn.Module], checkpoint_name: str | Path, prefix: str
):
    """Have converted ``models``' modules (e.g. model chunks) read the checkpoint's layout only."""
    shards: list[dict[str, Any]] = []
    weighted: set[str] = set()
    extra_state_dicts = _load_sharded_extra_state(models, checkpoint_name, prefix, shards, weighted)
    readers = []
    # The checkpoint's pinned modules, from an inventory every rank shares, and those this rank's
    # models hold (by checkpoint key).
    pinned_order = _pinned_module_keys(models, checkpoint_name, prefix)
    pinned = set(pinned_order)
    held: set[str] = set()

    def no_quantizer_for(checkpoint_key):
        return ValueError(
            f"This checkpoint has GGML pins for {checkpoint_key}, which this model has no "
            "quantizer to load into (e.g. that module wasn't quantized). Load it into a model "
            "that isn't quantized yet."
        )

    def check_layouts():
        # Each module of this model where the checkpoint saves GGML pins must read them, or the
        # weight load has nowhere to put them.
        planned = set()
        unreadable = set()
        layouts: dict[str, Any] = {}
        for model, extra_state_dict, model_shards in zip(models, extra_state_dicts, shards):
            for name, module in model.named_modules():
                name = _checkpoint_name(name)
                key = f"{name}._extra_state" if name else "_extra_state"
                if key not in model_shards:
                    continue
                # Grouped experts save each local expert's state under its global expert's key
                # (``_extra_state<i>``), as their pins: the module holds every one of them.
                gemm_keys = [f"{key}{i or ''}" for i in range(getattr(module, "num_gemms", 1) or 1)]
                checkpoint_keys = {
                    model_shards[k].key.rsplit("._extra_state", 1)[0]
                    for k in gemm_keys
                    if k in model_shards
                }
                held.update(checkpoint_keys)
                read_layout = getattr(module, "modelopt_read_checkpoint_layout", None)
                if not callable(read_layout):
                    # Raised after the loop unless the module it wraps (e.g. a LoRA's ``to_wrap``,
                    # under the same checkpoint key) reads them.
                    unreadable |= checkpoint_keys & pinned
                    # Reported too: a peer holding the same checkpoint object that reads a layout
                    # disagrees with it (e.g. a replica this rank doesn't convert).
                    layouts.setdefault(_checkpoint_object(model_shards[key]), "no reader")
                    continue
                # Reported even with no layout to read, so peers that read one disagree with it.
                layouts[_checkpoint_object(model_shards[key])] = None
                state = extra_state_dict.get(key)
                kwargs = {}
                if getattr(module, "num_gemms", None):
                    # Grouped experts also save each expert with the extra state of the EP rank
                    # that held it (``_extra_state<i>``). Every entry is classified, whether or not
                    # expert 0's is there: the module rejects a mix with any ModelOpt one.
                    kwargs["expert_states"] = [
                        extra_state_dict.get(f"{key}{i or ''}") for i in range(module.num_gemms)
                    ]
                zipped = any(_is_zip(s) for s in kwargs.get("expert_states", ()))
                if not isinstance(state, torch.Tensor):
                    state = torch.empty(0, dtype=torch.uint8)
                payload = state.detach().cpu().numpy().tobytes()
                # Transformer Engine pickles its FP8 metadata (a pickle starts with b"\x80"), e.g.
                # for a module ModelOpt didn't convert: no layout to read, unless another expert's
                # is ModelOpt's (the module rejects such a mix). Older TE saved it with torch.save
                # in an io.BytesIO, which isn't a tensor here. ModelOpt saves its own with
                # torch.save (a zip); anything else can't be decoded and raises on every rank.
                if not payload or payload.startswith(b"\x80"):
                    if not zipped:
                        # Its saved pins would load without the state that restores them (also
                        # when every peer skips it alike).
                        if pinned_here := sorted(checkpoint_keys & pinned):
                            raise _no_state_for(pinned_here)
                        continue
                    state = {}
                else:
                    state = safe_load(payload)
                layout = read_layout(state, check_only=True, **kwargs)
                # Only a module that read its state counts as a destination for its saved pins.
                planned.update(checkpoint_keys)
                layouts[_checkpoint_object(model_shards[key])] = layout
                # Applying notes the layout the check decided: nothing is decoded again.
                readers.append(partial(module.modelopt_apply_checkpoint_layout, layout))
        if pinned_here := sorted(unreadable - planned):
            raise no_quantizer_for(", ".join(pinned_here))
        # A module the weight load plans but whose extra state it doesn't (e.g. an output head
        # whose quantizers are all disabled) has no quantizer for its saved pins either.
        # (From the extra-state plan's weights: the model isn't planned again.)
        if unweighted := sorted((pinned - planned) & weighted):
            raise no_quantizer_for(", ".join(unweighted))
        return layouts

    # Every rank decodes and checks every model first, so a failure on any rank (or peers that read
    # a module's layout differently) leaves every module's layout as it was, and no rank enters the
    # weight load alone.
    layouts: dict[str, Any] = {}
    dist.all_reduce(
        "ModelOpt's per-module state",
        lambda: layouts.update(check_layouts()),
        combine=lambda _: None,
    )
    _agree_layouts(layouts)
    _check_pins_held(pinned_order, held)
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


def _refuse_partly_restored_alike(models: list[torch.nn.Module]) -> None:
    """Raise on every rank if any rank's ``models`` hold a partly restored module."""
    dist.all_reduce(
        "Whether the model is partly restored",
        lambda: _refuse_partly_restored(models),
        combine=lambda _: None,
    )


def _converted_alike(model: torch.nn.Module) -> bool:
    """Whether ``model`` is converted by ModelOpt, on every rank alike: a mix raises on all."""

    def converted_alike(converted: list[bool]) -> bool:
        if len(set(converted)) > 1:
            raise ValueError(
                "The model is converted by ModelOpt on some ranks only: restore its ModelOpt state "
                "on every rank alike."
            )
        return converted[0]

    def is_converted() -> bool:
        _refuse_partly_restored([model])
        return mto.ModeloptStateManager.is_converted(model)

    return dist.all_reduce("Whether the model is converted", is_converted, combine=converted_alike)


def forget_megatron_checkpoint_layout(model: torch.nn.Module | list[torch.nn.Module]) -> None:
    """Drop the checkpoint layout a restore noted, so ``model`` saves in its own layout again.

    Call it on every rank right after the load that used the layout, e.g. after loading the weights
    restore_sharded_modelopt_state restored the quantizer state for, before saving again.
    """
    for chunk in model if isinstance(model, list) else [model]:
        _forget_checkpoint_layout(chunk)


def _canonical(value: Any) -> Any:
    """``value`` with its sets' elements in a fixed order, to compare across ranks.

    A set's own ``repr`` follows its process's hash seed, so identical values can differ by rank.
    A dict keeps its items' order, which can matter (e.g. a legacy ``quant_cfg``'s rule precedence).
    """
    if isinstance(value, dict):
        return ("dict", [(_canonical(k), _canonical(v)) for k, v in value.items()])
    if isinstance(value, set | frozenset):
        return ("set", sorted(repr(_canonical(v)) for v in value))
    if isinstance(value, list | tuple):
        return (type(value).__name__, [_canonical(v) for v in value])
    return value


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

    def one_chunk(counts: list[int]) -> int:
        if any(count != 1 for count in counts):
            raise ValueError(
                f"sharded_modelopt_state does not support virtual pipeline parallel! Every rank "
                f"must pass one model chunk (got {counts})."
            )
        return 1

    # Agreed before any rank enters a collective: a rank that rejects its chunks alone would strand
    # its peers in the next one.
    dist.all_reduce("The number of model chunks to restore", lambda: len(model), one_chunk)

    modelopt_checkpoint_name = f"{checkpoint_name}/modelopt_state"

    # Every rank takes the same branch: a converted rank reads the layout collectively, while an
    # unconverted one may return early (e.g. for a weights-only checkpoint), so a mix raises on all.
    if _converted_alike(model[0]):
        # Already restored (e.g. loaded before): its modules only read how this checkpoint laid out
        # their state, which the keys their sharded_state_dict() requests follow. That state is in
        # the checkpoint itself, so this also replaces an earlier layout for a weights-only one.
        _read_checkpoint_layout([model[0]], checkpoint_name, prefix)
        return

    read: list[dict[str, Any]] = []

    def read_modes() -> str | None:
        if not os.path.exists(modelopt_checkpoint_name):
            return None
        # Loading the common modelopt_state (replicated on all ranks).
        # Detect format: legacy checkpoints store common state in a standalone common.pt file;
        # newer sharded checkpoints store it as a ShardedObject inside the torch_dist checkpoint.
        legacy_common_path = os.path.join(modelopt_checkpoint_name, COMMON_STATE_FNAME)
        if os.path.exists(legacy_common_path):
            read.append(safe_load(legacy_common_path))
        else:
            read.append(dist_checkpointing.load_common_state_dict(modelopt_checkpoint_name))
        # Its schema, then its version, modes and their configs (plain values; their metadata may
        # hold objects): a sidecar that a rank finds malformed raises here, on every rank.
        _validate_modelopt_state(read[0])
        modes = [(m, state.get("config")) for m, state in read[0]["modelopt_state_dict"]]
        return repr(_canonical((read[0]["modelopt_version"], modes)))

    def read_alike(modes: list[str | None]) -> str | None:
        if any(m != modes[0] for m in modes):
            raise ValueError(f"The ranks read {modelopt_checkpoint_name} differently.")
        return modes[0]

    # Restoring the modes can run collectives (e.g. QuantLoRA's adapters broadcast their weights),
    # so every rank first agrees that it read the same modes: one that can't, or finds none, raises
    # on every rank before any enters them.
    if dist.all_reduce("Reading ModelOpt's modes", read_modes, combine=read_alike) is None:
        return
    common_modelopt_state = read[0]
    modelopt_load_version = common_modelopt_state["modelopt_version"]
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
    # Every rank replays the same modes (agreed above), so a failure is usually alike on every rank;
    # one that fails on one rank only still raises on every rank before the extra-state load.
    # Collectives the modes defer (e.g. QuantLoRA's adapter broadcasts) run once every rank did.
    # A failure from here on leaves the model converted but not restored, which a retry would take
    # for an already restored one: it is marked so a retry raises instead (on every rank alike).
    restored: list[torch.nn.Module] = []
    try:
        with dist.deferring_collectives() as deferred:
            dist.all_reduce(
                "Restoring ModelOpt's modes",
                lambda: restored.append(
                    mto.restore_from_modelopt_state(model[0], common_modelopt_state)
                ),
                combine=lambda _: None,
            )
        dist.run_deferred("ModelOpt's deferred collectives", deferred)
        model[0] = restored[0]
        _load_extra_state_from_sharded_checkpoint(
            model[0], checkpoint_name, prefix, metadata=metadata
        )
    except BaseException:
        for chunk in {id(m): m for m in [model[0], *restored]}.values():
            setattr(chunk, _PARTLY_RESTORED, True)
        raise
