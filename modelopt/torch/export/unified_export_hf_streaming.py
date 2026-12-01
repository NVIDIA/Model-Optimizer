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

"""Streaming HF checkpoint export for disk/CPU-offloaded models.

Kept apart from :mod:`unified_export_hf` so the resident exporter cannot drift back into
being offload-aware: the only edge between them is the dispatch in
``export_hf_checkpoint``, which imports :func:`_export_transformers_checkpoint_streaming`
lazily to keep the dependency acyclic.
"""

import itertools
import json
import warnings
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import save_file
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from modelopt.torch.opt.session import ModelOptSession
from modelopt.torch.quantization.utils.core_utils import (
    _get_fsdp2_mesh,
    enable_weight_access_and_writeback,
    module_name_maps,
    requires_weight_materialization,
)
from modelopt.torch.quantization.utils.layerwise_calib import LayerActivationCollector
from modelopt.torch.utils import distributed as _dist
from modelopt.torch.utils.plugins.hf_checkpoint_utils import SourceCheckpoint

from .model_utils import _release_exported_tensors, get_export_units
from .quant_aware_conversion import _build_reverse_rules, build_reverse_name_mapper
from .quant_utils import (
    _get_kv_cache_postprocess_config,
    _postprocess_single_tensor,
    get_quant_config,
)
from .registry import ExportContext
from .unified_export_hf import (
    _dispatch_export_handler,
    _prepare_model_for_export,
    _prepare_moe_inputs,
    _resolve_export_dtype,
    _warn_on_unsynced_moe_gate_up,
    requantize_resmooth_fused_llm_layers,
    save_non_weight_artifacts,
)

# Both exporters are internal dispatch targets of ``export_hf_checkpoint``, which is the public
# entry point; only the shared walk is named without an underscore.
__all__ = ["collect_export_tensors"]


class _StreamingShardWriter:
    """Write tensors to safetensors shard files without accumulating the full state dict.

    Buffers tensors up to ``max_shard_size`` bytes, flushes to a numbered temp file, then
    at :meth:`finalize` renames temp files to canonical shard names once the total shard
    count is known.

    The writer itself holds one shard buffer, never the full checkpoint. What the caller holds on
    top of that differs: the offload path feeds it one materialized layer at a time, while the
    FSDP2 path hands over this rank's whole share (~model / world_size), because every gather must
    finish before any rank starts writing.
    """

    def __init__(self, export_dir: Path | str, max_shard_size: int, part_tag: str = "") -> None:
        self._export_dir = Path(export_dir)
        # Distinguishes one writer's part files from another's when several ranks write here.
        self._part_tag = part_tag
        self._max_shard_size = max_shard_size
        self._buffer: dict[str, torch.Tensor] = {}
        self._buffer_bytes: int = 0
        self._part_files: list[Path] = []
        self._total_bytes: int = 0
        # Maps tensor key → part-file index (recorded at flush time)
        self._key_to_part: dict[str, int] = {}
        # data_ptr of every buffered tensor, so aliases never reach save_file.
        self._buffer_storage: set[int] = set()

    def _flush(self) -> None:
        if not self._buffer:
            return
        part_idx = len(self._part_files)
        part_path = self._export_dir / f"__shard_part_{self._part_tag}{part_idx:05d}.safetensors"
        save_file(self._buffer, str(part_path))
        for key in self._buffer:
            self._key_to_part[key] = part_idx
        self._part_files.append(part_path)
        self._total_bytes += self._buffer_bytes
        self._buffer = {}
        self._buffer_storage = set()
        self._buffer_bytes = 0

    def add(self, key: str, tensor: torch.Tensor) -> None:
        """Buffer a tensor, flushing the current shard to disk when it is full.

        ``save_file`` rejects tensors sharing storage, which two keys can still do here
        when the tensor reaches us already on CPU (so ``_stream_tensor``'s ``.cpu()`` was
        a no-op rather than a copy). Copy on collision rather than dropping one of them:
        offloaded export writes tied weights as separate entries, so every key must
        survive. ``data_ptr()`` only has to hold within one buffer, whose entries stay
        alive until :meth:`_flush`.
        """
        if tensor.data_ptr() in self._buffer_storage:
            tensor = tensor.clone()

        self._buffer_storage.add(tensor.data_ptr())
        self._buffer[key] = tensor
        self._buffer_bytes += tensor.nbytes
        if self._buffer_bytes >= self._max_shard_size:
            self._flush()

    def close(self) -> tuple[list[str], dict[str, int], int]:
        """Flush the buffer and stop writing, leaving the temporary files on disk.

        Reports what this writer produced: its filenames, which key went into which file, and the
        total bytes. Final names depend on how many files all writers made, so the caller does that.
        """
        self._flush()
        return [p.name for p in self._part_files], self._key_to_part, self._total_bytes

    def finalize(self) -> dict[str, str]:
        """Flush remaining buffer, rename part files, write model.safetensors.index.json.

        Returns the weight_map ``{key: shard_filename}`` written to the index.
        Single-shard exports use ``model.safetensors`` without an index file.
        """
        return name_shards_and_write_index(self._export_dir, [self.close()])


def name_shards_and_write_index(
    export_dir: Path | str, closed_writers: list[tuple[list[str], dict[str, int], int]]
) -> dict[str, str]:
    """Rename the temporary files to proper shard names and write the index.

    Takes one :meth:`_StreamingShardWriter.close` result per writer, in rank order. A single shard
    is named ``model.safetensors`` and gets no index.
    """
    export_dir = Path(export_dir)
    part_names: list[str] = []
    key_to_part: dict[str, int] = {}
    total_size = 0
    for names, keys, nbytes in closed_writers:
        offset = len(part_names)
        part_names.extend(names)
        for key, part_idx in keys.items():
            key_to_part[key] = offset + part_idx
        total_size += nbytes

    n_shards = len(part_names)
    if n_shards == 0:
        return {}

    if n_shards == 1:
        (export_dir / part_names[0]).rename(export_dir / "model.safetensors")
        return dict.fromkeys(key_to_part, "model.safetensors")

    shard_names = [f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors" for i in range(n_shards)]
    for part_name, shard_name in zip(part_names, shard_names):
        (export_dir / part_name).rename(export_dir / shard_name)

    weight_map = {key: shard_names[part_idx] for key, part_idx in key_to_part.items()}
    index_path = export_dir / "model.safetensors.index.json"
    with open(index_path, "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map}, f)
    return weight_map


def _parse_shard_size(size: int | str) -> int:
    """Convert a shard-size string (e.g. ``"10GB"``, ``"500MB"``) to bytes.

    Mirrors transformers 4.x's ``convert_file_size_to_int`` (removed in 5.x), which reads
    ``GB``/``MB``/``KB`` as decimal and only ``GiB``/``MiB``/``KiB`` as binary.
    """
    if isinstance(size, int):
        return size
    s = size.strip().upper()
    for suffix, multiplier in (
        ("GIB", 1024**3),
        ("MIB", 1024**2),
        ("KIB", 1024),
        ("GB", 1000**3),
        ("MB", 1000**2),
        ("KB", 1000),
    ):
        if s.endswith(suffix):
            return int(float(s[: -len(suffix)]) * multiplier)
    return int(s)


def _assert_no_split_rules(model: nn.Module) -> None:
    """Refuse to stream a model whose conversion mapping regroups tensors.

    Split and merge rules regroup tensors across the whole state dict, which per-tensor name
    reversal cannot do.
    """
    try:
        split_rules, merge_rules, _, _, _ = _build_reverse_rules(model)
    except Exception:
        return  # build_reverse_name_mapper reports the failure with a warning
    if split_rules or merge_rules:
        raise NotImplementedError(
            "Streaming export cannot reverse tensor-level split or merge rules in this model's "
            "transformers conversion mapping: it reverses names one tensor at a time, while a "
            "tensor transform regroups tensors across the whole state dict. Export the model "
            "resident instead -- without disk/CPU offload and without FSDP2 -- so the full state "
            "dict is built in memory."
        )


def _build_reverse_name_mapper_or_none(model):
    """Build the map from current tensor names back to checkpoint names, or None if unavailable.

    Refuses models whose renaming has to regroup tensors, which is impossible one tensor at a time.
    """
    _assert_no_split_rules(model)
    try:
        return build_reverse_name_mapper(model, tensor_keys=True)
    except Exception as exc:
        warnings.warn(
            f"Reverse name mapper unavailable ({exc}); exported tensor names may not match "
            "the original HF hub checkpoint."
        )
        return None


def _undeclared_tied_aliases(model: nn.Module) -> set[str]:
    """Names that share storage with an earlier tensor and are not declared in the tie map.

    The resident path ends with an address pass over the whole state dict
    (:func:`postprocess_state_dict`), which catches ties HF never declared. A streaming
    exporter has no whole-dict view at write time, and it copies each tensor to host as it
    goes, so the shared address is gone by then. Take the same information up front, off the
    live model, and drop by name instead.

    Covers ties missing from ``all_tied_weights_keys`` (or a model without it); without this the
    alias ships as a second full copy of the same weight. Walk order matches ``state_dict()``, so
    the tensor kept here is the one the resident path keeps.
    """
    seen: dict[int, str] = {}
    aliases: set[str] = set()
    # remove_duplicate=False is the whole point: the default hides a shared tensor's
    # second name, which is exactly the alias being looked for.
    for name, tensor in itertools.chain(
        model.named_parameters(remove_duplicate=False),
        model.named_buffers(remove_duplicate=False),
    ):
        if tensor is None:
            continue
        ptr = tensor.data_ptr()
        if ptr == 0:  # meta / unallocated: left to serialization, as in the resident path
            continue
        if ptr in seen:
            aliases.add(name)
        else:
            seen[ptr] = name
    return aliases


def _make_tensor_sink(
    writer: "_StreamingShardWriter",
    name_mapper,
    tied_alias_keys: set[str],
    kv_cache_max_bound: float,
    kv_cache_format: str | dict[str, dict[str, str]] | None,
    is_modelopt_qlora: bool,
):
    """Build the per-tensor step both streaming exporters use.

    It fixes up one tensor, renames it, skips it if it duplicates another, and writes it out on CPU.
    """

    def sink(full_key: str, tensor: torch.Tensor) -> None:
        new_key, new_value = _postprocess_single_tensor(
            full_key, tensor, kv_cache_max_bound, kv_cache_format, is_modelopt_qlora
        )
        if new_key is None or new_value is None:
            return
        if name_mapper is not None:
            new_key = name_mapper(new_key)
        if new_key in tied_alias_keys:
            return
        writer.add(new_key, new_value.detach().contiguous().cpu())

    return sink


def _export_transformers_checkpoint_streaming(
    model: nn.Module,
    dtype: torch.dtype | None = None,
    is_modelopt_qlora: bool = False,
    export_dir: Path | str = ".",
    max_shard_size: int | str = "10GB",
    extra_state_dict: dict[str, torch.Tensor] | None = None,
    *,
    model_type: str | None,
    source: SourceCheckpoint | None,
    **kwargs,
) -> tuple[None, dict[str, Any]]:
    """Export a disk/CPU-offloaded model by streaming tensors layer-by-layer to shard files.

    The offloaded counterpart of :func:`_export_transformers_checkpoint`, which builds the
    whole quantized state dict at once and so needs every weight resident. Here each
    decoder layer is materialized, exported, and written to a shard file before the next
    one is touched, bounding peak memory at one layer plus one shard buffer.

    Model-level preparation (MoE input handling, resmooth/requantize, quant config) matches
    the resident path. The per-tensor work does not: instead of ``postprocess_state_dict``
    over a finished dict, each tensor goes through :func:`_postprocess_single_tensor` as it
    is produced. Two consequences follow from having no whole-dict view:

    - Tied weights are dropped by *name* from ``_tied_weights_keys`` (data_ptr is meaningless
      once weights move host<->device); see the TODO below on adopting ``all_tied_weights_keys``.
    - Conversion mappings that need tensor-level splits or merges cannot be reversed one
      tensor at a time, so they are rejected up front rather than exported incorrectly.

    Args:
        model: the full torch model to export, carrying accelerate offload hooks.
        dtype: weight dtype for unquantized layers, or the model's dtype if None.
        is_modelopt_qlora: whether the model is a ModelOpt QLoRA model.
        export_dir: directory to write shards and config artifacts into.
        max_shard_size: shard size limit, as bytes or a string such as ``"10GB"``.
        extra_state_dict: tensors the model itself never holds (e.g. MTP weights, which HF
            leaves orphaned) and which would otherwise be missing from the export.
        model_type: the workflow's model type (:class:`~modelopt.torch.opt.SessionModelInfo`).
        source: the checkpoint the model was loaded from, whose non-model files the export copies.

    Returns:
        ``(None, quant_config)``. No state dict is returned because none is ever
        assembled; shards, ``config.json``, and ``generation_config.json`` are written to
        ``export_dir`` directly. The caller writes ``hf_quant_config.json`` and merges
        ``quantization_config`` into ``config.json``.

    Raises:
        NotImplementedError: if the model's conversion mapping regroups tensors.
        RuntimeError: if decoder layers cannot be discovered for layer-wise materialization.
    """
    # Deferred: modelopt.torch.quantization imports modelopt.torch.export, so importing the
    # per-model PTQ module at module scope here would risk an import cycle.
    from modelopt.torch.models.step3p5.modeling_ptq import _reconstruct_fused_moe_linear

    export_dir = Path(export_dir)
    # Materialization dispatch walks the module tree from the root; without these maps each
    # call re-derives them, which is O(N^2) over a MoE model's expert modules.
    names = module_name_maps(model)

    # --- Same model-level setup as _export_transformers_checkpoint ---
    dtype = _resolve_export_dtype(model, dtype)
    _prepare_moe_inputs(model, dtype, is_modelopt_qlora, model_type=model_type)

    requantize_resmooth_fused_llm_layers(model, model_type=model_type)

    quant_config = get_quant_config(model, is_modelopt_qlora=is_modelopt_qlora)

    _warn_on_unsynced_moe_gate_up(model, model_type=model_type)

    # --- Per-tensor constants ---
    kv_cache_max_bound = 448
    kv_cache_format = _get_kv_cache_postprocess_config(quant_config["quantization"])

    # --- Tied alias keys to skip ---
    # data_ptr() is unreliable for disk-offloaded weights, so we use _tied_weights_keys.
    # Only apply when tie_word_embeddings=True: _tied_weights_keys can list keys whose
    # weights are not actually shared (e.g. if the model was saved with tie_word_embeddings=False
    # but the attribute was never cleared), which would incorrectly drop lm_head.weight.
    #
    # TODO(tied-map): the resident path reads HF's ``all_tied_weights_keys`` (covers dict-style/MoE
    # ties); this path could too, to close the streaming gap for offloaded 5.x models -- but that
    # swap needs offload-specific validation (meta tensors, per-tensor order, disk round-trip) first.
    raw_tied_keys: set[str] = (
        set(getattr(model, "_tied_weights_keys", None) or [])
        if getattr(model.config, "tie_word_embeddings", False)
        else set()
    )

    # --- Name mapper for per-tensor key reversal ---
    # Tensor names are applied inline; quant config names are handled by the caller.
    # Renames are all a per-tensor pass can reverse. The batch path additionally runs
    # revert_weight_conversion_quant_aware() for splits and merges, which need the whole
    # state dict to regroup tensors, so refuse rather than emit tensors under mismatched
    # hub keys.
    name_mapper = _build_reverse_name_mapper_or_none(model)

    raw_tied_keys = raw_tied_keys | _undeclared_tied_aliases(model)
    tied_alias_keys: set[str] = (
        {name_mapper(k) for k in raw_tied_keys} if name_mapper is not None else raw_tied_keys
    )

    # --- Decoder layers ---
    decoder_layers = LayerActivationCollector.get_decoder_layers(model)
    if decoder_layers is None:
        raise RuntimeError(
            "Streaming export requires discoverable decoder layers. "
            "The model architecture is not supported by LayerActivationCollector."
        )
    decoder_layer_ids = {id(m) for m in decoder_layers}
    # Descendants too, not just the layers: an offloaded layer's children return to meta
    # when its window closes, so a child-level check would re-enter and re-export weights
    # this pass already packed.
    decoder_owned_ids = {id(m) for layer in decoder_layers for m in layer.modules()}

    # --- Persistent-buffer predicate (mirrors state_dict() which excludes non-persistent) ---
    def _is_persistent_buffer(name: str) -> bool:
        parts = name.split(".")
        mod: nn.Module = model
        for part in parts[:-1]:
            mod = getattr(mod, part, mod)
        return parts[-1] not in getattr(mod, "_non_persistent_buffers_set", frozenset())

    # --- Stream tensors to shard files ---
    shard_size_bytes = _parse_shard_size(max_shard_size)
    writer = _StreamingShardWriter(export_dir, shard_size_bytes)
    # No export handler reads model_type today -- only the prepare handlers do, and this
    # path prepares from the root model above. Carried anyway so all three ExportContext
    # constructions agree and a future handler cannot silently receive None here.
    ctx = ExportContext(
        model=model,
        dtype=dtype,
        is_modelopt_qlora=is_modelopt_qlora,
        model_type=model_type,
    )
    seen_keys: set[str] = set()

    _stream_tensor = _make_tensor_sink(
        writer,
        name_mapper,
        tied_alias_keys,
        kv_cache_max_bound,
        kv_cache_format,
        is_modelopt_qlora,
    )

    # Decoder layers: materialize one at a time
    for layer_name, layer_module in model.named_modules():
        if id(layer_module) not in decoder_layer_ids:
            continue
        with (
            enable_weight_access_and_writeback(layer_module, model, names, writeback=False),
            _release_exported_tensors(layer_module),
        ):
            for sub_name, sub_mod in layer_module.named_modules():
                full_name = f"{layer_name}.{sub_name}" if sub_name else layer_name
                _dispatch_export_handler(full_name, sub_mod, ctx)
            _reconstruct_fused_moe_linear(layer_module)
            prefix = f"{layer_name}." if layer_name else ""
            for key, tensor in layer_module.state_dict().items():
                full_key = prefix + key
                if full_key in seen_keys:
                    continue
                seen_keys.add(full_key)
                _stream_tensor(full_key, tensor)
        torch.cuda.empty_cache()

    # Non-decoder modules whose weights are not directly readable (embed_tokens, norm,
    # lm_head, ...). Containers are skipped: their children get their own window.
    for name, module in model.named_modules():
        if id(module) in decoder_owned_ids:
            continue
        if not requires_weight_materialization(module, model, names):
            continue
        with enable_weight_access_and_writeback(module, model, names, writeback=False):
            for sub_name, sub_mod in module.named_modules():
                full_name = f"{name}.{sub_name}" if sub_name else name
                _dispatch_export_handler(full_name, sub_mod, ctx)
            prefix = f"{name}." if name else ""
            for key, tensor in module.state_dict().items():
                full_key = prefix + key
                if full_key in seen_keys or tensor.is_meta:
                    continue
                seen_keys.add(full_key)
                _stream_tensor(full_key, tensor)

    # GPU-resident parameters and persistent buffers (not covered by the above loops).
    # named_buffers() includes non-persistent buffers that state_dict() excludes; filter them.
    for name, tensor in itertools.chain(
        model.named_parameters(),
        ((n, b) for n, b in model.named_buffers() if _is_persistent_buffer(n)),
    ):
        if name in seen_keys or tensor is None or tensor.is_meta:
            continue
        seen_keys.add(name)
        _stream_tensor(name, tensor)

    # Tensors the model never held — e.g. MTP weights, which HF leaves orphaned because it
    # builds only num_hidden_layers decoders. They are already materialized and skip the
    # per-tensor postprocessing, matching how the batch path merges them after
    # postprocess_state_dict; only the hub-name reversal applies.
    for name, tensor in (extra_state_dict or {}).items():
        if name in seen_keys:
            continue
        seen_keys.add(name)
        writer.add(
            name_mapper(name) if name_mapper is not None else name,
            tensor.detach().contiguous().cpu(),
        )

    writer.finalize()

    save_non_weight_artifacts(model, export_dir, source=source)

    return None, quant_config


def _assert_fsdp2_owns_every_mesh_dim(model: nn.Module) -> None:
    """Refuse FSDP2 composed with another DTensor parallelism, e.g. FSDP2 + TP on a 2-D mesh.

    The gather window replicates a parameter over the FSDP mesh dims only, leaving any further
    dim sharded. The owner would then pack that still-partial tensor and write it under the full
    weight's name, so the checkpoint would silently hold one TP rank's slice. HSDP is fine: both
    of its dims belong to the FSDP mesh.
    """
    fsdp_meshes = [_get_fsdp2_mesh(m) for m in model.modules() if isinstance(m, FSDPModule)]
    fsdp_ndim = max((mesh.ndim for mesh in fsdp_meshes if mesh is not None), default=0)
    for name, param in model.named_parameters():
        if isinstance(param, DTensor) and param.device_mesh.ndim > fsdp_ndim:
            raise NotImplementedError(
                f"Export does not support FSDP2 combined with another DTensor parallelism: "
                f"{name} lives on a {param.device_mesh.ndim}-D mesh "
                f"{param.device_mesh.mesh_dim_names} while FSDP2 shards over "
                f"{fsdp_ndim} of its dims, so gathering it leaves it sharded on the rest."
            )


def collect_export_tensors(
    model: nn.Module,
    dtype: torch.dtype,
    is_modelopt_qlora: bool,
    *,
    owner: str,
    modelopt_session: ModelOptSession | None = None,
) -> list[tuple[str, torch.Tensor]]:
    """Pack each export unit and return this rank's ``(key, CPU tensor)`` pairs.

    Every rank must call this: each unit's gather is a collective that only completes once every
    rank arrives. ``owner`` decides who keeps a unit -- ``"share"`` deals them round-robin so each
    rank keeps roughly ``1/world`` of the model, ``"rank0"`` gives every unit to rank 0, which then
    holds the whole thing and must have room for it.

    All the gathers finish before this returns, so the caller can write or postprocess without
    stalling anyone. Returning a list rather than a generator is what guarantees that.

    ``modelopt_session`` is the workflow's :class:`~modelopt.torch.opt.ModelOptSession`, whose facts
    the packing uses rather than reading them off ``model``.
    """
    modelopt_session = ModelOptSession.resolve(modelopt_session, model)
    assert modelopt_session.model is not None  # resolve refuses a session without one
    return _collect_export_tensors(
        model, dtype, is_modelopt_qlora, owner=owner, model_type=modelopt_session.model.model_type
    )


def _collect_export_tensors(
    model: nn.Module,
    dtype: torch.dtype,
    is_modelopt_qlora: bool,
    *,
    owner: str,
    model_type: str | None,
) -> list[tuple[str, torch.Tensor]]:
    """:func:`collect_export_tensors` with the workflow's model type."""
    # Deferred: modelopt.torch.quantization imports modelopt.torch.export, so importing the
    # per-model PTQ module at module scope here would risk an import cycle.
    from modelopt.torch.models.step3p5.modeling_ptq import _reconstruct_fused_moe_linear

    _assert_fsdp2_owns_every_mesh_dim(model)
    # A forward leaves the root's parameters unsharded (FSDP2 skips the root's post-forward
    # reshard), and FSDP2's state_dict() pre-hook reshards a module's whole parameter group. Only
    # the owner calls state_dict() below, so it would reshard the root on its rank alone, and the
    # next gather window would then gather parameters on that rank that the others see as plain
    # tensors -- a collective they never join. Resharding locally on every rank first makes the
    # pre-hook a no-op.
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.reshard()
    my_rank, world = _dist.rank(), _dist.size()
    names = module_name_maps(model)
    ctx = ExportContext(
        model=model,
        dtype=dtype,
        is_modelopt_qlora=is_modelopt_qlora,
        model_type=model_type,
    )
    owned: list[tuple[str, torch.Tensor]] = []
    seen_keys: set[str] = set()

    for index, unit in enumerate(get_export_units(model)):
        is_owner = my_rank == 0 if owner == "rank0" else index % world == my_rank
        for module in unit:
            base = names.module_to_name.get(id(module), "")
            # Gathers the layer on every rank and leaves plain full weights, so the owner can pack
            # it exactly as a single-process export does. Every rank must enter -- gating around it
            # instead of inside it would leave the non-owners out of the collective.
            #
            # ``writeback=True`` is load-bearing, not a copy of the offload path above (which
            # passes False). False takes the ``fsdp_module.unshard()`` branch, which materializes
            # the *whole enclosing FSDP module*: for the non-layer unit that is the root, so every
            # rank would hold the entire model and the ~model/world bound this design exists for
            # would be gone. True instead redistributes only this module's own parameters. The
            # writeback itself is a no-op here -- packing rebinds the parameter, so the restore
            # copies the untouched gathered data back and drops the packed tensor, which is
            # exactly what we want.
            with enable_weight_access_and_writeback(module, model, names, writeback=True):
                if not is_owner:
                    continue
                for sub_name, sub_module in module.named_modules():
                    full_name = f"{base}.{sub_name}" if sub_name else base
                    _dispatch_export_handler(full_name, sub_module, ctx)
                _reconstruct_fused_moe_linear(module)
                prefix = f"{base}." if base else ""
                for key, tensor in module.state_dict().items():
                    full_key = prefix + key
                    if full_key in seen_keys or tensor.is_meta:
                        continue
                    seen_keys.add(full_key)
                    # Copy out inside the window: on exit the weights revert to sharded and the
                    # packed ones are dropped, so nothing is ever re-registered with FSDP.
                    owned.append((full_key, tensor.detach().contiguous().cpu()))
    return owned


def _export_fsdp2_checkpoint_streaming(
    model: nn.Module,
    dtype: torch.dtype | None = None,
    is_modelopt_qlora: bool = False,
    export_dir: Path | str = ".",
    max_shard_size: int | str = "10GB",
    extra_state_dict: dict[str, torch.Tensor] | None = None,
    *,
    model_type: str | None,
    source: SourceCheckpoint | None,
    **kwargs: Any,
) -> tuple[None, dict[str, Any]]:
    """Export an FSDP2 model by writing each rank's own layers straight to its own files.

    Every rank must call this and walks every layer, since rebuilding a layer needs all of them;
    only its owner keeps and writes it, so a rank buffers its own share (~model / world) rather
    than the whole checkpoint. Rank 0 names the shards
    and writes the index at the end. Returns ``(None, quant_config)`` -- no state dict is built, and
    the caller writes ``hf_quant_config.json``. ``model_type`` is the workflow's model type
    (:class:`~modelopt.torch.opt.SessionModelInfo`), and ``source`` the checkpoint the model was loaded
    from, whose non-model files the export copies.
    """
    export_dir = Path(export_dir)
    my_rank, world = _dist.rank(), _dist.size()

    # Setup only -- no global packing pass. Each layer is packed below once it has been gathered,
    # so the packer always sees a whole weight exactly as a single-process export would.
    dtype, tied_map, quant_config = _prepare_model_for_export(
        model, dtype, is_modelopt_qlora, model_type=model_type
    )

    kv_cache_max_bound = 448
    kv_cache_format = _get_kv_cache_postprocess_config(quant_config["quantization"])

    # Tied weights are dropped by name: with one unit in hand at a time there is no whole-dict
    # view to compare storage against. tied_map covers dict-style and MoE ties.
    tied_alias_keys = set(tied_map.alias_to_canonical) | _undeclared_tied_aliases(model)

    # Tensor transforms regroup state across keys, which a per-unit pass cannot do, so refuse
    # rather than write tensors under mismatched hub names.
    name_mapper = _build_reverse_name_mapper_or_none(model)
    if name_mapper is not None:
        tied_alias_keys = {name_mapper(k) for k in tied_alias_keys}

    writer = _StreamingShardWriter(
        export_dir, _parse_shard_size(max_shard_size), part_tag=f"r{my_rank:02d}_"
    )
    seen_keys: set[str] = set()

    _stream = _make_tensor_sink(
        writer,
        name_mapper,
        tied_alias_keys,
        kv_cache_max_bound,
        kv_cache_format,
        is_modelopt_qlora,
    )

    # Every gather is done before this returns, so no rank waits on any other below: all ranks
    # postprocess and write their own share at the same time, and a slow writer delays nobody.
    owned = _collect_export_tensors(
        model, dtype, is_modelopt_qlora, owner="share", model_type=model_type
    )
    for full_key, tensor in owned:
        if full_key in seen_keys:
            continue
        seen_keys.add(full_key)
        _stream(full_key, tensor)
    owned.clear()

    # Tensors the model never held (e.g. MTP weights). Rank 0 owns that slot, and they are already
    # materialized, so they skip the per-tensor postprocessing -- only the hub-name reversal applies.
    if my_rank == 0:
        for name, tensor in (extra_state_dict or {}).items():
            if name in seen_keys:
                continue
            seen_keys.add(name)
            writer.add(
                name_mapper(name) if name_mapper is not None else name,
                tensor.detach().contiguous().cpu(),
            )

    # Rank 0 can only name the shards once every rank has finished writing its parts.
    closed = writer.close()
    _dist.barrier()
    gathered: list[Any]
    if world > 1:
        # gather_object wants the receive list on the destination rank and None everywhere else.
        recv: list[Any] | None = [None] * world if my_rank == 0 else None
        torch.distributed.gather_object(closed, recv, dst=0)
        gathered = recv or []
    else:
        gathered = [closed]
    if my_rank == 0:
        name_shards_and_write_index(export_dir, gathered)
        save_non_weight_artifacts(model, export_dir, source=source)

    return None, quant_config
