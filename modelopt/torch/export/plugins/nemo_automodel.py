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

"""Export native AutoModel students with quantized routed experts."""

from pathlib import Path

import torch
from torch.distributed.tensor import DTensor

from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.utils.distributed import all_reduce, broadcast_from, rank
from modelopt.torch.utils.plugins.hf_checkpoint_utils import copy_off_index_safetensors

from ..distributed_writer import check_export_destination
from ..layer_utils import is_quantlinear
from ..quant_utils import get_quant_config
from ..quantized_weight_export import (
    capture_quantized_weight_export_state,
    export_quantized_weight_tensors,
)
from ..unified_export_hf import (
    _resolve_export_dtype,
    _source_checkpoint,
    _write_base_config,
    _write_hf_export_config,
)
from ..unified_export_hf_streaming import (
    _parse_shard_size,
    _StreamingShardWriter,
    name_shards_and_write_index,
)


@torch.no_grad()
def export_automodel_checkpoint(model, dtype, export_dir, max_shard_size, extra_state_dict):
    """Stream local experts and dense weights through the normal HF shard and config writers."""
    from modelopt.torch.quantization.plugins.nemo_automodel import (
        _QuantGroupedExperts,
        export_hf_experts,
    )

    dtype = _resolve_export_dtype(model, dtype)
    adapter = getattr(model, "state_dict_adapter", None)
    if adapter is None or not hasattr(adapter, "convert_single_tensor_to_hf"):
        raise NotImplementedError("Enable AutoModel's HF state dict adapter for export.")
    experts = {k: m for k, m in model.named_modules() if isinstance(m, _QuantGroupedExperts)}
    prefixes = tuple(f"{k}." for k in experts)
    linears = {k: m for k, m in model.named_modules() if is_quantlinear(m)}
    quantizers = []
    for name, module in model.named_modules():
        if not isinstance(module, TensorQuantizer) or name.startswith(prefixes):
            continue
        parent, _, role = name.rpartition(".")
        if module.is_enabled and (
            parent not in linears or role not in ("input_quantizer", "weight_quantizer")
        ):
            raise NotImplementedError(f"Unsupported AutoModel quantizer {name}.")
        quantizers.append(f"{name}.")
    skip = prefixes + tuple(quantizers)

    # One writer per EP partition. FSDP replicas see the same local expert IDs after gathering.
    def ownership():
        return {
            name: m._local_experts().indices(m.config.n_routed_experts)[:2]
            for name, m in experts.items()
        }

    partitions = all_reduce("AutoModel expert partitions", ownership, list)
    if any(list(part) != list(experts) for part in partitions):
        raise NotImplementedError("Export the full AutoModel student with all pipeline stages.")
    for name, module in experts.items():
        next_id = 0
        for start, stop in sorted({part[name] for part in partitions}):
            if start != next_id:
                raise ValueError(f"{name} has missing or overlapping expert partitions.")
            next_id = stop
        if next_id != module.config.n_routed_experts:
            raise ValueError(f"{name} is missing expert partitions. Export on all ranks.")
    export_dir = Path(export_dir)
    check_export_destination(export_dir)
    my_rank = rank()
    writer = _StreamingShardWriter(export_dir, _parse_shard_size(max_shard_size), f"r{my_rank}_")
    config = get_quant_config(model)
    excluded = set(config["quantization"].get("exclude_modules", []))

    def write_dense(name, tensor):
        """Map each dense parameter to its HF name before writing the weight and any scales."""
        # Use ModelOpt's functional packer so the student retains its trainable parameters.
        parent, _, attr = name.rpartition(".")
        state = None
        if attr == "weight" and parent in linears:
            state = capture_quantized_weight_export_state(linears[parent], cpu=False)
        for key, value in adapter.convert_single_tensor_to_hf(name, tensor):
            if state is not None:
                packed = export_quantized_weight_tensors(value.to(dtype), state, dtype)
                for suffix, data in packed.items():
                    writer.add(f"{key.removesuffix('.weight')}.{suffix}", data.contiguous().cpu())
            else:
                if key.endswith(".weight") and value.ndim >= 2:
                    excluded.add(key.removesuffix(".weight"))
                writer.add(key, value.contiguous().cpu())

    # Defer local I/O or adapter failures until all ranks have finished the same gathers.
    write_error = None
    for name, module in experts.items():
        packed = export_hf_experts(module, name, dtype)
        owner = next(
            i for i, part in enumerate(partitions) if part[name] == partitions[my_rank][name]
        )
        if my_rank == owner and write_error is None:
            try:
                for key, tensor in packed.items():
                    writer.add(key, tensor.contiguous().cpu())
            except Exception as exc:
                write_error = exc
        del packed

    for name, tensor in model.state_dict().items():
        if name.startswith(skip) or not isinstance(tensor, torch.Tensor):
            continue
        if isinstance(tensor, DTensor):
            tensor = tensor.full_tensor()
        if my_rank == 0 and write_error is None:
            try:
                write_dense(name, tensor)
            except Exception as exc:
                write_error = exc

    def close():
        if write_error is not None:
            raise write_error
        if my_rank == 0:
            for key, value in (extra_state_dict or {}).items():
                if key.startswith(prefixes):
                    raise ValueError(f"Extra tensor {key} conflicts with trained experts.")
                if key.endswith(".weight"):
                    excluded.add(key.removesuffix(".weight"))
                writer.add(key, value.detach().contiguous().cpu())
        return writer.close()

    shards = all_reduce("AutoModel export shards", close, list)

    def finalize():
        name_shards_and_write_index(export_dir, shards)
        config["quantization"]["exclude_modules"] = sorted(excluded)
        _write_base_config(model, export_dir)
        copy_off_index_safetensors(_source_checkpoint(model), export_dir)
        _write_hf_export_config(model, config, export_dir)

    broadcast_from("AutoModel HF checkpoint", finalize)
