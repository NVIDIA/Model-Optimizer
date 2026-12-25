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

"""Read FSDP2's dim-0 shards when Transformers' conversions can run on each shard."""

from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors.torch import safe_open
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from transformers.core_model_loading import (
    Concatenate,
    MergeModulelist,
    Transpose,
    WeightConverter,
    dot_natural_key,
)

from .hf_checkpoint_utils import resolve_checkpoint_file


@dataclass
class RankLocalWeight:
    """The sources and Transformers converter for one destination weight."""

    converter: WeightConverter | None
    mode: Literal["rows", "experts", "concat"]
    keys: dict[str, str | None] = field(default_factory=dict)


def rank_local_read_mode(
    converter: WeightConverter | None,
) -> Literal["rows", "experts", "concat"] | None:
    """Recognize only conversions whose outputs can be built from independent dim-0 shards."""
    if converter is None:
        return "rows"
    if type(converter) is not WeightConverter or len(converter.target_patterns) != 1:
        return None
    operations = converter.operations
    mode: Literal["rows", "experts", "concat"] = "rows"
    if type(operations[0]) is MergeModulelist and operations[0].dim == 0:
        mode, operations = "experts", operations[1:]
    elif type(operations[0]) is Concatenate and operations[0].dim == 0:
        mode, operations = "concat", operations[1:]
    for op in operations:
        if type(op) is Concatenate and op.dim > 0:
            continue
        if type(op) is Transpose and min(op.dim0, op.dim1) > 0 and not op.check_dims:
            continue
        return None
    return mode


def _local_rows(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    if not isinstance(tensor, DTensor):
        return tensor, 0
    if not all(isinstance(p, Replicate) or p == Shard(0) for p in tensor.placements):
        raise NotImplementedError(f"Cannot read FSDP2 rows for placements {tensor.placements}.")
    _, offset = compute_local_shape_and_global_offset(
        tensor.shape, tensor.device_mesh, tensor.placements
    )
    return tensor.to_local(), offset[0] if offset else 0


def _source_slices(weight, rows, num_rows, size):
    """Translate destination rows into source reads, in Transformers' input order."""
    keys = sorted(weight.keys, key=dot_natural_key)
    if rows is None or weight.mode == "rows":
        if rows is not None and any(size(key) != num_rows for key in keys):
            raise ValueError("Checkpoint rows do not match the weight's leading dimension.")
        return dict.fromkeys(keys, rows)

    ordered = [
        [key for key in keys if weight.keys[key] == pattern]
        for pattern in weight.converter.source_patterns
    ]
    if weight.mode == "experts":
        if any(len(stack) != num_rows for stack in ordered):
            raise ValueError(
                "Checkpoint expert count does not match the weight's leading dimension."
            )
        return {key: None for stack in ordered for key in stack[rows]}

    # Keep empty slices for sources outside the local rows, so the concatenate sees every input.
    slices = {}
    offset = 0
    for key in chain.from_iterable(ordered):
        n = size(key)
        slices[key] = slice(min(max(rows.start - offset, 0), n), min(max(rows.stop - offset, 0), n))
        offset += n
    if offset != num_rows:
        raise ValueError(
            "Concatenated checkpoint rows do not match the weight's leading dimension."
        )
    return slices


@torch.no_grad()
def read_rank_local_weights(
    model: torch.nn.Module,
    checkpoint: str,
    weight_map: dict[str, str],
    sources: dict[str, RankLocalWeight],
) -> None:
    """Copy local weights into the sharded model and close each file after its last use."""
    state = model.state_dict(keep_vars=True)
    opened: dict[str, Any] = {}

    def source(key):
        file = weight_map[key]
        if file not in opened:
            path = resolve_checkpoint_file(Path(checkpoint), file, max_bytes=None)
            opened[file] = safe_open(path, framework="pt", device="cpu").__enter__()
        return opened[file].get_slice(key)

    def read(key, rows):
        return source(key)[...] if rows is None else source(key)[rows]

    order = sorted(
        sources.items(),
        key=lambda item: (weight_map[next(iter(item[1].keys))], dot_natural_key(item[0])),
    )
    last_read = {weight_map[key]: i for i, (_, group) in enumerate(order) for key in group.keys}
    try:
        for i, (name, group) in enumerate(order):
            for file in [file for file in opened if last_read[file] < i]:
                opened.pop(file).__exit__(None, None, None)
            tensor = state[name]
            local, start = _local_rows(tensor)
            if not local.numel():
                continue
            rows = slice(start, start + local.shape[0]) if local.dim() else None
            try:
                slices = _source_slices(
                    group,
                    rows,
                    tensor.shape[0] if rows is not None else 0,
                    lambda key: source(key).get_shape()[0],
                )
                if group.converter is None:
                    value = read(*next(iter(slices.items())))
                else:
                    converter = WeightConverter(
                        source_patterns=group.converter.source_patterns,
                        target_patterns=group.converter.target_patterns,
                        operations=group.converter.operations,
                    )
                    for key, part in slices.items():
                        converter.add_tensor(name, key, group.keys[key], read(key, part))
                    value = converter.convert(name)[name]
            except (ValueError, KeyError) as error:
                raise RuntimeError(
                    f"FSDP2 could not read the checkpoint shard for {name!r}: {error}"
                ) from error
            if value.shape != local.shape:
                raise RuntimeError(
                    f"FSDP2 load: {name} has checkpoint shard shape {tuple(value.shape)}, "
                    f"expected {tuple(local.shape)}."
                )
            local.copy_(value)
            del value
    finally:
        for file in opened.values():
            file.__exit__(None, None, None)
