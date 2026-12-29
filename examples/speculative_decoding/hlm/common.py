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

"""Helpers shared by the cluster, train and evaluate scripts."""

from pathlib import Path

import torch
from safetensors import safe_open

from modelopt.torch.speculative.hlm import hierarchical_distillation_loss
from modelopt.torch.speculative.hlm.export import _weight_files


def load_tensor(model_dir: str | Path, key: str = "lm_head.weight") -> torch.Tensor:
    """Read one tensor from a single-file or sharded safetensors checkpoint."""
    files = _weight_files(Path(model_dir))
    if key not in files:
        raise KeyError(f"{key} not found under {model_dir}")
    with safe_open(files[key], framework="pt") as handle:
        return handle.get_tensor(key)


def shard_paths(data_dir: str | Path) -> list[Path]:
    """Hidden-state shards written by ``dump_draft_hidden_states_vllm.py``."""
    paths = sorted(Path(data_dir).glob("hidden_*.safetensors"))
    if not paths:
        raise FileNotFoundError(f"no hidden_*.safetensors under {data_dir}")
    return paths


def load_rows(paths: list[Path], max_rows: int) -> torch.Tensor:
    """The first ``max_rows`` hidden states across ``paths``, reading no more than that."""
    chunks, remaining = [], max_rows
    for path in paths:
        if remaining <= 0:
            break
        with safe_open(path, framework="pt") as handle:
            rows = handle.get_slice("hidden_states")
            take = min(remaining, rows.get_shape()[0])
            chunks.append(rows[:take])
        remaining -= take
    return torch.cat(chunks)


@torch.no_grad()
def score_router(router, rows, lm_head, top_ks, batch_rows) -> dict[str, float]:
    """Row-weighted mean of the distillation loss and top-K metrics over ``rows``."""
    totals: dict[str, float] = {}
    for start in range(0, rows.shape[0], batch_rows):
        chunk = rows[start : start + batch_rows].to(lm_head.device).float()
        _, metrics = hierarchical_distillation_loss(router, chunk, lm_head, top_ks=top_ks)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value) * chunk.shape[0]
    return {key: value / rows.shape[0] for key, value in totals.items()}
