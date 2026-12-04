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

"""Helpers shared by the hierarchical LM-head example scripts.

Kept free of ``modelopt`` imports so the hidden-state dump can run in a stock
vLLM container.
"""

import json
from pathlib import Path

import torch
from safetensors import safe_open


def load_lm_head_weight(model_dir: str | Path, key: str = "lm_head.weight") -> torch.Tensor:
    """Read one tensor from a safetensors checkpoint without loading the rest."""
    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        if key not in weight_map:
            raise KeyError(f"{key} not in {index}")
        files = [model_dir / weight_map[key]]
    else:
        files = sorted(model_dir.glob("*.safetensors"))
    for file in files:
        with safe_open(file, framework="pt") as handle:
            names = handle.keys()
            if key in names:
                return handle.get_tensor(key)
    raise KeyError(f"{key} not found under {model_dir}")


def shard_paths(data_dir: str | Path) -> list[Path]:
    """Hidden-state shards written by ``dump_draft_hidden_states_vllm.py``."""
    paths = sorted(Path(data_dir).glob("hidden_*.safetensors"))
    if not paths:
        raise FileNotFoundError(f"no hidden_*.safetensors under {data_dir}")
    return paths
