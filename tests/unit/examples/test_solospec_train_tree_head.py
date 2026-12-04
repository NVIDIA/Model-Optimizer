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

"""CPU tests of the tree head training script."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from _test_utils.torch.speculative.tree import TREE, record_bigram_steps

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = _ROOT / "examples" / "speculative_decoding" / "solospec_tools" / "train_tree_head.py"
_SPEC = importlib.util.spec_from_file_location("solospec_train_tree_head", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
train_tree_head = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(train_tree_head)

RECIPE = str(
    _ROOT
    / "modelopt_recipes/models/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
    / "speculative_decoding/solospec.yaml"
)


def test_validation_split_keeps_a_prompt_together():
    groups = np.array([f"p{i % 50}" for i in range(500)])
    val = train_tree_head._validation(groups, 0.2, "salt")
    for g in np.unique(groups):
        assert len(set(val[groups == g])) == 1
    assert 0.05 < val.mean() < 0.4
    assert not np.array_equal(val, train_tree_head._validation(groups, 0.2, "other"))


def test_main_takes_the_head_settings_from_the_recipe(tmp_path):
    """A head setting without a flag comes from the recipe's tree_head, overrides included; the
    trees keep the recorded settings, not the recipe's. history.json records what training used."""
    steps = tmp_path / "records" / "steps_00000"
    backend, _ = record_bigram_steps(steps, requests=12, length=40)
    # As measure_acceptance.py records the steps' settings.
    recorded = {"tree_nodes": TREE["n_nodes"], "tree_stock_candidates": TREE["stock_candidates"]}
    (steps / "manifest.json").write_text(
        json.dumps({"backend": backend.name, "tree_head": None, **recorded})
    )
    torch.save(backend.input_embeddings, tmp_path / "records" / "input_embeddings.pt")
    args = f"--data {tmp_path / 'records'} --output_dir {tmp_path / 'head'} --device cpu"
    args += f" --recipe {RECIPE} tree_head.mlp_dim=16 --candidates {TREE['candidates']}"
    args += " --rank 8 --epochs 1 --val_fraction 0.3"
    train_tree_head.main(args.split())
    used = json.loads((tmp_path / "head" / "history.json").read_text())["args"]
    assert used["mlp_dim"] == 16
    assert used["n_nodes"] == recorded["tree_nodes"]
    assert used["stock_candidates"] == recorded["tree_stock_candidates"]
