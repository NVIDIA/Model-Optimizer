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

"""GPU test of the tree head's training, where its BF16 projections and TF32 toggles run."""

import math

import numpy as np
import torch
from _test_utils.torch.speculative.tree import TREE, record_bigram_steps

from modelopt.torch.speculative.tree_head import TreeHead, load_tree_steps, train_tree_head


def test_training_keeps_the_best_replayed_head(tmp_path):
    backend, _ = record_bigram_steps(tmp_path / "steps", requests=24, length=60)
    data = load_tree_steps([tmp_path / "steps"], TREE["candidates"])
    groups = np.unique(data["group"])
    val = np.isin(data["group"], groups[::4])
    embed = backend.input_embeddings.cuda()
    torch.manual_seed(0)
    head = TreeHead(
        embed.shape[1],
        data["hidden"].shape[-1],
        data["ids"].shape[1],
        num_candidates=TREE["candidates"],
        rank=16,
        mlp_dim=32,
        hidden_features=8,
        backend=backend.name,
    ).cuda()
    history = train_tree_head(
        head,
        data,
        np.flatnonzero(~val),
        np.flatnonzero(val),
        embed,
        n_nodes=TREE["n_nodes"],
        stock_candidates=TREE["stock_candidates"],
        epochs=3,
        batch_size=32,
        warmup=4,
        lr=3e-3,
        lr_wide=1e-3,
        log=lambda msg: None,
    )
    curve = history["curve"]
    assert [c["epoch"] for c in curve] == [0, 1, 2, 3]
    best = max(curve, key=lambda c: c["val_al"])
    assert history["best"] == {"epoch": best["epoch"], "val_al": best["val_al"]}
    assert curve[-1]["train_kl"] < curve[1]["train_kl"]
    assert math.isfinite(history["stock_al"]) and history["stock_al"] >= 1
    head.save(tmp_path / "head.pt")
    loaded = TreeHead.load(tmp_path / "head.pt", "cuda")
    assert loaded.backend == backend.name
    head.eval()
    inputs = (
        torch.as_tensor(data["ids"][:4], device="cuda"),
        torch.as_tensor(data["lp"][:4], device="cuda"),
        torch.as_tensor(data["root"][:4], device="cuda"),
        embed,
        torch.from_numpy(data["hidden"][:4].view(np.int16)).view(torch.bfloat16).cuda(),
    )
    with torch.no_grad():
        assert torch.equal(head(*inputs)[0], loaded(*inputs)[0])
