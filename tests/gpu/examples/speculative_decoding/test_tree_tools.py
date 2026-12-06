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

"""GPU round trip of the tree tools on tiny models: measure_acceptance.py records tree steps,
train_tree_head.py trains a head on them, and measure_acceptance.py decodes with that head."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import transformers
from _test_utils.torch.transformers_models import create_tiny_llama_dir, create_tiny_nemotron_h_dir
from packaging.version import Version

import modelopt.torch.speculative as mtsp
from modelopt.recipe import load_recipe
from modelopt.torch.speculative.plugins.solospec_draft import MIN_TRANSFORMERS_VERSION
from modelopt.torch.speculative.tree_head import TreeHead, load_tree_steps

_ROOT = Path(__file__).resolve().parents[4]
_TOOLS = _ROOT / "examples" / "speculative_decoding" / "solospec_tools"


def _script(name):
    spec = importlib.util.spec_from_file_location(f"solospec_{name}", _TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


measure_acceptance = _script("measure_acceptance")
train_tree_head = _script("train_tree_head")

TREE = ["tree_head.n_nodes=6", "tree_head.candidates=5", "tree_head.stock_candidates=3"]


def _solospec(tmp_path):
    """The recipe, a tiny NemotronH and a trained-like adapter for it."""
    pytest.importorskip("peft")
    recipe = str(
        _ROOT
        / "modelopt_recipes/models/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
        / "speculative_decoding/solospec.yaml"
    )
    overrides = ["solospec.solospec_lora_rank=4", "solospec.solospec_lora_alpha=8"]
    model_dir = create_tiny_nemotron_h_dir(
        tmp_path, with_tokenizer=True, dtype=torch.float32, max_position_embeddings=256
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    config = load_recipe(recipe, overrides=overrides).solospec.model_dump()
    mtsp.convert(model, [("solospec", config)])
    torch.manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(std=0.05)
    model.save_adapter(tmp_path / "adapter")
    return recipe, model_dir, tmp_path / "adapter", overrides


def _dflash(tmp_path):
    """The general DFlash recipe, a tiny Llama and a drafter exported for it."""
    recipe = str(_ROOT / "modelopt_recipes/general/speculative_decoding/dflash.yaml")
    overrides = [
        "dflash.dflash_block_size=6",
        "dflash.dflash_mask_token_id=0",
        "dflash.dflash_architecture_config.num_hidden_layers=2",
    ]
    model_dir = create_tiny_llama_dir(
        tmp_path,
        with_tokenizer=True,
        dtype=torch.float32,
        num_hidden_layers=4,
        max_position_embeddings=256,
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    torch.manual_seed(0)
    mtsp.convert(model, [("dflash", load_recipe(recipe, overrides=overrides).dflash.model_dump())])
    model.get_exporter().export(tmp_path / "drafter")
    return recipe, model_dir, tmp_path / "drafter", overrides


@pytest.mark.parametrize(
    "drafter",
    [
        pytest.param(
            "solospec",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION),
                reason=f"SoloSpec needs transformers>={MIN_TRANSFORMERS_VERSION}",
            ),
        ),
        "dflash",
    ],
)
def test_recorded_trees_train_a_head_that_decodes_losslessly(tmp_path, drafter):
    """Steps recorded by measure_acceptance.py train a head, stamped for their drafter, that
    decodes the completions stock trees decode; steps that do not replay are refused."""
    recipe, model_dir, adapter, overrides = {"solospec": _solospec, "dflash": _dflash}[drafter](
        tmp_path
    )
    torch.manual_seed(1)
    chats = tmp_path / "chats.jsonl"
    chats.write_text(
        "".join(
            json.dumps({"prompt_ids": torch.randint(1, 30, (6 + i,)).tolist()}) + "\n"
            for i in range(6)
        )
    )

    def decode(out, *extra):
        args = f"--recipe {recipe} --adapter {adapter} --model {model_dir}"
        args += f" --prompts {chats} --output_dir {out} --max_new_tokens 24 --temperature 1"
        measure_acceptance.main([*args.split(), *TREE, *overrides, *extra])
        return [json.loads(line) for line in (out / "shard_00000.jsonl").read_text().splitlines()]

    if drafter == "dflash":  # a recipe unlike the drafter in what its weights do not fix
        with pytest.raises(ValueError):
            decode(tmp_path / "mismatched", "dflash.dflash_block_size=8")
    stock = decode(tmp_path / "records", "--record_topk", "8")
    args = f"--data {tmp_path / 'records'} --output_dir {tmp_path / 'head'} --val_fraction 0.3"
    args += " --candidates 5 --rank 8 --mlp_dim 16 --hidden_features 4 --epochs 2 --batch_size 16"
    args += " --warmup 2 --device cuda"
    train_tree_head.main(args.split())
    history = json.loads((tmp_path / "head" / "history.json").read_text())
    assert (history["args"]["n_nodes"], history["args"]["stock_candidates"]) == (6, 3)  # recorded
    assert [c["epoch"] for c in history["curve"]] == [0, 1, 2]
    assert history["train_steps"] > 0 and history["val_steps"] > 0
    head = TreeHead.load(tmp_path / "head" / "tree_head.pt")
    assert (head.num_candidates, head.depth, head.backend) == (5, 5, drafter)
    scored = decode(tmp_path / "scored", "--tree_head", str(tmp_path / "head" / "tree_head.pt"))
    assert [r["completion_ids"] for r in scored] == [r["completion_ids"] for r in stock]

    shards = sorted((tmp_path / "records").glob("steps_*"))
    data = load_tree_steps(shards, 5)
    data["accepted"] = data["accepted"] + 1
    with pytest.raises(ValueError):
        train_tree_head._check_replay(data, shards)
