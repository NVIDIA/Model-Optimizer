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

"""CPU tests of the SoloSpec acceptance-length script on a tiny NemotronH."""

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")
import transformers
from _test_utils.torch.speculative.solospec import load_solospec_tool
from _test_utils.torch.transformers_models import create_tiny_nemotron_h_dir, get_tiny_tokenizer
from packaging.version import Version

import modelopt.torch.speculative as mtsp
from modelopt.recipe import load_recipe
from modelopt.torch.speculative.plugins.solospec_decode import solospec_generate
from modelopt.torch.speculative.plugins.solospec_draft import MIN_TRANSFORMERS_VERSION
from modelopt.torch.speculative.plugins.solospec_tree import SoloSpecTreeBackend
from modelopt.torch.speculative.tree_decoding import tree_generate

pytestmark = pytest.mark.skipif(
    Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION),
    reason=f"SoloSpec needs transformers>={MIN_TRANSFORMERS_VERSION}",
)

measure_acceptance = load_solospec_tool("measure_acceptance")

_NEMOTRON = "modelopt_recipes/models/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
RECIPE = str(Path(__file__).parents[3] / _NEMOTRON / "speculative_decoding" / "solospec.yaml")
OVERRIDES = ["solospec.solospec_lora_rank=4", "solospec.solospec_lora_alpha=8"]


def _solospec_model(model_dir, adapter=None):
    """The tiny NemotronH converted with the recipe's SoloSpec settings."""
    model = transformers.AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    config = load_recipe(RECIPE, overrides=OVERRIDES).solospec.model_dump()
    config["solospec_init_adapter"] = adapter
    mtsp.convert(model, [("solospec", config)])
    return model.eval()


def _tiny_model_and_adapter(tmp_path):
    """The tiny NemotronH's directory, with a trained-like adapter saved to ``tmp_path / adapter``."""
    model_dir = create_tiny_nemotron_h_dir(
        tmp_path, with_tokenizer=True, dtype=torch.float32, max_position_embeddings=256
    )
    torch.manual_seed(0)
    trained = _solospec_model(model_dir)
    with torch.no_grad():
        for name, p in trained.named_parameters():
            if "lora_" in name:
                p.normal_(std=0.05)
    trained.save_adapter(tmp_path / "adapter")
    return model_dir


def test_main_writes_each_chats_decoding(tmp_path):
    """Without a tree_head section, or with --tree_nodes 0, main() decodes its share of the chats
    by chains, as solospec_generate does; the shards summarize."""
    model_dir = _tiny_model_and_adapter(tmp_path)
    messages = [[{"role": "user", "content": f"question {i} about {i * 7}"}] for i in range(5)]
    chats = tmp_path / "chats.jsonl"
    # A trailing blank line, as editors leave, holds no chat.
    chats.write_text("".join(json.dumps({"messages": m}) + "\n" for m in messages) + "\n")
    args = ["--recipe", RECIPE, "--adapter", str(tmp_path / "adapter"), "--model", str(model_dir)]
    args += ["--prompts", str(chats), "--output_dir", str(tmp_path / "out"), *OVERRIDES]
    args += ["--max_new_tokens", "13", "--world_size", "2"]
    for rank, chains in enumerate((["tree_head=null"], ["--tree_nodes", "0"])):
        measure_acceptance.main([*args, "--rank", str(rank), *chains])

    model = _solospec_model(model_dir, str(tmp_path / "adapter"))
    stops = (model.generation_config.eos_token_id,)
    records = []
    for rank in (0, 1):
        lines = (tmp_path / "out" / f"shard_{rank:05d}.jsonl").read_text().splitlines()
        records += [json.loads(line) for line in lines]
        for line, i in zip(lines, range(rank, 5, 2), strict=True):
            ids = get_tiny_tokenizer().apply_chat_template(
                messages[i], add_generation_prompt=True, return_dict=True
            )["input_ids"]
            out = solospec_generate(model, torch.tensor(ids), 13, stop_token_ids=stops)
            assert json.loads(line) == {
                "source_id": str(i),
                "prompt_tokens": len(ids),
                "completion_ids": out.tokens,
                "tokens": len(out.tokens),
                "blocks": len(out.block_tokens),
                "block_tokens": out.block_tokens,
            }
    tokens = sum(r["tokens"] for r in records)
    blocks = sum(r["blocks"] for r in records)
    summary = measure_acceptance.summarize(sorted((tmp_path / "out").glob("shard_*.jsonl")))
    assert summary["chats"] == 5
    assert summary["pooled_al"] == tokens / blocks
    assert summary["mean_al"] == pytest.approx(sum(r["tokens"] / r["blocks"] for r in records) / 5)


def test_main_decodes_and_records_trees(tmp_path):
    """With the recipe's tree_head section, main() decodes each chat by trees of its shape, with
    its own noise seed, as tree_generate does, here from templated prompt_ids; --record_topk
    records every step, grouped by chat, and the first shard saves the input embeddings."""
    model_dir = _tiny_model_and_adapter(tmp_path)
    prompts = [[1, 5, 9, 13, 2, 7], [3, 4, 5, 6], [8, 8, 2, 9, 10, 11, 12]]
    chats = tmp_path / "chats.jsonl"
    chats.write_text(
        "".join(
            json.dumps({"prompt_ids": p, "source_id": f"c{i}"}) + "\n"
            for i, p in enumerate(prompts)
        )
    )
    tree = {"n_nodes": 6, "candidates": 5, "stock_candidates": 3}
    measure_acceptance.main(
        [
            "--recipe",
            RECIPE,
            "--adapter",
            str(tmp_path / "adapter"),
            "--model",
            str(model_dir),
            "--prompts",
            str(chats),
            "--output_dir",
            str(tmp_path / "out"),
            "--max_new_tokens",
            "20",
            "--temperature",
            "1",
            "--top_p",
            "0.9",
            "--seed",
            "5",
            "--record_topk",
            "8",
            *OVERRIDES,
            *(f"tree_head.{k}={v}" for k, v in tree.items()),
        ]
    )
    model = _solospec_model(model_dir, str(tmp_path / "adapter"))
    stops = (model.generation_config.eos_token_id,)
    lines = (tmp_path / "out" / "shard_00000.jsonl").read_text().splitlines()
    requests = (tmp_path / "out" / "steps_00000" / "requests.jsonl").read_text().splitlines()
    for i, (line, request) in enumerate(zip(lines, requests, strict=True)):
        out = tree_generate(
            SoloSpecTreeBackend(model),
            torch.tensor(prompts[i]),
            20,
            seed=5 + i,
            stop_token_ids=stops,
            temperature=1.0,
            top_p=0.9,
            **tree,
        )
        record, request = json.loads(line), json.loads(request)
        assert record["source_id"] == request["group"] == f"c{i}"
        assert record["completion_ids"] == out.tokens
        assert record["block_tokens"] == out.block_tokens
        assert request["stream"] == out.stream and request["steps"] == len(out.block_tokens)
    torch.testing.assert_close(
        torch.load(tmp_path / "out" / "input_embeddings.pt"), model.get_input_embeddings().weight
    )


def test_main_needs_its_inputs_without_summarize(capsys):
    with pytest.raises(SystemExit):
        measure_acceptance.main(["--recipe", RECIPE])
    assert "--adapter, --prompts, --output_dir required" in capsys.readouterr().err
