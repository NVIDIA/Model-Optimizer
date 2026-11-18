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

"""Acceptance length of a SoloSpec adapter, by SoloSpec decoding of chat prompts in PyTorch.

The base model and the adapter load as the SoloSpec recipe trained them, so the drafter routes and
quantizes as in training. Each chat is rendered by the chat template with the generation prompt,
then decoded by draft-verify steps (``solospec_generate``) until a stop token of the generation
config or ``--max_new_tokens``. One record per chat goes to ``<output_dir>/shard_<rank>.jsonl``:
its ``source_id`` (the line number if it has none), ``prompt_tokens``, the completion's
``completion_ids`` and ``tokens``, its ``blocks`` (draft-verify steps) and ``block_tokens`` (the
tokens each step committed). The acceptance length (AL) is tokens per step: pooled is all tokens
over all steps, the decision metric; mean is the mean over chats of each chat's AL.

The prompt file is JSONL with ``messages`` in OpenAI format (a trailing empty assistant turn is
dropped) and an optional ``source_id``. Run one process per GPU, each on its share of the chats,
then summarize the shards; extra arguments override recipe fields, as in main.py::

    CUDA_VISIBLE_DEVICES=0 python measure_acceptance.py --recipe <solospec.yaml> \\
        --adapter <adapter dir> --prompts <chats.jsonl> --output_dir <dir> \\
        [--model <base>] [--rank 0 --world_size 4] [--max_new_tokens 1024] [--enable_thinking] \\
        [--temperature 1 --top_k 20 --top_p 0.95 --seed 1234] [model.config_overrides=...]
    python measure_acceptance.py --summarize <dir>
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

import modelopt.torch.speculative as mtsp
from modelopt.recipe import load_recipe
from modelopt.recipe.config import ModelOptSoloSpecRecipe
from modelopt.torch.speculative.plugins.solospec_decode import solospec_generate
from modelopt.torch.speculative.utils import load_vlm_or_llm


def _chats(path, rank: int, world_size: int):
    """``(source_id, messages)`` of every world_size-th chat of a prompt file, from line rank."""
    with open(path) as f:
        for i, line in enumerate(f):
            if i % world_size != rank or not line.strip():
                continue
            chat = json.loads(line)
            messages = chat["messages"]
            if messages and messages[-1]["role"] == "assistant" and not messages[-1]["content"]:
                messages = messages[:-1]
            source_id = chat.get("source_id")
            yield str(i if source_id is None else source_id), messages


def summarize(shards) -> dict:
    """Pooled and mean acceptance length over the records of the ``shards``."""
    records = [json.loads(line) for shard in shards for line in open(shard)]
    tokens = sum(r["tokens"] for r in records)
    blocks = sum(r["blocks"] for r in records)
    per_chat = [r["tokens"] / r["blocks"] for r in records if r["blocks"]]
    return {
        "chats": len(records),
        "tokens": tokens,
        "blocks": blocks,
        "pooled_al": tokens / blocks if blocks else 0.0,
        "mean_al": sum(per_chat) / len(per_chat) if per_chat else 0.0,
    }


def _load(args, overrides):
    """The tokenizer and the SoloSpec model of the recipe, with the adapter, on this process's GPU."""
    recipe = load_recipe(args.recipe, overrides=overrides)
    if not isinstance(recipe, ModelOptSoloSpecRecipe):
        raise ValueError(f"{args.recipe} is a {type(recipe).__name__}, not a SoloSpec recipe.")
    path = args.model or recipe.model.model_name_or_path
    if not path:
        raise ValueError(
            "Name the base model with --model or the recipe's model.model_name_or_path."
        )
    tokenizer = AutoTokenizer.from_pretrained(
        path, trust_remote_code=recipe.model.trust_remote_code
    )
    model = load_vlm_or_llm(
        path,
        dtype="auto",
        device_map="cuda" if torch.cuda.is_available() else None,
        trust_remote_code=recipe.model.trust_remote_code,
        config_overrides=recipe.model.config_overrides,
        causal_lm=True,
    )
    config = recipe.solospec.model_dump()
    config["solospec_init_adapter"] = args.adapter
    if config["solospec_mask_token_id"] is None:
        config["solospec_mask_token_id"] = tokenizer.mask_token_id
    mtsp.convert(model, [("solospec", config)])
    return tokenizer, model.eval()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--summarize", metavar="DIR", help="Print the AL of DIR's shards and exit.")
    parser.add_argument("--recipe", help="The SoloSpec recipe the adapter was trained with.")
    parser.add_argument("--adapter", help="Adapter directory, as training writes it.")
    parser.add_argument("--model", help="Base model, if not the recipe's.")
    parser.add_argument("--prompts", help="JSONL file of chats.")
    parser.add_argument("--output_dir", help="Directory of the record shards.")
    parser.add_argument("--rank", type=int, default=0, help="This process's share of the chats.")
    parser.add_argument("--world_size", type=int, default=1, help="Number of shares.")
    parser.add_argument("--max_new_tokens", type=int, default=1024, help="Longest completion.")
    parser.add_argument("--enable_thinking", action="store_true", help="Render with thinking on.")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 decodes greedily.")
    parser.add_argument("--top_k", type=int, default=0, help="Sampling's top-k cut; 0: none.")
    parser.add_argument("--top_p", type=float, default=1.0, help="Sampling's nucleus; 1: none.")
    parser.add_argument("--seed", type=int, default=1234, help="Seed of each chat's sampling.")
    args, overrides = parser.parse_known_args(argv)
    if args.summarize:
        print(json.dumps(summarize(sorted(Path(args.summarize).glob("shard_*.jsonl")))))
        return
    missing = [
        f"--{k}" for k in ("recipe", "adapter", "prompts", "output_dir") if not getattr(args, k)
    ]
    if missing:
        parser.error(f"{', '.join(missing)} required without --summarize")
    if not 0 <= args.rank < args.world_size:
        parser.error("--rank must be at least 0 and below --world_size")

    tokenizer, model = _load(args, overrides)
    device = model.get_input_embeddings().weight.device
    stops = model.generation_config.eos_token_id
    stops = tuple(stops if isinstance(stops, list) else [] if stops is None else [stops])
    shard = Path(args.output_dir) / f"shard_{args.rank:05d}.jsonl"
    shard.parent.mkdir(parents=True, exist_ok=True)
    with open(shard, "w") as f:
        for source_id, messages in _chats(args.prompts, args.rank, args.world_size):
            ids = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                enable_thinking=args.enable_thinking,
                return_dict=True,
            )["input_ids"]
            out = solospec_generate(
                model,
                torch.tensor(ids, device=device),
                args.max_new_tokens,
                stop_token_ids=stops,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                # Per chat, so that a chat's draws do not depend on the sharding.
                generator=torch.Generator(device).manual_seed(args.seed),
            )
            record = {
                "source_id": source_id,
                "prompt_tokens": len(ids),
                "completion_ids": out.tokens,
                "tokens": len(out.tokens),
                "blocks": len(out.block_tokens),
                "block_tokens": out.block_tokens,
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
    print(json.dumps({"shard": str(shard), **summarize([shard])}))


if __name__ == "__main__":
    main()
