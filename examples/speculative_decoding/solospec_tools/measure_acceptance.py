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

"""Acceptance length of a SoloSpec adapter or a DFlash-family drafter, by decoding chats in PyTorch.

SoloSpec: the base model and the adapter load as the recipe trained them, so the drafter routes and
quantizes as in training. Each chat is rendered by the chat template with the generation prompt,
then decoded by draft-verify steps (``solospec_generate``) until a stop token of the generation
config or ``--max_new_tokens``. One record per chat goes to ``<output_dir>/shard_<rank>.jsonl``:
its ``source_id`` (the line number if it has none), ``prompt_tokens``, the completion's
``completion_ids`` and ``tokens``, its ``blocks`` (draft-verify steps) and ``block_tokens`` (the
tokens each step committed). The acceptance length (AL) is tokens per step: pooled is all tokens
over all steps, the decision metric; mean is the mean over chats of each chat's AL.

With trees, each step proposes a tree instead of a chain (``tree_generate``): stock trees, or
trees scored by a re-scorer head (``--tree_head``, see train_tree_head.py). The recipe's
``tree_head`` section gives the tree shape, which ``--tree_nodes``, ``--tree_candidates`` and
``--tree_stock_candidates`` override; ``--tree_nodes 0``, or a recipe without the section, decodes
chains. Trees verify by sample-and-match, each chat with its own noise seed (``--seed`` plus its
line number), so a chat's completion does not depend on the trees. ``--record_topk 64`` also
records every step for head training in ``<output_dir>/steps_<rank>``; the first shard saves the
model's input embeddings, which the head reads, to ``<output_dir>/input_embeddings.pt``.

A DFlash-family recipe (DFlash, DFlash2 or LiLiCorr) decodes by trees only, grown from the
drafter's backbone rows (``DFlashTreeBackend``): ``--adapter`` is then the exported drafter, loaded
as ``dflash_init_checkpoint``, and a recipe whose block size, mask token or target layers differ
from its config.json is refused. ``--tree_nodes <block size> --tree_stock_candidates 1`` drafts
top-1 chains: at temperature 0, greedy chain decoding, except that MASK is never proposed.

The prompt file is JSONL with ``messages`` in OpenAI format (a trailing empty assistant turn is
dropped), or a corpus record's templated ``prompt_ids``, and an optional ``source_id``. Run one
process per GPU, each on its share of the chats, then summarize the shards; extra arguments
override recipe fields, as in main.py::

    CUDA_VISIBLE_DEVICES=0 python measure_acceptance.py --recipe <solospec.yaml> \\
        --adapter <adapter dir> --prompts <chats.jsonl> --output_dir <dir> \\
        [--model <base>] [--rank 0 --world_size 4] [--max_new_tokens 1024] [--enable_thinking] \\
        [--temperature 1 --top_k 20 --top_p 0.95 --seed 1234] [model.config_overrides=...] \\
        [--tree_nodes 12] [--tree_head <tree_head.pt>] [--record_topk 64]
    python measure_acceptance.py --summarize <dir>
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

import modelopt.torch.speculative as mtsp
from modelopt.recipe import load_recipe
from modelopt.recipe.config import ModelOptDFlashRecipe, ModelOptSoloSpecRecipe
from modelopt.torch.speculative.config import TreeHeadConfig
from modelopt.torch.speculative.plugins.dflash_tree import DFlashTreeBackend
from modelopt.torch.speculative.plugins.solospec_decode import solospec_generate
from modelopt.torch.speculative.plugins.solospec_tree import SoloSpecTreeBackend
from modelopt.torch.speculative.tree_decoding import TreeStepRecorder, tree_generate
from modelopt.torch.speculative.tree_head import TreeHead
from modelopt.torch.speculative.utils import load_vlm_or_llm


def _chats(path, rank: int, world_size: int):
    """``(line, source_id, messages, prompt_ids)`` of every world_size-th chat of a prompt file,
    from line rank; a chat has ``messages`` or ``prompt_ids``, the other is None."""
    with open(path) as f:
        for i, line in enumerate(f):
            if i % world_size != rank or not line.strip():
                continue
            chat = json.loads(line)
            source_id = str(i if chat.get("source_id") is None else chat["source_id"])
            if "prompt_ids" in chat:
                yield i, source_id, None, chat["prompt_ids"]
                continue
            messages = chat["messages"]
            if messages and messages[-1]["role"] == "assistant" and not messages[-1]["content"]:
                messages = messages[:-1]
            yield i, source_id, messages, None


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


def _resolve_tree_flags(args, tree: TreeHeadConfig | None):
    """Set the tree flags left unset from the recipe's ``tree_head`` section; else chains."""
    shape = TreeHeadConfig() if tree is None else tree
    resolved = {
        "tree_nodes": 0 if tree is None else tree.n_nodes,
        "tree_candidates": shape.candidates,
        "tree_stock_candidates": shape.stock_candidates,
    }
    for flag, value in resolved.items():
        if getattr(args, flag) is None:
            setattr(args, flag, value)


def _check_drafter_config(model, drafter):
    """Refuse a recipe that differs from the exported ``drafter`` in what its weights do not fix."""
    path = Path(drafter)
    config = json.loads(((path if path.is_dir() else path.parent) / "config.json").read_text())
    draft = config.get("dflash_config", {})
    saved = {
        "block_size": config.get("block_size", draft.get("block_size")),
        "mask_token_id": draft.get("mask_token_id"),
        "target_layer_ids": draft.get("target_layer_ids"),
    }
    loaded = {
        "block_size": model.dflash_block_size,
        "mask_token_id": model.mask_token_id,
        "target_layer_ids": list(model.target_layer_ids),
    }
    if saved != loaded:
        raise ValueError(
            f"The recipe gives the drafter {loaded}, its config.json {saved}: set dflash_block_size, "
            "dflash_mask_token_id and dflash_architecture_config.target_layer_ids to the drafter's."
        )


def _load(args, recipe):
    """The tokenizer, the recipe's model, converted with the adapter or the exported drafter, on
    this process's GPU, and the tree backend class that decodes it."""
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
    if isinstance(recipe, ModelOptDFlashRecipe):
        config = recipe.dflash.model_dump()
        config.update(dflash_offline=False, dflash_init_checkpoint=args.adapter)
        if config["dflash_mask_token_id"] is None:
            config["dflash_mask_token_id"] = getattr(tokenizer, "mask_token_id", None)
        if config["dflash_mask_token_id"] is None:
            raise ValueError(
                "dflash.dflash_mask_token_id is required: set it in the recipe or use a tokenizer "
                "that defines mask_token_id."
            )
        mtsp.convert(model, [("dflash", config)])
        _check_drafter_config(model, args.adapter)
        return tokenizer, model.eval(), DFlashTreeBackend
    config = recipe.solospec.model_dump()
    config["solospec_init_adapter"] = args.adapter
    if config["solospec_mask_token_id"] is None:
        config["solospec_mask_token_id"] = tokenizer.mask_token_id
    mtsp.convert(model, [("solospec", config)])
    return tokenizer, model.eval(), SoloSpecTreeBackend


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--summarize", metavar="DIR", help="Print the AL of DIR's shards and exit.")
    parser.add_argument("--recipe", help="The recipe the adapter or drafter was trained with.")
    parser.add_argument(
        "--adapter", help="SoloSpec adapter directory, as training writes it, or exported drafter."
    )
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
    parser.add_argument(
        "--tree_nodes", type=int, help="Tree size, 0 for chains; default: the recipe's tree_head."
    )
    parser.add_argument("--tree_candidates", type=int, help="Candidates per tree row.")
    parser.add_argument(
        "--tree_stock_candidates", type=int, help="Candidates per row of stock trees."
    )
    parser.add_argument("--tree_head", help="Re-scorer head that scores the trees.")
    parser.add_argument(
        "--record_topk", type=int, default=0, help="Record tree steps with this many top tokens."
    )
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

    recipe = load_recipe(args.recipe, overrides=overrides)
    if not isinstance(recipe, (ModelOptSoloSpecRecipe, ModelOptDFlashRecipe)):
        raise ValueError(
            f"{args.recipe} is a {type(recipe).__name__}, not a SoloSpec or DFlash recipe."
        )
    _resolve_tree_flags(args, recipe.tree_head)
    if not args.tree_nodes and (args.tree_head or args.record_topk):
        parser.error(
            "--tree_head and --record_topk need trees (--tree_nodes or the recipe's tree_head)"
        )
    if isinstance(recipe, ModelOptDFlashRecipe) and not args.tree_nodes:
        parser.error("a DFlash recipe needs trees (--tree_nodes or the recipe's tree_head)")

    tokenizer, model, backend_class = _load(args, recipe)
    device = model.get_input_embeddings().weight.device
    stops = model.generation_config.eos_token_id
    stops = tuple(stops if isinstance(stops, list) else [] if stops is None else [stops])
    shard = Path(args.output_dir) / f"shard_{args.rank:05d}.jsonl"
    shard.parent.mkdir(parents=True, exist_ok=True)
    head = TreeHead.load(args.tree_head, device) if args.tree_head else None
    backend = backend_class(model) if args.tree_nodes else None
    recorder = None
    if backend and args.record_topk:
        settings = {k: v for k, v in vars(args).items() if k not in ("rank", "summarize")}
        recorder = TreeStepRecorder(
            shard.parent / f"steps_{args.rank:05d}",
            manifest={**settings, "backend": backend.name},
        )
        if args.rank == 0:
            embeddings = backend.input_embeddings.detach().cpu()
            torch.save(embeddings, shard.parent / "input_embeddings.pt")
    with open(shard, "w") as f:
        for line, source_id, messages, ids in _chats(args.prompts, args.rank, args.world_size):
            if ids is None:
                ids = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    enable_thinking=args.enable_thinking,
                    return_dict=True,
                )["input_ids"]
            sampling = {"temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p}
            if backend:
                out = tree_generate(
                    backend,
                    torch.tensor(ids, device=device),
                    args.max_new_tokens,
                    seed=args.seed + line,
                    stop_token_ids=stops,
                    n_nodes=args.tree_nodes,
                    candidates=args.tree_candidates,
                    stock_candidates=args.tree_stock_candidates,
                    head=head,
                    record_topk=args.record_topk,
                    **sampling,
                )
                if recorder:
                    recorder.add_request(len(ids), out, group=source_id)
            else:
                out = solospec_generate(
                    model,
                    torch.tensor(ids, device=device),
                    args.max_new_tokens,
                    stop_token_ids=stops,
                    # Per chat, so that a chat's draws do not depend on the sharding.
                    generator=torch.Generator(device).manual_seed(args.seed),
                    **sampling,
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
    if recorder:
        recorder.close()
    print(json.dumps({"shard": str(shard), **summarize([shard])}))


if __name__ == "__main__":
    main()
