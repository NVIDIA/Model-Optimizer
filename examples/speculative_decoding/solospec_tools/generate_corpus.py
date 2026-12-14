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

"""A SoloSpec corpus: a model's greedy completions of chat prompts, as pre-tokenized records.

Each chat is rendered by the model's chat template with the generation prompt and fed to vLLM as
token ids; the completion is decoded greedily (temperature 0). A record stores ``prompt_ids`` and
``completion_ids`` as the engine took and returned them, except that the stop token that ended a
completion is dropped, on every family but Gemma-4, whose completions keep it as their last
target. Thinking is on for ``--thinking_fraction`` of the chats, drawn from a hash of the
messages, so a chat keeps its draw under any sharding; each record stores its draw. Chats whose
prompt is not 8 to ``--max_prompt_tokens`` tokens long, completions shorter than 128 tokens and
records holding the family's MASK token are dropped, as in the collections the recipes trained on.

The prompt file is UTF-8 JSONL with ``messages`` in OpenAI format (a trailing empty assistant
turn is dropped) and an optional ``source_id``, kept in the record as a string (the chat's line
number if it has none); blank lines are skipped. Run one process per GPU, each on its share of the
chats, writing ``<output_dir>/shard_<rank>.jsonl``::

    CUDA_VISIBLE_DEVICES=0 python generate_corpus.py --model <base> --prompts <chats.jsonl> \\
        --output_dir <corpus> --rank 0 --world_size 4 [--thinking_fraction 0.5] \\
        [--max_new_tokens 8192] [--max_prompt_tokens 4096]

The base must be the checkpoint the recipe trains, so that a window's accepted rows are the ones
the corpus holds.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

from transformers import AutoConfig, AutoTokenizer

_MIN_PROMPT_TOKENS = 8
_MIN_COMPLETION_TOKENS = 128

# By model type: the tokens that stop a completion (the generation config's EOS tokens), whether a
# completion keeps the one that ended it, and the MASK token of the recipes.
_FAMILIES = {
    "gemma4": (("<eos>", "<turn|>", "<|tool_response>"), True, "<mask>"),
    "nemotron_h": (("</s>", "<|im_end|>"), False, "<SPECIAL_18>"),
    "qwen3": (("<|im_end|>", "<|endoftext|>"), False, "<|fim_pad|>"),
    "qwen3_5": (("<|im_end|>", "<|endoftext|>"), False, "<|fim_pad|>"),
    "qwen3_5_moe": (("<|im_end|>", "<|endoftext|>"), False, "<|fim_pad|>"),
}


class _Family(NamedTuple):
    stop_ids: frozenset[int]
    keeps_stop: bool
    mask_id: int


class _Prompt(NamedTuple):
    ids: list[int]
    thinking: bool
    source_id: str


def _family(tokenizer, model_type: str) -> _Family:
    """The stop and MASK token ids of the model's family, which a text-only model type shares."""
    model_type = model_type.removesuffix("_text")
    if model_type not in _FAMILIES:
        raise ValueError(
            f"model_type {model_type!r} has no stop and MASK tokens in _FAMILIES; supported: "
            f"{sorted(_FAMILIES)}"
        )
    stop_tokens, keeps_stop, mask_token = _FAMILIES[model_type]
    tokens = [*stop_tokens, mask_token]
    ids = tokenizer.convert_tokens_to_ids(tokens)
    unknown = [t for t, i in zip(tokens, ids) if i is None or i == tokenizer.unk_token_id]
    if unknown:
        raise ValueError(f"The {model_type} tokenizer lacks the tokens {unknown} of _FAMILIES")
    return _Family(frozenset(ids[:-1]), keeps_stop, ids[-1])


def _thinks(messages: list[dict], fraction: float) -> bool:
    """Whether a chat renders with thinking on, a draw that depends only on its messages."""
    digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < fraction


def _prompts(
    path, rank: int, world_size: int, tokenizer, thinking_fraction: float, max_prompt_tokens: int
) -> list[_Prompt]:
    """The rendered prompts of every world_size-th chat of a prompt file, from line rank."""
    prompts = []
    # UTF-8 whatever the locale: another encoding would garble the chats, and their thinking draws.
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % world_size != rank or not line.strip():
                continue
            chat = json.loads(line)
            messages = chat["messages"]
            if messages and messages[-1]["role"] == "assistant" and not messages[-1]["content"]:
                messages = messages[:-1]
            thinking = _thinks(messages, thinking_fraction)
            ids = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, enable_thinking=thinking, return_dict=True
            )["input_ids"]
            if _MIN_PROMPT_TOKENS <= len(ids) <= max_prompt_tokens:
                # A string in every record: datasets fails on a column that starts with only nulls.
                source_id = chat.get("source_id")
                prompts.append(_Prompt(ids, thinking, str(i if source_id is None else source_id)))
    return prompts


def _record(prompt: _Prompt, token_ids, finish_reason: str, family: _Family) -> dict | None:
    """The corpus record of a prompt and its generated tokens, or None if the collection drops it."""
    completion = list(token_ids)
    if completion and completion[-1] in family.stop_ids and not family.keeps_stop:
        completion.pop()
    if len(completion) < _MIN_COMPLETION_TOKENS or family.mask_id in (*prompt.ids, *completion):
        return None
    return {
        "prompt_ids": prompt.ids,
        "completion_ids": completion,
        "source_id": prompt.source_id,
        "thinking": prompt.thinking,
        "finish_reason": finish_reason,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="Checkpoint directory of the base model.")
    parser.add_argument("--prompts", required=True, help="JSONL file of chats.")
    parser.add_argument("--output_dir", required=True, help="Directory of the corpus shards.")
    parser.add_argument("--rank", type=int, default=0, help="This process's share of the chats.")
    parser.add_argument("--world_size", type=int, default=1, help="Number of shares.")
    parser.add_argument(
        "--thinking_fraction", type=float, default=0.0, help="Share of chats with thinking on."
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=4096, help="Longest completion, in tokens."
    )
    parser.add_argument(
        "--max_prompt_tokens", type=int, default=4096, help="Longest prompt kept, in tokens."
    )
    args = parser.parse_args(argv)
    if not 0 <= args.rank < args.world_size:
        parser.error("--rank must be at least 0 and below --world_size")
    if not 0 <= args.thinking_fraction <= 1:
        parser.error("--thinking_fraction must be between 0 and 1")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    family = _family(tokenizer, AutoConfig.from_pretrained(args.model).model_type)
    prompts = _prompts(
        args.prompts,
        args.rank,
        args.world_size,
        tokenizer,
        args.thinking_fraction,
        args.max_prompt_tokens,
    )
    shard = Path(args.output_dir) / f"shard_{args.rank:05d}.jsonl"
    shard.parent.mkdir(parents=True, exist_ok=True)

    # vLLM is imported here only, so that the helpers above import, and are tested, without it.
    from vllm import LLM, SamplingParams, TokensPrompt

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_prompt_tokens + args.max_new_tokens,
    )
    params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        stop_token_ids=sorted(family.stop_ids),
        skip_special_tokens=False,
        detokenize=False,
    )
    results = llm.generate([TokensPrompt(prompt_token_ids=p.ids) for p in prompts], params)

    written = thinking = 0
    with open(shard, "w") as f:
        for prompt, result in zip(prompts, results):
            completion = result.outputs[0]
            record = _record(prompt, completion.token_ids, completion.finish_reason, family)
            if record is not None:
                f.write(json.dumps(record) + "\n")
                written += 1
                thinking += prompt.thinking
    print(
        f"rank {args.rank}: {len(prompts)} prompts in range, {written} records written "
        f"({thinking} thinking)"
    )


if __name__ == "__main__":
    main()
