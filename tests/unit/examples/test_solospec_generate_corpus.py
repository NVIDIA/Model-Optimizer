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

"""CPU tests of ``examples/speculative_decoding/solospec_tools/generate_corpus.py`` without vLLM."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("transformers")
import transformers
from _test_utils.torch.speculative.solospec import load_solospec_tool
from _test_utils.torch.transformers_models import get_tiny_tokenizer

generate_corpus = load_solospec_tool("generate_corpus")


def _write_chats(path, contents):
    with open(path, "w") as f:
        for i, content in enumerate(contents):
            messages = [{"role": "user", "content": content}]
            if i % 2:  # as the authors' prompt pools end
                messages.append({"role": "assistant", "content": ""})
            f.write(json.dumps({"messages": messages, "source_id": str(i)}) + "\n")
        f.write("\n")  # a blank last line, as some JSONL writers leave


@pytest.mark.parametrize("model_type", sorted(generate_corpus._FAMILIES))
def test_stop_rule_and_mask_filter_per_family(model_type):
    stop_tokens, _, mask_token = generate_corpus._FAMILIES[model_type]
    tokenizer = get_tiny_tokenizer()
    # A tokenizer with an unk token, as Gemma-4's and NemotronH's have, maps a missing token to it.
    tokenizer.add_special_tokens({"unk_token": "<unk>"})
    with pytest.raises(ValueError, match="lacks the tokens"):
        generate_corpus._family(tokenizer, model_type)
    tokenizer.add_special_tokens({"additional_special_tokens": [*stop_tokens, mask_token]})
    family = generate_corpus._family(tokenizer, model_type)
    assert family.stop_ids == set(tokenizer.convert_tokens_to_ids(list(stop_tokens)))
    assert family.mask_id == tokenizer.convert_tokens_to_ids(mask_token)

    prompt = generate_corpus._Prompt(list(range(10)), True, "chat")
    text = [20 + i % 50 for i in range(128)]  # the shortest completion the collections kept
    assert generate_corpus._record(prompt, text, "length", family) == {
        "prompt_ids": prompt.ids,
        "completion_ids": text,
        "source_id": "chat",
        "thinking": True,
        "finish_reason": "length",
    }
    for stop in family.stop_ids:
        record = generate_corpus._record(prompt, [*text, stop], "stop", family)
        assert record["completion_ids"] == ([*text, stop] if model_type == "gemma4" else text)
        # One token fewer is too short, unless the family keeps the stop token as a target.
        record = generate_corpus._record(prompt, [*text[1:], stop], "stop", family)
        assert (record is not None) == (model_type == "gemma4")
    with_mask = [*text[:5], family.mask_id, *text[6:]]
    assert generate_corpus._record(prompt, with_mask, "length", family) is None
    prompt_with_mask = prompt._replace(ids=[*prompt.ids, family.mask_id])
    assert generate_corpus._record(prompt_with_mask, text, "length", family) is None


def test_a_chat_without_source_id_takes_its_line_number(tmp_path):
    """A string in every record: datasets fails on a column that starts with only nulls."""
    chat = {"messages": [{"role": "user", "content": "question number 0"}]}
    chats = tmp_path / "chats.jsonl"
    chats.write_text(f"{json.dumps(chat)}\n{json.dumps({**chat, 'source_id': 'pool-1'})}\n")
    prompts = generate_corpus._prompts(chats, 0, 1, get_tiny_tokenizer(), 0.0, 4096)
    assert [p.source_id for p in prompts] == ["0", "pool-1"]


def test_main_decodes_greedily_and_writes_its_share(tmp_path, monkeypatch):
    """main() with a stand-in for vLLM: the engine's settings, the prompts it takes, the records."""
    model = tmp_path / "model"
    tokenizer = get_tiny_tokenizer()
    stop_tokens, _, mask_token = generate_corpus._FAMILIES["qwen3"]
    tokenizer.add_special_tokens({"additional_special_tokens": [*stop_tokens, mask_token]})
    tokenizer.save_pretrained(model)
    transformers.Qwen3Config().save_pretrained(model)
    family = generate_corpus._family(tokenizer, "qwen3")
    chats = tmp_path / "chats.jsonl"
    _write_chats(chats, [f"question number {i}" for i in range(6)])
    text = [20 + i % 50 for i in range(128)]
    # Ended by a stop token, cut at the length cap, too short.
    outputs = [([*text, min(family.stop_ids)], "stop"), (text, "length"), (text[:10], "stop")]
    vllm = MagicMock(SamplingParams=dict, TokensPrompt=dict)
    vllm.LLM.return_value.generate.return_value = [
        SimpleNamespace(outputs=[SimpleNamespace(token_ids=ids, finish_reason=reason)])
        for ids, reason in outputs
    ]
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    args = ["--model", str(model), "--prompts", str(chats), "--output_dir", str(tmp_path / "out")]
    generate_corpus.main([*args, "--rank", "1", "--world_size", "2", "--max_new_tokens", "256"])

    vllm.LLM.assert_called_once_with(model=str(model), dtype="bfloat16", max_model_len=4352)
    prompts, params = vllm.LLM.return_value.generate.call_args.args
    assert params == {
        "temperature": 0.0,
        "max_tokens": 256,
        "stop_token_ids": sorted(family.stop_ids),
        "skip_special_tokens": False,
        "detokenize": False,
    }
    share = generate_corpus._prompts(chats, 1, 2, tokenizer, 0.0, 4096)
    assert prompts == [{"prompt_token_ids": p.ids} for p in share]
    lines = (tmp_path / "out" / "shard_00001.jsonl").read_text().splitlines()
    want = [generate_corpus._record(p, text, r, family) for p, r in zip(share, ["stop", "length"])]
    assert [json.loads(line) for line in lines] == want


def test_prompts_render_each_chats_thinking_draw_under_any_sharding(tmp_path):
    """A chat's thinking draw depends on its messages only; its prompt renders with that draw."""
    chats = tmp_path / "chats.jsonl"
    _write_chats(chats, [f"question number {i}" for i in range(8)])
    tokenizer = get_tiny_tokenizer()
    # The tiny tokenizer's own template ignores both options.
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}A:{% if not enable_thinking %} no thinking{% endif %}{% endif %}"
    )
    shares = [generate_corpus._prompts(chats, rank, 3, tokenizer, 0.5, 4096) for rank in range(3)]
    prompts = [p for share in shares for p in share]
    # Each chat in one share; another hash, or drawing with the trailing turn, redraws.
    assert sorted((int(p.source_id), p.thinking) for p in prompts) == list(
        enumerate([False, True, True, False, True, False, True, True])
    )
    for p in prompts:
        messages = [{"role": "user", "content": f"question number {p.source_id}"}]
        renders = {
            thinking: tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, enable_thinking=thinking
            )["input_ids"]
            for thinking in (False, True)
        }
        assert renders[False] != renders[True] and p.ids == renders[p.thinking]


def test_prompt_length_caps(tmp_path):
    chats = tmp_path / "chats.jsonl"
    _write_chats(chats, ["a", "ab", "a short question"])  # "a" renders below the minimum

    def kept(max_prompt_tokens):
        return generate_corpus._prompts(chats, 0, 1, get_tiny_tokenizer(), 0.0, max_prompt_tokens)

    shortest, longest = kept(4096)
    assert len(shortest.ids) == generate_corpus._MIN_PROMPT_TOKENS
    assert kept(len(longest.ids)) == [shortest, longest]
    assert kept(len(longest.ids) - 1) == [shortest]
