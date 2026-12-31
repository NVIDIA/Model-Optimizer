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

"""CPU tests for SoloSpec's corpus and its per-draw training sequences."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _test_utils.torch.transformers_models import get_tiny_tokenizer
from datasets import Dataset

from modelopt.torch.speculative.solospec.data import SoloSpecDataset, load_solospec_records

SEED, WINDOWS, MIN_REMAINING, REACH, CAP = 7, 8, 2, 24, 96
# Renders the generation prompt as a prefix of the rendered conversation.
CHAT_TEMPLATE = (
    "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
)
USER = {"role": "user", "content": "Hi"}


def _jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


@pytest.fixture
def corpus(tmp_path):
    """Two shards of pre-tokenized records: completions of 0 and 1 tokens are too short for a
    window, some exceed CAP, and record 2 has no prompt."""
    rng = np.random.default_rng(0)
    records = []
    for rid in range(60):
        length = rid % 10 if rid % 10 < 2 else int(rng.integers(2, 201))
        records.append(
            {
                "prompt_ids": rng.integers(4, 64, int(rng.integers(1, 20))).tolist(),
                "completion_ids": rng.integers(4, 64, length).tolist(),
            }
        )
    records[2]["prompt_ids"] = []
    _jsonl(tmp_path / "shard_0.jsonl", records[:30])
    _jsonl(tmp_path / "shard_1.jsonl", records[30:])
    return SimpleNamespace(dir=tmp_path, records=records)


def _dataset(records, **changes):
    settings = {"windows": WINDOWS, "min_remaining": MIN_REMAINING, "reach": REACH, "seed": SEED}
    return SoloSpecDataset(records, **{**settings, "max_completion_tokens": CAP, **changes})


def test_chat_records_complete_their_generation_prompt(tmp_path):
    """The prompt is the generation prompt the response followed; the response is the completion."""
    chats = [
        # The earlier exchange is part of the prompt.
        [
            {"role": "system", "content": "Be brief."},
            USER,
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Bye"},
            {"role": "assistant", "content": "See you."},
        ],
        # No response to train on.
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Unanswered"}],
    ]
    _jsonl(tmp_path / "chats.jsonl", [{"messages": chat} for chat in chats])
    tokenizer = get_tiny_tokenizer()
    records = load_solospec_records(str(tmp_path / "chats.jsonl"), tokenizer, CHAT_TEMPLATE)
    loaded = records.to_dict()
    rendered = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in chats[0][:-1])
    assert tokenizer.decode(loaded["prompt_ids"][0]) == rendered + "<assistant>"
    assert tokenizer.decode(loaded["completion_ids"][0]) == "See you."
    assert loaded["prompt_ids"][1] == loaded["completion_ids"][1] == []


def test_records_the_loader_cannot_reproduce_are_refused(tmp_path):
    """A response split by a reasoning or tool parser, or chats mixed with pre-tokenized records,
    would train on other text. Records past sample_size are never tokenized."""
    answered = {"messages": [USER, {"role": "assistant", "content": "A"}]}
    split = {
        "role": "assistant",
        "content": "A",
        "reasoning_content": "R",
        "reasoning": "R",
        "tool_calls": [{"id": "1"}],
    }
    _jsonl(tmp_path / "split.jsonl", [answered, answered, {"messages": [USER, split]}])
    tokenizer = get_tiny_tokenizer()
    assert len(load_solospec_records(str(tmp_path / "split.jsonl"), tokenizer, sample_size=2)) == 2
    with pytest.raises(ValueError, match="reasoning_content, reasoning, tool_calls"):
        load_solospec_records(str(tmp_path / "split.jsonl"), tokenizer)
    _jsonl(tmp_path / "mixed.jsonl", [{"prompt_ids": [20], "completion_ids": [21]}, answered])
    with pytest.raises(ValueError, match="either pre-tokenized or chats"):
        load_solospec_records(str(tmp_path / "mixed.jsonl"))


def test_anchor_positions_count_the_capped_completion(corpus):
    records = load_solospec_records(str(corpus.dir))
    lengths = np.array([len(r["completion_ids"]) for r in corpus.records])
    capped = np.maximum(np.minimum(lengths, CAP) - MIN_REMAINING + 1, 0)
    whole = np.maximum(lengths - MIN_REMAINING + 1, 0)
    # Record 2 has no prompt, and an anchor needs a token before it.
    capped[2] = whole[2] = 0
    assert np.array_equal(_dataset(records).anchor_positions, capped)
    assert np.array_equal(_dataset(records, max_completion_tokens=None).anchor_positions, whole)


def test_corpus_fingerprint_checks_lengths_and_samples_both_ends():
    rows = [{"prompt_ids": [20], "completion_ids": [21, 22]} for _ in range(1025)]
    original = _dataset(Dataset.from_list(rows)).identity()

    for index, tokens, detected in (
        (0, [21, 23], True),
        (-1, [21, 23], True),
        (512, [21, 23], False),
        (512, [21, 22, 23], True),
    ):
        edited = rows.copy()
        edited[index] = {**rows[index], "completion_ids": tokens}
        identity = _dataset(Dataset.from_list(edited)).identity()
        assert (identity != original) == detected


def test_items_hold_the_windows_of_their_draw(corpus):
    """Distinct anchors in the capped completion; the sequence ends at the last window's reach."""
    dataset = _dataset(load_solospec_records(str(corpus.dir)))
    for index, record in enumerate(corpus.records):
        positions = int(dataset.anchor_positions[index])
        if not positions:
            with pytest.raises(ValueError, match="no anchor position"):
                dataset[index, 0]
            continue
        start = len(record["prompt_ids"])
        ids = record["prompt_ids"] + record["completion_ids"][:CAP]
        for draw in (0, 1, 10**9):
            item = dataset[index, draw]
            anchors = item["anchors"].tolist()
            assert anchors == sorted(set(anchors))
            assert len(anchors) == min(WINDOWS, positions)
            # Every window has its pending token and at least one target in the capped completion.
            assert start <= anchors[0] and anchors[-1] + MIN_REMAINING <= len(ids)
            assert item["input_ids"].tolist() == ids[: anchors[-1] + REACH]
            assert item["input_ids"].dtype == item["anchors"].dtype == torch.long


def test_a_draw_fixes_its_anchors_uniformly(corpus):
    """A draw's anchors depend only on the seed and the draw; every position is equally likely."""
    records = load_solospec_records(str(corpus.dir))
    dataset = _dataset(records)
    index = int(np.argmax(dataset.anchor_positions))
    positions = int(dataset.anchor_positions[index])
    start = len(corpus.records[index]["prompt_ids"])
    anchors = [dataset[index, draw]["anchors"].numpy() for draw in range(4000)]
    counts = np.bincount(np.concatenate(anchors) - start, minlength=positions)
    p = WINDOWS / positions
    assert np.abs(counts - len(anchors) * p).max() < 5 * np.sqrt(len(anchors) * p * (1 - p))
    # Another dataset with the same seed, read in another order, picks the same; another seed not.
    again = _dataset(records)
    assert all(np.array_equal(again[index, d]["anchors"], anchors[d]) for d in reversed(range(20)))
    assert not np.array_equal(_dataset(records, seed=SEED + 1)[index, 0]["anchors"], anchors[0])
