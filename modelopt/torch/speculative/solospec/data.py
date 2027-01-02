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

"""SoloSpec training data: a JSONL corpus of the verifier's own completions.

A record is either pre-tokenized, ``{"prompt_ids": [...], "completion_ids": [...]}``, or a chat in
OpenAI format as for DFlash, ``{"messages": [...]}`` (``"conversations"`` works too), whose last
message is the assistant response the verifier generated greedily. The trainer draws records in
proportion to their anchor positions with
:class:`~modelopt.torch.utils.plugins.transformers_dataset.LengthWeightedRandomSampler`, so every
anchor position is equally likely to start a window (except in records with fewer than
``solospec_windows_per_seq``), and each draw picks its anchors from its id.
"""

import glob
import hashlib
import os
from functools import cached_property

import numpy as np
import pyarrow.compute as pc
import torch
from datasets import Dataset, Features, Sequence, Value, load_dataset
from torch.nn.utils.rnn import pad_sequence

__all__ = ["SoloSpecDataset", "collate_solospec", "load_solospec_records"]

_TOKEN_FEATURES = Features(
    {"prompt_ids": Sequence(Value("int32")), "completion_ids": Sequence(Value("int32"))}
)
# Parts of a response that its content does not hold, though the model generated them.
_UNRENDERED = ("reasoning_content", "reasoning", "tool_calls")
_CORPUS_SAMPLE_RECORDS = 256


def _chat_parts(messages, index: int) -> tuple[list, str] | None:
    """A chat's prompt messages and response, or None if it has nothing to train on."""
    if not isinstance(messages, list) or not all(
        isinstance(m, dict) and isinstance(m.get("role"), str) for m in messages
    ):
        raise ValueError(f"Record {index} is not a chat of OpenAI messages with a role each.")
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        return None
    response = messages[-1]
    unrendered = [key for key in _UNRENDERED if response.get(key)]
    if unrendered or not isinstance(response.get("content"), str):
        raise ValueError(
            f"Record {index}'s response is not text the model generated after the prompt "
            f"({', '.join(unrendered) or 'no string content'}): generate without a reasoning or "
            "tool parser, or write pre-tokenized records."
        )
    return messages[:-1], response["content"]


def _tokenize_chats(batch: dict, indices: list[int], tokenizer, chat_template) -> dict:
    keys = [key for key in ("messages", "conversations") if key in batch]
    parts = [
        _chat_parts(next((batch[k][row] for k in keys if batch[k][row] is not None), None), index)
        for row, index in enumerate(indices)
    ]
    trained = [p for p in parts if p is not None]
    # The prompt as the verifier read it when it generated the response.
    prompts = [
        tokenizer.apply_chat_template(
            prompt, chat_template=chat_template, add_generation_prompt=True, tokenize=False
        )
        for prompt, _ in trained
    ]

    def encode(texts):
        return tokenizer(texts, add_special_tokens=False)["input_ids"] if texts else []

    prompt_ids = iter(encode(prompts))
    completion_ids = iter(encode([response for _, response in trained]))
    return {
        "prompt_ids": [next(prompt_ids) if p is not None else [] for p in parts],
        "completion_ids": [next(completion_ids) if p is not None else [] for p in parts],
    }


def _list_lengths(records: Dataset, column: str) -> np.ndarray:
    # Through the Arrow format, which honors a select(), without building Python lists.
    lists = records.with_format("arrow")[column]
    return pc.list_value_length(lists).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)


def load_solospec_records(
    data_path: str, tokenizer=None, chat_template: str | None = None, sample_size: int = -1
) -> Dataset:
    """Load the corpus at ``data_path``, a JSONL file, a glob or a directory of them, as token ids.

    Only a directory's ``*.jsonl`` files are read. Returns the columns ``prompt_ids`` and
    ``completion_ids`` of the first ``sample_size`` records (all if -1). A chat's prompt is its
    messages before the last, rendered by ``tokenizer``'s chat template or ``chat_template``
    (template text) with the generation prompt; its completion is the last message's content.
    Re-tokenized text can differ from the tokens the verifier generated, which pre-tokenized
    records avoid.
    """
    data_files = data_path
    if os.path.isdir(data_path):
        # Not data_dir, which would also parse the directory's other files.
        data_files = sorted(glob.glob(os.path.join(data_path, "*.jsonl")))
        if not data_files:
            raise FileNotFoundError(f"No .jsonl file in {data_path}.")
    records = load_dataset("json", data_files=data_files, split="train")
    if sample_size > 0:
        records = records.select(range(min(sample_size, len(records))))
    columns = ["prompt_ids", "completion_ids"]
    if set(columns) <= set(records.column_names):
        missing = sum(
            int(pc.sum(pc.is_null(records.with_format("arrow")[c])).as_py()) for c in columns
        )
        if missing:
            raise ValueError(
                f"{data_path} has {missing} null prompt_ids or completion_ids: a corpus is either "
                "pre-tokenized or chats, not both."
            )
        if chat_template is not None:
            raise ValueError(
                "data.chat_template renders chat records, but this corpus is pre-tokenized."
            )
        return records.select_columns(columns)
    if not {"messages", "conversations"} & set(records.column_names):
        raise ValueError(
            f"{data_path} has neither prompt_ids and completion_ids nor messages: columns "
            f"{records.column_names}."
        )
    if tokenizer is None:
        raise ValueError("Chat records need a tokenizer to become prompt and completion ids.")
    return records.map(
        _tokenize_chats,
        batched=True,
        with_indices=True,
        fn_kwargs={"tokenizer": tokenizer, "chat_template": chat_template},
        remove_columns=records.column_names,
        features=_TOKEN_FEATURES,
        desc="Tokenizing SoloSpec chat records",
    )


class SoloSpecDataset(torch.utils.data.Dataset):
    """Training sequences: item ``(index, draw)`` is record ``index`` with the anchors of ``draw``.

    A record's completion, cut to ``max_completion_tokens``, offers ``len - min_remaining + 1``
    anchor positions, as an anchor needs its pending token and at least one target; a record
    without a prompt offers none. They are the sampler's weights. A draw picks up to ``windows`` of
    them uniformly with its own generator, and its sequence ends after the last row its windows can
    read, ``reach`` rows from the last anchor.
    """

    def __init__(
        self,
        records: Dataset,
        *,
        windows: int,
        min_remaining: int,
        reach: int,
        seed: int,
        max_completion_tokens: int | None = None,
    ) -> None:
        """``records`` has the columns of :func:`load_solospec_records`."""
        self.records = records
        self.windows, self.min_remaining, self.reach = windows, min_remaining, reach
        self.seed, self.max_completion_tokens = seed, max_completion_tokens
        lengths = _list_lengths(records, "completion_ids")
        if max_completion_tokens is not None:
            lengths = np.minimum(lengths, max_completion_tokens)
        positions = np.maximum(lengths - min_remaining + 1, 0)
        # An anchor is a position after the first, which the clean pass reads before it.
        self.anchor_positions = np.where(_list_lengths(records, "prompt_ids") > 0, positions, 0)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, key: tuple[int, int]) -> dict[str, torch.Tensor]:
        index, draw = key
        positions = int(self.anchor_positions[index])
        if positions <= 0:
            raise ValueError(f"Record {index} has no anchor position, so it cannot be trained on.")
        record = self.records[int(index)]
        prompt = record["prompt_ids"]
        ids = prompt + record["completion_ids"][: self.max_completion_tokens]
        # The spawn key keeps these generators apart from the sampler's, seeded by (seed, epoch).
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, draw], spawn_key=(1,)))
        offsets = np.sort(rng.choice(positions, size=min(self.windows, positions), replace=False))
        anchors = len(prompt) + offsets
        end = min(len(ids), int(anchors[-1]) + self.reach)
        return {"input_ids": torch.tensor(ids[:end]), "anchors": torch.as_tensor(anchors)}

    @cached_property
    def _sampled_tokens_sha256(self) -> str:
        """Fingerprint every record's lengths and the tokens from the ends of the corpus."""
        digest = hashlib.sha256()
        records = self.records.with_format("arrow")
        size = _CORPUS_SAMPLE_RECORDS
        samples = (records[:size], records[max(size, len(self) - size) :])
        for column in ("prompt_ids", "completion_ids"):
            digest.update(_list_lengths(self.records, column).astype("<i8", copy=False))
            for sample in samples:
                ids = pc.list_flatten(sample[column]).to_numpy(zero_copy_only=False)
                digest.update(ids.astype("<i8", copy=False))
        return digest.hexdigest()

    def identity(self) -> dict:
        """The sampled corpus fingerprint and draw settings for checkpoint resume."""
        return {
            "records": len(self),
            "seed": self.seed,
            "windows": self.windows,
            "min_remaining": self.min_remaining,
            "reach": self.reach,
            "max_completion_tokens": self.max_completion_tokens,
            "sampled_tokens_sha256": self._sampled_tokens_sha256,
        }


def collate_solospec(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Right-pad :class:`SoloSpecDataset` items into one micro-batch, with each sequence's length.

    The token padding (0) lies past every sequence, where no window reads; anchor padding is -1.
    """
    return {
        "input_ids": pad_sequence([item["input_ids"] for item in items], batch_first=True),
        "anchors": pad_sequence(
            [item["anchors"] for item in items], batch_first=True, padding_value=-1
        ),
        "lengths": torch.tensor([len(item["input_ids"]) for item in items]),
    }
