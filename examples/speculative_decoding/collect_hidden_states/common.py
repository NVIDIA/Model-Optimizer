# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Shared helpers for ``compute_hidden_states_*`` dump scripts.

Groups two concerns used by both the HF and vLLM dump entry points:

- Aux-layer selection via the ``--aux-layers`` flag (``"eagle"`` / ``"dflash"``
  / explicit comma-separated list). Returned values are **0-based transformer
  layer IDs**; callers indexing into HuggingFace's ``outputs.hidden_states``
  tuple must add ``+1`` because ``hidden_states[0]`` is the embedding output.
- Answer-only-loss support: registering ``--answer-only-loss`` /
  ``--chat-template`` flags, loading a chat template file, verifying the
  template contains ``{% generation %}`` tags, and computing per-conversation
  ``loss_mask`` from the tokenizer's ``assistant_masks``.
- Writing sparse-policy shards, shared by the HF and vLLM policy dumps.
"""

import argparse
import gzip
import json
import os
import sys
from pathlib import Path
from typing import IO

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

_DFLASH_DEFAULT_NUM_DRAFT_LAYERS = 5


def add_aux_layers_args(parser: argparse.ArgumentParser) -> None:
    """Register the ``--aux-layers`` flag on ``parser``."""
    parser.add_argument(
        "--aux-layers",
        type=str,
        default="eagle",
        help=(
            "Aux layer indices to capture. One of: "
            "'eagle' (EAGLE-3 default from modelopt), "
            f"'dflash' ({_DFLASH_DEFAULT_NUM_DRAFT_LAYERS}-layer DFlash default from modelopt), "
            "or a comma-separated list like '2,5,8' to override. Default: eagle."
        ),
    )


def resolve_aux_layers(args: argparse.Namespace, num_hidden_layers: int) -> list[int]:
    """Resolve ``args.aux_layers`` to a sorted, de-duped list of 0-based layer IDs."""
    value = args.aux_layers.strip().lower()
    if value == "eagle":
        from modelopt.torch.speculative.plugins.hf_eagle import default_eagle_aux_layer_ids

        return default_eagle_aux_layer_ids(num_hidden_layers)
    if value == "dflash":
        from modelopt.torch.speculative.plugins.modeling_dflash import build_target_layer_ids

        return sorted(
            set(build_target_layer_ids(num_hidden_layers, _DFLASH_DEFAULT_NUM_DRAFT_LAYERS))
        )
    try:
        indices = [int(tok) for tok in args.aux_layers.split(",") if tok.strip()]
    except ValueError as e:
        raise ValueError(
            f"--aux-layers must be 'eagle', 'dflash', or a comma-separated int list, "
            f"got: {args.aux_layers!r}"
        ) from e
    if not indices:
        raise ValueError(f"--aux-layers int list is empty: {args.aux_layers!r}")
    for i in indices:
        if not 0 <= i < num_hidden_layers:
            raise ValueError(f"--aux-layers index {i} out of range [0, {num_hidden_layers})")
    return sorted(set(indices))


def add_no_aux_hidden_states_args(parser: argparse.ArgumentParser) -> None:
    """Register the ``--no-aux-hidden-states`` flag on ``parser``."""
    parser.add_argument(
        "--no-aux-hidden-states",
        action="store_true",
        help=(
            "Skip dumping aux_hidden_states. External (standalone) draft training never "
            "reads them, and they dominate the dump: one plane per selected layer against "
            "a single plane for the base hidden state."
        ),
    )


def add_answer_only_loss_args(parser: argparse.ArgumentParser) -> None:
    """Register ``--answer-only-loss`` and ``--chat-template`` flags on ``parser``."""
    parser.add_argument(
        "--answer-only-loss",
        action="store_true",
        help=(
            # argparse %-interpolates help strings, so the Jinja tags escape their %.
            "If set, compute an assistant-token mask via the tokenizer's "
            "{%% generation %%} tags and save it as 'loss_mask' in each .pt file. "
            "Downstream offline training uses this to apply loss only on "
            "assistant-produced tokens."
        ),
    )
    parser.add_argument(
        "--chat-template",
        type=Path,
        default=None,
        help=(
            "Path to a Jinja chat template file that overrides tokenizer.chat_template. "
            "Required with --answer-only-loss if the model's default template lacks "
            "{%% generation %%} / {%% endgeneration %%} tags."
        ),
    )


REMOVE_THINK_CHAT_TEMPLATE = (
    "{% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}"
)


def load_conversations(input_data: Path, dp_rank: int = 0, dp_world_size: int = 1):
    """Conversations from a ``.jsonl`` file or a directory of them, sharded for ``dp_rank``."""
    input_data = Path(input_data)
    if input_data.is_file() and input_data.suffix == ".jsonl":
        data_files = str(input_data)
    elif input_data.is_dir():
        data_files = {"train": f"{input_data}/*.jsonl"}
    else:
        raise ValueError(f"input_data must be a .jsonl file or directory, got: {input_data}")
    dataset = load_dataset("json", data_files=data_files, split="train")
    print(f"Loaded {len(dataset)} conversations from {input_data}")
    if dp_world_size > 1:
        dataset = dataset.shard(num_shards=dp_world_size, index=dp_rank)
    return dataset


def load_tokenizer(args: argparse.Namespace):
    """The base tokenizer, with the same chat-template handling in every dumper."""
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    override_template = load_chat_template(args.chat_template)
    if override_template is not None:
        tokenizer.chat_template = override_template
    if tokenizer.chat_template is not None:
        tokenizer.chat_template = tokenizer.chat_template.replace(REMOVE_THINK_CHAT_TEMPLATE, "")
    if args.answer_only_loss:
        verify_generation_tags(tokenizer.chat_template)
    return tokenizer


def load_chat_template(path: Path | None) -> str | None:
    """Read a Jinja chat template from ``path``, or return ``None`` if not provided."""
    if path is None:
        return None
    with open(path) as f:
        return f.read()


def verify_generation_tags(chat_template: str | None) -> None:
    """Raise if ``chat_template`` lacks ``{% generation %}`` / ``{% endgeneration %}`` tags.

    These tags are required for ``apply_chat_template(..., return_assistant_tokens_mask=True)``
    to return the assistant-token mask needed for answer-only-loss training.
    """
    if chat_template and "generation" in chat_template and "endgeneration" in chat_template:
        return
    raise ValueError(
        "--answer-only-loss requires {% generation %} / {% endgeneration %} tags in the "
        "chat template, but the current template does not have them.\n\n"
        "To fix, pass --chat-template pointing to a template with generation tags:\n"
        "  1. Copy the model's chat_template from tokenizer_config.json\n"
        "  2. Wrap assistant content with {% generation %} / {% endgeneration %}\n"
        "See https://huggingface.co/docs/transformers/en/chat_templating"
        "#train-on-completions-only for details."
    )


def tokenize_with_loss_mask(
    tokenizer,
    conversations: list,
    answer_only_loss: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize one conversation and derive its loss mask from the same call.

    Uses a single ``apply_chat_template`` invocation so ``input_ids`` and
    ``loss_mask`` are guaranteed to come from the same tokenization — this
    eliminates the risk of argument drift between two separate calls.

    Returns:
        input_ids: ``LongTensor`` of shape ``(1, seq_len)``.
        loss_mask: ``LongTensor`` of shape ``(seq_len,)``. All-ones when
            ``answer_only_loss=False``; the assistant-token mask from the
            tokenizer when ``answer_only_loss=True`` (requires ``{% generation %}``
            tags in the chat template — verify beforehand).
    """
    out = tokenizer.apply_chat_template(
        conversations,
        return_tensors="pt",
        return_dict=True,
        return_assistant_tokens_mask=answer_only_loss,
        add_generation_prompt=False,
    )
    input_ids = out["input_ids"]
    seq_len = input_ids.shape[-1]
    if answer_only_loss:
        mask = out["assistant_masks"]
        if not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, dtype=torch.long)
        loss_mask = mask.squeeze(0).to(torch.long)
        if loss_mask.shape[0] != seq_len:
            raise RuntimeError(
                f"assistant_masks length {loss_mask.shape[0]} does not match "
                f"input_ids length {seq_len}"
            )
    else:
        loss_mask = torch.ones(seq_len, dtype=torch.long)
    return input_ids, loss_mask


class PolicyShardWriter:
    """Write sparse-policy records to ``policy-RRR-NNNNN.jsonl.gz`` shards in ``output_dir``.

    Use as a context manager. Each shard is written to a ``.tmp`` file and renamed when
    full, and the last one only on a clean exit, so the trainer's glob never sees a
    partial shard.
    """

    def __init__(self, output_dir: Path, dp_rank: int, shard_size: int):
        self.output_dir, self.dp_rank, self.shard_size = Path(output_dir), dp_rank, shard_size
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # A second, shorter export overwrites only the shard names it reaches, so the extra
        # shards from the first run stay visible to the trainer's glob and it reads records
        # from both. Refuse rather than silently mix two dumps.
        existing = self._published()
        if existing:
            raise FileExistsError(
                f"{self.output_dir} already holds {len(existing)} shard(s) for DP rank "
                f"{dp_rank}, starting with {existing[0].name}. Remove them or pass a "
                "fresh --output-dir; a shorter run here would leave the earlier dump's "
                "extra shards behind and training would read both."
            )
        self.shard_idx = self.written_in_shard = self.num_conversations = 0
        self.file: IO[str]
        self.tmp: Path | None = None

    def _published(self):
        return sorted(self.output_dir.glob(f"policy-{self.dp_rank:03d}-*.jsonl.gz"))

    def _open(self):
        tmp = self.output_dir / f"policy-{self.dp_rank:03d}-{self.shard_idx:05d}.jsonl.gz.tmp"
        # Exclusive create: the existing-shard check is a point-in-time test, so two
        # exports for the same rank can both pass it and then write the same file.
        # "xt" makes the second one fail here instead of interleaving records.
        try:
            self.file = gzip.open(tmp, "xt")
        except FileExistsError:
            raise FileExistsError(
                f"{tmp} already exists: another export is writing DP rank "
                f"{self.dp_rank} into {self.output_dir}, or a previous one was killed. "
                "Remove the .tmp files or use a fresh --output-dir."
            ) from None
        # Only once the file is ours: __exit__ deletes self.tmp after a failure, and a
        # failed rotation must not delete the other export's file.
        self.tmp = tmp

    def _publish(self):
        assert self.tmp is not None
        final = self.tmp.with_suffix("")
        # A hard link fails if the target exists, where os.replace would silently
        # overwrite a shard another export for this rank published after our check.
        try:
            os.link(self.tmp, final)
        except FileExistsError:
            self.tmp.unlink()
            raise FileExistsError(
                f"{final} was published by another export for DP rank {self.dp_rank} "
                f"while this one ran. Use a fresh --output-dir."
            ) from None
        self.tmp.unlink()

    def __enter__(self):
        self._open()
        return self

    def write(self, records: list[dict]) -> None:
        """Write the records of one conversation; they always land in the same shard."""
        for record in records:
            self.file.write(json.dumps(record) + "\n")
        self.written_in_shard += len(records)
        self.num_conversations += 1
        if self.written_in_shard >= self.shard_size:
            self.file.close()
            assert self.tmp is not None  # set by _open, which raises if it fails
            self._publish()
            self.tmp = None  # published: the path may now belong to another writer
            self.shard_idx += 1
            self.written_in_shard = 0
            self._open()

    def __exit__(self, exc_type, exc, tb):
        self.file.close()
        # Publish the last shard only on a clean pass. Renaming it after a failure
        # hands the trainer a truncated export that looks complete.
        # self.tmp is None when the next shard failed to open: nothing of ours to touch.
        if self.tmp is not None:
            if self.written_in_shard and exc_type is None:
                self._publish()
            else:
                self.tmp.unlink(missing_ok=True)
        if exc_type is not None:
            print(
                f"Export failed after {self.num_conversations} conversations. "
                f"The {self.shard_idx} shard(s) it completed remain in {self.output_dir} "
                "and are a partial dump; remove them before training or re-exporting.",
                file=sys.stderr,
            )
