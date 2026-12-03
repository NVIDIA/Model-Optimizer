# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Utility functions for getting samples and forward loop function for different datasets."""

import copy
import functools
import hashlib
import itertools
import json
import os
import queue
import random
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from .distributed import all_reduce, broadcast_from, recorded_distribution_plan
from .logging import print_rank_0, warn_rank_0
from .perf import clear_cuda_cache

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

ReasoningContentMode = Literal["strip", "inline", "native"]
REASONING_CONTENT_MODES: frozenset[ReasoningContentMode] = frozenset(("strip", "inline", "native"))


def _join_messages_content(sample: dict) -> str:
    return "\n".join(turn["content"] for turn in sample["messages"])


def _fix_tool_call_arguments(args: Any) -> dict:
    """Ensure tool_call.arguments is a dict for Jinja2 ``|items`` compatibility."""
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            return parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, TypeError):
            return {}
    return {}


def prepare_messages_for_chat_template(
    messages: list[dict],
    *,
    reasoning_content: ReasoningContentMode = "strip",
    normalize_tool_calls: bool = True,
) -> list[dict]:
    """Prepare OpenAI-style messages before ``apply_chat_template``.

    Args:
        messages: Conversation turns.
        reasoning_content: How to handle ``reasoning_content`` on assistant turns:
            ``"strip"`` (default) removes the field, ``"inline"`` prepends a
            ``<think>…</think>`` block to ``content``, and
            ``"native"`` leaves the field intact for the tokenizer chat template.
        normalize_tool_calls: Parse JSON-string ``tool_calls`` arguments to dicts
            so Nemotron v3 chat templates can iterate them with Jinja2 ``|items``.
    """
    if reasoning_content not in REASONING_CONTENT_MODES:
        raise ValueError(
            f"reasoning_content must be one of {sorted(REASONING_CONTENT_MODES)!r}, "
            f"got {reasoning_content!r}."
        )
    if reasoning_content == "native" and not normalize_tool_calls:
        return messages

    processed: list[dict] = []
    for msg in messages:
        if not isinstance(msg, dict):
            processed.append(msg)
            continue
        has_tool_calls = "tool_calls" in msg and isinstance(msg.get("tool_calls"), list)
        needs_copy = (reasoning_content != "native" and "reasoning_content" in msg) or (
            normalize_tool_calls and has_tool_calls
        )
        if not needs_copy:
            processed.append(msg)
            continue
        msg = dict(msg)
        if reasoning_content != "native":
            rc = msg.pop("reasoning_content", None)
            if reasoning_content == "inline" and rc:
                msg["content"] = f"<think>\n{rc}\n</think>\n{msg.get('content', '')}"
        if normalize_tool_calls and has_tool_calls:
            fixed_tool_calls = []
            for tc in msg["tool_calls"]:
                if not isinstance(tc, dict):
                    fixed_tool_calls.append(tc)
                    continue
                tc = dict(tc)
                if "arguments" in tc and not isinstance(tc["arguments"], dict):
                    tc["arguments"] = _fix_tool_call_arguments(tc["arguments"])
                if isinstance(tc.get("function"), dict):
                    fn = dict(tc["function"])
                    if "arguments" in fn and not isinstance(fn["arguments"], dict):
                        fn["arguments"] = _fix_tool_call_arguments(fn["arguments"])
                    tc["function"] = fn
                fixed_tool_calls.append(tc)
            msg["tool_calls"] = fixed_tool_calls
        processed.append(msg)
    return processed


def _apply_chat_template_to_messages(
    tokenizer: "PreTrainedTokenizerBase",
    messages: list[dict],
    *,
    tools: Any | None = None,
) -> str:
    kwargs: dict[str, Any] = {}
    if tools is not None:
        kwargs["tools"] = tools
    prepared = prepare_messages_for_chat_template(
        messages, reasoning_content="native", normalize_tool_calls=True
    )
    return tokenizer.apply_chat_template(prepared, tokenize=False, **kwargs)


# Use dict to store the config for each dataset.
# If we want to export more options to user like target languages, we need more standardized approach like dataclass.
SUPPORTED_DATASET_CONFIG: dict[str, Any] = {
    "open_code_reasoning": {
        "config": {"path": "nvidia/OpenCodeReasoning", "name": "split_0", "split": ["split_0"]},
        "preprocess": lambda sample: "\n".join([sample["input"], sample["output"]]),
    },
    "open_math_reasoning": {
        "config": {
            "path": "nvidia/OpenMathReasoning",
            "split": ["cot", "tir", "genselect"],
        },
        "preprocess": lambda sample: "\n".join([sample["problem"], sample["generated_solution"]]),
    },
    "llama-nemotron-post-training-dataset": {
        "config": {
            "path": "nvidia/Llama-Nemotron-Post-Training-Dataset",
            "name": "SFT",
            "split": ["code", "math", "science", "chat", "safety"],
        },
        "preprocess": lambda sample: (
            "\n".join(turn["content"] for turn in sample["input"]) + "\n" + sample["output"]
        ),
    },
    "nemotron-post-training-dataset-v2": {
        "config": {
            "path": "nvidia/Nemotron-Post-Training-Dataset-v2",
            "split": ["stem", "chat", "math", "code"],
        },
        "preprocess": _join_messages_content,
        "chat_key": "messages",
    },
    "nemotron-post-training-dataset-v1": {
        "config": {
            "path": "nvidia/Nemotron-Post-Training-Dataset-v1",
            "split": ["stem", "chat", "math", "code", "tool_calling"],
        },
        "preprocess": _join_messages_content,
        "chat_key": "messages",
    },
    "nemotron-sft-instruction-following-chat-v2": {
        # Skips ``reasoning_on`` split: heterogeneous messages schema fails streaming cast.
        "config": {
            "path": "nvidia/Nemotron-SFT-Instruction-Following-Chat-v2",
            "split": ["reasoning_off"],
        },
        "preprocess": _join_messages_content,
        "chat_key": "messages",
    },
    "nemotron-science-v1": {
        "config": {
            "path": "nvidia/Nemotron-Science-v1",
            "split": ["MCQ", "RQA"],
        },
        "preprocess": _join_messages_content,
        "chat_key": "messages",
    },
    "nemotron-competitive-programming-v1": {
        # Skips ``infinibyte_part0[0|1]``: heterogeneous schema fails streaming cast.
        "config": {
            "path": "nvidia/Nemotron-Competitive-Programming-v1",
            "split": [
                "competitive_coding_cpp_part00",
                "competitive_coding_cpp_part01",
                "competitive_coding_python_part00",
                "competitive_coding_python_part01",
            ],
        },
        "preprocess": _join_messages_content,
        "chat_key": "messages",
    },
    "nemotron-sft-agentic-v2": {
        # Only ``search`` streams cleanly: ``interactive_agent`` has a heterogeneous
        # tools schema (string vs list) that breaks pyarrow JSON inference, and
        # ``tool_calling`` contains at least one malformed JSON row in a later shard.
        "config": {
            "path": "nvidia/Nemotron-SFT-Agentic-v2",
            "split": ["search"],
        },
        # ``datasets>=4`` strictly casts each JSONL chunk to the repo's declared
        # ``dataset_info`` features, which don't match the raw rows (extra ``uuid`` /
        # ``used_in`` columns, different ``metadata`` / ``tools`` structs) -> ``CastError``.
        # Reading the raw files through the generic ``json`` builder infers the schema
        # from the actual data and sidesteps the cast.  ``{split}`` is substituted per split.
        "data_files": "data/{split}*.jsonl",
        "preprocess": _join_messages_content,
        "chat_key": "messages",
    },
    "nemotron-math-v2": {
        "config": {
            "path": "nvidia/Nemotron-Math-v2",
            "split": ["high_part00", "high_part01", "high_part02", "medium", "low"],
        },
        "preprocess": _join_messages_content,
        "chat_key": "messages",
    },
    "nemotron-sft-swe-v2": {
        # Skips ``openhands_swe`` split: heterogeneous schema fails streaming cast.
        "config": {
            "path": "nvidia/Nemotron-SFT-SWE-v2",
            "split": ["agentless"],
        },
        "preprocess": _join_messages_content,
        "chat_key": "messages",
    },
    "nemotron-sft-multilingual-v1": {
        "config": {
            "path": "nvidia/Nemotron-SFT-Multilingual-v1",
            "split": [
                "code_de",
                "code_es",
                "code_fr",
                "code_it",
                "code_ja",
                "code_zh",
                "math_de",
                "math_es",
                "math_fr",
                "math_it",
                "math_ja",
                "math_zh",
                "stem_de",
                "stem_es",
                "stem_fr",
                "stem_it",
                "stem_ja",
                "stem_zh",
            ],
        },
        "preprocess": _join_messages_content,
        "chat_key": "messages",
    },
    "magpie": {
        "config": {
            "path": "Magpie-Align/Magpie-Pro-MT-300K-v0.1",
            "split": ["train"],
        },
        "preprocess": lambda sample: "\n".join(turn["value"] for turn in sample["conversations"]),
        "chat_key": "conversations",
    },
    "cnn_dailymail": {
        "config": {"path": "abisee/cnn_dailymail", "name": "3.0.0", "split": ["train"]},
        "preprocess": lambda sample: sample["article"],
    },
    "pile": {
        "config": {"path": "monology/pile-uncopyrighted", "name": "v1.0", "split": ["train"]},
        "preprocess": lambda sample: sample["text"],
    },
    "pg19": {
        "config": {"path": "pg19", "name": "v1.0", "split": ["train"]},
        "preprocess": lambda sample: sample["text"],
    },
    "wikipedia": {
        "config": {"path": "wikipedia", "name": "20220301.en", "split": ["train"]},
        "preprocess": lambda sample: sample["text"],
    },
    "c4": {
        "config": {"path": "c4", "name": "en", "split": ["train"]},
        "preprocess": lambda sample: sample["text"],
    },
    "wikitext": {
        "config": {"path": "Salesforce/wikitext", "name": "wikitext-103-v1", "split": ["train"]},
        "preprocess": lambda sample: sample["text"],
    },
}

# Named groups of registered datasets, expanded in ``get_dataset_dataloader``.
# Useful when callers want a single ``--dataset`` token that fans out to several
# entries; per-dataset ``num_samples`` is split evenly across the members.
DATASET_COMBOS: dict[str, list[str]] = {
    "cnn_nemotron_v2_mix": ["cnn_dailymail", "nemotron-post-training-dataset-v2"],
    "nemotron-post-training-v3": [
        "nemotron-sft-instruction-following-chat-v2",
        "nemotron-science-v1",
        "nemotron-competitive-programming-v1",
        "nemotron-sft-agentic-v2",
        "nemotron-math-v2",
        "nemotron-sft-swe-v2",
        "nemotron-sft-multilingual-v1",
    ],
}


def _validate_dataset_combos() -> None:
    """Validate DATASET_COMBOS at import time: fail loud on typos / collisions."""
    overlap = set(DATASET_COMBOS) & set(SUPPORTED_DATASET_CONFIG)
    if overlap:
        raise ValueError(
            f"DATASET_COMBOS keys collide with SUPPORTED_DATASET_CONFIG: {sorted(overlap)}"
        )
    for combo_name, members in DATASET_COMBOS.items():
        if not members:
            raise ValueError(f"DATASET_COMBOS['{combo_name}'] must contain at least one dataset.")
        unknown = [m for m in members if m not in SUPPORTED_DATASET_CONFIG]
        if unknown:
            raise ValueError(
                f"DATASET_COMBOS['{combo_name}'] references unknown datasets: {unknown}"
            )


_validate_dataset_combos()

__all__ = [
    "REASONING_CONTENT_MODES",
    "ReasoningContentMode",
    "create_forward_loop",
    "download_hf_dataset_as_jsonl",
    "get_dataset_dataloader",
    "get_dataset_samples",
    "get_jsonl_text_samples",
    "get_max_batch_size",
    "get_supported_datasets",
    "prepare_messages_for_chat_template",
    "shared_sample_reader",
]


def get_jsonl_text_samples(jsonl_path: str, num_samples: int, key: str = "text") -> list[str]:
    """Load up to ``num_samples`` entries from a JSONL file using the ``text`` field.

    Each non-empty line must be a JSON object containing a ``text`` field.
    """
    if num_samples <= 0:
        return []

    samples: list[str] = []

    with open(jsonl_path, encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            if len(samples) >= num_samples:
                break
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Invalid JSON in JSONL file {jsonl_path} at line {line_idx}: {e}"
                ) from e

            if not isinstance(obj, dict):
                raise ValueError(
                    f"Expected a JSON object in JSONL file {jsonl_path} at line {line_idx}, "
                    f"got {type(obj)}."
                )

            if key not in obj:
                raise ValueError(
                    f"Missing required field '{key}' in JSONL file {jsonl_path} at line {line_idx}."
                )

            samples.append(str(obj[key]))

    return samples


def _normalize_splits(split: str | list[str]) -> list[str]:
    """Ensure split is always a list."""
    return [split] if isinstance(split, str) else list(split)


# Items _stall_guarded reads ahead of its consumer.
_STALL_GUARD_READ_AHEAD = 256


def _stall_guarded(open_stream: Callable[[], Iterable[Any]], stall_timeout: float) -> Iterator[Any]:
    """Yield ``open_stream()``'s items; raise ``TimeoutError`` after ``stall_timeout`` s without one.

    The stream is read in a daemon thread, not timed by a signal: a signal reaches only the main
    thread, and not while it is blocked in a network read in C. A stalled read is abandoned, as
    nothing can interrupt it.
    """
    items: queue.Queue = queue.Queue(maxsize=_STALL_GUARD_READ_AHEAD)
    stop = threading.Event()
    end = object()

    def put(entry) -> bool:
        """Hand ``entry`` to the consumer, waiting for room; False once the consumer stopped."""
        while not stop.is_set():
            try:
                items.put(entry, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def read():
        try:
            for item in open_stream():
                if not put((item, None)):
                    return
            put((end, None))
        except BaseException as e:  # the consumer raises it, in its own thread
            put((end, e))

    threading.Thread(target=read, name="modelopt-dataset-read", daemon=True).start()
    try:
        while True:
            try:
                item, error = items.get(timeout=stall_timeout)
            except queue.Empty:
                raise TimeoutError(
                    f"The dataset yielded no sample for {stall_timeout:g} s; its stream is stalled."
                ) from None
            if item is end:
                if error is not None:
                    raise error
                return
            yield item
    finally:
        stop.set()


def _auto_preprocess_sample(
    sample: dict, dataset_name: str, tokenizer: "PreTrainedTokenizerBase | None" = None
) -> str:
    """Auto-detect dataset format and preprocess a single sample based on column conventions.

    Column detection order (first match wins):
        1. ``messages`` / ``conversations`` -> ``tokenizer.apply_chat_template`` (with ``tools`` if present)
        2. ``prompt`` (+ optional ``completion`` / ``response`` / ``output``) -> concatenate
        3. ``text`` -> use as-is
        4. ``input`` (+ optional ``output``) -> concatenate

    Raises:
        ValueError: If the tokenizer is missing/incompatible for chat-format datasets,
            or if no recognized column is found.
    """

    def _has_non_null_value(key: str) -> bool:
        return sample.get(key) is not None

    chat_key = next((k for k in ("messages", "conversations") if _has_non_null_value(k)), None)
    if chat_key is not None:
        if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
            raise ValueError(
                f"Dataset '{dataset_name}' has a '{chat_key}' column but no tokenizer with "
                "apply_chat_template was provided."
            )
        return _apply_chat_template_to_messages(
            tokenizer, sample[chat_key], tools=sample.get("tools")
        )

    if _has_non_null_value("prompt"):
        parts = [sample["prompt"]]
        parts.extend(
            sample[k] for k in ("completion", "response", "output") if _has_non_null_value(k)
        )
        return "\n".join(parts)

    if _has_non_null_value("text"):
        return sample["text"]

    if _has_non_null_value("input"):
        parts = [sample["input"]]
        if _has_non_null_value("output"):
            parts.append(sample["output"])
        return "\n".join(parts)

    raise ValueError(
        f"Cannot auto-detect format for dataset '{dataset_name}'. "
        f"Found columns: {list(sample.keys())}. "
        "Expected one of: 'messages', 'conversations', 'prompt', 'text', or 'input'."
    )


def get_dataset_samples(
    dataset_name: str,
    num_samples: int,
    *,
    apply_chat_template: bool = False,
    tokenizer: "PreTrainedTokenizerBase | None" = None,
    split: str | list[str] | None = None,
    stall_timeout: float | None = None,
) -> list[str]:
    """Load a portion of a dataset with the dataset name and a given size.

    Supports both registered datasets (in ``SUPPORTED_DATASET_CONFIG``) and arbitrary
    HuggingFace datasets.  Unregistered datasets are auto-detected by column names:
    ``messages``/``conversations`` (chat), ``prompt``, ``text``, or ``input``.

    Args:
        dataset_name: Name or HuggingFace path of the dataset to load, a local directory path,
            or a path to a ``.jsonl`` file.  For local directory paths, the
            predefined config from ``SUPPORTED_DATASET_CONFIG`` is matched if the base folder name
            matches a registered key (e.g. ``/hf-local/abisee/cnn_dailymail`` matches ``cnn_dailymail`` key).
            For ``.jsonl`` paths, the file is first loaded via HuggingFace's ``json``
            builder and routed through the same auto-preprocess path as unregistered HF
            datasets so chat / prompt / text columns are handled consistently with live
            HF datasets.  If that path fails on JSON parsing or PyArrow schema
            unification, it falls back to a line-by-line reader that extracts the
            legacy ``text`` field for backward compatibility.  The fallback is also
            used when the optional ``datasets`` package isn't installed, preserving
            legacy plain-``.jsonl`` workflows in base installations.  Local JSONL
            files only expose the ``train`` split; passing any other ``split`` raises.
        num_samples: Number of samples to load from the dataset.
        apply_chat_template: Whether to apply the chat template to the samples
            (if supported by the dataset).  For unregistered datasets with a
            ``messages`` column, chat template is always applied regardless of
            this flag.
        tokenizer: Tokenizer to use for applying the chat template to the samples.
            No tokenization is done and plain text is still returned.
        split: Override the split(s) to load.  Accepts a single split name or a list.
            If ``None``, uses the splits defined in ``SUPPORTED_DATASET_CONFIG`` for
            registered datasets, or ``["train"]`` for unregistered datasets.
        stall_timeout: If set, raise ``TimeoutError`` when the dataset yields no sample for this
            many seconds, e.g. a stream stuck in a network read. A slow stream that keeps yielding
            is not cut. The stuck read cannot be interrupted, so it is left to a daemon thread.

    Returns:
        Samples: The list of samples.
    """
    if dataset_name in DATASET_COMBOS:
        raise ValueError(
            f"'{dataset_name}' is a DATASET_COMBOS entry, not a single dataset. "
            "Use ``get_dataset_dataloader`` to expand combos, or pass one of "
            f"its members: {DATASET_COMBOS[dataset_name]}"
        )
    if num_samples < 0:
        raise ValueError(f"``num_samples`` must be non-negative, got {num_samples}.")

    # Local JSONL: load via HF's ``json`` builder and route through the same
    # auto-preprocess path as unregistered HF datasets so chat / prompt / text
    # columns are handled consistently with a downloaded HF dataset.  Never
    # matches ``SUPPORTED_DATASET_CONFIG``.
    is_jsonl = dataset_name.endswith(".jsonl") and os.path.isfile(dataset_name)
    requested_splits = _normalize_splits(split) if split is not None else None
    if requested_splits is not None and not requested_splits:
        raise ValueError("``split`` must contain at least one split name.")

    # HF's file-based builders only expose ``train`` for the ``data_files`` form
    # we use, so any other split is a caller error.  Surface it up front rather
    # than letting ``load_dataset`` fail and silently dropping into the
    # text-field fallback (which would ignore the requested split).
    if is_jsonl and requested_splits is not None:
        invalid = [s for s in requested_splits if s != "train"]
        if invalid:
            raise ValueError(
                f"Local JSONL files only expose the 'train' split, got {invalid}. "
                "Either omit ``split`` or pass ``split='train'``."
            )

    # Lazy ``datasets`` import: legacy ``.jsonl`` workflows historically didn't
    # require the optional ``datasets`` extra, so keep them working with just
    # the stdlib reader when the package isn't installed.
    try:
        from datasets import load_dataset
    except ImportError:
        if is_jsonl:
            return get_jsonl_text_samples(dataset_name, num_samples, key="text")
        raise

    local_dataset_path = None
    if os.path.exists(dataset_name):  # Local path
        local_dataset_path = dataset_name
        if not is_jsonl:
            # Directory paths may match a registered key via their basename
            # (e.g. /hf-local/abisee/cnn_dailymail -> cnn_dailymail).
            dataset_name = os.path.basename(os.path.normpath(local_dataset_path))

    is_registered = not is_jsonl and dataset_name in SUPPORTED_DATASET_CONFIG

    # Optional per-dataset ``data_files`` template (e.g. ``"data/{split}*.jsonl"``).  When
    # set, the split is loaded from the repo's raw files via the generic ``json`` builder
    # instead of the declared ``dataset_info`` schema, sidestepping ``datasets>=4`` casts.
    # Only applies to remote registered datasets (not local-path overrides).
    data_files_tmpl: str | None = None

    if is_registered:
        dataset_config = SUPPORTED_DATASET_CONFIG[dataset_name]
        config = dataset_config["config"].copy()
        if local_dataset_path:
            config["path"] = local_dataset_path
        else:
            data_files_tmpl = dataset_config.get("data_files")
        splits = requested_splits if requested_splits is not None else config.pop("split", [None])
        if split is not None:
            config.pop("split", None)

        if apply_chat_template:
            if "chat_key" not in dataset_config:
                warn_rank_0(
                    f"Dataset {dataset_name} does not support chat template."
                    " Chat template will not be applied."
                )
            elif tokenizer is None:
                raise ValueError("Tokenizer is required when applying chat template.")

        def _preprocess(sample: dict) -> str:
            if apply_chat_template and "chat_key" in dataset_config:
                return _apply_chat_template_to_messages(
                    tokenizer, sample[dataset_config["chat_key"]], tools=sample.get("tools")
                )
            return dataset_config["preprocess"](sample)

    else:
        print_rank_0(
            f"Dataset '{dataset_name}' is not in SUPPORTED_DATASET_CONFIG. "
            "Auto-detecting format from column names."
        )
        if is_jsonl:
            config = {"path": "json", "data_files": local_dataset_path}
        else:
            config = {"path": local_dataset_path or dataset_name}
        # HF's file-based builders (incl. ``json``) label a string/list ``data_files``
        # as the ``train`` split unconditionally — the filename on disk is ignored.
        # Named splits require a dict ``data_files={"train": ..., "test": ...}``,
        # which we don't expose here.
        splits = requested_splits if requested_splits is not None else ["train"]

        def _preprocess(sample: dict) -> str:
            return _auto_preprocess_sample(sample, dataset_name, tokenizer)

    if not splits:
        raise ValueError("``split`` must contain at least one split name.")

    # Narrow the legacy fallback to JSON-parsing / Arrow schema failures.  Any
    # other error (split-not-found, IO, OOM, ...) should surface to the caller
    # rather than be hidden by the text-field reader.  Imported lazily because
    # the exact module paths vary across versions; an empty tuple is a valid
    # ``except`` target that catches nothing if neither is importable.
    fallback_types: tuple[type[BaseException], ...] = ()
    try:
        from datasets.exceptions import DatasetGenerationError

        fallback_types += (DatasetGenerationError,)
    except ImportError:
        pass
    try:
        from pyarrow.lib import ArrowInvalid

        fallback_types += (ArrowInvalid,)
    except ImportError:
        pass

    # load_dataset does not support a list of splits while streaming, so load each separately.
    print_rank_0(f"Loading dataset with {config=} and {splits=} {data_files_tmpl=}")

    def _load_split(s: str | None):
        if data_files_tmpl:
            # Raw files via the ``json`` builder: schema is inferred from data, and the
            # file-based builder labels everything as the ``train`` split.
            return load_dataset(
                config["path"],
                data_files=data_files_tmpl.format(split=s),
                split="train",
                streaming=True,
            )
        return load_dataset(streaming=True, **config, split=s)

    try:
        num_per_split = [num_samples // len(splits)] * len(splits)
        num_per_split[-1] += num_samples - sum(num_per_split)

        samples: list[str] = []
        for split_name, n in zip(splits, num_per_split):
            # Skip zero-quota splits: starting a streamed split fetches its first record batch.
            if n == 0:
                continue
            stream = (
                _load_split(split_name)
                if stall_timeout is None
                else _stall_guarded(functools.partial(_load_split, split_name), stall_timeout)
            )
            # Exactly n: asking for one more would wait on a stream that may end or stall there.
            for sample in itertools.islice(stream, n):
                text = _preprocess(sample)
                if text:
                    samples.append(text)

        return samples
    except fallback_types as e:
        # Backward-compat fallback: legacy callers passed JSONL files whose only usable
        # field is ``text``.  If the HF ``json`` builder fails on schema inference or
        # JSON parsing, fall back to a line-by-line reader that pulls ``text`` directly.
        if not is_jsonl:
            raise
        assert local_dataset_path is not None  # is_jsonl implies the path exists
        try:
            fallback_samples = get_jsonl_text_samples(local_dataset_path, num_samples, key="text")
        except Exception:
            # Fallback can't help either — surface the original HF error.
            raise e from None
        safe_name = Path(local_dataset_path).name
        warn_rank_0(
            f"Failed to load JSONL file '{safe_name}' via the HF 'json' builder "
            f"({type(e).__name__}); fell back to legacy text-field reader."
        )
        return fallback_samples


# Most characters of text one broadcast of shared_sample_reader carries: under NCCL every rank stages
# the bytes on its GPU, beside the model.
_SHARED_SAMPLES_CHARS = 1 << 26


def shared_sample_reader(
    cache_dir: str | os.PathLike | None = None, stall_timeout: float | None = None
) -> Callable[..., list[str]]:
    """A ``sample_reader`` for :func:`get_dataset_dataloader` that reads each source on rank 0 alone.

    Every rank gets rank 0's samples through
    :func:`~modelopt.torch.utils.distributed.broadcast_from`, so a distributed run reads its
    calibration data once instead of once per rank, and every rank tokenizes the same text. If rank
    0's read fails, every rank raises. The reader is collective: every rank must build its loader
    with it, at the same point. In a single process it reads as :func:`get_dataset_samples` does.

    Args:
        cache_dir: A directory where rank 0 keeps the samples of a registered dataset (a
            ``SUPPORTED_DATASET_CONFIG`` entry read without a chat template), keyed by the dataset,
            its config, the number of samples and the split. A later read loads them from there
            instead of the source, so the samples stay the same even if the source changes. Other
            sources are always read: a local file is cheap to read, and other datasets may be
            rendered with the tokenizer's chat template. A cache that cannot be read or written is
            skipped with a warning. ``None`` keeps no cache.
        stall_timeout: Seconds rank 0 waits for a source's next sample before the read fails (see
            :func:`get_dataset_samples`). ``None`` waits indefinitely.
    """

    def read(dataset_name: str, num_samples: int, **kwargs) -> list[str]:
        samples: list[str] = []  # rank 0's read, which the other ranks receive part by part

        def read_on_rank_0() -> list[tuple[int, int]]:
            samples.extend(
                _read_cached_samples(dataset_name, num_samples, cache_dir, stall_timeout, kwargs)
            )
            return _parts(samples)

        def part(start: int, end: int) -> list[str]:
            return samples[start:end]

        label = f"calibration samples of {dataset_name!r}"
        parts = broadcast_from(label, read_on_rank_0)
        received: list[str] = []
        for index, (start, end) in enumerate(parts, 1):
            received += broadcast_from(
                f"{label}, part {index} of {len(parts)}", functools.partial(part, start, end)
            )
        return received

    return read


def _parts(samples: list[str]) -> list[tuple[int, int]]:
    """``(start, end)`` runs of ``samples`` of at most ``_SHARED_SAMPLES_CHARS`` characters each.

    A longer sample is a run of its own.
    """
    bounds: list[tuple[int, int]] = []
    start = chars = 0
    for index, sample in enumerate(samples):
        if chars and chars + len(sample) > _SHARED_SAMPLES_CHARS:
            bounds.append((start, index))
            start, chars = index, 0
        chars += len(sample)
    if start < len(samples):
        bounds.append((start, len(samples)))
    return bounds


def _read_cached_samples(
    dataset_name: str,
    num_samples: int,
    cache_dir: str | os.PathLike | None,
    stall_timeout: float | None,
    kwargs: dict[str, Any],
) -> list[str]:
    """:func:`get_dataset_samples`, through ``cache_dir`` for a registered dataset's plain text."""
    path = None
    if (
        cache_dir is not None
        and dataset_name in SUPPORTED_DATASET_CONFIG
        and not kwargs.get("apply_chat_template")
    ):
        entry = SUPPORTED_DATASET_CONFIG[dataset_name]
        # Where the samples come from, not how they are preprocessed: a function has no stable key.
        key = json.dumps(
            [dataset_name, entry["config"], entry.get("data_files"), kwargs.get("split")],
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(key.encode()).hexdigest()[:16]
        path = Path(cache_dir) / f"{dataset_name}-{num_samples}-{digest}.jsonl"
        if path.is_file():
            try:
                with open(path, encoding="utf-8") as f:
                    samples = [
                        json.loads(line)["text"] for line in itertools.islice(f, num_samples)
                    ]
                if not all(isinstance(sample, str) for sample in samples):
                    raise TypeError("a cached sample is not a string")
            except (OSError, ValueError, KeyError, TypeError) as e:
                warn_rank_0(
                    f"Reading the cached samples {path} failed ({e!r}); reading the source."
                )
            else:
                print_rank_0(f"Read {len(samples)} samples of {dataset_name} from {path}")
                return samples
    start = time.time()
    samples = get_dataset_samples(dataset_name, num_samples, stall_timeout=stall_timeout, **kwargs)
    print_rank_0(f"Read {len(samples)} samples of {dataset_name} in {time.time() - start:.1f} s")
    if path is not None:
        try:
            _write_jsonl(path, samples)
        except OSError as e:
            warn_rank_0(f"Caching the samples at {path} failed ({e}); the run goes on without it.")
    return samples


def _write_jsonl(path: Path, samples: list[str]) -> None:
    """Write ``samples`` to ``path`` as ``{"text": ...}`` lines, replacing it at once when done."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with open(fd, "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"text": sample}) + "\n" for sample in samples)
        # A reader, in this run or another one sharing the directory, never sees a partial file.
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


class _CustomDataset(torch.utils.data.Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __getitem__(self, idx):
        item = {
            key: val[idx] if torch.is_tensor(val[idx]) else torch.tensor(val[idx])
            for key, val in self.encodings.items()
        }
        return item

    def __len__(self):
        return len(next(iter(self.encodings.values())))


def _pack_documents_into_rows(
    samples: list[str], tokenizer: "PreTrainedTokenizerBase", seq_length: int, num_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Global-stream document packing (Megatron-LM pretraining style).

    Concatenate all raw samples into one EOS-separated token stream, then slice
    the stream into uniform-length rows. Rows can (and usually do) start mid-doc —
    this matches the distribution Megatron's blended-dataset pretraining uses with
    ``.bin``/``.idx`` files, so the trained model has seen this pattern extensively.

    Returns ``(input_ids, attention_mask)`` tensors of shape ``(num_rows, seq_length)``.
    Non-final rows are fully real tokens (mask=1 throughout). The final partial row
    (when the stream runs out before reaching ``num_rows``) has mask=1 over the real
    tail and mask=0 over trailing pad.
    """
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    has_eos_sep = eos_id is not None
    token_stream: list[int] = []
    for s in samples:
        token_stream.extend(tokenizer.encode(s, add_special_tokens=False))
        if has_eos_sep:
            token_stream.append(eos_id)
        if len(token_stream) >= num_rows * seq_length:
            break

    n_full = min(num_rows, len(token_stream) // seq_length)
    rows_ids: list[list[int]] = [
        token_stream[i * seq_length : (i + 1) * seq_length] for i in range(n_full)
    ]
    rows_masks: list[list[int]] = [[1] * seq_length for _ in range(n_full)]
    # Trailing partial row (if any remain in the num_rows budget).
    if n_full < num_rows and len(token_stream) > n_full * seq_length:
        tail = token_stream[n_full * seq_length :]
        real_len = len(tail)
        tail.extend([pad_id] * (seq_length - real_len))
        rows_ids.append(tail)
        rows_masks.append([1] * real_len + [0] * (seq_length - real_len))

    return (
        torch.tensor(rows_ids, dtype=torch.long),
        torch.tensor(rows_masks, dtype=torch.long),
    )


def get_dataloader_from_dataset(
    dataset,
    batch_size: int = 1,
    distributed: bool = False,
    sampler_kwargs: dict | None = None,
    shuffle: bool = False,
) -> DataLoader:
    """Wrap a pre-tokenized torch Dataset in a DataLoader, with optional DistributedSampler."""
    if distributed:
        # Default the sampler's shuffle to this function's ``shuffle`` (DistributedSampler otherwise
        # defaults to True); an explicit ``sampler_kwargs["shuffle"]`` still wins.
        sampler = DistributedSampler(dataset, **{"shuffle": shuffle, **(sampler_kwargs or {})})
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def get_dataset_dataloader(
    dataset_name: str | list[str] = "cnn_dailymail",
    tokenizer: "PreTrainedTokenizerBase | None" = None,
    batch_size: int = 1,
    num_samples: int | list[int] = 512,
    max_sample_length: int = 512,
    device: torch.device | str | None = None,
    include_labels: bool = False,
    apply_chat_template: bool = False,
    pack: bool = False,
    distributed: bool = False,
    sampler_kwargs: dict | None = None,
    sample_reader: Callable[..., list[str]] | None = None,
) -> DataLoader:
    """Get a dataloader with the dataset name and tokenizer of the target model.

    Args:
        dataset_name: Name of the dataset to load, a path to a ``.jsonl`` file, or a list
            mixing the two. Each entry is loaded via :func:`get_dataset_samples` and the
            resulting samples are concatenated before tokenization. ``num_samples`` may be
            an ``int`` (applied to a single source) or a list aligned with ``dataset_name``.
        tokenizer: Instance of HuggingFace tokenizer.
        batch_size: Batch size of the returned dataloader.
        num_samples: Number of samples from the dataset (interpreted as number of *output
            rows* in both ``pack=False`` and ``pack=True`` modes — in packed mode the
            loader oversamples raw text 16x to ensure enough docs to fill all rows).
        max_sample_length: Maximum length of a sample (or per-row length under ``pack=True``).
        device: Target device for the returned dataloader.
        include_labels: Whether to include labels in the dataloader (ignored when
            ``pack=True``).
        apply_chat_template: Whether to apply the chat template to the samples
            (if supported by the dataset).
        pack: If True, use global-stream document packing (Megatron-LM pretraining
            style): all raw samples are concatenated into one EOS-separated token
            stream and sliced into uniform-length rows. Rows can (and usually do)
            start mid-document — this matches the distribution Megatron's blended
            ``.bin``/``.idx`` pretraining uses, so the trained model has seen this
            pattern extensively. Non-final rows are fully real tokens (no pad); only
            the trailing partial row (when the stream runs out before reaching
            ``num_samples`` rows) is padded. Default ``False`` for backwards-compatibility
            with the prior one-doc-per-row tokenize-and-pad behavior; calibration
            callers should pass ``True``.
        distributed: If True, shard the dataset across ranks with a ``DistributedSampler``
            (e.g. for data-parallel calibration). ``sampler_kwargs`` supplies ``num_replicas``
            and ``rank``.
        sampler_kwargs: Keyword args for the ``DistributedSampler`` when ``distributed=True``.
        sample_reader: Reads one source's raw text samples, called as :func:`get_dataset_samples`
            (the default) is, once per source after combos expand, in order. For a distributed run,
            :func:`shared_sample_reader` reads each source on one rank for all of them.

    Returns:
        An instance of dataloader.
    """
    assert tokenizer is not None, "Please provide a tokenizer."
    # Tokenizer encoding may modify the tokenizer in place, so we need to clone it.
    tokenizer = copy.deepcopy(tokenizer)

    if tokenizer.padding_side != "left":
        warn_rank_0(
            "Tokenizer with the right padding_side may impact calibration accuracy. Recommend set to left"
        )

    if isinstance(num_samples, int):
        num_samples = [num_samples]

    if isinstance(dataset_name, str):
        dataset_name = [dataset_name]

    assert len(dataset_name) == len(num_samples), (
        "dataset_name and num_samples must be the same length"
    )

    # Reject inputs that include both a combo and one of its member datasets
    # (e.g. ``["cnn_dailymail", "cnn_nemotron_v2_mix"]``), since the combo would sample the
    # plain entry a second time with a smaller per-member quota.
    plain_inputs = {n for n in dataset_name if n not in DATASET_COMBOS}
    for ds_name in dataset_name:
        if ds_name in DATASET_COMBOS:
            overlap = plain_inputs & set(DATASET_COMBOS[ds_name])
            if overlap:
                raise ValueError(
                    f"--dataset includes both combo '{ds_name}' and its "
                    f"member(s) {sorted(overlap)}; remove one to avoid "
                    "double-sampling."
                )

    expanded_names: list[str] = []
    expanded_num_samples: list[int] = []
    for ds_name, n in zip(dataset_name, num_samples):
        if ds_name in DATASET_COMBOS:
            members = DATASET_COMBOS[ds_name]
            base, remainder = divmod(n, len(members))
            for i, member in enumerate(members):
                expanded_names.append(member)
                expanded_num_samples.append(base + (1 if i < remainder else 0))
        else:
            expanded_names.append(ds_name)
            expanded_num_samples.append(n)
    dataset_name, num_samples = expanded_names, expanded_num_samples

    # Sample count semantics:
    # - pack=False: gather exactly `num_sample` raw docs per source, one per output row.
    # - pack=True:  oversample 16x per source to ensure enough raw docs to fill all rows,
    #               since each row greedily packs multiple docs.
    sample_multiplier = 16 if pack else 1
    read_samples = sample_reader or get_dataset_samples
    all_samples = []
    for ds_name, num_sample in zip(dataset_name, num_samples):
        samples = read_samples(
            ds_name,
            num_sample * sample_multiplier,
            apply_chat_template=apply_chat_template,
            tokenizer=tokenizer,
        )
        all_samples.extend(samples)

    # Multi-source pack=True without shuffling would consume all of oversampled source 1's docs
    # before any of oversampled source 2 are reached
    if pack and len(dataset_name) > 1:
        random.Random(0).shuffle(all_samples)

    if pack:
        total_rows = sum(num_samples)
        input_ids, attention_mask = _pack_documents_into_rows(
            all_samples, tokenizer, max_sample_length, total_rows
        )
        if input_ids.shape[0] < total_rows:
            warn_rank_0(
                f"pack=True produced {input_ids.shape[0]} rows out of {total_rows} requested — "
                f"raw text exhausted before filling all rows ({sample_multiplier}x oversample of "
                "num_samples was insufficient). Shorten `max_sample_length` or supply longer, "
                "more token-dense samples; increasing `num_samples` only helps if the source can "
                "provide additional useful content."
            )
        if device:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
        tokenized_dataset = _CustomDataset(
            {"input_ids": input_ids, "attention_mask": attention_mask}
        )
        return get_dataloader_from_dataset(
            tokenized_dataset,
            batch_size=batch_size,
            distributed=distributed,
            sampler_kwargs=sampler_kwargs,
        )

    batch_encoded = tokenizer(
        all_samples,
        return_tensors="pt",
        padding=True,
        # Left padding creates fully masked causal rows, which can yield NaNs in cuDNN backward.
        padding_side="right" if include_labels else None,
        truncation=True,
        max_length=max_sample_length,
    )
    if device:
        batch_encoded = batch_encoded.to(device)

    if include_labels:
        # Labels are needed when backward is called in the model.
        # The labels should be a shifted version of the input_ids.
        # However, we should not shift the input_ids here since the labels are shifted by
        # Huggingface models during loss calculation as shown here -
        # https://github.com/huggingface/transformers/blob/7f79a97399bb52aad8460e1da2f36577d5dccfed/src/transformers/models/llama/modeling_llama.py#L1093-L1095
        batch_encoded["labels"] = torch.where(
            batch_encoded["attention_mask"] > 0.5, batch_encoded["input_ids"], -100
        )
        tokenized_dataset = _CustomDataset(batch_encoded)
    else:
        # Always include attention_mask so the model correctly ignores padding tokens
        # during calibration. Without it, HF models create a full causal mask and
        # padding tokens participate in attention, skewing calibration statistics.
        tokenized_dataset = _CustomDataset(
            {
                "input_ids": batch_encoded["input_ids"],
                "attention_mask": batch_encoded["attention_mask"],
            }
        )

    return get_dataloader_from_dataset(
        tokenized_dataset,
        batch_size=batch_size,
        distributed=distributed,
        sampler_kwargs=sampler_kwargs,
    )


def get_supported_datasets() -> list[str]:
    """Retrieves a list of datasets supported.

    Returns:
        A list of strings, where each string is the name of a supported dataset.

    Example usage:

        .. code-block:: python

            from modelopt.torch.utils import get_supported_datasets

            print_rank_0("Supported datasets:", get_supported_datasets())
    """
    return list(SUPPORTED_DATASET_CONFIG.keys()) + list(DATASET_COMBOS.keys())


_NESTED_USE_CACHE_CONFIG_ATTRS = ("text_config",)


def _iter_use_cache_configs(model: torch.nn.Module) -> Iterator[Any]:
    """Yield the top-level config and Step3.7-style nested text config."""
    seen: set[int] = set()
    config = getattr(model, "config", None)
    if config is None:
        return

    for candidate in (
        config,
        *(getattr(config, attr, None) for attr in _NESTED_USE_CACHE_CONFIG_ATTRS),
    ):
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        yield candidate


@contextmanager
def _disable_use_cache(
    model: torch.nn.Module, *, for_layerwise_capture: bool = False
) -> Iterator[None]:
    """Set model config ``use_cache`` flags to ``False`` for the duration of the block.

    KV caching is unwanted during calibration / memory-probe forward passes:
    it wastes memory, and for hybrid Mamba/attention models (e.g., NemotronH)
    the cache state is mutated in-place and breaks correctness. Step-3.5-Flash
    and Step3.7 read ``use_cache`` directly even when their configs omit it.
    Dataset loops and batch-size probes provide this temporary flag on custom
    configs too. Layerwise capture may see unrelated decoder metadata, so it
    creates a missing flag only on those Step configs.
    """
    missing = object()

    def restore(config, prev):
        if getattr(config, "use_cache", missing) is prev:
            return
        if prev is missing:
            delattr(config, "use_cache")
        else:
            config.use_cache = prev

    with ExitStack() as stack:
        for config in _iter_use_cache_configs(model):
            prev = getattr(config, "use_cache", missing)
            if (
                for_layerwise_capture
                and prev is missing
                and getattr(config, "model_type", None) not in ("step3p5", "step3p7")
            ):
                continue
            # An assignment validator may store the new value before raising.
            stack.callback(restore, config, prev)
            if prev is not False:
                config.use_cache = False
        yield


def get_max_batch_size(
    model: torch.nn.Module,
    max_sample_length: int = 512,
    sample_memory_usage_ratio: float = 1.0,
    sample_input_single_batch: torch.Tensor | None = None,
    enable_grad: bool = False,
    forward_step: Callable[[torch.nn.Module, torch.Tensor], Any] | None = None,
):
    """Get the maximum batch size that can be used for the model.

    ``forward_step(model, inputs)`` optionally probes a custom workload, including during
    OOM retries. By default, probe a model forward (or generation for encoder-decoder models).

    For a model whose recorded plan spans several ranks
    (:func:`~modelopt.torch.utils.distributed.set_distribution_plan`), every rank must call it, and
    every rank gets the same size: the smallest that each rank estimates from one forward on the GPU
    it computes on. That estimate is not retried on out-of-memory; if it does not fit, pass an
    explicit batch size. A model with no plan recorded is measured on every visible GPU.
    """
    args = (
        model,
        max_sample_length,
        sample_memory_usage_ratio,
        sample_input_single_batch,
        enable_grad,
        forward_step,
    )
    plan = recorded_distribution_plan(model)
    if plan is not None and plan.world_size > 1:
        # The smallest estimate gives every rank the same number of calibration steps. It is not
        # probed: a rank retrying a smaller batch after an out-of-memory error would run more
        # forwards, and their collectives, than its peers, and one that runs out of memory partway
        # through a forward leaves them waiting in its collectives.
        # The device this rank computes on, which LOCAL_RANK does not name under a launcher that
        # shows each rank one GPU.
        device = torch.device("cuda", torch.cuda.current_device())
        return all_reduce("calib_batch_size", lambda: _max_batch_size(*args, device=device), min)
    return _max_batch_size(*args)


def _max_batch_size(
    model: torch.nn.Module,
    max_sample_length: int,
    sample_memory_usage_ratio: float,
    sample_input_single_batch: torch.Tensor | None,
    enable_grad: bool,
    forward_step: Callable[[torch.nn.Module, torch.Tensor], Any] | None,
    device: torch.device | None = None,
) -> int:
    """:func:`get_max_batch_size` measured on ``device`` with one probe, or on every visible GPU."""
    devices = range(torch.cuda.device_count()) if device is None else [device]

    def _get_free_gpu_mem():
        min_gpu_free_mem = torch.cuda.get_device_properties(
            0 if device is None else device
        ).total_memory
        max_allocated_mem = 0
        for gpu in devices:
            free_mem = torch.cuda.mem_get_info(gpu)[0]
            if free_mem < min_gpu_free_mem:
                min_gpu_free_mem = free_mem
                max_allocated_mem = torch.cuda.max_memory_allocated(gpu)
        return min_gpu_free_mem, max_allocated_mem

    clear_cuda_cache()

    free_mem_before, max_allocated_before = _get_free_gpu_mem()
    is_enc_dec = model_type_is_enc_dec(model)
    # Call the module (not .forward) so nn.Module.__call__ runs pre/post-forward hooks — this is how
    # FSDP2 unshards/reshards a sharded root. generate() also calls the module internally.
    if forward_step is None:
        infer_method = model.generate if is_enc_dec else model
    else:

        def infer_method(inputs):
            return forward_step(model, inputs)

    if sample_input_single_batch is None:
        sample_input_single_batch = (
            torch.ones([1, max_sample_length], dtype=torch.int32, device=model.device) * 100
        )

    with _disable_use_cache(model):
        # Calculate single batch inference with dummy input.
        with torch.set_grad_enabled(enable_grad):
            infer_method(sample_input_single_batch)
        free_mem_after, max_allocated_after = _get_free_gpu_mem()

        mem_diff_per_data_batch = (
            max(
                (free_mem_before - free_mem_after),
                (max_allocated_after - max_allocated_before),
            )
            * sample_memory_usage_ratio
        )
        if mem_diff_per_data_batch <= 0:  # pragma: no cover - GPU memory probe edge case
            print_rank_0(  # pragma: no cover
                "Warning: No measurable memory usage found for a single batch. "
                "Falling back to batch_size=1."
            )
            target_data_batch = 1  # pragma: no cover
        else:
            target_data_batch = max(int(free_mem_before / mem_diff_per_data_batch), 1)

        # For some models on multi GPU, we observe the memory per batch is not a constant.
        # So we just test the target batch size and make sure we do not go OOM. A model distributed
        # over several ranks is measured once, not probed (see get_max_batch_size).
        if device is None:

            def _expand_to(batch: int) -> torch.Tensor:
                return sample_input_single_batch.expand(
                    [
                        batch if index == 0 else dim
                        for index, dim in enumerate(sample_input_single_batch.shape)
                    ]
                )

            while target_data_batch > 1:
                with torch.set_grad_enabled(enable_grad):
                    try:
                        infer_method(_expand_to(target_data_batch))
                        break
                    except torch.cuda.OutOfMemoryError:  # pragma: no cover - GPU OOM retry path
                        target_data_batch = target_data_batch // 2  # pragma: no cover
                        clear_cuda_cache()  # pragma: no cover

    # Regulate the data batch target to be 1, 2, 4, 8, 12, ..., capped at 64
    if target_data_batch < 2:
        return 1
    elif target_data_batch < 4:
        return 2
    elif target_data_batch < 512:
        return target_data_batch // 4 * 4
    else:
        return 512


def _slice_batch(batch_data, start, end):
    """Return rows [start, end) of a batch, leaving None entries as they are.

    Args:
        batch_data: Dictionary containing the batch data
        start: First row of the slice
        end: One past the last row of the slice

    Returns:
        A dictionary holding the slice
    """
    sliced = {}
    for key, data in batch_data.items():
        if data is None:
            sliced[key] = None
        elif torch.is_tensor(data):
            sliced[key] = data[start:end, ...]
        else:
            raise ValueError(
                f"Cannot split a batch holding the non-tensor key '{key}'. Its rows cannot be "
                "sliced, so a sub-batch would not line up with the inputs. Reduce the "
                "dataloader's batch size so the batch fits without splitting."
            )
    return sliced


def _process_batch(
    batch_data,
    infer_method,
    max_working_batch_size=None,
    allowed_non_tensor_keys=None,
    split_on_oom=True,
):
    """Process a batch of data through the model's inference method.

    Args:
        batch_data: Dictionary containing the batch data
        infer_method: Model's inference method (either forward or generate)
        max_working_batch_size: Maximum batch size known to work without OOM
        allowed_non_tensor_keys: Set of key names whose values may be non-tensor types
        split_on_oom: Whether a batch that runs out of GPU memory is retried as two halves;
            otherwise the error is raised

    Returns:
        The maximum batch size that worked successfully
    """
    allowed_non_tensor_keys = allowed_non_tensor_keys or set()
    assert all(
        torch.is_tensor(data) or data is None or key in allowed_non_tensor_keys
        for key, data in batch_data.items()
    ), f"batch_data values must be tensors or None, except for keys: {allowed_non_tensor_keys}."
    # Get the batch size of current data
    batch_size = batch_data[next(iter(batch_data.keys()))].shape[0]

    # If we know a smaller batch size works, preemptively split
    if max_working_batch_size is not None and batch_size > max_working_batch_size:
        # Walk by the width actually used: a recursive call can come back with a
        # smaller size than this walk started with, and a stride fixed up front
        # would then step over the rows between the two widths.
        offset = 0
        while offset < batch_size:
            width = min(max_working_batch_size, batch_size - offset)
            split_data = _slice_batch(batch_data, offset, offset + width)
            max_working_batch_size = _process_batch(
                split_data,
                infer_method,
                max_working_batch_size,
                allowed_non_tensor_keys,
                split_on_oom,
            )
            offset += width

        return max_working_batch_size

    # Try processing with current batch size
    try:
        infer_method(**batch_data)
        return (
            batch_size
            if max_working_batch_size is None
            else max(batch_size, max_working_batch_size)
        )  # This batch size worked successfully
    except torch.cuda.OutOfMemoryError:
        if not split_on_oom:
            raise
        assert batch_size > 1, (
            "CUDA out of memory error occurred while processing a single sample. "
            "This indicates the model is too large for the available GPU memory. "
            "Consider reducing the model size, using a smaller max_sample_length, "
            "or using a GPU with more memory."
        )

    # Split the batch in half
    mid = (batch_size + 1) // 2
    warn_rank_0(f"CUDA out of memory with batch size {batch_size}, trying with batch size {mid}")
    split_data_1 = _slice_batch(batch_data, 0, mid)
    split_data_2 = _slice_batch(batch_data, mid, batch_size)

    # Recursively process each half and track max working batch size
    max_working_batch_size = _process_batch(
        split_data_1, infer_method, allowed_non_tensor_keys=allowed_non_tensor_keys
    )
    max_working_batch_size = _process_batch(
        split_data_2, infer_method, max_working_batch_size, allowed_non_tensor_keys
    )

    # Return the minimum of the two (to be conservative)
    return max_working_batch_size


def _forward_loop(
    model: torch.nn.Module,
    dataloader: DataLoader,
    allowed_non_tensor_keys: set | None = None,
) -> None:
    """Runs forward passes through the model using data from the dataloader.

    Args:
        model: The PyTorch model to run inference on
        dataloader: DataLoader containing the batched input data
        allowed_non_tensor_keys: Set of key names whose values may be non-tensor types
    """
    # A batch that runs out of GPU memory is retried in halves, except for a model whose recorded plan
    # spans several ranks: its forward can hold collectives, and a rank that retried would run more
    # forwards than its peers, which would wait in them.
    plan = recorded_distribution_plan(model)
    split_on_oom = plan is None or plan.world_size == 1
    with _disable_use_cache(model), torch.no_grad():
        is_enc_dec = model_type_is_enc_dec(model)
        # Call the module (not .forward) so nn.Module.__call__ runs pre/post-forward hooks — this is
        # how FSDP2 unshards/reshards a sharded root. generate() also calls the module internally.
        infer_method = model.generate if is_enc_dec else model
        max_working_batch_size = None  # Initialize max working batch size as None

        for _, data in enumerate(tqdm(dataloader)):
            # Process batch and update max working batch size
            max_working_batch_size = _process_batch(
                data, infer_method, max_working_batch_size, allowed_non_tensor_keys, split_on_oom
            )


def create_forward_loop(
    model: torch.nn.Module | None = None,
    dataset_name: str = "cnn_dailymail",
    tokenizer: "PreTrainedTokenizerBase | None" = None,
    batch_size: int = 1,
    num_samples: int = 512,
    max_sample_length: int = 512,
    device: str | None = None,
    include_labels: bool = False,
    dataloader: DataLoader | None = None,
    allowed_non_tensor_keys: set | None = None,
) -> Callable:
    """Creates and returns a forward loop function configured for a specific model, dataset, and tokenizer.

    This function initializes a forward loop function tailored to process batches of data from the specified dataset
    using the given model and tokenizer. The forward loop function, when called, iterates over the dataset, applies the
    tokenizer to prepare the input data, feeds it into the model, and returns the model's predictions.

    Args:
        model: The PyTorch model for inference.
        dataset_name: The name of the dataset to be used. Must be one of the datasets in get_supported_datasets().
        tokenizer: The tokenizer used to preprocess text data into a format suitable
            for the model.
        batch_size: Batch size of the returned dataloader. If 0 is provided, we auto determine the batch_size.
        num_samples: Number of samples from the dataset.
        max_sample_length: Maximum length of a sample.
        device: Target device for the returned dataloader.
        include_labels: Whether to include labels in the dataloader.
        dataloader: If provided, use the provided dataloader instead.
        allowed_non_tensor_keys: Set of key names whose batch values may be non-tensor types.
            Useful when the dataloader yields batches with non-standard fields (e.g., nested
            model outputs).

    Example usage for quantization:

    .. code-block:: python

        import modelopt.torch.quantization as mtq
        from modelopt.torch.utils import create_forward_loop

        # Initialize model and tokenizer
        # ...

        # Create forward loop for calibration
        forward_loop = create_forward_loop(
            model=model, dataset_name="cnn_dailymail", tokenizer=tokenizer
        )

        # Quantize the model with the calibration dataset
        mtq.quantize(model, quant_cfg, forward_loop=forward_loop)

    Returns:
        A forward loop function that can be called with no arguments. When called, this function iterates over
            the dataset specified by `dataset_name`.
    """
    if dataloader is None:
        if batch_size == 0:
            # We let the system to determine the max data batch for each forward.
            batch_size = get_max_batch_size(model, max_sample_length)
            print_rank_0(f"Update calib batch {batch_size}")

        dataloader = get_dataset_dataloader(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            batch_size=batch_size,
            num_samples=num_samples,
            max_sample_length=max_sample_length,
            device=device,
            include_labels=include_labels,
        )

    return lambda model: _forward_loop(model, dataloader, allowed_non_tensor_keys)


def model_type_is_enc_dec(model):
    # Substring match against `model.__class__.__name__.lower()` — entries are
    # the lowercased class-name form (no underscores). Calibration then uses
    # `model.generate` to run the full denoising loop.
    #
    # Note: this list intentionally diverges from ``is_enc_dec`` in
    # ``examples/hf_ptq/example_utils.py`` (which keys by ``model_type``
    # string and is used for preview-decode slicing). DiffusionGemma is
    # included here so calibration uses ``.generate()`` end-to-end, but
    # deliberately excluded there so the preview decode treats its
    # prompt+canvas output as AR-style.
    enc_dec_model_list = ["t5", "bart", "whisper", "diffusiongemma"]
    return any(model_name in model.__class__.__name__.lower() for model_name in enc_dec_model_list)


def download_hf_dataset_as_jsonl(
    dataset_name: str,
    output_dir: str | Path,
    json_keys: str | list[str] = ["text"],
    name: str | None = None,
    split: str | None = None,
    max_samples_per_split: int | None = None,
    num_proc: int | None = None,
) -> list[str]:
    """Download a Hugging Face dataset and save as JSONL files.

    Args:
        dataset_name: Name or HuggingFace path of the dataset to download
        output_dir: Directory to save the JSONL files
        json_keys: Key or list of keys to extract from the dataset. Defaults to ["text"].
        name: Name of the subset to download
        split: Split of the dataset to download. Defaults to None (all splits).
        max_samples_per_split: Maximum number of samples to download per split. Defaults to None.
        num_proc: Number of processes to use for parallel processing. Defaults to None.

    Returns:
        List of paths to downloaded JSONL files.
    """
    import requests
    from datasets import load_dataset
    from huggingface_hub.utils import build_hf_headers

    print_rank_0(f"Downloading dataset {dataset_name} from Hugging Face")
    if isinstance(json_keys, str):
        json_keys = [json_keys]
    jsonl_paths: list[str] = []

    # The HF datasets-server /splits endpoint is intermittently unavailable
    # (transient 5xx). Retry with backoff so a momentary outage doesn't fail the
    # whole preprocess run; fail fast on client errors (e.g. 404 unknown dataset).
    splits_url = f"https://datasets-server.huggingface.co/splits?dataset={dataset_name}"
    response = None
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            response = requests.get(splits_url, headers=build_hf_headers(), timeout=10)
            response.raise_for_status()
            break
        except requests.RequestException as e:
            last_exc = e
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status is not None and status < 500:
                break  # client error — retrying won't help
            if attempt < 3:
                time.sleep(2**attempt)  # 1s, 2s, 4s
    if response is None or not response.ok:
        raise RuntimeError(
            f"Failed to fetch dataset splits for {dataset_name}: {last_exc}"
        ) from last_exc

    response_json = response.json()
    print_rank_0(f"\nFound {len(response_json['splits'])} total splits for {dataset_name}:")
    for entry in response_json["splits"]:
        print_rank_0(f"\t{entry}")

    splits_to_process = []
    for entry in response_json["splits"]:
        if name is not None and name != entry.get("config", None):
            continue
        if split is not None and split != entry["split"]:
            continue
        splits_to_process.append(entry)

    print_rank_0(f"\nFound {len(splits_to_process)} splits to process:")
    for entry in splits_to_process:
        print_rank_0(f"\t{entry}")

    for entry in splits_to_process:
        path = entry["dataset"]
        name = entry.get("config", None)
        split = entry["split"]
        if max_samples_per_split is not None:
            split = f"{split}[:{max_samples_per_split}]"
        jsonl_file_path = f"{output_dir}/{path.replace('/', '--')}_{name}_{split}.jsonl"

        print_rank_0(f"\nLoading HF dataset {path=}, {name=}, {split=}")
        if os.path.exists(jsonl_file_path):
            jsonl_paths.append(jsonl_file_path)
            print_rank_0(f"\t[SKIP] Raw dataset {jsonl_file_path} already exists")
            continue
        ds = load_dataset(path=path, name=name, split=split)

        for key in json_keys:
            if key not in ds.features:
                raise KeyError(
                    f"{key=} not found in dataset features. Available: {list(ds.features)}"
                )

        print_rank_0(f"Saving raw dataset to {jsonl_file_path}")
        ds.to_json(jsonl_file_path, num_proc=num_proc)
        jsonl_paths.append(jsonl_file_path)

    return jsonl_paths
