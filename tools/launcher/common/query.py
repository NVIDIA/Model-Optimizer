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

"""OpenAI-compatible client for querying LLM inference servers.

Used by TRT-LLM and vLLM query scripts to send prompts to a running server,
collect responses, and optionally save them to disk for downstream pipelines
(e.g., EAGLE3 data synthesis).
"""

# ruff: noqa: D101, D103, D107, PLR1722
import argparse
import json
import os
import re

from datasets import load_dataset
from openai import OpenAI

early_termination = False


def _strip_thinking(content: str) -> str:
    """Strip <think>...</think> blocks from assistant message content.

    Used to clean intermediate assistant turns before they are appended to the
    context for the next generation step.  Only the final assistant turn in a
    multi-turn conversation should retain the full reasoning trace.
    """
    return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()


class LLM:
    def __init__(self, args):
        self.args = args
        self._pid = os.getpid()
        self.client = OpenAI(base_url=args.base_url)
        # The suffix is Qwen3's soft switch; the template switch needs none.
        warmup = "Hello!" + (" /no_think" if args.thinking_switch == "suffix" else "")
        self.generate(messages=[{"role": "user", "content": warmup}], verbose=True)

    def _ensure_client(self):
        """Reinitialize the HTTP client if we've been forked into a new process.

        datasets.map(num_proc>1) forks worker processes that inherit the parent's
        connection pool.  Reusing inherited sockets across processes causes
        "Invalid HTTP request" errors.  Creating a fresh client per-process avoids this.
        """
        if os.getpid() != self._pid:
            self._pid = os.getpid()
            self.client = OpenAI(base_url=self.args.base_url)

    def generate(self, messages, verbose=False, **chat_template_kwargs):
        """Return the new assistant message and the server's finish_reason."""
        global early_termination
        self._ensure_client()
        extra = {"extra_body": {"chat_template_kwargs": chat_template_kwargs}}
        try:
            completion = self.client.chat.completions.create(
                model=self.args.model,
                messages=messages,
                temperature=self.args.temperature,
                max_tokens=self.args.max_tokens,
                **(extra if chat_template_kwargs else {}),
            )
            choice = completion.choices[0]
            new_message = choice.message.content
            if verbose:
                for msg in messages:
                    print("[OLD] {:10}: {:64}".format(msg["role"], msg["content"]))
                print("[NEW] {:10}: {:64}\n\n".format("assistant", new_message))

            new_message = {"role": "assistant", "content": new_message}
        except Exception as e:
            print(e)
            # A turn the length estimate in synthesize() let through, but the context can't fit.
            if getattr(e, "status_code", None) == 400 and re.search(
                r"maximum (context|model) length", str(e)
            ):
                return None, ""
            if "Connection error" in str(e):
                early_termination = True
            raise  # always propagate so datasets.map() halts the shard

        return new_message, choice.finish_reason


parser = argparse.ArgumentParser(prog="query")
parser.add_argument("base_url", type=str, help="url to the OpenAI compatible API.")
parser.add_argument("model", type=str, help="model name")
parser.add_argument(
    "--data", type=str, default=None, help="path to OAI chat data (local or HF hub)"
)
parser.add_argument("--data-split", type=str, default="train", help="HF dataset split")
parser.add_argument("--save", type=str, default=None, help="path to store the generated output.")
parser.add_argument("--num-shards", type=int, default=1000, help="number of shards.")
parser.add_argument("--shard-id", type=int, default=None, help="single shard id to process.")
parser.add_argument("--shard-id-begin", type=int, default=0, help="the shard id to start.")
parser.add_argument(
    "--shard-id-step", type=int, default=1, help="the step that the shard id progress."
)
parser.add_argument(
    "--num-samples", "--num_samples", type=int, default=None, help="maximum samples to process."
)
parser.add_argument("--num-proc", type=int, default=32, help="number of processes (concurrency).")
parser.add_argument("--temperature", type=float, default=0.0, help="temperature.")
parser.add_argument(
    "--max-tokens", type=int, default=None, help="maximum tokens to generate per response."
)
parser.add_argument(
    "--thinking",
    choices=["mixed", "on", "off"],
    default="mixed",
    help="thinking of the generated responses. 'mixed' (default) turns it off on even-numbered "
    "shards only; 'on' and 'off' apply to every shard. A row's own enable_thinking column "
    "still turns it off for that row.",
)
parser.add_argument(
    "--thinking-switch",
    choices=["suffix", "template"],
    default="suffix",
    help="how thinking is turned off. 'suffix' (default) appends ' /no_think', Qwen3's soft "
    "switch, to each user turn and keeps it in the saved prompt, so it is wrong for other "
    "targets. 'template' passes chat_template_kwargs enable_thinking=true or false to the server "
    "and saves it as the row's chat_template_kwargs. Only streaming training "
    "(hf_streaming_dataset.py) renders with that field, so it sees the same prompt; online and "
    "offline training ignore it and render the template's default.",
)
parser.add_argument(
    "--max-total-length",
    type=int,
    default=8192,
    help="maximum prompt + output tokens: the server's --max-model-len, which vllm/query.sh "
    "passes on. A turn estimated to exceed it ends the row; a row with no response is not saved.",
)
parser.add_argument(
    "--keep-length-limited",
    action="store_true",
    help="save rows whose response stopped at --max-tokens. They are dropped by default: one "
    "cut off in its reasoning has no closing </think>, so the chat template renders it wrongly.",
)
args = parser.parse_args()

llm = LLM(args)

if args.data is None:
    exit(0)


def disable_thinking_column(data):
    data.update({"enable_thinking": False})
    return data


def synthesize(data):
    messages = data.get("messages") or data.get("conversations")
    if messages is None:
        raise ValueError(
            "No conversations or messages in the data. Only OAI chat data is supported."
        )

    # Handle generation specific kwargs.
    enable_thinking = data.get("enable_thinking", True)
    # Sent for "on" too, so it never falls back on the template's default.
    template_kwargs = (
        {"enable_thinking": bool(enable_thinking)} if args.thinking_switch == "template" else {}
    )

    current_messages = []
    last_full_message = None  # tracks the most recent generated response (unstripped)
    finish_reason = ""  # "" until a response is generated
    max_total = args.max_total_length

    for msg in messages:
        role = msg["role"]
        if role == "system":
            current_messages.append(msg)
        elif role == "user":
            if not enable_thinking and args.thinking_switch == "suffix":
                # Copy to avoid mutating the original dataset row.
                msg = dict(msg)
                msg["content"] = msg["content"] + " /no_think"

            current_messages.append(msg)

            # Estimate context length; stop if remaining budget is too small.
            if max_total is not None and args.max_tokens is not None:
                ctx_chars = sum(len(m.get("content", "")) for m in current_messages)
                est_tokens = ctx_chars // 3  # rough char-to-token estimate
                if est_tokens + args.max_tokens > max_total:
                    # Drop this user turn — context too long for another generation
                    current_messages.pop()
                    break

            new_message, reason = llm.generate(current_messages, verbose=False, **template_kwargs)
            if new_message is None:
                current_messages.pop()  # the server rejected this turn, as the estimate would have
                break
            # A row with any length-limited turn stays marked "length".
            finish_reason = "length" if "length" in (finish_reason, reason) else reason
            if finish_reason == "length" and not args.keep_length_limited:
                break

            last_full_message = new_message

            if enable_thinking:
                # Append a thinking-stripped copy as context for the next turn.
                # Multi-turn reasoning: only the *last* assistant turn should
                # retain the full <think>...</think> trace; prior turns are
                # already resolved and the trace would distract the model.
                # The full trace is restored to the last turn after the loop.
                stripped = {
                    "role": "assistant",
                    "content": _strip_thinking(new_message["content"]),
                }
                current_messages.append(stripped)
            else:
                current_messages.append(new_message)
        elif role == "developer":
            # Map developer-role messages to system per OpenAI schema conventions.
            current_messages.append({"role": "system", "content": msg["content"]})
        elif role == "assistant":
            # Original assistant messages are not used — the model generates fresh responses.
            pass
        elif role == "tool":
            # Tool turns are not sent to the generation model — skip them.
            pass
        else:
            raise ValueError(f"Unexpected message role {role!r} in conversation.")

    # Restore the full reasoning trace for the last generated assistant turn.
    if enable_thinking and last_full_message is not None:
        for i in range(len(current_messages) - 1, -1, -1):
            if current_messages[i]["role"] == "assistant":
                current_messages[i] = last_full_message
                break

    result = {"messages": current_messages, "finish_reason": finish_reason or ""}
    if args.thinking_switch == "template":
        # A JSON string, so the column has one type whatever the kwargs hold.
        result["chat_template_kwargs"] = json.dumps(template_kwargs)
    return result


def is_trainable(row):
    """A row needs a response, and by default one that was not cut off at --max-tokens."""
    has_response = any(m["role"] == "assistant" for m in row["messages"])
    return has_response and (args.keep_length_limited or row["finish_reason"] != "length")


def is_done(file_path, done_path):
    """A shard is done once its marker holds the counts; an older or partly written one is redone."""
    try:
        with open(done_path) as done_file:
            return os.path.exists(file_path) and "rows" in json.load(done_file)
    except (OSError, ValueError):
        return False


# Support both HF Hub repo IDs and local file paths (.jsonl, .json, .parquet, etc.)
if os.path.isfile(args.data):
    ext = os.path.splitext(args.data)[1].lower()
    fmt = "parquet" if ext == ".parquet" else "json"
    dataset = load_dataset(fmt, data_files={"train": args.data}, split=args.data_split)
else:
    dataset = load_dataset(args.data, split=args.data_split)

if args.shard_id is None and args.num_shards * 100 > len(dataset):
    args.num_shards = max(1, min(16, len(dataset) // 100))

# Apply --num-samples globally BEFORE sharding so the cap bounds total output,
# not per-shard output (coderabbit:query.py:241).
if args.num_samples is not None:
    dataset = dataset.select(range(min(args.num_samples, len(dataset))))

# Validate --shard-id once at the interface boundary (coderabbit:query.py:225).
# dataset.shard(index=...) raises a confusing ValueError on out-of-range ids;
# fail loud with a clear message instead.
if args.shard_id is not None and not (0 <= args.shard_id < args.num_shards):
    parser.error(f"--shard-id {args.shard_id} out of range [0, {args.num_shards})")

if args.save is not None:
    print(f"Create save dir: {args.save}")
    os.makedirs(args.save, exist_ok=True)

shard_ids = (
    [args.shard_id]
    if args.shard_id is not None
    else range(args.shard_id_begin, args.num_shards, args.shard_id_step)
)

for shard_id in shard_ids:
    if args.shard_id is None:
        file_path = args.save + f"/train-{shard_id + 1:05}-{args.num_shards:05}.jsonl"
        done_path = f"{file_path}.done"
    else:
        file_path = args.save + f"/shard_{shard_id}.jsonl"
        done_path = args.save + f"/shard_{shard_id}.done"

    if is_done(file_path, done_path):
        continue

    shard = dataset.shard(num_shards=args.num_shards, index=shard_id)
    print(len(shard), file_path)

    num_proc = min(args.num_proc, len(shard))
    if args.thinking == "off" or (args.thinking == "mixed" and shard_id % 2 == 0):
        shard = shard.map(disable_thinking_column, num_proc=num_proc)
    updated_shard = shard.map(synthesize, num_proc=num_proc)
    finish_reasons = list(updated_shard["finish_reason"])
    saved_shard = updated_shard.filter(is_trainable, num_proc=num_proc)
    saved_shard.to_json(file_path)
    # Read by the data check in validate.md.
    stats = {
        "rows": len(updated_shard),
        "saved": len(saved_shard),
        "no_response": finish_reasons.count(""),
        "length_limited": finish_reasons.count("length"),
    }
    print(f"{file_path}: {stats}")
    with open(done_path, "w") as done_file:
        done_file.write(json.dumps(stats) + "\n")
    if len(saved_shard):
        print(saved_shard[0])

    if early_termination:
        print("Terminate earlier due to server connection error!")
        break
