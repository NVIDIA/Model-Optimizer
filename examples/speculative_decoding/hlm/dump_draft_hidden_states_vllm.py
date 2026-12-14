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

"""Step 2: record the draft head's hidden states while vLLM speculates.

The router is fitted to the frozen draft LM head, so the only training data it
needs is the hidden states that head scores, and the teacher logits are
recomputed from them (``hidden @ lm_head.T``). Those hidden states have to come
from real speculation: from the second draft step on, the draft head runs on its
own earlier proposals, and a teacher-forced dump would train the router on
inputs it never sees when serving.

The script generates with the target and its MTP drafter, and records the input
of every draft-head scoring call. It also checks, on the first calls, that the
dense head's logits really are ``hidden @ lm_head.T`` -- the assumption the whole
offline recipe rests on -- and writes the result to ``stats.json``.

Runs in a stock vLLM container (no ``modelopt`` import). Shard prompts across
jobs with ``--num-shards``/``--shard-index``.
"""

import argparse
import glob
import itertools
import json
import os
import random
from pathlib import Path

# The hook functions below are shipped to the engine process by value.
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

from vllm import LLM, SamplingParams

_STATE = "_hlm_dump_state"
# Rows held on the GPU before moving to host memory: 64K x 2688 bf16 is 344 MiB.
_SPILL_ROWS = 65536


def _draft_model(worker):
    runner = worker.model_runner
    speculator = getattr(runner, "speculator", None) or getattr(runner, "drafter", None)
    model = getattr(speculator, "model", None)
    if model is None or not hasattr(model, "compute_logits"):
        raise RuntimeError(f"no draft model with compute_logits on {type(runner).__name__}")
    return model


def _install(worker, keep_fraction, verify_calls, seed):
    """Wrap the draft model's scoring methods to record their inputs."""
    import torch

    model = _draft_model(worker)
    if getattr(model, "masked_embedding", None) is not None:
        raise RuntimeError("draft already has a hierarchical head; dump from the dense draft")
    state = {
        "rows": [],  # host-side bf16 chunks
        "gpu_rows": [],  # recent rows, moved to host every _SPILL_ROWS
        "gpu_count": 0,
        "keep_fraction": keep_fraction,
        "generator": torch.Generator(device="cuda").manual_seed(seed),
        "verify_left": verify_calls,
        "max_abs_err": 0.0,
        "max_logit": 0.0,
        "argmax_agree": 0,
        "argmax_total": 0,
    }
    setattr(model, _STATE, state)
    dense_logits, dense_top = model.compute_logits, model.get_top_tokens

    def record(hidden_states):
        if state["keep_fraction"] < 1.0:
            keep = (
                torch.rand(
                    hidden_states.shape[0],
                    generator=state["generator"],
                    device=hidden_states.device,
                )
                < state["keep_fraction"]
            )
            hidden_states = hidden_states[keep]
        state["gpu_rows"].append(hidden_states.detach().to(torch.bfloat16))
        state["gpu_count"] += hidden_states.shape[0]
        if state["gpu_count"] >= _SPILL_ROWS:
            _spill(state)

    def reference(hidden_states):
        weight = model.lm_head.weight
        return hidden_states.float() @ weight.float().T

    def compute_logits(hidden_states, *args, **kwargs):
        logits = dense_logits(hidden_states, *args, **kwargs)
        record(hidden_states)
        if state["verify_left"] > 0 and logits is not None:
            state["verify_left"] -= 1
            ref = reference(hidden_states)
            ours = logits[:, : ref.shape[1]].float()
            state["max_abs_err"] = max(state["max_abs_err"], float((ours - ref).abs().max()))
            state["max_logit"] = max(state["max_logit"], float(ref.abs().max()))
            state["argmax_agree"] += int((ours.argmax(-1) == ref.argmax(-1)).sum())
            state["argmax_total"] += ref.shape[0]
        return logits

    def get_top_tokens(hidden_states, *args, **kwargs):
        tokens = dense_top(hidden_states, *args, **kwargs)
        record(hidden_states)
        if state["verify_left"] > 0:
            state["verify_left"] -= 1
            state["argmax_agree"] += int(
                (tokens.view(-1) == reference(hidden_states).argmax(-1)).sum()
            )
            state["argmax_total"] += hidden_states.shape[0]
        return tokens

    model.compute_logits, model.get_top_tokens = compute_logits, get_top_tokens
    return {"lm_head": tuple(model.lm_head.weight.shape), "dtype": str(model.lm_head.weight.dtype)}


def _spill(state):
    """Move the GPU-resident rows to host memory, bounding GPU use within a batch."""
    import torch

    if state["gpu_rows"]:
        state["rows"].append(torch.cat(state["gpu_rows"]).cpu())
        state["gpu_rows"].clear()
        state["gpu_count"] = 0


def _flush(worker, path):
    """Write recorded rows to ``path`` and return how many there were."""
    import torch
    from safetensors.torch import save_file

    state = getattr(_draft_model(worker), _STATE)
    _spill(state)
    if not state["rows"]:
        return 0
    rows = torch.cat(state["rows"]).contiguous()
    state["rows"].clear()
    save_file({"hidden_states": rows}, path)
    return rows.shape[0]


def _stats(worker):
    state = getattr(_draft_model(worker), _STATE)
    return {key: state[key] for key in ("max_abs_err", "max_logit", "argmax_agree", "argmax_total")}


def _chat_turns(record):
    """Return the turns up to and including the first user turn, or None."""
    messages = record.get("conversations") or record.get("messages")
    if messages is None:
        text = record.get("prompt") or record.get("text")
        messages = [{"role": "user", "content": text}]
    turns = []
    for message in messages:
        role = message.get("role") or message.get("from")
        role = {"human": "user", "gpt": "assistant"}.get(role, role)
        content = message.get("content", message.get("value"))
        turns.append({"role": role, "content": content})
        if role == "user":
            break
    if turns and turns[-1]["role"] == "user" and turns[-1]["content"]:
        return turns
    return None


def load_prompts(sources, seed=0):
    """Read chat prompts from ``PATTERN[:N]`` sources.

    Each pattern is a JSONL path or glob. With ``:N``, N records are sampled from
    each matching file (from its first 50 * N lines, so large files stay cheap);
    without it every record is used. This mixes a general prompt set with, say,
    a few hundred prompts per language.
    """
    rng = random.Random(seed)
    prompts = []
    for source in sources:
        pattern, _, count = source.rpartition(":")
        if not count.isdigit():
            pattern, count = source, ""
        paths = sorted(glob.glob(pattern)) or [pattern]
        for path in paths:
            with open(path) as handle:
                lines = handle if not count else itertools.islice(handle, 50 * int(count))
                records = [
                    turns for turns in (_chat_turns(json.loads(line)) for line in lines) if turns
                ]
            if count:
                records = rng.sample(records, min(int(count), len(records)))
            print(f"{path}: {len(records)} prompts")
            prompts.extend(records)
    return prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Target checkpoint with its MTP head.")
    parser.add_argument(
        "--prompts",
        required=True,
        nargs="+",
        help="JSONL files of chat records. Each may be a glob and may end in ':N' to "
        "sample N records per matching file.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-speculative-tokens", type=int, default=7)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=256, help="Prompts per generate call.")
    parser.add_argument(
        "--keep-fraction",
        type=float,
        default=1.0,
        help="Record each row with this probability, to spread a row budget over more prompts.",
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Stop after this many rows.")
    parser.add_argument("--verify-calls", type=int, default=64)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete this shard's earlier recordings in --output-dir instead of refusing to run.",
    )
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--engine-args",
        default=None,
        help="JSON file of extra vLLM engine arguments, flat or under an 'engine_args' key. "
        "Use the model card's serving settings: speculation measured under a "
        "misconfigured engine records hidden states the deployed draft never sees.",
    )
    args = parser.parse_args()

    engine_args = {}
    if args.engine_args:
        engine_args = json.loads(Path(args.engine_args).read_text())
        engine_args = engine_args.get("engine_args", engine_args)
    prompts = load_prompts(args.prompts, args.seed)
    random.Random(args.seed).shuffle(prompts)
    prompts = prompts[args.shard_index :: args.num_shards]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Training reads every hidden_*.safetensors in the directory, so leftovers from
    # an earlier run of this shard would silently mix in. Other shards' files stay.
    stale = sorted(output_dir.glob(f"hidden_s{args.shard_index:03d}_b*.safetensors"))
    if stale and not args.overwrite:
        raise FileExistsError(
            f"{len(stale)} recordings for shard {args.shard_index} already in {output_dir}; "
            "pass --overwrite to replace them"
        )
    for path in stale:
        path.unlink()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        # Python-side recording does not run under CUDA-graph replay.
        enforce_eager=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": args.num_speculative_tokens},
        seed=args.seed,
        **engine_args,
    )
    # vLLM rejects a whole generate call if any prompt cannot fit with room for the
    # reply, so drop such prompts up front.
    tokenizer = llm.get_tokenizer()
    budget = args.max_model_len - args.max_tokens

    def num_tokens(messages):
        text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return len(tokenizer.encode(text, add_special_tokens=False))

    kept = [p for p in prompts if num_tokens(p) <= budget]
    print(f"kept {len(kept)}/{len(prompts)} prompts within {budget} input tokens")
    prompts = kept
    info = llm.collective_rpc(
        _install, args=(args.keep_fraction, args.verify_calls, args.seed + args.shard_index)
    )
    print(f"hooked draft head: {info}")
    sampling = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)

    total = 0
    for batch_index, start in enumerate(range(0, len(prompts), args.batch_size)):
        llm.chat(prompts[start : start + args.batch_size], sampling, use_tqdm=False)
        path = output_dir / f"hidden_s{args.shard_index:03d}_b{batch_index:05d}.safetensors"
        total += llm.collective_rpc(_flush, args=(str(path),))[0]
        print(
            f"batch {batch_index}: {start + args.batch_size}/{len(prompts)} prompts, {total} rows"
        )
        if args.max_rows is not None and total >= args.max_rows:
            break

    stats = llm.collective_rpc(_stats)[0]
    stats.update(rows=total, args=vars(args))
    if stats["argmax_total"]:
        stats["argmax_agreement"] = stats["argmax_agree"] / stats["argmax_total"]
    (output_dir / f"stats_s{args.shard_index:03d}.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
