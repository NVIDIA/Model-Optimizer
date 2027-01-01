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

import torch
from safetensors.torch import save_file

# Rows held on the GPU before moving to host memory: 64K x 2688 bf16 is 344 MiB.
_SPILL_ROWS = 65536
# Records the run settings that decide which prompts land in which shard.
MANIFEST = "dump_manifest.json"


class Recorder:
    """Rows the draft head scored, sampled by ``keep_fraction`` and capped at ``max_rows``."""

    def __init__(self, keep_fraction=1.0, max_rows=None, seed=0, device="cuda"):
        self.keep_fraction = keep_fraction
        self.remaining = max_rows  # None: no cap
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.rows = []  # host-side bf16 chunks
        self.gpu_rows = []  # recent rows, moved to host every _SPILL_ROWS
        self.gpu_count = 0

    def record(self, hidden_states):
        if self.keep_fraction < 1.0:
            keep = (
                torch.rand(
                    hidden_states.shape[0], generator=self.generator, device=hidden_states.device
                )
                < self.keep_fraction
            )
            hidden_states = hidden_states[keep]
        if self.remaining is not None:
            # Stage nothing past the cap, even mid-batch.
            hidden_states = hidden_states[: self.remaining]
            self.remaining -= hidden_states.shape[0]
        if hidden_states.shape[0] == 0:
            return
        self.gpu_rows.append(hidden_states.detach().to(torch.bfloat16))
        self.gpu_count += hidden_states.shape[0]
        if self.gpu_count >= _SPILL_ROWS:
            self.spill()

    def spill(self):
        """Move the GPU-resident rows to host memory, bounding GPU use within a batch."""
        if self.gpu_rows:
            self.rows.append(torch.cat(self.gpu_rows).cpu())
            self.gpu_rows.clear()
            self.gpu_count = 0

    def flush(self, path):
        """Write the recorded rows to ``path`` and return how many there were."""
        self.spill()
        if not self.rows:
            return 0
        rows = torch.cat(self.rows).contiguous()
        self.rows.clear()
        save_file({"hidden_states": rows}, path)
        return rows.shape[0]


def _draft_model(worker):
    runner = worker.model_runner
    speculator = getattr(runner, "speculator", None) or getattr(runner, "drafter", None)
    model = getattr(speculator, "model", None)
    if model is None or not hasattr(model, "compute_logits"):
        raise RuntimeError(f"no draft model with compute_logits on {type(runner).__name__}")
    return model


class HLMDumpWorker:
    """vLLM worker extension that records the draft head's inputs.

    Loaded by name (``worker_extension_cls``) and called through string RPC, so
    nothing is pickled into the engine process.
    """

    def hlm_install(self, keep_fraction, verify_calls, seed, max_rows):
        """Wrap the draft model's scoring methods to record their inputs."""
        model = _draft_model(self)
        if getattr(model, "masked_embedding", None) is not None:
            raise RuntimeError("draft already has a hierarchical head; dump from the dense draft")
        recorder = Recorder(keep_fraction, max_rows, seed)
        stats = {
            "verify_left": verify_calls,
            "max_abs_err": 0.0,
            "max_logit": 0.0,
            "argmax_agree": 0,
            "argmax_total": 0,
        }
        self._hlm_recorder, self._hlm_stats = recorder, stats
        dense_logits, dense_top = model.compute_logits, model.get_top_tokens

        def reference(hidden_states):
            return hidden_states.float() @ model.lm_head.weight.float().T

        def compute_logits(hidden_states, *args, **kwargs):
            logits = dense_logits(hidden_states, *args, **kwargs)
            recorder.record(hidden_states)
            if stats["verify_left"] > 0 and logits is not None:
                stats["verify_left"] -= 1
                ref = reference(hidden_states)
                ours = logits[:, : ref.shape[1]].float()
                stats["max_abs_err"] = max(stats["max_abs_err"], float((ours - ref).abs().max()))
                stats["max_logit"] = max(stats["max_logit"], float(ref.abs().max()))
                stats["argmax_agree"] += int((ours.argmax(-1) == ref.argmax(-1)).sum())
                stats["argmax_total"] += ref.shape[0]
            return logits

        def get_top_tokens(hidden_states, *args, **kwargs):
            tokens = dense_top(hidden_states, *args, **kwargs)
            recorder.record(hidden_states)
            if stats["verify_left"] > 0:
                stats["verify_left"] -= 1
                stats["argmax_agree"] += int(
                    (tokens.view(-1) == reference(hidden_states).argmax(-1)).sum()
                )
                stats["argmax_total"] += hidden_states.shape[0]
            return tokens

        model.compute_logits, model.get_top_tokens = compute_logits, get_top_tokens
        return {
            "lm_head": tuple(model.lm_head.weight.shape),
            "dtype": str(model.lm_head.weight.dtype),
        }

    def hlm_flush(self, path):
        return self._hlm_recorder.flush(path)

    def hlm_stats(self):
        return {key: value for key, value in self._hlm_stats.items() if key != "verify_left"}


def prepare_output_dir(output_dir, manifest, shard_index, overwrite):
    """Bind ``output_dir`` to one shard layout and clear this shard's earlier recordings.

    Training reads every ``hidden_*.safetensors`` in the directory, so recordings
    from a run with another shard count, seed or prompt set would silently mix in
    (and could put the same prompts on both sides of the validation split). Such a
    directory is refused outright; ``overwrite`` only replaces this shard's files
    from a run with the same layout, leaving the other shards' files alone.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / MANIFEST
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing != manifest:
            raise FileExistsError(
                f"{output_dir} holds recordings from another run layout ({existing}); "
                "use a fresh --output-dir"
            )
    elif any(output_dir.glob("hidden_*.safetensors")):
        raise FileExistsError(
            f"{output_dir} holds recordings without a {MANIFEST}; use a fresh --output-dir"
        )
    else:
        # Shards start together; each writes the same content, atomically.
        staged = output_dir / f".{MANIFEST}.{shard_index}.tmp"
        staged.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(staged, manifest_path)
    stale = sorted(output_dir.glob(f"hidden_s{shard_index:03d}_b*.safetensors"))
    if stale and not overwrite:
        raise FileExistsError(
            f"{len(stale)} recordings for shard {shard_index} already in {output_dir}; "
            "pass --overwrite to replace them"
        )
    for path in stale:
        path.unlink()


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
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Record at most this many rows for this shard; rows past the cap are never staged.",
    )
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
    prepare_output_dir(
        output_dir,
        {"num_shards": args.num_shards, "seed": args.seed, "prompts": args.prompts},
        args.shard_index,
        args.overwrite,
    )

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        # Python-side recording does not run under CUDA-graph replay.
        enforce_eager=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": args.num_speculative_tokens},
        seed=args.seed,
        # Imported by name in the engine process; this script's directory is on sys.path.
        worker_extension_cls=f"{Path(__file__).stem}.HLMDumpWorker",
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
        "hlm_install",
        args=(args.keep_fraction, args.verify_calls, args.seed + args.shard_index, args.max_rows),
    )
    print(f"hooked draft head: {info}")
    sampling = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)

    total = 0
    for batch_index, start in enumerate(range(0, len(prompts), args.batch_size)):
        llm.chat(prompts[start : start + args.batch_size], sampling, use_tqdm=False)
        path = output_dir / f"hidden_s{args.shard_index:03d}_b{batch_index:05d}.safetensors"
        total += llm.collective_rpc("hlm_flush", args=(str(path),))[0]
        print(
            f"batch {batch_index}: {start + args.batch_size}/{len(prompts)} prompts, {total} rows"
        )
        if args.max_rows is not None and total >= args.max_rows:
            break

    stats = llm.collective_rpc("hlm_stats")[0]
    stats.update(rows=total, args=vars(args))
    if stats["argmax_total"]:
        stats["argmax_agreement"] = stats["argmax_agree"] / stats["argmax_total"]
    (output_dir / f"stats_s{args.shard_index:03d}.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
