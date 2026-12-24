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

"""Generate the base model's responses and its top-k policy in one vLLM pass.

``compute_sparse_policy_hf.py`` scores responses that already exist, so building a
training set with it takes two passes over the base: one to generate, one to score.
vLLM computes the policy at every token it samples anyway, so this script keeps it,
writing the same shards from the generation pass alone.

Each input conversation is a prompt: its trailing assistant turn, if any, is dropped and
the base generates a new one. Earlier turns are kept as given. Output is gzipped JSONL
matching the schema ``modelopt.torch.speculative.external.sparse_data`` reads.
"""

import argparse
import math
from pathlib import Path

from common import PolicyShardWriter, load_conversations, load_tokenizer
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate base responses and dump the base's top-k policy over them."
    )
    parser.add_argument("--model", type=str, required=True, help="Base (target) model.")
    parser.add_argument(
        "--input-data", type=Path, required=True, help=".jsonl file or directory of .jsonl files."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=2048,
        help="Longest prompt plus response. Keep it <= training.training_seq_len.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=2048,
        help="Responses cut at this length or at --max-seq-len are kept, truncated.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature, applied before top-k and top-p. Use the serving one.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Sampling top-k and width of the stored policy. Must match external.external_top_k.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Sampling top-p, applied after top-k. Must match external.external_top_p.",
    )
    parser.add_argument("--chat-template", type=Path, default=None, help="Overrides the model's.")
    parser.add_argument("--shard-size", type=int, default=2000)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        help="Prompts per generate() call. Bounds the logprobs held in host memory.",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dp-rank", type=int, default=0)
    parser.add_argument("--dp-world-size", type=int, default=1)
    parser.add_argument("--trust-remote-code", action="store_true")
    # load_tokenizer checks generation tags under --answer-only-loss. Not needed here: the
    # scored span is exactly the generated tokens.
    parser.set_defaults(answer_only_loss=False)
    return parser.parse_args()


def prompt_messages(conversation):
    """The turns to generate from: everything before the trailing assistant turn, if any."""
    if conversation and conversation[-1].get("role") == "assistant":
        conversation = conversation[:-1]
    if not conversation or conversation[-1].get("role") == "assistant":
        return None
    return conversation


def policy_row(position_logprobs: dict, top_k: int):
    """``(ids, log_probs)`` of width ``top_k`` from one position of vLLM's logprobs.

    vLLM returns the top ``top_k`` entries plus the sampled token, which is usually one
    of them. Slots the nucleus dropped hold ``-inf``, which ``sparse_data`` decodes to zero
    probability, as in the HF dump.
    """
    entries = sorted(position_logprobs.items(), key=lambda kv: kv[1].logprob, reverse=True)
    entries = entries[:top_k]
    if len(entries) < top_k:
        raise ValueError(f"vLLM returned {len(entries)} logprobs at a position, expected {top_k}")
    # The row must be the renormalised sampling distribution. A vLLM that applies
    # processed_logprobs before top-k/top-p would return a slice of the raw one instead.
    mass = sum(math.exp(lp.logprob) for _, lp in entries)
    if abs(mass - 1.0) > 1e-3:
        raise ValueError(
            f"vLLM's processed logprobs sum to {mass:.4f}, not 1: this vLLM does not apply "
            "top-k/top-p before returning them, so the stored policy would be wrong."
        )
    return [t for t, _ in entries], [lp.logprob for _, lp in entries]


def policy_record(conversation_id, prompt_ids, completion, top_k: int, source=None):
    """One shard record from a vLLM ``CompletionOutput`` generated with ``logprobs=top_k``."""
    rows = [policy_row(position, top_k) for position in completion.logprobs]
    record = {
        "id": str(conversation_id),
        "prompt_ids": list(prompt_ids),
        "gen_ids": list(completion.token_ids),
        "topk_tok": [ids for ids, _ in rows],
        "topk_lp": [lps for _, lps in rows],
    }
    if source is not None:
        record["source"] = source
    return record


def main(args: argparse.Namespace) -> None:
    # Import lazily so --help and the unit tests work without vLLM installed.
    from vllm import LLM, SamplingParams

    # At 0 vLLM samples greedily and returns logprobs without top-k/top-p; NaN or inf
    # would scale every logit to NaN or 0.
    if not 0 < args.temperature < math.inf:
        raise ValueError(f"--temperature must be finite and above 0, got {args.temperature}")
    if args.top_k < 1:
        raise ValueError(f"--top-k must be at least 1, got {args.top_k}")
    if args.chunk_size < 1:
        raise ValueError(f"--chunk-size must be at least 1, got {args.chunk_size}")
    tokenizer = load_tokenizer(args)
    dataset = load_conversations(args.input_data, args.dp_rank, args.dp_world_size)

    num_invalid = num_skipped = num_empty = 0
    # Refuse to overwrite an earlier dump before spending the generation on it.
    with PolicyShardWriter(args.output_dir, args.dp_rank, args.shard_size) as writer:
        llm = LLM(
            args.model,
            max_model_len=args.max_seq_len,
            tensor_parallel_size=args.tensor_parallel_size,
            trust_remote_code=args.trust_remote_code,
            seed=args.seed,
            max_logprobs=args.top_k,
            # The policy the draft is trained against is the one sampled from: after
            # temperature, top-k and top-p, renormalised. The default returns the raw
            # distribution.
            # Needs vLLM 0.10.2 or later: earlier releases return these before top-k/top-p.
            logprobs_mode="processed_logprobs",
        )
        params = SamplingParams(
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            max_tokens=args.max_new_tokens,
            logprobs=args.top_k,
            # Only token ids are stored. Detokenizing every logprob entry made generation
            # about 3x slower.
            detokenize=False,
        )
        # Tokenize and generate in chunks: every position's logprobs stay in host memory
        # until its chunk is written, so one generate() over a large corpus would hold
        # them all.
        for start in tqdm(range(0, len(dataset), args.chunk_size), desc="Chunks"):
            entries, prompts = [], []
            for entry in dataset.select(range(start, min(start + args.chunk_size, len(dataset)))):
                messages = prompt_messages(entry.get("messages") or entry.get("conversations"))
                if messages is None:
                    num_invalid += 1
                    continue
                text = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False
                )
                ids = tokenizer(text, add_special_tokens=False).input_ids
                if len(ids) >= args.max_seq_len:
                    num_skipped += 1
                    continue
                entries.append(entry)
                prompts.append({"prompt_token_ids": ids})
            outputs = llm.generate(prompts, params, use_tqdm=False) if prompts else []
            if len(outputs) != len(entries):
                raise RuntimeError(
                    f"vLLM returned {len(outputs)} outputs for {len(entries)} prompts"
                )
            for entry, output in zip(entries, outputs):
                completion = output.outputs[0]
                if not completion.token_ids:
                    num_empty += 1
                    continue
                record = policy_record(
                    entry.get("conversation_id", entry.get("uuid")),
                    output.prompt_token_ids,
                    completion,
                    args.top_k,
                    entry.get("source"),
                )
                writer.write([record])

    if num_skipped:
        print(f"Skipped {num_skipped} prompts of --max-seq-len tokens or more.")
    if num_invalid:
        print(f"Skipped {num_invalid} conversations with no prompt to answer.")
    if num_empty:
        print(f"Skipped {num_empty} prompts the model answered with no tokens.")
    print(f"Wrote {writer.num_conversations} conversations to {args.output_dir}")


if __name__ == "__main__":
    main(parse_args())
