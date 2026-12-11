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

"""Conditional top-k KL between a quantized model and the model it was quantized from.

The conditional top-k KL compares the two on the original model's greedy continuations of chat
prompts: at evenly spaced positions, KL(original || quantized) in nats with both distributions
renormalized over the original model's top-k tokens, averaged within each prompt and then across
prompts. Probability the quantized model moves outside the top-k set does not count.

This module holds the parts that do not depend on how the models run: the ``--kld_*`` options,
the prompts and the score. ``examples/hf_ptq/kld_eval.py`` runs the models in transformers and
``examples/llm_eval/kld_eval_vllm.py`` in vLLM. It imports nothing else from ModelOpt, so it
needs only torch and, for the prompts, ``datasets``.
"""

import math

import torch.nn.functional as F

__all__ = [
    "add_options",
    "check_finite",
    "check_options",
    "conditional_kl",
    "load_prompts",
    "max_context",
    "spaced_positions",
]


def add_options(group):
    """Add the ``--kld_*`` options of the evaluation."""
    group.add_argument(
        "--kld_dataset",
        default="nvidia/balanced-benchmark-prompts-short-1000",
        help="Hugging Face dataset whose `test` split has a `messages` column.",
    )
    group.add_argument(
        "--kld_num_examples", type=int, default=300, help="Prompts, from the start of the split."
    )
    group.add_argument(
        "--kld_max_new_tokens", type=int, default=1024, help="Most tokens generated per prompt."
    )
    group.add_argument("--kld_generation_batch_size", type=int, default=64)
    group.add_argument(
        "--kld_top_k",
        type=int,
        default=2048,
        help="Tokens of the original model's distribution compared at each position.",
    )
    group.add_argument(
        "--kld_score_tokens",
        type=int,
        default=512,
        help="Evenly spaced positions scored per continuation; 0 scores every position.",
    )
    group.add_argument("--kld_seed", type=int, default=0)


def check_options(args, parser):
    """Reject ``--kld_*`` values that cannot be scored."""
    sizes = ("kld_num_examples", "kld_max_new_tokens", "kld_generation_batch_size", "kld_top_k")
    for name in sizes:
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be positive.")
    if args.kld_score_tokens < 0:
        parser.error("--kld_score_tokens must be non-negative.")


def max_context(config):
    """The most positions a model with this Hugging Face config attends over, if it says."""
    return getattr(getattr(config, "text_config", config), "max_position_embeddings", None)


def load_prompts(tokenizer, dataset, num_examples, max_new_tokens, context_limit=None):
    """Chat-template the ``messages`` of the first ``num_examples`` rows of the ``test`` split."""
    # Deferred, so that importing this module does not need `datasets`.
    from datasets import load_dataset

    rows = load_dataset(dataset, split="test")
    if num_examples > len(rows):
        raise ValueError(f"--kld_num_examples {num_examples} exceeds the {len(rows)} rows.")
    prompts = []
    for index, row in enumerate(rows.select(range(num_examples))):
        prompt = tokenizer.apply_chat_template(
            row["messages"], tokenize=True, add_generation_prompt=True, return_dict=False
        )
        # Truncating a prompt would score a different task, so refuse instead.
        if context_limit and len(prompt) + max_new_tokens > context_limit:
            raise ValueError(
                f"Prompt {index} has {len(prompt)} tokens; with --kld_max_new_tokens "
                f"{max_new_tokens} it exceeds the model's context of {context_limit}."
            )
        prompts.append(prompt)
    return prompts


def spaced_positions(length, count):
    """``count`` evenly spaced indices into ``range(length)``, both ends included."""
    take = min(length, count) if count else length
    return [0] if take == 1 else [i * (length - 1) // (take - 1) for i in range(take)]


def conditional_kl(log_p, q):
    """Mean KL(p || q) over positions, with ``q`` renormalized over the same top-k tokens as p.

    ``log_p`` holds the original model's renormalized top-k log-probabilities and ``q`` the
    other model's logits or log-probabilities for those tokens, both of shape (positions, top_k).
    """
    log_q = F.log_softmax(q.float(), dim=-1)
    return F.kl_div(log_q, log_p, log_target=True, reduction="sum") / log_p.shape[0]


def check_finite(kl):
    """Return ``kl``, refusing a non-finite score."""
    if not math.isfinite(kl):
        raise ValueError("Non-finite KL: the quantized model produced non-finite logits.")
    return kl
