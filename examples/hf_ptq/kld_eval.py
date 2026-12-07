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

"""Prompts, options and score of the conditional top-k KL evaluation.

The conditional top-k KL compares a quantized model with the model it was quantized from, on that
model's greedy continuations of chat prompts: at evenly spaced positions, KL(original || quantized)
in nats with both distributions renormalized over the original model's top-k tokens, averaged
within each prompt and then across prompts. Probability the quantized model moves outside the
top-k set does not count. ``kld_eval_vllm.py`` computes it with both models run in vLLM.

For ``hf_ptq.py --kld_eval``, ``generate_continuations`` and ``collect_reference`` run on the
original model before calibration and keep, in host memory, its greedy continuations and its top-k
log-probabilities at the scored positions; ``score`` runs on the quantized model before export.
An AutoQuantize search that scores with the conditional top-k KL reuses the continuations.
"""

import inspect
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import GenerationConfig


@dataclass
class _Sample:
    prompt: list[int]
    continuation: list[int]
    positions: list[int]
    ids: torch.Tensor  # int32 (positions, top_k): the original model's most likely tokens
    log_p: torch.Tensor  # float32 (positions, top_k): their log-probabilities, renormalized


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
        raise ValueError(f"{num_examples} prompts asked for; {dataset} has {len(rows)}.")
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


# no_grad, not inference_mode: buffers a forward caches (e.g. rotary tables) must stay usable by
# calibration methods that backpropagate.
@torch.no_grad()
def generate_continuations(
    model, prompts, *, pad_token_id, max_new_tokens, generation_batch_size, seed
):
    """The original model's greedy continuation of each prompt, up to and including its EOS."""
    model.eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [] if eos is None else [eos])
    # One plain greedy continuation per prompt, whatever the model's generation config sets: no
    # beams, sampling or logits processors such as repetition_penalty. Only EOS carries over.
    generation = GenerationConfig(
        do_sample=False,
        num_beams=1,
        num_return_sequences=1,
        return_dict_in_generate=False,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos,
        pad_token_id=pad_token_id,
    )
    continuations = []
    devices = list(range(torch.cuda.device_count()))
    # Fork the RNG so the seed does not change what calibration draws next.
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for start in range(0, len(prompts), generation_batch_size):
            batch = prompts[start : start + generation_batch_size]
            for tokens in _generate(model, batch, generation, pad_token_id):
                end = next((i + 1 for i, t in enumerate(tokens) if t in eos_ids), len(tokens))
                continuations.append(tokens[:end])
    return continuations


@torch.no_grad()
def collect_reference(model, prompts, continuations, *, top_k, score_tokens):
    """Keep the original model's top-k log-probabilities at the scored positions."""
    model.eval()
    reference = []
    for prompt, continuation in zip(prompts, continuations, strict=True):
        positions = spaced_positions(len(continuation), score_tokens)
        logits = _logits(model, prompt, continuation, positions)
        values, ids = logits.topk(min(top_k, logits.shape[-1]), dim=-1)
        reference.append(
            _Sample(
                prompt,
                continuation,
                positions,
                ids.to("cpu", torch.int32),
                F.log_softmax(values.float(), dim=-1).cpu(),
            )
        )
        del logits, values, ids
    return reference


@torch.no_grad()
def score(model, reference):
    """Return the mean conditional top-k KL(original || model) in nats over the reference's prompts."""
    model.eval()
    total = torch.zeros((), dtype=torch.float32)
    for sample in reference:
        logits = _logits(model, sample.prompt, sample.continuation, sample.positions)
        ids = sample.ids.to(logits.device, torch.long)
        # Gather before upcasting: a float32 copy of the full-vocabulary rows is not needed.
        kl = conditional_kl(sample.log_p.to(logits.device), logits.gather(-1, ids))
        # Accumulate on the logits' device; one host sync at the end, not one per prompt.
        total = total.to(kl.device) + kl
        del logits
    return check_finite((total / len(reference)).item())


def _generate(model, prompts, generation, pad_token_id):
    """Greedy continuations of left-padded prompts, as token lists without the prompt."""
    device = model.get_input_embeddings().weight.device
    width = max(len(p) for p in prompts)
    input_ids = torch.full((len(prompts), width), pad_token_id, device=device)
    attention_mask = torch.zeros_like(input_ids)
    for row, prompt in enumerate(prompts):
        input_ids[row, width - len(prompt) :] = torch.tensor(prompt, device=device)
        attention_mask[row, width - len(prompt) :] = 1
    # generate() fills every option left unset in `generation` from model.generation_config, so
    # swap that out for the call; otherwise the shipped logits processors would still apply.
    shipped = model.generation_config
    model.generation_config = generation
    try:
        sequences = model.generate(
            input_ids=input_ids, attention_mask=attention_mask, generation_config=generation
        )
    finally:
        model.generation_config = shipped
    # The caller pairs rows with prompts by position, so anything else would mispair silently.
    if not isinstance(sequences, torch.Tensor) or sequences.shape[0] != len(prompts):
        raise RuntimeError(
            f"generate returned {type(sequences).__name__} of shape "
            f"{tuple(getattr(sequences, 'shape', ()))} for {len(prompts)} prompts; "
            "--kld_eval needs one greedy continuation per prompt."
        )
    return sequences[:, width:].tolist()


def _logits(model, prompt, continuation, positions):
    """Logits that predict ``continuation[p]`` for each ``p`` in ``positions``, unpadded."""
    device = model.get_input_embeddings().weight.device
    input_ids = torch.tensor([prompt + continuation[:-1]], device=device)
    kwargs = {}
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        kwargs["logits_to_keep"] = len(continuation)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits[0, -len(continuation) :]
    return logits[torch.tensor(positions, device=logits.device)]
