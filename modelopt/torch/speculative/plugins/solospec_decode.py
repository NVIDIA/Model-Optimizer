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

"""SoloSpec decoding of one sequence: the reference for measuring a drafter's acceptance length.

Each step drafts a block with the LoRA on and verifies it with the LoRA off, as the training passes
do: row 0 holds the pending token, the verifier's last choice, and the other rows MASK or the soft
carry of the last verify. The verifier commits the pending token and the longest prefix of proposals
it accepts, and its own token after them becomes the next pending one. So the completion is the
verifier's: at temperature 0 its greedy decode, otherwise a sample of its (truncated) distribution.
The verifier's context grows by the committed rows only: their K/V and recurrent states, from the
verify pass.
"""

from contextlib import nullcontext
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from .hf_solospec import HFSoloSpecModel, _fp32_logits_fn
from .solospec_draft import clean_pass
from .solospec_lora import set_lora_enabled

__all__ = ["SoloSpecGeneration", "solospec_generate"]


@dataclass
class SoloSpecGeneration:
    """A completion and how many of its tokens each draft-verify step committed."""

    tokens: list[int]  # the completion, without its stop token
    # Per step: the pending token and the accepted proposals, cut at the stop token or the length
    # limit. They add up to the completion.
    block_tokens: list[int]

    @property
    def acceptance_length(self) -> float:
        """Tokens per draft-verify step."""
        return len(self.tokens) / max(len(self.block_tokens), 1)


def truncate_probs(probs: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """``probs`` [..., vocab] cut to their top ``top_k`` (ties kept) and nucleus ``top_p``, renormalized.

    The nucleus keeps the most probable tokens up to the first one that takes the kept probability
    to ``top_p``. As in the authors' evaluator, it measures the probabilities left by top-k without
    renormalizing them. ``top_k`` 0 and ``top_p`` 1 cut nothing.
    """
    kept = probs
    if 0 < top_k < probs.shape[-1]:
        kept = kept.masked_fill(kept < kept.topk(top_k, dim=-1).values[..., -1:], 0)
    if top_p < 1:
        ranked, order = kept.sort(dim=-1, descending=True)
        before = F.pad(ranked.cumsum(-1)[..., :-1], (1, 0))
        kept = kept.scatter(-1, order, ranked.masked_fill(before >= top_p, 0))
    return kept / kept.sum(-1, keepdim=True)


def _accept_greedy(proposals: torch.Tensor, verifier_logits: torch.Tensor) -> tuple[int, int]:
    """The proposals [n] the verifier also chooses, and its own token after them.

    Row j of ``verifier_logits`` [n + 1, vocab] predicts proposal j.
    """
    choices = verifier_logits.argmax(-1)
    accepted = int((proposals == choices[:-1]).long().cumprod(0).sum())
    return accepted, int(choices[accepted])


def _accept_sampled(proposals, p, q, generator) -> tuple[int, int]:
    """Speculative sampling: the proposals [n] the verifier keeps, and its token after them.

    Proposal j, drawn from ``q[j]``, is kept with probability ``min(1, p[j] / q[j])`` at its token
    while every one before it is. ``p`` [n + 1, vocab] holds the verifier's distributions, row j
    predicting proposal j. The token after the kept ones comes from the residual ``max(p - q, 0)``
    at the first rejected row, else from ``p``'s last row.
    """
    n = len(proposals)
    px = p[:-1].gather(-1, proposals[:, None]).squeeze(-1)
    qx = q.gather(-1, proposals[:, None]).squeeze(-1)
    u = torch.rand(n, generator=generator, device=p.device)
    accepted = int((u < (px / qx).clamp(max=1)).long().cumprod(0).sum())
    probs = p[n] if accepted == n else (p[accepted] - q[accepted]).clamp(min=0)
    if probs.sum() <= 0:  # p equals q at that row: nothing to correct
        probs = p[accepted]
    return accepted, int(torch.multinomial(probs, 1, generator=generator))


@torch.no_grad()
def solospec_generate(
    model: HFSoloSpecModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    stop_token_ids: tuple[int, ...] = (),
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> SoloSpecGeneration:
    """Complete the prompt ``input_ids`` [S] by SoloSpec decoding with the converted ``model``.

    Stops after ``max_new_tokens`` tokens or before one of ``stop_token_ids``. Temperature 0 decodes
    greedily; otherwise the verifier samples its distribution at ``temperature``, cut by
    :func:`truncate_probs` to ``top_k`` and ``top_p``, and the drafter proposes from its own
    distribution, cut alike; ``generator``, on the model's device, draws. The model drafts as
    converted (its draft routing and weights), and ends as the verifier.
    """
    if not isinstance(model, HFSoloSpecModel):
        raise TypeError(
            f"solospec_generate needs a model converted to SoloSpec, not a {type(model).__name__}: "
            'run mtsp.convert(model, [("solospec", config)]) first.'
        )
    if input_ids.dim() != 1 or not len(input_ids):
        raise ValueError("solospec_generate takes one non-empty prompt [S].")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be at least 1, not {max_new_tokens}.")
    if temperature < 0 or top_k < 0 or not 0 < top_p <= 1:
        raise ValueError(
            f"Needs temperature >= 0, top_k >= 0 and 0 < top_p <= 1, not {temperature}, {top_k} "
            f"and {top_p}."
        )
    sampling = temperature > 0
    vocab = model.get_output_embeddings().weight.shape[0]
    device = model.get_input_embeddings().weight.device
    input_ids = input_ids.to(device)
    mask_col = torch.arange(vocab, device=device) == model.solospec_mask_token_id
    stops = set(stop_token_ids)

    def cut(logits):  # the distribution sampling draws from
        return truncate_probs(F.softmax(logits / temperature, -1), top_k, top_p)

    serving = model._solospec_family.serving_context
    tokens: list[int] = []
    block_tokens: list[int] = []
    try:
        with serving(model) if serving else nullcontext():
            to_logits = _fp32_logits_fn(model)
            to_draft_logits = to_logits
            if model._solospec_draft_weights is not None:
                to_draft_logits = _fp32_logits_fn(model, draft=True)
            set_lora_enabled(model, False)
            prompt = len(input_ids)
            ctx = clean_pass(
                model,
                input_ids[None],
                torch.tensor([prompt], device=device),
                model._solospec_family.recurrent,
            )
            first = to_logits(ctx.hidden[0, -1])
            pending = int(
                torch.multinomial(cut(first), 1, generator=generator)
                if sampling
                else first.argmax()
            )
            carry = None
            while True:
                if pending in stops:  # the step that chose it commits nothing more
                    block_tokens.append(0)
                    break
                hidden = model._draft(ctx, torch.tensor([pending], device=device), carry)
                draft_logits = to_draft_logits(hidden[0, 1:]).masked_fill(mask_col, -1e4)
                if sampling:
                    q = cut(draft_logits)
                    proposals = torch.multinomial(q, 1, generator=generator).squeeze(-1)
                else:
                    proposals = draft_logits.argmax(-1)
                block = torch.cat([proposals.new_tensor([pending]), proposals])
                block_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                verified, inputs = model._verify_block(ctx, block[None], block_kv=block_kv)
                verifier_logits = to_logits(verified[0])
                if sampling:
                    p = cut(verifier_logits)
                    accepted, bonus = _accept_sampled(proposals, p, q, generator)
                else:
                    accepted, bonus = _accept_greedy(proposals, verifier_logits)

                committed = accepted + 1
                new = block[:committed].tolist()
                stopped = next((k for k, token in enumerate(new) if token in stops), None)
                kept = new[:stopped][: max_new_tokens - len(tokens)]
                tokens += kept
                block_tokens.append(len(kept))
                if stopped is not None or len(tokens) >= max_new_tokens:
                    break
                ctx, carry = model._next_windows(
                    ctx, verifier_logits[None], inputs, torch.tensor([committed], device=device)
                )
                ctx = replace(
                    ctx,
                    keys={
                        i: torch.cat([k, block_kv[i][0][:, :, :committed]], -2)
                        for i, k in ctx.keys.items()
                    },
                    values={
                        i: torch.cat([v, block_kv[i][1][:, :, :committed]], -2)
                        for i, v in ctx.values.items()
                    },
                )
                pending = bonus
    finally:
        # At rest the model is the verifier.
        set_lora_enabled(model, False)
    return SoloSpecGeneration(tokens=tokens, block_tokens=block_tokens)
