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

"""CPU tests for SoloSpec decoding on tiny models."""

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")
import transformers
from _test_utils.torch.speculative.solospec import TINY_FAMILY_MODELS
from packaging.version import Version

import modelopt.torch.speculative as mtsp
from modelopt.torch.speculative.plugins.solospec_decode import (
    _accept_sampled,
    solospec_generate,
    truncate_probs,
)
from modelopt.torch.speculative.plugins.solospec_draft import MIN_TRANSFORMERS_VERSION
from modelopt.torch.speculative.plugins.solospec_lora import set_lora_enabled

pytestmark = pytest.mark.skipif(
    Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION),
    reason=f"SoloSpec needs transformers>={MIN_TRANSFORMERS_VERSION}",
)

NEW_TOKENS = 40


def _convert(model, seed=100, **config):
    config = {
        "solospec_lora_rank": 4,
        "solospec_lora_alpha": 8,
        "solospec_mask_token_id": 18,
        "solospec_block_len": 6,
        **config,
    }
    mtsp.convert(model, [("solospec", config)])
    # A small adapter: the drafter now and then proposes several of the verifier's tokens.
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(std=0.05)
    return model


def _prompt(seed):
    torch.manual_seed(seed)
    return torch.randint(19, 32, (9 + seed,))


@torch.no_grad()
def _greedy(model, prompt, n=NEW_TOKENS):
    """The verifier's greedy decode, by full forwards."""
    set_lora_enabled(model, False)
    ids = prompt
    for _ in range(n):
        ids = torch.cat([ids, model(ids[None]).logits[0, -1].argmax()[None]])
    return ids[len(prompt) :].tolist()


# Draft routing and weights as the recipes set them, on the families that take them.
DRAFT_SETTINGS = {
    "gemma4": {"solospec_draft_moe_topk": 1, "solospec_draft_weight_quant": "nvfp4"},
    "qwen3_5_moe": {"solospec_draft_moe_shared_topk": 2},
}


# Both advances of recurrent states, sliding and global layers, and every draft option.
@pytest.mark.parametrize("family", ["gemma4", "nemotron_h", "qwen3_5_moe"])
def test_steps_are_the_training_passes_over_the_completion(family, monkeypatch):
    """Each step drafts and verifies as the training pass at the same point of the completion."""
    model = _convert(
        TINY_FAMILY_MODELS[family](), solospec_passes=5, **DRAFT_SETTINGS.get(family, {})
    )
    prompt = _prompt(0)
    drafts, blocks = [], []
    draft, verify = model._draft, model._verify_block

    def record_draft(*args, **kwargs):
        drafts.append(draft(*args, **kwargs))
        return drafts[-1]

    def record_verify(ctx, block, *args, **kwargs):
        blocks.append(block.clone())
        return verify(ctx, block, *args, **kwargs)

    monkeypatch.setattr(model, "_draft", record_draft)
    monkeypatch.setattr(model, "_verify_block", record_verify)
    out = solospec_generate(model, prompt, NEW_TOKENS)
    decoded = drafts[:], blocks[:]
    drafts.clear()
    blocks.clear()
    with torch.no_grad():
        sequence = torch.cat([prompt, torch.tensor(out.tokens)])
        model(input_ids=sequence[None], anchors=torch.tensor([[len(prompt)]]))
    # Training verifies after every pass but the last.
    assert (len(drafts), len(blocks)) == (5, 4)
    for got, want in zip(drafts, decoded[0]):
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
    for got, want in zip(blocks, decoded[1]):
        assert torch.equal(got, want)


@pytest.mark.parametrize("family", ["gemma4_dense", "nemotron_h"])
def test_greedy_decoding_is_the_verifiers_cut_at_stop_tokens_or_length(family):
    """At temperature 0, or sampling a top-1 cut, the completion is the verifier's greedy decode,
    cut before a stop token or at the length limit, as the authors count the steps."""
    model = _convert(TINY_FAMILY_MODELS[family]())
    prompt = _prompt(2)
    greedy = _greedy(model, prompt)
    full = solospec_generate(model, prompt, NEW_TOKENS)
    assert full.tokens == greedy
    # A high temperature would show any draw from an uncut distribution.
    sampled = solospec_generate(model, prompt, NEW_TOKENS, temperature=5.0, top_k=1)
    assert (sampled.tokens, sampled.block_tokens) == (full.tokens, full.block_tokens)
    # A token first met inside a step that commits several: the stop cuts that step.
    starts = [sum(full.block_tokens[:s]) for s in range(len(full.block_tokens))]
    step, k = next(
        (s, i)
        for s, start in enumerate(starts)
        for i in range(start + 1, start + full.block_tokens[s])
        if greedy[i] not in greedy[:i]
    )
    out = solospec_generate(model, prompt, NEW_TOKENS, stop_token_ids=(greedy[k], 99))
    cut = (greedy[:k], [*full.block_tokens[:step], k - starts[step]])
    limited = solospec_generate(model, prompt, k)  # a length limit cuts that step alike
    assert (out.tokens, out.block_tokens) == cut == (limited.tokens, limited.block_tokens)

    # A step's pending token, the verifier's token after the last step, is a stop token: that step
    # commits nothing but counts, as the authors count it.
    step = next(s for s in range(1, len(starts)) if greedy[starts[s]] not in greedy[: starts[s]])
    out = solospec_generate(model, prompt, NEW_TOKENS, stop_token_ids=(greedy[starts[step]],))
    assert out.tokens == greedy[: starts[step]]
    assert out.block_tokens == [*full.block_tokens[:step], 0]


def _authors_truncate(p, top_k, top_p):
    """The authors' evaluator's truncation of one distribution."""
    p = p.clone()
    if 0 < top_k < len(p):
        kth = torch.topk(p, top_k).values[-1]
        p = torch.where(p < kth, torch.zeros_like(p), p)
    if top_p < 1:
        order = torch.argsort(p, descending=True)
        cum = torch.cumsum(p[order], dim=-1)
        cut = int(torch.searchsorted(cum, torch.tensor(top_p)))
        p[order[cut + 1 :]] = 0
    return p / p.sum()


@pytest.mark.parametrize(("top_k", "top_p"), [(0, 1.0), (5, 1.0), (0, 0.6), (5, 0.6), (20, 0.95)])
def test_truncation_is_the_authors(top_k, top_p):
    torch.manual_seed(0)
    probs = torch.softmax(torch.randn(50, 32) * 2, -1)
    probs[0] = torch.tensor([0.3, 0.3, 0.2, 0.2, *([0.0] * 28)])  # ties at the top-k cut
    got = truncate_probs(probs, top_k, top_p)
    want = torch.stack([_authors_truncate(p, top_k, top_p) for p in probs])
    torch.testing.assert_close(got, want)


def test_speculative_sampling_draws_the_verifiers_distribution():
    """Whatever the drafter proposes, the token after the pending one follows the verifier."""
    gen = torch.Generator().manual_seed(0)
    p = torch.tensor([[0.5, 0.3, 0.2, 0.0], [0.1, 0.2, 0.3, 0.4]])
    q = torch.tensor([[0.1, 0.1, 0.4, 0.4]])
    counts = torch.zeros(4)
    trials = 2000
    for _ in range(trials):
        proposal = torch.multinomial(q[0], 1, generator=gen)
        accepted, bonus = _accept_sampled(proposal, p, q, gen)
        counts[int(proposal) if accepted else bonus] += 1
    torch.testing.assert_close(counts / trials, p[0], atol=0.05, rtol=0)
