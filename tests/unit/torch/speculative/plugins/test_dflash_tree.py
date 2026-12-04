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

"""CPU tests of the DFlash family's tree-decoding backend on tiny targets."""

import pytest
import torch

pytest.importorskip("transformers")
import transformers
from _test_utils.torch.speculative.dflash import get_dflash_config
from _test_utils.torch.speculative.tree import TREE, RandomHead
from _test_utils.torch.transformers_models import get_tiny_llama
from packaging.version import Version

import modelopt.torch.speculative as mtsp
from modelopt.torch.speculative.plugins.dflash_tree import DFlashTreeBackend
from modelopt.torch.speculative.tree_decoding import sample_and_match, tree_generate

# Each member's own draft settings, on top of the shared DFlash test config.
MEMBERS = {
    "dflash": {},
    "dflash2": {
        "projector_type": "dflash2",
        "conv_kernel_size": 2,
        "conv_group_size": 4,
        "selector_rank": 8,
        "selector_top_k": 5,
    },
    "lilicorr": {
        "projector_type": "lilicorr",
        "lilicorr_candidate_topk": 4,
        "lilicorr_hidden_size": 16,
        "lilicorr_factor_dim": 16,
        "lilicorr_num_layers": 1,
        "lilicorr_num_heads": 4,
        "lilicorr_mlp_ratio": 2.0,
        "lilicorr_logit_scale": 8.0,
        "lilicorr_vector_eps": 1.0e-4,
    },
    "dspark": {"projector_type": "dspark", "markov_rank": 16},
}
# From transformers 5.7, a multi-token forward on a cache continues linear-attention layers.
LINEAR_ATTENTION_CACHE = Version(transformers.__version__) >= Version("5.7")


def _converted(member, target=None):
    """``target`` (a tiny FP32 Llama by default) converted to the ``member`` drafter, in eval mode."""
    model = target or get_tiny_llama(dtype=torch.float32, num_hidden_layers=4)
    config = get_dflash_config(block_size=6)
    config["dflash_architecture_config"].update(MEMBERS[member])
    if member == "lilicorr":
        config.update(
            dflash_lilicorr_w_ce=0.25, dflash_lilicorr_w_margin=0.0, dflash_lilicorr_w_pen=0.25
        )
    mtsp.convert(model, [("dflash", config)])
    return model.eval()


def _tiny_qwen3_5():
    from _test_utils.torch.speculative.solospec import (
        get_tiny_solospec_qwen3_5,
        text_only_causal_lm,
    )

    return text_only_causal_lm(get_tiny_solospec_qwen3_5())


def _tiny_gemma4():
    from _test_utils.torch.speculative.solospec import get_tiny_solospec_gemma4, text_only_causal_lm

    return text_only_causal_lm(get_tiny_solospec_gemma4())


@torch.no_grad()
def _target_stream(model, prompt, length, seed, **sampling):
    """The target's own S&M samples, each from an uncached forward over the sequence so far."""
    tokens = prompt.tolist()
    for _ in range(length):
        logits = model(input_ids=torch.tensor([tokens])).logits[0, -1].float()
        key = torch.tensor(len(tokens) - 1)
        tokens.append(int(sample_and_match(logits, key, seed, **sampling)))
    return tokens[len(prompt) :]


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(None, id="llama"),
        pytest.param(
            _tiny_qwen3_5,
            id="qwen3_5",
            marks=pytest.mark.skipif(
                not LINEAR_ATTENTION_CACHE, reason="refused below transformers 5.7"
            ),
        ),
        pytest.param(_tiny_gemma4, id="gemma4"),
    ],
)
def test_tree_decoding_is_lossless(target):
    """On the target's own cache, of full-attention, sliding-window (beyond the window) or Gated
    DeltaNet layers, greedy trees decode the target's greedy completion and sampled trees of any
    scores its own S&M stream."""
    model = _converted("dflash", target and target())
    backend = DFlashTreeBackend(model)
    prompt = torch.randint(1, backend.vocab_size, (9,), generator=torch.Generator().manual_seed(0))
    greedy = tree_generate(backend, prompt, 24, seed=0, temperature=0, **TREE)
    assert greedy.tokens == _target_stream(model, prompt, 24, 0, temperature=0)
    want = _target_stream(model, prompt, 24, 3, temperature=1.0, top_p=0.95)
    blocks = list(greedy.block_tokens)
    for head in (None, RandomHead(TREE["candidates"], backend.max_depth)):
        out = tree_generate(
            backend, prompt, 24, seed=3, temperature=1.0, top_p=0.95, head=head, **TREE
        )
        assert out.tokens == want
        blocks += out.block_tokens
    assert max(blocks) >= 2


@pytest.mark.parametrize("member", ["dflash", "dflash2", "lilicorr"])
def test_drafts_the_members_rows(member):
    """Draft row d proposes the token d positions after the root, as the member's own draft does
    (which may propose MASK, which trees hold out), after the prefill and after a commit."""
    model = _converted(member)
    backend = DFlashTreeBackend(model)
    prompt = torch.randint(1, backend.vocab_size, (9,), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        root, own = model.pseudo_speculative_generate(prompt[None], steps=backend.max_depth)
        with backend.session(prompt) as first:
            assert int(first.argmax()) == int(root)
            lp, _ = backend.draft(int(root), backend.max_depth)
            drafts = [(lp, own[0])]
            # Then the draft also reads the features of the committed root and token.
            committed = [int(root), int(lp[0].argmax())]
            backend.verify([committed])
            backend.commit(0, 2)
            context = torch.cat([prompt, torch.tensor(committed)])
            root, own = model.pseudo_speculative_generate(context[None], steps=backend.max_depth)
            drafts.append((backend.draft(int(root), backend.max_depth)[0], own[0]))
    for lp, own in drafts:
        kept = own != model.mask_token_id
        assert kept.sum() >= 2
        assert torch.equal(lp.argmax(-1)[kept], own[kept])


def test_refuses_members_with_a_head_on_the_rows():
    model = _converted("dspark")
    with pytest.raises(NotImplementedError):
        DFlashTreeBackend(model)


@pytest.mark.skipif(LINEAR_ATTENTION_CACHE, reason="decodes from transformers 5.7")
def test_refuses_linear_attention_before_transformers_5_7():
    model = _converted("dflash", _tiny_qwen3_5())
    with pytest.raises(RuntimeError):
        DFlashTreeBackend(model)
