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

"""GPU tests for the SoloSpec draft engine: the families' CUDA kernels and packed flash attention."""

import pytest
import torch
import transformers
from _test_utils.torch.speculative.solospec import (
    ANCHORS,
    BLOCK_LEN,
    SEQ_LEN,
    TINY_FAMILY_MODELS,
    true_rows,
)
from packaging.version import Version
from transformers import DynamicCache

from modelopt.torch.speculative.plugins import solospec_draft
from modelopt.torch.speculative.plugins.solospec_draft import (
    MIN_TRANSFORMERS_VERSION,
    clean_pass,
    draft_forward,
)
from modelopt.torch.speculative.plugins.solospec_families import family_of
from modelopt.torch.speculative.plugins.solospec_lora import inject_lora, set_lora_enabled

pytestmark = pytest.mark.skipif(
    Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION),
    reason=f"SoloSpec needs transformers>={MIN_TRANSFORMERS_VERSION}",
)


def _rel(got, want):
    return ((got.float() - want.float()).norm() / want.float().norm()).item()


def _chunked_prefill(model, input_ids, anchor):
    """transformers' own rows of the block at ``anchor``: its prefix, then the block from the cache."""
    cache = DynamicCache(config=model.config.get_text_config(decoder=True))
    for start, end in ((0, anchor), (anchor, anchor + BLOCK_LEN)):
        out = model.get_decoder()(
            input_ids=input_ids[:, start:end],
            past_key_values=cache,
            position_ids=torch.arange(start, end, device=input_ids.device)[None],
            use_cache=True,
        )
    return out.last_hidden_state[0]


# In FP32 the attention families run the CPU tests' masked path; these run the recurrent kernels.
@pytest.mark.parametrize("family", ["nemotron_h", "qwen3_5"])
def test_causal_draft_reproduces_the_verifier(family):
    """With LoRA off, the causal draft of the true tokens is the verifier with the CUDA kernels in
    FP32: held to a few times the distance of transformers' chunked prefill, which runs the same
    kernels from a cached state, and to 5e-4."""
    model = TINY_FAMILY_MODELS[family]().cuda()
    torch.manual_seed(0)
    input_ids = torch.randint(4, 32, (1, SEQ_LEN), device="cuda")
    anchors = torch.tensor(ANCHORS, device="cuda")
    with torch.no_grad():
        full = model.get_decoder()(input_ids).last_hidden_state[0]
        chunked = torch.stack([_chunked_prefill(model, input_ids, a) for a in ANCHORS])
        ctx = clean_pass(model, input_ids, anchors, family_of(model.config).recurrent)
        got = draft_forward(model, ctx, true_rows(model, input_ids, anchors), causal=True)
    want = torch.stack([full[a : a + BLOCK_LEN] for a in ANCHORS])
    # The floor is FP32 rounding, should the prefill match the forward bit for bit.
    assert _rel(got, want) <= min(max(4 * _rel(chunked, want), 1e-5), 5e-4)


def _lora_model(family, **text_config):
    model = TINY_FAMILY_MODELS[family](dtype=torch.bfloat16, **text_config).cuda()
    inject_lora(model, family_of(model.config).lora_target_modules, rank=4, alpha=8)
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(std=0.1)
    return model.train()


# Gemma-4's and Qwen3.5-MoE's attention are those of the dense Gemma-4 and Qwen3.5. Gemma-4 also
# with its real global head dim of 512, past flash attention's 256: those layers keep their masks
# while the sliding ones pack.
_FAMILIES = ("nemotron_h", "qwen3", "qwen3_5", "gemma4_dense")
_CASES = {family: (family, {}, None) for family in _FAMILIES}
_CASES["gemma4_global512"] = ("gemma4", {"global_head_dim": 512}, {"sliding_attention"})


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("case", sorted(_CASES))
def test_packed_attention_matches_the_masks(case, causal, monkeypatch):
    """Packed windows give the masked path's rows and gradients, in a right-padded batch whose
    windows include rows past the end of their sequence."""
    family, text_config, packed_types = _CASES[case]
    model = _lora_model(family, **text_config)
    torch.manual_seed(1)
    sequences = [torch.randint(19, 32, (SEQ_LEN,)), torch.randint(19, 32, (SEQ_LEN - 9,))]
    batch = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True).cuda()
    anchors = torch.tensor([5, 13, 22, SEQ_LEN - 3, 4, 13, SEQ_LEN - 11]).cuda()
    sequence = torch.tensor([0, 0, 0, 0, 1, 1, 1]).cuda()
    lengths = torch.tensor([len(s) for s in sequences]).cuda()
    valid_rows = (lengths[sequence] - anchors).clamp(max=BLOCK_LEN)
    set_lora_enabled(model, False)
    ctx = clean_pass(model, batch, anchors, family_of(model.config).recurrent, sequence, lengths)
    rows = model.get_input_embeddings()(torch.randint(19, 32, (len(anchors), BLOCK_LEN)).cuda())
    config = model.config.get_text_config(decoder=True)
    attention_types = {config.layer_types[i] for i in ctx.keys}
    assert solospec_draft._packed_types(config, "sdpa", ctx, rows) == (
        packed_types or attention_types
    )
    set_lora_enabled(model, not causal)
    valid = torch.arange(BLOCK_LEN).cuda()[None, :] < valid_rows[:, None]
    # A fixed projection of the rows: their mean square, which the final norm keeps near 1, would
    # leave gradients of rounding only.
    torch.manual_seed(2)
    weight = torch.randn(int(valid.sum()), rows.shape[-1], device="cuda")

    results = {}
    for packed in (True, False):
        if not packed:
            monkeypatch.setattr(solospec_draft, "_packed_types", lambda *args: frozenset())
        model.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(not causal):
            out = draft_forward(model, ctx, rows, causal=causal, valid_rows=valid_rows)
            if not causal:
                (out[valid].float() * weight).sum().backward()
        grads = [p.grad.clone() for p in model.parameters() if p.requires_grad and not causal]
        results[packed] = (out[valid].detach(), grads)
    # Two attention kernels in BF16: the rows and gradients agree to its precision, not bitwise.
    assert _rel(results[True][0], results[False][0]) < 2e-2
    if not causal:
        got, want = (torch.cat([g.flatten() for g in results[p][1]]) for p in (True, False))
        assert _rel(got, want) < 2e-2
