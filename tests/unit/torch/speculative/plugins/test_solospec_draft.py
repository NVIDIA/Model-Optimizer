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

"""CPU tests for the SoloSpec draft engine on a tiny model of every family."""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("transformers")
import transformers
from _test_utils.torch.speculative.solospec import (
    ANCHORS,
    BLOCK_LEN,
    MASK_ID,
    SEQ_LEN,
    TINY_FAMILY_MODELS,
    get_tiny_solospec_gemma4,
    get_tiny_solospec_qwen3,
    true_rows,
)
from packaging.version import Version
from transformers.models.nemotron_h import modeling_nemotron_h

from modelopt.torch.models.nemotron_h import modeling_solospec
from modelopt.torch.speculative.plugins.solospec_draft import (
    MIN_TRANSFORMERS_VERSION,
    DraftWeights,
    MixerInputRecorder,
    clean_pass,
    draft_forward,
    nvfp4_fake_quant,
    recurrent_mixers,
)
from modelopt.torch.speculative.plugins.solospec_families import family_of

pytestmark = pytest.mark.skipif(
    Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION),
    reason=f"SoloSpec needs transformers>={MIN_TRANSFORMERS_VERSION}",
)


@pytest.fixture(params=sorted(TINY_FAMILY_MODELS))
def model(request):
    return TINY_FAMILY_MODELS[request.param]()


@pytest.fixture
def input_ids():
    torch.manual_seed(0)
    return torch.randint(4, 32, (1, SEQ_LEN))


@pytest.mark.parametrize("attn_implementation", ["sdpa", "eager"])
def test_causal_draft_reproduces_verifier(model, input_ids, attn_implementation):
    """With LoRA off, true tokens and a causal block, each window's draft pass is its sequence's
    verifier, in a right-padded batch. Eager attention adds the masks to its scores."""
    model.set_attn_implementation(attn_implementation)
    torch.manual_seed(1)
    sequences = [input_ids[0], torch.randint(4, 32, (SEQ_LEN - 9,))]
    batch = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    # Anchor 13 is in both sequences.
    anchors, sequence = torch.tensor([*ANCHORS, 4, 13, 20]), torch.tensor([0, 0, 0, 0, 1, 1, 1])
    lengths = torch.tensor([len(s) for s in sequences])
    calls = []
    hook = model.get_decoder().register_forward_pre_hook(lambda *_: calls.append(1))
    ctx = clean_pass(model, batch, anchors, None, sequence, lengths)
    hook.remove()
    # One forward, unless recurrent states are read at the anchors.
    assert (len(calls) > 1) == bool(ctx.recurrent)
    rows = model.get_input_embeddings()(
        batch[sequence[:, None], anchors[:, None] + torch.arange(BLOCK_LEN)]
    )
    out = draft_forward(model, ctx, rows, causal=True)
    alone = [model.get_decoder()(s[None]).last_hidden_state[0] for s in sequences]
    for b, s in enumerate(sequences):
        torch.testing.assert_close(ctx.hidden[b, : len(s)], alone[b], atol=1e-4, rtol=1e-4)
    for a, b, got in zip(anchors.tolist(), sequence.tolist(), out):
        torch.testing.assert_close(got, alone[b][a : a + BLOCK_LEN], atol=1e-4, rtol=1e-4)


def test_rows_past_the_sequence_stay_invisible(model, input_ids):
    """Rows at or past a window's valid rows are padding: changing them moves no other row."""
    ctx = clean_pass(model, input_ids, torch.tensor(ANCHORS))
    rows = true_rows(model, input_ids, ctx.anchors)
    valid_rows = torch.tensor([BLOCK_LEN, 2, BLOCK_LEN, 4])
    padded = rows.clone()
    padded[1, 2:] = padded[3, 4:] = model.get_input_embeddings()(torch.tensor(MASK_ID))
    base = draft_forward(model, ctx, rows, valid_rows=valid_rows)
    moved = draft_forward(model, ctx, padded, valid_rows=valid_rows)
    for w, n in enumerate(valid_rows.tolist()):
        torch.testing.assert_close(moved[w, :n], base[w, :n], atol=1e-5, rtol=1e-5)
    # Without valid_rows, draft rows see the changed rows.
    unmasked = draft_forward(model, ctx, padded) - draft_forward(model, ctx, rows)
    assert unmasked[1, :2].abs().max() > 1e-4


def test_sliding_window_layers_read_their_part_of_the_prefix(input_ids):
    """Draft rows read the sliding-window layers' prefix keys up to sliding_window back."""
    model = get_tiny_solospec_gemma4()
    config = model.config.get_text_config(decoder=True)
    span, anchor = config.sliding_window, ANCHORS[2]
    ctx = clean_pass(model, input_ids, torch.tensor([anchor]))
    rows = true_rows(model, input_ids, ctx.anchors)

    def reads(position):
        keys = dict(ctx.keys)
        for i, layer_type in enumerate(config.layer_types):
            if layer_type == "sliding_attention":
                keys[i] = keys[i].clone()
                keys[i][..., position, :] += 1.0
        moved = draft_forward(model, replace(ctx, keys=keys), rows)
        return not torch.allclose(moved, draft_forward(model, ctx, rows))

    assert reads(anchor - span) and not reads(anchor - span - 1)


def test_draft_forward_refuses_a_recurrent_layer_without_its_state(input_ids):
    """A fresh state would draft the layer as if its prefix were empty."""
    model = TINY_FAMILY_MODELS["nemotron_h"]()
    ctx = clean_pass(model, input_ids, torch.tensor(ANCHORS))
    rows = true_rows(model, input_ids, ctx.anchors)
    for i in ctx.conv:
        conv = {j: state for j, state in ctx.conv.items() if j != i}
        with pytest.raises(ValueError, match=f"no recurrent state of layer {i}"):
            draft_forward(model, replace(ctx, conv=conv), rows)


def test_draft_forward_refuses_attention_without_arbitrary_masks(input_ids):
    """Checked on every call: the attention implementation can change after convert."""
    # The wrapper's model config is not the text config, which the check must read.
    model = get_tiny_solospec_gemma4()
    ctx = clean_pass(model, input_ids, torch.tensor(ANCHORS))
    model.config.get_text_config(decoder=True)._attn_implementation = "flash_attention_2"
    rows = model.get_input_embeddings()(torch.full((len(ANCHORS), BLOCK_LEN), MASK_ID))
    with pytest.raises(ValueError, match="arbitrary attention mask"):
        draft_forward(model, ctx, rows)


@pytest.mark.parametrize("runtime", ["hub_kernels", "old_transformers"])
def test_clean_pass_refuses_unsupported_runtime(model, input_ids, monkeypatch, runtime):
    """Reject unsupported runtimes at the clean-pass entry, before constructing a cache."""
    if runtime == "old_transformers":
        monkeypatch.setattr(transformers, "__version__", "5.17.0")
        error, match = RuntimeError, "SoloSpec needs transformers"
    else:
        monkeypatch.setattr(type(model), "use_kernels", property(lambda self: True))
        error, match = ValueError, "use_kernels"
    with pytest.raises(error, match=match):
        clean_pass(model, input_ids, torch.tensor(ANCHORS))



def test_clean_pass_refuses_cast_rope(input_ids):
    """Casting RoPE frequencies to BF16 loses precision needed by the draft pass."""
    model = get_tiny_solospec_qwen3().to(torch.bfloat16)
    with pytest.raises(ValueError, match="RoPE frequencies"):
        clean_pass(model, input_ids, torch.tensor(ANCHORS))


@pytest.mark.parametrize("chunk", [3, 8, 128])
def test_one_forward_clean_pass_matches_the_segmented_one(input_ids, chunk, monkeypatch):
    """NemotronH's closed-form anchor states let one forward replace the segments that end at the
    anchors. Small chunks put anchors at chunk starts (39 with 3) and after several whole chunks."""
    monkeypatch.setattr(modeling_solospec, "STATE_CHUNK", chunk)
    model = TINY_FAMILY_MODELS["nemotron_h"]()
    # A batch of two sequences, the second shorter and right-padded.
    torch.manual_seed(1)
    batch = torch.cat([input_ids, torch.randint(4, 32, (1, SEQ_LEN))])
    lengths = torch.tensor([SEQ_LEN, SEQ_LEN - 9])
    # Also anchors within the conv kernel and at the end of each sequence.
    anchors = torch.tensor([1, 2, 5, 13, 22, SEQ_LEN - 1, SEQ_LEN, 3, 13, SEQ_LEN - 9])
    sequence = torch.tensor([0] * 7 + [1] * 3)
    calls = []
    hook = model.get_decoder().register_forward_pre_hook(lambda *_: calls.append(1))
    one = clean_pass(model, batch, anchors, family_of(model.config).recurrent, sequence, lengths)
    hook.remove()
    segmented = clean_pass(model, batch, anchors, None, sequence, lengths)
    assert len(calls) == 1 and not any(m._forward_pre_hooks for m in model.modules())
    torch.testing.assert_close(one.hidden, segmented.hidden, atol=1e-5, rtol=1e-5)
    for name in ("keys", "values", "conv", "recurrent"):
        ours, theirs = getattr(one, name), getattr(segmented, name)
        assert ours.keys() == theirs.keys()
        for i in ours:
            torch.testing.assert_close(ours[i], theirs[i], atol=1e-5, rtol=1e-5)


def test_match_serving_dt_limit(input_ids):
    """match_serving_dt_limit drops the clamp that transformers' NemotronH scan reads."""
    model = TINY_FAMILY_MODELS["nemotron_h"]()
    mixers = [b.mixer for b in model.model.layers if b.block_type == "linear_attention"]
    for m in mixers:
        # softplus(-10) ~ 4.5e-5, well under time_step_min, so the clamp changes the output.
        m.dt_bias.data.fill_(-10.0)
    clamped = model(input_ids).logits
    modeling_solospec.match_serving_dt_limit(model)
    assert all(m.time_step_limit == (0.0, float("inf")) for m in mixers)
    assert not torch.allclose(model(input_ids).logits, clamped)


def test_draft_never_takes_fused_mamba_path(input_ids, monkeypatch):
    """The fused kernel reads out_proj.weight directly and would silently skip the out_proj LoRA."""
    calls = []
    original = modeling_nemotron_h.mamba2_split_conv1d_scan_combined

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(modeling_nemotron_h, "mamba2_split_conv1d_scan_combined", spy)
    model = TINY_FAMILY_MODELS["nemotron_h"]().train()
    model(input_ids, use_cache=False)
    assert calls, "positive control: a cache-less training forward takes the fused path"
    calls.clear()
    ctx = clean_pass(model, input_ids, torch.tensor(ANCHORS))
    draft_forward(model, ctx, true_rows(model, input_ids, ctx.anchors))
    assert not calls


def test_nvfp4_fake_quant_keeps_an_all_zero_weight():
    """Its global scale would be 0: the draft copy of an all-zero weight is zero, not NaN."""
    zeros = torch.zeros(4, 32, dtype=torch.bfloat16)
    assert torch.equal(nvfp4_fake_quant(zeros), zeros)


@torch.no_grad()
def test_recorded_chain_advances_unequal_lengths(input_ids):
    model = TINY_FAMILY_MODELS["nemotron_h"]()
    family = family_of(model.config)
    anchors = torch.tensor(ANCHORS)
    lengths = torch.tensor([0, 1, 3, BLOCK_LEN])
    mixers = recurrent_mixers(model, family.recurrent.attr)
    with family.serving_context(model):
        initial = clean_pass(model, input_ids, anchors)
        with MixerInputRecorder(mixers) as recorder:
            model(input_ids, use_cache=False)
        positions = anchors[:, None] + torch.arange(BLOCK_LEN)
        chain = {i: h[0, positions] for i, h in recorder.inputs.items()}
        conv, ssm = family.recurrent.advance(
            mixers, initial.conv, initial.recurrent, chain, lengths
        )
        expected = clean_pass(model, input_ids, anchors + lengths)
    for i in mixers:
        torch.testing.assert_close(conv[i], expected.conv[i])
        torch.testing.assert_close(ssm[i], expected.recurrent[i], atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_draft_weights_are_scoped_and_rebuilt_after_loading():
    decoder = torch.nn.Sequential(torch.nn.Linear(32, 16, bias=False))
    head = torch.nn.Linear(16, 16, bias=False)
    x = torch.randn(2, 32)
    verifier = head(decoder(x))
    weights = DraftWeights(decoder, head)
    reference = torch.nn.functional.linear(
        torch.nn.functional.linear(x, nvfp4_fake_quant(decoder[0].weight)),
        nvfp4_fake_quant(head.weight),
    )
    with weights.active():
        torch.testing.assert_close(head(decoder(x)), reference)
        assert not torch.allclose(reference, verifier)
    torch.testing.assert_close(head(decoder(x)), verifier)
    decoder.load_state_dict({"0.weight": torch.randn_like(decoder[0].weight)})
    with weights.active():
        torch.testing.assert_close(
            decoder(x), torch.nn.functional.linear(x, nvfp4_fake_quant(decoder[0].weight))
        )
    torch.testing.assert_close(decoder(x), torch.nn.functional.linear(x, decoder[0].weight))


@torch.no_grad()
def test_reduced_routing_only_changes_the_draft(input_ids):
    model = TINY_FAMILY_MODELS["nemotron_h"]()
    family = family_of(model.config)
    verifier = model(input_ids).logits
    with family.draft_topk(model, 1):
        assert not torch.allclose(model(input_ids).logits, verifier)
    torch.testing.assert_close(model(input_ids).logits, verifier)
    with pytest.raises(RuntimeError, match="interrupt"), family.draft_topk(model, 1):
        raise RuntimeError("interrupt")
    torch.testing.assert_close(model(input_ids).logits, verifier)
