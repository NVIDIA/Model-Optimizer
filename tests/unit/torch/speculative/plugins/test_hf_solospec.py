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

"""CPU tests for the SoloSpec objective and the ``solospec`` mode on tiny models."""

import copy
import importlib.util
import json
import math
import shutil
import sys
import warnings
from functools import partial

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")
import transformers
from _test_utils.torch.speculative.solospec import (
    SEQ_LEN,
    TINY_FAMILY_MODELS,
    authors_shared_experts,
    get_tiny_hybrid_nemotron_h,
    get_tiny_solospec_gemma4,
    get_tiny_solospec_qwen3,
    get_tiny_solospec_qwen3_5,
    get_tiny_solospec_qwen3_5_moe,
    text_only_causal_lm,
)
from packaging.version import Version
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from safetensors.torch import load_file, save_file
from transformers import NemotronHForCausalLM
from transformers.models.nemotron_h import modeling_nemotron_h

import modelopt.torch.opt as mto
import modelopt.torch.speculative as mtsp
from modelopt.recipe.loader import load_recipe
from modelopt.torch.speculative.plugins import hf_solospec, solospec_draft
from modelopt.torch.speculative.plugins.hf_solospec import metric_names, metrics_row
from modelopt.torch.speculative.plugins.solospec_draft import MIN_TRANSFORMERS_VERSION
from modelopt.torch.speculative.plugins.solospec_families import family_of
from modelopt.torch.speculative.plugins.solospec_lora import set_lora_enabled
from modelopt.torch.speculative.solospec.data import collate_solospec

pytestmark = pytest.mark.skipif(
    Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION),
    reason=f"SoloSpec needs transformers>={MIN_TRANSFORMERS_VERSION}",
)

# 18 is Nemotron-3.5's MASK and a token of every tiny vocabulary.
CONFIG = {"solospec_lora_rank": 4, "solospec_lora_alpha": 8, "solospec_mask_token_id": 18}


@pytest.fixture
def model():
    return get_tiny_hybrid_nemotron_h()


@pytest.fixture(params=sorted(TINY_FAMILY_MODELS))
def family_model(request):
    return TINY_FAMILY_MODELS[request.param]()


@pytest.fixture
def input_ids():
    torch.manual_seed(0)
    # Tokens above MASK, which no completion holds.
    return torch.randint(19, 32, (1, SEQ_LEN))


def _lora_params(model):
    return [p for n, p in model.named_parameters() if "lora_" in n]


def _convert(model, **config):
    config = {**CONFIG, "solospec_block_len": 6, **config}
    mtsp.convert(model, [("solospec", config)])
    # PEFT starts lora_B at zero; random weights give every adapter a gradient and an effect.
    with torch.no_grad():
        for p in _lora_params(model):
            p.normal_(std=0.1)
    return model


def _batch(input_ids, anchors):
    return {"input_ids": input_ids, "anchors": torch.tensor([anchors], dtype=torch.long)}


def _named(model, metrics):
    return dict(zip(metric_names(model.solospec_passes), metrics.tolist(), strict=True))


def _objective(model, input_ids, anchors):
    out = model(**_batch(input_ids, anchors))
    return out.loss, _named(model, out.metrics)


def _lora_layers(model):
    return [m for m in model.modules() if isinstance(m, LoraLayer)]


def _lora_grads(model):
    return [p.grad for p in model.parameters() if p.requires_grad]


def _record_calls(model, modules, input_ids, anchors):
    """Run the objective, then the verifier; record (module, drafting, args, output) per call of
    ``modules``."""
    calls = []

    def record(module, args, output):
        drafting = all(not m.disable_adapters for m in _lora_layers(model))
        calls.append((module, drafting, args, output))

    hooks = [m.register_forward_hook(record) for m in modules]
    with torch.no_grad():
        _objective(model, input_ids, anchors)
        model(input_ids)
    for h in hooks:
        h.remove()
    return calls


def test_a_batch_trains_as_its_windows(family_model, input_ids):
    """A collated batch trains as its windows run alone, also after some stop: its loss, FP64
    metrics and gradients, which reach every LoRA and nothing else."""
    model = _convert(family_model).train()
    torch.manual_seed(1)
    sequences = [input_ids[0], torch.randint(19, 32, (SEQ_LEN - 9,))]
    # The windows with one target row, at SEQ_LEN - 2 and in the shorter sequence, stop after pass 0.
    windows = [(0, 8), (0, SEQ_LEN - 2), (1, SEQ_LEN - 11)]
    expected = 0
    for b, anchor in windows:  # backward sums their gradients
        out = model(input_ids=sequences[b][None], anchors=torch.tensor([[anchor]]))
        out.loss.backward()
        expected = expected + out.metrics
    expected_grads = [g.clone() for g in _lora_grads(model)]

    model.zero_grad()
    items = [
        {"input_ids": seq, "anchors": torch.tensor([a for q, a in windows if q == b])}
        for b, seq in enumerate(sequences)
    ]
    out = model(**collate_solospec(items))
    loss, metrics, want = out.loss, _named(model, out.metrics), _named(model, expected)
    # The caller backpropagates the returned sum; the metrics vector is detached.
    assert all(g is None for g in _lora_grads(model))
    assert out.metrics.dtype == torch.float64 and not out.metrics.requires_grad
    assert loss.item() == pytest.approx(metrics["loss_sum"], rel=1e-6)
    tv, ce = metrics["tv_sum"], metrics["ce_sum"]
    weighted = model.solospec_tv_weight * tv + model.solospec_ce_weight * ce
    assert metrics["loss_sum"] == pytest.approx(weighted, rel=1e-6)
    # The LoRA is off again but must still take the gradient of the deferred backward.
    assert not any(m._active_adapter and not m.disable_adapters for m in _lora_layers(model))
    assert all(p.requires_grad for p in _lora_params(model))
    loss.backward()
    assert [metrics[f"sequences_pass{t}"] for t in range(3)] == [2, 1, 1]
    # Per sequence, a pass's means are over its windows, which commit their accepted rows and one.
    assert metrics["commit_pass0"] == pytest.approx(metrics["accept_pass0"] + 2)
    for key in ("units", "loss_sum", "tv_sum", "ce_sum", "commit_sum"):
        assert metrics[key] == pytest.approx(want[key], rel=1e-5), key
    # A single window's pass means are its own values, which add up to its loss.
    assert sum(want[f"loss_pass{t}"] for t in range(3)) == pytest.approx(want["loss_sum"])
    # A logged per-pass mean is over the calls that reached the pass: 3 for pass 0, 1 for pass 1.
    row = metrics_row(expected, 3)
    assert (row["commit0"], row["commit1"]) == (want["commit_pass0"] / 3, want["commit_pass1"])
    assert [metrics_row(out.metrics, 3)[k] for k in ("units", "windows0", "windows1")] == [5, 3, 1]
    for name, param in model.named_parameters():
        assert (param.grad is not None) == ("lora_" in name), name
    # Batching rounds differently, as does splitting the clean pass at the anchors in a recurrent
    # family without closed-form anchor states.
    for got, w in zip(_lora_grads(model), expected_grads, strict=True):
        assert got.abs().sum() > 0
        torch.testing.assert_close(got, w, atol=1e-4, rtol=1e-4)


def test_a_bf16_base_saves_one_fp32_head_and_scans_in_fp32(input_ids, monkeypatch):
    """Backward keeps one FP32 copy of the output head, not one per pass. The objective and the
    verifier scan with the served FP32 Mamba step, and an unconverted NemotronH with its own."""
    scan, steps = modeling_nemotron_h.mamba2_chunk_scan, []

    def probe(hidden_states, dt, *args, **kwargs):
        steps.append(dt.dtype)
        return scan(hidden_states, dt, *args, **kwargs)

    monkeypatch.setattr(modeling_nemotron_h, "mamba2_chunk_scan", probe)
    model = _convert(get_tiny_hybrid_nemotron_h(torch.bfloat16)).train()
    head, saved = model.lm_head.weight.float(), []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        _, metrics = _objective(model, input_ids, [8, 16])
    copies = {
        t.untyped_storage().data_ptr()
        for t in saved
        if t.dtype == torch.float32
        and t.dim() == 2
        and any(x.shape == head.shape and torch.equal(x, head) for x in (t, t.T))
    }
    assert metrics["windows_pass2"]
    assert len(copies) == 1
    with torch.no_grad():
        model(input_ids)
        assert set(steps) == {torch.float32}
        steps.clear()
        get_tiny_hybrid_nemotron_h(torch.bfloat16)(input_ids)
    assert set(steps) == {torch.bfloat16}


def _reference_window_losses(
    student, teacher, targets, supervised, out_k, objective, decays, temperature, pooled=False
):
    """The window losses restated row by row: TV and CE on the top-k union (or the vocabulary), CE
    only on rows whose target is in it and untempered, exp(-decay * block row) weights, EL as 1 - the
    mean chain acceptance. ``pooled`` divides each window's weighted sums by the windows' mean
    weight."""
    tv_decay, ce_decay = decays
    zero = student.new_zeros(())
    mains, tvs, ces, sums = [], [], [], []
    for w in range(student.shape[0]):
        tv_sum = tv_den = ce_sum = ce_den = expected = 0.0
        chain = 1.0
        rows = supervised[w].nonzero().flatten().tolist()
        for r in rows:
            s, t, y = student[w, r], teacher[w, r], int(targets[w, r])
            vocab = torch.arange(s.numel())
            if out_k is not None:
                vocab = torch.cat([s.detach().topk(out_k).indices, t.topk(out_k).indices]).unique()
            s_probs, t_probs = ((x[vocab] / temperature).softmax(-1) for x in (s, t))
            tv = 0.5 * (s_probs - t_probs).abs().sum()
            weight = math.exp(-tv_decay * (r + 1))  # block row r + 1
            tv_sum, tv_den = tv_sum + weight * tv, tv_den + weight
            if (vocab == y).any():
                ce = -s[vocab].log_softmax(-1)[(vocab == y).nonzero()[0, 0]]
                weight = math.exp(-ce_decay * (r + 1))
                ce_sum, ce_den = ce_sum + weight * ce, ce_den + weight
            chain = chain * (1 - tv)
            expected = expected + chain
        tvs.append(tv_sum / tv_den if rows else zero)
        ces.append(ce_sum / ce_den if ce_den else zero)
        sums.append((tv_sum, tv_den, ce_sum, ce_den))
        el = 1 - expected / len(rows) if rows else zero
        mains.append(el if objective == "el" else tvs[-1])
    if pooled:
        windows = len(sums)
        tv_den = sum(s[1] for s in sums) / windows
        ce_den = sum(s[3] for s in sums) / windows
        tvs = [s[0] / tv_den for s in sums]
        ces = [s[2] / ce_den for s in sums]
        if objective == "tv":
            mains = tvs
    return [torch.stack([torch.as_tensor(x) for x in xs]) for xs in (mains, tvs, ces)]


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("out_k", [3, None])
@pytest.mark.parametrize(
    ("objective", "decays"),
    # 30: every weight is below 1e-12, the first at exp(-30).
    [("tv", (0.0, 0.0)), ("tv", (0.3, 0.0)), ("el", (0.0, 0.3)), ("tv", (30.0, 30.0))],
)
def test_window_losses_restate_the_formulas(out_k, objective, decays, pooled):
    """Values and gradients of the window losses equal their definition, at a temperature."""
    torch.manual_seed(0)
    windows, rows, vocab = 4, 5, 11
    student = torch.randn(windows, rows, vocab, dtype=torch.float64, requires_grad=True)
    teacher = torch.randn(windows, rows, vocab, dtype=torch.float64)
    targets = torch.randint(vocab, (windows, rows))
    # Supervised prefixes of 5, 3, 1 and 0 rows.
    supervised = torch.arange(rows)[None, :] < torch.tensor([5, 3, 1, 0])[:, None]
    got = hf_solospec._window_losses(
        student,
        teacher,
        targets,
        supervised,
        out_k=out_k,
        temperature=0.7,
        objective=objective,
        tv_pos_decay=decays[0],
        ce_pos_decay=decays[1],
        pooled=pooled,
    )
    want = _reference_window_losses(
        student, teacher, targets, supervised, out_k, objective, decays, 0.7, pooled
    )
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w)
    grad = torch.autograd.grad((2 * got[0] + 3 * got[2]).sum(), student)[0]
    want_grad = torch.autograd.grad((2 * want[0] + 3 * want[2]).sum(), student)[0]
    torch.testing.assert_close(grad, want_grad)


def test_objective_fields_reach_the_loss(model, input_ids):
    """Each field off its default changes the loss. One pass: no carry reads the temperature. Every
    row is supervised, so the windows hold 5 and 2 target rows, which pooling weighs by."""
    model = _convert(model, solospec_loss_rows="all", solospec_passes=1)
    anchors = [8, SEQ_LEN - 3]
    with torch.no_grad():
        base = _objective(model, input_ids, anchors)[0].item()
        for name, value in [
            ("solospec_pool_windows", True),
            ("solospec_objective", "el"),
            ("solospec_out_k", None),
            ("solospec_temperature", 1.5),
            ("solospec_tv_pos_decay", 0.3),
            ("solospec_ce_pos_decay", 0.3),
        ]:
            default = getattr(model, name)
            setattr(model, name, value)
            assert _objective(model, input_ids, anchors)[0].item() != pytest.approx(base), name
            setattr(model, name, default)


# Pass-0 windows (sequence, anchor, rows accepted) of 6-row blocks: 0, 2 or all 5 accepted; adjacent
# anchors; one whose next block has exactly min_remaining tokens left; one committing up to its end.
CHAIN_WINDOWS = [(0, 4, 0), (0, 5, 2), (0, 12, 5), (0, 35, 2), (1, 30, 2)]


def _record_passes(monkeypatch):
    """Record each draft's context, rows, valid rows, output and whether the LoRA was on, and each
    pass's window-loss arguments (student, teacher, targets, supervised)."""
    drafts, losses = [], []
    draft_forward, window_losses = hf_solospec.draft_forward, hf_solospec._window_losses

    def record_draft(model, ctx, rows, causal=False, **kwargs):
        hidden = draft_forward(model, ctx, rows, causal=causal, **kwargs)
        if not causal:
            lora_on = all(not m.disable_adapters for m in _lora_layers(model))
            drafts.append((ctx, rows.clone(), kwargs["valid_rows"], hidden.clone(), lora_on))
        return hidden

    def record_losses(*args, **kwargs):
        losses.append(args)
        return window_losses(*args, **kwargs)

    monkeypatch.setattr(hf_solospec, "draft_forward", record_draft)
    monkeypatch.setattr(hf_solospec, "_window_losses", record_losses)
    return drafts, losses


def _verifier_carry(model, sequence, anchor, proposals, next_anchor):
    """Block rows 1.. of a window's next pass, and the top-k token ids they read.

    Row r of a plain verifier forward over the pending token and the proposals is the verifier's
    distribution at anchor + r + 1. The authors drop its last row; rows past the end stay MASK.
    """
    embed, mask = model.get_input_embeddings(), model.solospec_mask_token_id
    bl = model.solospec_block_len
    verify = model(torch.cat([sequence[: anchor + 1], proposals])[None]).logits[0, anchor:]
    rows, read = [], []
    for j in range(1, bl):
        src = next_anchor + j - 1 - anchor  # the verify row that predicted next_anchor + j
        if src > bl - 2 or next_anchor + j >= len(sequence):
            rows.append(embed(torch.tensor(mask)))
            continue
        top = (verify[src] / model.solospec_temperature).topk(model.solospec_carry_topk)
        probs = top.values.softmax(-1) * (top.indices != mask)
        rows.append((probs / probs.sum()) @ embed(top.indices))
        read.append(top.indices)
    return torch.stack(rows), read


def test_a_verify_row_ranking_mask_first_carries_nothing(model, input_ids, monkeypatch):
    """With one carry candidate, a verify row that ranks MASK first gives the next pass no soft row:
    that block row stays MASK, as in the first pass."""
    _convert(model, solospec_carry_topk=1)
    drafts, _ = _record_passes(monkeypatch)
    mask, fp32_logits_fn = model.solospec_mask_token_id, hf_solospec._fp32_logits_fn

    def mask_first(model, draft=False):
        logits = fp32_logits_fn(model, draft)
        return lambda hidden: logits(hidden).index_fill(-1, torch.tensor([mask]), 1e4)

    monkeypatch.setattr(hf_solospec, "_fp32_logits_fn", mask_first)
    with torch.no_grad():
        model(**_batch(input_ids, [8]))
    assert len(drafts) > 1
    mask_row = model.get_input_embeddings()(torch.tensor(mask))
    for _, rows, *_ in drafts:
        torch.testing.assert_close(rows[:, 1:], mask_row.expand_as(rows[:, 1:]))


def test_rows_past_the_sequence_are_never_accepted(model, monkeypatch):
    """A window commits at most the tokens left in its sequence, even when every drafted row
    proposes the token that the targets past the end are clamped to."""
    token = 19
    fp32_logits_fn = hf_solospec._fp32_logits_fn

    def proposing(model, draft=False):
        logits = fp32_logits_fn(model, draft)
        bias = torch.zeros(model.get_output_embeddings().weight.shape[0])
        bias[token] = 1e4
        return lambda hidden: logits(hidden) + bias

    monkeypatch.setattr(hf_solospec, "_fp32_logits_fn", proposing)
    model = _convert(model)
    anchor = SEQ_LEN - 3  # two target rows left in the sequence
    with torch.no_grad():
        _, metrics = _objective(model, torch.full((1, SEQ_LEN), token), [anchor])
    assert metrics["accept_pass0"] == 2
    # The two rows and the verifier's token after them, the sequence's last.
    assert metrics["commit_sum"] == SEQ_LEN - anchor


def test_anchor_terms_on_the_pending_row(model, input_ids, monkeypatch):
    """solospec_anchor_weight adds row 0's TV and CE on the pending token, with their gradient."""
    anchors = [8, 13, 18, 23]
    config = {"solospec_out_k": 3, "solospec_temperature": 0.7, "solospec_anchor_weight": 0.1}
    model = _convert(model, solospec_passes=1, **config)
    model.solospec_tv_weight = model.solospec_ce_weight = 0.0
    drafts, _ = _record_passes(monkeypatch)
    loss, _ = _objective(model, input_ids, anchors)
    loss.backward()
    assert all(g.abs().sum() > 0 for g in _lora_grads(model))
    with torch.no_grad():
        verifier = model(input_ids).logits[0]
        _, _, _, hidden, _ = drafts[0]
        student = hf_solospec._fp32_logits_fn(model)(hidden[:, 0])
        student[:, CONFIG["solospec_mask_token_id"]] = -1e4
        tv, ce, _ = hf_solospec._tv_ce(
            student, verifier[torch.tensor(anchors) - 1], input_ids[0, anchors], 3, 0.7
        )
    assert loss.item() == pytest.approx(0.1 * (tv + ce).sum().item(), rel=1e-5)


def test_passes_restate_the_authors_chain(family_model, input_ids, monkeypatch):
    """Every pass of every window restated from the corpus and the LoRA-off verifier alone: the
    teacher, targets and supervised rows; the block rows, whose carry comes from a plain verifier
    forward over the proposals; where the next block starts, whether it runs, and its states. Every
    pass drafts with the LoRA."""
    # Off the defaults, with a top-k that holds MASK for some verify rows.
    model = _convert(family_model, solospec_temperature=1.5, solospec_carry_topk=12)
    bl, mask = model.solospec_block_len, model.solospec_mask_token_id
    drafts, losses = _record_passes(monkeypatch)
    torch.manual_seed(1)
    sequences = [input_ids[0].clone(), torch.randint(19, 32, (SEQ_LEN - 7,))]
    items = [
        {"input_ids": seq, "anchors": torch.tensor([s for q, s, _ in CHAIN_WINDOWS if q == b])}
        for b, seq in enumerate(sequences)
    ]

    def run():
        drafts.clear()
        losses.clear()
        with torch.no_grad():
            return _named(model, model(**collate_solospec(items)).metrics)

    # Pass 0 of a window reads its sequence up to its anchor only. So, window by window, its own
    # proposals go into the corpus after it, except at the row after the accepted ones.
    for w, (b, s, accepted) in enumerate(CHAIN_WINDOWS):
        run()
        proposals = losses[0][0][w].argmax(-1)
        ahead = sequences[b][s + 1 : s + bl]
        ahead.copy_(proposals[: len(ahead)])
        if accepted < len(ahead):
            ahead[accepted] = 20 if proposals[accepted] == 19 else 19
    metrics = run()

    embed, head = model.get_input_embeddings(), hf_solospec._fp32_logits_fn(model)
    commits, mask_in_topk = 0, False
    with torch.no_grad():
        mask_row = embed(torch.tensor(mask))
        mask_col = torch.arange(model.get_output_embeddings().weight.shape[0]) == mask
        verifier = [model(seq[None]).logits[0] for seq in sequences]
        # Each pass's windows as (sequence, anchor, block rows 1..); pass 0's hold MASK.
        windows = [(b, s, mask_row.expand(bl - 1, -1)) for b, s, _ in CHAIN_WINDOWS]
        for t, (draft, args) in enumerate(zip(drafts, losses, strict=True)):
            ctx, rows, valid_rows, hidden, lora_on = draft
            student, teacher, targets, supervised = args
            assert lora_on
            assert list(zip(ctx.sequence.tolist(), ctx.anchors.tolist())) == [
                (b, s) for b, s, _ in windows
            ]
            next_windows = []
            for w, (b, s, block) in enumerate(windows):
                seq = sequences[b]
                inside = torch.arange(1, min(bl, len(seq) - s))  # the rows with a target
                assert int(valid_rows[w]) == len(inside) + 1
                torch.testing.assert_close(rows[w], torch.cat([embed(seq[s : s + 1]), block]))
                # MASK is never proposed.
                draft_logits = head(hidden[w, 1:]).masked_fill(mask_col, -1e4)
                torch.testing.assert_close(student[w], draft_logits)
                torch.testing.assert_close(
                    teacher[w, inside - 1], verifier[b][s + inside - 1], atol=1e-4, rtol=1e-4
                )
                assert torch.equal(targets[w, inside - 1], seq[s + inside])
                proposals = student[w].argmax(-1)
                accepted = 0
                while accepted < len(inside) and proposals[accepted] == seq[s + 1 + accepted]:
                    accepted += 1
                if t == 0:
                    assert accepted == CHAIN_WINDOWS[w][2]
                # The online rule: the accepted rows and the one after them.
                assert supervised[w].tolist() == [
                    r <= min(accepted + 1, len(inside)) for r in range(1, bl)
                ]
                if ctx.conv:
                    # The accepted rows are the corpus: the states are the verifier's at s.
                    clean = solospec_draft.clean_pass(model, seq[None], torch.tensor([s]))
                    for i, conv in clean.conv.items():
                        state = clean.recurrent[i][0]
                        torch.testing.assert_close(ctx.conv[i][w], conv[0], atol=1e-4, rtol=1e-4)
                        torch.testing.assert_close(ctx.recurrent[i][w], state, atol=1e-4, rtol=1e-4)
                # The accepted rows and the verifier's own token are committed.
                next_s = s + accepted + 1
                commits += accepted + 1
                left = len(seq) - next_s
                if t + 1 < model.solospec_passes and left >= model.solospec_min_remaining:
                    carry, read = _verifier_carry(model, seq, s, proposals, next_s)
                    mask_in_topk |= any((ids == mask).any() for ids in read)
                    next_windows.append((b, next_s, carry))
            windows = next_windows
    assert not windows
    assert metrics["commit_sum"] == commits
    assert mask_in_topk, "no carry row's top-k held MASK to remove: raise solospec_carry_topk"


def _routers(model):
    """The MoE routers of a tiny NemotronH, Gemma-4 or Qwen3.5-MoE; each returns (logits, weights,
    experts)."""
    names = ("NemotronHTopkRouter", "Gemma4TextRouter", "Qwen3_5MoeTopKRouter")
    return [m for m in model.modules() if type(m).__name__ in names]


@pytest.mark.parametrize("family", ["nemotron_h", "gemma4", "qwen3_5_moe"])
def test_draft_routes_each_token_to_fewer_experts(family, input_ids):
    """solospec_draft_moe_topk holds in the draft passes only, and is undone after them."""
    model = _convert(TINY_FAMILY_MODELS[family](), solospec_draft_moe_topk=1)
    calls = _record_calls(model, _routers(model), input_ids, [8, 16])
    assert {out[2].shape[-1] for _, drafting, _, out in calls if drafting} == {1}
    assert {out[2].shape[-1] for _, drafting, _, out in calls if not drafting} == {2}


def test_draft_blocks_share_their_experts(input_ids):
    """A draft block routes to the 3 experts of the authors' vote over its rows inside the sequence,
    the verifier each token to its own 2; a router's own forward, as hook libraries set it, is back."""
    model = TINY_FAMILY_MODELS["qwen3_5_moe"]()
    routers = _routers(model)
    own_forward = routers[0].forward = partial(type(routers[0]).forward, routers[0])
    _convert(model, solospec_draft_moe_shared_topk=3)
    # The second window holds 3 rows of the sequence; its other rows must not vote.
    calls = _record_calls(model, routers, input_ids, [8, SEQ_LEN - 3])
    assert all(c[3][2].shape[-1] == 2 for c in calls if not c[1])
    pass0 = [c for c in calls if c[1]][: len(routers)]
    for router, _, args, (_, weights, experts) in pass0:
        probs = torch.softmax(args[0].reshape(-1, router.hidden_dim) @ router.weight.T, -1)
        probs, experts, weights = (x.view(2, 6, -1) for x in (probs, experts, weights))
        shared = authors_shared_experts(probs, 3, torch.tensor([6, 3]))
        assert torch.equal(experts, shared[:, None].expand_as(experts))
        own = probs.gather(-1, experts)
        torch.testing.assert_close(weights, own / own.sum(-1, keepdim=True))
    assert vars(routers[0])["forward"] is own_forward
    assert all("forward" not in vars(r) for r in routers[1:])


@torch.no_grad()
def test_pending_row_normalizes_over_the_shared_experts():
    model = get_tiny_solospec_qwen3_5_moe()
    router = _routers(model)[0]
    router.weight.zero_()
    router.weight[0, 0] = 120.0
    hidden = router.weight.new_zeros((2, router.hidden_dim))
    hidden[:, 0] = hidden.new_tensor([-1.0, 1.0])

    # The pending row does not vote and assigns zero full-softmax mass to the winner.
    with (
        family_of(model.config).draft_shared_topk(model, 1, 2),
        solospec_draft.drafting_rows(torch.tensor([2])),
    ):
        _, weights, experts = router(hidden)
    assert torch.equal(experts, torch.zeros_like(experts))
    torch.testing.assert_close(weights, torch.ones_like(weights))


def _authors_nvfp4(weight):
    """The SoloSpec authors' draft weight fake quantization, restated."""
    w = weight.float()
    global_scale = w.abs().amax() / (448.0 * 6.0)
    blocks = w.reshape(*w.shape[:-1], -1, 16)
    block_max = blocks.abs().amax(-1, keepdim=True)
    scale = (block_max / (6.0 * global_scale)).clamp(max=448.0)
    scale = scale.to(torch.float8_e4m3fn).float() * global_scale
    scaled = torch.where(scale > 0, blocks / scale, torch.zeros_like(blocks))
    # The E2M1 values, even mantissas first: argmin takes the first nearest, so ties go to even.
    grid = torch.tensor([0.0, 1.0, 2.0, 4.0, 0.5, 1.5, 3.0, 6.0])
    q = grid[(scaled.abs()[..., None] - grid).abs().argmin(-1)]
    return (torch.copysign(q, scaled) * scale).reshape(w.shape).to(weight.dtype)


def test_nvfp4_fake_quant_is_the_authors():
    torch.manual_seed(0)
    # Drawn in FP32: torch < 2.12 draws BF16 otherwise, onto E2M1 rounding boundaries, where
    # ModelOpt multiplies by the reciprocal and the authors divide.
    weight = torch.randn(48, 64).to(torch.bfloat16)
    weight[0, :16] *= 300  # an outlier block
    weight[1, 16:32] = 1e-6  # a block near zero
    weight[2, 32:48] = 0
    got = solospec_draft.nvfp4_fake_quant(weight)
    assert got.dtype == weight.dtype
    assert torch.equal(got, _authors_nvfp4(weight))


@pytest.mark.parametrize("family", ["nemotron_h", "gemma4"])
def test_draft_reads_fake_quantized_weights_and_the_verifier_its_own(family, input_ids):
    """Draft weights reach NemotronH's Mamba projections and Gemma-4's softcapped head."""
    make_model = TINY_FAMILY_MODELS[family]
    model = _convert(make_model(), solospec_draft_weight_quant="nvfp4")
    head = model.get_output_embeddings()
    lora = {
        id(m)
        for layer in _lora_layers(model)
        for m in (*layer.lora_A.values(), *layer.lora_B.values())
    }
    linears = [
        m
        for m in [*model.get_decoder().modules(), head]
        if isinstance(m, torch.nn.Linear) and id(m) not in lora
    ]
    for m in linears:
        assert torch.equal(m.solospec_draft_weight, solospec_draft.nvfp4_fake_quant(m.weight))
    drafted = {id(m) for m in model.modules() if hasattr(m, "solospec_draft_weight")}
    assert drafted == {id(m) for m in linears}
    assert not any("solospec_draft_weight" in k for k in model.state_dict())
    calls = _record_calls(model, linears, input_ids, [8, 16])
    assert {drafting for _, drafting, _, _ in calls} == {True, False}
    for module, drafting, args, output in calls:
        weight = module.solospec_draft_weight if drafting else module.weight
        torch.testing.assert_close(output, torch.nn.functional.linear(args[0], weight, module.bias))
    draft_head = hf_solospec._fp32_logits_fn(model, draft=True)(torch.eye(head.in_features))
    softcap = getattr(model.config.get_text_config(decoder=True), "final_logit_softcapping", None)
    expected = head.solospec_draft_weight.float().T
    if softcap is not None:
        expected = torch.tanh(expected / softcap) * softcap
    torch.testing.assert_close(draft_head, expected)
    # Restoring converts a fresh model, here with other weights, and then loads the saved ones.
    fresh = make_model()
    with torch.no_grad():
        for p in fresh.parameters():
            p.zero_()
    restored = mto.restore_from_modelopt_state(fresh, mto.modelopt_state(model))
    restored.load_state_dict(model.state_dict())
    names = {module: name for name, module in model.named_modules()}
    for m in linears:
        draft = restored.get_submodule(names[m]).solospec_draft_weight
        assert torch.equal(draft, m.solospec_draft_weight)


def test_solospec_mode_convert_export_and_restore(model, tmp_path):
    """Convert drops the dt clamp and stores that family default. The adapter names its base and
    starts another LoRA exactly, in FP32 on a BF16 base, with rank and alpha that replace the
    configured ones with a warning and that a LoRA of another rank or alpha refuses, as it does a
    tensor of another shape before copying any."""
    _convert(model)
    mixers = [b.mixer for b in model.model.layers if b.block_type == "linear_attention"]
    assert all(m.time_step_limit == (0.0, float("inf")) for m in mixers)
    # from_pretrained sets it; the tiny model is built from a config.
    model.name_or_path = "org/tiny-base"
    model.save_adapter(tmp_path)
    saved = json.loads((tmp_path / "adapter_config.json").read_text())
    assert saved["base_model_name_or_path"] == "org/tiny-base"

    started = get_tiny_hybrid_nemotron_h(torch.bfloat16)
    mtsp.convert(started, [("solospec", {**CONFIG, "solospec_init_adapter": str(tmp_path)})])
    state = mto.modelopt_state(started)
    assert state["modelopt_state_dict"][0][1]["config"]["solospec_serving_dt_limit"] is True
    restored = mto.restore_from_modelopt_state(get_tiny_hybrid_nemotron_h(torch.bfloat16), state)
    assert _lora_params(started)
    for a, b in zip(_lora_params(model), _lora_params(started), strict=True):
        assert b.dtype == torch.float32 and torch.equal(a, b)
    restored.load_state_dict(started.state_dict())
    assert (restored.solospec_lora_rank, restored.solospec_lora_alpha) == (4, 8.0)
    # One row of the last A matrix, which copy_ would broadcast over the rank, loaded after tensors
    # that differ from the model's, so that copying any before the refusal would show.
    misshapen = tmp_path / "misshapen"
    misshapen.mkdir()
    shutil.copy(tmp_path / "adapter_config.json", misshapen)
    tensors = load_file(tmp_path / "adapter_model.safetensors")
    key = max(k for k in tensors if "lora_A" in k)
    tensors = {k: t + 1 for k, t in tensors.items()} | {key: tensors[key][:1].contiguous()}
    save_file(tensors, misshapen / "adapter_model.safetensors")
    before = [p.clone() for p in _lora_params(started)]
    with pytest.raises(ValueError, match="another shape"):
        started.load_adapter_weights(misshapen)
    assert all(map(torch.equal, before, _lora_params(started)))
    for name, value in (("solospec_lora_rank", 8), ("solospec_lora_alpha", 16)):
        with pytest.raises(ValueError, match="rank, alpha"):
            _convert(get_tiny_hybrid_nemotron_h(), **{name: value}).load_adapter_weights(tmp_path)
        with pytest.warns(
            UserWarning, match=f"rank 4 and alpha 8.0, which replace .*{name} {value}"
        ):
            replaced = _convert(
                get_tiny_hybrid_nemotron_h(), **{name: value}, solospec_init_adapter=str(tmp_path)
            )
        assert (replaced.solospec_lora_rank, replaced.solospec_lora_alpha) == (4, 8.0)


@pytest.mark.parametrize("fla_core", [False, True])
def test_converting_qwen3_5_warns_of_gated_deltanet_kernels(fla_core, monkeypatch):
    """Once if transformers would run fla-core's gated delta rule kernels, which SoloSpec is not
    validated with; never with flash-linear-attention's layers or causal-conv1d alone."""
    for name in ("fla.ops", "fla.ops.gated_delta_rule"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    installed = ["fla", "causal_conv1d"]  # an fla without fla.ops: flash-linear-attention's layers
    if fla_core:
        installed.append("fla.ops.gated_delta_rule")
    for name in installed:
        module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, None))
        monkeypatch.setitem(sys.modules, name, module)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _convert(TINY_FAMILY_MODELS["qwen3_5"]())
    warned = [w for w in caught if "flash-linear-attention" in str(w.message)]
    assert len(warned) == int(fla_core)


@pytest.mark.parametrize(
    ("recipe", "family", "tiny_config", "lora_layers"),
    [
        # LoRA layers on the authors' targets (lora_target_modules in each family's specs.py).
        ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "nemotron_h", {}, 12),
        ("Qwen/Qwen3.8-27B", "qwen3_5", {}, 3),
        ("Qwen/Qwen3.6-35B-A3B", "qwen3_5_moe", {}, 14),
        # Gemma-4's sliding window of 1024; Gemma-4-26B-A4B drafts with 4 of its 8 experts per token.
        ("google/gemma-4-31B-it", "gemma4_dense", {"sliding_window": 1024}, 11),
        ("google/gemma-4-26B-A4B-it", "gemma4", {"sliding_window": 1024, "top_k_experts": 8}, 11),
        ("google/diffusiongemma-26B-A4B-it", "gemma4", {"sliding_window": 1024}, 11),
    ],
)
def test_recipes_convert_a_model_of_their_family(recipe, family, tiny_config, lora_layers):
    """A shipped recipe's solospec section, at rank 4, converts a tiny model of its family, with the
    LoRA on the authors' targets."""
    section = load_recipe(f"models/{recipe}/speculative_decoding/solospec").solospec.model_dump()
    model = TINY_FAMILY_MODELS[family](**tiny_config)
    mtsp.convert(model, [("solospec", {**section, **CONFIG})])
    assert len(_lora_layers(model)) == lora_layers


@pytest.mark.parametrize(
    "vision_language",
    [get_tiny_solospec_qwen3_5, get_tiny_solospec_qwen3_5_moe, get_tiny_solospec_gemma4],
)
def test_either_class_starts_from_the_others_adapter(vision_language, input_ids, tmp_path):
    """Either class's adapter starts the other's LoRA exactly, which trains alike, and stock PEFT
    rebuilds either drafter from its adapter, the LoRA in the language model only."""
    init = {**CONFIG, "solospec_block_len": 6}
    wrapper = _convert(vision_language())
    wrapper.save_adapter(tmp_path / "wrapper")
    model = text_only_causal_lm(vision_language())
    mtsp.convert(
        model, [("solospec", {**init, "solospec_init_adapter": str(tmp_path / "wrapper")})]
    )
    assert model.config.model_type == f"{wrapper.config.model_type}_text"
    losses = [_objective(m, input_ids, [8, 16])[0] for m in (wrapper, model)]
    for loss in losses:
        loss.backward()
    assert torch.equal(*losses)
    for a, b in zip(_lora_params(wrapper), _lora_params(model), strict=True):
        assert torch.equal(a, b) and torch.equal(a.grad, b.grad)

    model.save_adapter(tmp_path / "text")
    restarted = vision_language()
    mtsp.convert(
        restarted, [("solospec", {**init, "solospec_init_adapter": str(tmp_path / "text")})]
    )
    for a, b in zip(_lora_params(wrapper), _lora_params(restarted), strict=True):
        assert torch.equal(a, b)
    for drafter, base, adapter in [
        (wrapper, vision_language(), "wrapper"),
        (model, text_only_causal_lm(vision_language()), "text"),
    ]:
        peft_model = PeftModel.from_pretrained(base, tmp_path / adapter)
        lora = {n for n, m in drafter.named_modules() if isinstance(m, LoraLayer)}
        assert {n for n, m in peft_model.named_modules() if isinstance(m, LoraLayer)} == {
            f"base_model.model.{n}" for n in lora
        }
        set_lora_enabled(drafter, True)
        with torch.no_grad():
            torch.testing.assert_close(peft_model(input_ids).logits, drafter(input_ids).logits)
    weights = load_file(tmp_path / "text" / "adapter_model.safetensors")
    save_file(dict(list(weights.items())[1:]), tmp_path / "text" / "adapter_model.safetensors")
    with pytest.raises(ValueError, match=f"covers {len(weights) - 1} tensors, model has"):
        restarted.load_adapter_weights(tmp_path / "text")


class _RemoteCodeNemotronH(NemotronHForCausalLM):
    """Stands in for a trust_remote_code class: the same model type, defined outside transformers."""


@pytest.mark.parametrize(
    ("case", "error", "match"),
    [
        pytest.param(case, error, match, id=case)
        for case, error, match in [
            ("remote_code", NotImplementedError, "trust_remote_code=False"),
            ("use_rslora", ValueError, "plain LoRA"),
            ("alpha_pattern", ValueError, "plain LoRA"),
            ("alora_invocation_tokens", ValueError, "plain LoRA"),
            ("old_transformers", RuntimeError, f"needs transformers>={MIN_TRANSFORMERS_VERSION}"),
            ("attention_dropout_in_the_text_config", ValueError, "attention_dropout=0"),
            ("bidirectional", NotImplementedError, "causal verifier"),
            ("per_layer_embeddings", NotImplementedError, "per-layer embeddings"),
            ("shared_kv", NotImplementedError, "reuse another layer's"),
            ("window_under_block", NotImplementedError, "at least the 6 block rows"),
            ("dt_limit_on_qwen3", ValueError, "solospec_serving_dt_limit"),
            ("draft_topk_above_gemma4s", ValueError, "3 exceeds the model's 2 experts per token"),
            ("nvfp4_odd_width", NotImplementedError, r"\{'layers.1.extra': 24\}"),
            ("no_peft", ModuleNotFoundError, "peft"),
        ]
    ],
)
def test_refusals_leave_the_model_as_it_was(tmp_path, monkeypatch, case, error, match):
    """Convert refuses before the class swap: the model keeps its class and gets no LoRA."""
    model = get_tiny_hybrid_nemotron_h()
    config = dict(CONFIG)
    if case == "remote_code":
        model.__class__ = _RemoteCodeNemotronH
    elif case in ("use_rslora", "alpha_pattern", "alora_invocation_tokens"):
        _convert(get_tiny_hybrid_nemotron_h()).save_adapter(tmp_path)
        option = {"alpha_pattern": {"o_proj": 16}, "alora_invocation_tokens": [1]}.get(case, True)
        config_file = tmp_path / "adapter_config.json"
        config_file.write_text(json.dumps({**json.loads(config_file.read_text()), case: option}))
        config["solospec_init_adapter"] = str(tmp_path)
    elif case == "old_transformers":
        monkeypatch.setattr(transformers, "__version__", "5.17.0")
    elif case == "attention_dropout_in_the_text_config":
        model = get_tiny_solospec_gemma4()
        model.config.get_text_config(decoder=True).attention_dropout = 0.1
        config["solospec_block_len"] = 6
    elif case == "bidirectional":
        model = get_tiny_solospec_gemma4(use_bidirectional_attention="all")
    elif case == "per_layer_embeddings":
        model = get_tiny_solospec_gemma4(
            hidden_size_per_layer_input=8, vocab_size_per_layer_input=64
        )
    elif case == "shared_kv":
        model = get_tiny_solospec_gemma4(
            num_hidden_layers=4,
            layer_types=["sliding_attention", "full_attention"] * 2,
            num_kv_shared_layers=2,
        )
    elif case == "window_under_block":
        model = get_tiny_solospec_gemma4(sliding_window=4)
        config["solospec_block_len"] = 6
    elif case == "dt_limit_on_qwen3":
        model = get_tiny_solospec_qwen3()
        config["solospec_serving_dt_limit"] = False
    elif case == "draft_topk_above_gemma4s":
        model = get_tiny_solospec_gemma4()
        config.update(solospec_block_len=6, solospec_draft_moe_topk=3)
    elif case == "nvfp4_odd_width":
        model.model.layers[1].extra = torch.nn.Linear(24, 8)
        config["solospec_draft_weight_quant"] = "nvfp4"
    elif case == "no_peft":
        monkeypatch.setitem(sys.modules, "peft", None)
    cls = type(model)
    with pytest.raises(error, match=match):
        mtsp.convert(model, [("solospec", config)])
    assert type(model) is cls
    assert not _lora_layers(model)


def test_forward_refuses_what_the_objective_cannot_train(model, input_ids):
    """An attention mask would go unread; a window without solospec_min_remaining tokens left
    would train no target."""
    _convert(model).train()
    with pytest.raises(ValueError, match="lengths, not an attention mask"):
        model(**_batch(input_ids, [8]), attention_mask=torch.ones_like(input_ids))
    for min_remaining, anchor in [(2, 19), (4, 17)]:
        model.solospec_min_remaining = min_remaining
        items = [
            {"input_ids": input_ids[0], "anchors": torch.tensor([8, 16])},
            {"input_ids": input_ids[0, :20], "anchors": torch.tensor([8, anchor])},
        ]
        match = f"Sequence 1 has 20 tokens, so its anchors must be at most {20 - min_remaining}:"
        with pytest.raises(ValueError, match=match):
            model(**collate_solospec(items))


def test_forward_without_anchors_is_the_verifier(model, input_ids, monkeypatch):
    """At rest from convert on; bit for bit after a training step and after a pass that failed."""
    reference, scan = copy.deepcopy(model), modeling_nemotron_h.mamba2_chunk_scan
    _convert(model, solospec_serving_dt_limit=False).train()
    assert all(m.disable_adapters for m in _lora_layers(model))
    model(**_batch(input_ids, [8, 16])).loss.backward()

    def fail(*args, **kwargs):
        raise RuntimeError("pass failed")

    monkeypatch.setattr(hf_solospec, "draft_forward", fail)
    with pytest.raises(RuntimeError, match="pass failed"):
        model(**_batch(input_ids, [8]))
    assert modeling_nemotron_h.mamba2_chunk_scan is scan
    model.eval()
    assert torch.equal(model(input_ids).logits, reference(input_ids).logits)


@torch.no_grad()
def test_nvfp4_checkpoint_loads_through_hf(model, input_ids, tmp_path):
    model = _convert(model, solospec_draft_weight_quant="nvfp4")
    expected = _objective(model, input_ids, [8])
    verifier = model(input_ids).logits
    model.save_pretrained(tmp_path)
    restored = NemotronHForCausalLM.from_pretrained(tmp_path).eval()
    torch.testing.assert_close(restored(input_ids).logits, verifier)
    actual = _objective(restored, input_ids, [8])
    torch.testing.assert_close(actual[0], expected[0])
    assert actual[1] == expected[1]
