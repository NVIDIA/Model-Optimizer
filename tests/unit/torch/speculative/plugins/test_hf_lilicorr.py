# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""CPU unit tests for the LiLiCorr speculative decoding plugin.

LiLiCorr reuses the DFlash mode/pipeline and adds a reranker over the candidate
lattice the parallel backbone produces. These tests cover conversion routing, the
required-field validation that keeps a mis-specified head from loading silently,
the three-term objective and its absolute weights, gradient reach into both the head
and the drafter body (the "co-trained" claim), and the export contract the serving
loader rebuilds the head from.
"""

import json
import math
from copy import deepcopy

import pytest
import torch
from _test_utils.torch.transformers_models import get_tiny_llama
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

import modelopt.torch.opt as mto
import modelopt.torch.speculative as mtsp
from modelopt.torch.speculative.config import DFLASH_DEFAULT_CFG
from modelopt.torch.speculative.plugins.hf_dflash import HFDFlashModel
from modelopt.torch.speculative.plugins.hf_lilicorr import HFLiLiCorrModel
from modelopt.torch.speculative.plugins.modeling_dflash import DFlashBaseModelOutput, DFlashModule
from modelopt.torch.speculative.plugins.modeling_lilicorr import LiLiCorrModule

BLOCK_SIZE = 4
NUM_DRAFT_LAYERS = 2
SEQ_LEN = 16  # must be a multiple of BLOCK_SIZE
CANDIDATE_TOPK = 4
VOCAB_SIZE = 32  # get_tiny_llama's default; a lattice this wide always covers the label
HEAD_HIDDEN = 16
FACTOR_DIM = 16
HEAD_LAYERS = 2
HEAD_ATTENTION_HEADS = 4

# The head's own parameters, i.e. everything the lattice terms alone must reach.
HEAD_PARAM_NAMES = (
    "out_head.weight",
    "in_head.weight",
    "anchor_out_head.weight",
    "context_proj.weight",
    "factor_input_proj.weight",
    "pass_hidden_proj.weight",
    "token_proj.weight",
    "slot_embedding",
    "rank_embedding",
    "relative_slot_bias",
    "same_slot_bias",
)

# The two published compositions. Both hold the head's total weight at 0.50.
VARIANTS = {
    "base": {"w_ce": 0.25, "w_margin": 0.0, "w_pen": 0.25},
    "margin": {"w_ce": 0.125, "w_margin": 0.125, "w_pen": 0.25},
}


def _get_lilicorr_config(
    variant="base", head_hidden=HEAD_HIDDEN, margin=2.0, topk=CANDIDATE_TOPK, **overrides
):
    """Create a LiLiCorr config (dflash mode + projector_type=lilicorr)."""
    weights = VARIANTS[variant]
    config = deepcopy(DFLASH_DEFAULT_CFG["config"])
    config["dflash_block_size"] = BLOCK_SIZE
    config["dflash_use_torch_compile"] = False
    config["dflash_mask_token_id"] = 0  # token 0 as mask for the tiny model
    config["dflash_self_logit_distillation"] = False
    config["dflash_loss_objective"] = "decay"
    config["dflash_loss_decay_factor"] = 7.0
    config["dflash_lilicorr_w_ce"] = weights["w_ce"]
    config["dflash_lilicorr_w_margin"] = weights["w_margin"]
    config["dflash_lilicorr_w_pen"] = weights["w_pen"]
    config["dflash_lilicorr_margin"] = margin
    config["dflash_architecture_config"] = {
        "num_hidden_layers": NUM_DRAFT_LAYERS,
        "projector_type": "lilicorr",
        "lilicorr_candidate_topk": topk,
        "lilicorr_hidden_size": head_hidden,
        "lilicorr_factor_dim": FACTOR_DIM,
        "lilicorr_num_layers": HEAD_LAYERS,
        "lilicorr_num_heads": HEAD_ATTENTION_HEADS,
        "lilicorr_mlp_ratio": 2.0,
        "lilicorr_logit_scale": 8.0,
        "lilicorr_vector_eps": 1.0e-4,
    }
    config.update(overrides)
    return config


def _converted(variant="base", num_hidden_layers=4, **kwargs):
    model = get_tiny_llama(num_hidden_layers=num_hidden_layers)
    mtsp.convert(model, [("dflash", _get_lilicorr_config(variant=variant, **kwargs))])
    return model


def _make_batch(vocab_size, bsz=2):
    torch.manual_seed(0)
    input_ids = torch.randint(1, vocab_size, (bsz, SEQ_LEN))
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": input_ids.clone(),
    }


class TestLiLiCorrConvert:
    """Conversion routing and head construction."""

    def test_convert_creates_lilicorr_model(self):
        """projector_type=lilicorr routes to HFLiLiCorrModel (a HFDFlashModel subclass)."""
        model = _converted()
        assert isinstance(model, HFLiLiCorrModel)
        assert isinstance(model, HFDFlashModel)
        assert isinstance(model.dflash_module, LiLiCorrModule)

    def test_head_geometry_comes_from_the_config(self):
        """Every geometry field lands on the head as configured."""
        head = _converted().dflash_module.lilicorr
        assert head.candidate_topk == CANDIDATE_TOPK
        assert head.hidden_size == HEAD_HIDDEN
        assert head.factor_dim == FACTOR_DIM
        assert head.num_heads == HEAD_ATTENTION_HEADS
        assert head.logit_scale == 8.0
        assert head.vector_eps == 1.0e-4
        assert len(head.layers) == HEAD_LAYERS
        # One scoring slot per predicted block position; position 0 is the anchor.
        assert head.num_candidate_slots == BLOCK_SIZE - 1
        assert head.rank_embedding.shape[-2] == CANDIDATE_TOPK
        assert head.out_head.out_features == FACTOR_DIM

    def test_token_proj_is_identity_at_draft_width(self):
        """A head as wide as the draft skips the redundant projection."""
        wide = _converted(head_hidden=32).dflash_module.lilicorr
        narrow = _converted(head_hidden=HEAD_HIDDEN).dflash_module.lilicorr
        assert isinstance(wide.token_proj, torch.nn.Identity)
        assert isinstance(narrow.token_proj, torch.nn.Linear)

    def test_head_params_trainable(self):
        head_params = [(n, p) for n, p in _converted().named_parameters() if ".lilicorr." in n]
        assert head_params
        assert all(p.requires_grad for _, p in head_params)

    def test_dflash_mode_still_creates_plain_dflash(self):
        """Without projector_type=lilicorr, conversion still yields a plain DFlash model."""
        config = deepcopy(DFLASH_DEFAULT_CFG["config"])
        config["dflash_mask_token_id"] = 0
        config["dflash_architecture_config"] = {"num_hidden_layers": NUM_DRAFT_LAYERS}
        model = get_tiny_llama(num_hidden_layers=4)
        mtsp.convert(model, [("dflash", config)])
        assert isinstance(model, HFDFlashModel)
        assert not isinstance(model, HFLiLiCorrModel)
        assert type(model.dflash_module) is DFlashModule

    def test_unknown_projector_type_still_rejected(self):
        config = _get_lilicorr_config()
        config["dflash_architecture_config"]["projector_type"] = "not_a_head"
        with pytest.raises(ValueError, match="projector_type"):
            mtsp.convert(get_tiny_llama(num_hidden_layers=4), [("dflash", config)])


class TestLiLiCorrValidation:
    """A mis-specified LiLiCorr config must fail loudly, not score differently.

    ``logit_scale`` and ``vector_eps`` change the score without changing any tensor
    shape, so a defaulted value would build a head that loads cleanly and computes a
    different function — a small believable acceptance delta rather than an error.
    """

    @pytest.mark.parametrize(
        "field",
        [
            "lilicorr_candidate_topk",
            "lilicorr_factor_dim",
            "lilicorr_num_layers",
            "lilicorr_num_heads",
            "lilicorr_mlp_ratio",
            "lilicorr_logit_scale",
            "lilicorr_vector_eps",
        ],
    )
    def test_missing_geometry_field_raises(self, field):
        config = _get_lilicorr_config()
        del config["dflash_architecture_config"][field]
        with pytest.raises(ValueError, match=field):
            mtsp.convert(get_tiny_llama(num_hidden_layers=4), [("dflash", config)])

    def test_partial_objective_weights_raise(self):
        """The three weights are all-or-nothing: no inherited composition."""
        config = _get_lilicorr_config()
        del config["dflash_lilicorr_w_margin"]
        with pytest.raises(ValueError, match="all-or-nothing"):
            mtsp.convert(get_tiny_llama(num_hidden_layers=4), [("dflash", config)])

    def test_all_zero_weights_raise(self):
        """A head that never receives a gradient would export randomly initialized."""
        config = _get_lilicorr_config()
        config["dflash_lilicorr_w_ce"] = 0.0
        config["dflash_lilicorr_w_margin"] = 0.0
        config["dflash_lilicorr_w_pen"] = 0.0
        with pytest.raises(ValueError, match="never receive a gradient"):
            mtsp.convert(get_tiny_llama(num_hidden_layers=4), [("dflash", config)])

    def test_hinge_without_margin_raises(self):
        with pytest.raises(ValueError, match="dflash_lilicorr_margin"):
            _converted(variant="margin", margin=0.0)

    @pytest.mark.parametrize(
        ("weights", "needs_logits"),
        [
            ({}, True),
            ({"dflash_lilicorr_w_pen": 0.0}, False),
            ({"dflash_lilicorr_w_pen": 0.0, "dflash_lilicorr_w_cal": 0.5}, True),
            ({"dflash_lilicorr_w_pen": 0.0, "dflash_lilicorr_w_tv": 0.5}, True),
        ],
        ids=["penalty", "no_target_terms", "calibration_only", "acceptance_only"],
    )
    def test_offline_reconstructs_target_logits_only_when_needed(self, weights, needs_logits):
        """Offline converts; target logits are rebuilt only for terms that read them."""
        model = get_tiny_llama(num_hidden_layers=4)
        # Set by the offline loader, which a directly constructed model never went through.
        model.config.num_orig_hidden_layers = model.config.num_hidden_layers
        mtsp.convert(model, [("dflash", _get_lilicorr_config(dflash_offline=True, **weights))])
        assert model._needs_base_logits is needs_logits

    def test_topk_above_vocab_rejected(self):
        """The lattice cannot be wider than the vocabulary."""
        model = _converted()
        vocab = model.dflash_config.vocab_size
        model.dflash_module.lilicorr.candidate_topk = vocab + 1
        model.train()
        with pytest.raises(ValueError, match="exceeds the vocabulary size"):
            model(**_make_batch(vocab))

    def test_indivisible_head_width_rejected(self):
        """The lattice attention needs hidden_size divisible by num_heads."""
        config = _get_lilicorr_config()
        config["dflash_architecture_config"]["lilicorr_num_heads"] = 5
        with pytest.raises(ValueError, match="divisible"):
            mtsp.convert(get_tiny_llama(num_hidden_layers=4), [("dflash", config)])


class TestLiLiCorrForward:
    """The training forward, its objective bookkeeping, and where its gradient goes."""

    @pytest.mark.parametrize("variant", list(VARIANTS))
    def test_forward_loss_and_metrics(self, variant):
        model = _converted(variant=variant)
        model.train()
        out = model(**_make_batch(model.dflash_config.vocab_size))

        assert out.loss.requires_grad
        assert out.loss.dim() == 0
        assert torch.isfinite(out.loss)

        metrics = out.draft_metrics
        for key in (
            "origin_loss",
            "lilicorr_loss",
            "lilicorr_ce",
            "lilicorr_margin",
            "lilicorr_penalty",
            "lilicorr_selected_prefix",
            "lilicorr_top1_prefix",
            "lilicorr_oracle_prefix",
            "lilicorr_logfactor_spread",
        ):
            assert key in metrics, key
        for name, expected in VARIANTS[variant].items():
            assert metrics[f"lilicorr_{name}"] == expected

    def test_weight_metrics_ignore_the_global_default_dtype(self):
        """The reported weights are the configured ones, whatever ``set_default_dtype`` is.

        They are built by ``torch.full``, which takes the global default unless told
        otherwise: under float16 a configured 1e-8 would report as 0 while the objective
        still trains with it. The model is built first and the default changed only around
        the forward, as a script that sets it once at import would leave things.

        Only these four are pinned. The rest of the dict, and the loss itself, follow the
        dtype the step computes in, which this test does not constrain.
        """
        model = _converted(variant="base")
        model.train()
        model.dflash_lilicorr_w_cal = 1e-8
        batch = _make_batch(model.dflash_config.vocab_size)
        names = ["lilicorr_w_ce", "lilicorr_w_margin", "lilicorr_w_pen", "lilicorr_w_cal"]
        previous = torch.get_default_dtype()
        try:
            for default in (torch.float16, torch.float64):
                torch.set_default_dtype(default)
                metrics = model(**batch).draft_metrics
                assert [metrics[n].dtype for n in names] == [torch.float32] * 4, default
                assert metrics["lilicorr_w_cal"].item() == pytest.approx(1e-8, rel=1e-6)
        finally:
            torch.set_default_dtype(previous)

    @pytest.mark.parametrize("variant", list(VARIANTS))
    def test_loss_is_exactly_origin_plus_lilicorr(self, variant):
        """The parity check the training recipe relies on: no outer multiplier."""
        model = _converted(variant=variant)
        model.train()
        out = model(**_make_batch(model.dflash_config.vocab_size))
        metrics = out.draft_metrics
        assert out.loss.item() == pytest.approx(
            (metrics["origin_loss"] + metrics["lilicorr_loss"]).item(), abs=1e-5
        )

    def test_hinge_only_active_in_the_margin_variant(self):
        """`base` and `margin` are one code path; only the composition differs."""
        base = _converted(variant="base")
        base.train()
        assert (
            base(**_make_batch(base.dflash_config.vocab_size)).draft_metrics["lilicorr_margin"]
            == 0.0
        )

        margin = _converted(variant="margin")
        margin.train()
        metrics = margin(**_make_batch(margin.dflash_config.vocab_size)).draft_metrics
        # The hinge is relu(margin - gap) on an untrained head, so it is active.
        assert metrics["lilicorr_margin"] > 0.0

    def test_penalty_term_is_active(self):
        model = _converted()
        model.train()
        metrics = model(**_make_batch(model.dflash_config.vocab_size)).draft_metrics
        assert metrics["lilicorr_penalty"] > 0.0

    @pytest.mark.parametrize("w_cal", [0.0, 0.5])
    def test_calibration_enters_the_loss_with_its_weight(self, w_cal):
        """Off by default and an exact no-op at 0; otherwise one more absolute term."""
        # Every token is a candidate, so the ground truth is always in the lattice and the
        # term has supervised slots to be positive on.
        model = _converted(topk=VOCAB_SIZE, dflash_lilicorr_w_cal=w_cal)
        model.train()
        metrics = model(**_make_batch(model.dflash_config.vocab_size)).draft_metrics
        assert metrics["lilicorr_w_cal"] == w_cal
        assert bool(metrics["lilicorr_calibration"] > 0.0) is (w_cal > 0.0)
        weights = VARIANTS["base"]
        assert metrics["lilicorr_loss"].item() == pytest.approx(
            (
                weights["w_ce"] * metrics["lilicorr_ce"]
                + weights["w_pen"] * metrics["lilicorr_penalty"]
                + w_cal * metrics["lilicorr_calibration"]
            ).item(),
            abs=1e-5,
        )

    def test_calibration_loss_is_minimal_when_the_head_matches_the_target(self):
        """Zero loss and gradient when the reranker's candidate distribution matches the target's."""
        model = _converted(dflash_lilicorr_w_cal=0.5)
        torch.manual_seed(0)
        num_slots = BLOCK_SIZE - 1
        target_logits = torch.randn(1, SEQ_LEN, VOCAB_SIZE)
        candidate_ids = torch.stack(
            [torch.randperm(VOCAB_SIZE)[:CANDIDATE_TOPK] for _ in range(2 * num_slots)]
        ).view(2, num_slots, CANDIDATE_TOPK)
        inputs = {
            "candidate_ids": candidate_ids,
            "anchor_positions": torch.tensor([[0, BLOCK_SIZE]]),
            "base_outputs": DFlashBaseModelOutput(
                target_hidden=torch.zeros(1, SEQ_LEN, 1), logits=target_logits
            ),
        }
        at_target = model._candidate_target_logits(**inputs, requested_by="test")

        def loss_and_grad_at(potentials):
            potentials = potentials.clone().requires_grad_(True)
            supervised = torch.ones(2, num_slots)
            loss = model._calibration_loss(
                node_potentials=list(potentials.unbind(1)),
                supervised=supervised,
                denominator=supervised.sum(),
                **inputs,
            )
            loss.backward()
            return loss.item(), potentials.grad

        # A per-slot shift leaves the softmax, and so the optimum, unchanged.
        loss, grad = loss_and_grad_at(at_target + 3.0)
        assert loss == pytest.approx(0.0, abs=1e-6)
        assert grad.abs().max() < 1e-6
        loss, grad = loss_and_grad_at(torch.zeros_like(at_target))
        assert loss > 1e-3
        assert grad.abs().max() > 1e-3

    def test_acceptance_term_alone_trains_head_and_body(self):
        model = _converted(
            topk=VOCAB_SIZE,
            dflash_lilicorr_w_ce=0.0,
            dflash_lilicorr_w_pen=0.0,
            dflash_lilicorr_w_tv=0.5,
        )
        model.train()
        out = model(**_make_batch(model.dflash_config.vocab_size))
        metrics = out.draft_metrics
        assert metrics["lilicorr_tv"] < 0.0
        assert metrics["lilicorr_loss"].item() == pytest.approx(0.5 * metrics["lilicorr_tv"].item())
        out.loss.backward()
        assert model.dflash_module.lilicorr.out_head.weight.grad.abs().sum() > 0

    @pytest.mark.parametrize(
        "prefix, valid, scored", [(3, True, 3), (1, True, 2), (0, True, 1), (3, False, 0)]
    )
    def test_acceptance_reduction(self, monkeypatch, prefix, valid, scored):
        model = _converted(
            topk=2, dflash_lilicorr_w_ce=0.0, dflash_lilicorr_w_pen=0.0, dflash_lilicorr_w_tv=1.0
        )
        # Candidates 0 and 1 have teacher probabilities 0.6 and 0.2. A uniform
        # head gives overlap 0.7 and a nonzero derivative for the first score.
        scores = torch.zeros(2, requires_grad=True)
        teacher_logits = torch.tensor([0.6, 0.2, 0.2]).log()

        def score_lattice(*, candidate_token_ids, **kwargs):
            size = candidate_token_ids.shape[0]
            return scores.expand(size, 1, 2), torch.zeros(size, 1, 2, 2, 2)

        monkeypatch.setattr(model.dflash_module, "score_lattice", score_lattice)
        for copies in (1, 2):
            labels = torch.zeros(copies, 1, 4, dtype=torch.long)
            labels[:, :, prefix + 1 :] = 2
            loss, _, metrics = model._compute_lilicorr_loss(
                logits=torch.tensor([2.0, 1.0, 0.0]).expand(copies, 1, 4, 3),
                target_ids=labels,
                slot_mask=torch.full((copies, 1, 3), valid),
                anchor_positions=torch.zeros(copies, 1, dtype=torch.long),
                draft_hidden=torch.zeros(copies, 1, 4, 1),
                target_hidden=None,
                base_outputs=None,
                teacher=lambda size=copies: teacher_logits.expand(size, 1, 4, 3),
            )
            expected = -sum(0.7**s for s in range(1, scored + 1)) / max(scored, 1)
            assert metrics["lilicorr_tv"].item() == pytest.approx(expected)
            (grad,) = torch.autograd.grad(loss, scores)
            assert torch.isfinite(grad).all()
            if copies == 1:
                reference = grad
                assert bool(grad.abs().sum()) == valid
            else:
                torch.testing.assert_close(grad, reference)

    def test_acceptance_matches_the_closed_form(self):
        """Uniform target and head accept each slot with probability r = k / V: block 0 keeps
        the ground truth in the lattice (r + r^2 + r^3), block 1 loses it at slot 0 (r)."""
        num_slots = BLOCK_SIZE - 1
        rate = CANDIDATE_TOPK / VOCAB_SIZE
        loss = HFLiLiCorrModel._tv_loss(
            node_potentials=[torch.zeros(2, CANDIDATE_TOPK)] * num_slots,
            target_probs=torch.full((2, num_slots, CANDIDATE_TOPK), 1 / VOCAB_SIZE),
            forced_prefix=torch.tensor([[True] * num_slots, [False] * num_slots]),
            valid_block=torch.ones(2, 1, dtype=torch.bool),
        )
        assert loss.item() == pytest.approx(-(rate + rate**2 + rate**3 + rate) / (num_slots + 1))

    @pytest.mark.parametrize("prenorm", [False, True], ids=["post_norm", "pre_norm"])
    def test_offline_forward_matches_online(self, prenorm):
        """Target logits rebuilt from a captured hidden state give the online loss.

        The hidden state is stored in float64, wider than the target's weights. A pre-norm
        capture also runs the target's final norm on it.
        """
        models = []
        for offline in (False, True):
            model = get_tiny_llama(num_hidden_layers=4)
            model.config.num_orig_hidden_layers = model.config.num_hidden_layers
            config = _get_lilicorr_config(
                topk=VOCAB_SIZE,
                dflash_lilicorr_w_cal=0.5,
                dflash_lilicorr_w_tv=0.5,
                dflash_offline=offline,
            )
            mtsp.convert(model, [("dflash", config)])
            models.append(model)
        online, offline = models
        assert not offline.load_state_dict(online.state_dict(), strict=False).missing_keys

        batch = _make_batch(VOCAB_SIZE)
        norm_inputs = []
        hook = online._base_model_norm.register_forward_pre_hook(
            lambda _module, args: norm_inputs.append(args[0])
        )
        online.eval()
        with torch.no_grad():
            hidden_states = online(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                output_hidden_states=True,
            ).hidden_states
        hook.remove()
        final_hidden = norm_inputs[-1] if prenorm else hidden_states[-1]
        base_model_outputs = {
            "aux_hidden_states": torch.cat(
                [hidden_states[lid + 1] for lid in online.target_layer_ids], dim=-1
            ),
            "base_model_hidden_states": final_hidden.double(),
            "base_hidden_prenorm": prenorm,
        }

        online.train()
        offline.train()
        torch.manual_seed(1)
        online_out = online(**batch)
        torch.manual_seed(1)
        offline_out = offline(**batch, base_model_outputs=base_model_outputs)

        assert offline_out.loss.item() == pytest.approx(online_out.loss.item(), abs=1e-5)
        for term in ("lilicorr_penalty", "lilicorr_calibration"):
            assert online_out.draft_metrics[term] > 0.0
            assert offline_out.draft_metrics[term].item() == pytest.approx(
                online_out.draft_metrics[term].item(), abs=1e-5
            )

    @pytest.mark.parametrize(
        ("kwargs", "degenerate"),
        [
            ({"dflash_block_size": 2}, "one slot, so no transitions to spread over"),
            ({"topk": 1}, "one candidate per slot, so no per-row spread"),
        ],
        ids=["block_size_2", "topk_1"],
    )
    def test_degenerate_lattice_reports_finite_metrics(self, kwargs, degenerate):
        """Every metric stays finite at the edges of the legal geometry.

        Both configurations leave a factor statistic mathematically undefined —
        a mean over an empty tensor, or a std over a single element. NaN in a
        training log reads as a diverging run rather than as a flat lattice, so
        these report 0 instead.
        """
        model = _converted(**kwargs)
        model.train()
        out = model(**_make_batch(model.dflash_config.vocab_size))

        assert torch.isfinite(out.loss), degenerate
        for name, value in out.draft_metrics.items():
            assert torch.isfinite(value), f"{name} is {value} ({degenerate})"

    def test_gradient_reaches_head_and_drafter_body(self):
        """Co-training: the lattice terms must reach the backbone, not only the head.

        The candidate ids are the hard top-k, so the only path back into the drafter is
        the soft-value re-attach — recomputing the candidate log-probs from the live
        logits. If that were detached, ``fc`` would still get a gradient from the block
        cross-entropy, so the head-only loss is checked in isolation below.

        Run with a vocabulary-wide lattice. The objective supervises the oracle prefix
        only, and an untrained tiny model puts the ground truth in a 4-wide lattice at
        ~6% of slots, so the transition parameters would correctly see no supervision at
        all — which would make this check about the sampling, not about the wiring.
        """
        model = _converted(topk=VOCAB_SIZE)
        model.train()
        out = model(**_make_batch(model.dflash_config.vocab_size))
        out.loss.backward()

        head = model.dflash_module.lilicorr
        head_params = dict(head.named_parameters())
        for name in HEAD_PARAM_NAMES:
            grad = head_params[name].grad
            assert grad is not None, name
            assert torch.isfinite(grad).all(), name
            assert grad.abs().sum() > 0, name

        body_grad = model.dflash_module.fc.weight.grad
        assert body_grad is not None and torch.isfinite(body_grad).all()
        assert body_grad.abs().sum() > 0

    def test_supervision_follows_lattice_coverage(self):
        """Only the oracle prefix is supervised, so coverage bounds what is trained.

        Past the first slot whose label is missing from the lattice nothing is accepted
        at inference, so those slots carry no acceptance signal and must carry no loss.
        A vocabulary-wide lattice covers every label; a narrow one on an untrained model
        covers almost none, and the metrics have to say so.
        """
        wide = _converted(topk=VOCAB_SIZE)
        wide.train()
        metrics = wide(**_make_batch(wide.dflash_config.vocab_size)).draft_metrics
        assert metrics["lilicorr_slot_gt_in_lattice"] == 1.0
        assert metrics["lilicorr_oracle_prefix"] == float(BLOCK_SIZE - 1)
        assert metrics["lilicorr_zero_prefix_rate"] == 0.0

        narrow = _converted(topk=CANDIDATE_TOPK)
        narrow.train()
        metrics = narrow(**_make_batch(narrow.dflash_config.vocab_size)).draft_metrics
        assert metrics["lilicorr_slot_gt_in_lattice"] < 1.0
        assert metrics["lilicorr_zero_prefix_rate"] > 0.0

    @pytest.mark.parametrize(
        "overrides",
        [
            {},
            {
                "topk": VOCAB_SIZE,
                "dflash_lilicorr_w_ce": 0.0,
                "dflash_lilicorr_w_pen": 0.0,
                "dflash_lilicorr_w_tv": 0.5,
            },
        ],
        ids=["default", "acceptance_only"],
    )
    def test_lattice_terms_alone_reach_the_drafter_body(self, overrides):
        """Zero out the block cross-entropy: the reranker still trains the backbone."""
        model = _converted(**overrides)
        model.train()
        batch = _make_batch(model.dflash_config.vocab_size)

        # Call the loss directly so the DFlash term can be dropped from the total.
        captured = {}
        original = model._compute_lilicorr_loss

        def capture(**kwargs):
            loss, accuracy, metrics = original(**kwargs)
            captured["loss"] = loss
            return loss, accuracy, metrics

        model._compute_lilicorr_loss = capture
        model(**batch)
        captured["loss"].backward()

        body_grad = model.dflash_module.fc.weight.grad
        assert body_grad is not None and body_grad.abs().sum() > 0

    def test_eval_forward_delegates_to_the_base_model(self):
        """Nothing LiLiCorr-specific runs outside training."""
        model = _converted()
        model.eval()
        batch = _make_batch(model.dflash_config.vocab_size)
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        assert not hasattr(out, "draft_metrics") or out.get("draft_metrics") is None

    def test_pseudo_speculative_generate_still_runs(self):
        """AR validation falls back to the backbone; it must not raise."""
        model = _converted()
        model.eval()
        input_ids = _make_batch(model.dflash_config.vocab_size, bsz=1)["input_ids"]
        base_token, draft_tokens = model.pseudo_speculative_generate(input_ids, steps=3)
        assert base_token.shape == (1, 1)
        assert draft_tokens.shape == (1, 3)


class TestLiLiCorrSublayerConvs:
    """The optional grouped-convolution path, shared with DFlash2 via DFlashGroupedConv.

    This is the composition `lilicorr_conv.yaml` ships and the only place
    `_install_sublayer_convs` runs, so it is also what guards LiLiCorr's init from
    changes made on the DFlash2 side of the shared class.
    """

    CONV_KWARGS = {"conv_kernel_size": 2, "conv_group_size": 8}

    def _conv_converted(self, **arch_overrides):
        config = _get_lilicorr_config()
        config["dflash_architecture_config"].update(self.CONV_KWARGS)
        config["dflash_architecture_config"].update(arch_overrides)
        model = get_tiny_llama(num_hidden_layers=4)
        mtsp.convert(model, [("dflash", config)])
        return model

    def test_convs_replace_the_no_op_wrappers(self):
        """Both sublayer wrappers on every draft layer become a real convolution."""
        from modelopt.torch.speculative.plugins.modeling_dflash2 import DFlashGroupedConv

        module = self._conv_converted().dflash_module
        assert len(module.layers) == NUM_DRAFT_LAYERS
        for layer in module.layers:
            for wrapper_name in ("attention_conv", "mlp_conv"):
                conv = getattr(layer, wrapper_name)
                assert isinstance(conv, DFlashGroupedConv)
                assert conv.taps == self.CONV_KWARGS["conv_kernel_size"]
                assert conv.group_size == self.CONV_KWARGS["conv_group_size"]

    def test_plain_lilicorr_keeps_the_no_op_wrappers(self):
        """Without the two geometry keys the draft is the plain reranker."""
        from modelopt.torch.speculative.plugins.modeling_dflash import _IdentitySublayerWrapper

        module = _converted().dflash_module
        for layer in module.layers:
            assert isinstance(layer.attention_conv, _IdentitySublayerWrapper)
            assert isinstance(layer.mlp_conv, _IdentitySublayerWrapper)

    def test_default_init_is_an_exact_identity(self):
        """`conv_projection_init_std` defaults to 0, so a conv run starts as the plain reranker.

        This is LiLiCorr's own choice, written by `_install_sublayer_convs` after the
        conv is constructed. It must not depend on how `DFlashGroupedConv` happens to
        initialize itself for DFlash2.
        """
        module = self._conv_converted().dflash_module
        for layer in module.layers:
            for wrapper_name in ("attention_conv", "mlp_conv"):
                conv = getattr(layer, wrapper_name)
                assert conv.kernel_projection.weight.abs().max() == 0.0

        conv = module.layers[0].attention_conv.double()
        x = torch.randn(2, SEQ_LEN, conv.base_kernel.shape[-1], dtype=torch.double)
        assert torch.equal(conv.finish(*conv.prepare(x)), x)

    def test_non_zero_init_std_perturbs_the_start(self):
        """A non-zero `conv_projection_init_std` is still honoured, and only LiLiCorr sets it."""
        module = self._conv_converted(conv_projection_init_std=0.5).dflash_module
        for layer in module.layers:
            for wrapper_name in ("attention_conv", "mlp_conv"):
                conv = getattr(layer, wrapper_name)
                assert conv.kernel_projection.weight.abs().max() > 0.0

        conv = module.layers[0].attention_conv.double()
        x = torch.randn(2, SEQ_LEN, conv.base_kernel.shape[-1], dtype=torch.double)
        assert not torch.allclose(conv.finish(*conv.prepare(x)), x)

    def test_forward_trains_the_convs(self):
        """The conv path produces a finite loss and gradients reach the convolutions."""
        model = self._conv_converted()
        model.train()
        out = model(**_make_batch(model.dflash_config.vocab_size))
        assert torch.isfinite(out.loss).all()
        out.loss.backward()

        for layer in model.dflash_module.layers:
            for wrapper_name in ("attention_conv", "mlp_conv"):
                conv = getattr(layer, wrapper_name)
                for grad in (conv.base_kernel.grad, conv.kernel_projection.weight.grad):
                    assert grad is not None and torch.isfinite(grad).all()
                    assert grad.abs().sum() > 0

    def test_one_geometry_key_alone_is_rejected(self):
        """Half the geometry would silently build a draft with no convolutions."""
        config = _get_lilicorr_config()
        config["dflash_architecture_config"]["conv_kernel_size"] = 2
        model = get_tiny_llama(num_hidden_layers=4)
        with pytest.raises(ValueError, match="conv_kernel_size"):
            mtsp.convert(model, [("dflash", config)])


class TestLiLiCorrOptimization:
    """The objective is trainable: a fixed batch is driven down.

    Run in float32 — the tiny model is created in bfloat16, whose optimizer steps are
    too coarse to show a trend over a handful of iterations.
    """

    def test_single_batch_overfit(self):
        torch.manual_seed(0)
        model = _converted().float()
        model.train()
        batch = _make_batch(model.dflash_config.vocab_size)

        trainable = [p for p in model.dflash_module.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable, lr=1e-2)

        losses = []
        for _ in range(40):
            optimizer.zero_grad()
            out = model(**batch)
            out.loss.backward()
            optimizer.step()
            losses.append(out.draft_metrics["lilicorr_loss"].item())

        assert all(math.isfinite(loss) for loss in losses), losses
        # A trend, not two endpoints. The DFlash forward draws its own masks, so successive
        # steps see different supervision and a single first-vs-last comparison is noise as
        # much as signal.
        head, tail = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
        assert tail < head, (head, tail, losses)


class TestLiLiCorrExporter:
    """The export contract the serving loader rebuilds the head from."""

    def _export(self, tmp_path, **kwargs):
        model = _converted(**kwargs)
        export_dir = tmp_path / "exported"
        model.get_exporter().export(export_dir)
        return export_dir

    def test_export_weight_keys(self, tmp_path):
        """Head tensors ship under `lilicorr.*`, with no training-time prefix."""
        state_dict = load_file(str(self._export(tmp_path) / "model.safetensors"))
        for key in state_dict:
            assert "dflash_module." not in key
            assert "rotary_emb" not in key
        for name in HEAD_PARAM_NAMES:
            assert f"lilicorr.{name}" in state_dict, name
        # The backbone is exported unchanged alongside it.
        assert "fc.weight" in state_dict
        assert "norm.weight" in state_dict

    def test_export_config_declares_the_lilicorr_architecture(self, tmp_path):
        """`architectures` is the serving router.

        A checkpoint that declares DFlashDraftModel loads as plain DFlash and silently
        ignores the head, which reads as a small acceptance delta rather than an error.
        """
        with open(self._export(tmp_path) / "config.json") as f:
            config = json.load(f)
        assert config["architectures"] == ["LiLiCorrDraftModel"]

        dflash_config = config["dflash_config"]
        assert dflash_config["projector_type"] == "lilicorr"
        assert dflash_config["lilicorr_enabled"] is True
        assert dflash_config["lilicorr_candidate_topk"] == CANDIDATE_TOPK
        assert dflash_config["lilicorr_hidden_size"] == HEAD_HIDDEN
        assert dflash_config["lilicorr_factor_dim"] == FACTOR_DIM
        assert dflash_config["lilicorr_num_layers"] == HEAD_LAYERS
        assert dflash_config["lilicorr_num_heads"] == HEAD_ATTENTION_HEADS
        assert dflash_config["lilicorr_mlp_ratio"] == 2.0
        assert dflash_config["lilicorr_logit_scale"] == 8.0
        assert dflash_config["lilicorr_vector_eps"] == 1.0e-4
        # The DFlash fields the backbone still needs.
        assert "mask_token_id" in dflash_config
        assert "target_layer_ids" in dflash_config

    def test_exported_geometry_matches_the_exported_weights(self, tmp_path):
        """Geometry is read off the built head, so it cannot drift from the tensors."""
        export_dir = self._export(tmp_path)
        state_dict = load_file(str(export_dir / "model.safetensors"))
        with open(export_dir / "config.json") as f:
            dflash_config = json.load(f)["dflash_config"]
        out_head = state_dict["lilicorr.out_head.weight"]
        assert out_head.shape == (
            dflash_config["lilicorr_factor_dim"],
            dflash_config["lilicorr_hidden_size"],
        )
        rank_embedding = state_dict["lilicorr.rank_embedding"]
        assert rank_embedding.shape[-2] == dflash_config["lilicorr_candidate_topk"]

    def test_export_round_trips_under_the_serving_names(self, tmp_path):
        """The export names the reranker MLPs as vLLM/SGLang do and reloads tensor for tensor."""
        source = _converted()
        torch.manual_seed(0)
        with torch.no_grad():
            for param in source.dflash_module.lilicorr.parameters():
                param.copy_(torch.randn_like(param))  # distinct values, so a swap is caught
        export_dir = tmp_path / "drafter"
        source.get_exporter().export(export_dir)

        state_dict = load_file(str(export_dir / "model.safetensors"))
        mlp_keys = {
            k for k in state_dict if k.startswith("lilicorr.") and ("feature_" in k or ".mlp." in k)
        }
        assert mlp_keys == {
            "lilicorr.feature_norm.weight",
            "lilicorr.feature_norm.bias",
            *(
                f"lilicorr.{mlp}.{proj}.{leaf}"
                for mlp in ["feature_mlp"] + [f"layers.{i}.mlp" for i in range(HEAD_LAYERS)]
                for proj in ("up_proj", "down_proj")
                for leaf in ("weight", "bias")
            ),
        }

        warm = _converted(dflash_init_checkpoint=str(export_dir))
        expected = dict(source.dflash_module.lilicorr.named_parameters())
        for name, param in warm.dflash_module.lilicorr.named_parameters():
            assert torch.equal(param, expected[name]), name

    def test_positional_names_from_older_releases_still_load(self):
        """Heads saved by ModelOpt 0.47/0.48 used positional ``nn.Sequential`` names."""
        module = _converted().dflash_module
        current = {
            k: torch.randn_like(v) if v.is_floating_point() else v.clone()
            for k, v in module.state_dict().items()
        }
        positional = {}
        for key, value in current.items():
            for new, old in (
                ("lilicorr.feature_norm.", "lilicorr.feature_mlp.0."),
                ("lilicorr.feature_mlp.up_proj.", "lilicorr.feature_mlp.1."),
                ("lilicorr.feature_mlp.down_proj.", "lilicorr.feature_mlp.3."),
                (".mlp.up_proj.", ".mlp.0."),
                (".mlp.down_proj.", ".mlp.2."),
            ):
                if key.startswith("lilicorr.") and new in key:
                    key = key.replace(new, old, 1)
                    break
            positional[key] = value
        assert positional.keys() != current.keys()

        result = module.load_state_dict(positional, strict=True)
        assert not result.missing_keys and not result.unexpected_keys
        for key, value in module.state_dict().items():
            assert torch.equal(value, current[key]), key


class TestLiLiCorrRoundTrip:
    """The head survives a modelopt save/restore and an exported warm start.

    Both go through ``modify`` again, so they also check that the objective fields
    round-trip through ``modelopt_state`` — a restore that lost them would raise on the
    all-or-nothing validation rather than train a different composition.
    """

    def test_save_and_restore(self, tmp_path):
        mto.enable_huggingface_checkpointing()
        reference = _converted()
        reference.save_pretrained(tmp_path / "modelopt_model")

        restored = AutoModelForCausalLM.from_pretrained(tmp_path / "modelopt_model")
        assert isinstance(restored, HFLiLiCorrModel)
        assert restored.dflash_lilicorr_w_ce == VARIANTS["base"]["w_ce"]
        assert restored.dflash_lilicorr_w_pen == VARIANTS["base"]["w_pen"]

        reference_params = dict(reference.dflash_module.named_parameters())
        for name, param in restored.dflash_module.named_parameters():
            # Cast to the loaded dtype: transformers <5 ignores the config's dtype and
            # loads fp32 regardless, and allclose raises on mismatched dtypes.
            assert torch.allclose(param, reference_params[name].to(param.dtype)), name

    def test_warm_start_from_an_exported_drafter(self, tmp_path):
        """An exported checkpoint reloads through the same key names it was written with."""
        source = _converted()
        with torch.no_grad():
            for param in source.dflash_module.parameters():
                param.fill_(0.125)
        export_dir = tmp_path / "drafter"
        source.get_exporter().export(export_dir)

        warm = _converted(dflash_init_checkpoint=str(export_dir))
        for name, param in warm.dflash_module.named_parameters():
            assert torch.allclose(param, torch.full_like(param, 0.125)), name

    def test_head_state_dict_round_trips_strictly(self):
        """The head's own key layout is complete: no missing or unexpected entries.

        There is one spelling of the head, ``lilicorr.*``, and it is the exported one.
        """
        module = _converted().dflash_module
        canonical = dict(module.state_dict())
        key = "lilicorr.out_head.weight"
        canonical[key] = torch.full_like(canonical[key], 0.25)
        result = module.load_state_dict(canonical, strict=True)
        assert not result.missing_keys and not result.unexpected_keys
        weight = module.lilicorr.out_head.weight
        assert torch.allclose(weight, torch.full_like(weight, 0.25))
