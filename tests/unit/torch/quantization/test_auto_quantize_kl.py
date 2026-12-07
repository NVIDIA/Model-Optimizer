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

import copy

import pytest
import torch
import torch.nn.functional as F

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization._auto_quantize_kl import SCORE_MASK_KEY, TopKReference


def _direct_kl(base, candidate, mask, top_k):
    """Per sequence, the mean over its scored positions of the renormalized top-k KL; summed."""
    total = 0.0
    for b, q, m in zip(base, candidate, mask):
        if not m.any():
            continue
        kls = []
        for position in m.nonzero().flatten():
            values, ids = b[position].topk(top_k)
            log_p = F.log_softmax(values, -1)
            log_q = F.log_softmax(q[position][ids], -1)
            kls.append((log_p.exp() * (log_p - log_q)).sum())
        total += torch.stack(kls).mean()
    return total


@pytest.mark.parametrize("top_k", [3, 64])
def test_top_k_reference_matches_direct_kl(top_k):
    torch.manual_seed(0)
    base, candidate = torch.randn(3, 5, 16), torch.randn(3, 5, 16, requires_grad=True)
    attention_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0]])
    reference = TopKReference(base, {"attention_mask": attention_mask}, None, top_k)
    assert (reference.num_sequences, reference.num_positions) == (2, 8)
    kl = reference.kl(candidate)
    expected = _direct_kl(base, candidate, attention_mask.bool(), min(top_k, 16))
    assert kl.item() == pytest.approx(expected.item(), rel=1e-5)
    kl.backward()  # aumann_shapley backpropagates through it
    assert candidate.grad.abs().sum() > 0
    if top_k >= 16:  # the whole vocabulary is the full KL
        log_p, log_q = F.log_softmax(base, -1), F.log_softmax(candidate, -1)
        full = (log_p.exp() * (log_p - log_q)).sum(-1)
        assert kl.item() == pytest.approx((full[0].mean() + full[1, :3].mean()).item(), rel=1e-5)

    # A score mask takes precedence over the attention mask; 2-D logits are one sequence.
    score_mask = torch.zeros(3, 5, dtype=torch.bool)
    score_mask[2, 1] = True
    masked = TopKReference(base, {"attention_mask": attention_mask}, score_mask, top_k)
    flat = TopKReference(base[2], None, score_mask[2], top_k)
    assert masked.kl(candidate).item() == pytest.approx(flat.kl(candidate[2]).item())
    with pytest.raises(ValueError, match="positions"):
        TopKReference(base, None, score_mask[0], top_k)
    with pytest.raises(ValueError, match="do not match"):
        reference.kl(candidate[:2])


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.fc = torch.nn.Linear(32, 32)
            self.lm_head = torch.nn.Linear(32, 64)

    def forward(self, x):
        return self.lm_head(torch.relu(self.fc(x)))


@pytest.mark.parametrize("method", ["kl_div", "aumann_shapley"])
def test_score_data_loader_scores_a_mean_per_sequence(tmp_path, method):
    model = _Model()
    generator = torch.Generator().manual_seed(1)
    calib = [{"x": torch.randn(2, 4, 32, generator=generator), "tag": "calib"}]
    sequence = torch.randn(1, 4, 32, generator=generator)
    unscored = torch.randn(1, 4, 32, generator=generator)
    # Batches of one shape compute each sequence's logits bit for bit alike.
    twice = {"x": torch.cat([sequence, sequence]), "tag": "score"}
    # A sequence the score mask leaves out counts neither positions nor sequences.
    padded = {
        "x": torch.cat([sequence, unscored]),
        SCORE_MASK_KEY: torch.tensor([[True] * 4, [False] * 4]),
        "tag": "score",
    }
    seen = []

    def search(score_batches, checkpoint=None, kl_measure="conditional_top_k"):
        def forward_step(model, batch):
            assert SCORE_MASK_KEY not in batch
            seen.append(batch["tag"])
            return model(batch["x"])

        _, state = mtq.auto_quantize(
            copy.deepcopy(model),
            constraints={"effective_bits": 6.0},
            quantization_formats=[mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG],
            data_loader=calib,
            forward_step=forward_step,
            num_calib_steps=1,
            num_score_steps=len(score_batches),
            method={"method": method, "kl_measure": kl_measure},
            score_data_loader=score_batches if kl_measure == "conditional_top_k" else None,
            checkpoint=checkpoint,
        )
        assert state["scored_kl_measure"] == kl_measure
        return {name: stats["scores"] for name, stats in state["candidate_stats"].items()}

    checkpoint = str(tmp_path / "search.pth")
    expected = search([twice], checkpoint)
    assert "score" in seen and seen == sorted(seen)  # calibration batches only calibrate
    # Each sequence weighs the same however the batches group them.
    for batches in ([twice, twice], [padded]):
        for name, scores in search(batches).items():
            assert scores == pytest.approx(expected[name], rel=1e-5, abs=1e-12)
    # Scores taken under one measure are never resumed under the other.
    with pytest.raises(ValueError, match="scoring options"):
        search([twice], checkpoint, kl_measure="full_vocab_sum")
