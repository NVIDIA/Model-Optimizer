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

import sys
from pathlib import Path

import pytest
import torch
from _test_utils.torch.transformers_models import get_tiny_qwen3

import modelopt.torch.quantization as mtq

_HF_PTQ_DIR = Path(__file__).resolve().parents[3] / "examples" / "hf_ptq"
if str(_HF_PTQ_DIR) not in sys.path:
    sys.path.insert(0, str(_HF_PTQ_DIR))

import kld_eval

PROMPTS = [[1, 2, 3, 4, 5], [6, 7, 8]]


def test_kld_is_zero_before_quantization_and_positive_after(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    model = get_tiny_qwen3().eval()

    rng_state = torch.get_rng_state()
    reference = kld_eval.collect_reference(
        model,
        PROMPTS,
        pad_token_id=0,
        max_new_tokens=8,
        generation_batch_size=2,
        top_k=16,
        score_tokens=4,
        seed=7,
    )
    # Collecting the reference must not shift the RNG that calibration draws from next.
    assert torch.equal(torch.get_rng_state(), rng_state)

    assert kld_eval.score(model, reference) == pytest.approx(0.0, abs=1e-6)

    mtq.quantize(model, mtq.INT8_DEFAULT_CFG, lambda m: m(torch.tensor([PROMPTS[0]])))
    assert kld_eval.score(model, reference) > 1e-6

    assert not any(tmp_path.iterdir()), "the evaluation must not write files"


def test_reference_is_one_greedy_continuation_per_prompt_whatever_the_generation_config():
    model = get_tiny_qwen3().eval()
    options = {"pad_token_id": 0, "max_new_tokens": 8, "generation_batch_size": 2}
    options |= {"top_k": 16, "score_tokens": 4, "seed": 7}
    greedy = kld_eval.collect_reference(model, PROMPTS, **options)

    shipped = model.generation_config
    shipped.num_beams = 2
    shipped.num_return_sequences = 2
    shipped.return_dict_in_generate = True
    # Logits processors change which token is greedy; banning every greedy token forces a change.
    shipped.suppress_tokens = sorted({t for s in greedy for t in s.continuation})
    shipped.repetition_penalty = 100.0
    reference = kld_eval.collect_reference(model, PROMPTS, **options)

    assert [s.continuation for s in reference] == [s.continuation for s in greedy]
    assert model.generation_config is shipped


def test_conditional_top_k_kl_ignores_probability_moved_outside_the_top_k():
    model = get_tiny_qwen3().eval()
    options = {"pad_token_id": 0, "max_new_tokens": 8, "generation_batch_size": 2}
    options |= {"score_tokens": 4, "seed": 7}
    top_1 = kld_eval.collect_reference(model, PROMPTS, top_k=1, **options)
    top_16 = kld_eval.collect_reference(model, PROMPTS, top_k=16, **options)

    with torch.no_grad():
        model.lm_head.weight.normal_()  # the model now prefers other tokens

    # Renormalized over one token, both distributions are certain of it: the score cannot move.
    assert kld_eval.score(model, top_1) == pytest.approx(0.0, abs=1e-6)
    assert kld_eval.score(model, top_16) > 1e-3
