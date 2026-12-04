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

"""An MTP head that the model's forward skips is calibrated, and only while calibrating."""

import copy
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import modelopt.torch.quantization as mtq
from modelopt.torch.models import hf
from modelopt.torch.models.mtp_calibration import install_mtp_calibration_forward
from modelopt.torch.quantization.utils.calib_utils import GPTQHelper

VOCAB, HIDDEN, NUM_EXPERTS = 32, 16, 2


class _MTPHead(nn.Module):
    def __init__(self, experts=None):
        super().__init__()
        self.eh_proj = nn.Linear(2 * HIDDEN, HIDDEN)
        self.experts = experts  # fused MoE experts; every token goes to all of them

    def forward(self, input_ids, hidden_states, embed_tokens, attention_mask=None):
        if attention_mask is not None:  # padded positions contribute nothing
            hidden_states = hidden_states * attention_mask[..., None]
        next_ids = F.pad(input_ids[:, 1:], (0, 1))
        out = self.eh_proj(torch.cat([embed_tokens(next_ids), hidden_states], dim=-1))
        if self.experts is None:
            return out
        tokens = out.flatten(0, 1)
        index = torch.arange(NUM_EXPERTS).expand(len(tokens), NUM_EXPERTS)
        return self.experts(tokens, index, torch.full(index.shape, 1 / NUM_EXPERTS))


class _Decoder(nn.Module):
    def __init__(self, experts=None):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.layer = nn.Linear(HIDDEN, HIDDEN)
        self.mtp = _MTPHead(experts)
        self.mtp_calls = 0

    def get_mtp_hidden_states(self, input_ids, hidden_states, attention_mask=None):
        self.mtp_calls += 1
        return self.mtp(input_ids, hidden_states, self.embed_tokens, attention_mask)

    def forward(self, inputs_embeds, attention_mask=None):
        return SimpleNamespace(last_hidden_state=self.layer(inputs_embeds))


class _Model(nn.Module):
    """A multimodal-style wrapper: the decoder gets embeddings only, and the MTP head runs on request."""

    def __init__(self, experts=None):
        super().__init__()
        self.model = _Decoder(experts)
        self.lm_head = nn.Linear(HIDDEN, VOCAB)

    def forward(self, input_ids, attention_mask=None, run_mtp=False):
        out = self.model(self.model.embed_tokens(input_ids), attention_mask=attention_mask)
        if run_mtp:
            self.model.get_mtp_hidden_states(input_ids, out.last_hidden_state, attention_mask)
        return self.lm_head(out.last_hidden_state)


def _calibrate(prepare=True):
    torch.manual_seed(0)
    model = _Model()
    if prepare:
        hf.prepare_model_for_calibration(model)
        hf.prepare_model_for_calibration(model)  # idempotent: still one MTP forward per batch
    data = [torch.randint(0, VOCAB, (2, 8)) for _ in range(2)]
    cfg = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    # the default exclusions disable every '*mtp.*' quantizer; a recipe that quantizes the head re-enables it
    cfg["quant_cfg"].append({"quantizer_name": "*mtp.*", "enable": True})
    return mtq.quantize(model, cfg, lambda m: [m(ids) for ids in data])


@pytest.mark.parametrize("prepare", [True, False])
def test_skipped_mtp_head_is_calibrated(prepare):
    model = _calibrate(prepare)
    assert (model.model.mtp.eh_proj.input_quantizer.amax is not None) == prepare
    assert model.model.mtp_calls == (2 if prepare else 0)  # one per calibration batch

    model(torch.randint(0, VOCAB, (2, 8)))  # outside calibration the head stays skipped
    assert model.model.mtp_calls == (2 if prepare else 0)


@pytest.mark.parametrize("as_kwargs", [False, True])
def test_mtp_head_gets_the_token_ids_and_mask_of_the_model_call(as_kwargs):
    model = _calibrate()
    seen = []
    model.model.mtp.register_forward_pre_hook(
        lambda _m, args: seen.append((args[0].clone(), args[3]))
    )
    quantizer = model.model.mtp.eh_proj.input_quantizer
    quantizer.enable_calib()  # another calibration pass, e.g. a re-calibration by AutoQuantize
    ids = torch.randint(0, VOCAB, (2, 8))
    mask = torch.ones_like(ids)
    mask[0, -3:] = 0  # a padded row
    model(input_ids=ids, attention_mask=mask) if as_kwargs else model(ids, mask)
    quantizer.disable_calib()
    assert len(seen) == 1
    seen_ids, seen_mask = seen[0]
    assert torch.equal(seen_ids, ids)
    assert seen_mask is not None
    assert torch.equal(seen_mask, mask)


def test_models_without_mtp_head_are_left_alone():
    model = nn.Sequential(nn.Linear(HIDDEN, HIDDEN))
    assert not install_mtp_calibration_forward(model)
    assert not model._forward_pre_hooks


def _weight_search(method, quantizer_name, monkeypatch, experts=None):
    """Run ``method`` with only ``quantizer_name`` on; return the model and how much MTP input it collected."""
    torch.manual_seed(0)
    model = _Model(experts)
    hf.prepare_model_for_calibration(model)
    gptq_batches = Counter()
    accumulate = GPTQHelper.accumulate

    def counting_accumulate(helper, inputs):
        gptq_batches[helper.name] += 1
        accumulate(helper, inputs)

    monkeypatch.setattr(GPTQHelper, "accumulate", counting_accumulate)
    cfg = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": quantizer_name, "cfg": {"num_bits": 8, "axis": 0}},
        ],
        # debug keeps the AWQ and local-Hessian statistics on the model
        "algorithm": {"method": method} if method == "gptq" else {"method": method, "debug": True},
    }
    data = [torch.randint(0, VOCAB, (2, 8)) for _ in range(2)]
    mtq.quantize(model, cfg, lambda m: [m(ids) for ids in data])
    if method == "gptq":
        collected = [n for name, n in gptq_batches.items() if ".mtp." in name]
    elif method == "local_hessian":
        collected = [acc.num_samples for acc in model._local_hessian_accumulators.values()]
    else:
        collected = [model.model.mtp.eh_proj.awq_lite.num_cache_steps]
    return model, collected


def _assert_collected_only_while_calibrating(model, collected):
    assert collected
    assert all(n > 0 for n in collected)
    calls = model.model.mtp_calls
    model(torch.randint(0, VOCAB, (2, 8)))
    assert model.model.mtp_calls == calls


@pytest.mark.parametrize("method", ["awq_lite", "gptq", "local_hessian"])
def test_weight_searches_get_mtp_inputs_with_input_quantizers_off(method, monkeypatch):
    """With every activation quantizer off, only the weight search's input collector asks for the head."""
    model, collected = _weight_search(method, "*mtp.eh_proj.weight_quantizer", monkeypatch)
    _assert_collected_only_while_calibrating(model, collected)


@pytest.mark.parametrize("method", ["gptq", "local_hessian"])
def test_fused_expert_searches_get_mtp_inputs(method, monkeypatch):
    """Fused experts' collectors hook their (disabled) input quantizers instead of the experts module."""
    pytest.importorskip("modelopt.torch.quantization.plugins.huggingface")
    from transformers import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

    config = Qwen3MoeConfig(
        hidden_size=HIDDEN,
        moe_intermediate_size=2 * HIDDEN,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=NUM_EXPERTS,
    )
    torch.manual_seed(0)
    experts = Qwen3MoeExperts(config)
    nn.init.normal_(experts.gate_up_proj, std=0.2)
    nn.init.normal_(experts.down_proj, std=0.2)
    model, collected = _weight_search(
        method, "*mtp.experts*weight_quantizer*", monkeypatch, experts
    )
    _assert_collected_only_while_calibrating(model, collected)
