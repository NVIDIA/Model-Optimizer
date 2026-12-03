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
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import modelopt.torch.quantization as mtq
from modelopt.torch.models import hf
from modelopt.torch.models.mtp_calibration import install_mtp_calibration_forward

VOCAB, HIDDEN = 32, 16


class _MTPHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.eh_proj = nn.Linear(2 * HIDDEN, HIDDEN)

    def forward(self, input_ids, hidden_states, embed_tokens):
        next_ids = F.pad(input_ids[:, 1:], (0, 1))
        return self.eh_proj(torch.cat([embed_tokens(next_ids), hidden_states], dim=-1))


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.layer = nn.Linear(HIDDEN, HIDDEN)
        self.mtp = _MTPHead()
        self.mtp_calls = 0

    def get_mtp_hidden_states(self, input_ids, hidden_states, attention_mask=None):
        self.mtp_calls += 1
        return self.mtp(input_ids, hidden_states, self.embed_tokens)

    def forward(self, inputs_embeds, attention_mask=None):
        return SimpleNamespace(last_hidden_state=self.layer(inputs_embeds))


class _Model(nn.Module):
    """A multimodal-style wrapper: the decoder gets embeddings only, and the MTP head runs on request."""

    def __init__(self):
        super().__init__()
        self.model = _Decoder()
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


@pytest.mark.parametrize("ids_as_kwarg", [False, True])
def test_mtp_head_gets_the_token_ids_of_the_model_call(ids_as_kwarg):
    model = _calibrate()
    seen = []
    model.model.mtp.register_forward_pre_hook(lambda _m, args: seen.append(args[0].clone()))
    quantizer = model.model.mtp.eh_proj.input_quantizer
    quantizer.enable_calib()  # another calibration pass, e.g. a re-calibration by AutoQuantize
    ids = torch.randint(0, VOCAB, (2, 8))
    model(input_ids=ids) if ids_as_kwarg else model(ids)
    quantizer.disable_calib()
    assert len(seen) == 1
    assert torch.equal(seen[0], ids)


def test_models_without_mtp_head_are_left_alone():
    model = nn.Sequential(nn.Linear(HIDDEN, HIDDEN))
    assert not install_mtp_calibration_forward(model)
    assert not model._forward_pre_hooks
