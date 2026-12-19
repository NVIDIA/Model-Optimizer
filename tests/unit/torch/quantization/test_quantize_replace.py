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

"""Tests for modelopt.torch.quantization.quantize level APIs."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from _test_utils.torch.quantization.models import (
    SDPAAttention,
    SimpleConv,
    SimpleConvLinear,
    SimpleLinear,
)

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.plugins import custom
from modelopt.torch.utils.distributed import DistributionPlan, set_distribution_plan


def _is_quantized_linear_conv(module):
    return hasattr(module, "weight_quantizer") and hasattr(module, "input_quantizer")


@pytest.mark.parametrize("model_cls", [SimpleLinear, SimpleConv, SimpleConvLinear, SDPAAttention])
def test_quantize_replace(model_cls):
    if model_cls == SDPAAttention:
        mtq.plugins.register_attention_for_kv_quant(SDPAAttention)
    model_ref = model_cls()
    model_atq = model_cls()
    model_atq.load_state_dict(model_ref.state_dict())
    dummy_input = model_cls.get_input()

    mtq.replace_quant_module(model_atq)

    for name, module in model_atq.named_modules():
        assert not isinstance(module, nn.Conv2d) or _is_quantized_linear_conv(module)
        assert not isinstance(module, nn.Linear) or _is_quantized_linear_conv(module)

    mtq.set_quantizer_attributes_partial(model_atq, "*", {"enable": False})

    out_ref = model_ref(dummy_input)
    out_atq = model_atq(dummy_input)

    assert torch.allclose(out_ref, out_atq)

    if model_cls == SDPAAttention:
        mtq.unregister(SDPAAttention)


@pytest.mark.parametrize("plugins", ["CUSTOM_MODEL_PLUGINS", "CUSTOM_POST_CONVERSION_PLUGINS"])
def test_plugin_callbacks_get_the_facts_they_name(monkeypatch, plugins):
    """A callback gets the facts about the model it names a parameter for; one taking only the
    model, as one registered outside ModelOpt may, gets only the model."""
    model = SimpleLinear()
    model.config = SimpleNamespace(model_type="llama")
    plan = DistributionPlan()
    set_distribution_plan(model, plan)
    got = {}

    def names_facts(model, *, model_type, plan):
        got["facts"] = (model_type, plan)

    def takes_the_model(model):
        got["model"] = model

    monkeypatch.setattr(custom, plugins, {names_facts, takes_the_model})
    mtq.quantize(
        model, {"quant_cfg": [{"quantizer_name": "*", "enable": False}], "algorithm": None}
    )

    assert got == {"facts": ("llama", plan), "model": model}
