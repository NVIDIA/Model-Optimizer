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

"""Initialization of floating QAD weights through configured quantizers."""

import copy

import pytest
import torch
from torch import nn

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.nn.modules.tensor_quantizer as quantizer_module
from modelopt.torch.quantization.utils import enable_weight_cache, weight_cache_scope

SEQUENTIAL_CFG = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {
            "quantizer_name": "*weight_quantizer",
            "cfg": [
                {"num_bits": 8, "axis": 0},
                {"num_bits": 4, "axis": 0},
            ],
            "enable": True,
        },
    ],
    "algorithm": "max",
}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "config",
    [mtq.INT8_DEFAULT_CFG, mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.FP8_DEFAULT_CFG, SEQUENTIAL_CFG],
)
def test_initialize_qdq_weights_preserves_state_and_initializes_frozen_weights(config, dtype):
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(256, 16), nn.Linear(16, 8)).to(dtype=dtype)
    inputs = torch.randn(2, 256, dtype=dtype)
    mtq.quantize(model, copy.deepcopy(config), lambda m: m(inputs))
    model[1].requires_grad_(False)
    expected = [layer.weight_quantizer(layer.weight).detach().clone() for layer in model]
    parameters = dict(model.named_parameters())
    frozen = {name: p.detach().clone() for name, p in parameters.items() if name.endswith("bias")}
    buffers = {name: b.clone() for name, b in model.named_buffers()}
    state = copy.deepcopy(mto.modelopt_state(model))

    assert mtq.initialize_qdq_weights(model) is model

    for layer, weight in zip(model, expected):
        torch.testing.assert_close(layer.weight, weight, rtol=0, atol=0)
    assert model[0].weight.dtype == dtype
    assert all(p is parameters[name] for name, p in model.named_parameters())
    for name, value in frozen.items():
        torch.testing.assert_close(parameters[name], value, rtol=0, atol=0)
    for name, buffer in model.named_buffers():
        torch.testing.assert_close(buffer, buffers[name], rtol=0, atol=0)
    assert mto.modelopt_state(model) == state
    assert model[0].weight_quantizer.is_enabled


def test_initialize_qdq_weights_undoes_pre_scale():
    model = nn.Linear(16, 8, bias=False)
    mtq.quantize(model, mtq.INT8_WEIGHT_ONLY_CFG, lambda m: m(torch.randn(2, 16)))
    quantizer = model.weight_quantizer
    quantizer.pre_quant_scale = torch.linspace(0.5, 2.0, 16)
    expected = quantizer(model.weight).detach() / quantizer.pre_quant_scale
    scale = quantizer.pre_quant_scale.clone()
    mtq.initialize_qdq_weights(model)
    torch.testing.assert_close(model.weight, expected)
    torch.testing.assert_close(quantizer.pre_quant_scale, scale, rtol=0, atol=0)
    assert quantizer.is_enabled


@pytest.mark.parametrize(
    "alias",
    [
        "quantized",
        "transpose",
        "disabled",
        "unquantized",
        "frozen_bias",
        "parameter_alias",
    ],
)
def test_initialize_qdq_weights_refuses_ambiguous_alias_before_changes(alias):
    model = nn.ModuleList([nn.Linear(16, 16), nn.Linear(16, 16)])
    if alias not in {"frozen_bias", "parameter_alias"}:
        model[1].weight = nn.Parameter(
            model[0].weight.T if alias == "transpose" else model[0].weight
        )
    mtq.quantize(
        model, mtq.INT8_WEIGHT_ONLY_CFG, lambda modules: [m(torch.randn(2, 16)) for m in modules]
    )
    if alias == "frozen_bias":
        model[1].bias = nn.Parameter(model[0].weight[0], requires_grad=False)
    elif alias == "parameter_alias":
        model[0].extra_parameter = model[0].weight
    elif alias == "disabled":
        model[1].weight_quantizer.disable()
    elif alias == "unquantized":
        weight = model[1].weight
        model[1] = nn.Linear(16, 16)
        model[1].weight = weight
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    with pytest.raises(ValueError):
        mtq.initialize_qdq_weights(model)
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("scale", [torch.zeros(16), torch.ones(8), torch.ones(2, 16, 16)])
def test_initialize_qdq_weights_validates_all_scales_before_changes(scale):
    model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16))
    mtq.quantize(model, mtq.INT8_WEIGHT_ONLY_CFG, lambda m: m(torch.randn(2, 16)))
    model[1].weight_quantizer.pre_quant_scale = scale
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    with pytest.raises(ValueError):
        mtq.initialize_qdq_weights(model)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rotate_back", [False, True])
def test_initialize_qdq_weights_returns_to_latent_domain(monkeypatch, rotate_back, dtype):
    # CPU reference for the CUDA-only normalized Hadamard implementation.
    def hadamard(inputs, rotate_fp32=False, block_size=None):
        pairs = inputs.reshape(*inputs.shape[:-1], -1, 2)
        a, b = pairs.unbind(-1)
        return torch.stack((a + b, a - b), -1).reshape(inputs.shape) * (2**-0.5)

    monkeypatch.setattr(quantizer_module, "normalized_hadamard_transform", hadamard)
    torch.manual_seed(42)
    model = nn.Linear(16, 8, bias=False, dtype=dtype)
    inputs = torch.randn(2, 16, dtype=dtype)
    mtq.quantize(model, mtq.INT8_WEIGHT_ONLY_CFG, lambda m: m(inputs))
    q = model.weight_quantizer
    q.pre_quant_scale = torch.linspace(0.5, 2.0, 16, dtype=dtype)
    q.set_from_attribute_config(
        {"rotate": {"enable": True, "mode": "rotate_back" if rotate_back else "rotate"}}
    )
    transformed = q(model.weight).detach()
    expected = (transformed if rotate_back else hadamard(transformed)) / q.pre_quant_scale
    output_before = model(inputs).detach()
    mtq.initialize_qdq_weights(model)
    torch.testing.assert_close(model.weight, expected)
    relative_error = (
        model(inputs).float() - output_before.float()
    ).norm() / output_before.float().norm()
    assert relative_error < (0.03 if dtype == torch.bfloat16 else 1e-5)
    assert q.rotate_is_enabled and q.rotate_back_is_enabled == rotate_back


def test_initialize_qdq_weights_refuses_adapters_before_changes():
    model = nn.Linear(16, 8)
    mtq.quantize(model, mtq.INT8_WEIGHT_ONLY_CFG, lambda m: m(torch.randn(2, 16)))
    mtq.enable_quant_lora(model)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    with pytest.raises(ValueError, match="adapter-free"):
        mtq.initialize_qdq_weights(model)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("initialize_children", [False, True])
def test_initialize_mixed_weights_with_cache(initialize_children):
    model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16))
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {
                "quantizer_name": "0.weight_quantizer",
                "cfg": {"num_bits": 8, "axis": 0},
                "enable": True,
            },
            {
                "quantizer_name": "1.weight_quantizer",
                "cfg": {"num_bits": 4, "axis": 0},
                "enable": True,
            },
        ],
        "algorithm": "max",
    }
    inputs = torch.randn(2, 16)
    mtq.quantize(model, config, lambda m: m(inputs))
    expected = [layer.weight_quantizer(layer.weight).detach().clone() for layer in model]
    enable_weight_cache(model)
    with weight_cache_scope(model) as stats:
        baseline = model(inputs).detach()
        misses = stats.misses
        for target in model if initialize_children else [model]:
            mtq.initialize_qdq_weights(target)
        assert stats.retained_bytes == 0 and stats.misses == misses
        torch.testing.assert_close(model(inputs), baseline, rtol=0, atol=0)
    for layer, weight in zip(model, expected):
        torch.testing.assert_close(layer.weight, weight, rtol=0, atol=0)


def _external_attention(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v)


class ExternalAttention(nn.Module):
    """Attention that dispatches to an external function, so the class body has no matmul."""

    def forward(self, hidden_states):
        return _external_attention(hidden_states, hidden_states, hidden_states)


class SDPAAttention(nn.Module):
    def forward(self, hidden_states):
        return torch.nn.functional.scaled_dot_product_attention(
            hidden_states, hidden_states, hidden_states
        )


class ModelWithAttention(nn.Module):
    def __init__(self, attention_cls):
        super().__init__()
        self.proj = nn.Linear(8, 8)
        self.attention = attention_cls()

    def forward(self, x):
        return self.attention(self.proj(x))


def test_attention_check_warns_when_attention_stays_unquantized(recwarn):
    model = ModelWithAttention(ExternalAttention)
    inputs = torch.randn(1, 4, 8)
    mtq.quantize(model, copy.deepcopy(mtq.NVFP4_FP8_MHA_CONFIG), lambda m: m(inputs))

    messages = [str(w.message) for w in recwarn]
    assert any(
        "attention quantizers" in message and "unquantized" in message for message in messages
    )


def test_attention_check_quiet_for_registered_attention(recwarn):
    mtq.plugins.register_attention_for_kv_quant(SDPAAttention)
    try:
        model = ModelWithAttention(SDPAAttention)
        inputs = torch.randn(1, 4, 8)
        mtq.quantize(model, copy.deepcopy(mtq.NVFP4_FP8_MHA_CONFIG), lambda m: m(inputs))
    finally:
        mtq.unregister(SDPAAttention)

    assert not any("attention quantizers" in str(w.message) for w in recwarn)


_FP8_ATTENTION_CFG = {"num_bits": (4, 3), "axis": None}


@pytest.mark.parametrize(
    "config",
    [
        mtq.FP8_DEFAULT_CFG,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {"quantizer_name": "*weight_quantizer", "cfg": _FP8_ATTENTION_CFG, "enable": True},
                # output_quantizer is not an attention quantizer name.
                {"quantizer_name": "*output_quantizer", "cfg": _FP8_ATTENTION_CFG, "enable": True},
            ],
        },
    ],
)
def test_attention_check_quiet_without_attention_patterns(recwarn, config):
    model = ModelWithAttention(ExternalAttention)
    inputs = torch.randn(1, 4, 8)
    mtq.quantize(model, copy.deepcopy(config), lambda m: m(inputs))

    assert not any("attention quantizers" in str(w.message) for w in recwarn)


def test_attention_check_warns_on_scoped_character_class_pattern(recwarn):
    model = ModelWithAttention(ExternalAttention)
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": _FP8_ATTENTION_CFG, "enable": True},
            {
                "quantizer_name": "*block.*[kv]_bmm_quantizer",
                "cfg": _FP8_ATTENTION_CFG,
                "enable": True,
            },
        ],
    }
    inputs = torch.randn(1, 4, 8)
    mtq.quantize(model, config, lambda m: m(inputs))

    messages = [str(w.message) for w in recwarn]
    assert any(
        "attention quantizers" in message and "*block.*[kv]_bmm_quantizer" in message
        for message in messages
    )


class MLAGatheredAttention(nn.Module):
    """vLLM-MLA-style attention: its bmm quantizers exist but only via plugin registration."""

    def __init__(self):
        super().__init__()
        self.q_bmm_quantizer = quantizer_module.TensorQuantizer()
        self.kv_c_bmm_quantizer = quantizer_module.TensorQuantizer()
        self.k_pe_bmm_quantizer = quantizer_module.TensorQuantizer()

    def forward(self, hidden_states):
        return hidden_states


def test_attention_check_quiet_when_mla_quantizers_enabled(recwarn):
    model = MLAGatheredAttention()
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*kv_c_bmm_quantizer", "cfg": _FP8_ATTENTION_CFG, "enable": True},
            {"quantizer_name": "*k_pe_bmm_quantizer", "cfg": _FP8_ATTENTION_CFG, "enable": True},
        ],
    }
    inputs = torch.randn(1, 4, 8)
    mtq.quantize(model, config, lambda m: m(inputs))

    assert not any("attention quantizers" in str(w.message) for w in recwarn)


class SoftmaxOnlyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.softmax_quantizer = quantizer_module.TensorQuantizer()

    def forward(self, hidden_states):
        return hidden_states


def test_attention_check_warns_when_attention_quantizers_disabled(recwarn):
    model = SoftmaxOnlyAttention()
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*[qkv]_bmm_quantizer", "cfg": _FP8_ATTENTION_CFG, "enable": True},
        ],
    }
    inputs = torch.randn(1, 4, 8)
    mtq.quantize(model, config, lambda m: m(inputs))

    messages = [str(w.message) for w in recwarn]
    assert any("attention quantizers" in message and "disabled" in message for message in messages)


class SequentialAttention(nn.Module):
    """Attention whose k_bmm_quantizer is a SequentialQuantizer (list-valued cfg)."""

    def __init__(self):
        super().__init__()
        self.k_bmm_quantizer = quantizer_module.SequentialQuantizer(
            quantizer_module.TensorQuantizer(),
            quantizer_module.TensorQuantizer(),
        )

    def forward(self, hidden_states):
        return hidden_states


def test_attention_check_quiet_when_sequential_member_enabled(recwarn):
    model = SequentialAttention()
    config = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*k_bmm_quantizer.1", "cfg": _FP8_ATTENTION_CFG, "enable": True},
        ],
    }
    inputs = torch.randn(1, 4, 8)
    mtq.quantize(model, config, lambda m: m(inputs))

    assert isinstance(model.k_bmm_quantizer, quantizer_module.SequentialQuantizer)
    assert not model.k_bmm_quantizer[0].is_enabled
    assert model.k_bmm_quantizer[1].is_enabled
    assert not any("attention quantizers" in str(w.message) for w in recwarn)
