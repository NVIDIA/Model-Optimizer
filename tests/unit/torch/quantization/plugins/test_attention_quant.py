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

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from _test_utils.torch.quantization.attention import make_quant_attention
from _test_utils.torch.transformers_models import get_tiny_bert, get_tiny_llama, get_tiny_t5

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.plugins.huggingface import _QuantAttention

transformers = pytest.importorskip("transformers")


class MatmulAttention(nn.Module):
    def forward(self, hidden_states, **kwargs):
        q, k, v = hidden_states, hidden_states, hidden_states
        a = torch.softmax(torch.matmul(q, k.transpose(-2, -1)), dim=-1)
        return torch.matmul(a, v), None


class BMMAttention(nn.Module):
    def forward(self, hidden_states, **kwargs):
        q, k, v = hidden_states, hidden_states, hidden_states
        a = torch.softmax(torch.bmm(q, k.transpose(-2, -1)), dim=-1)
        return torch.bmm(a, v), None


class BinMatmulAttention(nn.Module):
    def forward(self, hidden_states, **kwargs):
        q, k, v = hidden_states, hidden_states, hidden_states
        return torch.softmax(q @ k.transpose(-2, -1), dim=-1) @ v, None


class SDPAAttention(nn.Module):
    def forward(self, hidden_states, **kwargs):
        q, k, v = hidden_states, hidden_states, hidden_states
        return F.scaled_dot_product_attention(q, k, v), None


class FlatMatmulAttention(nn.Module):
    def forward(self, q, k, v):
        scores = torch.matmul(q, k.transpose(-2, -1))
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, v)


class FlatBMMAttention(nn.Module):
    def forward(self, q, k, v):
        scores = torch.bmm(q, k.transpose(-2, -1))
        probs = torch.softmax(scores, dim=-1)
        return torch.bmm(probs, v)


class FlatBinMatmulAttention(nn.Module):
    def forward(self, q, k, v):
        scores = q @ k.transpose(-2, -1)
        probs = torch.softmax(scores, dim=-1)
        return probs @ v


class NestedMatmulAttention(nn.Module):
    def forward(self, q, k, v):
        return torch.matmul(torch.softmax(torch.matmul(q, k.transpose(-2, -1)), dim=-1), v)


class NestedBMMAttention(nn.Module):
    def forward(self, q, k, v):
        return torch.bmm(torch.softmax(torch.bmm(q, k.transpose(-2, -1)), dim=-1), v)


class NestedBinMatmulAttention(nn.Module):
    def forward(self, q, k, v):
        return torch.softmax(q @ k.transpose(-2, -1), dim=-1) @ v


class BAddBMMAttention(nn.Module):
    def forward(self, q, k, v, bias):
        scores = torch.baddbmm(bias, q, k.transpose(-2, -1))
        return torch.bmm(torch.softmax(scores, dim=-1), v)


class BAddBMMKeywordAttention(nn.Module):
    def forward(self, q, k, v, bias):
        scores = torch.baddbmm(input=bias, batch1=q, batch2=k.transpose(-2, -1))
        return torch.bmm(torch.softmax(scores, dim=-1), v)


kv_cache_config = {
    "quant_cfg": [
        {"quantizer_name": "*[kv]_bmm_quantizer", "cfg": {"num_bits": 4}, "enable": True},
        {"quantizer_name": "*p_bmm_quantizer", "enable": False},
    ],
    "algorithm": "max",
}


@pytest.mark.parametrize(
    ("model_getter", "attn_cls"),
    [
        (get_tiny_llama, None),
        (get_tiny_llama, MatmulAttention),
        (get_tiny_llama, BMMAttention),
        (get_tiny_llama, BinMatmulAttention),
        (get_tiny_llama, SDPAAttention),
        (get_tiny_t5, None),
    ],
)
def test_kv_quant_hf(model_getter, attn_cls):
    model_test = model_getter()
    print(model_test)
    input_ids = torch.randint(0, model_test.config.vocab_size, (1, 4))
    if getattr(model_test.config, "is_encoder_decoder", False):
        kwargs = {"decoder_input_ids": input_ids}
        attention_module = "SelfAttention"
    else:
        kwargs = {}
        attention_module = "self_attn"

    original_is_compatible_attention = None
    if attn_cls is not None:
        # Test case for attention modules without transformers' attention interface
        # This needs:
        # 1) replace the attention class with the test attention class
        # 2) set _QuantAttention.is_compatible_attention output to False to fall back to the AST-based support
        for name, module in model_test.named_modules():
            if name.endswith(attention_module):
                if original_is_compatible_attention is None:
                    original_is_compatible_attention = _QuantAttention.is_compatible_attention
                    _QuantAttention.is_compatible_attention = classmethod(lambda cls, x: False)

                parent = model_test.get_submodule(name.split(f".{attention_module}")[0])
                setattr(parent, attention_module, attn_cls())

    model_test(input_ids, **kwargs)
    mtq.quantize(model_test, kv_cache_config, lambda model: model(input_ids, **kwargs))

    for name, module in model_test.named_modules():
        if name.endswith(attention_module):
            assert hasattr(module, "k_bmm_quantizer")
            assert hasattr(module, "v_bmm_quantizer")
            assert module.k_bmm_quantizer.amax is not None
            assert module.v_bmm_quantizer.amax is not None

    model_test(input_ids, **kwargs)

    if attn_cls is not None:
        _QuantAttention.is_compatible_attention = original_is_compatible_attention
        mtq.unregister(attn_cls)


@pytest.mark.parametrize(
    "attn_cls",
    [
        FlatMatmulAttention,
        FlatBMMAttention,
        FlatBinMatmulAttention,
        NestedMatmulAttention,
        NestedBMMAttention,
        NestedBinMatmulAttention,
    ],
)
def test_kv_quant_operand_wiring(attn_cls):
    """Each q/k/v_bmm_quantizer must calibrate on its own operand, whatever the layout."""
    q, k, v = torch.randn(1, 4, 8), 10 * torch.randn(1, 4, 8), 100 * torch.randn(1, 4, 8)
    assert mtq.plugins.register_attention_for_kv_quant(attn_cls)
    try:
        model = attn_cls()
        mtq.quantize(model, kv_cache_config, lambda model: model(q, k, v))
        for name, operand in zip("qkv", (q, k, v)):
            quantizer = getattr(model, f"{name}_bmm_quantizer")
            assert quantizer.amax == operand.abs().max(), f"{name}_bmm_quantizer saw another tensor"
    finally:
        mtq.unregister(attn_cls)


@pytest.mark.parametrize("attn_cls", [BAddBMMAttention, BAddBMMKeywordAttention])
def test_kv_quant_rejects_baddbmm(attn_cls):
    """baddbmm takes the additive input first, so its operands cannot be wired by position."""
    assert not mtq.plugins.register_attention_for_kv_quant(attn_cls)


def test_kv_quant_bert():
    """Test KV cache quantization on BERT model with decorated attention."""
    model_test = get_tiny_bert()
    input_ids = torch.randint(0, model_test.config.vocab_size, (1, 8))
    attention_mask = torch.ones_like(input_ids)

    # Run forward pass before quantization
    model_test(input_ids, attention_mask=attention_mask)

    # Quantize with KV cache quantization
    mtq.quantize(
        model_test,
        kv_cache_config,
        lambda model: model(input_ids, attention_mask=attention_mask),
    )

    # BERT attention modules are at encoder.layer.X.attention.self
    found_quantized_attention = False
    for name, module in model_test.named_modules():
        if "attention.self" in name or name.endswith(".self"):
            if hasattr(module, "k_bmm_quantizer") and hasattr(module, "v_bmm_quantizer"):
                found_quantized_attention = True
                # Verify quantizers were calibrated
                assert module.k_bmm_quantizer.amax is not None, f"k_bmm not calibrated in {name}"
                assert module.v_bmm_quantizer.amax is not None, f"v_bmm not calibrated in {name}"
                assert module.q_bmm_quantizer.amax is not None, f"q_bmm not calibrated in {name}"

    assert found_quantized_attention, "No quantized attention modules found in BERT model"

    # Run forward pass after quantization to ensure it works
    output = model_test(input_ids, attention_mask=attention_mask)
    assert output is not None
    assert output.start_logits is not None
    assert output.end_logits is not None


def test_p_qdq_mode_detection():
    """p_bmm_quantizer config maps to the right Triton softmax qdq mode."""
    quant_attention = make_quant_attention()
    sq = quant_attention.p_bmm_quantizer

    # Default int8 quantizer: not a supported Triton qdq format
    assert quant_attention._p_qdq_mode() is None

    # Per-tensor FP8 E4M3
    sq.num_bits = (4, 3)
    assert quant_attention._p_qdq_mode() == "fp8"

    # NVFP4: E2M1 with dynamic block-16 E4M3 scales
    sq.num_bits = (2, 1)
    sq.block_sizes = {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}
    assert quant_attention._p_qdq_mode() == "nvfp4"
    # fp8_upcast is a KV-cache format the Triton kernel's P QDQ does not simulate
    sq.block_sizes = {-1: 16, "type": "dynamic", "scale_bits": (4, 3), "fp8_upcast": True}
    with pytest.raises(NotImplementedError, match="fp8_upcast"):
        quant_attention._triton_qdq_attention("nvfp4", None, None, None)

    # Static (calibrated) NVFP4 must not map to the dynamic-scale kernel,
    # including configs where a missing "type" key means static.
    sq.block_sizes = {-1: 16, "type": "static", "scale_bits": (4, 3)}
    assert quant_attention._p_qdq_mode() is None
    sq.block_sizes = {-1: 16, "scale_bits": (4, 3)}
    assert quant_attention._p_qdq_mode() is None

    # MXFP8 stays on the kitchen path
    sq.num_bits = (4, 3)
    sq.block_sizes = {-1: 32, "type": "dynamic", "scale_bits": (8, 0)}
    assert quant_attention._p_qdq_mode() is None

    # Disabled quantizer never maps to a mode
    sq.num_bits = (4, 3)
    sq.block_sizes = None
    sq.disable()
    assert quant_attention._p_qdq_mode() is None


@pytest.mark.parametrize("quantization_active", [True, False])
@pytest.mark.parametrize("rounding", ["nearest", "stochastic"])
def test_causal_p_qdq_dispatch_respects_quant_state(monkeypatch, quantization_active, rounding):
    """Causal attention must dispatch according to the P quantizer runtime state."""
    quant_attention = make_quant_attention()
    for name in ("q_bmm_quantizer", "k_bmm_quantizer", "v_bmm_quantizer"):
        getattr(quant_attention, name).disable()

    pq = quant_attention.p_bmm_quantizer
    pq.set_from_attribute_config({"rounding": rounding})
    pq.num_bits = (4, 3)
    pq.block_sizes = None
    if quantization_active:
        pq.enable_quant()
    else:
        pq.disable_quant()

    calls = []
    expected = object()
    expected_attention_mask = object()

    def triton_attention(*args, **kwargs):
        calls.append("triton")
        assert kwargs["attention_mask"] is expected_attention_mask
        return expected

    monkeypatch.setattr(
        quant_attention,
        "_triton_qdq_attention",
        triton_attention,
    )
    monkeypatch.setattr(
        quant_attention,
        "_init_kitchen_attn_fn",
        lambda: pytest.fail("P quantizer dispatch reached Kitchen initialization"),
    )

    def original_attention(_self, _query, _key, _value, attention_mask):
        calls.append("original")
        assert attention_mask is expected_attention_mask
        return expected

    states = torch.zeros(1, 4, 2, 32)
    if quantization_active and rounding == "stochastic":
        with pytest.raises(NotImplementedError, match="stochastic"):
            quant_attention._quantized_attention(
                original_attention, quant_attention, states, states, states, expected_attention_mask
            )
        return
    output = quant_attention._quantized_attention(
        original_attention,
        quant_attention,
        states,
        states,
        states,
        expected_attention_mask,
    )

    assert output is expected
    assert calls == ["triton" if quantization_active else "original"]


@pytest.mark.parametrize(
    ("disable_method", "enable_method"),
    [("disable", "enable"), ("disable_quant", "enable_quant")],
)
@pytest.mark.parametrize("preinitialized", [False, True])
def test_kitchen_dispatch_respects_quantizer_runtime_state(
    monkeypatch, disable_method, enable_method, preinitialized
):
    """Kitchen dispatch must stop while P quantization is inactive and resume afterward."""
    quant_attention = make_quant_attention()
    for name in ("q_bmm_quantizer", "k_bmm_quantizer", "v_bmm_quantizer"):
        getattr(quant_attention, name).disable()

    pq = quant_attention.p_bmm_quantizer
    pq.num_bits = (4, 3)
    pq.block_sizes = {-1: 32, "type": "dynamic", "scale_bits": (8, 0)}

    calls = []

    def kitchen_attention(query, _key, _value):
        calls.append("kitchen")
        return query.flatten(2)

    def init_kitchen():
        calls.append("init")
        quant_attention.use_kitchen = True
        quant_attention.kitchen_attn_fn = kitchen_attention

    monkeypatch.setattr(
        "modelopt.torch.quantization.plugins.huggingface.kitchen",
        object(),
    )
    monkeypatch.setattr(quant_attention, "_init_kitchen_attn_fn", init_kitchen)

    if preinitialized:
        quant_attention.use_kitchen = True
        quant_attention.kitchen_attn_fn = kitchen_attention

    expected = object()

    def original_attention(_self, _query, _key, _value):
        calls.append("original")
        return expected

    states = torch.zeros(1, 4, 2, 32)
    getattr(pq, disable_method)()
    output = quant_attention._quantized_attention(
        original_attention,
        quant_attention,
        states,
        states,
        states,
    )

    assert output is expected
    assert calls == ["original"]

    calls.clear()
    getattr(pq, enable_method)()
    output = quant_attention._quantized_attention(
        original_attention,
        quant_attention,
        states,
        states,
        states,
    )

    assert output[0].shape == (1, 2, 4, 32)
    assert output[1] is None
    assert calls == (["kitchen"] if preinitialized else ["init", "kitchen"])
