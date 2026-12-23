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


import dataclasses
from copy import deepcopy

import pytest
import torch
import torch.nn as nn
from _test_utils.torch.export.utils import ToyModel, partial_fp8_config, partial_w4a8_config

import modelopt.torch.quantization as mtq
from modelopt.torch.export.convert_hf_config import convert_hf_quant_config_format
from modelopt.torch.export.quant_utils import assert_prq_exportable, postprocess_state_dict
from modelopt.torch.export.unified_export_hf import (
    _export_quantized_weight,
    _export_transformers_checkpoint,
    _process_quantized_modules,
)
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY
from modelopt.torch.quantization.ggml.common import pin_packed_weight
from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.quantization.prq import decode_weight, prq_encode
from modelopt.torch.quantization.utils import quantizer_attr_names


@pytest.mark.parametrize(
    "weight_name",
    ["weight", "weight_2", "some_other_w"],
)
def test_quantizer_attr_names(weight_name):
    quantizer_attrs = quantizer_attr_names(weight_name)
    if weight_name == "weight":
        assert quantizer_attrs.weight_scale == "weight_scale"
        assert quantizer_attrs.input_scale == "input_scale"
        assert quantizer_attrs.weight_scale_2 == "weight_scale_2"
        assert quantizer_attrs.weight_quantizer == "weight_quantizer"
        assert quantizer_attrs.input_quantizer == "input_quantizer"
        assert quantizer_attrs.output_quantizer == "output_quantizer"
        assert quantizer_attrs.output_scale == "output_scale"
    else:
        assert quantizer_attrs.weight_scale == f"{weight_name}_weight_scale"
        assert quantizer_attrs.input_scale == f"{weight_name}_input_scale"
        assert quantizer_attrs.weight_scale_2 == f"{weight_name}_weight_scale_2"
        assert quantizer_attrs.weight_quantizer == f"{weight_name}_weight_quantizer"
        assert quantizer_attrs.input_quantizer == f"{weight_name}_input_quantizer"
        assert quantizer_attrs.output_quantizer == f"{weight_name}_output_quantizer"
        assert quantizer_attrs.output_scale == f"{weight_name}_output_scale"


def test_export_per_tensor_quantized_weight():
    model = ToyModel(dims=[32, 256, 32, 128])

    mtq.quantize(model, partial_fp8_config, lambda x: x(torch.randn(1, 4, 32)))

    orig_dtype = model.linears[0].weight.dtype
    quantizer_attrs = quantizer_attr_names("weight")
    _export_quantized_weight(model.linears[0], torch.float32, "weight")
    assert model.linears[0].weight.dtype == orig_dtype
    assert hasattr(model.linears[0], quantizer_attrs.weight_quantizer)
    assert not getattr(model.linears[0], quantizer_attrs.weight_quantizer).is_enabled
    assert not hasattr(model.linears[0], quantizer_attrs.weight_scale)
    assert not hasattr(model.linears[0], quantizer_attrs.weight_scale_2)
    assert not hasattr(model.linears[0], quantizer_attrs.input_scale)
    assert hasattr(model.linears[0], quantizer_attrs.input_quantizer)
    assert not getattr(model.linears[0], quantizer_attrs.input_quantizer).is_enabled
    assert hasattr(model.linears[0], quantizer_attrs.output_quantizer)
    assert not getattr(model.linears[0], quantizer_attrs.output_quantizer).is_enabled
    assert not hasattr(model.linears[0], quantizer_attrs.output_scale)

    _export_quantized_weight(model.linears[1], torch.float32, "weight")
    assert model.linears[1].weight.dtype == torch.float8_e4m3fn
    assert hasattr(model.linears[1], quantizer_attrs.weight_quantizer)
    assert hasattr(model.linears[1], quantizer_attrs.weight_scale)
    assert not hasattr(model.linears[1], quantizer_attrs.weight_scale_2)
    assert hasattr(model.linears[1], quantizer_attrs.input_quantizer)
    assert hasattr(model.linears[1], quantizer_attrs.input_scale)
    assert hasattr(model.linears[1], quantizer_attrs.output_quantizer)
    assert not getattr(model.linears[1], quantizer_attrs.output_quantizer).is_enabled
    assert not hasattr(model.linears[1], quantizer_attrs.output_scale)


def test_export_per_block_quantized_weight():
    model = ToyModel(dims=[32, 256, 256, 32])

    mtq.quantize(model, partial_w4a8_config, lambda x: x(torch.randn(1, 4, 32)))

    quantizer_attrs = quantizer_attr_names("weight")
    _export_quantized_weight(model.linears[2], torch.float32, "weight")
    assert model.linears[2].weight.dtype == torch.uint8
    assert hasattr(model.linears[2], quantizer_attrs.weight_quantizer)
    assert hasattr(model.linears[2], quantizer_attrs.weight_scale)
    assert hasattr(model.linears[2], quantizer_attrs.weight_scale_2)
    assert hasattr(model.linears[2], quantizer_attrs.input_scale)
    assert hasattr(model.linears[2], quantizer_attrs.input_quantizer)

    assert hasattr(model.linears[2], quantizer_attrs.output_quantizer)
    assert not getattr(model.linears[2], quantizer_attrs.output_quantizer).is_enabled
    assert not hasattr(model.linears[2], quantizer_attrs.output_scale)


def _iq_linear(num_bits, in_features=256):
    linear = nn.Linear(in_features, 4, bias=False, dtype=torch.bfloat16)
    linear.weight_quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            num_bits=num_bits,
            block_sizes={-1: GGML_FORMAT_REGISTRY[num_bits].block_size},
            backend="ggml",
        )
    )
    return linear


@pytest.mark.parametrize(
    ("num_bits", "block_size", "payload_bytes"),
    [
        ("iq1_s", 256, 50),
        ("iq1_m", 256, 56),
        ("iq2_xxs", 256, 66),
        ("iq2_xs", 256, 74),
        ("iq2_s", 256, 82),
        ("q8_0", 32, 34),
    ],
)
def test_export_iq_payload_as_weight(num_bits, block_size, payload_bytes):
    linear = _iq_linear(num_bits)

    _export_quantized_weight(linear, torch.bfloat16)
    state_dict = postprocess_state_dict(linear.state_dict(), maxbound=448, quantization=None)

    assert isinstance(linear.weight, nn.Parameter)
    assert state_dict["weight"].shape == (4, 256 // block_size, payload_bytes)
    assert state_dict["weight"].dtype == torch.uint8
    assert "packed_weights" not in state_dict
    assert "weight_shape" not in state_dict


def test_prq_export_shares_weight_scale_2_across_fused_weights():
    """q/k/v and gate/up encode on their group's amax, as serving engines fuse them."""
    pytest.importorskip("transformers")
    from _test_utils.torch.transformers_models import get_tiny_llama

    model = get_tiny_llama(num_hidden_layers=1)
    # The export forward skips this head, so its QKV group must be found without hooks.
    layer = model.model.layers[0]
    layer.mtp = deepcopy(layer.self_attn)
    prq = {"num_bits": "prq3", "block_sizes": {-1: 16, "type": "dynamic"}, "backend": "prq"}
    mtq.quantize(
        model,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {"quantizer_name": "*layers*weight_quantizer", "cfg": prq},
            ],
            "algorithm": "max",
        },
    )
    # A restored per-tensor range can have shape [1] alongside scalar K and V ranges.
    q = layer.mtp.q_proj.weight_quantizer
    q_amax = q.amax.reshape(1)
    q.reset_amax()
    q.amax = q_amax
    groups = {
        "self_attn": ["q_proj", "k_proj", "v_proj"],
        "mtp": ["q_proj", "k_proj", "v_proj"],
        "mlp": ["gate_proj", "up_proj"],
    }
    weights = {
        f"model.layers.0.{block}.{name}": getattr(getattr(layer, block), name)
        .weight.detach()
        .clone()
        for block, names in groups.items()
        for name in names
    }

    state_dict, quant_config = _export_transformers_checkpoint(model)

    assert quant_config["quantization"]["quant_algo"] == "PRQ3"
    for block, names in groups.items():
        prefixes = [f"model.layers.0.{block}.{name}" for name in names]
        anchor = max(float(weights[p].abs().max()) for p in prefixes)
        scale_2 = {float(state_dict[f"{p}.weight_scale_2"]) for p in prefixes}
        assert len(scale_2) == 1, block
        for p in prefixes:
            assert state_dict[f"{p}.weight"].dtype == torch.uint8
            expected = prq_encode(weights[p], "prq3", block_size=16, global_amax=anchor)[0]
            decoded = decode_weight(
                state_dict[f"{p}.weight"],
                state_dict[f"{p}.weight_scale"],
                state_dict[f"{p}.weight_scale_2"],
                fmt="prq3",
                in_features=32,
            )
            assert torch.equal(decoded.bfloat16(), expected), p


_NVFP4_INPUT = {
    "num_bits": (2, 1),
    "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
}
_PRQ3 = {"num_bits": "prq3", "block_sizes": {-1: 16, "type": "dynamic"}, "backend": "prq"}


def _prq_nvfp4_input_model(get_model, *extra_entries):
    model = get_model(num_hidden_layers=1)
    quant_cfg = [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*layers*weight_quantizer", "cfg": _PRQ3},
        {"quantizer_name": "*layers*input_quantizer", "cfg": _NVFP4_INPUT},
        *extra_entries,
    ]
    mtq.quantize(
        model,
        {"quant_cfg": quant_cfg, "algorithm": "max"},
        lambda m: m(torch.randint(0, 32, (2, 8))),
    )
    return model


@pytest.mark.parametrize(
    "case",
    [
        "exports",
        "output-quantized",
        "constant-amax-cast-input",
        "fp8-upcast-input",
        "mixed-qkv-inputs",
        "zero-input-amax",
        "missing-input-amax",
    ],
)
def test_prq_export_carries_nvfp4_input_scales(case):
    """NVFP4 inputs export a per-tensor input_scale and descriptor; unusable ones refuse."""
    pytest.importorskip("transformers")
    from _test_utils.torch.transformers_models import get_tiny_llama

    extra = (
        [{"quantizer_name": "*layers*output_quantizer", "cfg": _NVFP4_INPUT}]
        if case == "output-quantized"
        else []
    )
    model = _prq_nvfp4_input_model(get_tiny_llama, *extra)
    attn = model.model.layers[0].self_attn
    if case == "constant-amax-cast-input":  # quantizes under 448, not the calibrated amax
        attn.o_proj.input_quantizer.set_from_attribute_config({"use_constant_amax": True})
    elif case == "fp8-upcast-input":
        attn.o_proj.input_quantizer.set_from_attribute_config(
            {"block_sizes": {**_NVFP4_INPUT["block_sizes"], "fp8_upcast": True}}
        )
    elif case == "mixed-qkv-inputs":  # q/k/v are one fused GEMM
        attn.k_proj.input_quantizer.disable()
    elif case == "zero-input-amax":
        attn.o_proj.input_quantizer.amax = torch.zeros(())
    elif case == "missing-input-amax":
        delattr(attn.o_proj.input_quantizer, "_amax")
        # Left to the weight's packing, as export handlers may fill a missing input amax.
        assert_prq_exportable(model)

    if case != "exports":
        error = RuntimeError if case.endswith("input-amax") else NotImplementedError
        with pytest.raises(error, match=r"NVFP4 inputs|positive, finite"):
            _export_transformers_checkpoint(model)
        return
    state_dict, quant_config = _export_transformers_checkpoint(model)

    prefix = "model.layers.0.self_attn"
    scales = {float(state_dict[f"{prefix}.{p}_proj.input_scale"]) for p in "qkv"}
    assert len(scales) == 1
    assert scales.pop() == pytest.approx(float(attn.q_proj.input_quantizer.amax) / (6 * 448))
    assert quant_config["quantization"]["input_quant_algo"] == "NVFP4"
    hf_config = convert_hf_quant_config_format(quant_config)
    assert hf_config["input_activations"]["group_size"] == 16


@pytest.mark.parametrize("recipe", [True, False])
def test_prq_nvfp4_input_export_of_fused_experts(recipe):
    """A shipped recipe exports gate/up on their shared input range and down on its own; the quant
    config records one activation format per experts module, so mixed inputs refuse."""
    pytest.importorskip("transformers")
    from _test_utils.torch.transformers_models import get_tiny_mixtral

    from modelopt.recipe import load_recipe

    if not recipe:
        model = _prq_nvfp4_input_model(
            get_tiny_mixtral, {"quantizer_name": "*down_proj_input_quantizer", "enable": False}
        )
        with pytest.raises(NotImplementedError, match="all of its PRQ weights or none"):
            _export_transformers_checkpoint(model)
        return
    model = get_tiny_mixtral(num_hidden_layers=1, hidden_size=128, intermediate_size=128)
    config = load_recipe("general/ptq/prq3_nvfp4_act").quantize.model_dump(exclude_unset=True)
    mtq.quantize(model, config, lambda m: m(torch.randint(0, 32, (4, 16))))
    experts = model.model.layers[0].mlp.experts
    gate_up = float(experts.gate_up_proj_input_quantizer.amax) / (6 * 448)
    down = float(experts.down_proj_input_quantizer.amax) / (6 * 448)

    state_dict, quant_config = _export_transformers_checkpoint(model)

    prefix = "model.layers.0.mlp.experts"
    for idx in range(4):
        for proj, scale in (("gate", gate_up), ("up", gate_up), ("down", down)):
            assert float(state_dict[f"{prefix}.{idx}.{proj}_proj.input_scale"]) == pytest.approx(
                scale
            )
            assert state_dict[f"{prefix}.{idx}.{proj}_proj.weight"].dtype == torch.uint8
    assert quant_config["quantization"]["input_quant_algo"] == "NVFP4"


def _without_search(monkeypatch, num_bits):
    """Make the format's encoder fail, so any call proves export ran the search again."""

    def search(*args, **kwargs):
        raise AssertionError(f"export re-ran the {num_bits} search")

    record = dataclasses.replace(GGML_FORMAT_REGISTRY[num_bits], quantize=search)
    monkeypatch.setitem(GGML_FORMAT_REGISTRY, num_bits, record)


@pytest.mark.parametrize("num_bits", sorted(GGML_FORMAT_REGISTRY))
def test_export_reuses_the_payload_fake_quant_packed(monkeypatch, num_bits):
    """A weight fake quant already packed is exported from those bytes, not packed again.

    Fake quant sees the weight reshaped into format-sized blocks, so the cached payload is keyed on a
    different shape than the weight export holds; a wider weight keeps that difference real.
    """
    linear = _iq_linear(num_bits, in_features=512)
    linear.weight_quantizer(linear.weight)
    cache = linear.weight_quantizer._quantizer_cache
    assert cache.input_key.shape != tuple(linear.weight.shape)
    _without_search(monkeypatch, num_bits)

    _export_quantized_weight(linear, torch.bfloat16)

    assert torch.equal(linear.weight, cache.packed_weights.reshape(linear.weight.shape))
    assert linear.weight.shape[:2] == (4, 512 // GGML_FORMAT_REGISTRY[num_bits].block_size)


@pytest.mark.parametrize("num_bits", sorted(GGML_FORMAT_REGISTRY))
def test_export_repacks_a_weight_changed_since_fake_quant(num_bits):
    """An in-place update after the forward invalidates the cached payload."""
    linear = _iq_linear(num_bits, in_features=512)
    linear.weight_quantizer(linear.weight)
    with torch.no_grad():
        linear.weight.mul_(-1)
    expected, _ = GGML_FORMAT_REGISTRY[num_bits].plain_quantize(linear.weight.detach().clone())

    _export_quantized_weight(linear, torch.bfloat16)

    assert torch.equal(linear.weight, expected)


@pytest.mark.parametrize("num_bits", sorted(GGML_FORMAT_REGISTRY))
def test_export_drops_the_payload_gptq_pinned(num_bits):
    """GPTQ pins its payload and search importance to the quantizer as buffers; only the packed
    weight is exported."""
    linear = _iq_linear(num_bits)
    packed, _ = GGML_FORMAT_REGISTRY[num_bits].quantize(linear.weight.detach())
    pin_packed_weight(linear.weight_quantizer, num_bits, packed, torch.ones(linear.in_features))

    _export_quantized_weight(linear, torch.bfloat16)
    state_dict = postprocess_state_dict(linear.state_dict(), maxbound=448, quantization=None)

    assert list(state_dict) == ["weight"]


class QuantMoELinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(2)])

    def forward(self, x):
        return self.experts[0](x)


class _SingleRoutedExpertModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.moe = QuantMoELinear()

    def forward(self, x):
        return self.moe(x)


def test_process_quantized_modules_fills_step3p5_moe_input_scale_for_unrouted_experts():
    model = _SingleRoutedExpertModel()
    quant_cfg = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": None}},
            {"quantizer_name": "*input_quantizer", "cfg": {"num_bits": 8, "axis": None}},
        ],
        "algorithm": "max",
    }

    mtq.quantize(model, quant_cfg, lambda m: m(torch.randn(2, 4, 8)))

    assert model.moe.experts[0].input_quantizer.amax is not None
    assert model.moe.experts[1].input_quantizer.amax is None

    _process_quantized_modules(model, torch.float32)

    assert hasattr(model.moe.experts[0], "input_scale")
    assert hasattr(model.moe.experts[1], "input_scale")
