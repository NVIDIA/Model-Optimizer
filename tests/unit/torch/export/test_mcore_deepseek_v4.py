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

"""DeepSeek-V4 native naming, precision, and current QAD code export on CPU."""

import json
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

import modelopt.torch.export.unified_export_megatron as uem
import modelopt.torch.quantization as mtq
from modelopt.torch.export.convert_hf_config import (
    convert_hf_quant_config_format,
    exclude_mtp_from_hf_config,
)
from modelopt.torch.export.plugins.mcore_deepseek_v4 import deepseek_v4_causal_lm_export
from modelopt.torch.export.quant_utils import process_layer_quant_config
from modelopt.torch.export.unified_export_megatron import GPTModelExporter
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY
from modelopt.torch.quantization.ggml.common import (
    pin_packed_weight,
    pinned_importance,
    pinned_packed_weight,
)
from modelopt.torch.quantization.nn import SequentialQuantizer, TensorQuantizer


def _exporter():
    exporter = object.__new__(GPTModelExporter)
    exporter.model = nn.Module()
    exporter.model.config = SimpleNamespace(num_layers=2, num_moe_experts=256, hidden_size=4096)
    exporter.model.mtp = None
    exporter.dtype = torch.bfloat16
    exporter.moe_router_dtype = None
    exporter.arch = "DeepseekV4ForCausalLM"
    exporter._state_dict = OrderedDict()
    exporter._layer_state_dicts = OrderedDict()
    exporter._local_expert_keys = set()
    exporter.exclude_modules = []
    exporter.layer_config_dict = {}
    exporter._hf_pretrained_model_name = None
    exporter._hf_text_config = SimpleNamespace(
        num_hidden_layers=1, num_nextn_predict_layers=0, num_hash_layers=3
    )
    exporter._hf_config = exporter._hf_text_config
    exporter._src_num_hidden_layers = 1
    exporter._source_checkpoint_keys = set()
    exporter._export_mtp = False
    exporter.all_rules = exporter._populate_rule_book()
    exporter.rules = exporter.all_rules[exporter.arch]
    exporter.all_mcore_mappings = deepseek_v4_causal_lm_export
    return exporter


def _linear(in_features=8, out_features=4, *, dtype=torch.bfloat16, offset=0):
    linear = nn.Linear(in_features, out_features, bias=False, dtype=dtype)
    values = torch.arange(in_features * out_features, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.copy_((values.reshape(out_features, in_features) / 127 + offset).to(dtype))
    return linear


def _norm(offset=0):
    module = nn.Module()
    module.weight = nn.Parameter((torch.linspace(0.75, 1.25, 4) + offset).bfloat16())
    return module


def _compressor(offset):
    module = nn.Module()
    module.linear_wkv = _linear(offset=offset)
    module.linear_wgate = _linear(offset=offset + 1)
    module.ape = nn.Parameter(torch.tensor([0.123456789, -0.234567891]) + offset)
    module.norm = _norm(offset)
    return module


def _hyper_connection_layer(inner, number):
    layer = nn.Module()
    layer.layer_number = number
    layer.inner_layer = inner
    layer.hyper_connection = nn.Module()
    hc = layer.hyper_connection
    hc.mapping_proj = _linear(dtype=torch.float32, offset=number)
    hc.bias = nn.Parameter(torch.tensor([0.123456789, -0.234567891]) + number)
    hc.alpha_pre = nn.Parameter(torch.tensor([0.123456789]) + number)
    hc.alpha_post = nn.Parameter(torch.tensor([0.234567891]) + number)
    hc.alpha_res = nn.Parameter(torch.tensor([0.345678912]) + number)
    return layer


def test_qad_current_iq2_codes_are_refreshed_before_gate_up_slicing():
    generator = torch.Generator().manual_seed(12)
    module = nn.Linear(256, 8, bias=False, dtype=torch.float32)
    with torch.no_grad():
        module.weight.copy_(torch.randn(8, 256, generator=generator))
    module.config = SimpleNamespace(ffn_hidden_size=4)
    module = mtq.quantize(
        module,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*weight_quantizer",
                    "cfg": {"num_bits": "iq2_xxs", "block_sizes": {-1: 256}, "backend": "ggml"},
                    "enable": True,
                },
            ],
            "algorithm": "max",
        },
        forward_loop=lambda model: model(torch.ones(1, 256)),
    )
    fmt = GGML_FORMAT_REGISTRY["iq2_xxs"]
    quantizer = module.weight_quantizer
    initial = fmt.pack(module.weight, quantizer).clone()
    importance = torch.linspace(0.5, 1.5, 256)
    pin_packed_weight(quantizer, "iq2_xxs", initial, importance)
    mtq.initialize_qdq_weights(module)
    initial_scales = fmt.payload_scales(initial.reshape(-1, fmt.block_bytes)).clone()
    importance_before = pinned_importance(quantizer, "iq2_xxs").clone()

    # No forward follows this update: export must not use the last forward's cached codes.
    optimizer = torch.optim.SGD(module.parameters(), lr=0.125)
    module.weight.grad = torch.ones_like(module.weight)
    optimizer.step()
    current = module.weight.detach().clone()
    expected, _ = fmt.quantize(current, scales=initial_scales, importance=importance_before)
    assert not torch.equal(expected, initial)

    exporter = _exporter()
    exporter.rules["local_experts.linear_fc1"](module, 0, 7)
    assert set(exporter._state_dict) == {
        "layers.0.ffn.experts.7.w1.weight",
        "layers.0.ffn.experts.7.w3.weight",
    }
    for name, payload in zip(("w1", "w3"), (expected[:4], expected[4:])):
        actual = exporter._state_dict[f"layers.0.ffn.experts.7.{name}.weight"]
        assert actual.dtype == torch.uint8 and actual.shape == (4, 1, 66)
        assert torch.equal(actual, payload)
    refreshed = pinned_packed_weight(quantizer, "iq2_xxs")
    assert torch.equal(fmt.payload_scales(refreshed.reshape(-1, 66)), initial_scales)
    assert pinned_importance(quantizer, "iq2_xxs").dtype == torch.float32
    assert torch.equal(pinned_importance(quantizer, "iq2_xxs"), importance_before)
    assert torch.equal(module.weight, current)


def test_native_router_hash_table_and_hyper_connection_precision():
    exporter = _exporter()
    router = _linear(8, 4, dtype=torch.float32)
    router.register_buffer("expert_bias", torch.tensor([0.125, 0.25, 0.5, 1.0]))
    router.register_buffer("tid2eid", torch.tensor([[3, 1], [2, 0]], dtype=torch.int32))
    exporter.rules["router"](router, 3)
    exporter.rules["router.tid2eid"](router.tid2eid, 0)
    expected = {
        "layers.3.ffn.gate.weight": router.weight,
        "layers.3.ffn.gate.bias": router.expert_bias,
        "layers.0.ffn.gate.tid2eid": router.tid2eid,
    }
    for kind in ("attn", "ffn"):
        for key in ("fn", "base", "scale"):
            tensor = torch.tensor([0.123456789, -0.234567891], dtype=torch.float32)
            exporter.rules[f"hc_{key}"](tensor, 0, kind)
            expected[f"layers.0.hc_{kind}_{key}"] = tensor
    assert set(exporter._state_dict) == set(expected)
    for name, tensor in expected.items():
        actual = exporter._state_dict[name]
        assert actual.dtype == tensor.dtype
        assert torch.equal(actual, tensor)


@pytest.mark.parametrize("router_dtype", [None, torch.float64])
def test_native_layer_walker_exports_every_component_and_global_expert_id(router_dtype):
    exporter = _exporter()
    exporter.moe_router_dtype = router_dtype
    attention_layer = nn.Module()
    attention_layer.input_layernorm = _norm(0.25)
    attention_layer.pre_mlp_layernorm = nn.Identity()
    attention_layer.mlp = nn.Identity()
    attention_layer.self_attention = nn.Module()
    attention = attention_layer.self_attention
    attention.linear_q_down_proj = _linear(offset=1)
    attention.q_layernorm = _norm(0.5)
    attention.linear_q_up_proj = _linear(offset=2)
    attention.linear_kv_proj = _linear(offset=3)
    attention.kv_layernorm = _norm(0.75)
    attention.linear_o_group_proj = nn.Parameter(_linear(offset=4).weight.detach().clone())
    attention.linear_proj = _linear(offset=5)
    core = attention.core_attention = nn.Module()
    core.attn_sink = nn.Parameter(torch.tensor([0.123456789, 0.234567891]))
    core.compressor = _compressor(6)
    core.indexer = nn.Module()
    core.indexer.linear_wq_b = _linear(offset=8)
    core.indexer.linear_weights_proj = _linear(offset=9)
    core.indexer.compressor = _compressor(10)

    moe_layer = nn.Module()
    moe_layer.input_layernorm = nn.Identity()
    moe_layer.pre_mlp_layernorm = _norm(1.25)
    moe_layer.self_attention = nn.Identity()
    moe_layer.mlp = nn.Module()
    moe = moe_layer.mlp
    moe.router = _linear(dtype=torch.float32, offset=12)
    moe.router.register_buffer("expert_bias", torch.zeros(4, dtype=torch.float32))
    moe.router.register_buffer("tid2eid", torch.tensor([[3, 1], [2, 0]], dtype=torch.int32))
    moe.shared_experts = nn.Module()
    moe.shared_experts.linear_fc1 = _linear(8, 8, offset=13)
    moe.shared_experts.linear_fc1.config = SimpleNamespace(ffn_hidden_size=4)
    moe.shared_experts.linear_fc2 = _linear(4, 8, offset=14)
    moe.local_expert_indices = [7, 19]
    moe.experts = nn.Module()
    moe.experts.local_experts = nn.ModuleList()
    for index in range(2):
        expert = nn.Module()
        expert.linear_fc1 = _linear(8, 8, offset=15 + 2 * index)
        expert.linear_fc1.config = SimpleNamespace(ffn_hidden_size=4)
        expert.linear_fc2 = _linear(4, 8, offset=16 + 2 * index)
        moe.experts.local_experts.append(expert)
    physical_layers = [
        _hyper_connection_layer(attention_layer, 1),
        _hyper_connection_layer(moe_layer, 2),
    ]

    expected = {
        "layers.0.attn_norm.weight": attention_layer.input_layernorm.weight,
        "layers.0.attn.wq_a.weight": attention.linear_q_down_proj.weight,
        "layers.0.attn.q_norm.weight": attention.q_layernorm.weight,
        "layers.0.attn.wq_b.weight": attention.linear_q_up_proj.weight,
        "layers.0.attn.wkv.weight": attention.linear_kv_proj.weight,
        "layers.0.attn.kv_norm.weight": attention.kv_layernorm.weight,
        "layers.0.attn.wo_a.weight": attention.linear_o_group_proj,
        "layers.0.attn.wo_b.weight": attention.linear_proj.weight,
        "layers.0.attn.attn_sink": core.attn_sink,
        "layers.0.attn.indexer.wq_b.weight": core.indexer.linear_wq_b.weight,
        "layers.0.attn.indexer.weights_proj.weight": core.indexer.linear_weights_proj.weight,
        "layers.0.ffn_norm.weight": moe_layer.pre_mlp_layernorm.weight,
        "layers.0.ffn.gate.weight": moe.router.weight.to(router_dtype)
        if router_dtype is not None
        else moe.router.weight,
        "layers.0.ffn.gate.tid2eid": moe.router.tid2eid,
    }
    for prefix, compressor in [
        ("layers.0.attn.compressor", core.compressor),
        ("layers.0.attn.indexer.compressor", core.indexer.compressor),
    ]:
        expected.update(
            {
                f"{prefix}.wkv.weight": compressor.linear_wkv.weight,
                f"{prefix}.wgate.weight": compressor.linear_wgate.weight,
                f"{prefix}.ape": compressor.ape,
                f"{prefix}.norm.weight": compressor.norm.weight,
            }
        )
    for kind, physical in zip(("attn", "ffn"), physical_layers):
        hc = physical.hyper_connection
        expected.update(
            {
                f"layers.0.hc_{kind}_fn": hc.mapping_proj.weight,
                f"layers.0.hc_{kind}_base": hc.bias,
                f"layers.0.hc_{kind}_scale": torch.cat([hc.alpha_pre, hc.alpha_post, hc.alpha_res]),
            }
        )
    for prefix, expert in [
        ("layers.0.ffn.shared_experts", moe.shared_experts),
        *[
            (f"layers.0.ffn.experts.{index}", expert)
            for index, expert in zip(moe.local_expert_indices, moe.experts.local_experts)
        ],
    ]:
        expected.update(
            {
                f"{prefix}.w1.weight": expert.linear_fc1.weight[:4],
                f"{prefix}.w3.weight": expert.linear_fc1.weight[4:],
                f"{prefix}.w2.weight": expert.linear_fc2.weight,
            }
        )
    exporter._source_checkpoint_keys = set(expected)
    expected = {name: value.detach().clone() for name, value in expected.items()}
    before = [value.detach().clone() for layer in physical_layers for value in layer.parameters()]
    for physical in physical_layers:
        exporter._get_decoder_layer_state_dict(physical, 0)
    assert set(exporter._state_dict) == set(expected)
    for name, value in expected.items():
        actual = exporter._state_dict[name]
        assert actual.dtype == value.dtype, name
        assert torch.equal(actual, value), name
    assert exporter._local_expert_keys == {
        name for name in expected if name.startswith("layers.0.ffn.experts.")
    }
    after = [value for layer in physical_layers for value in layer.parameters()]
    assert all(torch.equal(original, current) for original, current in zip(before, after))


def test_excluded_mtp_is_not_restored_from_the_source(tmp_path):
    save_file({"mtp.0.norm.weight": torch.ones(4)}, tmp_path / "model.safetensors")
    exporter = _exporter()
    exporter._hf_pretrained_model_name = str(tmp_path)
    exporter._source_checkpoint_keys = {"mtp.0.norm.weight"}
    assert exporter._get_mtp_state_dict(copy_from_pretrained=True) == {}
    assert not any(name.startswith("mtp.") for name in exporter._state_dict)


def test_excluded_live_mtp_does_not_change_main_model_export_format_or_transform_guards():
    exporter = _exporter()
    exporter.model.decoder = nn.Module()
    exporter.model.decoder.projection = _linear()
    exporter.model.mtp = nn.Module()
    exporter.model.mtp.layers = nn.ModuleList([nn.Module()])
    projection = exporter.model.mtp.layers[0].e_proj = _linear(256, 2)
    projection.weight_quantizer = TensorQuantizer(
        QuantizerAttributeConfig(num_bits="iq2_xxs", block_sizes={-1: 256}, backend="ggml")
    )
    projection.weight_quantizer.pre_quant_scale = torch.ones(256)

    exporter._validate_export_policy()
    assert not exporter._any_rank_uses_iq_quantization()
    assert not exporter._has_quantized_split_mtp_projection()
    assert exporter._gather_quantization_formats(is_writer_rank=True) == (
        uem.QUANTIZATION_NONE,
        [],
        [],
        False,
    )


def test_native_qad_config_replaces_source_fp8_and_excludes_mtp():
    exporter = _exporter()
    config = exporter._hf_text_config
    config.num_nextn_predict_layers = 3
    config.expert_dtype = "fp4"
    config.quantization_config = {"quant_method": "fp8", "scale_fmt": "ue8m0"}
    config.compress_ratios = [1, 4, 16]
    config.rope_theta = 42000
    exporter.rules["prepare_config"](exporter)
    exclude_mtp_from_hf_config(exporter._hf_config)
    assert config.num_hidden_layers == 1
    assert config.num_nextn_predict_layers == 0
    assert config.expert_dtype == "bf16"
    assert str(config.torch_dtype).removeprefix("torch.") == "bfloat16"
    assert str(config.dtype).removeprefix("torch.") == "bfloat16"
    assert not hasattr(config, "quantization_config")
    assert config.compress_ratios == [1]
    assert config.rope_theta == 42000


def _constructor_fixture(monkeypatch, architecture):
    pytest.importorskip("transformers")

    class FakeGPT(nn.Module):
        pass

    class FakeHybrid(nn.Module):
        pass

    class FakeLlava(nn.Module):
        pass

    model = FakeGPT()
    model.config = SimpleNamespace(
        num_layers=4,
        hidden_size=16,
        kv_channels=8,
        num_attention_heads=2,
        num_query_groups=2,
        ffn_hidden_size=32,
    )
    config = SimpleNamespace(
        architectures=[architecture],
        num_hidden_layers=2,
        hidden_size=8,
        num_nextn_predict_layers=1,
        rms_norm_eps=1e-6,
    )
    monkeypatch.setattr(uem, "GPTModel", FakeGPT, raising=False)
    monkeypatch.setattr(uem, "HybridModel", FakeHybrid, raising=False)
    monkeypatch.setattr(uem, "LLaVAModel", FakeLlava, raising=False)
    monkeypatch.setattr(uem.transformers.AutoConfig, "from_pretrained", lambda *a, **k: config)
    return model, config


@pytest.mark.parametrize(("export_mtp", "export_extra_modules"), [(True, False), (False, True)])
def test_main_model_only_mapping_refuses_before_mutating_config(
    monkeypatch, export_mtp, export_extra_modules
):
    model, config = _constructor_fixture(monkeypatch, "DeepseekV4ForCausalLM")
    before = vars(config).copy()
    with pytest.raises(NotImplementedError):
        GPTModelExporter(
            model, "unused-source", export_mtp=export_mtp, export_extra_modules=export_extra_modules
        )
    assert vars(config) == before


def test_uniform_iq2_keeps_per_expert_metadata_for_the_mixed_precision_loader():
    exporter = _exporter()
    projections = {f"layers.0.ffn.experts.7.{name}" for name in ("w1", "w2", "w3")}
    for projection in sorted(projections):
        exporter._record_layer_quant_config(projection, "iq2_xxs", 256)
    exporter._record_excluded_module("layers.0.attn.wq_a.")
    quantization = process_layer_quant_config(
        exporter.layer_config_dict, force_mixed_precision=True
    )
    quantization["exclude_modules"] = exporter.exclude_modules
    assert quantization["quant_algo"] == "MIXED_PRECISION"
    assert set(quantization["quantized_layers"]) == projections
    descriptor = {
        "quant_algo": "IQ2_XXS",
        "group_size": 256,
        "effective_bits": 2.0625,
        "block_payload_bytes": 66,
        "packing": "ggml",
    }
    assert all(value == descriptor for value in quantization["quantized_layers"].values())
    inline = convert_hf_quant_config_format({"quantization": quantization})
    assert inline["quant_algo"] == "MIXED_PRECISION"
    assert inline["quantized_layers"] == quantization["quantized_layers"]
    assert inline["ignore"] == quantization["exclude_modules"] == ["layers.0.attn.wq_a"]


def _write_checkpoint(directory, tensors):
    directory.mkdir()
    save_file(tensors, directory / "model.safetensors")
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "exact",
        "missing_weight_for_scale",
        "missing_lut",
        "missing_global_hc",
        "missing_compressor",
        "unexpected_native_tensor",
        "unexpected_weight_scale",
        "unhandled_source_scale",
        "missing_output",
    ],
)
def test_native_tensor_inventory_uses_exact_names_and_paired_obsolete_scales(tmp_path, mutation):
    native_weight = torch.linspace(-1, 1, 256).reshape(1, 256).bfloat16()
    source = {
        "embed.weight": torch.ones(2, 2, dtype=torch.bfloat16),
        "hc_head_fn": torch.tensor([0.123456789]),
        "hc_head_scale": torch.tensor([0.234567891]),
        "layers.0.attn.wq_a.weight": torch.ones(2, 2, dtype=torch.bfloat16),
        "layers.0.attn.wq_a.scale": torch.ones(1),
        "layers.0.attn.compressor.wkv.weight": torch.ones(2, 2, dtype=torch.bfloat16),
        "layers.0.attn.compressor.ape": torch.tensor([0.345678912]),
        "layers.0.ffn.gate.weight": torch.ones(2, 2),
        "layers.0.ffn.gate.tid2eid": torch.tensor([[1, 0]], dtype=torch.int32),
        "layers.0.ffn.experts.7.w1.weight": native_weight,
        "layers.0.ffn.experts.7.w1.scale": torch.ones(1),
        "mtp.0.norm.weight": torch.ones(2),
    }
    exported = {
        name: value.clone()
        for name, value in source.items()
        if not name.endswith(".scale") and not name.startswith("mtp.")
    }
    exported["layers.0.ffn.experts.7.w1.weight"], _ = GGML_FORMAT_REGISTRY[
        "iq2_xxs"
    ].plain_quantize(native_weight)
    removed = {
        "missing_weight_for_scale": "layers.0.attn.wq_a.weight",
        "missing_lut": "layers.0.ffn.gate.tid2eid",
        "missing_global_hc": "hc_head_scale",
        "missing_compressor": "layers.0.attn.compressor.ape",
    }
    if mutation in removed:
        exported.pop(removed[mutation])
    if mutation == "unexpected_native_tensor":
        exported["layers.0.attn.unexpected.weight"] = torch.ones(1)
    if mutation == "unexpected_weight_scale":
        exported["layers.0.ffn.experts.7.w1.weight_scale"] = torch.ones(1)
    if mutation == "unhandled_source_scale":
        source["layers.0.attn.wq_a.weight_scale"] = torch.ones(1)
    source_directory, output_directory = tmp_path / "source", tmp_path / "output"
    _write_checkpoint(source_directory, source)
    if mutation == "missing_output":
        output_directory.mkdir()
    else:
        _write_checkpoint(output_directory, exported)
    exporter = _exporter()
    exporter._source_checkpoint_keys = set(source)
    if mutation == "exact":
        exporter._verify_exported_keys(output_directory, source_directory)
    else:
        with pytest.raises(RuntimeError):
            exporter._verify_exported_keys(output_directory, source_directory)


@pytest.mark.parametrize(
    "mutation",
    [
        "none",
        "activation",
        "nonexpert",
        "wrong_format",
        "weight_rotation",
        "disabled_weight_rotation",
        "later_only_sequential",
        "sequential_iq2",
        "disabled_weight_quantization",
    ],
)
def test_weight_only_mapping_policy_checks_routed_owners_and_quantizers(mutation):
    exporter = _exporter()
    model = exporter.model
    model.decoder = nn.Module()
    model.decoder.layers = nn.ModuleList([nn.Module(), nn.Module()])
    layer = model.decoder.layers[1]
    layer.inner_layer = nn.Module()
    layer.inner_layer.mlp = nn.Module()
    layer.inner_layer.mlp.experts = nn.Module()
    layer.inner_layer.mlp.experts.local_experts = nn.ModuleList([nn.Module()])
    expert = layer.inner_layer.mlp.experts.local_experts[0]
    expert.linear_fc1 = _linear(256, 2)
    expert.linear_fc1.weight_quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            num_bits="iq2_xs" if mutation == "wrong_format" else "iq2_xxs",
            block_sizes={-1: 256},
            backend="ggml",
            rotate=mutation in ("weight_rotation", "disabled_weight_rotation"),
        )
    )
    if mutation == "disabled_weight_rotation":
        expert.linear_fc1.weight_quantizer.disable()
    if mutation in ("later_only_sequential", "sequential_iq2"):
        first = TensorQuantizer(QuantizerAttributeConfig(num_bits="iq2_xxs", backend="ggml"))
        if mutation == "later_only_sequential":
            first.disable()
        expert.linear_fc1.weight_quantizer = SequentialQuantizer(
            first, expert.linear_fc1.weight_quantizer
        )
    if mutation == "disabled_weight_quantization":
        expert.linear_fc1.weight_quantizer.disable_quant()
    expert.linear_fc1.input_quantizer = TensorQuantizer()
    expert.linear_fc1.input_quantizer.disable()
    if mutation == "activation":
        expert.linear_fc1.input_quantizer.enable()
    if mutation == "nonexpert":
        attention_layer = model.decoder.layers[0]
        attention_layer.inner_layer = nn.Module()
        attention_layer.inner_layer.self_attention = nn.Module()
        attention_layer.inner_layer.self_attention.linear_q_down_proj = _linear(256, 2)
        attention_layer.inner_layer.self_attention.linear_q_down_proj.weight_quantizer = (
            TensorQuantizer(
                QuantizerAttributeConfig(num_bits="iq2_xxs", block_sizes={-1: 256}, backend="ggml")
            )
        )
    assert (
        "decoder.layers.1.inner_layer.mlp.experts.local_experts.0.linear_fc1.weight_quantizer"
        in dict(model.named_modules())
    )
    if mutation == "none":
        exporter._validate_export_policy()
    else:
        with pytest.raises(NotImplementedError):
            exporter._validate_export_policy()


@pytest.mark.parametrize("parallel_axis", ["tp", "pp", "etp"])
def test_folded_native_export_rejects_parallel_weight_shards_before_writing(
    tmp_path, monkeypatch, parallel_axis
):
    getters = {
        "get_pipeline_model_parallel_rank": 0,
        "get_pipeline_model_parallel_world_size": 2 if parallel_axis == "pp" else 1,
        "get_tensor_model_parallel_rank": 0,
        "get_tensor_model_parallel_world_size": 2 if parallel_axis == "tp" else 1,
        "get_expert_tensor_parallel_world_size": 2 if parallel_axis == "etp" else 1,
        "get_data_parallel_rank": 0,
        "get_expert_model_parallel_rank": 0,
    }
    for name, value in getters.items():
        monkeypatch.setattr(uem, name, lambda value=value: value, raising=False)
    exporter = _exporter()
    exporter.model.projection = _linear()
    exporter.export_extra_modules = False
    output = tmp_path / "output"
    with pytest.raises(NotImplementedError):
        exporter.save_pretrained(str(output), str(tmp_path / "unread-source"))
    assert not output.exists()
    assert not exporter._state_dict
    assert not exporter._layer_state_dicts
