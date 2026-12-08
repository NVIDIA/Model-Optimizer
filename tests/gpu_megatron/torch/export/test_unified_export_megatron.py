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

import fnmatch
import json
import os
import re
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import transformers
from _test_utils.torch.distributed.utils import bounded_collectives
from _test_utils.torch.export.unified_checkpoint import (
    assert_exported_checkpoint_matches,
    assert_per_expert_experts_complete,
    assert_safetensors_index_consistent,
    load_safetensors_dir,
)
from _test_utils.torch.megatron.models import get_mcore_gpt_model, get_mcore_hybrid_model
from _test_utils.torch.megatron.utils import get_forward, initialize_for_megatron
from _test_utils.torch.transformers_models import (
    create_tiny_deepseek_v3_dir,
    create_tiny_deepseek_v4_config_dir,
    create_tiny_glm5_next_dir,
    create_tiny_llama_dir,
    create_tiny_nemotron_dir,
    create_tiny_nemotron_h_dir,
    create_tiny_qwen3_5_moe_vl_dir,
    create_tiny_qwen3_5_vl_dir,
    create_tiny_qwen3_moe_dir,
    create_tiny_qwen3vl_dir,
)
from megatron.bridge import AutoBridge
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.utils import unwrap_model
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

import modelopt.torch.export.unified_export_megatron as uem
import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.ggml as ggml
import modelopt.torch.speculative as mtsp
from modelopt.recipe import load_recipe
from modelopt.torch.export import KV_CACHE_FP8, export_mcore_gpt_to_hf, import_mcore_gpt_from_hf
from modelopt.torch.export.plugins.mcore_common import all_mcore_hf_export_mapping
from modelopt.torch.export.quant_format import GGML_FORMATS
from modelopt.torch.export.quantized_weight_export import (
    build_hf_quantization_config,
    capture_kv_cache_export_state,
    get_kv_cache_export_spec,
)
from modelopt.torch.export.unified_export_megatron import GPTModelExporter
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import GroupedQuantizer, TensorQuantizer
from modelopt.torch.speculative.eagle.default_config import default_eagle_config
from modelopt.torch.speculative.plugins.megatron_eagle import _DynamicEagleGPTModel
from modelopt.torch.speculative.plugins.megatron_medusa import _DynamicMedusaGPTModel
from modelopt.torch.utils.plugins.mbridge import (
    get_language_model,
    load_mbridge_model_from_hf,
    set_moe_expert_layout,
    use_moe_grouped_gemm,
)
from modelopt.torch.utils.plugins.megatron_generate import megatron_prefill


def _verify_model_quant_config(
    export_dir: Path, quant_config: str | None = None, kv_cache_quant_cfg: str | None = None
):
    """Verify config.json and hf_quant_config.json"""
    config_dict = json.load(open(export_dir / "config.json"))
    hf_quant_config_dict = json.load(open(export_dir / "hf_quant_config.json"))
    # Make sure config.json and hf_quant_config.json are consistent
    assert (
        config_dict["quantization_config"]["quant_algo"]
        == hf_quant_config_dict["quantization"]["quant_algo"]
    )
    assert (
        config_dict["quantization_config"]["ignore"]
        == hf_quant_config_dict["quantization"]["exclude_modules"]
    )

    # Verify config.json
    if kv_cache_quant_cfg:
        assert config_dict["quantization_config"]["kv_cache_scheme"]["num_bits"] == 8

    # Verify hf_quant_config.json
    if quant_config:
        quant_config_dict = hf_quant_config_dict["quantization"]
        quant_type = quant_config_dict["quant_algo"]
        if quant_config == "MXFP4_MLP_WEIGHT_ONLY_CFG":
            assert quant_type == "W4A16_MXFP4"
            group = config_dict["quantization_config"]["config_groups"]["group_0"]
            assert group["weights"]["group_size"] == 32
            assert "input_activations" not in group
        else:
            # quant config str is subset of quant config e.g. NVFP4 -> NVFP4_DEFAULT_CFG
            assert quant_type in quant_config
        assert len(quant_config_dict["exclude_modules"]) > 1  # Dynamically added exclude modules
        if quant_type == "NVFP4":
            assert quant_config_dict["group_size"] == 16

        if kv_cache_quant_cfg:
            assert quant_config_dict["kv_cache_quant_algo"] == KV_CACHE_FP8


# Every GGML format the exporter accepts. Only the list of formats comes from the export
# tables; each test resolves what it expects from the codec module itself, so a wrong registry
# entry cannot make both sides of an assertion agree.
GGML_FORMAT_NAMES = sorted(GGML_FORMATS)


def _new_exporter():
    exporter = object.__new__(GPTModelExporter)
    exporter.rules = {}
    exporter._export_mtp = True
    return exporter


@pytest.mark.parametrize("qformat", GGML_FORMAT_NAMES)
def test_megatron_name_remapping_exports_ggml_payload(qformat):
    """Megatron export writes the same self-contained GGML representation as HF export."""
    block_size = getattr(ggml, f"{qformat.upper()}_BLOCK_SIZE")
    payload_bytes = getattr(ggml, f"{qformat.upper()}_BLOCK_BYTES")
    dequantize = getattr(ggml, f"dequantize_{qformat}")
    linear = torch.nn.Linear(256, 2, bias=False, dtype=torch.bfloat16)
    linear.weight_quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            num_bits=qformat,
            block_sizes={-1: block_size},
            backend="ggml",
        )
    )
    exporter = _new_exporter()
    exporter.dtype = torch.bfloat16
    exporter._state_dict = {}
    exporter.exclude_modules = []
    exporter.layer_config_dict = {}

    exporter._name_remapping(linear, "model.layers.0.mlp.down_proj.")

    packed_key = "model.layers.0.mlp.down_proj.weight"
    packed = exporter._state_dict[packed_key]
    assert packed.shape == (2, linear.in_features // block_size, payload_bytes)
    assert packed.dtype == torch.uint8
    # Exact bytes against the format's own packer, as the slicing tests below check.
    _assert_ggml_payload_matches(qformat, packed, linear.weight)
    # And the payload decodes to exactly what the fake quantizer reconstructs. Compare with the
    # decoded reference, not the fake-quant forward: that returns the straight-through form
    # a + (r - a), which in bf16 differs from r by up to one ULP of a -- enough to fail a
    # relative tolerance wherever r is small next to a, as IQ1_S's grid near zero often is.
    logical_shape = torch.tensor([*packed.shape[:-2], packed.shape[-2] * block_size])
    reference, _ = ggml.GGML_FORMAT_REGISTRY[qformat].plain_quantize(linear.weight)
    torch.testing.assert_close(
        dequantize(packed, logical_shape, dtype=torch.bfloat16),
        dequantize(reference, logical_shape, dtype=torch.bfloat16),
        rtol=0,
        atol=0,
    )
    assert exporter.layer_config_dict == {
        "model.layers.0.mlp.down_proj.quantization": qformat,
        "model.layers.0.mlp.down_proj.awq_block_size": block_size,
    }


def _make_ggml_experts(qformat, layer_type, *, bias=False):
    block_size = getattr(ggml, f"{qformat.upper()}_BLOCK_SIZE")
    experts = torch.nn.ModuleList()
    generator = torch.Generator().manual_seed(1234)
    for _ in range(2):
        expert = torch.nn.Module()
        linear = torch.nn.Linear(256, 4, bias=bias, dtype=torch.bfloat16)
        with torch.no_grad():
            linear.weight.copy_(torch.randn(linear.weight.shape, generator=generator))
            if linear.bias is not None:
                linear.bias.copy_(torch.randn(linear.bias.shape, generator=generator))
        linear.weight_quantizer = TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=qformat,
                block_sizes={-1: block_size},
                backend="ggml",
            )
        )
        expert.add_module(layer_type, linear)
        experts.append(expert)
    return experts


def _make_ggml_exporter():
    exporter = _new_exporter()
    exporter.dtype = torch.bfloat16
    exporter._state_dict = {}
    exporter.exclude_modules = []
    exporter.layer_config_dict = {}
    return exporter


def _make_ggml_weight(rows):
    return torch.linspace(-1, 1, rows * 256, dtype=torch.float32).reshape(rows, 256).bfloat16()


def _assert_ggml_payload_matches(qformat, packed, logical_weight):
    # An unpinned weight exports as its forward encodes it.
    expected, _ = ggml.GGML_FORMAT_REGISTRY[qformat].plain_quantize(logical_weight)
    torch.testing.assert_close(packed, expected.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("qformat", GGML_FORMAT_NAMES)
def test_megatron_gated_mlp_slicing_exports_ggml_payloads(qformat):
    block_size = getattr(ggml, f"{qformat.upper()}_BLOCK_SIZE")
    weight = _make_ggml_weight(8)
    module = SimpleNamespace(config=SimpleNamespace(ffn_hidden_size=4))
    exporter = _make_ggml_exporter()
    exporter._get_quantized_state = lambda *a, **k: ({"weight": weight}, qformat, block_size)

    exporter._gated_mlp_slicing(module, "model.layers.0.mlp.")

    _assert_ggml_payload_matches(
        qformat, exporter._state_dict["model.layers.0.mlp.gate_proj.weight"], weight[:4]
    )
    _assert_ggml_payload_matches(
        qformat, exporter._state_dict["model.layers.0.mlp.up_proj.weight"], weight[4:]
    )


@pytest.mark.parametrize("qformat", GGML_FORMAT_NAMES)
def test_megatron_grouped_mlp_slicing_exports_ggml_payloads(qformat):
    block_size = getattr(ggml, f"{qformat.upper()}_BLOCK_SIZE")
    weight = _make_ggml_weight(8)
    module = SimpleNamespace(
        num_gemms=1,
        weight0=weight,
        local_expert_indices=[0],
        state_dict=lambda: {"weight0": weight},
    )
    exporter = _make_ggml_exporter()
    exporter._get_quantized_state = lambda *a, **k: (
        {"weight": module.weight},
        qformat,
        block_size,
    )

    exporter._grouped_mlp_slicing(
        module,
        "model.layers.0.mlp.experts.{}",
        gate_proj_name="gate_proj",
        up_proj_name="up_proj",
    )

    _assert_ggml_payload_matches(
        qformat, exporter._state_dict["model.layers.0.mlp.experts.0.gate_proj.weight"], weight[:4]
    )
    _assert_ggml_payload_matches(
        qformat, exporter._state_dict["model.layers.0.mlp.experts.0.up_proj.weight"], weight[4:]
    )


@pytest.mark.parametrize("qformat", GGML_FORMAT_NAMES)
def test_megatron_qkv_slicing_exports_ggml_payloads(qformat):
    block_size = getattr(ggml, f"{qformat.upper()}_BLOCK_SIZE")
    weight = _make_ggml_weight(8)
    module = SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=256,
            num_query_groups=1,
            num_attention_heads=2,
            kv_channels=2,
            attention_output_gate=False,
        )
    )
    exporter = _make_ggml_exporter()
    exporter._get_quantized_state = lambda *a, **k: ({"weight": weight}, qformat, block_size)

    exporter._qkv_slicing(module, "model.layers.0.self_attn.")

    reshaped = weight.reshape(4, 2, 256)
    expected = {
        "q_proj": reshaped[:2].reshape(4, 256),
        "k_proj": reshaped[2].reshape(2, 256),
        "v_proj": reshaped[3].reshape(2, 256),
    }
    for projection, logical_weight in expected.items():
        _assert_ggml_payload_matches(
            qformat,
            exporter._state_dict[f"model.layers.0.self_attn.{projection}.weight"],
            logical_weight,
        )


@pytest.mark.parametrize("qformat", GGML_FORMAT_NAMES)
def test_megatron_gated_delta_net_slicing_exports_ggml_payloads(qformat):
    block_size = getattr(ggml, f"{qformat.upper()}_BLOCK_SIZE")
    weight = _make_ggml_weight(12)
    module = SimpleNamespace(
        in_proj=object(),
        in_proj_split_names=("query", "key", "value", "z", "beta", "alpha"),
        in_proj_split_sections=(2, 2, 2, 2, 2, 2),
    )
    exporter = _make_ggml_exporter()
    exporter._get_quantized_state = lambda *a, **k: ({"weight": weight}, qformat, block_size)

    exporter._gated_delta_net_slicing(module, "model.layers.0.mixer.")

    _assert_ggml_payload_matches(
        qformat, exporter._state_dict["model.layers.0.mixer.in_proj_qkv.weight"], weight[:6]
    )
    _assert_ggml_payload_matches(
        qformat, exporter._state_dict["model.layers.0.mixer.in_proj_z.weight"], weight[6:8]
    )
    torch.testing.assert_close(
        exporter._state_dict["model.layers.0.mixer.in_proj_b.weight"], weight[8:10]
    )
    torch.testing.assert_close(
        exporter._state_dict["model.layers.0.mixer.in_proj_a.weight"], weight[10:]
    )


@pytest.mark.parametrize("qformat", GGML_FORMAT_NAMES)
def test_megatron_packed_experts_reject_ggml_without_deployment_loader(qformat):
    experts = _make_ggml_experts(qformat, "linear_fc2")
    exporter = _make_ggml_exporter()

    with pytest.raises(NotImplementedError, match="Fused-MoE GGML export requires"):
        exporter._pack_name_remapping(
            experts,
            "model.layers.0.mlp.experts.down_proj",
            layer_type="linear_fc2",
        )
    assert exporter._state_dict == {}


@pytest.mark.parametrize("qformat", GGML_FORMAT_NAMES)
def test_megatron_gpt_oss_packed_experts_reject_ggml_without_deployment_loader(qformat):
    experts = _make_ggml_experts(qformat, "linear_fc1", bias=True)
    exporter = _make_ggml_exporter()

    with pytest.raises(NotImplementedError, match="Fused-MoE GGML export requires"):
        exporter._pack_name_remapping_gpt_oss(
            experts,
            "model.layers.0.mlp.experts.gate_up_proj",
            layer_type="linear_fc1",
        )
    assert exporter._state_dict == {}


@pytest.mark.parametrize("qformat", GGML_FORMAT_NAMES)
def test_megatron_ggml_export_rejects_tensor_parallelism(qformat):
    """GGML packing is intentionally limited to complete TP=1 weights."""
    block_size = getattr(ggml, f"{qformat.upper()}_BLOCK_SIZE")
    linear = torch.nn.Linear(256, 2, bias=False, dtype=torch.bfloat16)
    linear.weight_quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            num_bits=qformat,
            block_sizes={-1: block_size},
            backend="ggml",
        )
    )
    exporter = _new_exporter()
    exporter.model = torch.nn.Sequential(linear)
    exporter.rules = {}

    with (
        patch.object(exporter, "_is_sidecar_writer_rank", return_value=False),
        patch.object(uem, "get_pipeline_model_parallel_rank", return_value=0),
        patch.object(uem, "get_pipeline_model_parallel_world_size", return_value=1),
        patch.object(uem, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(uem, "get_tensor_model_parallel_world_size", return_value=2),
        pytest.raises(NotImplementedError, match="tensor model parallel size 1"),
    ):
        exporter.save_pretrained("unused", "unused")


def test_megatron_export_rejects_packed_local_experts_at_ep():
    """Packed local-expert rules write a rank's experts as one tensor, so EP>1 export must refuse."""
    experts = torch.nn.Module()
    experts.local_experts = torch.nn.ModuleList()
    exporter = _new_exporter()
    exporter.model = torch.nn.Sequential(experts)
    exporter.rules = {"use_packed_local_experts": True}

    with (
        patch.object(exporter, "_is_sidecar_writer_rank", return_value=False),
        patch.object(GPTModelExporter, "_any_rank", staticmethod(lambda local: local)),
        patch.object(uem.torch.distributed, "is_initialized", return_value=True),
        patch.object(uem, "get_expert_model_parallel_world_size", return_value=2),
        patch.object(uem, "get_pipeline_model_parallel_rank", return_value=0),
        patch.object(uem, "get_pipeline_model_parallel_world_size", return_value=1),
        patch.object(uem, "get_tensor_model_parallel_rank", return_value=0),
        pytest.raises(NotImplementedError, match="packed local experts"),
    ):
        exporter.save_pretrained("unused", "unused")


def _test_sequential_experts_export_at_ep(model_dir, tmp_path, rank, size):
    config = transformers.AutoConfig.from_pretrained(model_dir)
    model = get_mcore_gpt_model(
        expert_model_parallel_size=size,
        initialize_megatron=True,
        num_layers=config.num_hidden_layers,
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        num_query_groups=config.num_key_value_heads,
        ffn_hidden_size=config.intermediate_size,
        max_sequence_length=config.max_position_embeddings,
        vocab_size=config.vocab_size,
        normalization="RMSNorm",
        kv_channels=config.hidden_size // config.num_attention_heads,
        qk_layernorm=True,
        num_moe_experts=config.num_experts,
        moe_ffn_hidden_size=config.moe_intermediate_size,
        moe_grouped_gemm=False,
    ).cuda()
    export_dir = tmp_path / "export"
    stale = export_dir / "model-00001-of-00002-ep007.json"  # left by an export at a larger EP
    if rank == 0:
        export_dir.mkdir()
        stale.write_text('{"metadata": {"total_size": 0}, "weight_map": {}}')
    export_mcore_gpt_to_hf(model, model_dir, dtype=torch.bfloat16, export_dir=str(export_dir))
    assert not stale.exists()

    # Direct access to SequentialMLP experts stays rank-local: it needs no peer.
    exporter = GPTModelExporter(model, model_dir)
    if rank == 0:
        with patch.object(
            torch.distributed, "all_reduce", side_effect=AssertionError("waits for a peer")
        ):
            assert exporter.layer_state_dicts

    # Each rank's experts must land under their global ids, from whichever shard holds them.
    weight_map = json.loads((export_dir / "model.safetensors.index.json").read_text())["weight_map"]
    for layer_id, layer in enumerate(model.decoder.layers):
        for expert_id, expert in zip(
            layer.mlp.local_expert_indices, layer.mlp.experts.local_experts
        ):
            name = f"model.layers.{layer_id}.mlp.experts.{expert_id}.down_proj.weight"
            with safe_open(str(export_dir / weight_map[name]), framework="pt") as f:
                exported = f.get_tensor(name)
            assert torch.equal(exported, expert.linear_fc2.weight.detach().bfloat16().cpu()), name
    if rank == 0:
        assert_exported_checkpoint_matches(
            export_dir, model_dir, check_values=False, allow_unexpected=("mlp.gate.expert_bias",)
        )


def test_sequential_experts_export_at_ep(dist_workers_size_2, tmp_path):
    """SequentialMLP experts exported at EP=2 keep every expert under its global id."""
    model_dir = create_tiny_qwen3_moe_dir(tmp_path)
    dist_workers_size_2.run(partial(_test_sequential_experts_export_at_ep, model_dir, tmp_path))


def _test_mla_export_keeps_hf_head_dim(model_dir, rank, size):
    model = get_mcore_gpt_model(
        tensor_model_parallel_size=size,
        pipeline_model_parallel_size=1,
        initialize_megatron=True,
        num_layers=2,
        hidden_size=128,
        num_attention_heads=2,
        vocab_size=128,
        max_sequence_length=128,
        transformer_impl="transformer_engine",
        multi_latent_attention=True,
    ).cuda()
    hf_head_dim = transformers.AutoConfig.from_pretrained(model_dir).head_dim
    # kv_channels is MLA's V head dim, which the exporter used to write as HF's head_dim.
    assert model.config.kv_channels != hf_head_dim
    exporter = GPTModelExporter(model, str(model_dir))
    assert exporter._hf_text_config.head_dim == hf_head_dim


def test_mla_export_keeps_hf_head_dim(dist_workers_size_1, tmp_path):
    model_dir = create_tiny_deepseek_v3_dir(tmp_path)
    dist_workers_size_1.run(partial(_test_mla_export_keeps_hf_head_dim, model_dir))


def _get_tiny_llama_gpt(model_dir, **parallel_kwargs):
    config = transformers.AutoConfig.from_pretrained(model_dir)
    return get_mcore_gpt_model(
        initialize_megatron=True,
        num_layers=config.num_hidden_layers,
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        num_query_groups=config.num_key_value_heads,
        ffn_hidden_size=config.intermediate_size,
        max_sequence_length=config.max_position_embeddings,
        vocab_size=config.vocab_size,
        normalization="RMSNorm",
        transformer_impl="modelopt",
        **parallel_kwargs,
    ).cuda()


def _test_export_rejects_weight_only_awq(model_dir, tmp_path, rank, size):
    model = _get_tiny_llama_gpt(model_dir, tensor_model_parallel_size=size)
    model = mtq.quantize(model, mtq.INT4_AWQ_CFG, get_forward(model))
    with pytest.raises(NotImplementedError, match="pre_quant_scale"):
        export_mcore_gpt_to_hf(
            model, model_dir, dtype=torch.bfloat16, export_dir=str(tmp_path / "export")
        )

    # Direct state access refuses before caching anything, so a retry refuses again.
    exporter = GPTModelExporter(model, model_dir)
    for _ in range(2):
        with pytest.raises(NotImplementedError, match="pre_quant_scale"):
            exporter.state_dict
        with pytest.raises(NotImplementedError, match="pre_quant_scale"):
            exporter.layer_state_dicts

    # A draft-only export writes none of the base's scaled weights, so a BF16 draft passes.
    eagle_config = {**deepcopy(default_eagle_config), "use_aux_hidden_state": True}
    model = mtsp.convert(model, [("eagle", {"eagle_architecture_config": eagle_config})])
    exporter = GPTModelExporter(model, model_dir, export_extra_modules=True)
    assert not exporter._has_pre_quant_scale(exporter._export_roots(draft=True))
    assert exporter._has_pre_quant_scale(exporter._export_roots(draft=False))
    # Its EAGLE rule book can't write the base, so base reads are refused.
    with pytest.raises(ValueError, match="export_extra_modules"):
        exporter.state_dict


def test_export_rejects_weight_only_awq(dist_workers_size_1, tmp_path):
    """W4A16 AWQ folds 1 / pre_quant_scale into weights that export would write without it."""
    # INT4 AWQ quantizes in blocks of 128 input features.
    model_dir = create_tiny_llama_dir(tmp_path, hidden_size=128, intermediate_size=256)
    dist_workers_size_1.run(partial(_test_export_rejects_weight_only_awq, model_dir, tmp_path))


def _test_export_pp2_rejects_pre_quant_scale_on_one_stage(model_dir, tmp_path, rank, size):
    model = _get_tiny_llama_gpt(model_dir, pipeline_model_parallel_size=size)
    # Weight-only calibration needs no PP forward; then an AWQ-style scale on stage 0 only.
    model = mtq.quantize(model, {**mtq.INT4_AWQ_CFG, "algorithm": "max"})
    if rank == 0:
        fc1 = model.decoder.layers[0].mlp.linear_fc1
        fc1.input_quantizer.pre_quant_scale = torch.ones(fc1.weight.shape[1], device="cuda")
    export_dir = tmp_path / "export"
    # A stage-local refusal would leave the other stage waiting in an export collective.
    with (
        bounded_collectives(seconds=60),
        pytest.raises(NotImplementedError, match="pre_quant_scale"),
    ):
        export_mcore_gpt_to_hf(model, model_dir, dtype=torch.bfloat16, export_dir=str(export_dir))
    assert not list(export_dir.glob("*.safetensors"))


def test_export_pp2_rejects_pre_quant_scale_on_one_stage(dist_workers_size_2, tmp_path):
    """Every pipeline stage refuses, including one that holds no pre_quant_scale itself."""
    model_dir = create_tiny_llama_dir(tmp_path, hidden_size=128, intermediate_size=256)
    dist_workers_size_2.run(
        partial(_test_export_pp2_rejects_pre_quant_scale_on_one_stage, model_dir, tmp_path)
    )


_GGML_QFORMAT = GGML_FORMAT_NAMES[0]


@pytest.mark.parametrize(
    ("weight_cfg", "refused"),
    [
        pytest.param(
            {"num_bits": (2, 1), "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}},
            True,
            id="fp4",
        ),
        pytest.param({"num_bits": (4, 3)}, False, id="fp8"),
        pytest.param(
            {
                "num_bits": _GGML_QFORMAT,
                "block_sizes": {-1: getattr(ggml, f"{_GGML_QFORMAT.upper()}_BLOCK_SIZE")},
                "backend": "ggml",
            },
            True,
            id="ggml",
        ),
    ],
)
def test_retained_pre_quant_scale_refused_where_format_reads_it(weight_cfg, refused):
    """Resmoothing keeps a disabled scale, which FP4 resolution reads as AWQ and GGML refuses.

    The check must answer rather than raise as the GGML format resolver does, so that the ranks
    still agree before anyone raises.
    """
    linear = torch.nn.Linear(256, 2, bias=False)
    linear.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(**weight_cfg))
    linear.input_quantizer = TensorQuantizer()
    linear.input_quantizer.disable()
    linear.input_quantizer.pre_quant_scale = torch.ones(256)
    linear.input_quantizer._enable_pre_quant_scale = False
    exporter = _new_exporter()
    assert exporter._drops_pre_quant_scale(linear) is refused


def test_retained_pre_quant_scale_refused_behind_a_supported_layer(tmp_path):
    """The scale refusal wins over the format scan, which raises on a GGML layer that kept one."""
    fp8 = torch.nn.Linear(256, 2, bias=False)
    fp8.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=(4, 3)))
    ggml_linear = torch.nn.Linear(256, 2, bias=False)
    ggml_linear.weight_quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            num_bits=_GGML_QFORMAT,
            block_sizes={-1: getattr(ggml, f"{_GGML_QFORMAT.upper()}_BLOCK_SIZE")},
            backend="ggml",
        )
    )
    ggml_linear.input_quantizer = TensorQuantizer()
    ggml_linear.input_quantizer.disable()
    ggml_linear.input_quantizer.pre_quant_scale = torch.ones(256)
    ggml_linear.input_quantizer._enable_pre_quant_scale = False
    exporter = _new_exporter()
    exporter.model = torch.nn.Module()
    exporter.model.decoder = torch.nn.Sequential(fp8, ggml_linear)
    exporter.rules = {}

    with (
        patch.object(exporter, "_is_sidecar_writer_rank", return_value=False),
        patch.object(uem, "get_pipeline_model_parallel_rank", return_value=0),
        patch.object(uem, "get_pipeline_model_parallel_world_size", return_value=1),
        patch.object(uem, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(uem, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(uem, "get_expert_model_parallel_rank", return_value=0),
        patch.object(uem, "get_data_parallel_rank", return_value=0),
        pytest.raises(NotImplementedError, match="pre_quant_scale"),
    ):
        exporter.save_pretrained(str(tmp_path / "export"), "unused")
    assert not (tmp_path / "export").exists()


def _test_direct_state_ignores_mtp_only_pre_quant_scale(model_dir, tmp_path, rank, size):
    model = _get_tiny_llama_gpt(model_dir, tensor_model_parallel_size=size, mtp_num_layers=1)
    model = mtq.quantize(model, {**mtq.INT4_AWQ_CFG, "algorithm": "max"}, get_forward(model))
    mtp_linear = next(
        m
        for m in model.mtp.modules()
        if isinstance(getattr(m, "input_quantizer", None), TensorQuantizer)
        and getattr(m, "weight", None) is not None
    )
    mtp_linear.input_quantizer.pre_quant_scale = torch.ones(
        mtp_linear.weight.shape[1], device="cuda"
    )
    # The lazy base build doesn't write the live MTP, so the scale doesn't block it ...
    exporter = GPTModelExporter(model, model_dir)
    layers = exporter.layer_state_dicts
    assert layers
    # A base exporter refuses the draft export (other rule book) and keeps its cache.
    with pytest.raises(ValueError, match="export_extra_modules"):
        exporter.extra_state_dict
    assert exporter.layer_state_dicts is layers
    # ... but save_pretrained exports the MTP too, so it refuses.
    with pytest.raises(NotImplementedError, match="pre_quant_scale"):
        export_mcore_gpt_to_hf(
            model, model_dir, dtype=torch.bfloat16, export_dir=str(tmp_path / "export")
        )


def test_direct_state_ignores_mtp_only_pre_quant_scale(dist_workers_size_1, tmp_path):
    model_dir = create_tiny_llama_dir(tmp_path, hidden_size=128, intermediate_size=256)
    dist_workers_size_1.run(
        partial(_test_direct_state_ignores_mtp_only_pre_quant_scale, model_dir, tmp_path)
    )


def _get_tiny_nemotron_h_grouped_ep(model_dir, size):
    config = transformers.AutoConfig.from_pretrained(model_dir)
    initialize_for_megatron(expert_model_parallel_size=size)
    return get_mcore_hybrid_model(
        expert_model_parallel_size=size,
        num_layers=config.num_hidden_layers,
        hybrid_layer_pattern=config.hybrid_override_pattern,
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        num_query_groups=config.num_key_value_heads,
        ffn_hidden_size=config.intermediate_size,
        max_sequence_length=config.max_position_embeddings,
        vocab_size=config.vocab_size,
        mamba_state_dim=config.ssm_state_size,
        mamba_num_heads=config.mamba_num_heads,
        mamba_head_dim=config.mamba_head_dim,
        mamba_num_groups=config.n_groups,
        num_moe_experts=config.n_routed_experts,
        moe_ffn_hidden_size=config.moe_intermediate_size,
        moe_shared_expert_intermediate_size=config.moe_shared_expert_intermediate_size,
        moe_grouped_gemm=True,
        normalization="RMSNorm",
        transformer_impl="transformer_engine",
    ).cuda()


def _test_direct_state_ep2_rejects_pre_quant_scale_on_one_rank(model_dir, rank, size):
    model = _get_tiny_nemotron_h_grouped_ep(model_dir, size)
    model = mtq.quantize(model, {**mtq.FP8_DEFAULT_CFG, "algorithm": "max"})
    if rank == 0:
        experts = next(m for m in model.modules() if hasattr(m, "num_gemms"))
        experts.input_quantizer.pre_quant_scale = torch.ones(1, device="cuda")
    exporter = GPTModelExporter(model, model_dir)
    # A rank-local refusal in the expert loop would leave the peer in the expert gather; make
    # reaching that gather fail instead of hang.
    with (
        patch.object(
            uem, "gather_state_dicts", side_effect=AssertionError("entered expert gather")
        ),
        pytest.raises(NotImplementedError, match="pre_quant_scale"),
    ):
        exporter.state_dict


def test_direct_state_ep2_rejects_pre_quant_scale_on_one_rank(dist_workers_size_2, tmp_path):
    """Direct state access agrees with its expert-parallel peers before the grouped-expert gather."""
    model_dir = create_tiny_nemotron_h_dir(tmp_path)
    dist_workers_size_2.run(
        partial(_test_direct_state_ep2_rejects_pre_quant_scale_on_one_rank, model_dir)
    )


def _test_direct_state_ep2_one_rank_draft_read_keeps_base_cache(model_dir, rank, size):
    model = _get_tiny_nemotron_h_grouped_ep(model_dir, size)
    exporter = GPTModelExporter(model, model_dir)
    layers = exporter.layer_state_dicts  # grouped experts: collective over the EP group
    if rank == 0:
        with pytest.raises(ValueError, match="export_extra_modules"):
            exporter.extra_state_dict
    # Both ranks still hold the base build, so neither re-enters the EP collectives.
    with (
        patch.object(torch.distributed, "all_reduce", side_effect=AssertionError("rebuilt")),
        patch.object(uem, "gather_state_dicts", side_effect=AssertionError("rebuilt")),
    ):
        assert exporter.layer_state_dicts is layers


def test_direct_state_ep2_one_rank_draft_read_keeps_base_cache(dist_workers_size_2, tmp_path):
    """A rank-local read of the other export can't make one EP peer rebuild the base alone."""
    model_dir = create_tiny_nemotron_h_dir(tmp_path)
    dist_workers_size_2.run(
        partial(_test_direct_state_ep2_one_rank_draft_read_keeps_base_cache, model_dir)
    )


@pytest.mark.parametrize("qformat", GGML_FORMAT_NAMES)
def test_megatron_ggml_export_rejects_pipeline_parallelism(qformat):
    """GGML packing requires PP=1 so the fused-MoE rejection reaches every rank.

    The rejection raises from inside the per-expert loops, so a stage owning no expert would
    skip it and block in save_pretrained's collectives while its peers exit. PP=1 removes the
    divergence rather than trying to detect it.
    """
    block_size = getattr(ggml, f"{qformat.upper()}_BLOCK_SIZE")
    linear = torch.nn.Linear(256, 2, bias=False, dtype=torch.bfloat16)
    linear.weight_quantizer = TensorQuantizer(
        QuantizerAttributeConfig(
            num_bits=qformat,
            block_sizes={-1: block_size},
            backend="ggml",
        )
    )
    exporter = _new_exporter()
    exporter.model = torch.nn.Sequential(linear)
    exporter.rules = {}

    with (
        patch.object(exporter, "_is_sidecar_writer_rank", return_value=False),
        patch.object(uem, "get_pipeline_model_parallel_rank", return_value=0),
        patch.object(uem, "get_pipeline_model_parallel_world_size", return_value=2),
        patch.object(uem, "get_tensor_model_parallel_rank", return_value=0),
        patch.object(uem, "get_tensor_model_parallel_world_size", return_value=1),
        pytest.raises(NotImplementedError, match="pipeline model parallel size 1"),
    ):
        exporter.save_pretrained("unused", "unused")


def _verify_exported_metadata(export_dir: Path, model_type, quant_config, extra_module):
    # The router bias decides expert routing: FP32 like Megatron's buffer and HF's checkpoints.
    bias_dtypes = set()
    for shard in export_dir.glob("*.safetensors"):
        with safe_open(str(shard), framework="pt") as f:
            for key in f.keys():  # noqa: SIM118 - safe_open is not iterable
                if key.endswith(("expert_bias", "e_score_correction_bias")):
                    bias_dtypes.add(f.get_slice(key).get_dtype())
    assert bias_dtypes <= {"F32"}, bias_dtypes
    if model_type == "qwen3_moe":
        assert bias_dtypes
    if model_type == "qwen3vl" and quant_config:
        # The vision tower is copied through unquantized.
        quant = json.loads((export_dir / "hf_quant_config.json").read_text())["quantization"]
        assert "model.visual*" in quant["exclude_modules"]
    if model_type == "llama" and quant_config is None and extra_module is None:
        # The source generation config (top_p without do_sample) is copied through as-is.
        generation_config = json.loads((export_dir / "generation_config.json").read_text())
        assert generation_config["top_p"] == 0.5


def _verify_functional_kv_cache_export(model, export_dir: Path):
    """The functional KV-cache export writes the same scales and config as this exporter."""
    attentions = [m for m in model.modules() if hasattr(m, "k_bmm_quantizer")]
    states = [capture_kv_cache_export_state(attention) for attention in attentions]
    assert states and None not in states
    exported = load_safetensors_dir(export_dir)
    for kind in ("k_scale", "v_scale"):
        names = sorted(
            (name for name in exported if name.endswith(kind)),
            key=lambda name: int(re.search(r"layers\.(\d+)\.", name).group(1)),
        )
        assert len(names) == len(states)
        for name, state in zip(names, states):
            torch.testing.assert_close(exported[name], getattr(state, kind).to(exported[name]))
    config = build_hf_quantization_config({}, [get_kv_cache_export_spec(a) for a in attentions])
    quantization_config = json.loads((export_dir / "config.json").read_text())[
        "quantization_config"
    ]
    assert config["kv_cache_scheme"] == quantization_config["kv_cache_scheme"]


def _verify_eagle3_draft(model, draft_dir: Path):
    config = json.loads((draft_dir / "config.json").read_text())
    assert config["architectures"] == ["LlamaForCausalLMEagle3"]
    assert config["hidden_size"] == model.config.hidden_size
    assert config["eagle_config"]["use_aux_hidden_state"]
    draft = load_safetensors_dir(draft_dir)
    hidden = model.config.hidden_size
    # fc maps the base model's concatenated auxiliary hidden states to one.
    aux_layers = len(config["eagle_config"]["eagle_aux_hidden_state_layer_ids"])
    assert draft["fc.weight"].shape == (hidden, aux_layers * hidden)
    # The draft layer attends over the input embeddings concatenated with the hidden states.
    assert draft["midlayer.self_attn.q_proj.weight"].shape[1] == 2 * hidden
    expected = {
        "fc.weight",
        "midlayer.input_layernorm.weight",
        "midlayer.hidden_norm.weight",
        "midlayer.post_attention_layernorm.weight",
        *(f"midlayer.self_attn.{p}_proj.weight" for p in "qkvo"),
        *(f"midlayer.mlp.{p}_proj.weight" for p in ("gate", "up", "down")),
        "lm_head.weight",
        "d2t",
    }
    assert set(draft) == expected, set(draft) ^ expected
    draft_vocab_size = config["draft_vocab_size"]
    assert draft_vocab_size < config["vocab_size"]
    assert draft["lm_head.weight"].shape == (draft_vocab_size, hidden)
    # As set in _test_unified_export_megatron: each draft token's offset to its target token.
    torch.testing.assert_close(draft["d2t"], torch.arange(draft_vocab_size))


def _test_unified_export_megatron(
    tmp_path,
    model_type,
    extra_module,
    quant_config,
    kv_cache_quant_cfg,
    rank,
    size,
    model_dir=None,
):
    if model_type == "nemotron_h":
        config = transformers.AutoConfig.from_pretrained(model_dir)
        model = get_mcore_hybrid_model(
            tensor_model_parallel_size=size,
            pipeline_model_parallel_size=1,
            initialize_megatron=True,
            num_layers=config.num_hidden_layers,
            hybrid_layer_pattern=config.hybrid_override_pattern,
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_query_groups=config.num_key_value_heads,
            ffn_hidden_size=config.intermediate_size,
            max_sequence_length=config.max_position_embeddings,
            vocab_size=config.vocab_size,
            mamba_state_dim=config.ssm_state_size,
            mamba_num_heads=config.mamba_num_heads,
            mamba_head_dim=config.mamba_head_dim,
            mamba_num_groups=config.n_groups,
            num_moe_experts=config.n_routed_experts,
            moe_ffn_hidden_size=config.moe_intermediate_size,
            moe_shared_expert_intermediate_size=config.moe_shared_expert_intermediate_size,
            # NemotronH is the only arch that exports fused grouped-GEMM experts.
            moe_grouped_gemm=True,
            # NemotronH norms are RMSNorm; the builder defaults to LayerNorm, whose biases have no
            # counterpart in the HF checkpoint.
            normalization="RMSNorm",
        ).cuda()
    elif model_type == "qwen3vl":
        config = transformers.AutoConfig.from_pretrained(model_dir)
        text_cfg = config.text_config
        num_layers = text_cfg.num_hidden_layers
        hidden_size = text_cfg.hidden_size
        num_attention_heads = text_cfg.num_attention_heads
        num_query_groups = text_cfg.num_key_value_heads
        ffn_hidden_size = text_cfg.intermediate_size
        max_sequence_length = text_cfg.max_position_embeddings
        vocab_size = text_cfg.vocab_size
        extra_kwargs = {"kv_channels": text_cfg.head_dim, "qk_layernorm": True}
    elif model_type in {"qwen3_5_moe_vl_grouped", "qwen3_5_moe_vl_sequential"}:
        text_cfg = transformers.AutoConfig.from_pretrained(model_dir).text_config
        num_layers = text_cfg.num_hidden_layers
        hidden_size = text_cfg.hidden_size
        num_attention_heads = text_cfg.num_attention_heads
        num_query_groups = text_cfg.num_key_value_heads
        ffn_hidden_size = text_cfg.intermediate_size
        max_sequence_length = text_cfg.max_position_embeddings
        vocab_size = text_cfg.vocab_size
        # Hybrid GatedDeltaNet + gated attention, with routed experts stored packed.
        extra_kwargs = {
            "kv_channels": text_cfg.head_dim,
            "qk_layernorm": True,
            "experimental_attention_variant": "gated_delta_net",
            "num_moe_experts": text_cfg.num_experts,
            "moe_ffn_hidden_size": text_cfg.moe_intermediate_size,
            "moe_shared_expert_intermediate_size": text_cfg.shared_expert_intermediate_size,
            "moe_shared_expert_gate": True,
            # Match the HF layer_types pattern (every Nth layer is full attention, rest GDN).
            "linear_attention_freq": len(text_cfg.layer_types),
            # Both layouts must reach the same per-expert HF tensors, via
            # GroupedGatedMLPSlicing (TEGroupedMLP) and GatedMLPSlicing (SequentialMLP).
            "moe_grouped_gemm": model_type.endswith("grouped"),
        }
    elif model_type == "qwen3_moe":
        config = transformers.AutoConfig.from_pretrained(model_dir)
        num_layers = config.num_hidden_layers
        hidden_size = config.hidden_size
        num_attention_heads = config.num_attention_heads
        num_query_groups = config.num_key_value_heads
        ffn_hidden_size = config.intermediate_size
        max_sequence_length = config.max_position_embeddings
        vocab_size = config.vocab_size
        # SequentialMLP: the Qwen3 rules only cover per-expert (``local_experts``) MoE.
        extra_kwargs = {
            "kv_channels": config.hidden_size // config.num_attention_heads,
            "qk_layernorm": True,
            "num_moe_experts": config.num_experts,
            "moe_ffn_hidden_size": config.moe_intermediate_size,
            "moe_grouped_gemm": False,
        }
    elif model_type in {"llama", "nemotron"}:
        config = transformers.AutoConfig.from_pretrained(model_dir)
        num_layers = config.num_hidden_layers
        hidden_size = config.hidden_size
        num_attention_heads = config.num_attention_heads
        num_query_groups = config.num_key_value_heads
        ffn_hidden_size = config.intermediate_size
        max_sequence_length = config.max_position_embeddings
        vocab_size = config.vocab_size
        extra_kwargs = {}
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    activation_func = "squared_relu" if model_type == "nemotron" else "swiglu"
    normalization = "LayerNorm" if model_type == "nemotron" else "RMSNorm"

    model = (
        model
        if model_type == "nemotron_h"
        else get_mcore_gpt_model(
            tensor_model_parallel_size=size,
            pipeline_model_parallel_size=1,
            initialize_megatron=True,
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_query_groups=num_query_groups,
            ffn_hidden_size=ffn_hidden_size,
            max_sequence_length=max_sequence_length,
            vocab_size=vocab_size,
            activation_func=activation_func,
            normalization=normalization,
            transformer_impl="modelopt",
            **extra_kwargs,
        ).cuda()
    )

    if quant_config:
        quant_config_dict = getattr(mtq, quant_config)
        if kv_cache_quant_cfg:
            kv_quant_cfg = getattr(mtq, kv_cache_quant_cfg)["quant_cfg"]
            quant_config_dict = mtq.utils.update_quant_cfg_with_kv_cache_quant(
                quant_config_dict, kv_quant_cfg
            )
        forward = get_forward(model)
        model = mtq.quantize(model, quant_config_dict, forward)

    if extra_module == "medusa":
        config = {
            "medusa_num_heads": 1,
            "medusa_num_layers": 1,
        }
        model = mtsp.convert(model, [("medusa", config)])
        assert isinstance(model, _DynamicMedusaGPTModel)
        if not quant_config:
            # Quantize only the draft heads, which the base export neither writes nor describes.
            mtq.quantize(model, mtq.MXFP8_DEFAULT_CFG)
            mtq.disable_quantizer(model, lambda name: "medusa_heads" not in name)
    elif extra_module in ("eagle", "eagle3"):
        eagle_config = deepcopy(default_eagle_config)
        eagle_config["use_aux_hidden_state"] = extra_module == "eagle3"
        if extra_module == "eagle3":
            # A draft vocabulary smaller than the target's, mapped back to it by d2t.
            eagle_config["draft_vocab_size"] = vocab_size // 2
        model = mtsp.convert(model, [("eagle", {"eagle_architecture_config": eagle_config})])
        assert isinstance(model, _DynamicEagleGPTModel)
        if extra_module == "eagle3":
            # Draft token i is target token i + d2t[i] = 2i.
            d2t = model.eagle_module.d2t
            d2t.copy_(torch.arange(d2t.numel(), device=d2t.device))

    hf_config_dir = model_dir

    tmp_export_dir = tmp_path / "export"
    if quant_config == "MXFP8_DEFAULT_CFG":
        # No quantization config is mapped for MXFP8: refuse rather than write unlabeled weights.
        with pytest.raises(NotImplementedError, match="mxfp8"):
            export_mcore_gpt_to_hf(model, hf_config_dir, export_dir=str(tmp_export_dir))
        assert not tmp_export_dir.exists()
        return
    export_mcore_gpt_to_hf(
        model,
        hf_config_dir,
        dtype=torch.bfloat16,
        export_dir=str(tmp_export_dir),
    )
    if extra_module == "eagle":
        with pytest.raises(NotImplementedError, match="EAGLE-1"):
            export_mcore_gpt_to_hf(
                model, hf_config_dir, export_extra_modules=True, export_dir=str(tmp_path / "draft")
            )
    elif extra_module == "eagle3":
        draft_dir = tmp_path / "draft"
        export_mcore_gpt_to_hf(
            model, hf_config_dir, export_extra_modules=True, export_dir=str(draft_dir)
        )
        if rank == 0:
            _verify_eagle3_draft(model, draft_dir)

    if quant_config:
        _verify_model_quant_config(tmp_export_dir, quant_config, kv_cache_quant_cfg)
    else:
        assert not (tmp_export_dir / "hf_quant_config.json").exists()
    if quant_config == "NVFP4_EXPERTS_ONLY_CFG" and rank == 0:
        scales = [k for k in load_safetensors_dir(tmp_export_dir) if k.endswith("weight_scale")]
        assert scales
        assert all(".experts." in k for k in scales)
    if kv_cache_quant_cfg and rank == 0:
        _verify_functional_kv_cache_export(model, tmp_export_dir)

    if rank == 0:
        _verify_exported_metadata(tmp_export_dir, model_type, quant_config, extra_module)

    if rank == 0 and extra_module is None:
        # Names / shapes only: these Megatron weights are random, not loaded from model_dir.
        allow_missing = ()
        # get_mcore_gpt_model always enables the MoE router bias; tiny HF configs have none.
        allow_unexpected = ("mlp.gate.expert_bias",)
        if model_type.startswith("qwen3_5_moe_vl"):
            # The BF16 source packs routed experts; quantized export writes them per expert, as
            # the released NVFP4 checkpoints do. Both sides of that expansion differ from the
            # reference, so assert_per_expert_experts_complete below carries the real coverage.
            allow_missing = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
            allow_unexpected += ("mlp.experts.",)
        assert_exported_checkpoint_matches(
            tmp_export_dir,
            model_dir,
            check_values=False,
            allow_missing=allow_missing,
            allow_unexpected=allow_unexpected,
        )
        if model_type.startswith("qwen3_5_moe_vl"):
            assert_per_expert_experts_complete(tmp_export_dir)

    if model_type == "qwen3vl" and rank == 0:
        # try to load the model and run a forward pass
        vl_model = Qwen3VLForConditionalGeneration.from_pretrained(
            tmp_export_dir, torch_dtype=torch.bfloat16
        ).cuda()
        input_ids = torch.zeros(1, 4, dtype=torch.long).cuda()
        with torch.no_grad():
            out = vl_model(input_ids=input_ids)
        assert out.logits.shape[-1] == vl_model.config.text_config.vocab_size


@pytest.mark.parametrize(
    ("model_type", "extra_module", "quant_config", "kv_cache_quant_cfg"),
    [
        ("nemotron", None, None, None),
        # NemotronH (Mamba + attention + grouped-GEMM MoE) is the stronger quantized case, but it
        # routes no NVFP4 weight through the dense-MLP rules, so keep one dense NVFP4 param too.
        ("nemotron", None, "NVFP4_DEFAULT_CFG", None),
        ("nemotron_h", None, "NVFP4_DEFAULT_CFG", None),
        ("nemotron_h", None, "NVFP4_DEFAULT_CFG", "FP8_KV_CFG"),
        # Only the grouped experts are quantized, so they alone must produce the configs.
        ("nemotron_h", None, "NVFP4_EXPERTS_ONLY_CFG", None),
        ("nemotron", "eagle", None, None),
        ("nemotron", "medusa", None, None),
        ("llama", None, None, None),
        ("llama", None, "FP8_DEFAULT_CFG", None),
        ("llama", None, "FP8_DEFAULT_CFG", "FP8_KV_CFG"),
        ("llama", None, "MXFP4_MLP_WEIGHT_ONLY_CFG", None),
        ("llama", None, "MXFP8_DEFAULT_CFG", None),
        ("llama", "eagle", None, None),
        ("llama", "eagle3", None, None),
        ("llama", "medusa", None, None),
        ("qwen3vl", None, None, None),
        ("qwen3vl", None, "FP8_DEFAULT_CFG", None),
        # Regression guard: routed experts used to be dropped silently from the export.
        ("qwen3_moe", None, None, None),
        ("qwen3_moe", None, "FP8_DEFAULT_CFG", None),
        # Packed routed experts (Qwen3.5). NVFP4 keeps per-expert block scales while FP8 merges a
        # single scale, so the packing rules only get full coverage across both formats.
        ("qwen3_5_moe_vl_grouped", None, "NVFP4_DEFAULT_CFG", None),
        ("qwen3_5_moe_vl_grouped", None, "FP8_DEFAULT_CFG", None),
        ("qwen3_5_moe_vl_sequential", None, "NVFP4_DEFAULT_CFG", None),
    ],
)
def test_unified_export_megatron(
    dist_workers_size_1, tmp_path, model_type, extra_module, quant_config, kv_cache_quant_cfg
):
    if model_type == "llama":
        model_dir = create_tiny_llama_dir(tmp_path)
        # Valid to load, but rejected by GenerationConfig.save_pretrained's validation.
        (model_dir / "generation_config.json").write_text(
            json.dumps({"top_p": 0.5, "do_sample": False})
        )
    elif model_type == "qwen3vl":
        model_dir = create_tiny_qwen3vl_dir(tmp_path)
    elif model_type == "nemotron":
        model_dir = create_tiny_nemotron_dir(tmp_path)
    elif model_type == "nemotron_h":
        model_dir = create_tiny_nemotron_h_dir(tmp_path)
    elif model_type == "qwen3_moe":
        model_dir = create_tiny_qwen3_moe_dir(tmp_path)
    elif model_type.startswith("qwen3_5_moe_vl"):
        model_dir = create_tiny_qwen3_5_moe_vl_dir(tmp_path)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    # TODO: Fix TP>1 failures
    dist_workers_size_1.run(
        partial(
            _test_unified_export_megatron,
            tmp_path,
            model_type,
            extra_module,
            quant_config,
            kv_cache_quant_cfg,
            model_dir=model_dir,
        ),
    )


def _test_unified_import_megatron(model_dir, rank, size, model_type="llama"):
    config = transformers.AutoConfig.from_pretrained(model_dir)

    if model_type == "qwen3vl":
        cfg = config.text_config
        extra_kwargs = {
            "kv_channels": cfg.head_dim,
            "transformer_impl": "modelopt",
            "qk_layernorm": True,
        }
    else:
        cfg = config
        extra_kwargs = {}

    model = get_mcore_gpt_model(
        tensor_model_parallel_size=size,
        pipeline_model_parallel_size=1,
        initialize_megatron=True,
        num_layers=cfg.num_hidden_layers,
        hidden_size=cfg.hidden_size,
        num_attention_heads=cfg.num_attention_heads,
        num_query_groups=cfg.num_key_value_heads,
        ffn_hidden_size=cfg.intermediate_size,
        max_sequence_length=cfg.max_position_embeddings,
        vocab_size=cfg.vocab_size,
        activation_func="swiglu",
        normalization="RMSNorm",
        **extra_kwargs,
    ).cuda()

    import_mcore_gpt_from_hf(model, model_dir)


@pytest.mark.parametrize("model_type", ["llama", "qwen3vl"])
def test_unified_import_megatron(dist_workers, tmp_path, model_type):
    num_gpus = torch.cuda.device_count()
    if model_type == "llama":
        model_dir = create_tiny_llama_dir(tmp_path, num_key_value_heads=num_gpus)
    elif model_type == "qwen3vl":
        model_dir = create_tiny_qwen3vl_dir(
            tmp_path,
            num_attention_heads=num_gpus,
            num_key_value_heads=num_gpus,
            hidden_size=num_gpus * 8,  # head_dim=8
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    dist_workers.run(partial(_test_unified_import_megatron, model_dir, model_type=model_type))


def _test_qkv_slicing_gqa_tp2(tmp_path, rank, size):
    """Export a GQA model with TP=2 to verify _qkv_slicing handles sharded weights."""
    num_layers = 2
    hidden_size = 64
    num_attention_heads = 8
    num_query_groups = 2  # GQA: fewer KV heads than Q heads; both divisible by TP=2
    ffn_hidden_size = 128
    max_sequence_length = 32
    vocab_size = 64

    model = get_mcore_gpt_model(
        tensor_model_parallel_size=size,
        pipeline_model_parallel_size=1,
        initialize_megatron=True,
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_query_groups=num_query_groups,
        ffn_hidden_size=ffn_hidden_size,
        max_sequence_length=max_sequence_length,
        vocab_size=vocab_size,
        activation_func="swiglu",
        normalization="RMSNorm",
        transformer_impl="modelopt",
    ).cuda()

    # Quantize with FP8 to also exercise the per-channel weight_scale reshape in _qkv_slicing
    forward = get_forward(model)
    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward)

    pretrained_config = {
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": False,
        "hidden_size": hidden_size,
        "intermediate_size": ffn_hidden_size,
        "max_position_embeddings": max_sequence_length,
        "model_type": "llama",
        "num_attention_heads": num_attention_heads,
        "num_hidden_layers": num_layers,
        "num_key_value_heads": num_query_groups,
        "torch_dtype": "bfloat16",
    }
    if rank == 0:
        with open(tmp_path / "config.json", "w") as f:
            json.dump(pretrained_config, f)
    torch.distributed.barrier()

    export_dir = tmp_path / "export"
    export_mcore_gpt_to_hf(
        model,
        tmp_path,
        dtype=torch.bfloat16,
        export_dir=str(export_dir),
    )

    # Verify Q/K/V projections were exported (collect keys from all shard files)
    if rank == 0:
        safetensors_files = list(export_dir.glob("*.safetensors"))
        assert safetensors_files, "no safetensors files found in export dir"
        keys = []
        for sf in safetensors_files:
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                keys.extend(f.keys())
        assert any("q_proj.weight" in k for k in keys), "q_proj.weight missing from export"
        assert any("k_proj.weight" in k for k in keys), "k_proj.weight missing from export"
        assert any("v_proj.weight" in k for k in keys), "v_proj.weight missing from export"


def test_qkv_slicing_gqa_tp2(dist_workers_size_2, tmp_path):
    """Export with TP=2 on a GQA model should not raise a reshape error in _qkv_slicing."""
    dist_workers_size_2.run(partial(_test_qkv_slicing_gqa_tp2, tmp_path))


def _test_export_pp2_mtp_metadata_matches_shards(tmp_path, model_dir, rank, size):
    """With PP>1, per-shard JSON keys should exist in the referenced safetensors shard."""
    config = transformers.AutoConfig.from_pretrained(model_dir)

    model = get_mcore_gpt_model(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=size,
        initialize_megatron=True,
        num_layers=config.num_hidden_layers,
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        num_query_groups=config.num_key_value_heads,
        ffn_hidden_size=config.intermediate_size,
        max_sequence_length=config.max_position_embeddings,
        vocab_size=config.vocab_size,
        activation_func="swiglu",
        normalization="RMSNorm",
        transformer_impl="modelopt",
    ).cuda()

    export_dir = tmp_path / "export_pp2"
    original_get_mtp_state_dict = GPTModelExporter._get_mtp_state_dict

    # Simulate stage-local MTP tensors (only on the last PP rank).
    def _fake_get_mtp_state_dict(self, copy_from_pretrained=True):
        if rank != size - 1:
            return {}
        return {f"mtp.injected.rank{rank}.weight": torch.ones(8, dtype=torch.bfloat16).cpu()}

    GPTModelExporter._get_mtp_state_dict = _fake_get_mtp_state_dict

    try:
        export_mcore_gpt_to_hf(
            model,
            model_dir,
            dtype=torch.bfloat16,
            export_dir=str(export_dir),
        )
    finally:
        GPTModelExporter._get_mtp_state_dict = original_get_mtp_state_dict

    if rank == 0:
        shard_json_files = sorted(export_dir.glob("model-*.json"))
        assert shard_json_files, "no per-shard metadata json files found"

        shard_keys_cache = {}
        all_weight_map_keys = set()
        for shard_json_file in shard_json_files:
            with open(shard_json_file) as f:
                shard_meta = json.load(f)
            for key, shard_file in shard_meta["weight_map"].items():
                all_weight_map_keys.add(key)
                if shard_file not in shard_keys_cache:
                    with safe_open(
                        str(export_dir / shard_file), framework="pt", device="cpu"
                    ) as sf:
                        shard_keys_cache[shard_file] = set(sf.keys())
                assert key in shard_keys_cache[shard_file], (
                    f"key '{key}' from {shard_json_file.name} missing in {shard_file}"
                )

        assert any(key.startswith("mtp.injected.") for key in all_weight_map_keys), (
            "expected injected mtp.* key missing from shard metadata/index map"
        )


def test_unified_export_megatron_pp2_mtp_metadata_matches_shards(dist_workers_size_2, tmp_path):
    model_dir = create_tiny_llama_dir(tmp_path)
    dist_workers_size_2.run(
        partial(_test_export_pp2_mtp_metadata_matches_shards, tmp_path, model_dir)
    )


def _test_export_pp2_mtp_no_duplicate_tensors(tmp_path, model_dir, rank, size):
    """MCore builds an embedding on the MTP stage too; export must still write it exactly once.

    A quantizer on an MTP projection the rules don't export must not refuse the export either.
    """
    config = transformers.AutoConfig.from_pretrained(model_dir)

    model = get_mcore_gpt_model(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=size,
        initialize_megatron=True,
        num_layers=config.num_hidden_layers,
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        num_query_groups=config.num_key_value_heads,
        ffn_hidden_size=config.intermediate_size,
        max_sequence_length=config.max_position_embeddings,
        vocab_size=config.vocab_size,
        activation_func="swiglu",
        normalization="RMSNorm",
        transformer_impl="modelopt",
        mtp_num_layers=1,
    ).cuda()
    # Only the MTP eh_proj is quantized, in a format with no config, but Llama's rules don't export
    # it, so it must not refuse the BF16 export. Every rank quantizes, as that runs collectives.
    mtq.quantize(model, mtq.MXFP8_DEFAULT_CFG)
    mtq.disable_quantizer(model, lambda name: "eh_proj.weight_quantizer" not in name)
    mtq.enable_quantizer(model, "*eh_proj.weight_quantizer")
    enabled = [
        n for n, m in model.named_modules() if isinstance(m, TensorQuantizer) and m.is_enabled
    ]
    assert bool(enabled) == (rank == size - 1)  # the MTP lives on the last stage

    export_dir = tmp_path / "export_pp2_mtp_dedup"
    export_mcore_gpt_to_hf(model, model_dir, dtype=torch.bfloat16, export_dir=str(export_dir))

    if rank == 0:
        assert not (export_dir / "hf_quant_config.json").exists()
        shard_of = {}
        duplicated = {}
        for shard in sorted(export_dir.glob("model-*.safetensors")):
            with safe_open(str(shard), framework="pt", device="cpu") as sf:
                for key in sf.keys():  # noqa: SIM118
                    if key in shard_of:
                        duplicated[key] = (shard_of[key], shard.name)
                    shard_of[key] = shard.name
        assert not duplicated, f"tensors written to more than one shard: {duplicated}"
        assert "model.embed_tokens.weight" in shard_of


def test_unified_export_megatron_pp2_mtp_no_duplicate_tensors(dist_workers_size_2, tmp_path):
    model_dir = create_tiny_llama_dir(tmp_path)
    dist_workers_size_2.run(partial(_test_export_pp2_mtp_no_duplicate_tensors, tmp_path, model_dir))


# Per-channel FP8 on QKV whose tuple axis resolves to the plain "fp8" label.
_FP8_TUPLE_AXIS_QKV_CFG = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {
            "quantizer_name": "*linear_qkv.weight_quantizer",
            "cfg": {"num_bits": (4, 3), "axis": (0,)},
        },
    ],
    "algorithm": "max",
}


def _fp8_pb_real_fc2(model):
    """Real (not fake-quant) 2-D blockwise FP8 on linear_fc2 only."""
    mtq.quantize(model, mtq.FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG)
    mtq.disable_quantizer(model, lambda name: "linear_fc2.weight_quantizer" not in name)
    for name, module in model.named_modules():
        if name.endswith("linear_fc2.weight_quantizer"):
            module._fake_quant = False


def _test_export_pp2_quant_config_spans_stages(
    model_dir, export_dir, stage_cfgs, error, rank, size
):
    config = transformers.AutoConfig.from_pretrained(model_dir)
    config = getattr(config, "text_config", config)
    extra_kwargs = {}
    if getattr(config, "layer_types", None):
        # Qwen3.5: GatedDeltaNet layers, whose fused in_proj packing splits by rows.
        extra_kwargs = {
            "kv_channels": config.head_dim,
            "qk_layernorm": True,
            "experimental_attention_variant": "gated_delta_net",
            "linear_attention_freq": len(config.layer_types),
        }
    model = get_mcore_gpt_model(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=size,
        initialize_megatron=True,
        num_layers=config.num_hidden_layers,
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        num_query_groups=config.num_key_value_heads,
        ffn_hidden_size=config.intermediate_size,
        max_sequence_length=config.max_position_embeddings,
        vocab_size=config.vocab_size,
        activation_func="swiglu",
        normalization="RMSNorm",
        transformer_impl="modelopt",
        **extra_kwargs,
    ).cuda()
    # A stage is a config (by name, as a dict, or a function that quantizes), a (config, name) pair
    # to quantize only the matching quantizers, or None for none. Weight-only formats: activation calibration would
    # need a pipelined forward. Every rank quantizes, as that runs collectives.
    stage = stage_cfgs[rank]
    spec = stage_cfgs[0] if stage is None else stage
    cfg, keep = spec if isinstance(spec, tuple) else (spec, "")
    if callable(cfg):
        cfg(model)
    else:
        mtq.quantize(model, getattr(mtq, cfg) if isinstance(cfg, str) else cfg)
    if keep:
        mtq.disable_quantizer(model, lambda name: keep not in name)
    if stage is None:
        mtq.disable_quantizer(model, "*")

    if error is not None:
        # Each rank must raise, also those whose own stage exports fine, rather than hang.
        with bounded_collectives(), pytest.raises(error[0], match=error[1]):
            export_mcore_gpt_to_hf(model, model_dir, export_dir=str(export_dir))
        assert not export_dir.exists()
        return

    # MXFP8 and W4A16 NVFP4 on either stage: a per-layer config describes both.
    with bounded_collectives(seconds=120):
        export_mcore_gpt_to_hf(model, model_dir, dtype=torch.bfloat16, export_dir=str(export_dir))
    if rank == 0:
        hf_quant_config = json.loads((export_dir / "hf_quant_config.json").read_text())
        quantization = hf_quant_config["quantization"]
        config = json.loads((export_dir / "config.json").read_text())["quantization_config"]
        assert quantization["quant_algo"] == config["quant_algo"] == "MIXED_PRECISION"
        state_dict = load_safetensors_dir(export_dir)
        # Expected quant_algo, weight dtype and weight_scale dtype per stage config.
        expected = {
            "MXFP8_DEFAULT_CFG": ("MXFP8", torch.float8_e4m3fn, torch.uint8),
            "W4A16_NVFP4_CFG": ("W4A16_NVFP4", torch.uint8, torch.float8_e4m3fn),
        }
        for layer, cfg in enumerate(stage_cfgs):
            algo, weight_dtype, scale_dtype = expected[cfg]
            prefix = f"model.layers.{layer}.mlp.down_proj"
            for layers in (quantization["quantized_layers"], config["quantized_layers"]):
                assert layers[prefix]["quant_algo"] == algo
            assert state_dict[f"{prefix}.weight"].dtype == weight_dtype
            assert state_dict[f"{prefix}.weight_scale"].dtype == scale_dtype


@pytest.mark.parametrize(
    ("model", "stage_cfgs", "error"),
    [
        # The config writer's (last) stage is unquantized, so it can't describe stage 0's weights.
        ("llama", ("W4A16_NVFP4_CFG", None), (NotImplementedError, "holds no quantized layer")),
        # A mapped writer, so stage 0's MXFP8 gets its per-layer config: exported, not refused.
        ("llama", ("MXFP8_DEFAULT_CFG", "W4A16_NVFP4_CFG"), None),
        # Same mix with MXFP8 on the writer's stage: also exported, as mixed precision.
        ("llama", ("W4A16_NVFP4_CFG", "MXFP8_DEFAULT_CFG"), None),
        # Its per-layer config would promise a pre_quant_scale the export doesn't write.
        (
            "llama",
            ("INT4_BLOCKWISE_WEIGHT_ONLY_CFG", "W4A16_NVFP4_CFG"),
            (NotImplementedError, "int4_awq"),
        ),
        # _qkv_slicing can't split per-channel scales.
        (
            "llama",
            ("INT8_WEIGHT_ONLY_CFG", "W4A16_NVFP4_CFG"),
            (NotImplementedError, "int8_wo"),
        ),
        # Detected by layout, not only by label.
        (
            "llama",
            (_FP8_TUPLE_AXIS_QKV_CFG, "W4A16_NVFP4_CFG"),
            (NotImplementedError, "per-channel"),
        ),
        # Nor can it split 2-D block scales.
        (
            "llama",
            ("FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG", "W4A16_NVFP4_CFG"),
            (NotImplementedError, "fp8_pb_wo"),
        ),
        # Nor can GatedDeltaNet's in_proj split.
        (
            "qwen3_5",
            (("FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG", "self_attention.in_proj"), "W4A16_NVFP4_CFG"),
            (NotImplementedError, "fp8_pb_wo"),
        ),
        # Real blockwise FP8 has no usable per-layer config, even behind a mapped writer.
        ("llama", (_fp8_pb_real_fc2, "W4A16_NVFP4_CFG"), (NotImplementedError, "fp8_pb_real")),
        # MXINT8 resolves to an INT8 label, but has no per-channel scale to write.
        (
            "llama",
            (("MXINT8_DEFAULT_CFG", "linear_fc2"), "W4A16_NVFP4_CFG"),
            (NotImplementedError, "int8"),
        ),
        # Format detection itself fails on one stage only.
        (
            "llama",
            ("W4A16_NVFP4_CFG", "MXFP6_DEFAULT_CFG"),
            (RuntimeError, "Unsupported quantizer"),
        ),
    ],
)
def test_unified_export_megatron_pp2_quant_config_spans_stages(
    dist_workers_size_2, tmp_path, model, stage_cfgs, error
):
    """Every rank refuses what another stage can't export, rather than writing or hanging.

    And a representable mix across stages still exports.
    """
    if model == "qwen3_5":
        model_dir = create_tiny_qwen3_5_vl_dir(tmp_path)
    else:
        # INT4's 128-wide blocks and FP8's 128x128 tiles need every projection 128-aligned.
        model_dir = create_tiny_llama_dir(
            tmp_path,
            hidden_size=128,
            intermediate_size=128,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    dist_workers_size_2.run(
        partial(
            _test_export_pp2_quant_config_spans_stages,
            model_dir,
            tmp_path / "export",
            stage_cfgs,
            error,
        )
    )


def _quantizer(num_bits, block_sizes, scale_bits=None):
    if scale_bits is not None:
        block_sizes = {**block_sizes, "type": "dynamic", "scale_bits": scale_bits}
    return TensorQuantizer(QuantizerAttributeConfig(num_bits=num_bits, block_sizes=block_sizes))


_W4A16_NVFP4 = ((2, 1), {-1: 16}, (4, 3))
_INT4 = (4, {-1: 128})
_FP8_2D = ((4, 3), {-1: 128, -2: 128})


@pytest.mark.parametrize(
    ("experts", "mixed"),
    [((_W4A16_NVFP4, _W4A16_NVFP4), False), ((_W4A16_NVFP4, _INT4), True), ((None, _INT4), True)],
)
def test_export_format_scan_follows_packing(experts, mixed):
    """The preflight sees the weights as packing does.

    It resolves each grouped expert through its own weight and quantizer, compares the experts that
    packed rules stack, and skips a distillation teacher, a tied output layer, raw KDA conv1d and
    mHC mapping_proj weights, and Mamba's in_proj, which packing doesn't split.
    """

    def linear(quantizer_args):
        module = torch.nn.Linear(128, 128, bias=False)
        module.weight_quantizer = _quantizer(*quantizer_args)
        return module

    # TEGroupedLinear's layout: numbered expert weights and no ``weight``.
    grouped = torch.nn.Module()
    grouped.num_gemms = len(experts)
    for i, expert in enumerate(experts):
        grouped.register_parameter(f"weight{i}", torch.nn.Parameter(torch.randn(128, 128)))
    grouped.weight_quantizer = GroupedQuantizer(
        *(_quantizer(*e) if e else _quantizer(*_INT4) for e in experts)
    )
    if experts[0] is None:
        grouped.weight_quantizer[0].disable()

    # Packed local experts (Llama 4, GPT-OSS): a BF16 first expert stacked with a quantized one.
    local_experts = torch.nn.ModuleList()
    for fmt in (_W4A16_NVFP4, _W4A16_NVFP4):
        local_experts.append(
            torch.nn.ModuleDict({"linear_fc1": linear(_FP8_2D), "linear_fc2": linear(fmt)})
        )
    local_experts[0].linear_fc2.weight_quantizer.disable()

    exporter = _new_exporter()
    exporter.rules = {"kda": None, "use_packed_local_experts": True}
    exporter.model = torch.nn.Module()
    exporter.model.decoder = torch.nn.ModuleDict(
        {
            "experts": grouped,
            "self_attention": torch.nn.ModuleDict({"conv1d": linear(_INT4)}),
            "hyper_connection": torch.nn.ModuleDict({"mapping_proj": linear(_INT4)}),
            "mixer": torch.nn.ModuleDict({"in_proj": linear(_FP8_2D)}),
            "mlp": torch.nn.ModuleDict({"local_experts": local_experts}),
        }
    )
    exporter.model.output_layer = linear(((4, 3), {-1: 32}, (8, 0)))
    exporter.model.share_embeddings_and_output_weights = True
    # A distillation teacher is never written.
    exporter.model._teacher_model = linear(_INT4)

    formats, unpackable = exporter._local_quantization_formats()
    assert formats.count("w4a16_nvfp4") == sum(e == _W4A16_NVFP4 for e in experts) + 1
    assert formats.count("int4_awq") == sum(e == _INT4 for e in experts)
    assert "mxfp8" not in formats
    # The mixed group, if any, and the mixed local_experts.linear_fc2 stack.
    assert len(unpackable) == mixed + 1
    assert not hasattr(grouped, "weight")


class _Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_qkv = torch.nn.Linear(32, 24, bias=False)

    def forward(self, x):
        return self.linear_qkv(x)


@pytest.mark.parametrize(
    ("weight_cfg", "fmt", "packed_dtype"),
    [
        # Calibrated per-channel FP8: its scales can't be split by rows, so refused.
        ({"num_bits": (4, 3), "axis": (0,)}, "fp8", None),
        # Per-tensor, or one fixed scalar scale: accepted.
        ({"num_bits": (4, 3), "axis": ()}, "fp8", torch.float8_e4m3fn),
        ({"num_bits": (4, 3), "axis": (0,), "constant_amax": 2.0}, "fp8", torch.float8_e4m3fn),
        # Static NVFP4 with one-row blocks (1 or no size along rows) splits by rows: accepted.
        *(
            (
                {
                    "num_bits": (2, 1),
                    "block_sizes": {-1: 16, -2: rows, "type": "static", "scale_bits": (4, 3)},
                },
                "w4a16_nvfp4",
                torch.uint8,
            )
            for rows in (1, None)
        ),
    ],
)
def test_qkv_per_channel_scales_are_found_by_the_scale_layout(weight_cfg, fmt, packed_dtype):
    """Only QKV scale layouts _qkv_slicing can't split are refused, whatever the label says."""
    attention = _Attention()
    cfg = {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": weight_cfg},
        ],
        "algorithm": "max",
    }
    mtq.quantize(attention, cfg, lambda m: m(torch.randn(4, 32)))
    linear_qkv = attention.linear_qkv
    # Two query groups of (2 query + key + value) heads: 24 output rows.
    linear_qkv.config = SimpleNamespace(
        hidden_size=32, num_query_groups=2, num_attention_heads=4, kv_channels=3
    )
    exporter = _new_exporter()
    exporter.rules = {}
    exporter.model = torch.nn.Module()
    exporter.model.decoder = torch.nn.ModuleDict({"self_attention": attention})

    formats, unpackable = exporter._local_quantization_formats()
    assert formats == [fmt]
    assert bool(unpackable) == (packed_dtype is None)
    if packed_dtype is not None:  # and packing splits the accepted layouts
        exporter.dtype = torch.bfloat16
        exporter._state_dict = {}
        exporter.exclude_modules = []
        exporter.layer_config_dict = {}
        exporter._qkv_slicing(linear_qkv, "model.layers.0.self_attn.")
        for proj in ("q_proj", "k_proj", "v_proj"):
            weight = exporter._state_dict[f"model.layers.0.self_attn.{proj}.weight"]
            assert weight.dtype == packed_dtype


def test_qkv_slicing_records_hf_excludes_for_unquantized_fused_qkv():
    """Unquantized fused MCore linear_qkv should become HF q/k/v excludes."""
    exporter = _new_exporter()
    exporter.dtype = torch.bfloat16
    exporter.exclude_modules = ["backbone.layers.0.mixer"]
    exporter.layer_config_dict = {}
    exporter._state_dict = {}

    hidden_size = 8
    head_size = 4
    num_attention_heads = 2
    num_query_groups = 1
    qkv_dim = num_attention_heads + 2 * num_query_groups
    weight = torch.arange(qkv_dim * head_size * hidden_size, dtype=torch.bfloat16).reshape(
        qkv_dim * head_size, hidden_size
    )

    module = torch.nn.Module()
    module.config = type(
        "Config",
        (),
        {
            "hidden_size": hidden_size,
            "num_query_groups": num_query_groups,
            "num_attention_heads": num_attention_heads,
            "kv_channels": head_size,
        },
    )()
    exporter._get_quantized_state = lambda *args, **kwargs: ({"weight": weight}, None, 0)

    exporter._qkv_slicing(module, "backbone.layers.0.mixer.")

    assert "backbone.layers.0.mixer" not in exporter.exclude_modules
    assert "backbone.layers.0.mixer.q_proj" in exporter.exclude_modules
    assert "backbone.layers.0.mixer.k_proj" in exporter.exclude_modules
    assert "backbone.layers.0.mixer.v_proj" in exporter.exclude_modules


def _make_exporter_for_mtp(model_dir: Path, arch: str | None = None) -> GPTModelExporter:
    """Create a minimal GPTModelExporter instance for testing _get_mtp_state_dict."""
    exporter = _new_exporter()
    exporter._hf_pretrained_model_name = str(model_dir)
    exporter._state_dict = {}  # MTP keys are absent — they should be picked up
    exporter.exclude_modules = []
    exporter.rules = {}  # a Qwen-style ``mtp.*`` checkpoint, not MTP stored as decoder layers
    exporter.all_mcore_mappings = all_mcore_hf_export_mapping[arch] if arch else {}
    return exporter


@pytest.mark.parametrize(
    ("arch", "mtp_prefix"),
    [
        ("NemotronHForCausalLM", "mtp."),
        ("NemotronH_Omni_Reasoning_V3", "language_model.mtp."),
    ],
)
def test_mtp_state_dict_prefix_follows_mapping(tmp_path, arch, mtp_prefix):
    """Without a live MTP, the source MTP is copied from the root the arch's mapping uses."""
    model_dir = tmp_path / "fake_hf_model"
    model_dir.mkdir()
    tensors = {
        "language_model.backbone.embeddings.weight": torch.zeros(64, 32),
        f"{mtp_prefix}layers.0.enorm.weight": torch.ones(32),
    }
    save_file(tensors, str(model_dir / "model.safetensors"))

    exporter = _make_exporter_for_mtp(model_dir, arch)
    mtp_state_dict = exporter._get_mtp_state_dict()

    assert list(mtp_state_dict) == [f"{mtp_prefix}layers.0.enorm.weight"]
    assert exporter.exclude_modules == [mtp_prefix.removesuffix(".") + "*"]


def test_mtp_state_dict_single_safetensors(tmp_path):
    """MTP weights are collected from a model with a single model.safetensors file."""
    model_dir = tmp_path / "fake_hf_model"
    model_dir.mkdir()

    tensors = {
        "model.embed_tokens.weight": torch.zeros(64, 32),
        "mtp.0.enorm.weight": torch.ones(32),
        "mtp.0.hnorm.weight": torch.full((32,), 2.0),
    }
    save_file(tensors, str(model_dir / "model.safetensors"))

    exporter = _make_exporter_for_mtp(model_dir)
    # Non-writer ranks skip the copy.
    assert exporter._get_mtp_state_dict(copy_from_pretrained=False) == {}
    assert exporter.exclude_modules == []
    mtp_state_dict = exporter._get_mtp_state_dict()

    assert "mtp.0.enorm.weight" in mtp_state_dict
    assert "mtp.0.hnorm.weight" in mtp_state_dict
    assert "model.embed_tokens.weight" not in mtp_state_dict, "non-MTP key should not be included"
    assert torch.allclose(mtp_state_dict["mtp.0.enorm.weight"], torch.ones(32))
    assert torch.allclose(mtp_state_dict["mtp.0.hnorm.weight"], torch.full((32,), 2.0))
    assert "mtp*" in exporter.exclude_modules


def test_mtp_state_dict_no_mtp_keys(tmp_path):
    """_get_mtp_state_dict returns empty dict and leaves exclude_modules unchanged when no MTP keys."""
    model_dir = tmp_path / "fake_hf_model"
    model_dir.mkdir()

    tensors = {"model.embed_tokens.weight": torch.zeros(64, 32)}
    save_file(tensors, str(model_dir / "model.safetensors"))

    exporter = _make_exporter_for_mtp(model_dir)
    mtp_state_dict = exporter._get_mtp_state_dict()

    assert mtp_state_dict == {}
    assert exporter.exclude_modules == []


def test_mtp_state_dict_index_file(tmp_path):
    """MTP weights are collected from a sharded checkpoint (index file path)."""
    model_dir = tmp_path / "fake_hf_model"
    model_dir.mkdir()

    shard1 = {
        "model.embed_tokens.weight": torch.zeros(64, 32),
        "mtp.0.enorm.weight": torch.ones(32),
    }
    shard2 = {"mtp.0.hnorm.weight": torch.full((32,), 3.0)}
    save_file(shard1, str(model_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(model_dir / "model-00002-of-00002.safetensors"))

    index = {
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "mtp.0.enorm.weight": "model-00001-of-00002.safetensors",
            "mtp.0.hnorm.weight": "model-00002-of-00002.safetensors",
        }
    }
    with open(model_dir / "model.safetensors.index.json", "w") as f:
        json.dump(index, f)

    exporter = _make_exporter_for_mtp(model_dir)
    mtp_state_dict = exporter._get_mtp_state_dict()

    assert "mtp.0.enorm.weight" in mtp_state_dict
    assert "mtp.0.hnorm.weight" in mtp_state_dict
    assert torch.allclose(mtp_state_dict["mtp.0.hnorm.weight"], torch.full((32,), 3.0))
    assert "mtp*" in exporter.exclude_modules


def _test_deepseek_v4_native_packed_export(config_dir, reference_dir, export_dir, rank, size):
    # Build the real HybridModel offline; no source weights or sparse-attention forward are needed.
    config = transformers.AutoConfig.from_pretrained(config_dir, local_files_only=True)
    bridge = AutoBridge.from_hf_config(config)
    provider = bridge.to_megatron_provider(load_weights=False)
    provider.tensor_model_parallel_size = 1
    provider.pipeline_model_parallel_size = 1
    provider.context_parallel_size = 1
    provider.expert_model_parallel_size = size
    provider.expert_tensor_parallel_size = 1
    provider.bf16 = True
    provider.params_dtype = torch.bfloat16
    provider.pipeline_dtype = torch.bfloat16
    provider.seq_length = 512
    # Export needs the actual modules, but not optional HybridEP or fused attention kernels.
    provider.moe_token_dispatcher_type = "alltoall"
    provider.moe_shared_expert_overlap = False
    provider.moe_permute_fusion = False
    provider.dsa_kernel_backend = "none"
    provider.use_fused_mhc = False
    provider.apply_rope_fusion = False
    set_moe_expert_layout(provider, moe_grouped_gemm=False)
    provider.finalize()
    provider.initialize_model_parallel(seed=1234)
    models = provider.provide_distributed_model(wrap_with_ddp=False)
    model = unwrap_model(models[0])
    assert isinstance(model, HybridModel)
    assert len(model.decoder.layers) == 4
    assert model.mtp is not None

    # Non-BF16-representable values catch accidental downcasts in the native writer.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "hyper_connection" in name and parameter.dtype == torch.float32:
                parameter.fill_(0.123456789)
    # Stock Bridge has no sequential MTP mapping; omit only MTP from the reference save.
    mtp = model.mtp
    with (
        patch.object(model, "mtp", None),
        patch.object(model.config, "mtp_num_layers", 0),
        patch.object(config, "num_nextn_predict_layers", 0),
    ):
        bridge.save_hf_pretrained(models, reference_dir, show_progress=False)
    assert model.mtp is mtp
    mtq.quantize(
        model,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*.mlp.experts.local_experts.*.weight_quantizer",
                    "cfg": {"num_bits": "iq2_xxs", "block_sizes": {-1: 256}, "backend": "ggml"},
                    "enable": True,
                },
                {"quantizer_name": "*mtp*", "enable": False},
            ],
            "algorithm": "max",
        },
    )
    export_mcore_gpt_to_hf(
        model,
        str(reference_dir),
        dtype=torch.bfloat16,
        export_dir=str(export_dir),
        export_mtp=False,
    )
    assert (export_dir / "model.safetensors.index.json").is_file()
    assert_safetensors_index_consistent(export_dir)
    reference = load_safetensors_dir(reference_dir)
    exported = load_safetensors_dir(export_dir)
    assert not any(name.startswith("mtp.") for name in reference)
    assert not any(name.startswith("mtp.") for name in exported)
    assert exported.keys() == reference.keys()
    expert_keys = {
        f"layers.{layer}.ffn.experts.{expert}.w{projection}.weight"
        for layer in range(2)
        for expert in range(2)
        for projection in (1, 2, 3)
    }
    for name, tensor in exported.items():
        if name in expert_keys:
            expected, _ = ggml.GGML_FORMAT_REGISTRY["iq2_xxs"].plain_quantize(
                reference[name].cuda()
            )
            assert tensor.dtype == torch.uint8
            assert tensor.shape == (256, 1, 66)
            torch.testing.assert_close(tensor, expected.cpu(), rtol=0, atol=0)
        else:
            assert tensor.dtype == reference[name].dtype
            torch.testing.assert_close(tensor, reference[name], rtol=0, atol=0)
    assert exported["layers.0.ffn.gate.tid2eid"].dtype == torch.int32
    assert exported["layers.0.hc_attn_fn"].dtype == torch.float32
    assert exported["layers.1.attn.indexer.compressor.ape"].dtype == torch.float32
    config = json.loads((export_dir / "config.json").read_text())
    assert config["num_hidden_layers"] == 2
    assert config["num_nextn_predict_layers"] == 0
    quantization = config["quantization_config"]
    assert quantization["quant_algo"] == "MIXED_PRECISION"
    descriptor = {
        "quant_algo": "IQ2_XXS",
        "group_size": 256,
        "effective_bits": 2.0625,
        "block_payload_bytes": 66,
        "packing": "ggml",
    }
    assert quantization["quantized_layers"] == {
        name.removesuffix(".weight"): descriptor for name in expert_keys
    }


@pytest.mark.timeout(300)
def test_deepseek_v4_native_packed_export(dist_workers_size_1, tmp_path):
    """A Bridge-built DSV4 exports exact packed experts and preserves every other main-model tensor."""
    config_dir = create_tiny_deepseek_v4_config_dir(
        tmp_path,
        hidden_size=256,
        moe_intermediate_size=256,
        n_routed_experts=2,
        num_attention_heads=4,
        head_dim=64,
        qk_rope_head_dim=32,
        q_lora_rank=128,
        o_groups=2,
        o_lora_rank=128,
        index_n_heads=4,
        index_head_dim=64,
        index_topk=16,
        vocab_size=1280,
        max_position_embeddings=512,
        num_nextn_predict_layers=1,
        rope_scaling={
            "type": "yarn",
            "factor": 16,
            "original_max_position_embeddings": 32,
            "beta_fast": 32,
            "beta_slow": 1,
        },
    )
    reference_dir, export_dir = tmp_path / "bridge_reference", tmp_path / "packed"
    dist_workers_size_1.run(
        partial(_test_deepseek_v4_native_packed_export, config_dir, reference_dir, export_dir)
    )


def _test_glm5_next_export(source, export_dir, rank, size):
    # Models in a reused worker pick their attention backend through process-wide variables,
    # so start without them and don't leak this model's choice to later tests.
    with patch.dict(os.environ):
        for name in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
            os.environ.pop(name, None)
        _, _, _, unwrapped, _ = load_mbridge_model_from_hf(
            hf_model_name_or_path=str(source),
            provider_overrides={
                "expert_model_parallel_size": size,
                "pipeline_dtype": torch.bfloat16,
            },
            moe_grouped_gemm=use_moe_grouped_gemm(str(source)),
        )
        language_model, _ = get_language_model(unwrapped)
        config = load_recipe(
            "models/zai-org/GLM-5.3-Flash-BF16/ptq/nvfp4_experts_dense_mlp-kv_fp8_cast"
        ).quantize.model_dump()
        input_ids = torch.randint(0, language_model.vocab_size, (2, 16), device="cuda")
        mtq.quantize(unwrapped, config, lambda m: megatron_prefill(language_model, input_ids))
        export_mcore_gpt_to_hf(
            unwrapped, str(source), dtype=torch.bfloat16, export_dir=str(export_dir)
        )

        # A quantized split e_proj / h_proj can't be folded into a BF16 eh_proj, even input-only.
        language_model.mtp.layers[0].e_proj.input_quantizer.enable()
        refused_dir = export_dir.with_name("refused")
        with pytest.raises(NotImplementedError, match="quantized MTP e_proj / h_proj"):
            export_mcore_gpt_to_hf(
                unwrapped, str(source), dtype=torch.bfloat16, export_dir=str(refused_dir)
            )
        assert not list(refused_dir.glob("*.safetensors"))


def test_glm5_next_export_matches_source(dist_workers, tmp_path):
    """GLM-5.3-Flash (mHC, KDA, KPool DSA indexer, MTP, VLM) exports to its source's names and values."""
    pytest.importorskip("transformers.models.glm5_next", reason="needs transformers>=5.16.1")
    source = create_tiny_glm5_next_dir(tmp_path, with_tokenizer=True)
    dist_workers.run(partial(_test_glm5_next_export, source, tmp_path / "export"))
    assert_exported_checkpoint_matches(tmp_path / "export", source)
    exported = load_safetensors_dir(tmp_path / "export")

    # NVFP4 on the dense MLP (HF layer 0) and routed experts; shared experts and MTP stay BF16.
    quantized = {
        re.sub(r"\.experts\.\d+\.", ".experts.N.", name.removesuffix(".weight_scale"))
        for name in exported
        if name.endswith(".weight_scale")
    }
    assert quantized == {
        f"model.language_model.layers.{mlp}{proj}"
        for mlp in ("0.mlp.", "1.mlp.experts.N.")
        for proj in ("gate_proj", "up_proj", "down_proj")
    }
    # The quantization config must exclude every BF16 linear of the MTP layer, eh_proj included.
    # Like vLLM, an entry also covers the modules under it (a fused MLP's gate_proj / up_proj).
    ignore = json.loads((tmp_path / "export" / "config.json").read_text())["quantization_config"]
    ignore = ignore["ignore"]
    mtp_linears = {
        name.removesuffix(".weight")
        for name, tensor in exported.items()
        if name.startswith("model.language_model.layers.2.")
        and name.endswith(".weight")
        and tensor.dim() == 2
    }
    assert "model.language_model.layers.2.eh_proj" in mtp_linears
    assert {
        n
        for n in mtp_linears
        if not any(n.startswith(p + ".") or fnmatch.fnmatch(n, p) for p in ignore)
    } == set()


def test_mtp_state_dict_copies_decoder_mtp_layers(tmp_path):
    """GLM-5 keeps MTP as an extra decoder layer; copy it dequantized when Megatron did not build it."""
    model_dir = tmp_path / "fake_glm5"
    model_dir.mkdir()
    fp8 = torch.full((128, 128), 2.0).to(torch.float8_e4m3fn)
    save_file(
        {
            "model.layers.1.input_layernorm.weight": torch.ones(8),  # pruned decoder layer
            "model.layers.2.enorm.weight": torch.full((8,), 3.0),  # MTP layer of the source
            "model.layers.2.eh_proj.weight": fp8,
            "model.layers.2.eh_proj.weight_scale_inv": torch.full((1, 1), 0.5),
        },
        str(model_dir / "model.safetensors"),
    )
    exporter = _make_exporter_for_mtp(model_dir)
    exporter.rules = {"mtp_in_decoder_layers": True}
    exporter.all_mcore_mappings = all_mcore_hf_export_mapping["GlmMoeDsaForCausalLM"]
    # Depth-pruned from 2 to 1 decoder layers: the source MTP (layer 2) lands at layer 1.
    exporter._src_num_hidden_layers = 2
    exporter._hf_text_config = SimpleNamespace(num_hidden_layers=1, num_nextn_predict_layers=1)

    # Non-writer ranks skip the copy.
    assert exporter._get_mtp_state_dict(copy_from_pretrained=False) == {}
    mtp_state_dict = exporter._get_mtp_state_dict()

    assert sorted(mtp_state_dict) == [
        "model.layers.1.eh_proj.weight",
        "model.layers.1.enorm.weight",
    ]
    assert mtp_state_dict["model.layers.1.eh_proj.weight"].dtype == torch.bfloat16
    torch.testing.assert_close(
        mtp_state_dict["model.layers.1.eh_proj.weight"].float(), torch.ones(128, 128)
    )
    assert exporter.exclude_modules == ["model.layers.1.*"]


def test_mtp_state_dict_copies_decoder_mtp_layers_from_hub(tmp_path, monkeypatch):
    """A Hub-ID source downloads only the shards holding the MTP layer, then copies it."""
    hub = tmp_path / "hub"
    hub.mkdir()
    shards = {
        "model.layers.0.input_layernorm.weight": "model-00001-of-00002.safetensors",
        "model.layers.1.enorm.weight": "model-00002-of-00002.safetensors",
    }
    save_file(
        {"model.layers.0.input_layernorm.weight": torch.ones(8)},
        str(hub / shards["model.layers.0.input_layernorm.weight"]),
    )
    save_file(
        {"model.layers.1.enorm.weight": torch.full((8,), 3.0)},
        str(hub / shards["model.layers.1.enorm.weight"]),
    )
    (hub / "model.safetensors.index.json").write_text(json.dumps({"weight_map": shards}))
    requested = {}

    def fake_snapshot_download(repo_id, allow_patterns):
        requested[repo_id] = allow_patterns
        return str(hub)

    monkeypatch.setattr(uem, "hf_hub_download", lambda repo_id, filename: str(hub / filename))
    monkeypatch.setattr(uem, "snapshot_download", fake_snapshot_download)
    exporter = _make_exporter_for_mtp(Path("zai-org/GLM-5.2"))
    exporter.rules = {"mtp_in_decoder_layers": True}
    exporter.all_mcore_mappings = all_mcore_hf_export_mapping["GlmMoeDsaForCausalLM"]
    exporter._src_num_hidden_layers = 1
    exporter._hf_text_config = SimpleNamespace(num_hidden_layers=1, num_nextn_predict_layers=1)

    mtp_state_dict = exporter._get_mtp_state_dict()

    assert requested == {
        "zai-org/GLM-5.2": ["model.safetensors.index.json", "model-00002-of-00002.safetensors"]
    }
    assert list(mtp_state_dict) == ["model.layers.1.enorm.weight"]
    assert exporter.exclude_modules == ["model.layers.1.*"]


class _FakeTEGroupedMLP:
    """Minimal TEGroupedMLP stand-in exposing num_gemms, weight{i}, and state_dict()."""

    def __init__(self, num_gemms: int, hidden: int = 8, ffn: int = 16, local_expert_indices=None):
        self.num_gemms = num_gemms
        self._weights = {
            f"weight{i}": torch.randn(ffn, hidden, dtype=torch.bfloat16) for i in range(num_gemms)
        }
        for k, v in self._weights.items():
            setattr(self, k, v)
        if local_expert_indices is not None:
            self.local_expert_indices = local_expert_indices

    def state_dict(self):
        return dict(self._weights)


def test_verify_exported_keys_cannot_see_a_dropped_sibling_under_an_expanded_container(tmp_path):
    """Documented limit: the check is prefix-level, so a sibling dropped under a container that
    was already expanded is invisible here. assert_per_expert_experts_complete covers that.
    """
    source, export = tmp_path / "src", tmp_path / "exp"
    _write_index(
        source, ["model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.mlp.experts.down_proj"]
    )
    _write_index(
        export,
        [
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            "model.layers.0.mlp.experts.0.up_proj.weight",
        ],
    )  # down_proj dropped

    _make_exporter_for_key_check(num_layers=1)._verify_exported_keys(str(export), str(source))


def _make_exporter_for_grouped_mlp() -> GPTModelExporter:
    exporter = _new_exporter()
    exporter.dtype = torch.bfloat16
    exporter._state_dict = {}
    exporter._get_quantized_state = lambda *a, **k: ({}, None, 0)
    exporter._get_weight_scales = lambda *a, **k: (None, None)
    exporter._record_layer_quant_config = lambda *a, **k: None
    exporter.exclude_modules = []
    return exporter


def test_grouped_mlp_slicing_maps_local_to_global_expert_ids():
    """EP>1 fix: without global remapping, every EP rank would write experts.0..N-1 and
    collide on the writer's state_dict.
    """
    exporter = _make_exporter_for_grouped_mlp()
    # Simulate EP rank 2 of an EP=4 job: this rank owns global experts 4 and 5.
    module = _FakeTEGroupedMLP(num_gemms=2, local_expert_indices=[4, 5])

    exporter._grouped_mlp_slicing(module, "experts.{}.gate_up_proj")

    assert "experts.4.gate_up_proj.weight" in exporter._state_dict
    assert "experts.5.gate_up_proj.weight" in exporter._state_dict
    # Local indices 0/1 must NOT leak into the exported state_dict.
    assert "experts.0.gate_up_proj.weight" not in exporter._state_dict
    assert "experts.1.gate_up_proj.weight" not in exporter._state_dict


def test_grouped_mlp_slicing_normalizes_tensor_local_expert_indices():
    """local_expert_indices may arrive as a torch.Tensor (Megatron path). It must be
    normalized to list[int] -- a naive `bool(tensor)` on a multi-element tensor raises.
    """
    exporter = _make_exporter_for_grouped_mlp()
    module = _FakeTEGroupedMLP(
        num_gemms=2, local_expert_indices=torch.tensor([6, 7], dtype=torch.long)
    )

    exporter._grouped_mlp_slicing(module, "experts.{}.gate_up_proj")

    assert "experts.6.gate_up_proj.weight" in exporter._state_dict
    assert "experts.7.gate_up_proj.weight" in exporter._state_dict


def test_grouped_mlp_slicing_splits_gate_up_per_expert():
    """Quantized Qwen3.5 export writes gate_proj / up_proj / down_proj per expert."""
    exporter = _make_exporter_for_grouped_mlp()
    module = _FakeTEGroupedMLP(num_gemms=2, hidden=8, ffn=16, local_expert_indices=[0, 1])

    exporter._grouped_mlp_slicing(
        module, "experts.{}", gate_proj_name="gate_proj", up_proj_name="up_proj"
    )

    for expert in (0, 1):
        gate = exporter._state_dict[f"experts.{expert}.gate_proj.weight"]
        up = exporter._state_dict[f"experts.{expert}.up_proj.weight"]
        assert gate.shape == (8, 8) and up.shape == (8, 8)
        torch.testing.assert_close(gate, module.state_dict()[f"weight{expert}"][:8])
        torch.testing.assert_close(up, module.state_dict()[f"weight{expert}"][8:])


def test_grouped_mlp_slicing_splits_per_block_scale_and_replicates_scale_2():
    """A per-block weight_scale is sliced with the weight; the scalar weight_scale_2 is shared."""
    exporter = _make_exporter_for_grouped_mlp()
    module = _FakeTEGroupedMLP(num_gemms=1, hidden=8, ffn=16, local_expert_indices=[0])
    weight_scale = torch.arange(16, dtype=torch.float32).reshape(16, 1)
    weight_scale_2 = torch.tensor(0.5)
    exporter._get_weight_scales = lambda *a, **k: (weight_scale, weight_scale_2)
    exporter._get_quantized_state = lambda *a, **k: ({"weight": None}, "NVFP4", 16)
    recorded: list[str] = []
    exporter._record_layer_quant_config = lambda prefix, *a, **k: recorded.append(prefix)

    with patch(
        "modelopt.torch.export.unified_export_megatron.to_quantized_weight",
        side_effect=lambda w, *a, **k: w,
    ):
        exporter._grouped_mlp_slicing(
            module, "experts.{}", gate_proj_name="gate_proj", up_proj_name="up_proj"
        )

    torch.testing.assert_close(
        exporter._state_dict["experts.0.gate_proj.weight_scale"], weight_scale[:8]
    )
    torch.testing.assert_close(
        exporter._state_dict["experts.0.up_proj.weight_scale"], weight_scale[8:]
    )
    for proj in ("gate_proj", "up_proj"):
        torch.testing.assert_close(
            exporter._state_dict[f"experts.0.{proj}.weight_scale_2"], weight_scale_2
        )
    assert set(recorded) == {"experts.0.gate_proj.", "experts.0.up_proj."}


def test_grouped_mlp_slicing_scalar_scale_is_shared_by_both_shards():
    """A 0-dim scale has no output dim to slice, so both projections reuse it."""
    exporter = _make_exporter_for_grouped_mlp()
    module = _FakeTEGroupedMLP(num_gemms=1, hidden=8, ffn=16, local_expert_indices=[0])
    scale = torch.tensor(0.25)
    exporter._get_weight_scales = lambda *a, **k: (scale, None)
    exporter._get_quantized_state = lambda *a, **k: ({"weight": None}, "FP8", 0)

    with patch(
        "modelopt.torch.export.unified_export_megatron.to_quantized_weight",
        side_effect=lambda w, *a, **k: w,
    ):
        exporter._grouped_mlp_slicing(
            module, "experts.{}", gate_proj_name="gate_proj", up_proj_name="up_proj"
        )

    for proj in ("gate_proj", "up_proj"):
        torch.testing.assert_close(exporter._state_dict[f"experts.0.{proj}.weight_scale"], scale)


@pytest.mark.parametrize("preserve_dtype", [False, True])
def test_grouped_mlp_slicing_records_unquantized_experts_as_excluded(preserve_dtype):
    """exclude_modules is an explicit list: unquantized experts must be named in it, or a
    mixed-precision checkpoint leaves the runtime no signal for them.
    """
    exporter = _make_exporter_for_grouped_mlp()  # stub yields qformat None
    exporter.rules = {"preserve_parameter_dtype": preserve_dtype}
    exporter._get_quantization_format = lambda module: None
    exporter._get_quantized_state = GPTModelExporter._get_quantized_state.__get__(exporter)
    module = _FakeTEGroupedMLP(num_gemms=2, local_expert_indices=[0, 1])
    for name, weight in module._weights.items():
        module._weights[name] = weight.float() + 0.000123
        setattr(module, name, module._weights[name])

    exporter._grouped_mlp_slicing(
        module, "experts.{}", gate_proj_name="gate_proj", up_proj_name="up_proj"
    )

    assert set(exporter.exclude_modules) == {
        "experts.0.gate_proj",
        "experts.0.up_proj",
        "experts.1.gate_proj",
        "experts.1.up_proj",
    }
    for expert in range(2):
        weight = module._weights[f"weight{expert}"]
        if not preserve_dtype:
            weight = weight.to(exporter.dtype)
        for projection, reference in zip(("gate_proj", "up_proj"), weight.chunk(2)):
            actual = exporter._state_dict[f"experts.{expert}.{projection}.weight"]
            assert actual.dtype == reference.dtype
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_grouped_mlp_slicing_collects_all_missing_expert_weights():
    """New collect-then-raise behavior: the error message must name every missing
    weight{i}, not just the first one hit.
    """
    exporter = _make_exporter_for_grouped_mlp()
    module = _FakeTEGroupedMLP(num_gemms=3)
    # Drop weight0 AND weight2; only weight1 remains.
    module.state_dict = lambda: {"weight1": module.weight1}

    with pytest.raises(ValueError) as exc_info:
        exporter._grouped_mlp_slicing(module, "experts.{}.gate_up_proj")

    msg = str(exc_info.value)
    assert "weight0" in msg and "weight2" in msg, (
        f"error should list all missing weights, got: {msg}"
    )


def test_is_sidecar_writer_rank_pins_to_dp0_ep0(monkeypatch):
    """DP>1 fix predicate: only the DP0/EP0 rank among is_last_stage_main_rank writes
    sidecar files. Guards the predicate used at three sites in save_pretrained.
    """
    # is_last_stage_main_rank=False is never a writer, regardless of DP/EP.
    monkeypatch.setattr(uem, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(uem, "get_expert_model_parallel_rank", lambda: 0)
    assert GPTModelExporter._is_sidecar_writer_rank(False) is False

    # DP0/EP0 is the writer.
    assert GPTModelExporter._is_sidecar_writer_rank(True) is True

    # DP rank != 0 loses the writer role even if is_last_stage_main_rank.
    monkeypatch.setattr(uem, "get_data_parallel_rank", lambda: 1)
    monkeypatch.setattr(uem, "get_expert_model_parallel_rank", lambda: 0)
    assert GPTModelExporter._is_sidecar_writer_rank(True) is False

    # EP rank != 0 loses the writer role.
    monkeypatch.setattr(uem, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(uem, "get_expert_model_parallel_rank", lambda: 1)
    assert GPTModelExporter._is_sidecar_writer_rank(True) is False


def _make_exporter_for_key_check(
    num_layers: int, src_num_layers: int | None = None, num_mtp: int = 0
) -> GPTModelExporter:
    """``num_layers`` is the exported HF decoder depth; ``num_mtp`` MTP layers follow it."""
    exporter = _new_exporter()
    exporter._hf_text_config = SimpleNamespace(
        num_hidden_layers=num_layers, num_nextn_predict_layers=num_mtp
    )
    exporter._src_num_hidden_layers = num_layers if src_num_layers is None else src_num_layers
    exporter.rules = {"mtp_in_decoder_layers": num_mtp > 0}
    return exporter


@pytest.mark.parametrize(("export_mtp", "raises"), [(True, False), (False, True)])
def test_verify_exported_keys_depth_pruned_with_decoder_mtp(tmp_path, export_mtp, raises):
    """Pruned 3 -> 2 layers: source layer 2 is not required, and its MTP (layer 3) must land at 2."""
    source, export = tmp_path / "src", tmp_path / "exp"
    _write_index(
        source,
        [f"model.layers.{i}.input_layernorm.weight" for i in range(3)]
        + ["model.layers.3.eh_proj.weight"],
    )
    exported = [f"model.layers.{i}.input_layernorm.weight" for i in range(2)]
    _write_index(export, exported + (["model.layers.2.eh_proj.weight"] if export_mtp else []))
    exporter = _make_exporter_for_key_check(num_layers=2, src_num_layers=3, num_mtp=1)

    if raises:
        with pytest.raises(RuntimeError, match=r"model\.layers\.2\.eh_proj\.weight"):
            exporter._verify_exported_keys(str(export), str(source))
    else:
        exporter._verify_exported_keys(str(export), str(source))


def _write_index(dir_path: Path, keys) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(keys, "model-00001.safetensors")})
    )


@pytest.mark.parametrize(
    ("exported", "raises"),
    [
        # Packed source expanded into per-expert entries: not a drop.
        (["model.layers.0.mlp.experts.0.gate_proj.weight"], False),
        # Module genuinely absent: nothing lives under its prefix.
        (["model.layers.0.self_attn.q_proj.weight"], True),
    ],
)
def test_verify_exported_keys_accepts_expansion_but_still_catches_drops(tmp_path, exported, raises):
    """The self-check must tolerate one source module expanding into several exported ones."""
    source, export = tmp_path / "src", tmp_path / "exp"
    _write_index(source, ["model.layers.0.mlp.experts.gate_up_proj"])
    _write_index(export, exported)
    exporter = _make_exporter_for_key_check(num_layers=1)

    if raises:
        with pytest.raises(RuntimeError, match="Export dropped"):
            exporter._verify_exported_keys(str(export), str(source))
    else:
        exporter._verify_exported_keys(str(export), str(source))
