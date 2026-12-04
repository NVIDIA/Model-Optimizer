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

"""CPU tests for the Megatron exporter's mapping API and cross-rank preflight."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

import modelopt.torch.export.unified_export_megatron as uem
from modelopt.torch.export.plugins.mcore_custom import NameRemapping
from modelopt.torch.export.unified_export_megatron import GPTModelExporter
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import TensorQuantizer


def _constructor_fixture(monkeypatch, architecture):
    class FakeGPT(torch.nn.Module):
        pass

    class FakeHybrid(torch.nn.Module):
        pass

    class FakeLlava(torch.nn.Module):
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


@pytest.mark.parametrize("architecture", ["LlamaForCausalLM", "DeepseekV3ForCausalLM"])
def test_constructor_excludes_mtp_for_existing_architectures(monkeypatch, architecture):
    model, config = _constructor_fixture(monkeypatch, architecture)
    exporter = GPTModelExporter(model, "unused-source", export_mtp=False)
    assert exporter._get_mtp_state_dict() == {}
    assert config.num_nextn_predict_layers == 0
    assert config.num_hidden_layers == model.config.num_layers
    assert config.hidden_size == model.config.hidden_size
    assert config.rms_norm_eps == 1e-6


def test_custom_mapping_exports_precise_weights_and_checks_its_source_inventory(
    monkeypatch, tmp_path
):
    architecture = "MappingDrivenForCausalLM"
    model, config = _constructor_fixture(monkeypatch, architecture)
    layer = torch.nn.Module()
    layer.projection = torch.nn.Linear(2, 2, bias=False, dtype=torch.float32)
    with torch.no_grad():
        layer.projection.weight.copy_(torch.tensor([[0.123456789, 2.0], [3.0, -0.234567891]]))
    original = layer.projection.weight.detach().clone()
    source = tmp_path / "source"
    source.mkdir()
    save_file(
        {"layers.0.projection.weight": original, "mtp.0.weight": torch.ones(1)},
        source / "model.safetensors",
    )

    def prepare_config(exporter):
        exporter._hf_text_config.num_hidden_layers = exporter.model.config.num_layers // 2

    def export_decoder_layer(exporter, decoder_layer, layer_id):
        exporter.rules["projection"](decoder_layer.projection, layer_id)

    def required_source_keys(source_keys, exported_keys, config, export_mtp):
        return {key for key in source_keys if export_mtp or not key.startswith("mtp.")}

    monkeypatch.setitem(
        uem.all_mcore_hf_export_mapping,
        architecture,
        {
            "prepare_config": prepare_config,
            "export_decoder_layer": export_decoder_layer,
            "required_source_keys": required_source_keys,
            "preserve_parameter_dtype": True,
            "projection": NameRemapping("layers.{}.projection."),
        },
    )
    exporter = GPTModelExporter(model, source, dtype=torch.bfloat16, export_mtp=False)
    assert config.num_hidden_layers == 2
    assert config.hidden_size == 8
    assert config.num_nextn_predict_layers == 0
    exporter._get_decoder_layer_state_dict(layer, 0)
    assert set(exporter._state_dict) == {"layers.0.projection.weight"}
    exported = exporter._state_dict["layers.0.projection.weight"]
    assert exported.dtype == torch.float32
    assert torch.equal(exported, original)
    assert torch.equal(layer.projection.weight, original)

    output = tmp_path / "output"
    output.mkdir()
    save_file(exporter._state_dict, output / "model.safetensors")
    exporter._verify_exported_keys(output, source)
    save_file({"unexpected.weight": original}, output / "model.safetensors")
    with pytest.raises(RuntimeError):
        exporter._verify_exported_keys(output, source)


def _staged_exporter(monkeypatch, source):
    model, config = _constructor_fixture(monkeypatch, "LlamaForCausalLM")
    model.config.num_layers = 1
    model.decoder = torch.nn.Module()
    exporter = GPTModelExporter(model, str(source), export_mtp=False)
    exporter._hf_config = uem.transformers.PretrainedConfig(**vars(config))
    exporter._hf_text_config = exporter._hf_config
    exporter.rules = {
        "require_empty_output": True,
        "required_source_keys": lambda source, exported, config, export_mtp: source,
    }
    exporter._layer_state_dicts = {1: {"layers.0.weight": torch.arange(4)}}
    for name in (
        "get_pipeline_model_parallel_rank",
        "get_tensor_model_parallel_rank",
        "get_expert_tensor_parallel_rank",
        "get_expert_data_parallel_rank",
        "get_data_parallel_rank",
        "get_expert_model_parallel_rank",
    ):
        monkeypatch.setattr(uem, name, lambda: 0, raising=False)
    monkeypatch.setattr(uem, "get_pipeline_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    return exporter


@pytest.mark.parametrize("missing_key", [False, True])
@pytest.mark.parametrize("existing_empty_directory", [False, True])
def test_required_inventory_is_validated_before_publication(
    monkeypatch, tmp_path, missing_key, existing_empty_directory
):
    source = tmp_path / "source"
    source.mkdir()
    tensors = {"layers.0.weight": torch.arange(4)}
    if missing_key:
        tensors["layers.0.missing.weight"] = torch.ones(1)
    save_file(tensors, source / "model.safetensors")
    exporter = _staged_exporter(monkeypatch, source)
    destination = tmp_path / "export"
    if existing_empty_directory:
        destination.mkdir()

    if missing_key:
        with pytest.raises(RuntimeError, match="inventory mismatch"):
            exporter.save_pretrained(str(destination), str(source))
        assert not destination.exists() or list(destination.iterdir()) == []
    else:
        exporter.save_pretrained(str(destination), str(source))
        index = json.loads((destination / "model.safetensors.index.json").read_text())
        assert set(index["weight_map"]) == set(tensors)
        assert (destination / "config.json").is_file()
    assert not list(tmp_path.glob(".export.*"))


def test_destination_claim_rejects_a_second_export_before_it_writes(monkeypatch, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    save_file({"layers.0.weight": torch.arange(4)}, source / "model.safetensors")
    exporter = _staged_exporter(monkeypatch, source)
    competitor = _staged_exporter(monkeypatch, source)
    destination = tmp_path / "export"
    competed = False
    original_preflight = exporter._any_rank_uses_iq_quantization

    def competing_preflight():
        nonlocal competed
        if not competed:
            competed = True
            before = sorted(path.name for path in tmp_path.iterdir())
            with pytest.raises(FileExistsError):
                competitor.save_pretrained(str(destination), str(source))
            assert sorted(path.name for path in tmp_path.iterdir()) == before
            assert not destination.exists()
        return original_preflight()

    monkeypatch.setattr(exporter, "_any_rank_uses_iq_quantization", competing_preflight)
    exporter.save_pretrained(str(destination), str(source))
    assert competed
    assert (destination / "model.safetensors.index.json").is_file()
    assert not list(tmp_path.glob(".export.*"))


def _agree_on_an_unquantized_writer(rank, size, save_directory):
    linear = torch.nn.Linear(16, 16, bias=False)
    if rank == 0:
        linear.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=(4, 3)))
    exporter = object.__new__(GPTModelExporter)
    exporter.model = torch.nn.Module()
    exporter.model.decoder = torch.nn.Sequential(linear)
    exporter.rules = {}

    # The last rank writes the config but holds no quantized layer; every rank must know.
    assert exporter._gather_quantization_formats(is_writer_rank=rank == size - 1) == (
        None,
        ["fp8"],
        [],
        True,
    )
    exporter.arch = "MappingDrivenForCausalLM"
    with exporter._export_directory(save_directory, is_writer_rank=rank == size - 1) as temporary:
        assert not Path(save_directory).exists()
        (Path(temporary) / f"rank{rank}").write_text(str(rank))
        torch.distributed.barrier()
    assert {path.name for path in Path(save_directory).iterdir()} == {
        f"rank{worker}" for worker in range(size)
    }
    with (
        pytest.raises(FileExistsError),
        exporter._export_directory(save_directory, is_writer_rank=rank == size - 1),
    ):
        pytest.fail("An occupied destination must be rejected on every rank")


def test_preflight_agrees_over_gloo_without_cuda(cpu_dist_workers, tmp_path):
    """Preflight and staged publication agree with the last rank as the writer."""
    cpu_dist_workers.run(_agree_on_an_unquantized_writer, str(tmp_path / "export"))
