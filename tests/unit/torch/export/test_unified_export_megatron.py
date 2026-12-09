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

"""CPU tests for native Megatron mapping controls and cross-rank preflight."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

import modelopt.torch.export.unified_export_megatron as uem
from modelopt.torch.export.plugins.mcore_custom import NameRemapping
from modelopt.torch.export.quant_utils import process_layer_quant_config
from modelopt.torch.export.unified_export_megatron import GPTModelExporter
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import TensorQuantizer


def _constructor_fixture(monkeypatch, architecture):
    pytest.importorskip("transformers")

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
@pytest.mark.parametrize("depth", [3, 4, 5])
def test_constructor_excludes_mtp_for_existing_architectures(monkeypatch, architecture, depth):
    model, config = _constructor_fixture(monkeypatch, architecture)
    config.num_hidden_layers = 4
    config.layer_types = ["attention"] * 4 + ["nextn_predict"]
    model.config.num_layers = depth
    if depth != 4:
        with pytest.raises(ValueError, match="layer_types"):
            GPTModelExporter(model, "unused-source", export_mtp=False)
        return
    exporter = GPTModelExporter(model, "unused-source", export_mtp=False)
    assert exporter._get_mtp_state_dict() == {}
    assert config.num_nextn_predict_layers == 0
    assert config.num_hidden_layers == model.config.num_layers
    assert config.hidden_size == model.config.hidden_size
    assert len(config.layer_types) == depth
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
            "router": NameRemapping("router."),
        },
    )
    exporter = GPTModelExporter(
        model, source, dtype=torch.bfloat16, export_mtp=False, moe_router_dtype="fp32"
    )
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
    # The same captured inventory drives mapping decisions and the final self-check.
    save_file({"changed_source.weight": original}, source / "model.safetensors")
    exporter._verify_exported_keys(output, source)
    save_file({**exporter._state_dict, "unexpected.weight": original}, output / "model.safetensors")
    with pytest.raises(RuntimeError):
        exporter._verify_exported_keys(output, source)

    router = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
    exporter.rules["router"](router, dtype=exporter.moe_router_dtype)
    for name in ("weight", "bias"):
        actual = exporter._state_dict[f"router.{name}"]
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, getattr(router, name).float(), rtol=0, atol=0)


@pytest.mark.parametrize("missing_backbone", [False, True])
def test_main_model_self_check_excludes_separate_mtp_namespace(
    monkeypatch, tmp_path, missing_backbone
):
    model, _ = _constructor_fixture(monkeypatch, "NemotronHForCausalLM")
    exporter = GPTModelExporter(model, "unused-source", export_mtp=False)
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    output.mkdir()
    backbone = "backbone.layers.0.mixer.in_proj.weight"
    save_file(
        {backbone: torch.ones(1), "mtp.layers.0.enorm.weight": torch.ones(1)},
        source / "model.safetensors",
    )
    save_file(
        {"backbone.layers.0.other.weight" if missing_backbone else backbone: torch.ones(1)},
        output / "model.safetensors",
    )
    if missing_backbone:
        with pytest.raises(RuntimeError, match="in_proj"):
            exporter._verify_exported_keys(output, source)
    else:
        exporter._verify_exported_keys(output, source)


def _exporter_with_source_inventory(monkeypatch, source):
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
    exporter._source_checkpoint_keys = set(load_file(source / "model.safetensors"))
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
@pytest.mark.parametrize("fresh_only", [False, True])
def test_required_inventory_matches_written_checkpoint(
    monkeypatch, tmp_path, missing_key, existing_empty_directory, fresh_only
):
    source = tmp_path / "source"
    source.mkdir()
    tensors = {"layers.0.weight": torch.arange(4)}
    if missing_key:
        tensors["layers.0.missing.weight"] = torch.ones(1)
    save_file(tensors, source / "model.safetensors")
    exporter = _exporter_with_source_inventory(monkeypatch, source)
    exporter.rules["require_empty_output"] = fresh_only
    destination = tmp_path / "export"
    if existing_empty_directory:
        destination.mkdir()

    if existing_empty_directory and fresh_only:
        with pytest.raises(FileExistsError):
            exporter.save_pretrained(destination, source)
        assert list(destination.iterdir()) == []
    elif missing_key:
        with pytest.raises(RuntimeError, match="inventory mismatch"):
            exporter.save_pretrained(destination, source)
        assert not (destination / "model.safetensors.index.json").exists()
    else:
        exporter.save_pretrained(destination, source)
        index = json.loads((destination / "model.safetensors.index.json").read_text())
        assert set(index["weight_map"]) == set(tensors)
        assert (destination / "config.json").is_file()


def _agree_on_an_unquantized_writer(rank, size, save_directory):
    linear = torch.nn.Linear(16, 16, bias=False)
    if rank == 0:
        linear.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=(4, 3)))
    exporter = object.__new__(GPTModelExporter)
    exporter.model = torch.nn.Module()
    exporter.model.decoder = torch.nn.Sequential(linear)
    exporter.rules = {}
    exporter._export_mtp = True
    exporter.arch = "MappingDrivenForCausalLM"

    # The last rank writes the config but holds no quantized layer; every rank must know.
    assert exporter._gather_quantization_formats(is_writer_rank=rank == size - 1) == (
        None,
        ["fp8"],
        [],
        True,
    )
    directory = Path(save_directory)
    competing = directory.with_name("competing-export")
    # Each real worker acts as an independent single-rank job for this filesystem race.
    # Normal shared-job broadcast consensus is exercised below.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(uem, "broadcast_from", lambda _label, reserve: reserve())
        torch.distributed.barrier()
        won = True
        try:
            exporter._check_output_directory(competing)
        except FileExistsError:
            won = False
    winners = [None] * size
    torch.distributed.all_gather_object(winners, won)
    assert winners.count(True) == 1, winners
    if won:
        (competing / "writer").write_text(str(rank))
    torch.distributed.barrier()
    assert (competing / "writer").read_text() == str(winners.index(True))
    assert {path.name for path in competing.iterdir()} == {"writer"}

    exporter._check_output_directory(directory)
    assert directory.is_dir()
    assert list(directory.iterdir()) == []
    file_path = directory.with_name("existing-file")
    link_path = directory.with_name("existing-link")
    dangling_path = directory.with_name("dangling-link")
    if rank == 0:
        file_path.write_text("keep")
        link_path.symlink_to(directory, target_is_directory=True)
        dangling_path.symlink_to(directory / "missing")
    torch.distributed.barrier()

    for occupied in (directory, competing, file_path, link_path, dangling_path):
        outcome = None
        try:
            exporter._check_output_directory(occupied)
        except FileExistsError as error:
            outcome = str(error)
        outcomes = [None] * size
        torch.distributed.all_gather_object(outcomes, outcome)
        assert all(outcomes), outcomes
        assert outcomes[0] == outcomes[1]
    assert list(directory.iterdir()) == []
    assert (competing / "writer").read_text() == str(winners.index(True))
    assert file_path.read_text() == "keep"
    assert link_path.is_symlink()
    assert dangling_path.is_symlink()


def _agree_on_source_inventory(rank, size, save_directory):
    for broken_inventory in (None, False, True):
        with pytest.MonkeyPatch.context() as patch:
            model, _ = _constructor_fixture(patch, "MappingDrivenForCausalLM")
            patch.setitem(
                uem.all_mcore_hf_export_mapping,
                "MappingDrivenForCausalLM",
                {"required_source_keys": lambda *args: set()},
            )

            def source_keys(path):
                if rank == 0:
                    if broken_inventory is None:
                        return {"layers.0.weight"}
                    if broken_inventory:
                        return set()
                    raise OSError("source inventory unavailable")
                raise RuntimeError("Only the source rank should read the inventory")

            patch.setattr(uem, "_read_checkpoint_keys", source_keys)
            outcome = None
            try:
                exporter = GPTModelExporter(model, save_directory, export_mtp=False)
                assert exporter._source_checkpoint_keys == {"layers.0.weight"}
            except Exception as error:
                outcome = str(error)
        outcomes = [None] * size
        torch.distributed.all_gather_object(outcomes, outcome)
        if broken_inventory is None:
            assert outcomes == [None] * size
            continue
        assert all(outcomes), outcomes
        expected = "tensor index" if broken_inventory else "source inventory unavailable"
        assert all(expected in value for value in outcomes)


def _agree_on_ggml_block_layout(rank, size, save_directory):
    for blocks, valid in (
        (None, True),
        ({}, True),
        ({-1: 256}, True),
        ({1: 256}, True),
        ({0: None, -1: 256}, True),
        ({-1: 256, "type": "dynamic"}, True),
        ({-1: 128}, False),
        ({0: 256}, False),
        ({-1: 256, 1: 256}, False),
    ):
        linear = torch.nn.Linear(256, 2, bias=False, dtype=torch.bfloat16)
        linear.weight_quantizer = TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits="iq2_xxs", backend="ggml", block_sizes=blocks if valid or rank else None
            )
        )
        exporter = object.__new__(GPTModelExporter)
        exporter.model = torch.nn.Module()
        exporter.model.decoder = torch.nn.Sequential(linear)
        exporter.rules = {}
        exporter._export_mtp = False
        exporter.dtype = torch.bfloat16
        exporter.exclude_modules = []
        exporter.layer_config_dict = {}
        exporter._state_dict = {}

        outcome = None
        try:
            exporter._gather_quantization_formats(is_writer_rank=rank == size - 1)
        except RuntimeError as error:
            outcome = str(error)
        outcomes = [None] * size
        torch.distributed.all_gather_object(outcomes, outcome)
        if not valid:
            assert all(outcomes), outcomes
            assert len(set(outcomes)) == 1
            assert not exporter._state_dict and not exporter.layer_config_dict
            continue
        assert outcomes == [None] * size

        # Build real payloads and metadata on both ranks, so a writer-only error fails fast.
        exporter._name_remapping(linear, "layers.0.proj.")
        packed = exporter._state_dict["layers.0.proj.weight"]
        assert packed.dtype == torch.uint8
        assert packed.shape == (2, 1, 66)
        config = process_layer_quant_config(exporter.layer_config_dict, force_mixed_precision=True)[
            "quantized_layers"
        ]["layers.0.proj"]
        assert config["group_size"] == 256
        assert config["block_payload_bytes"] == 66
    assert not Path(save_directory).exists()


@pytest.mark.parametrize(
    "worker",
    [_agree_on_an_unquantized_writer, _agree_on_source_inventory, _agree_on_ggml_block_layout],
)
def test_preflight_agrees_over_gloo_without_cuda(tmp_path, worker, request):
    """Native preflight and GGML metadata agree across ranks before config/shard writes."""
    directory = tmp_path / "export"
    if worker is _agree_on_source_inventory:
        pytest.importorskip("transformers")
        directory.mkdir()
    request.getfixturevalue("cpu_dist_workers").run(worker, str(directory))
