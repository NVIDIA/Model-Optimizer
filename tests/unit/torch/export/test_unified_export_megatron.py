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
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from _test_utils.examples.megatron_example_runner import _load_example_module
from safetensors.torch import load_file, save_file

import modelopt.torch.export.unified_export_megatron as uem
import modelopt.torch.quantization as mtq
from modelopt.torch.export.plugins.mcore_custom import NameRemapping
from modelopt.torch.export.unified_export_megatron import GPTModelExporter
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY
from modelopt.torch.quantization.ggml.common import pin_packed_weight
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


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory modes and umask")
@pytest.mark.parametrize(("existing_mode", "umask"), [(0o755, 0o077), (None, 0o027)])
def test_published_directory_preserves_existing_mode_or_honors_umask(
    monkeypatch, tmp_path, existing_mode, umask
):
    source = tmp_path / "source"
    source.mkdir()
    save_file({"layers.0.weight": torch.arange(4)}, source / "model.safetensors")
    exporter = _staged_exporter(monkeypatch, source)
    destination = tmp_path / "export"
    if existing_mode is not None:
        destination.mkdir(mode=existing_mode)
        destination.chmod(existing_mode)

    previous_umask = os.umask(umask)
    try:
        exporter.save_pretrained(str(destination), str(source))
    finally:
        os.umask(previous_umask)

    expected_mode = existing_mode if existing_mode is not None else 0o777 & ~umask
    assert stat.S_IMODE(destination.stat().st_mode) == expected_mode
    index = json.loads((destination / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == {"layers.0.weight"}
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


def test_failed_windows_publication_preserves_existing_empty_destination(monkeypatch, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    save_file({"layers.0.weight": torch.arange(4)}, source / "model.safetensors")
    exporter = _staged_exporter(monkeypatch, source)
    destination = tmp_path / "export"
    destination.mkdir(mode=0o750)
    original_mode = stat.S_IMODE(destination.stat().st_mode)

    def fail_rename(*args):
        raise PermissionError("publication denied")

    monkeypatch.setattr(
        uem, "os", SimpleNamespace(**{**vars(os), "name": "nt", "rename": fail_rename})
    )
    with pytest.raises(RuntimeError, match="publication denied"):
        exporter.save_pretrained(destination, source)
    assert destination.is_dir()
    assert not list(destination.iterdir())
    assert stat.S_IMODE(destination.stat().st_mode) == original_mode
    assert not list(tmp_path.glob(".export.*"))


def test_weight_only_fake_export_writes_current_iq_values_without_packed_metadata_or_mtp(
    monkeypatch, tmp_path
):
    pytest.importorskip("transformers")

    class FakeGPT(torch.nn.Module):
        pass

    class FakeTransformerLayer(torch.nn.Module):
        pass

    # Only the unavailable Core types/topology are substituted; conversion and writing are real.
    for name, value in (
        ("GPTModel", FakeGPT),
        ("HybridModel", torch.nn.Identity),
        ("LLaVAModel", torch.nn.Identity),
        ("TransformerLayer", FakeTransformerLayer),
        ("MambaLayer", torch.nn.Identity),
        ("IdentityOp", torch.nn.Identity),
        ("HyperConnectionHybridLayer", None),
    ):
        monkeypatch.setattr(uem, name, value, raising=False)
    for name in (
        "get_pipeline_model_parallel_rank",
        "get_tensor_model_parallel_rank",
        "get_expert_tensor_parallel_rank",
        "get_expert_data_parallel_rank",
        "get_data_parallel_rank",
        "get_expert_model_parallel_rank",
    ):
        monkeypatch.setattr(uem, name, lambda: 0, raising=False)
    for name in (
        "get_pipeline_model_parallel_world_size",
        "get_tensor_model_parallel_world_size",
    ):
        monkeypatch.setattr(uem, name, lambda: 1, raising=False)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)

    torch.manual_seed(1234)
    model = FakeGPT()
    model.config = SimpleNamespace(
        num_layers=1,
        hidden_size=2,
        kv_channels=2,
        num_attention_heads=1,
        num_query_groups=1,
        ffn_hidden_size=256,
        gated_linear_unit=True,
    )
    model.pre_process = False
    model.share_embeddings_and_output_weights = True
    model.decoder = torch.nn.Module()
    layer = FakeTransformerLayer()
    layer.layer_number = 1
    layer.input_layernorm = layer.pre_mlp_layernorm = layer.self_attention = torch.nn.Identity()
    layer.mlp = torch.nn.Module()
    layer.mlp.linear_fc1 = torch.nn.Linear(2, 512, bias=False, dtype=torch.bfloat16)
    layer.mlp.linear_fc1.config = model.config
    linear = layer.mlp.linear_fc2 = torch.nn.Linear(256, 2, bias=False, dtype=torch.bfloat16)
    model.decoder.layers = torch.nn.ModuleList([layer])
    model.decoder.final_layernorm = torch.nn.LayerNorm(2, bias=False, dtype=torch.bfloat16)
    mtq.quantize(
        linear,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*weight_quantizer",
                    "cfg": {
                        "num_bits": "iq2_xxs",
                        "block_sizes": {-1: 256},
                        "backend": "ggml",
                    },
                    "enable": True,
                },
            ],
            "algorithm": "max",
        },
        lambda module: module(torch.ones(1, 256, dtype=torch.bfloat16)),
    )
    codec = GGML_FORMAT_REGISTRY["iq2_xxs"]
    quantizer = linear.weight_quantizer
    pinned = codec.pack(linear.weight, quantizer).clone()
    pin_packed_weight(quantizer, "iq2_xxs", pinned, source=linear.weight)
    mtq.initialize_qdq_weights(model)
    linear(torch.ones(1, 256, dtype=torch.bfloat16))
    with torch.no_grad():
        linear.weight.add_(0.125)
    current = codec.pack(linear.weight, quantizer)
    assert not torch.equal(current, pinned)
    expected = codec.dequantize(current, torch.tensor(linear.weight.shape), dtype=torch.bfloat16)
    assert not torch.equal(expected, linear.weight)

    source, destination = tmp_path / "source", tmp_path / "export"
    source.mkdir()
    uem.transformers.LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=2,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        num_nextn_predict_layers=1,
        quantization_config={"quant_method": "modelopt", "quant_algo": "IQ2_XXS"},
    ).save_pretrained(source)
    (source / "hf_quant_config.json").write_text(
        json.dumps({"quantization": {"quant_algo": "IQ2_XXS"}})
    )
    (source / "quant_recipe.yaml").write_text("stale_source_recipe: true\n")
    destination.mkdir()
    torch.save({"stale_destination_state": torch.ones(1)}, destination / "quantizer_state.pth")
    (destination / "quant_recipe.yaml").write_text("stale_destination_recipe: true\n")
    source_tensors = {
        "model.layers.0.mlp.gate_proj.weight": layer.mlp.linear_fc1.weight[:256].detach(),
        "model.layers.0.mlp.up_proj.weight": layer.mlp.linear_fc1.weight[256:].detach(),
        "model.layers.0.mlp.down_proj.weight": linear.weight.detach(),
        "model.norm.weight": model.decoder.final_layernorm.weight.detach(),
        "mtp.0.norm.weight": torch.ones(2, dtype=torch.bfloat16),
    }
    save_file(source_tensors, source / "model.safetensors")
    save_file(
        {key: torch.zeros_like(value) for key, value in source_tensors.items()},
        destination / "model.safetensors",
    )
    script = _load_example_module("export_quantized_megatron_to_hf.py", "megatron_bridge")
    script.export_weight_only_fakequant(
        [model],
        SimpleNamespace(
            export_capabilities={"supported_weight_formats": ("iq2_xxs",)},
            exclude_mtp=True,
            export_extra_modules=False,
            local_checkpoint_path=str(source),
            export_unified_hf_path=str(destination),
        ),
        False,
    )

    config = json.loads((destination / "config.json").read_text())
    assert config["num_nextn_predict_layers"] == 0
    assert "quantization_config" not in config
    assert not (destination / "model.safetensors").exists()
    torch.testing.assert_close(
        uem.get_safetensor(destination, "model.layers.0.mlp.down_proj.weight"),
        expected,
        rtol=0,
        atol=0,
    )
    for filename in ("hf_quant_config.json", "quantizer_state.pth", "quant_recipe.yaml"):
        assert not (destination / filename).exists()
    index = json.loads((destination / "model.safetensors.index.json").read_text())
    actual = {}
    for shard in set(index["weight_map"].values()):
        actual.update(load_file(destination / shard))
    assert set(actual) == set(source_tensors) - {"mtp.0.norm.weight"}
    for name, tensor in actual.items():
        assert tensor.dtype == torch.bfloat16
        reference = expected if name.endswith("down_proj.weight") else source_tensors[name]
        torch.testing.assert_close(tensor, reference, rtol=0, atol=0)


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


def _agree_on_export_cleanup(rank, size, save_directory):
    exporter = object.__new__(GPTModelExporter)
    exporter.arch = "MappingDrivenForCausalLM"
    for cleanup, invalid_output in (("staging", False), ("claim", False), ("staging", True)):
        destination = Path(f"{save_directory}-{cleanup}-{invalid_output}")
        claim = destination.with_name(f".{destination.name}.modelopt-export")
        with pytest.MonkeyPatch.context() as patch:
            if cleanup == "staging":
                original_cleanup = uem.tempfile.TemporaryDirectory.cleanup

                def fail_cleanup(temporary):
                    original_cleanup(temporary)
                    raise PermissionError("staging cleanup denied")

                patch.setattr(uem.tempfile.TemporaryDirectory, "cleanup", fail_cleanup)
            else:
                original_unlink = Path.unlink

                def fail_unlink(path, *args, **kwargs):
                    if path == claim:
                        raise PermissionError("claim cleanup denied")
                    return original_unlink(path, *args, **kwargs)

                patch.setattr(Path, "unlink", fail_unlink)
            outcome = None
            try:
                with exporter._export_directory(destination, is_writer_rank=rank == size - 1):
                    if invalid_output:
                        raise ValueError("inventory mismatch")
            except Exception as error:
                outcome = str(error)
        outcomes = [None] * size
        torch.distributed.all_gather_object(outcomes, outcome)
        claim_remaining = claim.exists()
        if rank == size - 1 and claim_remaining:
            claim.unlink()
        if cleanup == "staging":
            assert not claim_remaining
        assert all(outcomes), outcomes
        assert outcomes[0] == outcomes[1]
        if invalid_output:
            assert "inventory mismatch" in outcome
        else:
            assert f"{cleanup} cleanup denied" in outcome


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


@pytest.mark.parametrize(
    "worker",
    [_agree_on_an_unquantized_writer, _agree_on_export_cleanup, _agree_on_source_inventory],
)
def test_preflight_agrees_over_gloo_without_cuda(cpu_dist_workers, tmp_path, worker):
    """Preflight and staged publication agree with the last rank as the writer."""
    directory = tmp_path / "export"
    if worker is _agree_on_source_inventory:
        directory.mkdir()
    cpu_dist_workers.run(worker, str(directory))
