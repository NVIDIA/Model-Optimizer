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

"""CPU tests for main-model Megatron export and cross-rank preflight."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

import modelopt.torch.export.unified_export_megatron as uem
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


def _agree_on_an_unquantized_writer(rank, size):
    linear = torch.nn.Linear(16, 16, bias=False)
    if rank == 0:
        linear.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=(4, 3)))
    exporter = object.__new__(GPTModelExporter)
    exporter.model = torch.nn.Module()
    exporter.model.decoder = torch.nn.Sequential(linear)
    exporter.rules = {}
    exporter._export_mtp = True

    # The last rank writes the config but holds no quantized layer; every rank must know.
    assert exporter._gather_quantization_formats(is_writer_rank=rank == size - 1) == (
        None,
        ["fp8"],
        [],
        True,
    )


def test_preflight_agrees_over_gloo_without_cuda(cpu_dist_workers):
    """The export preflight's metadata exchange runs on a CPU / Gloo process group."""
    cpu_dist_workers.run(_agree_on_an_unquantized_writer)


def _collect_mtp_on_two_ranks(rank, size, copy_succeeds):
    writer = rank == size - 1
    exporter = object.__new__(GPTModelExporter)
    exporter._export_mtp = True
    exporter.model = SimpleNamespace(mtp=None)

    def copy_from_checkpoint():
        if not writer:
            pytest.fail("Only the writer may copy checkpoint tensors.")
        if not copy_succeeds:
            raise ValueError("MTP checkpoint read failed")
        return {"mtp.weight": torch.ones(1)}

    exporter._copy_mtp_state_dict_from_pretrained = copy_from_checkpoint
    if copy_succeeds:
        tensors = exporter._collect_export_mtp_state_dict(writer, writer)
        if writer:
            torch.testing.assert_close(tensors["mtp.weight"], torch.ones(1))
        else:
            assert not tensors
    else:
        error = ValueError if writer else RuntimeError
        with pytest.raises(error, match="MTP checkpoint read failed"):
            exporter._collect_export_mtp_state_dict(writer, writer)


@pytest.mark.parametrize("copy_succeeds", [True, False])
def test_export_coordinates_mtp_checkpoint_copy(cpu_dist_workers, copy_succeeds):
    cpu_dist_workers.run(_collect_mtp_on_two_ranks, copy_succeeds=copy_succeeds)
