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

import json
import shutil
from pathlib import Path

import pytest
import torch
from _test_utils.examples.ggml_export import (
    FP8_ATTENTION,
    IQ1_S,
    quantize_tiny_llama,
    quantize_tiny_moe,
)
from _test_utils.examples.hf_ptq_example_utils import convert_ggml_to_int8
from _test_utils.examples.run_command import run_example_command
from safetensors.torch import load_file, save_file

from modelopt.torch.export import export_hf_checkpoint
from modelopt.torch.export.convert_hf_config import convert_hf_quant_config_format
from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY

# quantize_tiny_llama's layer 0 is IQ1_S (group 32) and layer 1 IQ2_XS (group 16).
LAYER_FORMATS = {0: "iq1_s", 1: "iq2_xs"}
FP8_LAYERS = [
    f"model.layers.0.self_attn.{proj}" for proj in ("k_proj", "o_proj", "q_proj", "v_proj")
]


def _convert(ggml_dir, int8_dir, *args):
    run_example_command(
        ["python", "convert_ggml_to_int8.py", str(ggml_dir), str(int8_dir), *args], "hf_ptq"
    )


def _files(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def ggml_export(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("ggml")
    model, _ = quantize_tiny_llama(tmp_path, extra_quant_cfg=FP8_ATTENTION)
    export_dir = tmp_path / "export"
    export_hf_checkpoint(model, export_dir=export_dir)
    # Files a checkpoint can ship beside its indexed weights: a nested sidecar and an off-index
    # weight file such as an MTP head.
    (export_dir / "chat_templates").mkdir()
    (export_dir / "chat_templates" / "tool_use.jinja").write_text("{{ messages }}")
    save_file({"mtp.fc.weight": torch.ones(2, 2)}, export_dir / "mtp.safetensors")
    return export_dir


def test_ggml_export_converts_to_int8_levels_and_steps(ggml_export, tmp_path):
    ggml_files = _files(ggml_export)
    before = load_file(ggml_export / "model.safetensors")
    int8_dir = tmp_path / "int8"

    # Shards of about 200 KB split the output, so the index has to stitch them together.
    _convert(ggml_export, int8_dir, "--max_shard_size_gb", "0.0002")

    assert _files(ggml_export) == ggml_files
    for sidecar in (Path("chat_templates/tool_use.jinja"), Path("mtp.safetensors")):
        assert (int8_dir / sidecar).read_bytes() == ggml_files[sidecar]
    layers = {
        i: [f"model.layers.{i}.mlp.{proj}" for proj in ("down_proj", "gate_proj", "up_proj")]
        for i in LAYER_FORMATS
    }
    # Only the GGML layers' entries change; the FP8 attention's are kept as they are.
    original = json.loads(ggml_files[Path("hf_quant_config.json")])["quantization"]
    int8 = {
        layer: {
            "quant_algo": "INT8_PB_WO",
            "group_size": GGML_FORMAT_REGISTRY[name].int8_group_size,
        }
        for i, name in LAYER_FORMATS.items()
        for layer in layers[i]
    }
    expected = {**original, "quantized_layers": {**original["quantized_layers"], **int8}}
    assert {expected["quantized_layers"][layer]["quant_algo"] for layer in FP8_LAYERS} == {"FP8"}
    assert json.loads((int8_dir / "hf_quant_config.json").read_text())["quantization"] == expected
    config = json.loads((int8_dir / "config.json").read_text())["quantization_config"]
    assert config["quant_method"] == "modelopt"
    assert config["quantized_layers"] == expected["quantized_layers"]

    weight_map = json.loads((int8_dir / "model.safetensors.index.json").read_text())["weight_map"]
    assert len(set(weight_map.values())) > 1
    after = {}
    for shard in set(weight_map.values()):
        after.update(load_file(int8_dir / shard))
    assert after.keys() == weight_map.keys()
    for i, name in LAYER_FORMATS.items():
        for layer in layers[i]:
            payload = before.pop(f"{layer}.weight")
            weight = after.pop(f"{layer}.weight")
            levels, steps = GGML_FORMAT_REGISTRY[name].decode_int8(
                payload, torch.tensor(weight.shape)
            )
            assert torch.equal(weight, levels)
            assert torch.equal(after.pop(f"{layer}.weight_scale"), steps.to(torch.bfloat16))
    assert after.keys() == before.keys()
    for name, tensor in before.items():
        assert torch.equal(after[name], tensor)


def test_dtype_is_read_from_text_config(ggml_export, tmp_path):
    # Multimodal configs keep the dtype in text_config only.
    ggml_dir = tmp_path / "ggml"
    shutil.copytree(ggml_export, ggml_dir)
    config = json.loads((ggml_dir / "config.json").read_text())
    dtype = config.pop("dtype", None) or config.pop("torch_dtype")
    config.pop("torch_dtype", None)
    config["text_config"] = {"dtype": dtype}
    (ggml_dir / "config.json").write_text(json.dumps(config))

    int8_dir = tmp_path / "int8"
    convert_ggml_to_int8.convert_ggml_export_to_int8(ggml_dir, int8_dir)

    name = "model.layers.0.mlp.up_proj.weight_scale"
    shard = json.loads((int8_dir / "model.safetensors.index.json").read_text())["weight_map"][name]
    assert load_file(int8_dir / shard)[name].dtype == torch.bfloat16


def test_a_failed_conversion_leaves_the_output_directory_empty(ggml_export, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    # Called in-process to fail the last step: by then the shards, index and config are written.
    monkeypatch.setattr(convert_ggml_to_int8, "copy_non_model_files", fail)

    with pytest.raises(OSError, match="disk full"):
        convert_ggml_to_int8.convert_ggml_export_to_int8(ggml_export, tmp_path / "int8")

    assert not any((tmp_path / "int8").iterdir())


def test_nvfp4_layers_are_carried_over_as_they_are(tmp_path):
    # NVFP4 weights are uint8 like GGML payloads; only the config tells the two apart.
    nvfp4 = {"num_bits": (2, 1), "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}}
    model, _ = quantize_tiny_llama(tmp_path, (IQ1_S, nvfp4))
    export_hf_checkpoint(model, export_dir=tmp_path / "ggml")
    before = load_file(tmp_path / "ggml" / "model.safetensors")

    convert_ggml_to_int8.convert_ggml_export_to_int8(tmp_path / "ggml", tmp_path / "int8")

    layers = json.loads((tmp_path / "int8" / "hf_quant_config.json").read_text())["quantization"]
    nvfp4_layers = [f"model.layers.1.mlp.{proj}" for proj in ("down_proj", "gate_proj", "up_proj")]
    assert {layers["quantized_layers"][layer]["quant_algo"] for layer in nvfp4_layers} == {
        "W4A16_NVFP4"
    }
    weight_map = json.loads((tmp_path / "int8" / "model.safetensors.index.json").read_text())
    after = {}
    for shard in set(weight_map["weight_map"].values()):
        after.update(load_file(tmp_path / "int8" / shard))
    for name, tensor in before.items():
        if name.startswith("model.layers.1.mlp."):
            assert torch.equal(after[name], tensor)


@pytest.mark.parametrize("mixed", [False, True], ids=["ggml_only", "mixed"])
@pytest.mark.parametrize("inline", [False, True], ids=["hf_quant_config", "inline_only"])
def test_an_export_with_kv_cache_quantization_becomes_int8_pb_wo(tmp_path, inline, mixed):
    nvfp4 = {"num_bits": (2, 1), "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}}
    model, _ = quantize_tiny_llama(tmp_path, (IQ1_S, nvfp4 if mixed else IQ1_S))
    export_hf_checkpoint(model, export_dir=tmp_path / "ggml")
    # KV cache quantization is what compressed-tensors cannot carry here.
    path = tmp_path / "ggml" / "hf_quant_config.json"
    hf_quant_config = json.loads(path.read_text())
    hf_quant_config["quantization"]["kv_cache_quant_algo"] = "FP8"
    path.write_text(json.dumps(hf_quant_config))
    if inline:  # as Megatron-Bridge writes it
        config_path = tmp_path / "ggml" / "config.json"
        config = json.loads(config_path.read_text())
        config["quantization_config"] = convert_hf_quant_config_format(hf_quant_config)
        config_path.write_text(json.dumps(config))
        path.unlink()

    convert_ggml_to_int8.convert_ggml_export_to_int8(tmp_path / "ggml", tmp_path / "int8")

    config = json.loads((tmp_path / "int8" / "config.json").read_text())["quantization_config"]
    assert config["quant_method"] == "modelopt"
    assert config["kv_cache_scheme"] == {"dynamic": False, "num_bits": 8, "type": "float"}
    assert (tmp_path / "int8" / "hf_quant_config.json").exists() is not inline
    if mixed:
        return
    assert (config["quant_algo"], config["group_size"]) == ("INT8_PB_WO", 32)
    if not inline:
        original = hf_quant_config["quantization"]
        assert (original["quant_algo"], original["packing"]) == ("IQ1_S", "ggml")
        quantization = json.loads((tmp_path / "int8" / "hf_quant_config.json").read_text())
        # The keys describing the GGML payloads go with them.
        kept = {
            k: v for k, v in original.items() if k not in convert_ggml_to_int8._GGML_PAYLOAD_KEYS
        }
        assert quantization["quantization"] == {
            **kept,
            "quant_algo": "INT8_PB_WO",
            "group_size": 32,
        }


@pytest.mark.parametrize("scheme", ["UNKNOWN", {"num_bits": 4, "type": "float"}])
def test_an_inline_config_with_an_unknown_kv_cache_scheme_is_refused(scheme):
    with pytest.raises(ValueError, match="Unsupported kv_cache_scheme"):
        convert_ggml_to_int8._hf_quant_config_from_inline(
            {"quant_algo": "IQ1_S", "kv_cache_scheme": scheme}
        )


def test_an_all_ggml_export_converts_to_compressed_tensors(tmp_path):
    model, _ = quantize_tiny_llama(tmp_path)
    export_hf_checkpoint(model, export_dir=tmp_path / "ggml")
    before = load_file(tmp_path / "ggml" / "model.safetensors")

    convert_ggml_to_int8.convert_ggml_export_to_int8(tmp_path / "ggml", tmp_path / "int8")

    int8_dir = tmp_path / "int8"
    assert not (int8_dir / "hf_quant_config.json").exists()
    config = json.loads((int8_dir / "config.json").read_text())["quantization_config"]
    assert config["quant_method"] == "compressed-tensors"
    layers = {
        i: [f"model.layers.{i}.mlp.{proj}" for proj in ("down_proj", "gate_proj", "up_proj")]
        for i in LAYER_FORMATS
    }
    assert {
        group["weights"]["group_size"]: group["targets"]
        for group in config["config_groups"].values()
    } == {32: layers[0], 16: layers[1]}
    after = load_file(int8_dir / "model-00001-of-00001.safetensors")
    for i, name in LAYER_FORMATS.items():
        for layer in layers[i]:
            shape = after.pop(f"{layer}.weight_shape")
            levels, steps = GGML_FORMAT_REGISTRY[name].decode_int8(
                before.pop(f"{layer}.weight"), shape
            )
            # compressed-tensors' layout: offset by 128, four values per int32, lowest byte first.
            packed = after.pop(f"{layer}.weight_packed")
            unpacked = torch.stack([(packed >> (8 * k)) & 0xFF for k in range(4)], -1).flatten(1)
            assert torch.equal(unpacked - 128, levels.long())
            assert torch.equal(after.pop(f"{layer}.weight_scale"), steps.to(torch.bfloat16))
    assert after.keys() == before.keys()


@pytest.mark.parametrize("mixed", [False, True], ids=["compressed-tensors", "modelopt"])
def test_fused_moe_experts_convert_per_expert(tmp_path, mixed):
    # The export writes each expert's weights but describes the experts module once.
    model, _ = quantize_tiny_moe(tmp_path, FP8_ATTENTION if mixed else ())
    export_hf_checkpoint(model, export_dir=tmp_path / "ggml")

    convert_ggml_to_int8.convert_ggml_export_to_int8(tmp_path / "ggml", tmp_path / "int8")

    after = load_file(tmp_path / "int8" / "model-00001-of-00001.safetensors")
    experts = {
        i: [
            f"model.layers.{i}.mlp.experts.{e}.{proj}"
            for e in range(4)
            for proj in ("down_proj", "gate_proj", "up_proj")
        ]
        for i in LAYER_FORMATS
    }
    assert not [name for name, tensor in after.items() if tensor.dtype == torch.uint8]
    config = json.loads((tmp_path / "int8" / "config.json").read_text())["quantization_config"]
    if not mixed:
        assert config["quant_method"] == "compressed-tensors"
        assert {
            group["weights"]["group_size"]: sorted(group["targets"])
            for group in config["config_groups"].values()
        } == {32: sorted(experts[0]), 16: sorted(experts[1])}
        return
    assert config["quant_method"] == "modelopt"
    layers = json.loads((tmp_path / "int8" / "hf_quant_config.json").read_text())
    layers = layers["quantization"]["quantized_layers"]
    for i, name in LAYER_FORMATS.items():
        group_size = GGML_FORMAT_REGISTRY[name].int8_group_size
        assert layers[f"model.layers.{i}.mlp.experts"] == {
            "quant_algo": "INT8_PB_WO",
            "group_size": group_size,
        }
        for layer in experts[i]:
            assert after[f"{layer}.weight"].dtype == torch.int8


@pytest.mark.parametrize("mixed", [False, True], ids=["compressed-tensors", "modelopt"])
def test_a_deduplicated_tied_ggml_weight_converts(tmp_path, mixed):
    # Export keeps a tied alias's config entry but drops its copy of the weight.
    alias, canonical = "model.layers.0.mlp.up_proj", "model.layers.0.mlp.gate_proj"
    model, _ = quantize_tiny_llama(
        tmp_path,
        extra_quant_cfg=FP8_ATTENTION if mixed else (),
        tied_weights={f"{alias}.weight": f"{canonical}.weight"},
    )
    export_hf_checkpoint(model, export_dir=tmp_path / "ggml")
    assert f"{alias}.weight" not in load_file(tmp_path / "ggml" / "model.safetensors")
    exported = json.loads((tmp_path / "ggml" / "hf_quant_config.json").read_text())
    assert alias in exported["quantization"]["quantized_layers"]

    convert_ggml_to_int8.convert_ggml_export_to_int8(tmp_path / "ggml", tmp_path / "int8")

    after = load_file(tmp_path / "int8" / "model-00001-of-00001.safetensors")
    assert not [name for name, tensor in after.items() if tensor.dtype == torch.uint8]
    config = json.loads((tmp_path / "int8" / "config.json").read_text())["quantization_config"]
    if not mixed:
        assert config["quant_method"] == "compressed-tensors"
        assert after[f"{canonical}.weight_packed"].dtype == torch.int32
        return
    layers = json.loads((tmp_path / "int8" / "hf_quant_config.json").read_text())
    layers = layers["quantization"]["quantized_layers"]
    int8 = {"quant_algo": "INT8_PB_WO", "group_size": 32}
    assert layers[alias] == layers[canonical] == int8
