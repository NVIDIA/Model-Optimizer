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
"""Prepare the metadata-only reference used by the DeepSeek-V4 export commands."""

import json

import pytest
from _test_utils.examples.megatron_example_runner import _load_example_module


def _prepare():
    return _load_example_module(
        "prepare_export_reference.py", "megatron_bridge/tutorials/DeepSeek-V4-Flash-0731"
    ).prepare_export_reference


def _source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    config = {
        "model_type": "deepseek_v4",
        "num_hidden_layers": 43,
        "num_nextn_predict_layers": 1,
        "expert_dtype": "fp4",
        "quantization_config": {"quant_method": "fp8"},
    }
    weight_map = {
        "layers.0.attn.wq_b.weight": "attention.safetensors",
        "layers.0.attn.wq_b.scale": "attention.safetensors",
        "layers.0.ffn.experts.0.w2.weight": "experts.safetensors",
        "layers.0.ffn.experts.0.w2.scale": "experts.safetensors",
        "layers.0.hc_ffn_scale": "retained.safetensors",
        "layers.0.ffn.gate.tid2eid": "retained.safetensors",
        "mtp.0.hc_head_scale": "retained.safetensors",
    }
    (source / "config.json").write_text(json.dumps(config))
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 999, "format": "pt"}, "weight_map": weight_map})
    )
    (source / "tokenizer.json").write_text('{"tokenizer": "metadata"}')
    (source / "tokenizer_config.json").write_text("{}")
    (source / "modeling_deepseek.py").write_text("# Source model code.\n")
    (source / "NOTICE").write_text("Original redistribution notice.\n")
    # These intentionally invalid payloads must never be opened or copied.
    (source / "attention.safetensors").write_bytes(b"not a safetensors payload")
    (source / "pytorch_model.bin").write_bytes(b"not model weights")
    return source


@pytest.mark.parametrize("existing_empty", [False, True])
def test_prepare_weightless_reference_preserves_native_layout(tmp_path, existing_empty):
    source, output = _source(tmp_path), tmp_path / "reference"
    original = {path.name: path.read_bytes() for path in source.iterdir()}
    if existing_empty:
        output.mkdir()
    _prepare()(source, output)
    config = json.loads((output / "config.json").read_text())
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert "quantization_config" not in config
    assert config["expert_dtype"] == "bf16"
    assert config["dtype"] == config["torch_dtype"] == "bfloat16"
    assert config["num_hidden_layers"] == 43
    assert config["num_nextn_predict_layers"] == 1
    assert index["metadata"] == {"format": "pt"}
    assert index["weight_map"] == {
        "layers.0.attn.wq_b.weight": "attention.safetensors",
        "layers.0.ffn.experts.0.w2.weight": "experts.safetensors",
        "layers.0.hc_ffn_scale": "retained.safetensors",
        "layers.0.ffn.gate.tid2eid": "retained.safetensors",
        "mtp.0.hc_head_scale": "retained.safetensors",
    }
    assert {path.name for path in output.iterdir()} == {
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "modeling_deepseek.py",
        "NOTICE",
    }
    for name in ("tokenizer.json", "tokenizer_config.json", "modeling_deepseek.py", "NOTICE"):
        assert (output / name).read_bytes() == original[name]
    assert {path.name: path.read_bytes() for path in source.iterdir()} == original


@pytest.mark.parametrize("case", ["orphan-scale", "unsafe-shard", "occupied-output"])
def test_prepare_reference_refuses_before_changing_output(tmp_path, case):
    source, output = _source(tmp_path), tmp_path / "reference"
    output.mkdir()
    if case == "occupied-output":
        (output / "keep").write_bytes(b"existing result")
    else:
        index_path = source / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        if case == "orphan-scale":
            del index["weight_map"]["layers.0.attn.wq_b.weight"]
        else:
            index["weight_map"]["layers.0.attn.wq_b.weight"] = "../outside.safetensors"
        index_path.write_text(json.dumps(index))
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    with pytest.raises((ValueError, FileExistsError)):
        _prepare()(source, output)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before
