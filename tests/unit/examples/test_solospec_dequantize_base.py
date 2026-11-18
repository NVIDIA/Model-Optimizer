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

"""CPU tests of ``examples/speculative_decoding/solospec_tools/dequantize_base.py``."""

import json

import pytest
import torch
from _test_utils.torch.speculative.solospec import load_solospec_tool
from safetensors.torch import load_file, save_file

from modelopt.torch.quantization.qtensor import NVFP4QTensor

dequantize_base = load_solospec_tool("dequantize_base")

_ATTENTION = "model.layers.0.self_attn"
_EXPERTS = "model.layers.0.mlp.experts"
_NUM_EXPERTS, _HIDDEN, _INTERMEDIATE = 3, 32, 16


def _save(path, shards, files):
    path.mkdir()
    weight_map = {}
    for name, tensors in shards.items():
        save_file(tensors, path / name)
        weight_map.update(dict.fromkeys(tensors, name))
    index = {"metadata": {}, "weight_map": weight_map}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    for name in files:
        (path / name).write_text(f"{path.name}/{name}")


def _nvfp4(weight):
    """ModelOpt's NVFP4 tensors of a weight, and their value as NVFP4QTensor dequantizes it."""
    qtensor, scale, scale_2 = NVFP4QTensor.quantize(weight, 16)
    value = qtensor.dequantize(
        dtype=torch.float32, scale=scale, double_scale=scale_2, block_sizes={-1: 16}
    )
    tensors = {"weight": qtensor._quantized_data, "weight_scale": scale, "weight_scale_2": scale_2}
    return tensors, value.bfloat16()


def _fp8(weight):
    """ModelOpt's per-tensor FP8 tensors of a weight, and their value: value x scale."""
    scale = torch.tensor(0.0123456)  # needs FP32, as a computed scale does
    quantized = (weight.float() / scale).to(torch.float8_e4m3fn)
    return {"weight": quantized, "weight_scale": scale}, (quantized.float() * scale).bfloat16()


def _checkpoints():
    """A BF16 base in two shards, a ModelOpt checkpoint of it, and the values of the dequantized base.

    The ModelOpt checkpoint stores layer 0's experts (per expert) and the head in NVFP4, q_proj in
    per-tensor FP8 and the rest unquantized (an FP32 bias, an MTP layer's fused experts as Qwen3.6's
    does), next to activation and KV-cache scales."""
    torch.manual_seed(0)
    experts = {
        f"{_EXPERTS}.gate_up_proj": torch.randn(_NUM_EXPERTS, 2 * _INTERMEDIATE, _HIDDEN),
        f"{_EXPERTS}.down_proj": torch.randn(_NUM_EXPERTS, _HIDDEN, _INTERMEDIATE),
    }
    others = {
        "model.embed_tokens.weight": torch.randn(64, _HIDDEN),
        f"{_ATTENTION}.q_proj.weight": torch.randn(_HIDDEN, _HIDDEN),
        f"{_ATTENTION}.k_proj.weight": torch.randn(_HIDDEN, _HIDDEN),
        "lm_head.weight": torch.randn(64, _HIDDEN),
        "mtp.layers.0.mlp.experts.down_proj": torch.randn(_NUM_EXPERTS, _HIDDEN, _INTERMEDIATE),
    }
    base_shards = {
        "model-00001-of-00002.safetensors": {
            **{k: v.bfloat16() for k, v in others.items()},
            "model.layers.0.mlp.gate.e_score_correction_bias": torch.randn(_NUM_EXPERTS),
        },
        "model-00002-of-00002.safetensors": {k: v.bfloat16() for k, v in experts.items()},
    }
    base = {k: v for tensors in base_shards.values() for k, v in tensors.items()}

    expected = dict(base)
    replaced = (f"{_ATTENTION}.q_proj", "lm_head", _EXPERTS)  # quantized below
    quantized = {k: v for k, v in base.items() if not k.startswith(replaced)}
    quantized[f"{_ATTENTION}.k_proj.k_scale"] = torch.tensor(1.0)
    quantized[f"{_ATTENTION}.q_proj.input_scale"] = torch.tensor(1.0)
    for key, quantize in [(f"{_ATTENTION}.q_proj", _fp8), ("lm_head", _nvfp4)]:
        tensors, expected[f"{key}.weight"] = quantize(base[f"{key}.weight"])
        quantized.update({f"{key}.{name}": tensor for name, tensor in tensors.items()})
    for fused, names in [("gate_up_proj", ["gate_proj", "up_proj"]), ("down_proj", ["down_proj"])]:
        values = []
        for e, weights in enumerate(base[f"{_EXPERTS}.{fused}"]):
            for name, weight in zip(names, weights.chunk(len(names))):  # gate rows before up rows
                tensors, value = _nvfp4(weight.contiguous())
                quantized.update({f"{_EXPERTS}.{e}.{name}.{n}": t for n, t in tensors.items()})
                values.append(value)
        expected[f"{_EXPERTS}.{fused}"] = torch.cat(values).view_as(base[f"{_EXPERTS}.{fused}"])
    return base_shards, quantized, expected


def _run(tmp_path, base_shards, quantized):
    _save(tmp_path / "base", base_shards, ["config.json", "tokenizer.json"])
    quantized_files = ["config.json", "hf_quant_config.json"]
    _save(tmp_path / "quantized", {"model.safetensors": quantized}, quantized_files)
    dequantize_base.main([f"--{d}={tmp_path / d}" for d in ("base", "quantized", "output")])
    return tmp_path / "output"


def test_dequantizes_into_the_base_layout_bit_for_bit(tmp_path):
    base_shards, quantized, expected = _checkpoints()
    output = _run(tmp_path, base_shards, quantized)

    for name, base_tensors in base_shards.items():
        written = load_file(output / name)
        assert written.keys() == base_tensors.keys()
        for key, tensor in written.items():  # bitwise, so in the base's dtype too
            assert torch.equal(tensor.view(torch.uint8), expected[key].view(torch.uint8)), key
    files = {p.name for p in output.iterdir()} - set(base_shards)
    assert files == {"config.json", "tokenizer.json", "model.safetensors.index.json"}
    for name in ["config.json", "model.safetensors.index.json"]:  # the base's
        assert (output / name).read_text() == (tmp_path / "base" / name).read_text()


def test_scales_nvfp4_values_by_the_product_of_their_scales(tmp_path):
    """E2M1 value x (block scale x global scale), as NVFP4QTensor computes it."""
    value, scale, scale_2 = 1.5, torch.tensor(0.017578125), torch.tensor(0.0009652596199885011)
    expected = (value * (scale * scale_2)).bfloat16()
    assert expected != (value * scale * scale_2).bfloat16()
    base = {"model.safetensors": {"lm_head.weight": torch.ones(1, 16, dtype=torch.bfloat16)}}
    quantized = {
        "lm_head.weight": torch.full((1, 8), 0x33, dtype=torch.uint8),  # every value 1.5
        "lm_head.weight_scale": scale.reshape(1, 1).to(torch.float8_e4m3fn),
        "lm_head.weight_scale_2": scale_2,
    }
    written = load_file(_run(tmp_path, base, quantized) / "model.safetensors")["lm_head.weight"]
    assert torch.equal(written, expected.expand(1, 16))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("unquantized differs", "holds other values of, 1 tensors"),
        ("weight without base tensor", "fill no --base tensor"),
        ("per-channel FP8", "NVFP4 and per-tensor FP8 only"),
        ("NVFP4 with 32-value blocks", "NVFP4 and per-tensor FP8 only"),
    ],
)
def test_refuses_a_mismatched_or_unsupported_checkpoint(tmp_path, change, message):
    base_shards, quantized, _ = _checkpoints()
    if change == "unquantized differs":
        quantized["model.embed_tokens.weight"] = quantized["model.embed_tokens.weight"] + 1
    elif change == "weight without base tensor":
        for name in ["weight", "weight_scale", "weight_scale_2"]:
            quantized[f"model.extra_proj.{name}"] = quantized[f"lm_head.{name}"].clone()
    elif change == "per-channel FP8":
        quantized[f"{_ATTENTION}.q_proj.weight_scale"] = torch.ones(_HIDDEN)
    else:  # NVFP4 with 32-value blocks
        quantized["lm_head.weight_scale"] = quantized["lm_head.weight_scale"][:, ::2].contiguous()
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, base_shards, quantized)
    assert not (tmp_path / "output").exists()
