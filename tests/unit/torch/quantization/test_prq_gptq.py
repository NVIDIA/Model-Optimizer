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
"""GPTQ for PRQ weights: the codes it pins and the error they leave."""

import copy

import pytest
import torch

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.prq import decode_weight, pack_weight, pinned_encoding

BLOCK = 16


def _config(algorithm, fmt="prq3"):
    return {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {
                "quantizer_name": "*weight_quantizer",
                "cfg": {
                    "num_bits": fmt,
                    "block_sizes": {-1: BLOCK, "type": "dynamic"},
                    "backend": "prq",
                },
                "enable": True,
            },
        ],
        "algorithm": algorithm,
    }


def _inputs(dtype):
    generator = torch.Generator().manual_seed(0)
    return (
        torch.randn(256, 64, generator=generator) @ torch.randn(64, 64, generator=generator)
    ).to(dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fmt", ["prq3", "prq2"])
def test_gptq_pins_codes_that_decode_to_the_weight_and_lower_the_output_error(fmt, dtype):
    torch.manual_seed(0)
    original = torch.nn.Linear(64, 8, bias=False, dtype=dtype)
    plain, model = copy.deepcopy(original), copy.deepcopy(original)
    inputs = _inputs(dtype)
    gptq = {"method": "gptq", "block_size": 32, "perc_damp": 0.01}

    mtq.quantize(plain, _config("max", fmt), forward_loop=lambda m: m(inputs))
    mtq.quantize(model, _config(gptq, fmt), forward_loop=lambda m: m(inputs))

    def decoded(packed):
        return decode_weight(**packed, fmt=fmt, in_features=64).to(dtype)

    pinned = pinned_encoding(model.weight_quantizer, model.weight)
    assert pinned is not None
    assert torch.equal(decoded(pinned), model.weight)
    assert torch.equal(model.weight_quantizer(model.weight), model.weight)
    assert torch.equal(decoded(pack_weight(model.weight, model.weight_quantizer)), model.weight)

    def output_error(weight):
        return ((weight.float() - original.weight.float()) @ inputs.float().T).square().sum()

    assert output_error(model.weight) < output_error(plain.weight_quantizer(plain.weight))


def test_gptq_rejects_a_block_size_that_splits_a_scale_block():
    model = torch.nn.Linear(64, 8, bias=False)
    inputs = _inputs(torch.float32)
    gptq = {"method": "gptq", "block_size": BLOCK // 2, "perc_damp": 0.01}

    with pytest.raises(ValueError, match="multiple of the PRQ scale block"):
        mtq.quantize(model, _config(gptq), forward_loop=lambda m: m(inputs))


@pytest.mark.parametrize(
    "options",
    [
        {"constant_amax": 0.05},
        {"use_constant_amax": True},
        {"backend_extra_args": {"sign_scale": False}},
    ],
)
def test_gptq_configured_range_survives_cache_loss_and_restore(options):
    torch.manual_seed(0)
    model = torch.nn.Linear(64, 8, bias=False, dtype=torch.bfloat16)
    cfg = _config({"method": "gptq", "block_size": 32})
    cfg["quant_cfg"][1]["cfg"].update(options)
    mtq.quantize(model, cfg, forward_loop=lambda m: m(_inputs(torch.bfloat16)))
    q = model.weight_quantizer
    original = pinned_encoding(q, model.weight)
    assert original is not None
    q._quantizer_cache = None
    model.to("cpu")
    restored = copy.deepcopy(q)
    restored._reset_pytorch_state_from_metadata(q._get_pytorch_state_metadata())
    restored.load_state_dict(q.state_dict())
    packed = pack_weight(model.weight, restored)
    assert pinned_encoding(restored, model.weight) is not None
    for key, tensor in original.items():
        assert torch.equal(
            tensor.reshape(-1).view(torch.uint8), packed[key].reshape(-1).view(torch.uint8)
        )
    assert torch.equal(decode_weight(**packed, fmt="prq3", in_features=64).bfloat16(), model.weight)
    assert pinned_encoding(restored, model.weight + 1) is None


def test_gptq_fused_export_preserves_both_projections():
    from modelopt.torch.export.quant_utils import preprocess_linear_fusion

    torch.manual_seed(0)
    model = torch.nn.Module()
    model.mlp = torch.nn.ModuleDict(
        {name: torch.nn.Linear(64, 8, bias=False) for name in ("gate_proj", "up_proj")}
    )
    model.mlp.up_proj.weight.data.mul_(4)
    inputs = _inputs(torch.float32)
    mtq.quantize(
        model,
        _config({"method": "gptq", "block_size": 32}),
        forward_loop=lambda m: (m.mlp.gate_proj(inputs), m.mlp.up_proj(inputs)),
    )
    layers = [model.mlp.gate_proj, model.mlp.up_proj]
    before = [pinned_encoding(layer.weight_quantizer, layer.weight) for layer in layers]
    assert torch.equal(before[0]["weight_scale_2"], before[1]["weight_scale_2"])
    preprocess_linear_fusion(layers)
    for layer, pin in zip(layers, before):
        packed = pack_weight(layer.weight, layer.weight_quantizer)
        assert torch.equal(packed["weight"], pin["weight"])
        assert torch.equal(decode_weight(**packed, fmt="prq3", in_features=64), layer.weight)


def test_gptq_rejects_static_layout_before_updating_weights():
    model = torch.nn.Linear(64, 8, bias=False)
    original = model.weight.detach().clone()
    cfg = _config({"method": "gptq", "block_size": 32})
    cfg["quant_cfg"][1]["cfg"]["block_sizes"]["type"] = "static"
    with pytest.raises(ValueError, match="dynamic last-axis"):
        mtq.quantize(model, cfg, forward_loop=lambda m: m(_inputs(torch.float32)))
    assert torch.equal(original, model.weight)
