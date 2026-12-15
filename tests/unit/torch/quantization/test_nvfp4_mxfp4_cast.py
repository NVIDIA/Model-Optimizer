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

"""The ``mxfp4_cast`` calibration algorithm: MXFP4 values through calibration and export."""

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

import modelopt.torch.quantization as mtq
from modelopt.torch.export.quant_utils import QUANTIZATION_NVFP4, to_quantized_weight
from modelopt.torch.export.shard_cast_utils import (
    dequantize_mxfp4_to_bf16,
    mxfp4_kmax,
    quantize_mxfp4_to_nvfp4_lossless,
)
from modelopt.torch.quantization.config import MXFP4CastCalibConfig
from modelopt.torch.quantization.qtensor import MXFP4QTensor, NVFP4QTensor


def _config(algorithm="mxfp4_cast", weights="*weight_quantizer", **block_sizes):
    block_sizes = {-1: 16, "type": "static", "scale_bits": (4, 3), **block_sizes}
    return {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": weights, "cfg": {"num_bits": (2, 1), "block_sizes": block_sizes}},
        ],
        "algorithm": algorithm,
    }


class _Expert(nn.Module):
    """``w1`` and ``w3`` feed one fused GEMM, so they share one NVFP4 global scale."""

    def __init__(self, in_features=64):
        super().__init__()
        self.w1 = nn.Linear(in_features, 8, bias=False)
        self.w3 = nn.Linear(in_features, 8, bias=False)


def _mxfp4_expert():
    """An expert loaded from MXFP4, and each weight's packed source ``(nibbles, E8M0 scales)``."""
    torch.manual_seed(0)
    expert, sources = _Expert(), {}
    for name in ("w1", "w3"):
        weight = torch.randn(8, 64) * 0.02
        if name == "w3":
            weight[0, :32] *= 2.0**-20  # below the 2^-17 window E4M3 block scales reach
            weight[1, 32:] = 0
        packed, e8m0 = MXFP4QTensor.quantize(weight, 32)
        sources[name] = (packed._quantized_data, e8m0.reshape(8, 2))
        getattr(expert, name).weight.data = dequantize_mxfp4_to_bf16(*sources[name], "cpu")
    return expert, sources


def _dequantize(packed, scale, scale_2):
    shape = (*packed.shape[:-1], packed.shape[-1] * 2)
    return NVFP4QTensor(shape, torch.float32, packed).dequantize(
        scale=scale, double_scale=scale_2, block_sizes={-1: 16}, dtype=torch.float32
    )


@pytest.mark.parametrize(
    "algorithm",
    [
        "mxfp4_cast",
        {"method": "nvfp4_act_headroom", "weight_scale_algorithm": {"method": "mxfp4_cast"}},
    ],
)
def test_export_matches_the_streaming_converter(algorithm):
    expert, sources = _mxfp4_expert()
    mtq.quantize(expert, _config(algorithm))

    k_max = max(mxfp4_kmax(e8m0) for _, e8m0 in sources.values())
    for name, (packed, e8m0) in sources.items():
        linear = getattr(expert, name)
        quantizer = linear.weight_quantizer
        scale_2 = NVFP4QTensor.get_weights_scaling_factor_2_from_quantizer(quantizer)
        scale, _ = NVFP4QTensor.get_weights_scaling_factor_from_quantizer(
            quantizer, linear.weight, scale_2
        )
        weight = to_quantized_weight(linear.weight, scale, QUANTIZATION_NVFP4, scale_2, 16)
        ref_weight, ref_scale, ref_scale_2, _, _ = quantize_mxfp4_to_nvfp4_lossless(
            packed, e8m0, k_max, "cpu"
        )

        assert torch.equal(scale_2, ref_scale_2)
        assert torch.equal(
            _dequantize(weight, scale, scale_2), _dequantize(ref_weight, ref_scale, ref_scale_2)
        )
        # The converter keeps the checkpoint's exponents. A block whose largest code is 3 holds
        # the same values one exponent lower here, as code 6, and a zero block's scale is
        # arbitrary; every other block's scale matches.
        largest_code = torch.stack([packed & 7, (packed >> 4) & 7], -1).view(8, 2, 32).amax(-1)
        same = ((largest_code != 5) & (largest_code != 0)).repeat_interleave(2, dim=-1)
        assert torch.equal(scale.view(torch.uint8)[same], ref_scale.view(torch.uint8)[same])


def test_fused_experts_export_keeps_mxfp4_values(tmp_path):
    """Per-expert quantizers on one 3-D weight, exported under the checkpoint's own names."""
    pytest.importorskip("transformers")
    from _test_utils.torch.transformers_models import get_tiny_mixtral
    from safetensors.torch import load_file

    from modelopt.torch.export import export_hf_checkpoint

    model = get_tiny_mixtral(hidden_size=64, intermediate_size=32)
    sources = []
    with torch.no_grad():
        for layer in model.model.layers:
            for param in layer.mlp.experts.parameters():
                packed, e8m0 = MXFP4QTensor.quantize(param.float(), 32)
                param.copy_(packed.dequantize(scale=e8m0, block_sizes={-1: 32}))
            experts = layer.mlp.experts
            sources.append(
                (experts.gate_up_proj.float().clone(), experts.down_proj.float().clone())
            )
    mtq.quantize(model, _config(weights="*experts*weight_quantizer"))
    export_hf_checkpoint(model, export_dir=tmp_path)

    exported = load_file(tmp_path / "model.safetensors")
    for layer_idx, (gate_up, down) in enumerate(sources):
        for expert in range(gate_up.shape[0]):
            gate, up = gate_up[expert].chunk(2)
            for proj, source in (("w1", gate), ("w3", up), ("w2", down[expert])):
                key = f"model.layers.{layer_idx}.block_sparse_moe.experts.{expert}.{proj}.weight"
                weight = _dequantize(*(exported[key + s] for s in ("", "_scale", "_scale_2")))
                assert torch.equal(weight, source), key


@pytest.mark.parametrize(
    ("in_features", "block_sizes", "match"),
    [(48, {}, "whole 32-element MXFP4 blocks"), (64, {"four_over_six": True}, "Four-Over-Six")],
)
def test_refuses_weights_it_cannot_cast(in_features, block_sizes, match):
    with pytest.raises(ValueError, match=match):
        mtq.quantize(_Expert(in_features), _config(**block_sizes))


def test_config_keeps_each_experts_weight_scales():
    with pytest.raises(ValidationError, match="sync_expert_weight_amax"):
        MXFP4CastCalibConfig(sync_expert_weight_amax=True)
