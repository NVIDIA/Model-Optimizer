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

"""NVFP4 fake quant of NeMo AutoModel's grouped MoE experts."""

import pytest
import torch

pytest.importorskip("nemo_automodel")

from _test_utils.torch.automodel_models import (
    get_routed_inputs,
    get_tiny_grouped_experts,
    reference_quantized_forward,
)

import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.plugins.nemo_automodel as automodel_plugin
from modelopt.torch.quantization import tensor_quant
from modelopt.torch.quantization.qtensor import NVFP4QTensor

pytestmark = pytest.mark.skipif(
    not hasattr(tensor_quant.triton_kernel, "fp4_fake_quant_block"),
    reason="fp4_fake_quant_block requires compute >= 8.9",
)


def _nvfp4_qdq(tensor, amax):
    """NVFP4 fake quantization with dynamic block-16 scales and the global scale of ``amax``."""
    quantized, scale, scale_2 = NVFP4QTensor.quantize(tensor, 16, None, amax.float() / (6 * 448))
    return quantized.dequantize(
        scale=scale, double_scale=scale_2, block_sizes={-1: 16}, dtype=tensor.dtype
    )


def test_nvfp4_forward_matches_per_expert_reference(monkeypatch):
    torch.manual_seed(0)
    experts = get_tiny_grouped_experts(
        num_experts=8, hidden=128, inter=64, dtype=torch.bfloat16, device="cuda"
    )
    x, token_mask, weights, indices = get_routed_inputs(experts, num_tokens=64)
    mtq.quantize(experts, mtq.NVFP4_DEFAULT_CFG, lambda m: m(x, token_mask, weights, indices))

    stacked = []
    try_stacked_fake_quant = automodel_plugin._try_stacked_fake_quant

    def spy(*args):
        stacked.append(try_stacked_fake_quant(*args))
        return stacked[-1]

    monkeypatch.setattr(automodel_plugin, "_try_stacked_fake_quant", spy)
    with torch.no_grad():
        out = experts(x, token_mask, weights, indices)
    # Both projections fake-quantize every expert in one kernel launch.
    assert len(stacked) == 2 and all(s is not None for s in stacked)

    expected = reference_quantized_forward(experts, x, weights, indices, _nvfp4_qdq)
    # The grouped and per-token GEMMs round differently, which moves a few values of the down
    # projection's input across an FP4 boundary (about 2% here); blocks along the wrong axis give 25%.
    assert (out - expected).float().norm() / expected.float().norm() < 5e-2


def test_nvfp4_recomputed_backward_matches_saved_weights(monkeypatch):
    torch.manual_seed(0)
    experts = get_tiny_grouped_experts(
        num_experts=8, hidden=128, inter=64, dtype=torch.bfloat16, device="cuda"
    )
    x, token_mask, weights, indices = get_routed_inputs(experts, num_tokens=64)
    mtq.quantize(experts, mtq.NVFP4_DEFAULT_CFG, lambda m: m(x, token_mask, weights, indices))

    def grads():
        inputs = x.clone().requires_grad_()
        experts.zero_grad()
        experts(inputs, token_mask, weights, indices).float().square().sum().backward()
        return [inputs.grad, experts.gate_and_up_projs.grad, experts.down_projs.grad]

    recomputed = grads()
    monkeypatch.setattr(automodel_plugin, "_is_plain_fake_quant", lambda q: False)
    for grad, expected in zip(recomputed, grads(), strict=True):
        torch.testing.assert_close(grad, expected)
