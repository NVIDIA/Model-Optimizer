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

"""Tests for the quantization of NeMo AutoModel's grouped MoE experts."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("nemo_automodel")

from _test_utils.torch.automodel_models import (
    get_routed_inputs,
    get_tiny_grouped_experts,
    reference_quantized_forward,
)

import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.plugins.nemo_automodel as automodel_plugin
from modelopt.torch.quantization.tensor_quant import fake_tensor_quant


def _int8_qdq(tensor, amax):
    """INT8 fake quantization, per output channel for a weight, per tensor for an input."""
    return fake_tensor_quant(tensor, amax, None, 8, False, True)


def test_forward_quantizes_each_expert_like_a_linear():
    torch.manual_seed(0)
    experts = get_tiny_grouped_experts()
    x, token_mask, weights, indices = get_routed_inputs(experts)
    mtq.quantize(experts, mtq.INT8_DEFAULT_CFG, lambda m: m(x, token_mask, weights, indices))

    # Max calibration: each expert's weight per output channel, each projection's input over every
    # routed row.
    gate_up, down = experts.gate_and_up_projs.detach(), experts.down_projs.detach()
    for e in range(experts.n_routed_experts):
        torch.testing.assert_close(
            experts.gate_up_proj_weight_quantizers[e].amax, gate_up[e].abs().amax(0)[:, None]
        )
        torch.testing.assert_close(
            experts.down_proj_weight_quantizers[e].amax, down[e].abs().amax(0)[:, None]
        )
    assert experts.gate_up_proj_input_quantizer.amax == x.abs().amax()
    routed = torch.einsum("th,ehi->tei", x, gate_up)[torch.arange(len(x))[:, None], indices]
    gate, up = routed.chunk(2, dim=-1)
    torch.testing.assert_close(
        experts.down_proj_input_quantizer.amax, (F.silu(gate) * up).abs().amax()
    )

    with torch.no_grad():
        out = experts(x, token_mask, weights, indices)
        expected = reference_quantized_forward(experts, x, weights, indices, _int8_qdq)
        torch.testing.assert_close(out, expected)


def test_backward_recomputes_fake_quantized_weights(monkeypatch):
    torch.manual_seed(0)
    experts = get_tiny_grouped_experts()
    x, token_mask, weights, indices = get_routed_inputs(experts)
    mtq.quantize(experts, mtq.INT8_DEFAULT_CFG, lambda m: m(x, token_mask, weights, indices))
    weight_shapes = {w.shape for w in experts.parameters()}

    def saved_and_grads():
        inputs = x.clone().requires_grad_()
        experts.zero_grad()
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            out = experts(inputs, token_mask, weights, indices)
        out.square().sum().backward()
        grads = [inputs.grad, experts.gate_and_up_projs.grad, experts.down_projs.grad]
        return [t for t in saved if t.shape in weight_shapes], grads

    saved, grads = saved_and_grads()
    # The weights are kept for backward, not a fake-quantized copy of them.
    assert {t.data_ptr() for t in saved} <= {w.data_ptr() for w in experts.parameters()}

    monkeypatch.setattr(automodel_plugin, "_is_plain_fake_quant", lambda q: False)
    _, expected = saved_and_grads()
    for grad, ref in zip(grads, expected, strict=True):
        torch.testing.assert_close(grad, ref)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"experts_backend": "torch"}, NotImplementedError),
        ({"apply_router_weight_after_down": False}, ValueError),
    ],
)
def test_unsupported_forward_is_refused(kwargs, error):
    experts = get_tiny_grouped_experts(**kwargs)
    inputs = get_routed_inputs(experts)
    mtq.quantize(experts, mtq.INT8_DEFAULT_CFG)
    with pytest.raises(error):
        experts(*inputs)
