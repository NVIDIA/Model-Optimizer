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

import copy

import pytest
import torch

pytest.importorskip("nemo_automodel")

from _test_utils.torch.automodel_models import (
    get_routed_inputs,
    get_tiny_grouped_experts,
    reference_quantized_forward,
    repack_with_halved_block_scales,
)

import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.plugins.nemo_automodel as automodel_plugin
from modelopt.torch.quantization import tensor_quant
from modelopt.torch.quantization.plugins.nemo_automodel import (
    export_hf_experts,
    load_nvfp4_expert_scales,
)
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


@pytest.mark.parametrize("fixed", [False, True], ids=["dynamic", "checkpoint"])
def test_nvfp4_recomputed_backward_matches_saved_weights(monkeypatch, fixed):
    torch.manual_seed(0)
    experts = get_tiny_grouped_experts(
        num_experts=8, hidden=128, inter=64, dtype=torch.bfloat16, device="cuda"
    )
    x, token_mask, weights, indices = get_routed_inputs(experts, num_tokens=64)
    mtq.quantize(experts, mtq.NVFP4_DEFAULT_CFG, lambda m: m(x, token_mask, weights, indices))

    if fixed:
        checkpoint = repack_with_halved_block_scales(
            experts, export_hf_experts(experts, "experts"), "experts"
        )
        load_nvfp4_expert_scales(experts, checkpoint, "experts")

    upstream = torch.randn_like(x)

    def step(model):
        inputs = x.clone().requires_grad_()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
        output = model(inputs, token_mask, weights, indices)
        output.backward(upstream)
        params = (model.gate_and_up_projs, model.down_projs)
        before = [p.detach().clone() for p in params]
        optimizer.step()
        updates = [p.detach() - old for p, old in zip(params, before, strict=True)]
        assert all(update.any() for update in updates)
        return output.detach(), inputs.grad, *(p.grad for p in params), *updates

    recomputed = step(copy.deepcopy(experts))
    monkeypatch.setattr(automodel_plugin, "_is_plain_fake_quant", lambda q, **_: False)
    torch.testing.assert_close(recomputed, step(experts))


def test_nvfp4_checkpoint_block_scales_stay_fixed_in_training(monkeypatch):
    torch.manual_seed(0)
    experts = get_tiny_grouped_experts(
        num_experts=8, hidden=128, inter=64, dtype=torch.bfloat16, device="cuda"
    )
    student = copy.deepcopy(experts)
    inputs = get_routed_inputs(experts, num_tokens=64)
    mtq.quantize(experts, mtq.NVFP4_DEFAULT_CFG, lambda m: m(*inputs))
    prefix = "experts"
    checkpoint = repack_with_halved_block_scales(
        experts, export_hf_experts(experts, prefix), prefix
    )
    mtq.quantize(student, mtq.NVFP4_DEFAULT_CFG)
    load_nvfp4_expert_scales(student, checkpoint, prefix)
    initial = export_hf_experts(student, prefix)
    for key, tensor in checkpoint.items():
        if key.endswith((".weight_scale_2", ".input_scale")):
            # The FP32 multiplier makes one round trip through ModelOpt's amax representation.
            torch.testing.assert_close(
                initial[key], tensor, rtol=torch.finfo(torch.float32).eps, atol=0, msg=key
            )
        elif key.endswith(".weight_scale"):
            assert torch.equal(initial[key], tensor), key

    # Inspect the stacked weights actually used by the student forward, in [expert, out, in].
    stacked = []
    try_stacked = automodel_plugin._try_stacked_fixed_nvfp4
    monkeypatch.setattr(
        automodel_plugin,
        "_try_stacked_fixed_nvfp4",
        lambda *args: stacked.append(try_stacked(*args)) or stacked[-1],
    )
    optimizer = torch.optim.SGD(student.parameters(), lr=1e-2)
    output = student(*inputs)
    assert len(stacked) == 2 and all(s is not None for s in stacked)
    for quantized, master, quantizers, names in (
        (
            stacked[0],
            student.gate_and_up_projs,
            student.gate_up_proj_weight_quantizers,
            ("gate", "up"),
        ),
        (stacked[1], student.down_projs, student.down_proj_weight_quantizers, ("down",)),
    ):
        for e, weight in enumerate(quantized):
            source_weight = master[e].detach().T.contiguous()
            assert torch.equal(weight, quantizers[e](source_weight))
            for name, part, source in zip(
                names, weight.chunk(len(names)), source_weight.chunk(len(names)), strict=True
            ):
                key = f"{prefix}.{e}.{name}_proj."
                # Even one FP32 rounding step can change a code on an FP4 boundary.
                scale_2 = initial[key + "weight_scale_2"]
                packed, _, _ = NVFP4QTensor.quantize(
                    source.contiguous(), 16, checkpoint[key + "weight_scale"], scale_2
                )
                assert torch.equal(initial[key + "weight"], packed._quantized_data), key
                served = packed.dequantize(
                    scale=checkpoint[key + "weight_scale"],
                    double_scale=scale_2,
                    block_sizes={-1: 16},
                    dtype=part.dtype,
                )
                # Static QDQ and export compute FP32 reciprocals in different orders.
                # Only a weight on an E2M1 rounding boundary may choose a different code.
                scale = checkpoint[key + "weight_scale"].float() * scale_2
                normalized = source.float().abs() / scale.repeat_interleave(16, dim=-1)
                bounds = NVFP4QTensor.get_e2m1_bounds(source.device)
                on_boundary = torch.isclose(
                    normalized[..., None], bounds, rtol=4 * torch.finfo(torch.float32).eps, atol=0
                ).any(-1)
                assert torch.all((part == served) | on_boundary), key
    # Backward recomputes both projections. Training moves the weights but not the scales.
    stacked.clear()
    before = student.down_projs.detach().clone()
    output.float().square().sum().backward()
    assert len(stacked) == 2 and all(s is not None for s in stacked)
    optimizer.step()
    assert not torch.equal(student.down_projs, before)
    trained = export_hf_experts(student, prefix)
    assert not torch.equal(
        trained[f"{prefix}.0.down_proj.weight"], initial[f"{prefix}.0.down_proj.weight"]
    )
    for key, tensor in initial.items():
        if not key.endswith(".weight"):
            assert torch.equal(trained[key], tensor), key
