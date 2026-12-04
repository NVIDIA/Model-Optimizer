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

"""Exercise post-FC2 routing through calibration, checkpoint restore, and backward."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.torch.opt.dynamic import DynamicModule
from modelopt.torch.quantization.nn import QuantModuleRegistry
from modelopt.torch.quantization.utils.moe_router import _PostFC2RouterWeightingMixin


class _Expert(nn.Module):
    """CPU expert with Megatron's weighted-activation and deferred-bias contract."""

    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.config = SimpleNamespace(moe_apply_probs_on_input=False)
        self.linear_fc2 = nn.Linear(4, 3, bias=False, dtype=dtype)
        self.bias = nn.Parameter(torch.tensor([0.5, -1.0, 2.0], dtype=dtype))

    def forward(self, hidden, tokens_per_expert, permuted_probs, **kwargs):
        activation = hidden.relu()
        weighted = (activation * permuted_probs[:, None]).to(hidden.dtype)
        return (self.linear_fc2(weighted) + self.bias * permuted_probs[:, None]).to(
            hidden.dtype
        ), None


class _QuantExpert(_PostFC2RouterWeightingMixin, DynamicModule):
    def _setup(self):
        pass


@pytest.fixture(autouse=True)
def register_expert():
    QuantModuleRegistry.register({_Expert: "test_post_fc2_expert"})(_QuantExpert)
    yield
    QuantModuleRegistry.unregister(_Expert)


def _config(enabled):
    return {
        "moe_router_weight_after_fc2": enabled,
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {
                "quantizer_name": "*linear_fc2.input_quantizer",
                "cfg": {"num_bits": 8, "axis": None},
            },
        ],
        "algorithm": "max",
    }


def _inputs(dtype=torch.float32):
    hidden = torch.tensor([[-1, 2, 8, 0.5], [4, -2, 1, 3], [6, 2, -1, 4]], dtype=dtype)
    probs = torch.tensor([0.125, 0.75, 0.0], dtype=torch.float32)
    return hidden, torch.tensor([3]), probs


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fc2_calibration_and_qad_restore(tmp_path, enabled, dtype):
    """Collect a rather than p*a, and preserve that choice and router gradients on restore."""
    model = nn.Sequential(_Expert(dtype))
    hidden, counts, probs = _inputs(dtype)
    mtq.quantize(model, _config(enabled), lambda m: m[0](hidden, counts, probs))
    activation = hidden.relu()
    expected_input = activation if enabled else (activation * probs[:, None]).to(dtype)
    torch.testing.assert_close(
        model[0].linear_fc2.input_quantizer.amax.float(), expected_input.abs().max().float()
    )
    checkpoint = tmp_path / "ptq.pth"
    mto.save(model, checkpoint)
    # Distributed Megatron restore first loads common state without quantizer metadata.
    common = copy.deepcopy(mto.modelopt_state(model))
    for _, state in common["modelopt_state_dict"]:
        state["metadata"].pop("quantizer_state", None)
        if not enabled:
            # Checkpoints predating this option must retain native weighting.
            state["config"].pop("moe_router_weight_after_fc2", None)
    common_restored = mto.restore_from_modelopt_state(nn.Sequential(_Expert(dtype)), common)
    assert common_restored[0]._modelopt_router_weight_after_fc2 == enabled
    restored = mto.restore(nn.Sequential(_Expert(dtype)), checkpoint)
    # This is the QAD student's real fake-quantized forward, with gradients to p and W.
    p = probs.clone().requires_grad_()
    output, bias = restored[0](hidden, counts, p)
    assert bias is None
    quantizer = restored[0].linear_fc2.input_quantizer
    quantized = quantizer(expected_input)
    reference = F.linear(quantized, restored[0].linear_fc2.weight)
    if enabled:
        reference = reference + restored[0].bias
        reference = (reference * p[:, None]).to(dtype)
    else:
        reference = (reference + restored[0].bias * p[:, None]).to(dtype)
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    if enabled:
        output.float().sum().backward()
        expected_dp = F.linear(quantized, restored[0].linear_fc2.weight) + restored[0].bias
        torch.testing.assert_close(p.grad, expected_dp.float().sum(-1), rtol=0.02, atol=0.02)
        assert restored[0].linear_fc2.weight.grad.abs().sum() > 0
        assert restored[0].bias.grad.abs().sum() > 0
        # Zero-probability rows contribute neither output nor weight/bias gradients.
        torch.testing.assert_close(output[-1], torch.zeros_like(output[-1]))


@pytest.mark.parametrize("conflict", ["moe_apply_probs_on_input", "_with_fused_impl"])
def test_post_fc2_rejects_incompatible_execution(conflict):
    model = nn.Sequential(_Expert())
    target = model[0].config if conflict == "moe_apply_probs_on_input" else model[0]
    setattr(target, conflict, True)
    with pytest.raises(ValueError, match="moe_router_weight_after_fc2"):
        mtq.quantize(model, _config(True), lambda m: m[0](*_inputs()))
    assert type(model[0]) is _Expert
    assert type(model[0].linear_fc2) is nn.Linear


def test_post_fc2_rejects_zero_copy_buffers():
    model = nn.Sequential(_Expert())
    mtq.quantize(model, _config(True), lambda m: m[0](*_inputs()))
    with pytest.raises(ValueError, match="zero-copy"):
        model[0](*_inputs(), output_buffer=torch.empty(3, 3))
