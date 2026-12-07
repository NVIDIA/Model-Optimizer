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
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.torch.opt.dynamic import DynamicModule
from modelopt.torch.quantization.nn import QuantModuleRegistry
from modelopt.torch.quantization.utils.layerwise_calib import LayerActivationCollector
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


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 3)

    def forward(self, x):
        return self.linear(x)


class _QuantMLP(DynamicModule):
    def _setup(self):
        pass


class _ExpertModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Expert()])

    def forward(self, hidden, counts, probs):
        return self.layers[0](hidden, counts, probs)


@pytest.fixture(autouse=True)
def register_expert():
    QuantModuleRegistry.register({_Expert: "test_post_fc2_expert"})(_QuantExpert)
    QuantModuleRegistry.register({_MLP: "test_post_fc2_mlp"})(_QuantMLP)
    yield
    QuantModuleRegistry.unregister(_MLP)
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
    saved_state = copy.deepcopy(mto.modelopt_state(model))
    for _, state in saved_state["modelopt_state_dict"]:
        if not enabled:
            # Legacy QAD checkpoints contain weights and scales, but no placement setting.
            state["config"].pop("moe_router_weight_after_fc2", None)
    if not enabled:
        torch.save(
            {"modelopt_state": saved_state, "model_state_dict": model.state_dict()}, checkpoint
        )
    # Distributed Megatron restore first loads common state without quantizer metadata.
    common = copy.deepcopy(saved_state)
    for _, state in common["modelopt_state_dict"]:
        state["metadata"].pop("quantizer_state", None)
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
    output.float().sum().backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()
    assert restored[0].linear_fc2.weight.grad.abs().sum() > 0
    assert restored[0].bias.grad.abs().sum() > 0
    if enabled:
        expected_dp = F.linear(quantized, restored[0].linear_fc2.weight) + restored[0].bias
        torch.testing.assert_close(p.grad, expected_dp.float().sum(-1), rtol=0.02, atol=0.02)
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


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("requested", [None, False, True])
@pytest.mark.parametrize("config_class", [dict, mtq.QuantizeConfig])
def test_restored_model_recalibration(tmp_path, enabled, requested, config_class):
    # The ordinary MLP inherits its native forward after conversion, as Megatron MLPs do.
    model = nn.Sequential(_Expert(), _MLP())
    mtq.quantize(model, _config(enabled), lambda m: m[0](*_inputs()))
    checkpoint = tmp_path / "ptq.pth"
    mto.save(model, checkpoint)
    restored = mto.restore(nn.Sequential(_Expert(), _MLP()), checkpoint)
    config = _config(requested)
    if requested is None:
        del config["moe_router_weight_after_fc2"]
    config = config_class(**config)
    if requested is not None and requested != enabled:
        config["quant_cfg"] = [{"quantizer_name": "*", "enable": False}]
        amax = restored[0].linear_fc2.input_quantizer.amax.clone()

        def unexpected_calibration(model):
            pytest.fail("A placement mismatch must fail before calibration")

        with pytest.raises(ValueError, match="moe_router_weight_after_fc2"):
            mtq.quantize(restored, config, unexpected_calibration)
        assert restored[0].linear_fc2.input_quantizer.is_enabled
        torch.testing.assert_close(restored[0].linear_fc2.input_quantizer.amax, amax)
    else:
        mtq.quantize(restored, config, lambda m: m[0](*_inputs()))
        hidden, _, probs = _inputs()
        expected = hidden.relu() if enabled else hidden.relu() * probs[:, None]
        torch.testing.assert_close(
            restored[0].linear_fc2.input_quantizer.amax, expected.abs().max()
        )
    assert restored[0]._modelopt_router_weight_after_fc2 == enabled
    mto.save(restored, checkpoint)
    resumed = mto.restore(nn.Sequential(_Expert(), _MLP()), checkpoint)
    assert resumed[0]._modelopt_router_weight_after_fc2 == enabled


@pytest.mark.parametrize("requested", [False, True])
def test_staged_expert_router_placement(requested):
    hidden, counts, probs = _inputs()
    model = nn.Sequential(nn.Linear(4, 3, bias=False))
    config = _config(False)
    config["quant_cfg"][1]["quantizer_name"] = "*input_quantizer"
    mtq.quantize(model, config, lambda m: m(hidden))
    expert = _Expert()
    expert.linear_fc2 = model[0]
    model[0] = expert
    quantizer = expert.linear_fc2.input_quantizer
    amax = quantizer.amax.clone()
    config = _config(requested)
    if requested:
        config["quant_cfg"] = [{"quantizer_name": "*", "enable": False}]

        def unexpected_calibration(model):
            pytest.fail("An unconverted expert must be rejected before calibration")

        with pytest.raises(ValueError, match="moe_router_weight_after_fc2"):
            mtq.quantize(model, config, unexpected_calibration)
        assert quantizer.is_enabled
        torch.testing.assert_close(quantizer.amax, amax)
    else:
        mtq.quantize(model, config, lambda m: m[0](hidden, counts, probs))
        torch.testing.assert_close(quantizer.amax, (hidden.relu() * probs[:, None]).abs().max())
    assert type(model[0]) is _Expert


@pytest.mark.parametrize("enabled", [None, False, True])
def test_layerwise_checkpoint_rejects_router_placement_change(tmp_path, monkeypatch, enabled):
    monkeypatch.setattr(
        LayerActivationCollector,
        "_decoder_layer_support",
        [(lambda m: isinstance(m, _ExpertModel), lambda m: m.layers)],
    )
    config = _config(bool(enabled))
    config["algorithm"] = {
        "method": "max",
        "layerwise": {"enable": True, "checkpoint_dir": str(tmp_path)},
    }
    model = _ExpertModel()
    mtq.quantize(model, config, lambda m: m(*_inputs()))
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if enabled is None:
        manifest.pop("moe_router_weight_after_fc2", None)
        manifest_path.write_text(json.dumps(manifest))
    before = manifest_path.read_bytes()
    config["moe_router_weight_after_fc2"] = not enabled
    with pytest.raises(ValueError, match="moe_router_weight_after_fc2"):
        mtq.quantize(_ExpertModel(), config, lambda m: m(*_inputs()))
    assert manifest_path.read_bytes() == before
