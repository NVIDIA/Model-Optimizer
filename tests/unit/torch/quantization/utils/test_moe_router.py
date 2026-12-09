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
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from _test_utils.torch.transformers_models import get_tiny_llama
from torch import nn
from torch.nn import functional as F
from transformers import LlamaForCausalLM

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.mode as quantization_mode
from modelopt.torch.opt.dynamic import DynamicModule
from modelopt.torch.quantization.nn import QuantModuleRegistry
from modelopt.torch.quantization.utils.layerwise_calib import LayerActivationCollector
from modelopt.torch.quantization.utils.moe_router import _PostFC2RouterWeightingMixin
from modelopt.torch.utils import safe_load, safe_save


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

    @property
    def expert(self):
        return self.layers[0]


class _ExpertLM(LlamaForCausalLM):
    def __init__(self):
        super().__init__(get_tiny_llama(num_hidden_layers=1).config)
        self.expert = _Expert()
        self.projection = nn.Linear(3, self.config.hidden_size)

    def forward(self, hidden, counts, probs):
        hidden, _ = self.expert(hidden, counts, probs)
        return super().forward(inputs_embeds=self.projection(hidden).unsqueeze(0)).logits


@pytest.fixture(autouse=True)
def register_expert():
    QuantModuleRegistry.register({_Expert: "test_post_fc2_expert"})(_QuantExpert)
    QuantModuleRegistry.register({_MLP: "test_post_fc2_mlp"})(_QuantMLP)
    yield
    QuantModuleRegistry.unregister(_MLP)
    QuantModuleRegistry.unregister(_Expert)


def _config():
    return {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {
                "quantizer_name": "*linear_fc2.input_quantizer",
                "cfg": {"num_bits": 8, "axis": None},
            },
        ],
        "algorithm": "max",
    }


def _quantize(model, enabled, forward_loop, config=None):
    config = _config() if config is None else config
    if not enabled:
        # Generate pre-feature checkpoints through the real converter's restore path.
        mto.apply_mode(model, [("quantize", config)], mode_kwargs={"_post_fc2": False})
    return mtq.quantize(model, config, forward_loop)


def _inputs(dtype=torch.float32):
    hidden = torch.tensor([[-1, 2, 8, 0.5], [4, -2, 1, 3], [6, 2, -1, 4]], dtype=dtype)
    probs = torch.tensor([0.125, 0.75, 0.0], dtype=torch.float32)
    return hidden, torch.tensor([3]), probs


@pytest.mark.parametrize(
    ("enabled", "layout"),
    [
        (True, "metadata"),
        (False, "metadata"),
        (False, "legacy"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fc2_calibration_and_qad_restore(tmp_path, enabled, layout, dtype):
    """Collect a rather than p*a, and preserve that choice and router gradients on restore."""
    model = nn.Sequential(_Expert(dtype))
    hidden, counts, probs = _inputs(dtype)
    _quantize(model, enabled, lambda m: m[0](hidden, counts, probs))
    activation = hidden.relu()
    expected_input = activation if enabled else (activation * probs[:, None]).to(dtype)
    torch.testing.assert_close(
        model[0].linear_fc2.input_quantizer.amax.float(), expected_input.abs().max().float()
    )
    checkpoint = tmp_path / "ptq.pth"
    mto.save(model, checkpoint)
    saved_state = copy.deepcopy(mto.modelopt_state(model))
    if layout == "legacy":
        for mode, state in saved_state["modelopt_state_dict"]:
            if mode in ("quantize", "auto_quantize"):
                state["metadata"].pop("moe_router_weight_after_fc2", None)
        torch.save(
            {"modelopt_state": saved_state, "model_state_dict": model.state_dict()}, checkpoint
        )
    # Distributed Megatron restore first loads common state without quantizer metadata.
    common = copy.deepcopy(saved_state)
    for _, state in common["modelopt_state_dict"]:
        state["metadata"].pop("quantizer_state", None)
    if enabled:
        incompatible = nn.Sequential(_Expert(dtype))
        incompatible[0].config.moe_apply_probs_on_input = True
        with pytest.raises(ValueError, match="Post-FC2 router weighting"):
            mto.restore_from_modelopt_state(incompatible, common)
        assert type(incompatible[0]) is _Expert
    common_restored = mto.restore_from_modelopt_state(nn.Sequential(_Expert(dtype)), common)
    assert common_restored[0]._modelopt_router_weight_after_fc2 == enabled
    restored = mto.restore(nn.Sequential(_Expert(dtype)), checkpoint)
    assert restored[0]._modelopt_router_weight_after_fc2 == enabled
    restored_state = mto.modelopt_state(restored)["modelopt_state_dict"][0][1]
    assert "moe_router_weight_after_fc2" not in restored_state["config"]
    assert restored_state["metadata"]["moe_router_weight_after_fc2"] == enabled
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
@pytest.mark.parametrize("expert_index", [0, 1])
def test_post_fc2_keeps_native_incompatible_execution(tmp_path, conflict, expert_index):
    def create_model():
        model = nn.Sequential(_Expert(), _Expert())
        expert = model[expert_index]
        target = expert.config if conflict == "moe_apply_probs_on_input" else expert
        setattr(target, conflict, True)
        return model

    model = create_model()
    inputs = _inputs()
    mtq.quantize(model, _config(), lambda m: [expert(*inputs) for expert in m])
    hidden, _, probs = inputs
    weighted = hidden.relu() * probs[:, None]
    for expert in model:
        assert expert._modelopt_router_weight_after_fc2 is False
        quantizer = expert.linear_fc2.input_quantizer
        torch.testing.assert_close(quantizer.amax, weighted.abs().max())
        expected = (
            F.linear(quantizer(weighted), expert.linear_fc2.weight) + expert.bias * probs[:, None]
        )
        torch.testing.assert_close(expert(*inputs)[0], expected, rtol=0, atol=0)
    state = mto.modelopt_state(model)["modelopt_state_dict"][0][1]
    assert state["metadata"]["moe_router_weight_after_fc2"] is False
    checkpoint = tmp_path / "native.pth"
    mto.save(model, checkpoint)
    restored = mto.restore(create_model(), checkpoint)
    for expert, original in zip(restored, model):
        assert expert._modelopt_router_weight_after_fc2 is False
        torch.testing.assert_close(expert(*inputs)[0], original(*inputs)[0], rtol=0, atol=0)


def test_post_fc2_rejects_zero_copy_buffers():
    model = nn.Sequential(_Expert())
    mtq.quantize(model, _config(), lambda m: m[0](*_inputs()))
    with pytest.raises(ValueError, match="zero-copy"):
        model[0](*_inputs(), output_buffer=torch.empty(3, 3))


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("config_class", [dict, mtq.QuantizeConfig])
def test_restored_model_recalibration(tmp_path, enabled, config_class):
    # The ordinary MLP inherits its native forward after conversion, as Megatron MLPs do.
    model = nn.Sequential(_Expert(), _MLP())
    _quantize(model, enabled, lambda m: m[0](*_inputs()))
    checkpoint = tmp_path / "ptq.pth"
    mto.save(model, checkpoint)
    restored = mto.restore(nn.Sequential(_Expert(), _MLP()), checkpoint)
    mtq.quantize(restored, config_class(**_config()), lambda m: m[0](*_inputs()))
    hidden, _, probs = _inputs()
    expected = hidden.relu() if enabled else hidden.relu() * probs[:, None]
    torch.testing.assert_close(restored[0].linear_fc2.input_quantizer.amax, expected.abs().max())
    assert restored[0]._modelopt_router_weight_after_fc2 == enabled
    mto.save(restored, checkpoint)
    resumed = mto.restore(nn.Sequential(_Expert(), _MLP()), checkpoint)
    assert resumed[0]._modelopt_router_weight_after_fc2 == enabled


def test_staged_expert_router_placement():
    hidden, counts, probs = _inputs()
    model = nn.Sequential(nn.Linear(4, 3, bias=False))
    config = _config()
    config["quant_cfg"][1]["quantizer_name"] = "*input_quantizer"
    mtq.quantize(model, config, lambda m: m(hidden))
    expert = _Expert()
    expert.linear_fc2 = model[0]
    model[0] = expert
    quantizer = expert.linear_fc2.input_quantizer
    amax = quantizer.amax.clone()
    config["quant_cfg"] = [{"quantizer_name": "*", "enable": False}]

    def unexpected_calibration(model):
        pytest.fail("An unconverted expert must be rejected before calibration")

    with pytest.raises(ValueError, match="moe_router_weight_after_fc2"):
        mtq.quantize(model, config, unexpected_calibration)
    assert quantizer.is_enabled
    torch.testing.assert_close(quantizer.amax, amax)
    assert type(model[0]) is _Expert


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("cost_model", ["weight", "kv_cache"])
def test_auto_quantize_router_placement_resume(tmp_path, monkeypatch, cost_model, legacy):
    model = _ExpertModel() if cost_model == "weight" else _ExpertLM()
    weights = copy.deepcopy(model.state_dict())
    checkpoint = tmp_path / "search.pth"
    forward = (lambda m, b: m(*b)[0]) if cost_model == "weight" else (lambda m, b: m(*b))
    formats = (
        [mtq.INT8_DEFAULT_CFG]
        if cost_model == "weight"
        else [
            {
                "quant_cfg": [
                    {"quantizer_name": "*[kv]_bmm_quantizer", "cfg": {"num_bits": (4, 3)}}
                ],
                "algorithm": "max",
                "effective_bits": 8.0,
            }
        ]
    )
    kwargs = {
        "constraints": {"effective_bits": 8.0, "cost_model": cost_model},
        "quantization_formats": formats,
        "data_loader": [_inputs()],
        "forward_step": forward,
        "num_calib_steps": 1,
        "num_score_steps": 1,
        "checkpoint": str(checkpoint),
    }
    if cost_model == "weight":
        kwargs["loss_func"] = lambda output, batch: output.square().mean()
    with monkeypatch.context() as context:
        if legacy:
            # Emulate the old default while running the real converter, calibration and search.
            context.setattr(
                quantization_mode,
                "convert_to_quantized_model",
                partial(quantization_mode.convert_to_quantized_model, _post_fc2=False),
            )
        searched, _ = mtq.auto_quantize(model, **kwargs)
    expected = not legacy
    assert searched.expert._modelopt_router_weight_after_fc2 == expected
    reference = forward(searched, _inputs()).detach()
    if legacy:
        state = safe_load(checkpoint)
        state.pop("moe_router_weight_after_fc2")
        safe_save(state, checkpoint)
    restored = type(model)()
    restored.load_state_dict(weights)

    def unexpected_forward(*args):
        pytest.fail("Resume must reuse saved calibration and scores")

    kwargs["forward_step"] = unexpected_forward
    restored, state = mtq.auto_quantize(restored, **kwargs)
    assert restored.expert._modelopt_router_weight_after_fc2 == expected
    assert state["moe_router_weight_after_fc2"] == expected
    torch.testing.assert_close(forward(restored, _inputs()), reference, rtol=0, atol=0)
    saved = mto.modelopt_state(restored)["modelopt_state_dict"][0][1]
    assert saved["metadata"]["moe_router_weight_after_fc2"] == expected
    if cost_model == "kv_cache" and legacy:
        baseline = mtq.quantize(type(model)(), _config(), lambda m: m(*_inputs()))
        amax = baseline.expert.linear_fc2.input_quantizer.amax.clone()
        with pytest.raises(ValueError, match="moe_router_weight_after_fc2"):
            mtq.auto_quantize(baseline, **kwargs)
        assert baseline.expert._modelopt_router_weight_after_fc2 is True
        torch.testing.assert_close(baseline.expert.linear_fc2.input_quantizer.amax, amax)


@pytest.mark.parametrize("enabled", [None, False, True])
def test_layerwise_checkpoint_rejects_router_placement_change(tmp_path, monkeypatch, enabled):
    monkeypatch.setattr(
        LayerActivationCollector,
        "_decoder_layer_support",
        [(lambda m: isinstance(m, _ExpertModel), lambda m: m.layers)],
    )
    config = _config()
    config["algorithm"] = {
        "method": "max",
        "layerwise": {"enable": True, "checkpoint_dir": str(tmp_path)},
    }
    model = _ExpertModel()
    _quantize(model, bool(enabled), lambda m: m(*_inputs()), config)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if enabled is None:
        manifest.pop("moe_router_weight_after_fc2", None)
        manifest_path.write_text(json.dumps(manifest))
    before = manifest_path.read_bytes()
    with pytest.raises(ValueError, match="moe_router_weight_after_fc2"):
        _quantize(_ExpertModel(), not bool(enabled), lambda m: m(*_inputs()), config)
    assert manifest_path.read_bytes() == before
