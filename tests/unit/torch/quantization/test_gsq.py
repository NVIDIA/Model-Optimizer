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

"""The GPTQ-initialized IQ refinement entrypoint and native checkpoints."""

import copy

import pytest
import torch

import modelopt.torch.quantization as mtq
from modelopt.recipe import load_recipe
from modelopt.torch.quantization.config import LayerwiseConfig
from modelopt.torch.quantization.ggml import gsq
from modelopt.torch.quantization.ggml.common import pinned_packed_weight
from modelopt.torch.quantization.ggml.gptq import GGMLGPTQHelper
from modelopt.torch.quantization.ggml.gsq import IQGSQResult, quantize_iq_gsq
from modelopt.torch.quantization.ggml.registry import IQ_FORMAT_REGISTRY
from modelopt.torch.quantization.utils.layerwise_calib import LayerActivationCollector


@pytest.fixture
def iq_gsq_config():
    return {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {
                "quantizer_name": "*weight_quantizer",
                "cfg": {"num_bits": "iq2_s", "block_sizes": {-1: 256}, "backend": "ggml"},
                "enable": True,
            },
        ],
        "algorithm": {
            "method": "gptq",
            "block_size": 256,
            "perc_damp": 0.3,
            "importance_weighted": True,
        },
    }


def test_iq_gsq_preserves_the_paired_gptq_baseline_and_selects_a_legal_checkpoint(
    tmp_path, iq_gsq_config
):
    generator = torch.Generator().manual_seed(17)
    model = torch.nn.Linear(256, 1, bias=False)
    model.add_module("vision", torch.nn.Conv3d(1, 1, 2))
    iq_gsq_config["quant_cfg"].append({"quantizer_name": "*vision*", "enable": False})
    model.weight.data.copy_(torch.randn(1, 256, generator=generator) / 16)
    original = copy.deepcopy(model)
    baseline = copy.deepcopy(model)
    inputs = torch.randn(64, 256, generator=generator)
    inputs += 0.5 * torch.randn(64, 1, generator=generator)
    config = iq_gsq_config
    mtq.quantize(baseline, config, forward_loop=lambda m: m(inputs))
    expected_payload = pinned_packed_weight(baseline.weight_quantizer, "iq2_s").clone()
    expected_output = baseline(inputs).detach()

    result = quantize_iq_gsq(model, config, lambda m: m(inputs), num_steps=(200,), seed=17)

    assert torch.equal(pinned_packed_weight(model.weight_quantizer, "iq2_s"), expected_payload)
    torch.testing.assert_close(model(inputs), expected_output)
    result.activate(model, 200)
    baseline_error = (expected_output - original(inputs)).square().sum()
    refined_error = (model(inputs) - original(inputs)).square().sum()
    torch.testing.assert_close(
        torch.tensor(result.metrics[""]["reconstruction_error"][0]),
        baseline_error / expected_output.numel(),
        rtol=1e-5,
        atol=1e-7,
    )
    assert refined_error < baseline_error
    refined_payload = pinned_packed_weight(model.weight_quantizer, "iq2_s")
    decoded = IQ_FORMAT_REGISTRY["iq2_s"].dequantize(
        refined_payload, torch.tensor(model.weight.shape), dtype=model.weight.dtype
    )
    assert torch.equal(model.weight_quantizer(model.weight), decoded)
    # The first two bytes hold only d: a change after them proves categorical refinement.
    assert not torch.equal(refined_payload[..., 2:], expected_payload[..., 2:])
    assert torch.isfinite(model(inputs)).all()

    # A planted link at the destination is replaced, not written through.
    checkpoint = tmp_path / "iq_gsq.pt"
    sentinel = tmp_path / "sentinel"
    sentinel.write_text("untouched")
    checkpoint.symlink_to(sentinel)
    result.save(checkpoint)
    assert sentinel.read_text() == "untouched"
    assert not checkpoint.is_symlink()
    restored = IQGSQResult.load(checkpoint)
    refined_output = model(inputs).detach()
    restored.activate(model, 0)
    assert torch.equal(pinned_packed_weight(model.weight_quantizer, "iq2_s"), expected_payload)
    torch.testing.assert_close(model(inputs), expected_output)
    restored.activate(model, 200)
    assert torch.equal(
        IQ_FORMAT_REGISTRY["iq2_s"].pack(model.weight, model.weight_quantizer), refined_payload
    )
    torch.testing.assert_close(model(inputs), refined_output)


@pytest.mark.parametrize("num_bits", ["iq1_m", "iq2_s"])
def test_iq_gsq_gives_each_row_a_gain_of_one_under_gptqs_hessian(num_bits, iq_gsq_config):
    # GSQ's least-squares refinement shrinks each row again; GPTQ's row gain undoes that.
    generator = torch.Generator().manual_seed(0)
    model = torch.nn.Linear(512, 16, bias=False)
    model.weight.data.copy_(torch.randn(16, 512, generator=generator) / 16)
    original = model.weight.detach().double().clone()
    inputs = torch.randn(256, 512, generator=generator)
    inputs += 0.5 * torch.randn(256, 1, generator=generator)
    iq_gsq_config["quant_cfg"][1]["cfg"]["num_bits"] = num_bits
    result = quantize_iq_gsq(model, iq_gsq_config, lambda m: m(inputs), num_steps=(50,))
    gptq_payload = pinned_packed_weight(model.weight_quantizer, num_bits).clone()
    result.activate(model, 50)

    payload = pinned_packed_weight(model.weight_quantizer, num_bits)
    assert not torch.equal(payload, gptq_payload)
    decoded = IQ_FORMAT_REGISTRY[num_bits].dequantize(
        payload, torch.tensor(original.shape), dtype=torch.float64
    )
    hessian = inputs.double().T @ inputs.double()
    hessian.diagonal().add_(0.3 * hessian.diagonal().mean())
    gain = ((decoded @ hessian) * original).sum(-1) / ((original @ hessian) * original).sum(-1)
    torch.testing.assert_close(gain, torch.ones_like(gain), rtol=0, atol=2e-3)


@pytest.mark.parametrize("candidate_weights", ["original", "gptq"])
def test_iq_gsq_never_stores_a_gained_payload_worse_than_gptqs(candidate_weights, iq_gsq_config):
    # Here the best two-step fit beats GPTQ only before the row gain raises its scales.
    generator = torch.Generator().manual_seed(0)
    model = torch.nn.Linear(512, 32, bias=False)
    model.weight.data.copy_(torch.randn(32, 512, generator=generator) / 16)
    original = model.weight.detach().double().clone()
    inputs = torch.randn(256, 512, generator=generator)
    inputs += 0.5 * torch.randn(256, 1, generator=generator)
    iq_gsq_config["quant_cfg"][1]["cfg"]["num_bits"] = "iq1_m"
    iq_gsq_config["algorithm"]["perc_damp"] = 0.01
    result = quantize_iq_gsq(
        model,
        iq_gsq_config,
        lambda m: m(inputs),
        num_steps=(2,),
        seed=0,
        candidate_weights=candidate_weights,
    )

    def error(payload):
        decoded = IQ_FORMAT_REGISTRY["iq1_m"].dequantize(
            payload, torch.tensor(original.shape), dtype=torch.float64
        )
        return ((decoded - original) @ inputs.double().T).square().sum()

    assert error(result.payloads[""][2]) <= error(result.payloads[""][0])


def test_iq_gsq_keeps_each_rows_best_checkpoint(monkeypatch, iq_gsq_config):
    # Rows have independent errors, so a row keeps its best checkpoint even when the others don't.
    errors, payloads = [], []
    row_errors, unit_gain = gsq._row_errors, gsq._unit_gain

    def record_errors(*args):
        errors.append(row_errors(*args))
        return errors[-1]

    def record_payloads(*args):
        payloads.append(unit_gain(*args)[0])
        return payloads[-1], errors[-1]

    monkeypatch.setattr(gsq, "_row_errors", record_errors)
    monkeypatch.setattr(gsq, "_unit_gain", record_payloads)
    generator = torch.Generator().manual_seed(0)
    model = torch.nn.Linear(512, 32, bias=False)
    model.weight.data.copy_(torch.randn(32, 512, generator=generator) / 16)
    inputs = torch.randn(256, 512, generator=generator)
    iq_gsq_config["quant_cfg"][1]["cfg"]["num_bits"] = "iq1_m"
    result = quantize_iq_gsq(model, iq_gsq_config, lambda m: m(inputs), num_steps=(100,), seed=0)

    # The GPTQ payload, then the gained payload of each of the four checkpoints.
    states = torch.stack([result.payloads[""][0], *payloads])
    best = torch.stack(errors).argmin(dim=0)
    assert len(best.unique()) > 1
    assert torch.equal(result.payloads[""][100], states[best, torch.arange(len(best))])


def test_iq_gsq_can_pick_among_every_local_scale_choice(iq_gsq_config):
    model = torch.nn.Linear(256, 4, bias=False)
    inputs = torch.randn(32, 256)
    iq_gsq_config["quant_cfg"][1]["cfg"]["num_bits"] = "iq1_m"
    with pytest.raises(ValueError):  # IQ1_M has eight local-scale choices
        quantize_iq_gsq(
            model, iq_gsq_config, lambda _: pytest.fail("calibrated"), num_alternatives=9
        )
    with pytest.raises(ValueError):
        quantize_iq_gsq(
            model, iq_gsq_config, lambda _: pytest.fail("calibrated"), candidate_weights="teacher"
        )
    assert type(model) is torch.nn.Linear
    result = quantize_iq_gsq(
        model, iq_gsq_config, lambda m: m(inputs), num_steps=(2,), num_alternatives=8
    )
    assert result.metrics[""]["num_alternatives"] == 8


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Linear(256, 8, bias=False)

    def forward(self, hidden_states):
        # A narrow MLP keeps the GGML search fast; the next layer still sees its quantized output.
        return hidden_states + self.mlp(hidden_states).mean(-1, keepdim=True)


class _Decoder(torch.nn.Module):
    """Decoder layers with an MLP each, as the IQ presets select."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(_Layer() for _ in range(2))

    def forward(self, hidden_states):
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


def test_iq_gsq_captures_every_layer_of_the_layerwise_iq_preset(monkeypatch):
    monkeypatch.setattr(
        LayerActivationCollector,
        "_decoder_layer_support",
        [(lambda m: isinstance(m, _Decoder), lambda m: m.layers)],
    )
    generator = torch.Generator().manual_seed(0)
    model = _Decoder()
    for layer in model.layers:
        layer.mlp.weight.data.copy_(torch.randn(8, 256, generator=generator) / 16)
    baseline = copy.deepcopy(model)
    inputs = torch.randn(32, 256, generator=generator)
    config = load_recipe("general/ptq/iq2_s").quantize.model_dump(exclude_unset=True)
    assert [a["method"] for a in config["algorithm"]] == ["gptq", "imatrix"]
    assert config["algorithm"][0]["layerwise"]["enable"]
    mtq.quantize(baseline, copy.deepcopy(config), forward_loop=lambda m: m(inputs))

    result = quantize_iq_gsq(model, config, lambda m: m(inputs), num_steps=(2,))

    names = [f"layers.{i}.mlp" for i in range(2)]
    assert sorted(result.payloads) == names
    for name in names:
        expected = pinned_packed_weight(baseline.get_submodule(name).weight_quantizer, "iq2_s")
        assert torch.equal(result.payloads[name][0], expected)
    torch.testing.assert_close(model(inputs), baseline(inputs), rtol=0, atol=0)
    result.activate(model, 2)
    for name in names:
        pinned = pinned_packed_weight(model.get_submodule(name).weight_quantizer, "iq2_s")
        assert torch.equal(pinned, result.payloads[name][2])
    result.activate(model, 0)
    torch.testing.assert_close(model(inputs), baseline(inputs), rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["weight", "projections"])
def test_iq_gsq_rejects_expert_weights_before_conversion_or_calibration(layout, iq_gsq_config):
    model = torch.nn.Sequential(torch.nn.Linear(256, 1, bias=False), torch.nn.Module())
    experts = model[1]
    if layout == "weight":
        experts.weight = torch.nn.Parameter(torch.randn(2, 1, 256))
    else:
        experts.num_experts = 2
        experts.gate_up_proj = torch.nn.Parameter(torch.randn(2, 2, 256))
        experts.down_proj = torch.nn.Parameter(torch.randn(2, 256, 1))
    original = copy.deepcopy(model.state_dict())
    classes = [type(module) for module in model.modules()]
    calibrated = False

    def calibrate(_model):
        nonlocal calibrated
        calibrated = True

    with pytest.raises(ValueError, match="dense 2-D"):
        quantize_iq_gsq(model, iq_gsq_config, calibrate, num_steps=(2,))

    assert not calibrated
    assert [type(module) for module in model.modules()] == classes
    assert model.state_dict().keys() == original.keys()
    for name, weight in model.state_dict().items():
        assert torch.equal(weight, original[name])


def test_iq_gsq_refuses_a_partial_last_block(iq_gsq_config):
    model = torch.nn.Linear(384, 1, bias=False)
    inputs = torch.randn(64, 384, generator=torch.Generator().manual_seed(17))
    with pytest.raises(ValueError, match="requires complete 256-weight blocks"):
        quantize_iq_gsq(model, iq_gsq_config, lambda m: m(inputs), num_steps=(2,))


@pytest.mark.parametrize("algorithm_list", [False, True])
@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("directory", ["checkpoint_dir", "export_dir"])
def test_iq_gsq_refuses_layerwise_resume_and_export_before_mutating_model(
    tmp_path, iq_gsq_config, algorithm_list, typed, directory
):
    model = torch.nn.Linear(256, 1, bias=False)
    original = copy.deepcopy(model.state_dict())
    layerwise = {"enable": True, directory: str(tmp_path)}
    iq_gsq_config["algorithm"]["layerwise"] = LayerwiseConfig(**layerwise) if typed else layerwise
    if algorithm_list:
        iq_gsq_config["algorithm"] = [iq_gsq_config["algorithm"], {"method": "imatrix"}]
    with pytest.raises(ValueError, match=rf"layerwise\.{directory}"):
        quantize_iq_gsq(
            model, iq_gsq_config, lambda _: pytest.fail("calibration ran"), num_steps=(2,)
        )
    assert type(model) is torch.nn.Linear
    for name, weight in model.state_dict().items():
        assert torch.equal(weight, original[name])


def _tied_pair():
    # Tied weights update in turn, each in its own weight window.
    model = torch.nn.ModuleList(torch.nn.Linear(256, 1, bias=False) for _ in range(2))
    model[1].weight = model[0].weight
    return model


def test_iq_gsq_resume_reuses_cache_and_frees_helpers_on_input_mismatch(
    tmp_path, iq_gsq_config, monkeypatch
):
    original = _tied_pair()
    inputs = torch.randn(8, 256)

    def run(model, **kwargs):
        return quantize_iq_gsq(
            model,
            iq_gsq_config,
            lambda m: [layer(inputs) for layer in m],
            num_steps=(2,),
            checkpoint_dir=tmp_path,
            **kwargs,
        )

    first = run(copy.deepcopy(original))

    def unexpected_refinement(*args):
        pytest.fail("a matching checkpoint should skip refinement")

    monkeypatch.setattr(gsq, "_refine_linear", unexpected_refinement)
    repeated = run(copy.deepcopy(original))
    assert repeated.metrics == first.metrics
    for name, states in first.payloads.items():
        for budget, payload in states.items():
            assert torch.equal(repeated.payloads[name][budget], payload)
    with pytest.raises(ValueError, match="resume inputs changed"):
        run(copy.deepcopy(original), num_alternatives=3)
    with pytest.raises(ValueError, match="resume inputs changed"):
        run(copy.deepcopy(original), candidate_weights="gptq")

    helpers = []
    init = GGMLGPTQHelper.__init__

    def record_init(helper, *args, **kwargs):
        init(helper, *args, **kwargs)
        helpers.append(helper)

    monkeypatch.setattr(GGMLGPTQHelper, "__init__", record_init)
    # The first update refuses; the second never runs, and both release their Hessians.
    with pytest.raises(ValueError, match="resume inputs changed"):
        run(_tied_pair())
    assert len(helpers) == 2
    assert all(helper.hessian is None and helper.h_inv is None for helper in helpers)


@pytest.mark.parametrize(
    "case",
    ["width0", "width255", "width257", "meta", "uncaptured_alias", "alias_conflict", "alias_match"],
)
def test_iq_gsq_activation_preflights_all_targets(case, iq_gsq_config):
    model = torch.nn.ModuleList(torch.nn.Linear(256, 1, bias=False) for _ in range(3))
    inputs = torch.randn(8, 256)
    result = quantize_iq_gsq(
        model, iq_gsq_config, lambda m: [layer(inputs) for layer in m], num_steps=(2,)
    )
    result.payloads["0"][2] = torch.zeros_like(result.payloads["0"][2])
    if case.startswith("width"):
        model[2].weight = torch.nn.Parameter(torch.randn(1, int(case[5:])))
    elif case == "meta":
        # As an offloaded weight is between its windows.
        model[2].weight = torch.nn.Parameter(torch.empty(1, 256, device="meta"))
    elif case == "uncaptured_alias":
        model.append(torch.nn.Embedding(1, 256))
        model[3].weight = model[2].weight
    else:
        model[2].weight = model[1].weight
        if case == "alias_match":
            result.payloads["2"][2] = result.payloads["1"][2].clone()
    before = copy.deepcopy(model.state_dict())
    pins = [pinned_packed_weight(layer.weight_quantizer, "iq2_s").clone() for layer in model[:2]]
    if case != "alias_match":
        with pytest.raises(ValueError):
            result.activate(model, 2)
        for name, tensor in model.state_dict().items():
            assert tensor.is_meta or torch.equal(tensor, before[name])
        for layer, pin in zip(model[:2], pins):
            assert torch.equal(pinned_packed_weight(layer.weight_quantizer, "iq2_s"), pin)
    else:
        result.activate(model, 2)
        for i, layer in enumerate(model):
            payload = result.payloads[str(i)][2]
            assert torch.equal(pinned_packed_weight(layer.weight_quantizer, "iq2_s"), payload)
            decoded = IQ_FORMAT_REGISTRY["iq2_s"].dequantize(
                payload, torch.tensor(layer.weight.shape), dtype=layer.weight.dtype
            )
            assert torch.equal(layer.weight_quantizer(layer.weight), decoded)
