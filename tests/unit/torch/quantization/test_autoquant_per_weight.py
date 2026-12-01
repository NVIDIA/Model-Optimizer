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

"""AutoQuantize invariants for modules opted into per-weight search, across methods and flows."""

import copy
from collections import OrderedDict

import pytest
import torch

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization._auto_quantize_cost import _get_module_weight_numel
from modelopt.torch.quantization.algorithms import (
    _has_per_weight_modules,
    _iter_tensor_quantizers,
    _per_weight_quantizer_attrs,
    _resolve_best_recipe,
    _tensor_quantizer_format_signature,
)
from modelopt.torch.quantization.conversion import replace_quant_module
from modelopt.torch.quantization.nn import QuantModule, QuantModuleRegistry, TensorQuantizer
from modelopt.torch.utils import safe_load


class _Experts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.randn(2, 16, 32) * 0.1)
        self.w2 = torch.nn.Parameter(torch.randn(2, 32, 16) * 0.1)

    def forward(self, x):
        return torch.bmm(torch.relu(torch.bmm(x, self.w1)), self.w2)


class _QuantExperts(QuantModule):
    _auto_quantize_per_weight_quantizers = True

    def _setup(self):
        for name in ("w1", "w2"):
            setattr(self, f"{name}_input_quantizer", TensorQuantizer())
            setattr(self, f"{name}_weight_quantizer", TensorQuantizer())
        # Only one weight has an output quantizer: unquantized, its weights still match.
        self.w1_output_quantizer = TensorQuantizer()

    def forward(self, x):
        hidden = torch.bmm(self.w1_input_quantizer(x), self.w1_weight_quantizer(self.w1))
        hidden = self.w2_input_quantizer(torch.relu(self.w1_output_quantizer(hidden)))
        return torch.bmm(hidden, self.w2_weight_quantizer(self.w2))


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.dense = torch.nn.Linear(16, 16)
        self.experts = _Experts()
        self.out = torch.nn.Linear(16, 16)

    def forward(self, x):
        return self.out(self.experts(self.dense(x)))


def _deny(*entries):
    return {"quant_cfg": [{"quantizer_name": "*", "enable": False}, *entries], "algorithm": "max"}


_INT4_W = {"num_bits": 4, "block_sizes": {-1: 16}}
_CANDIDATES = {
    "int8": mtq.INT8_DEFAULT_CFG,
    "int4_weight_only": _deny({"quantizer_name": "*weight_quantizer", "cfg": _INT4_W}),
    "w4a8": _deny(
        {"quantizer_name": "*weight_quantizer", "cfg": [_INT4_W, {"num_bits": 8, "axis": 0}]},
        {"quantizer_name": "*input_quantizer", "cfg": {"num_bits": 8, "axis": None}},
    ),
    # Full-path glob: matches no module-relative name, so the experts stay BF16 under it.
    "experts_path_no_op": _deny({"quantizer_name": "*.experts.*weight_quantizer", "cfg": _INT4_W}),
}
_METHODS = {
    "gradient": "gradient",
    "kl_div": "kl_div",
    "kl_div_lowest": {"method": "kl_div", "context_quant_level": "lowest"},
    "aumann_shapley": "aumann_shapley",
}


@pytest.fixture(autouse=True)
def _registered():
    QuantModuleRegistry.register({_Experts: "test.PerWeightExperts"})(_QuantExperts)
    yield
    QuantModuleRegistry.unregister(_Experts)


def _search(method, formats, bits, **kwargs):
    model = _Model()
    data = [torch.randn(2, 4, 16) for _ in range(2)]
    method_name = method if isinstance(method, str) else method["method"]
    model, state = mtq.auto_quantize(
        model,
        constraints={"effective_bits": bits},
        quantization_formats=[(copy.deepcopy(_CANDIDATES[f]), f) for f in formats],
        data_loader=data,
        forward_step=lambda model, batch: model(batch),
        loss_func=(lambda output, batch: output.sum()) if method_name == "gradient" else None,
        num_calib_steps=2,
        num_score_steps=2,
        method=method,
        **kwargs,
    )
    return model, state


def _formats(model, names=("experts", "dense", "out")):
    """Each searched module's quantizer formats, as the model holds them."""
    return {
        f"{name}.{attr}": tuple(
            _tensor_quantizer_format_signature(q) if q.is_enabled else "disabled"
            for q in _iter_tensor_quantizers(quantizer)
        )
        for name in names
        for attr, quantizer in vars(model.get_submodule(name))["_modules"].items()
        if attr.endswith("quantizer")
    }


def _replayed(config):
    """The frozen config applied as it is used: quantize and calibrate a fresh model."""
    data = [torch.randn(2, 4, 16) for _ in range(2)]

    def forward_loop(model):
        for batch in data:
            model(batch)

    return mtq.quantize(_Model(), config, forward_loop)


@pytest.mark.parametrize("method", list(_METHODS))
@pytest.mark.parametrize("bits", [5.0, 9.0])
def test_per_weight_search_invariants(method, bits, tmp_path):
    formats = list(_CANDIDATES)
    checkpoint = str(tmp_path / "search.pth")
    model, state = _search(_METHODS[method], formats, bits, checkpoint=checkpoint)
    stats = state["candidate_stats"]["experts.quant_recipe"]
    [hparam] = model.experts._hparams_for_scoring

    # I1: replaying the frozen config gives every searched module the formats it was scored with.
    # Dense layers that selected a full-path candidate are excluded: their replay is #3508.
    checked = ["experts"] + [
        name
        for name in ("dense", "out")
        if not str(state["best"]["recipe"][f"{name}.quant_recipe"]).startswith("experts_path")
    ]
    config = mtq.get_auto_quantize_config(state)
    assert _formats(_replayed(config), checked) == _formats(model, checked)

    # I2: a candidate is costed at BF16 exactly when it leaves the experts' weights unquantized.
    for recipe, cost in zip(stats["formats"], stats["costs"]):
        quantizers = hparam._all_quantizer_choices[recipe][model.experts]
        quantized = any(
            q.is_enabled
            for attr, value in quantizers.items()
            if "weight_quantizer" in attr
            for q in _iter_tensor_quantizers(value)
        )
        assert (cost < stats["uncompressed_cost"]) == quantized, recipe

    # I3: the ladder, and so KL selection, the KL context and the corner, ascend in resolved cost.
    assert stats["costs"] == sorted(stats["costs"])
    assert [hparam.get_cost(r, cost_weight=1.0) for r in hparam._cost_ladder] == sorted(
        hparam.get_cost(r, cost_weight=1.0) for r in hparam._cost_ladder
    )

    # I4: an offline re-solve, and a resumed search, select what the live search selected.
    saved = safe_load(checkpoint)
    assert _resolve_best_recipe(saved, {"effective_bits": bits}) == state["best"]["recipe"]
    resumed, resumed_state = _search(_METHODS[method], formats, bits, checkpoint=checkpoint)
    assert resumed_state["best"]["recipe"] == state["best"]["recipe"]
    assert _formats(resumed) == _formats(model)


@pytest.mark.parametrize(
    ("rules", "problem"),
    [
        # Which config the toggle enables depends on what ran before it.
        (
            [
                {"quantizer_name": "*weight_quantizer", "cfg": _INT4_W, "enable": False},
                {"quantizer_name": "*weight_quantizer", "enable": True},
            ],
            "without a config",
        ),
        (
            [
                {"quantizer_name": "*weight_quantizer", "cfg": [_INT4_W, {"num_bits": 8}]},
                {"quantizer_name": "*weight_quantizer.1", "cfg": {"num_bits": 8, "axis": None}},
            ],
            "stages",
        ),
        (
            [
                {
                    "quantizer_name": "*weight_quantizer",
                    "parent_class": "test.PerWeightExperts",
                    "cfg": _INT4_W,
                }
            ],
            "parent_class",
        ),
        # The first config's constant amax outlives the second, which replay alone applies.
        (
            [
                {
                    "quantizer_name": "*weight_quantizer",
                    "cfg": {"num_bits": 8, "constant_amax": 1.0},
                },
                {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
            ],
            "more than one rule",
        ),
    ],
    ids=["enable_only_last", "stage_rule", "parent_class", "two_configs"],
)
def test_rule_forms_replay_cannot_reproduce_are_refused(rules, problem):
    _CANDIDATES["unsupported"] = _deny(*rules)
    try:
        with pytest.raises(ValueError, match=problem):
            _search("gradient", ["unsupported"], 16.0)
    finally:
        del _CANDIDATES["unsupported"]


def test_a_root_per_weight_module_is_refused_before_calibration():
    experts = _Experts()
    with pytest.raises(ValueError, match="root module"):
        mtq.auto_quantize(
            experts,
            constraints={"effective_bits": 16.0},
            quantization_formats=[(copy.deepcopy(_CANDIDATES["int8"]), "int8")],
            data_loader=[torch.randn(2, 4, 16) for _ in range(2)],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, batch: output.sum(),
            num_calib_steps=2,
            num_score_steps=2,
        )
    assert not any(isinstance(module, QuantModule) for module in experts.modules())


_INT8_STAGES = [{"num_bits": 8, "axis": 0}, {"num_bits": 8, "axis": 0}]


@pytest.mark.parametrize(
    ("rule", "cost"),
    [
        ({"quantizer_name": "*weight_quantizer", "cfg": _INT8_STAGES}, 1 / 2),
        # A baseline applies model-wide, so full paths name the experts' quantizers too.
        ({"quantizer_name": "*experts.w[12]_weight_quantizer", "cfg": _INT8_STAGES}, 1 / 2),
        # Inputs alone: the weights stay at full cost, the inputs quantized.
        ({"quantizer_name": "*experts.w[12]_input_quantizer", "cfg": {"num_bits": 8}}, 1),
    ],
    ids=["relative", "full_path", "inputs_only"],
)
def test_a_fixed_per_weight_baseline_is_applied_and_replayed_as_a_searched_recipe(rule, cost):
    """The fixed experts take the baseline through the same settings as a searched candidate,
    priced at their weights' format, and replay unchanged by the dense winner's stage rule."""
    baseline = _deny(rule)
    dense = _deny(
        {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
        {"quantizer_name": "*weight_quantizer.1", "enable": False},
    )
    data = [torch.randn(2, 4, 16) for _ in range(2)]
    model, state = mtq.auto_quantize(
        _Model(),
        constraints={"effective_bits": 16.0},
        fixed_quantization_config=baseline,
        module_search_spaces=[
            {
                "module_name_patterns": ["dense"],
                "quantization_formats": [dense],
                "allow_no_quant": False,
            }
        ],
        data_loader=data,
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, batch: output.sum(),
        num_calib_steps=2,
        num_score_steps=2,
    )
    stats = state["candidate_stats"]["experts.quant_recipe"]
    assert stats["costs"] == [stats["uncompressed_cost"] * cost]
    assert any(signature != ("disabled",) for signature in _formats(model, ("experts",)).values())
    replayed = _replayed(mtq.get_auto_quantize_config(state))
    assert _formats(replayed, ("experts",)) == _formats(model, ("experts",))


def test_per_weight_replay_names_modules_literally():
    def build():
        torch.manual_seed(0)
        return torch.nn.Sequential(
            OrderedDict([("dense", torch.nn.Linear(16, 16)), ("experts[0]", _Experts())])
        )

    data = [torch.randn(2, 4, 16) for _ in range(2)]
    _, state = mtq.auto_quantize(
        build(),
        constraints={"effective_bits": 8.0},
        quantization_formats=[(copy.deepcopy(_CANDIDATES["int8"]), "int8")],
        data_loader=data,
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, batch: output.sum(),
        num_calib_steps=2,
        num_score_steps=2,
    )
    replayed = mtq.quantize(build(), mtq.get_auto_quantize_config(state), lambda m: m(data[0]))
    experts = replayed.get_submodule("experts[0]")
    assert experts.w1_weight_quantizer.is_enabled and experts.w2_weight_quantizer.is_enabled


def test_per_weight_detection_reads_converted_modules_without_a_registry_lookup():
    # A converted class that keeps its original forward (as Megatron's do) would otherwise be
    # looked up as registered and derive a dynamic class from a dynamic class.
    class _Linear(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x)

    class _QuantLinear(QuantModule):
        def _setup(self):
            self.weight_quantizer = TensorQuantizer()

    QuantModuleRegistry.register({_Linear: "test.KeepsForwardLinear"})(_QuantLinear)
    try:
        model = torch.nn.Sequential(_Linear(8, 8))
        replace_quant_module(model)
        assert not _has_per_weight_modules(model)
    finally:
        QuantModuleRegistry.unregister(_Linear)


def test_a_weight_the_search_does_not_swap_is_not_priced():
    # w2's per-expert quantizer list is no handle the search swaps, so it stays out of the budget.
    module = torch.nn.Module()
    module._auto_quantize_per_weight_quantizers = True
    module.w1 = torch.nn.Parameter(torch.empty(2, 4, 8))
    module.w1_weight_quantizer = TensorQuantizer()
    module.w2 = torch.nn.Parameter(torch.empty(2, 8, 4))
    module.w2_weight_quantizers = torch.nn.ModuleList([TensorQuantizer(), TensorQuantizer()])
    assert _per_weight_quantizer_attrs(module) == ("w1_weight_quantizer",)
    assert _get_module_weight_numel(module) == module.w1.numel()


def test_replay_starts_per_weight_quantizers_from_new_objects():
    # The baseline pins a scalar amax on every weight quantizer; the experts' per-channel winner
    # must calibrate on replay as it did in the search.
    data = [torch.randn(2, 4, 16) for _ in range(2)]
    _, state = mtq.auto_quantize(
        _Model(),
        constraints={"effective_bits": 16.0},
        fixed_quantization_config=_deny(
            {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "constant_amax": 1.0}}
        ),
        module_search_spaces=[
            {
                "module_name_patterns": ["experts"],
                "quantization_formats": [_CANDIDATES["int8"]],
                "allow_no_quant": False,
            }
        ],
        data_loader=data,
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, batch: output.sum(),
        num_calib_steps=2,
        num_score_steps=2,
    )
    replayed = _replayed(mtq.get_auto_quantize_config(state))
    assert replayed.experts.w1_weight_quantizer.amax.numel() > 1


class _SharedInput(_QuantExperts):
    def _setup(self):
        super()._setup()
        self.w2_input_quantizer = self.w1_input_quantizer


class _Subclassed(_QuantExperts):
    def _setup(self):
        super()._setup()
        self.w1_input_quantizer = type("_Custom", (TensorQuantizer,), {})()


class _Hybrid(_QuantExperts):
    def _setup(self):
        super()._setup()
        del self.w2_weight_quantizer
        self.w2_weight_quantizers = torch.nn.ModuleList([TensorQuantizer(), TensorQuantizer()])


@pytest.mark.parametrize("wrapper", [_SharedInput, _Subclassed, _Hybrid])
def test_per_weight_layouts_the_search_cannot_replay_are_refused(wrapper):
    QuantModuleRegistry.unregister(_Experts)
    QuantModuleRegistry.register({_Experts: "test.PerWeightExperts"})(wrapper)
    with pytest.raises(ValueError, match="plain, unshared"):
        _search("gradient", ["int8"], 16.0)
