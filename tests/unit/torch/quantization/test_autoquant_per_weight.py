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
import torch.nn.functional as F

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization import _auto_quantize_shapley as shapley
from modelopt.torch.quantization.algorithms import (
    QuantRecipe,
    QuantRecipeHparam,
    _apply_per_weight_settings,
    _has_per_weight_modules,
    _iter_tensor_quantizers,
    _per_weight_compression,
    _resolve_best_recipe,
    _tensor_quantizer_format_signature,
)
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.conversion import replace_quant_module
from modelopt.torch.quantization.nn import (
    QuantModule,
    QuantModuleRegistry,
    SequentialQuantizer,
    TensorQuantizer,
)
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
@pytest.mark.parametrize("bits", [5.0, 9.0, 16.0])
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


@pytest.mark.parametrize("method", ["gradient", "kl_div"])
def test_per_weight_format_shards_merge_into_the_live_search(method, tmp_path):
    formats = list(_CANDIDATES)
    _, live = _search(method, formats, 9.0)
    shards = []
    for index in range(2):
        shard = str(tmp_path / f"shard{index}.pth")
        _search(method, formats, 9.0, checkpoint=shard, format_shard=(index, 2))
        shards.append(shard)
    merged = str(tmp_path / "merged.pth")
    mtq.merge_auto_quantize_checkpoints(shards, merged)
    _, merged_state = _search(method, formats, 9.0, checkpoint=merged)
    assert merged_state["best"]["recipe"] == live["best"]["recipe"]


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
        (
            [
                {"quantizer_name": "*weight_quantizer", "cfg": [{"num_bits": 8}] * 3 + [_INT4_W]},
                {"quantizer_name": "*weight_quantizer.3", "enable": False},
            ],
            "stages",
        ),
    ],
    ids=["enable_only_last", "stage_rule", "parent_class", "two_configs", "fourth_stage"],
)
def test_rule_forms_replay_cannot_reproduce_are_refused(rules, problem):
    _CANDIDATES["unsupported"] = _deny(*rules)
    try:
        with pytest.raises(ValueError, match=problem):
            _search("gradient", ["unsupported"], 16.0)
    finally:
        del _CANDIDATES["unsupported"]


def test_a_candidate_must_set_every_per_weight_quantizer():
    no_deny_all = {"quant_cfg": [{"quantizer_name": "*weight_quantizer", "cfg": _INT4_W}]}
    _CANDIDATES["partial"] = no_deny_all
    try:
        with pytest.raises(ValueError, match="no rule for"):
            _search("gradient", ["partial"], 16.0)
    finally:
        del _CANDIDATES["partial"]


def test_path_rules_of_other_modules_leave_unquantized_per_weight_modules_alone():
    path_rule = _deny(
        {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
        {"quantizer_name": "experts.w[12]_*_quantizer", "cfg": _INT4_W},
    )
    _CANDIDATES["path_rule"] = path_rule
    try:
        _, state = _search("gradient", ["path_rule"], 8.0)
    finally:
        del _CANDIDATES["path_rule"]
    best = state["best"]["recipe"]
    best["experts.quant_recipe"] = QuantRecipe(quant_cfg=None)
    replayed = _replayed(mtq.get_auto_quantize_config(state))
    assert set(_formats(replayed, ("experts",)).values()) == {("disabled",)}
    assert replayed.dense.weight_quantizer.is_enabled


def test_per_weight_modules_are_priced_at_their_resolved_weight_format():
    # The recipe's 4 bits name only a plain weight_quantizer: the experts hold, and cost, 8 bits.
    int4_with_int8_experts = _deny(
        {"quantizer_name": "weight_quantizer", "cfg": _INT4_W},
        {"quantizer_name": "*w[12]_weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
    )
    _CANDIDATES["int4_int8_experts"] = int4_with_int8_experts
    try:
        _, state = _search("gradient", ["int4_int8_experts"], 16.0)
    finally:
        del _CANDIDATES["int4_int8_experts"]
    stats = state["candidate_stats"]["experts.quant_recipe"]
    [cost] = [c for f, c in zip(stats["formats"], stats["costs"]) if not f.is_no_quant]
    assert cost == stats["uncompressed_cost"] / 2


def test_a_candidate_leaving_per_weight_modules_unquantized_warns():
    with pytest.warns(UserWarning, match="leaves the weights of .*_Experts unquantized"):
        _search("gradient", ["experts_path_no_op"], 16.0)


def test_path_rules_of_other_groups_leave_fixed_per_weight_modules_at_their_baseline():
    path_rule = _deny(
        {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
        {"quantizer_name": "experts.w[12]_*_quantizer", "cfg": _INT4_W},
    )
    data = [torch.randn(2, 4, 16) for _ in range(2)]
    _, state = mtq.auto_quantize(
        _Model(),
        constraints={"effective_bits": 16.0},
        # The experts stay fixed at this baseline's BF16; only the dense layer is searched.
        fixed_quantization_config=_deny(),
        module_search_spaces=[
            {
                "module_name_patterns": ["dense"],
                "quantization_formats": [path_rule],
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
    assert set(_formats(replayed, ("experts",)).values()) == {("disabled",)}
    assert replayed.dense.weight_quantizer.is_enabled


class _MixedRank(torch.nn.Module):
    """A plain 2-D weight beside a 3-D expert bank."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(16, 16) * 0.1)
        self.w1 = torch.nn.Parameter(torch.randn(2, 16, 16) * 0.1)

    def forward(self, x):
        return torch.bmm(F.linear(x, self.weight), self.w1)


class _QuantMixedRank(QuantModule):
    _auto_quantize_per_weight_quantizers = True

    def _setup(self):
        for prefix in ("", "w1_"):
            setattr(self, f"{prefix}input_quantizer", TensorQuantizer())
            setattr(self, f"{prefix}weight_quantizer", TensorQuantizer())

    def forward(self, x):
        hidden = F.linear(self.input_quantizer(x), self.weight_quantizer(self.weight))
        return torch.bmm(self.w1_input_quantizer(hidden), self.w1_weight_quantizer(self.w1))


def test_one_block_format_on_weights_of_different_rank_is_searched():
    # Calibration lays the 2-D and 3-D weights' blocks out on different axes.
    blocks = _deny(
        {
            "quantizer_name": "*weight_quantizer",
            "cfg": {"num_bits": 8, "block_sizes": {-1: 8, -2: 8}},
        }
    )
    QuantModuleRegistry.register({_MixedRank: "test.MixedRank"})(_QuantMixedRank)
    try:
        model = torch.nn.Sequential(_MixedRank())
        model, state = mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0},
            quantization_formats=[(blocks, "blocks")],
            data_loader=[torch.randn(2, 4, 16) for _ in range(2)],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, batch: output.sum(),
            num_calib_steps=2,
            num_score_steps=2,
        )
    finally:
        QuantModuleRegistry.unregister(_MixedRank)
    stats = state["candidate_stats"]["0.quant_recipe"]
    assert min(stats["costs"]) == stats["uncompressed_cost"] / 2


def test_the_effective_bits_target_is_checked_against_the_format_applied():
    # The outer enable applies INT4; the nested one, which the nominal estimate reads, does not.
    _CANDIDATES["outer_enable"] = _deny(
        {"quantizer_name": "*weight_quantizer", "enable": True, "cfg": {**_INT4_W, "enable": False}}
    )
    try:
        _, state = _search("gradient", ["outer_enable"], 12.0)
    finally:
        del _CANDIDATES["outer_enable"]
    stats = state["candidate_stats"]["experts.quant_recipe"]
    assert min(stats["costs"]) == stats["uncompressed_cost"] / 4


def test_a_recipes_effective_bits_prices_a_named_weight_format():
    q8_0 = {"num_bits": "q8_0", "block_sizes": {-1: 32}, "backend": "ggml"}
    recipe = QuantRecipe(
        {**_deny({"quantizer_name": "*weight_quantizer", "cfg": q8_0}), "effective_bits": 8.5},
        name="q8_0",
    )
    quantizers = {
        f"{name}_weight_quantizer": TensorQuantizer(QuantizerAttributeConfig(**q8_0))
        for name in ("w1", "w2")
    }
    assert _per_weight_compression(recipe, quantizers, torch.nn.Module()) == 8.5 / 16


def test_per_weight_modules_replay_from_fresh_quantizers_over_a_list_config_baseline():
    # The baseline makes every weight quantizer sequential before the replayed entries land.
    three_stages = [{"num_bits": 8, "axis": 0}, {"num_bits": 8}, {"num_bits": 8, "axis": 0}]
    baseline = _deny({"quantizer_name": "*weight_quantizer", "cfg": three_stages})
    data = [torch.randn(2, 4, 16) for _ in range(2)]
    model, state = mtq.auto_quantize(
        _Model(),
        constraints={"effective_bits": 16.0},
        fixed_quantization_config=baseline,
        module_search_spaces=[
            {
                "module_name_patterns": ["experts"],
                "quantization_formats": [_CANDIDATES["w4a8"]],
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
    assert _formats(replayed, ("experts",)) == _formats(model, ("experts",))


class _ExpertsWithUnquantizedWeight(_Experts):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(64, 64))  # e.g. a router; never quantized


def test_a_weight_without_a_quantizer_is_not_costed():
    QuantModuleRegistry.register({_ExpertsWithUnquantizedWeight: "test.UnquantizedWeight"})(
        _QuantExperts
    )
    try:
        model = torch.nn.Sequential(_ExpertsWithUnquantizedWeight())
        _, state = mtq.auto_quantize(
            model,
            constraints={"effective_bits": 16.0},
            quantization_formats=[(copy.deepcopy(_CANDIDATES["int8"]), "int8")],
            data_loader=[torch.randn(2, 4, 16) for _ in range(2)],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, batch: output.sum(),
            num_calib_steps=2,
            num_score_steps=2,
        )
    finally:
        QuantModuleRegistry.unregister(_ExpertsWithUnquantizedWeight)
    experts = model[0]
    stats = state["candidate_stats"]["0.quant_recipe"]
    assert stats["uncompressed_cost"] == experts.w1.numel() + experts.w2.numel()


@pytest.mark.parametrize("unset_later", [False, True])
def test_a_baseline_constant_amax_on_searched_per_weight_quantizers_is_refused(unset_later):
    pinned = {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "constant_amax": 1.0}}
    # A later rule clears the constant but not the amax it pinned.
    plain = {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8}}
    constant = _deny(pinned, *([plain] if unset_later else []))
    with pytest.raises(ValueError, match="constant amax"):
        mtq.auto_quantize(
            _Model(),
            constraints={"effective_bits": 16.0},
            fixed_quantization_config=constant,
            module_search_spaces=[
                {"module_name_patterns": ["experts"], "quantization_formats": [_CANDIDATES["int8"]]}
            ],
            data_loader=[torch.randn(2, 4, 16) for _ in range(2)],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, batch: output.sum(),
            num_calib_steps=2,
            num_score_steps=2,
        )


class _ExpertsWithRouter(_Experts):
    def __init__(self):
        super().__init__()
        self.router = torch.nn.Linear(16, 16)

    def forward(self, x):
        return super().forward(self.router(x))


class _QuantExpertsWithRouter(_QuantExperts):
    def forward(self, x):
        return super().forward(self.router(x))


def test_a_nested_fixed_group_keeps_its_baseline():
    QuantModuleRegistry.register({_ExpertsWithRouter: "test.ExpertsWithRouter"})(
        _QuantExpertsWithRouter
    )
    try:
        model = torch.nn.Sequential(_ExpertsWithRouter())
        data = [torch.randn(2, 4, 16) for _ in range(2)]
        # The router stays fixed at the baseline's INT8; only the experts are searched, and
        # quantized: their recipe's default disables (e.g. *router*) must not reach the router.
        model, state = mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0},
            fixed_quantization_config=_deny(
                {"quantizer_name": "*router.weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}}
            ),
            module_search_spaces=[
                {"module_name_patterns": ["0"], "quantization_formats": [_CANDIDATES["int8"]]}
            ],
            data_loader=data,
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, batch: output.sum(),
            num_calib_steps=2,
            num_score_steps=2,
        )
        replayed = mtq.quantize(
            torch.nn.Sequential(_ExpertsWithRouter()),
            mtq.get_auto_quantize_config(state),
            lambda m: [m(batch) for batch in data],
        )
    finally:
        QuantModuleRegistry.unregister(_ExpertsWithRouter)
    assert model[0].router.weight_quantizer.is_enabled
    assert _formats(replayed, ("0.router",)) == _formats(model, ("0.router",))


class _LinearOverExperts(torch.nn.Linear):
    """A searched linear layer with a per-weight module under it."""

    def __init__(self):
        super().__init__(16, 16)
        self.experts = _Experts()

    def forward(self, x):
        return self.experts(super().forward(x))


def test_a_per_weight_module_under_a_searched_module_is_refused_before_calibration():
    # The linear's candidates would configure the experts' quantizers too.
    model = torch.nn.Sequential(_LinearOverExperts())
    QuantModuleRegistry.register({_LinearOverExperts: "test.LinearOverExperts"})(
        QuantModuleRegistry[torch.nn.Linear]
    )
    try:
        with pytest.raises(ValueError, match="inside 0"):
            mtq.auto_quantize(
                model,
                constraints={"effective_bits": 16.0},
                quantization_formats=[(copy.deepcopy(_CANDIDATES["int8"]), "int8")],
                data_loader=[torch.randn(2, 4, 16) for _ in range(2)],
                forward_step=lambda model, batch: model(batch),
                loss_func=lambda output, batch: output.sum(),
                num_calib_steps=2,
                num_score_steps=2,
            )
    finally:
        QuantModuleRegistry.unregister(_LinearOverExperts)
    assert not any(isinstance(module, QuantModule) for module in model.modules())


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


_INT8_EXPERT_WEIGHTS = {
    "quantizer_name": "*experts.w[12]_weight_quantizer",
    "cfg": {"num_bits": 8, "axis": 0},
}


def _with_experts_fixed_at_int8(stages=1, role="weight", cfg=None, extra=None, **kwargs):
    data = [torch.randn(2, 4, 16) for _ in range(2)]
    int8 = {"num_bits": 8, "axis": 0 if role == "weight" else None}
    return mtq.auto_quantize(
        _Model(),
        constraints={"effective_bits": 16.0},
        fixed_quantization_config=_deny(
            {
                "quantizer_name": f"*experts.w[12]_{role}_quantizer",
                "cfg": cfg or (int8 if stages == 1 else [int8] * stages),
            },
            *([extra] if extra else []),
        ),
        module_search_spaces=[
            {"module_name_patterns": ["dense"], "quantization_formats": [_CANDIDATES["int8"]]}
        ],
        data_loader=data,
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, batch: output.sum(),
        num_calib_steps=2,
        num_score_steps=2,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("stages", "role", "pattern"),
    [
        (1, "weight", "*w2*"),
        (2, "weight", "experts.w1_weight_quantizer.1"),
        # Weights left unquantized: the search still keeps the baseline's input quantizers.
        (1, "input", "experts.w1_input_quantizer"),
    ],
    ids=["weight", "stage", "inputs_only"],
)
def test_disabled_layers_naming_quantizers_of_a_fixed_per_weight_module_are_refused(
    stages, role, pattern
):
    # Replay would disable what the search kept at the fixed baseline's INT8.
    with pytest.raises(ValueError, match="disabled_layers pattern"):
        _with_experts_fixed_at_int8(stages, role, disabled_layers=[pattern])


def test_a_fixed_per_weight_module_takes_a_multi_format_list_config():
    # One W4A8 format on every weight: its INT4 and FP8 stages are not different formats.
    w4a8 = [_INT4_W, {"num_bits": (4, 3), "axis": None}]
    model, state = _with_experts_fixed_at_int8(cfg=w4a8)
    stats = state["candidate_stats"]["experts.quant_recipe"]
    assert stats["costs"] == [stats["uncompressed_cost"] / 4]
    replayed = _replayed(mtq.get_auto_quantize_config(state))
    assert _formats(replayed, ("experts",)) == _formats(model, ("experts",))


def test_a_fixed_per_weight_module_is_priced_at_its_weights_not_the_baselines_lowest_bits():
    # INT4 inputs give the baseline a 4-bit nominal cost, but the weights it fixes are INT8.
    _, state = _with_experts_fixed_at_int8(
        role="input", cfg={"num_bits": 4, "axis": None}, extra=_INT8_EXPERT_WEIGHTS
    )
    stats = state["candidate_stats"]["experts.quant_recipe"]
    assert stats["costs"] == [stats["uncompressed_cost"] / 2]


def test_a_fixed_per_weight_baseline_disabling_some_stages_is_refused():
    # Scoring would apply the enabled stage; export reads the disabled first stage as the whole.
    data = [torch.randn(2, 4, 16) for _ in range(2)]
    with pytest.raises(ValueError, match="only some stages"):
        mtq.auto_quantize(
            _Model(),
            constraints={"effective_bits": 16.0},
            fixed_quantization_config=_deny(
                {
                    "quantizer_name": "*experts.w[12]_weight_quantizer",
                    "cfg": [{"num_bits": (4, 3), "axis": None}, _INT4_W],
                },
                {"quantizer_name": "*experts.w[12]_weight_quantizer.0", "enable": False},
            ),
            module_search_spaces=[
                {"module_name_patterns": ["dense"], "quantization_formats": [_CANDIDATES["int8"]]}
            ],
            data_loader=data,
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, batch: output.sum(),
            num_calib_steps=2,
            num_score_steps=2,
        )


def test_disabled_layers_naming_quantizers_of_a_searched_per_weight_module_replay_exactly():
    # The searched experts' own entries follow the disable, so nothing needs refusing.
    model, state = _search("gradient", ["int8"], 8.0, disabled_layers=["*w2*"])
    replayed = _replayed(mtq.get_auto_quantize_config(state))
    assert _formats(replayed, ("experts",)) == _formats(model, ("experts",))


class _QuantTwoStageExperts(_QuantExperts):
    """Weights a wrapper sets up in two stages, which conversion makes plain quantizers."""

    def _setup(self):
        super()._setup()
        for name in ("w1", "w2"):
            stages = SequentialQuantizer(TensorQuantizer(), TensorQuantizer())
            setattr(self, f"{name}_weight_quantizer", stages)


@pytest.mark.parametrize("stages_from", ["list_config", "wrapper", "no_leading_disable"])
def test_a_dense_groups_stage_rules_leave_fixed_per_weight_stages_alone(stages_from):
    # The experts keep the baseline's weights; the dense winner disables a stage.
    two_stages = [{"num_bits": 8, "axis": 0}, {"num_bits": 8, "axis": 0}]
    if stages_from == "list_config":
        baseline = _deny({"quantizer_name": "*experts.w[12]_weight_quantizer", "cfg": two_stages})
    elif stages_from == "no_leading_disable":  # the search's disable-all still precedes it
        rule = {"quantizer_name": "*experts.w[12]_weight_quantizer", "cfg": two_stages}
        baseline = {"quant_cfg": [rule], "algorithm": "max"}
    else:  # enable-only, over the wrapper's stages
        baseline = _deny({"quantizer_name": "*experts.w[12]_weight_quantizer*", "enable": True})
        QuantModuleRegistry.unregister(_Experts)
        QuantModuleRegistry.register({_Experts: "test.PerWeightExperts"})(_QuantTwoStageExperts)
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
    replayed = _replayed(mtq.get_auto_quantize_config(state))
    assert _formats(replayed, ("experts",)) == _formats(model, ("experts",))


@pytest.mark.parametrize("method", ["kl_div_lowest", "aumann_shapley"])
def test_the_low_bit_context_and_corner_take_the_cheapest_resolved_format(method, monkeypatch):
    # Nominally the full-path candidate is the 4-bit one, but it leaves the experts BF16.
    taken = []
    if method == "kl_div_lowest":
        searcher = mtq.algorithms.AutoQuantizeKLDivSearcher
        context = searcher._context_recipe

        def record(self, hparam):
            taken.append((hparam, context(self, hparam)))
            return taken[-1][1]

        monkeypatch.setattr(searcher, "_context_recipe", record)
    else:
        set_all = shapley._AumannShapleyScoringSession._set_all_hparams

        def record(self, recipe_of):
            taken.extend((hparam, recipe_of(hparam)) for hparam in self.hparams)
            set_all(self, recipe_of)

        monkeypatch.setattr(shapley._AumannShapleyScoringSession, "_set_all_hparams", record)
    model, _ = _search(_METHODS[method], ["experts_path_no_op", "int8"], 16.0)
    [hparam] = model.experts._hparams_for_scoring
    # The reference forward runs every group unquantized; the context or corner, quantized.
    first = next(recipe for owner, recipe in taken if owner is hparam and not recipe.is_no_quant)
    assert "int8" in str(first).lower()


def test_an_expert_groups_stage_rules_leave_dense_baseline_stages_alone():
    # The experts' winner has a rule for another module's stage, a no-op in their own search;
    # the fixed dense layer holds the baseline's two stages, which a global copy would reach.
    two_stages = [{"num_bits": 8, "axis": 0}, {"num_bits": 8, "axis": 0}]
    experts = _deny(
        {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
        {"quantizer_name": "*dense.weight_quantizer.1", "enable": False},
    )
    data = [torch.randn(2, 4, 16) for _ in range(2)]
    model, state = mtq.auto_quantize(
        _Model(),
        constraints={"effective_bits": 16.0},
        fixed_quantization_config=_deny(
            {"quantizer_name": "*dense.weight_quantizer", "cfg": two_stages}
        ),
        module_search_spaces=[
            {
                "module_name_patterns": ["experts"],
                "quantization_formats": [experts],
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
    assert _formats(replayed, ("dense",)) == _formats(model, ("dense",))


class _HardDisabledQuantizer(TensorQuantizer):
    """A handle that behaves differently from the plain quantizer the search would swap in."""


def test_per_weight_quantizer_subclasses_are_refused_before_calibration():
    class _QuantHardExperts(_QuantExperts):
        def _setup(self):
            super()._setup()
            self.w1_input_quantizer = _HardDisabledQuantizer()

    QuantModuleRegistry.unregister(_Experts)
    QuantModuleRegistry.register({_Experts: "test.PerWeightExperts"})(_QuantHardExperts)
    with pytest.raises(ValueError, match="_HardDisabledQuantizer"):
        _search("gradient", ["int8"], 16.0)


def test_groups_without_per_weight_modules_keep_the_nominal_ladder(monkeypatch):
    model, _ = _search("gradient", ["int8", "int4_weight_only"], 16.0)
    [hparam] = model.dense._hparams_for_scoring
    hparam._ladder = None
    # Resolved costs reduce over process groups; dense groups need none of them.
    monkeypatch.setattr(QuantRecipeHparam, "get_cost", lambda *args, **kwargs: 1 / 0)
    assert hparam._cost_ladder == list(hparam.choices)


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


def test_per_weight_settings_name_quantizer_attributes_literally():
    module = torch.nn.Module()
    module.add_module("w[0]_weight_quantizer", TensorQuantizer())
    _apply_per_weight_settings(module, {"w[0]_weight_quantizer": (None, False)})
    assert not getattr(module, "w[0]_weight_quantizer").is_enabled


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
