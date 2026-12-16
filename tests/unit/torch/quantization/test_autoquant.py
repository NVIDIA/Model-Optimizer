# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import copy
import io
import os
import sys
import warnings
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from _test_utils.torch.distributed.utils import bounded_collectives
from _test_utils.torch.quantization.models import SimpleConv, SimpleConvLinear, SimpleLinear
from packaging.version import Version
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.model_quant as model_quant
from modelopt.torch.quantization import model_calib
from modelopt.torch.quantization._auto_quantize_cost import (
    EXCLUDED_MODULE_NAME_PATTERNS_KEY,
    _get_module_weights,
    get_auto_quantize_cost_model,
    infer_active_moe_expert_ratio,
)
from modelopt.torch.quantization._auto_quantize_shapley import AutoQuantizeAumannShapleySearcher
from modelopt.torch.quantization.algorithms import (
    AutoQuantizeGradientSearcher,
    QuantRecipe,
    QuantRecipeHparam,
    _AutoQuantizeGradientScoringSession,
    _get_kl_div_loss,
    _get_log_prob,
    _module_search_space_signature,
    _save_together,
    _whole_over,
    estimate_quant_compression,
)
from modelopt.torch.quantization.config import (
    _base_disable_all,
    _default_disabled_quantizer_cfg,
    _load_quantizer_attribute_dict,
)
from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.utils import safe_load, safe_save
from modelopt.torch.utils.distributed import (
    DistributedProcessGroup,
    DistributionPlan,
    ParallelState,
    set_distribution_plan,
)
from modelopt.torch.utils.moe import register_torch_a2a


class _AttentionLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(32, 32)
        self.k_proj = torch.nn.Linear(32, 32)
        self.v_proj = torch.nn.Linear(32, 32)
        self.o_proj = torch.nn.Linear(32, 32)

    def forward(self, x):
        for layer in [self.q_proj, self.k_proj, self.v_proj, self.o_proj]:
            x = layer(x)
        return x


class TransformerBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _AttentionLayer()
        self.mlp = torch.nn.Linear(32, 32)

    def forward(self, x):
        x = self.attn(x)
        x = self.mlp(x)
        return x

    def get_input(self):
        return torch.randn(1, 4, 32)


class _AutoQuantMoeModel(torch.nn.Module):
    def __init__(self, num_experts_attr="num_experts"):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(num_experts_per_tok=2))
        setattr(self.config.text_config, num_experts_attr, 8)
        self.mlp = torch.nn.Module()
        self.mlp.experts = torch.nn.ModuleList()
        for _ in range(2):
            expert = torch.nn.Module()
            expert.gate_proj = torch.nn.Linear(32, 32)
            expert.up_proj = torch.nn.Linear(32, 32)
            expert.down_proj = torch.nn.Linear(32, 32)
            self.mlp.experts.append(expert)
        self.mlp.shared_expert = torch.nn.Linear(32, 32)

    def forward(self, x):
        y = self.mlp.shared_expert(x)
        for expert in self.mlp.experts:
            y = y + expert.down_proj(expert.gate_proj(x) + expert.up_proj(x))
        return y

    def get_input(self):
        return torch.randn(1, 4, 32)


class _ScoredMoeExpert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(8, 8)
        self.up_proj = torch.nn.Linear(8, 8)
        self.down_proj = torch.nn.Linear(8, 8)

    def forward(self, x):
        return self.down_proj(self.gate_proj(x) + self.up_proj(x))


class _ScoredMoeMlp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = torch.nn.ModuleList([_ScoredMoeExpert(), _ScoredMoeExpert()])

    def forward(self, x):
        output = torch.zeros_like(x)
        for expert in self.experts:
            output = output + expert(x)
        return output


class _ScoredMoeLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _ScoredMoeMlp()

    def forward(self, x):
        return self.mlp(x)


class _ScoredMoeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_ScoredMoeLayer()])

    def forward(self, x):
        return self.layers[0](x)


@pytest.mark.parametrize(
    ("quant_cfg", "other_quant_cfg", "is_less_than"),
    [
        (mtq.FP8_DEFAULT_CFG, None, True),
        (mtq.NVFP4_DEFAULT_CFG, mtq.FP8_DEFAULT_CFG, True),
        (None, mtq.INT8_DEFAULT_CFG, False),
    ],
)
def test_quant_recipe(quant_cfg, other_quant_cfg, is_less_than):
    qr_this = QuantRecipe(quant_cfg)
    qr_other = QuantRecipe(other_quant_cfg)
    assert (qr_this < qr_other) == is_less_than

    qr_this_duplicate = QuantRecipe(quant_cfg)
    assert qr_this_duplicate == qr_this


@pytest.mark.parametrize("numerics", ["nvfp4", "nvfp4_static"])
def test_nvfp4_numerics_priced_at_stored_bits(numerics):
    # Dynamic and static NVFP4 store the same 4-bit values plus one FP8 scale per 16 elements.
    weight_cfg = _load_quantizer_attribute_dict(f"configs/numerics/{numerics}")
    quant_cfg = {
        "quant_cfg": [
            *_base_disable_all,
            {"quantizer_name": "*weight_quantizer", "cfg": weight_cfg},
        ],
        "algorithm": "max",
    }
    assert estimate_quant_compression(mtq.config.QuantizeConfig(**quant_cfg)) == 4.5 / 16


def test_module_search_space_signature_is_canonical_and_uses_full_configs():
    fp8_recipe = QuantRecipe(mtq.FP8_DEFAULT_CFG)
    int8_recipe = QuantRecipe(mtq.INT8_DEFAULT_CFG)

    def signature(recipes):
        return _module_search_space_signature(
            [
                {
                    "module_name_patterns": ("*mlp*",),
                    "quant_recipes": recipes,
                    "allow_no_quant": False,
                }
            ]
        )

    assert signature([fp8_recipe, int8_recipe]) == signature([int8_recipe, fp8_recipe])

    custom_max_cfg = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    custom_max_cfg["quant_cfg"].append({"quantizer_name": "unused_quantizer", "enable": False})
    custom_mse_cfg = copy.deepcopy(custom_max_cfg)
    custom_mse_cfg["algorithm"] = "mse"
    max_recipe = QuantRecipe(custom_max_cfg, name="CUSTOM_MODULE_0_0")
    mse_recipe = QuantRecipe(custom_mse_cfg, name="CUSTOM_MODULE_0_0")

    assert str(max_recipe) == str(mse_recipe)
    assert max_recipe != mse_recipe
    assert signature([max_recipe]) != signature([mse_recipe])


def test_quant_recipe_hparam():
    model_test = torch.nn.Linear(4, 16)
    model_ref = torch.nn.Linear(4, 16)
    model_ref.load_state_dict(model_test.state_dict())

    model_test = mtq.quantize(model_test, mtq.INT8_DEFAULT_CFG)
    model_ref = mtq.quantize(model_ref, mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)

    search_recipes = [
        QuantRecipe(mtq.INT8_DEFAULT_CFG),
        QuantRecipe(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG),
    ]
    hparam = QuantRecipeHparam(
        search_recipes,
        quant_modules=[model_test],
    )
    model_test._register_hparam("quant_recipe", hparam)
    assert model_test.quant_recipe == QuantRecipe(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    assert model_test.get_hparam("quant_recipe").choices == sorted(
        [*search_recipes, QuantRecipe(quant_cfg=None)]
    )

    model_test.quant_recipe = QuantRecipe(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    inputs = torch.randn(1, 4, 4)
    output_test = model_test(inputs)
    output_ref = model_ref(inputs)

    assert torch.allclose(output_test, output_ref)


def test_quant_recipe_hparam_cost_weight():
    model_test = mtq.quantize(torch.nn.Linear(4, 16), mtq.INT8_DEFAULT_CFG)
    search_recipes = [QuantRecipe(mtq.INT8_DEFAULT_CFG)]
    hparam = QuantRecipeHparam(
        search_recipes,
        quant_modules=[model_test],
        quant_module_names=["layers.0.mlp.experts.0.down_proj"],
        cost_weight=0.25,
    )

    dense_cost = hparam.get_cost(QuantRecipe(quant_cfg=None))
    int8_cost = hparam.get_cost(QuantRecipe(mtq.INT8_DEFAULT_CFG))

    assert dense_cost == pytest.approx(model_test.weight.numel() * 0.25)
    assert int8_cost == pytest.approx(model_test.weight.numel() * 0.25 * 0.5)


def test_quant_recipe_hparam_zero_cost_weight():
    model_test = mtq.quantize(torch.nn.Linear(4, 16), mtq.INT8_DEFAULT_CFG)
    hparam = QuantRecipeHparam(
        [QuantRecipe(mtq.INT8_DEFAULT_CFG)],
        quant_modules=[model_test],
        quant_module_names=["visual.blocks.0.attn.qkv"],
        cost_weight=0.0,
    )

    assert hparam.get_cost(QuantRecipe(quant_cfg=None)) == pytest.approx(0.0)
    assert hparam.get_cost(QuantRecipe(mtq.INT8_DEFAULT_CFG)) == pytest.approx(0.0)


def test_quant_recipe_hparam_cost_weight_and_effective_bits_compose():
    """cost_weight (active_moe) and effective_bits stack multiplicatively in get_cost."""
    model_test = mtq.quantize(torch.nn.Linear(4, 16), mtq.NVFP4_DEFAULT_CFG)
    numel = model_test.weight.numel()
    hparam = QuantRecipeHparam(
        [QuantRecipe(mtq.NVFP4_DEFAULT_CFG)],
        quant_modules=[model_test],
        quant_module_names=["layers.0.mlp.experts.0.down_proj"],
        cost_weight=0.03125,
    )

    # NVFP4's library-default effective_bits (4.5, from configs/numerics/nvfp4) stacks with cost_weight:
    # numel * cost_weight * (effective_bits / 16).
    assert hparam.get_cost(QuantRecipe(mtq.NVFP4_DEFAULT_CFG)) == pytest.approx(
        numel * 0.03125 * (4.5 / 16)
    )
    # A recipe-level effective_bits override (8.0) wins over the library default and still stacks.
    override = QuantRecipe({**mtq.NVFP4_DEFAULT_CFG, "effective_bits": 8.0}, name="NVFP4_8B")
    assert hparam.get_cost(override) == pytest.approx(numel * 0.03125 * 0.5)


def test_auto_quantize_cost_model_excludes_module_name_patterns():
    cost_model = get_auto_quantize_cost_model("weight")
    cost_constraints = {EXCLUDED_MODULE_NAME_PATTERNS_KEY: ["*visual*", "*vision_tower*", "*mtp*"]}

    # Modules whose name matches an excluded pattern contribute zero cost weight.
    assert cost_model.module_cost_weight(["model.visual.blocks.0.attn.qkv"], cost_constraints) == 0
    assert cost_model.module_cost_weight(["model.mtp.layers.0.mlp"], cost_constraints) == 0
    # Non-excluded modules keep full weight.
    assert cost_model.module_cost_weight(["lm_head"], cost_constraints) == 1.0
    # A group is only excluded when *all* of its module names match; a mixed group is not.
    assert (
        cost_model.module_cost_weight(
            ["model.visual.blocks.0.attn.qkv", "lm_head"], cost_constraints
        )
        == 1.0
    )


@pytest.mark.parametrize("first_proj", ["gate_up_proj", "up_proj"])
def test_active_moe_cost_model_counts_fused_experts_without_weight(first_proj):
    fused_experts = torch.nn.Module()
    setattr(fused_experts, first_proj, torch.nn.Parameter(torch.empty(2, 3, 5)))
    fused_experts.down_proj = torch.nn.Parameter(torch.empty(2, 5, 3))
    cost_model = get_auto_quantize_cost_model("active_moe")
    cost_constraints = {
        "active_moe_expert_ratio": 0.25,
        EXCLUDED_MODULE_NAME_PATTERNS_KEY: ["*visual*"],
    }

    # Fused experts expose no `.weight`; their weights are both projections,
    # gated (gate_up_proj) or not (up_proj).
    assert _get_module_weights(fused_experts) == [
        getattr(fused_experts, first_proj),
        fused_experts.down_proj,
    ]
    # Routed MoE experts are scaled by the active-expert ratio; excluded modules drop to zero.
    assert cost_model.module_cost_weight(["layers.0.mlp.experts"], cost_constraints) == 0.25
    assert cost_model.module_cost_weight(["model.visual.blocks.0.attn.qkv"], cost_constraints) == 0


@pytest.mark.parametrize("num_experts_attr", ["num_experts", "num_local_experts"])
def test_auto_quantize_active_moe_cost_model(num_experts_attr):
    model = _AutoQuantMoeModel(num_experts_attr)

    _, search_history = mtq.auto_quantize(
        model,
        constraints={"effective_bits": 6.0, "cost_model": "active_moe"},
        quantization_formats=[mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG],
        data_loader=[model.get_input() for _ in range(2)],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        num_calib_steps=2,
        num_score_steps=2,
    )

    assert search_history["cost_model"] == "active_moe"
    assert search_history["active_moe_expert_ratio"] == pytest.approx(0.25)
    weighted_no_quant_cost = sum(
        stats["costs"][-1] for stats in search_history["candidate_stats"].values()
    )
    assert search_history["cost_denominator"] == pytest.approx(weighted_no_quant_cost)
    routed_stats = [
        stats
        for stats in search_history["candidate_stats"].values()
        if any("mlp.experts" in name for name in stats["module_names"])
    ]
    shared_stats = [
        stats
        for stats in search_history["candidate_stats"].values()
        if any("mlp.shared_expert" in name for name in stats["module_names"])
    ]
    assert routed_stats
    assert shared_stats
    assert all(stats["cost_weight"] == pytest.approx(0.25) for stats in routed_stats)
    assert all(stats["cost_weight"] == pytest.approx(1.0) for stats in shared_stats)
    assert all("active_costs" not in stats for stats in search_history["candidate_stats"].values())


def test_auto_quantize_module_search_spaces_keep_fixed_routed_experts_costed():
    """A one-format routed rule is fixed in the LP but retained in active-MoE cost."""
    model = _AutoQuantMoeModel()
    int4_recipe = QuantRecipe(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    int8_recipe = QuantRecipe(mtq.INT8_DEFAULT_CFG)
    no_quant_recipe = QuantRecipe(None)

    searched_model, search_history = mtq.auto_quantize(
        model,
        constraints={"effective_bits": 6.0, "cost_model": "active_moe"},
        quantization_formats=[mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG],
        module_search_spaces=[
            {
                "module_name_patterns": ["*mlp.experts*"],
                "quantization_formats": [mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG],
                "allow_no_quant": False,
            },
            {
                "module_name_patterns": ["*mlp.shared_expert*"],
                "quantization_formats": [
                    mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
                    mtq.INT8_DEFAULT_CFG,
                ],
                "allow_no_quant": False,
            },
        ],
        data_loader=[model.get_input() for _ in range(2)],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        num_calib_steps=2,
        num_score_steps=2,
    )

    stats = search_history["candidate_stats"]
    routed = next(
        candidate
        for candidate in stats.values()
        if any("mlp.experts" in name for name in candidate["module_names"])
    )
    shared = next(
        candidate
        for candidate in stats.values()
        if any("mlp.shared_expert" in name for name in candidate["module_names"])
    )

    assert routed["formats"] == [int4_recipe]
    assert routed["allow_no_quant"] is False
    assert routed["cost_weight"] == pytest.approx(0.25)
    assert routed["costs"] == pytest.approx([routed["uncompressed_cost"] * 0.25])
    assert no_quant_recipe not in routed["formats"]
    assert shared["formats"] == [int4_recipe, int8_recipe]
    assert shared["allow_no_quant"] is False
    assert no_quant_recipe not in shared["formats"]
    assert search_history["cost_denominator"] == pytest.approx(
        sum(candidate["uncompressed_cost"] for candidate in stats.values())
    )
    routed_best = [
        recipe
        for name, recipe in search_history["best"]["recipe"].items()
        if any("mlp.experts" in module for module in stats[name]["module_names"])
    ]
    assert routed_best and all(recipe == int4_recipe for recipe in routed_best)
    routed_hparam = searched_model.mlp.experts[0].gate_proj.get_hparam("quant_recipe")
    assert not routed_hparam.is_configurable
    assert routed_hparam.active == int4_recipe


def test_auto_quantize_fixed_ptq_baseline_keeps_unmatched_routed_experts_costed():
    """A normal PTQ config fixes unmatched groups while explicit families remain searched."""
    model = _AutoQuantMoeModel()
    int4_recipe = QuantRecipe(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    no_quant_recipe = QuantRecipe(None)

    searched_model, search_history = mtq.auto_quantize(
        model,
        constraints={"effective_bits": 6.0, "cost_model": "active_moe"},
        fixed_quantization_config=mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
        module_search_spaces=[
            {
                "module_name_patterns": ["*mlp.shared_expert*"],
                "quantization_formats": [
                    mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
                    mtq.INT8_DEFAULT_CFG,
                ],
                "allow_no_quant": False,
            }
        ],
        data_loader=[model.get_input() for _ in range(2)],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        num_calib_steps=2,
        num_score_steps=2,
    )

    stats = search_history["candidate_stats"]
    routed_name, routed = next(
        (name, candidate)
        for name, candidate in stats.items()
        if any("mlp.experts" in module for module in candidate["module_names"])
    )
    shared = next(
        candidate
        for candidate in stats.values()
        if any("mlp.shared_expert" in module for module in candidate["module_names"])
    )

    assert search_history["quantization_formats_signature"] == ()
    assert search_history["fixed_quantization_config_signature"] == int4_recipe.checkpoint_signature
    assert routed["formats"] == [int4_recipe]
    assert routed["is_fixed"] is True
    assert routed["allow_no_quant"] is False
    assert routed["cost_weight"] == pytest.approx(0.25)
    assert no_quant_recipe not in routed["formats"]
    assert shared["is_fixed"] is False
    assert search_history["best"]["recipe"][routed_name] == int4_recipe
    routed_hparam = searched_model.mlp.experts[0].gate_proj.get_hparam("quant_recipe")
    assert not routed_hparam.is_configurable
    assert routed_hparam.is_fixed
    assert routed_hparam.active == int4_recipe

    exported = mtq.get_auto_quantize_config(search_history)
    fixed_entries = search_history["fixed_quantization_config"]["quant_cfg"]
    assert exported["quant_cfg"][: len(fixed_entries)] == fixed_entries


def test_auto_quantize_fixed_ptq_baseline_honors_full_model_disables():
    model = TransformerBlock()
    fixed_config = copy.deepcopy(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    fixed_config["quant_cfg"].append({"quantizer_name": "*attn.o_proj*", "enable": False})

    searched_model, search_history = mtq.auto_quantize(
        model,
        constraints={"effective_bits": 8.0},
        fixed_quantization_config=fixed_config,
        module_search_spaces=[
            {
                "module_name_patterns": ["*mlp*"],
                "quantization_formats": [
                    mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
                    mtq.INT8_DEFAULT_CFG,
                ],
            }
        ],
        data_loader=[model.get_input()],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        num_calib_steps=1,
        num_score_steps=1,
    )

    o_proj_hparam = searched_model.attn.o_proj.get_hparam("quant_recipe")
    assert o_proj_hparam.is_fixed
    assert o_proj_hparam.active == QuantRecipe(None)
    o_proj_stats = next(
        candidate
        for candidate in search_history["candidate_stats"].values()
        if candidate["module_names"] == ["attn.o_proj"]
    )
    assert o_proj_stats["costs"] == [o_proj_stats["uncompressed_cost"]]
    exported = mtq.get_auto_quantize_config(search_history)
    assert any(
        entry["quantizer_name"] == "*attn.o_proj*" and entry["enable"] is False
        for entry in exported["quant_cfg"]
    )


def test_auto_quantize_fixed_ptq_baseline_isolated_from_search_calibration(monkeypatch):
    model = TransformerBlock()
    calibration_states = []
    original_calibrate = model_quant.calibrate

    def recording_calibrate(model, algorithm="max", forward_loop=None):
        algorithm_name = algorithm.get("method") if isinstance(algorithm, dict) else algorithm
        calibration_states.append(
            {
                "algorithm": algorithm_name,
                "fixed_enabled": model.attn.q_proj.weight_quantizer.is_enabled,
                "fixed_num_bits": model.attn.q_proj.weight_quantizer.num_bits,
            }
        )
        return original_calibrate(model, algorithm=algorithm, forward_loop=forward_loop)

    monkeypatch.setattr(model_quant, "calibrate", recording_calibrate)

    searched_model, _ = mtq.auto_quantize(
        model,
        constraints={"effective_bits": 8.0},
        fixed_quantization_config=mtq.FP8_DEFAULT_CFG,
        module_search_spaces=[
            {
                "module_name_patterns": ["*mlp*"],
                "quantization_formats": [mtq.INT4_AWQ_CFG],
            }
        ],
        data_loader=[model.get_input()],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        num_calib_steps=1,
        num_score_steps=1,
    )

    awq_state = next(state for state in calibration_states if "awq" in state["algorithm"])
    fp8_state = next(state for state in calibration_states if state["algorithm"] == "max")
    assert not awq_state["fixed_enabled"]
    assert fp8_state["fixed_enabled"]
    assert fp8_state["fixed_num_bits"] == (4, 3)
    assert searched_model.attn.q_proj.weight_quantizer.is_enabled
    assert searched_model.attn.q_proj.weight_quantizer.num_bits == (4, 3)


def test_auto_quantize_fixed_ptq_baseline_rejects_global_formats():
    with pytest.raises(ValueError, match="cannot be combined"):
        mtq.auto_quantize(
            TransformerBlock(),
            quantization_formats=[mtq.INT8_DEFAULT_CFG],
            fixed_quantization_config=mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
            module_search_spaces=[
                {
                    "module_name_patterns": ["*mlp*"],
                    "quantization_formats": [mtq.INT8_DEFAULT_CFG],
                }
            ],
        )


def test_auto_quantize_fixed_ptq_baseline_requires_explicit_search_spaces():
    with pytest.raises(ValueError, match="requires at least one explicit"):
        mtq.auto_quantize(
            TransformerBlock(),
            fixed_quantization_config=mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
        )


@pytest.mark.parametrize("formats", ["FP8_DEFAULT_CFG", mtq.FP8_DEFAULT_CFG])
def test_auto_quantize_rejects_non_sequence_global_formats(formats):
    with pytest.raises(TypeError, match="`quantization_formats` must be a sequence"):
        mtq.auto_quantize(TransformerBlock(), quantization_formats=formats)


@pytest.mark.parametrize("formats", [[], [None], ()])
def test_auto_quantize_rejects_empty_global_formats(formats):
    with pytest.raises(ValueError, match="`quantization_formats` must"):
        mtq.auto_quantize(TransformerBlock(), quantization_formats=formats)


def test_process_quantization_formats_preserves_explicit_tuple_name():
    assert model_quant._process_quantization_formats(
        [(mtq.FP8_DEFAULT_CFG, "named_fp8")], "CUSTOM"
    ) == [(mtq.FP8_DEFAULT_CFG, "named_fp8")]


@pytest.mark.parametrize("formats", ["FP8_DEFAULT_CFG", mtq.FP8_DEFAULT_CFG, ()])
def test_auto_quantize_rejects_non_list_module_formats(formats):
    with pytest.raises(
        TypeError, match=r"module_search_spaces\.quantization_formats must be a list"
    ):
        mtq.auto_quantize(
            TransformerBlock(),
            quantization_formats=[mtq.INT8_DEFAULT_CFG],
            module_search_spaces=[
                {
                    "module_name_patterns": ["*mlp*"],
                    "quantization_formats": formats,
                }
            ],
        )


@pytest.mark.parametrize("formats", [[], [None]])
def test_auto_quantize_rejects_empty_module_formats(formats):
    with pytest.raises(ValueError, match=r"module_search_spaces\.quantization_formats must"):
        mtq.auto_quantize(
            TransformerBlock(),
            quantization_formats=[mtq.INT8_DEFAULT_CFG],
            module_search_spaces=[
                {
                    "module_name_patterns": ["*mlp*"],
                    "quantization_formats": formats,
                }
            ],
        )


def test_gradient_search_config_none_score_func_does_not_warn():
    """An explicitly empty score_func must not emit the ignored-value warning."""
    searcher = AutoQuantizeGradientSearcher()

    def forward_backward_step(model, data):
        pass

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        config = searcher.sanitize_search_config(
            {
                "score_func": None,
                "data_loader": [object()],
                "forward_step": lambda model, data: None,
                "forward_backward_step": forward_backward_step,
            }
        )

    assert not any("`score_func` is ignored" in str(warning.message) for warning in caught)
    assert "score_func" not in config
    assert config["forward_backward_step"] is forward_backward_step


def test_auto_quantize_fixed_module_isolated_from_unrelated_calibration(monkeypatch):
    model = TransformerBlock()
    calibration_states = []
    original_calibrate = model_quant.calibrate

    def recording_calibrate(model, algorithm="max", forward_loop=None):
        algorithm_name = algorithm.get("method") if isinstance(algorithm, dict) else algorithm
        weight_quantizer = model.mlp.weight_quantizer
        calibration_states.append(
            {
                "algorithm": algorithm_name,
                "enabled": weight_quantizer.is_enabled,
                "num_bits": weight_quantizer.num_bits,
                "quantizer_id": id(weight_quantizer),
            }
        )
        return original_calibrate(model, algorithm=algorithm, forward_loop=forward_loop)

    monkeypatch.setattr(model_quant, "calibrate", recording_calibrate)

    searched_model, _ = mtq.auto_quantize(
        model,
        constraints={"effective_bits": 6.0},
        quantization_formats=[mtq.INT4_AWQ_CFG],
        module_search_spaces=[
            {
                "module_name_patterns": ["*mlp*"],
                "quantization_formats": [mtq.FP8_DEFAULT_CFG],
                "allow_no_quant": False,
            }
        ],
        data_loader=[model.get_input()],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        num_calib_steps=1,
        num_score_steps=1,
    )

    awq_state = next(state for state in calibration_states if "awq" in state["algorithm"])
    fp8_state = next(state for state in calibration_states if state["algorithm"] == "max")
    assert not awq_state["enabled"]
    assert fp8_state["enabled"]
    assert fp8_state["num_bits"] == (4, 3)
    assert awq_state["quantizer_id"] != fp8_state["quantizer_id"]
    assert id(searched_model.mlp.weight_quantizer) == fp8_state["quantizer_id"]
    assert searched_model.mlp.weight_quantizer.pre_quant_scale is None
    assert not searched_model.mlp.get_hparam("quant_recipe").is_configurable
    assert searched_model.mlp.get_hparam("quant_recipe").active == QuantRecipe(mtq.FP8_DEFAULT_CFG)


def test_auto_quantize_rejects_infeasible_resolved_module_search_space(monkeypatch):
    def unexpected_calibration(*args, **kwargs):
        pytest.fail("infeasible search should fail before calibration")

    monkeypatch.setattr(model_quant, "calibrate", unexpected_calibration)
    model = TransformerBlock()

    with pytest.raises(ValueError, match=r"minimum achievable effective bits is 8\.0000"):
        mtq.auto_quantize(
            model,
            constraints={"effective_bits": 6.0},
            quantization_formats=[mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG],
            module_search_spaces=[
                {
                    "module_name_patterns": ["*"],
                    "quantization_formats": [mtq.FP8_DEFAULT_CFG],
                    "allow_no_quant": False,
                }
            ],
            data_loader=[model.get_input()],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
        )


def test_auto_quantize_module_search_space_cannot_split_runtime_group():
    model = TransformerBlock()

    with pytest.raises(ValueError, match="partially matches runtime-grouped modules"):
        mtq.auto_quantize(
            model,
            constraints={"effective_bits": 6.0},
            quantization_formats=[
                mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
                mtq.INT8_DEFAULT_CFG,
            ],
            module_search_spaces=[
                {
                    "module_name_patterns": ["*q_proj"],
                    "quantization_formats": [mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG],
                    "allow_no_quant": False,
                }
            ],
            data_loader=[model.get_input()],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
        )


def test_active_moe_ratio_requires_single_config_object():
    model = torch.nn.Module()
    model.config = SimpleNamespace(
        num_experts_per_tok=2,
        text_config=SimpleNamespace(num_experts=8),
    )

    assert infer_active_moe_expert_ratio(model) is None


def test_active_moe_search_prefers_budget_lower_bound():
    searcher = AutoQuantizeGradientSearcher()
    searcher.config = {"cost_model": "active_moe"}
    searcher.cost_model = "active_moe"
    searcher.candidate_stats = {
        "layers.0.mlp.quant_recipe": {
            "formats": ["under_budget", "near_budget"],
            "costs": [1.0, 4.95],
            "scores": [0.0, 10.0],
        }
    }

    best_recipes, is_satisfied = searcher.run_search_with_stats(5.0)

    assert is_satisfied
    assert best_recipes["layers.0.mlp.quant_recipe"]["format"] == "near_budget"


# use this config to test custom quantization config
INT8_CUSTOM_QUANT_TEST_CFG = {
    "quant_cfg": [
        *_base_disable_all,
        {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
        {"quantizer_name": "*input_quantizer", "cfg": {"num_bits": 8, "axis": None}},
        *_default_disabled_quantizer_cfg,
    ],
    "algorithm": "smoothquant",
}


_BLOCKWISE_INT8 = [mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG]
_AWQ_SMOOTHQUANT = [mtq.INT4_AWQ_CFG, mtq.INT8_SMOOTHQUANT_CFG]
_AWQ_CUSTOM = [mtq.INT4_AWQ_CFG, INT8_CUSTOM_QUANT_TEST_CFG]
_SMOOTHQUANT_ONLY = [mtq.INT8_SMOOTHQUANT_CFG]
_NONE_SMOOTHQUANT = [None, mtq.INT8_SMOOTHQUANT_CFG]
# `algorithm: []` calibrates nothing and so adds no mode for the search to drop.
_BLOCKWISE_UNCALIBRATED_INT8 = [
    mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
    {**mtq.INT8_DEFAULT_CFG, "algorithm": []},
]


# A covering set rather than the full model x formats x method product: every model, format
# list and method appears at least once, and the methods only differ in how candidates are scored.
@pytest.mark.parametrize(
    ("model_cls", "search_formats", "min_bits", "search_bits", "method"),
    [
        (SimpleConv, _BLOCKWISE_INT8, 4.0, 6.0, "gradient"),
        (SimpleConvLinear, _AWQ_SMOOTHQUANT, 4.0, 6.0, "gradient"),
        (TransformerBlock, _NONE_SMOOTHQUANT, 8.0, 11.0, "gradient"),
        (SimpleLinear, _AWQ_CUSTOM, 4.0, 6.0, "kl_div"),
        (TransformerBlock, _SMOOTHQUANT_ONLY, 8.0, 11.0, "kl_div"),
        (SimpleConvLinear, _BLOCKWISE_INT8, 4.0, 6.0, "kl_div"),
        (SimpleConv, _AWQ_SMOOTHQUANT, 4.0, 6.0, "aumann_shapley"),
        (SimpleLinear, _NONE_SMOOTHQUANT, 8.0, 11.0, "aumann_shapley"),
        (TransformerBlock, _AWQ_CUSTOM, 4.0, 6.0, "aumann_shapley"),
        (SimpleLinear, _BLOCKWISE_UNCALIBRATED_INT8, 4.0, 6.0, "gradient"),
    ],
)
def test_auto_quantize(model_cls, search_formats, min_bits, search_bits, method):
    model = model_cls()

    def loss_func(output):
        return output.sum()

    best_model, search_history = mtq.auto_quantize(
        model,
        constraints={"effective_bits": search_bits},
        quantization_formats=search_formats,
        data_loader=[model.get_input() for _ in range(2)],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        num_calib_steps=2,
        num_score_steps=2,
        verbose=True,
        method=method,
    )
    assert isinstance(search_history, dict)
    assert search_history["best"]["is_satisfied"]
    effective_bits_from_search = search_history["best"]["constraints"]["effective_bits"]
    assert effective_bits_from_search <= search_bits and effective_bits_from_search >= min_bits, (
        "Search failed!"
    )

    if model_cls == TransformerBlock:
        hparam = model.attn.q_proj.get_hparam("quant_recipe")
        for layer in [model.attn.k_proj, model.attn.v_proj]:
            assert layer.get_hparam("quant_recipe") == hparam
        assert ("attn.q_proj.quant_recipe" in search_history["candidate_stats"]) != (
            "attn.k_proj.quant_recipe" in search_history["candidate_stats"]
        )

    # test restore
    buffer = io.BytesIO()
    mto.save(best_model, buffer)
    buffer.seek(0)
    new_model = model_cls()
    new_model = mto.restore(new_model, buffer)

    input = model.get_input()
    output_ref = best_model(input)
    output_test = new_model(input)
    assert torch.allclose(output_ref, output_test)


@pytest.mark.parametrize(
    "method",
    [
        "gradient",
        "kl_div",
        {"method": "kl_div", "context_quant_level": "lowest"},
        {"method": "kl_div", "context_quant_level": 1},
    ],
)
def test_format_shards_merge_into_the_unsharded_search(tmp_path, monkeypatch, method):
    source = TransformerBlock()
    data = [source.get_input() for _ in range(2)]
    formats = [mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG, mtq.FP8_DEFAULT_CFG]

    def search(
        checkpoint, format_shard=None, model=None, calib_steps=2, score_steps=2, method=method
    ):
        return mtq.auto_quantize(
            copy.deepcopy(source) if model is None else model,
            constraints={"effective_bits": 6.0},
            quantization_formats=formats,
            # o_proj holds FP8, so its calibrated input scale shapes the mlp's scores.
            module_search_spaces=[
                {
                    "module_name_patterns": ["*o_proj*"],
                    "quantization_formats": [mtq.FP8_DEFAULT_CFG],
                    "allow_no_quant": False,
                }
            ],
            data_loader=data,
            forward_step=lambda model, batch: model(batch),
            loss_func=(lambda output, batch: output.sum()) if method == "gradient" else None,
            num_calib_steps=calib_steps,
            num_score_steps=score_steps,
            checkpoint=str(checkpoint),
            format_shard=format_shard,
            method=method,
        )

    _, expected = search(tmp_path / "full.pth")
    # A refused shard count hands the model back, so shard 0 then runs on that same model.
    model = copy.deepcopy(source)
    with pytest.raises(ValueError, match="format_shard count"):
        search(tmp_path / "refused.pth", (0, 99), model=model)
    shards = [tmp_path / f"shard{i}.pth" for i in range(2)]
    for i, shard in enumerate(shards):
        _, state = search(shard, (i, 2), model=model if i == 0 else None)
        assert not state["best"]["recipe"]
    # Each searched format is calibrated by one shard; o_proj's FP8 and a scoring context by both.
    calibrated = [set(safe_load(shard)["quantizer_states"]) for shard in shards]
    shared = calibrated[0] & calibrated[1]
    assert len(shared) == 1 + isinstance(method, dict) and len(calibrated[0] | calibrated[1]) == 3

    # Scores sum over batches, so a shard scored over fewer is refused.
    fewer = tmp_path / "fewer_steps.pth"
    search(fewer, (1, 2), score_steps=1)
    with pytest.raises(ValueError, match="num_score_steps"):
        model_quant.merge_auto_quantize_checkpoints([shards[0], fewer], str(tmp_path / "x.pth"))
    # A shard another rank wrote holds that rank's calibration, e.g. its own experts'.
    other_rank = tmp_path / "other_rank.pth"
    safe_save({**safe_load(shards[1]), "checkpoint_rank": 1}, other_rank)
    with pytest.raises(ValueError, match=r"search setups \(checkpoint_rank\)"):
        model_quant.merge_auto_quantize_checkpoints(
            [shards[0], other_rank], str(tmp_path / "w.pth")
        )
    # So are shards that recorded no counts, as earlier versions saved them.
    unlabeled = [tmp_path / f"unlabeled{i}.pth" for i in range(2)]
    for shard, path in zip(shards, unlabeled):
        state = safe_load(shard)
        del state["num_calib_steps"], state["num_score_steps"]
        safe_save(state, path)
    with pytest.raises(ValueError, match="num_calib_steps"):
        model_quant.merge_auto_quantize_checkpoints(unlabeled, str(tmp_path / "y.pth"))
    # Shards that price a group differently, e.g. one saved before a cost fix, are refused.
    for key, value in (("costs", None), ("weight_size", 1.0)):
        skewed = safe_load(shards[1])
        stats = next(iter(skewed["candidate_stats"].values()))
        stats[key] = [cost / 2 for cost in stats["costs"]] if value is None else value
        safe_save(skewed, tmp_path / f"skewed_{key}.pth")
        with pytest.raises(ValueError, match="different costs"):
            model_quant.merge_auto_quantize_shards(
                [safe_load(shards[0]), safe_load(tmp_path / f"skewed_{key}.pth")]
            )
    # A shard resumes its calibration and scores only under the counts that produced them.
    interrupted = safe_load(shards[0])
    interrupted["candidate_stats"] = {}  # as saved between calibration and scoring
    safe_save(interrupted, tmp_path / "interrupted.pth")
    with pytest.raises(ValueError, match="num_calib_steps"):
        search(tmp_path / "interrupted.pth", (0, 2), calib_steps=1)
    with pytest.raises(ValueError, match="num_score_steps"):
        search(shards[0], (0, 2), score_steps=1)
    resumed = search(tmp_path / "interrupted.pth", (0, 2))[1]["candidate_stats"]
    for name, stats in safe_load(shards[0])["candidate_stats"].items():
        assert resumed[name]["raw_scores"] == stats["raw_scores"]
    if method == "kl_div":  # saved before scoring options were recorded, it resumes as before
        unrecorded = safe_load(shards[0])
        del unrecorded["scoring_config"]
        safe_save(unrecorded, tmp_path / "unrecorded.pth")
        search(tmp_path / "unrecorded.pth", (0, 2))
        # An option this version does not know, such as a renamed one, is refused, not dropped.
        unknown = {"scoring_config": {"context": "lowest"}}
        safe_save({**unrecorded, **unknown}, tmp_path / "unknown.pth")
        with pytest.raises(ValueError, match="not known"):
            search(tmp_path / "unknown.pth", (0, 2))
        with pytest.raises(ValueError, match="not known"):
            mtq.get_auto_quantize_config({**expected, **unknown}, {"effective_bits": 6.0})
    if isinstance(method, dict):  # scores taken in another context neither resume nor merge
        level = method["context_quant_level"]
        other = {**method, "context_quant_level": 1 if level == "lowest" else "lowest"}
        with pytest.raises(ValueError, match="scoring options"):
            search(shards[0], (0, 2), method=other)
        search(tmp_path / "other1.pth", (1, 2), method=other)
        with pytest.raises(ValueError, match=r"search setups \(scoring_config\)"):
            model_quant.merge_auto_quantize_checkpoints(
                [shards[0], tmp_path / "other1.pth"], str(tmp_path / "z.pth")
            )
    if isinstance(method, dict) and method["context_quant_level"] == "lowest":  # 0 is the same
        zero = {**method, "context_quant_level": 0}
        search(shards[0], (0, 2), method=zero)
        search(tmp_path / "zero1.pth", (1, 2), method=zero)
        model_quant.merge_auto_quantize_checkpoints(
            [shards[0], tmp_path / "zero1.pth"], str(tmp_path / "zero.pth")
        )

    merged = tmp_path / "merged.pth"
    merge_states = model_quant.merge_auto_quantize_shards

    def merge_racing_a_writer(states):  # another writer creates it after the existence check
        merged.write_bytes(b"theirs")
        return merge_states(states)

    with monkeypatch.context() as patch:
        patch.setattr(model_quant, "merge_auto_quantize_shards", merge_racing_a_writer)
        with pytest.raises(FileExistsError):
            model_quant.merge_auto_quantize_checkpoints(shards, str(merged))
    assert merged.read_bytes() == b"theirs"  # neither overwritten nor removed
    merged.unlink()

    def disk_full(obj, f):  # writes part of the checkpoint, then fails
        f.write(b"partial")
        raise OSError("No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(model_quant, "safe_save", disk_full)
        with pytest.raises(OSError, match="No space"):
            model_quant.merge_auto_quantize_checkpoints(shards, str(merged))
    assert not merged.exists()  # so the merge can be retried
    model_quant.merge_auto_quantize_checkpoints(list(reversed(shards)), str(merged))
    # A rerun of shard 1 scores alike, but a merge with it holds another run's calibration.
    search(tmp_path / "rerun1.pth", (1, 2))
    model_quant.merge_auto_quantize_checkpoints(
        [shards[0], tmp_path / "rerun1.pth"], str(tmp_path / "rerun.pth")
    )
    assert safe_load(tmp_path / "rerun.pth")["search_id"] != safe_load(merged)["search_id"]
    # A shard that records no run, as none this release writes, is refused, not merged as "None".
    unrun = {k: v for k, v in safe_load(tmp_path / "rerun1.pth").items() if k != "search_id"}
    safe_save(unrun, tmp_path / "unrun1.pth")
    with pytest.raises(ValueError, match="only part of its provenance"):
        model_quant.merge_auto_quantize_checkpoints(
            [shards[0], tmp_path / "unrun1.pth"], str(tmp_path / "unrun.pth")
        )
    # Shards 0.49 wrote, recording no writer or run, merge into a file recording no run either, so
    # its resume takes a new search ID, not one every such merge would share.
    legacy = [tmp_path / f"legacy{index}.pth" for index in range(len(shards))]
    for shard, path in zip(shards, legacy):
        state = safe_load(shard)
        for key in ("checkpoint_rank", "checkpoint_world_size", "distribution_plan"):
            state.pop(key)
        for key in ("parallel_layout", "search_id"):
            state.pop(key)
        safe_save(state, path)
    model_quant.merge_auto_quantize_checkpoints(legacy, str(tmp_path / "legacy.pth"))
    assert safe_load(tmp_path / "legacy.pth")["search_id"] is None
    with pytest.raises(ValueError, match="format shard"):
        search(shards[0])
    _, state = search(merged, score_steps=1)  # unsharded, the counts may change to re-solve

    for name, stats in expected["candidate_stats"].items():
        assert state["candidate_stats"][name]["raw_scores"] == pytest.approx(stats["raw_scores"])
        if isinstance(method, dict) and len(stats["formats"]) > 1:
            # In a quantized context BF16 is measured too, not taken as 0.
            assert stats["raw_scores"][-1] > 0
    if isinstance(method, dict):
        # Context scores share a base damage; the solver must still spend the 6-bit budget.
        assert expected["best"]["constraints"]["effective_bits"] > 5.0
    assert state["best"]["recipe"] == expected["best"]["recipe"]
    # A re-solve from the saved state uses the search's method options (the context's LP).
    assert mtq.get_auto_quantize_config(
        safe_load(merged), {"effective_bits": 6.0}
    ) == mtq.get_auto_quantize_config(expected)


def test_auto_quantize_disable_layers():
    model = TransformerBlock()

    def loss_func(output):
        return output.sum()

    best_model, search_history = mtq.auto_quantize(
        model,
        constraints={"effective_bits": 8.0},
        quantization_formats=[
            mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
            mtq.INT8_DEFAULT_CFG,
        ],
        data_loader=[model.get_input() for _ in range(2)],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        disabled_layers=["*mlp*"],
        num_calib_steps=2,
        num_score_steps=2,
        verbose=True,
    )

    assert not best_model.mlp.input_quantizer.is_enabled


def test_auto_quantize_disabled_layers_no_poison():
    """disabled_layers must only affect the matched layers, not all subsequent layer groups."""
    model = TransformerBlock()

    best_model, _ = mtq.auto_quantize(
        model,
        constraints={"effective_bits": 8.0},
        quantization_formats=[mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG],
        data_loader=[model.get_input() for _ in range(2)],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        disabled_layers=["*mlp*"],
        num_calib_steps=2,
        num_score_steps=2,
    )

    assert not best_model.mlp.input_quantizer.is_enabled
    hparam = best_model.attn.q_proj.get_hparam("quant_recipe")
    assert QuantRecipe(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG) in hparam.choices


INT4INT8_AWQ_CFG = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {
            "quantizer_name": "*weight_quantizer",
            "cfg": [
                {"num_bits": 4, "block_sizes": {-1: 128, "type": "static"}},
                {"num_bits": 8, "axis": None},
            ],
            "enable": True,
        },
        {
            "quantizer_name": "*input_quantizer",
            "cfg": {"num_bits": 8, "axis": None},
            "enable": True,
        },
    ],
    "algorithm": "awq_lite",
}


@pytest.mark.parametrize("config", [mtq.INT4_AWQ_CFG, mtq.INT8_SMOOTHQUANT_CFG, INT4INT8_AWQ_CFG])
def test_pqs_folding(config):
    model_ref = SimpleLinear()
    state_dict_ref = copy.deepcopy(model_ref.state_dict())
    inputs = model_ref.get_input()
    mtq.quantize(model_ref, config, lambda model: model(inputs))

    model_test = SimpleLinear()
    model_test.load_state_dict(state_dict_ref)
    QuantRecipe.disable_folding_pqs_to_weights()
    mtq.quantize(model_test, config, lambda model: model(inputs))

    assert torch.allclose(model_ref(inputs), model_test(inputs))

    QuantRecipe.fold_pqs_to_weights(model_test)
    assert torch.allclose(model_ref(inputs), model_test(inputs))


def _test_data_parallel_auto_quantize(rank, size):
    model = SimpleLinear()
    # Each rank its own batches: only the data-parallel score sync makes their scores agree.
    torch.manual_seed(rank)

    model, search_history = mtq.auto_quantize(
        model,
        constraints={"effective_bits": 11.0},
        quantization_formats=[mtq.INT8_SMOOTHQUANT_CFG],
        data_loader=[model.get_input() for _ in range(2)],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        num_calib_steps=2,
        num_score_steps=2,
        verbose=True,
    )

    search_history_rank0 = DistributedProcessGroup.get_dist_syncd_obj(
        search_history if rank == 0 else None,
        DistributedProcessGroup(None),
        lambda a: a[0],
    )

    # quantizer_states contains tensors which can't be compared with ==
    sh = {k: v for k, v in search_history.items() if k != "quantizer_states"}
    sh0 = {k: v for k, v in search_history_rank0.items() if k != "quantizer_states"}

    # Assert that the costs, scores and searched recipes are the same across all ranks
    assert sh == sh0

    assert search_history["best"]["is_satisfied"]


def test_data_parallel_auto_quantize(cpu_dist_workers):
    cpu_dist_workers.run(_test_data_parallel_auto_quantize)


class _Branchy(torch.nn.Module):
    """A trunk every batch runs, and a branch only the batches asking for it run."""

    def __init__(self):
        super().__init__()
        self.trunk = torch.nn.Linear(16, 16)
        self.branch = torch.nn.Linear(16, 16)

    def forward(self, batch):
        out = self.trunk(batch["x"])
        return self.branch(out) if batch["branch"] else out


def _test_scores_of_a_module_one_rank_never_runs(rank, size):
    torch.manual_seed(0)
    # As many batches on every rank, but only rank 0's run the branch.
    x = torch.randn(2, 16, generator=torch.Generator().manual_seed(rank))
    with bounded_collectives():
        _, state = mtq.auto_quantize(
            _Branchy(),
            constraints={"effective_bits": 11.0},
            quantization_formats=[mtq.INT8_DEFAULT_CFG],
            data_loader=[{"x": x, "branch": rank == 0}],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, batch: output.square().sum(),
            num_calib_steps=1,
            num_score_steps=1,
        )
        stats = [None] * size
        torch.distributed.all_gather_object(stats, state["candidate_stats"])
    assert stats[0] == stats[1]
    assert any(stats[0]["branch.quant_recipe"]["scores"])  # rank 0's, rank 1 adding zero


def test_scores_of_a_module_one_rank_never_runs(cpu_dist_workers):
    cpu_dist_workers.run(_test_scores_of_a_module_one_rank_never_runs)


def _test_resume_from_another_point_on_one_rank(rank, size, directory, rank1_file):
    torch.manual_seed(rank)
    data_loader = [SimpleLinear().get_input() for _ in range(2)]

    def search(checkpoint=directory, model=None):
        mtq.auto_quantize(
            SimpleLinear() if model is None else model,
            constraints={"effective_bits": 11.0},
            quantization_formats=[mtq.INT8_SMOOTHQUANT_CFG],
            data_loader=data_loader,
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=2,
            num_score_steps=2,
            # aumann_shapley's own entry check passes the model, and so its plan, on.
            method=(
                "aumann_shapley" if rank1_file in ("other_scoring", "under_another_plan") else None
            ),
            checkpoint=str(checkpoint),
        )

    rng = torch.get_rng_state()
    search()
    # The same search again: only the search's ID tells them apart.
    if rank1_file in ("other_run", "other_run_no_ids"):
        torch.set_rng_state(rng)
        search(directory / "other_run")
    if rank1_file == "legacy_other_calibration":  # the other on new data
        search(directory / "other_run")
    if rank1_file.startswith("legacy_"):  # files that record no run
        for path in directory.glob(f"**/rank{rank}.pth"):
            state = safe_load(path)
            for key in ("checkpoint_rank", "checkpoint_world_size", "distribution_plan"):
                state.pop(key)
            for key in ("parallel_layout", "search_id"):
                state.pop(key)
            safe_save({**state, "candidate_stats": {}}, path)  # calibrated, not yet scored
    if rank1_file == "of_a_larger_run":  # ranks 0 and 1 of a run of four, no plan recorded
        path = directory / f"rank{rank}.pth"
        safe_save({**safe_load(path), "checkpoint_world_size": 4}, path)
    elif rank1_file == "under_another_plan":  # e.g. an expert-parallel run's
        path = directory / f"rank{rank}.pth"
        safe_save({**safe_load(path), "distribution_plan": (size, size, "replicate")}, path)
    elif rank1_file == "under_no_plan":
        pass  # resumed under a plan, below
    elif rank1_file == "under_other_groups":  # its groups' sizes, but one module's shard another
        path = directory / f"rank{rank}.pth"
        layout = safe_load(path)["parallel_layout"]
        # Module by module, which ranks each group holds, in order, not only how many.
        assert [groups for _, groups in layout] == [(("dp", (0, 1)),)] * len(layout)
        name, _ = layout[0]
        other = ((name, (("dp", (1, 0)),)), *layout[1:])
        safe_save({**safe_load(path), "parallel_layout": other}, path)
    elif rank == 1:
        path = directory / "rank1.pth"
        if rank1_file == "missing":
            path.unlink()
        elif rank1_file == "truncated":  # by an interrupted save
            path.write_bytes(path.read_bytes()[:64])
        elif rank1_file in ("other_run", "other_run_no_ids", "legacy_other_calibration"):
            (directory / "other_run" / "rank1.pth").replace(path)
        elif rank1_file == "bad_payload":  # readable, missing one quantizer's state
            state = safe_load(path)
            for saved in state["quantizer_states"].values():
                del saved["metadata"][next(iter(saved["metadata"]))]
            safe_save(state, path)
        elif (
            rank1_file == "missing_tensors"
        ):  # readable, one quantizer's tensors gone, not its state
            state = safe_load(path)
            for saved in state["quantizer_states"].values():
                del saved["state_dict"][next(n for n, t in saved["state_dict"].items() if t)]
            safe_save(state, path)
        elif rank1_file == "of_rank_0":  # another rank's, which can hold that rank's experts
            path.write_bytes((directory / "rank0.pth").read_bytes())
        elif rank1_file == "of_rank_0_stripped":  # its writer and run's size gone, as no run writes
            state = safe_load(directory / "rank0.pth")
            for key in ("checkpoint_rank", "checkpoint_world_size"):
                del state[key]
            safe_save(state, path)
        elif rank1_file == "legacy_other_metadata":  # the same tensors, another quantizer state
            state = safe_load(path)
            for saved in state["quantizer_states"].values():
                quantizer = saved["metadata"][next(iter(saved["metadata"]))]
                quantizer["_unsigned"] = not quantizer["_unsigned"]
            safe_save(state, path)
        else:
            state = safe_load(path)
            if rank1_file == "older":  # saved after calibrating, before scoring
                state["candidate_stats"] = {}
            elif rank1_file == "other_setup":  # from a search whose groups resolved otherwise
                state["resolved_search_setup_signature"] = ()
            elif rank1_file == "other_scoring":  # at the same progress, with other path settings
                state["scoring_signature"] = {"num_path_nodes": -1}
            else:  # at the same progress and setup, scored on other data
                for stats in state["candidate_stats"].values():
                    stats["scores"] = [None if s is None else s + 1.0 for s in stats["scores"]]
            safe_save(state, path)
    if rank1_file == "other_run_no_ids":  # and neither rank's file records its run
        path = directory / f"rank{rank}.pth"
        safe_save({k: v for k, v in safe_load(path).items() if k != "search_id"}, path)
    # Rank 1 alone would calibrate or score again, refuse its setup or fail to load its file, while
    # rank 0 went on: every rank raises instead, rank 0 naming rank 1's failure to load.
    if rank1_file == "truncated":
        error, match = (
            (RuntimeError, "rank 1 failed to compute") if rank == 0 else (Exception, None)
        )
    elif rank1_file == "of_a_larger_run":
        error, match = ValueError, "written by a run of 4 ranks"
    elif rank1_file in ("under_another_plan", "under_no_plan"):
        error, match = ValueError, "written under"
    elif rank1_file in ("of_rank_0", "of_rank_0_stripped"):
        error, match = (
            (RuntimeError, "rank 1 failed to compute AutoQuantize checkpoint")
            if rank == 0
            else (
                ValueError,
                "written by rank 0" if rank1_file == "of_rank_0" else "only part of its provenance",
            )
        )
    elif rank1_file == "under_other_groups":
        error, match = ValueError, "parallel groups"
    elif rank1_file in ("legacy_other_calibration", "legacy_other_metadata"):
        error, match = ValueError, "hold other calibrations"
    elif rank1_file in ("bad_payload", "missing_tensors"):  # refused as restored, on every rank
        error, match = (
            (RuntimeError, "Extra keys")
            if rank == 1 and rank1_file == "bad_payload"
            else (ValueError, "holds no tensors")
            if rank == 1
            else (RuntimeError, "rank 1 failed to compute AutoQuantize restored calibration")
        )
    elif rank1_file == "other_run_no_ids":
        error, match = ValueError, "only part of its provenance"
    else:
        error, match = ValueError, "checkpoint at the same progress"
    model = SimpleLinear()
    if rank1_file == "under_no_plan":
        set_distribution_plan(model, DistributionPlan(size))
    with bounded_collectives(), pytest.raises(error, match=match):
        search(model=model)
    # Refused once the search converted the model, which it hands back to search again.
    converted = (
        "under_other_groups",
        "legacy_other_calibration",
        "legacy_other_metadata",
        "bad_payload",
        "missing_tensors",
    )
    if rank1_file in converted:
        with bounded_collectives():
            search(directory / "fresh", model=model)


@pytest.mark.parametrize(
    "rank1_file",
    [
        "missing",
        "older",
        "other_setup",
        "other_scoring",
        "other_scores",
        "other_run",
        "other_run_no_ids",
        "of_rank_0",
        "of_rank_0_stripped",
        "of_a_larger_run",
        "under_another_plan",
        "under_no_plan",
        "under_other_groups",
        "bad_payload",
        "missing_tensors",
        "legacy_other_calibration",
        "legacy_other_metadata",
        "truncated",
    ],
)
def test_resume_from_another_point_on_one_rank_raises_on_every_rank(
    cpu_dist_workers, tmp_path, rank1_file
):
    cpu_dist_workers.run(
        _test_resume_from_another_point_on_one_rank, directory=tmp_path, rank1_file=rank1_file
    )


def _test_resume_files_that_record_no_writer(rank, size, directory, layout):
    # Files saved before they recorded their writer: data-parallel replicas calibrate alike, so
    # theirs resume, but a tensor-parallel rank's own shards cannot be told from another rank's.
    torch.manual_seed(0)
    weights = SimpleLinear().state_dict()
    # Tensor-parallel ranks the same data: their files hold alike calibrations, refused by layout.
    torch.manual_seed(rank if layout == "replicated" else 0)
    data_loader = [SimpleLinear().get_input() for _ in range(2)]

    def search(forward_step, plan=None):
        model = SimpleLinear()
        model.load_state_dict(weights)
        if plan is not None:
            set_distribution_plan(model, plan)
        for module in model.modules():
            if isinstance(module, torch.nn.Linear) and layout == "tensor_parallel":
                module._parallel_state = ParallelState(-1, tensor_parallel_group=None)
        if layout == "dtensor_parallel":  # a DTensor's shards, with no parallel state naming them
            mesh = init_device_mesh("cpu", (size,))
            parallelize_module(model.net[0], mesh, ColwiseParallel(output_layouts=Replicate()))
        return mtq.auto_quantize(
            model,
            constraints={"effective_bits": 11.0},
            # SmoothQuant cannot scale a DTensor weight.
            quantization_formats=[
                mtq.INT8_DEFAULT_CFG if layout == "dtensor_parallel" else mtq.INT8_SMOOTHQUANT_CFG
            ],
            data_loader=data_loader,
            forward_step=forward_step,
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=2,
            num_score_steps=2,
            checkpoint=str(directory),
        )[1]

    def no_forward(model, batch):
        raise AssertionError("a resumed search ran a forward")

    with bounded_collectives():
        searched = search(lambda model, batch: model(batch))
        path = directory / f"rank{rank}.pth"
        state = safe_load(path)
        for key in ("checkpoint_rank", "checkpoint_world_size", "distribution_plan"):
            state.pop(key)
        for key in ("parallel_layout", "search_id"):
            state.pop(key)
        safe_save(state, path)
        if layout == "replicated":  # also under a plan, which the files predate
            resumed = search(no_forward, DistributionPlan(size))
            assert resumed["candidate_stats"] == searched["candidate_stats"]
        else:
            with pytest.raises(ValueError, match="records no parallel layout"):
                search(no_forward)


@pytest.mark.parametrize("layout", ["replicated", "tensor_parallel", "dtensor_parallel"])
def test_resume_files_that_record_no_writer(cpu_dist_workers, tmp_path, layout):
    cpu_dist_workers.run(
        _test_resume_files_that_record_no_writer, directory=tmp_path, layout=layout
    )


def _test_resume_under_another_weight_placement(rank, size, directory):
    def tensor_parallel_model(parallel_style):
        torch.manual_seed(0)
        model = SimpleLinear()
        # Its first projection's weight a DTensor sharded over the ranks, by rows or by columns.
        mesh = init_device_mesh("cpu", (size,))
        parallelize_module(model.net[0], mesh, parallel_style)
        # Its tensor-parallel group, as a tensor-parallel load seeds it: the same either way.
        model.net[0]._parallel_state = ParallelState(-1, tensor_parallel_group=mesh.get_group())
        return model

    torch.manual_seed(rank)
    data = [SimpleLinear.get_input() for _ in range(2)]

    def search(model, forward_step):
        return mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0},
            quantization_formats=[mtq.INT8_DEFAULT_CFG],
            data_loader=data,
            forward_step=forward_step,
            loss_func=lambda output, _: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=str(directory),
        )[1]

    def no_forward(model, batch):
        raise AssertionError("a resumed search ran a forward")

    by_rows = ColwiseParallel(output_layouts=Replicate())
    with bounded_collectives():
        searched = search(tensor_parallel_model(by_rows), lambda model, batch: model(batch))
        resumed = search(tensor_parallel_model(by_rows), no_forward)
        assert resumed["candidate_stats"] == searched["candidate_stats"]
        model = tensor_parallel_model(
            RowwiseParallel(input_layouts=Replicate(), output_layouts=Replicate())
        )
        with pytest.raises(ValueError, match="records other weight shards"):
            search(model, no_forward)
    assert not mto.ModeloptStateManager.is_converted(model)


def test_resume_under_another_weight_placement_is_refused(cpu_dist_workers, tmp_path):
    """The same tensor-parallel group can shard a weight by rows or by columns: a file resumes under
    the placement it records, and every rank refuses it under another, handing the model back."""
    cpu_dist_workers.run(_test_resume_under_another_weight_placement, directory=tmp_path)


def _test_fsdp2_resumes_with_no_weight_placements(rank, size, directory):
    def search(forward_step):
        torch.manual_seed(0)
        model = SimpleLinear()
        fully_shard(model, mesh=init_device_mesh("cpu", (size,)))
        torch.manual_seed(rank)
        return mtq.auto_quantize(
            model,
            constraints={"effective_bits": 11.0},
            quantization_formats=[mtq.INT8_DEFAULT_CFG],
            data_loader=[SimpleLinear.get_input() for _ in range(size)],
            forward_step=forward_step,
            loss_func=lambda output, _: output.sum(),
            num_calib_steps=size,
            num_score_steps=size,
            checkpoint=str(directory),
        )[1]

    def no_forward(model, batch):
        raise AssertionError("a resumed search ran a forward")

    with bounded_collectives():
        searched = search(lambda model, batch: model(batch))
        layout = safe_load(directory / f"rank{rank}.pth")["parallel_layout"]
        assert all(len(entry) == 2 for entry in layout)  # each module's name and groups alone
        resumed = search(no_forward)
    assert resumed["candidate_stats"] == searched["candidate_stats"]


def test_fsdp2_resumes_with_no_weight_placements(cpu_dist_workers, tmp_path):
    """FSDP2 calibrates the weights it alone shards whole, so a file records no placements for
    them, and resumes with no forward."""
    cpu_dist_workers.run(_test_fsdp2_resumes_with_no_weight_placements, directory=tmp_path)


def _test_resume_with_the_same_nan_diagnostics_on_every_rank(rank, size, directory):
    torch.manual_seed(rank)
    data_loader = [SimpleLinear().get_input() for _ in range(2)]

    def search():
        return mtq.auto_quantize(
            SimpleLinear(),
            constraints={"effective_bits": 11.0},
            quantization_formats=[mtq.INT8_SMOOTHQUANT_CFG],
            data_loader=data_loader,
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=2,
            num_score_steps=2,
            method="aumann_shapley",
            checkpoint=str(directory),
        )[1]

    searched = search()
    # The NaN diagnostics a damage model records when it scored no tokens, on every rank alike.
    path = directory / f"rank{rank}.pth"
    state = safe_load(path)
    state["damage_model"] = {
        **state["damage_model"],
        "completeness": float("nan"),
        "f_corner": float("nan"),
    }
    safe_save(state, path)
    with bounded_collectives():
        assert search()["best"]["recipe"] == searched["best"]["recipe"]


def test_resume_with_the_same_nan_diagnostics_on_every_rank(cpu_dist_workers, tmp_path):
    cpu_dist_workers.run(
        _test_resume_with_the_same_nan_diagnostics_on_every_rank, directory=tmp_path
    )


def _test_search_on_ranks_of_their_own_groups(rank, size, directory):
    # Each rank a tensor-parallel group of its own, as ranks of other expert-parallel rows or TP
    # pairs hold. A group of one rank shards nothing, so the files record no such group.
    own = [torch.distributed.new_group([r]) for r in range(size)]
    torch.manual_seed(rank)
    data_loader = [SimpleLinear().get_input() for _ in range(2)]

    def search(own_groups=True):
        model = SimpleLinear()
        for module in model.modules():
            if isinstance(module, torch.nn.Linear) and own_groups:
                module._parallel_state = ParallelState(None, tensor_parallel_group=own[rank])
        return mtq.auto_quantize(
            model,
            constraints={"effective_bits": 11.0},
            quantization_formats=[mtq.INT8_SMOOTHQUANT_CFG],
            data_loader=data_loader,
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=2,
            num_score_steps=2,
            checkpoint=str(directory),
        )[1]

    try:
        with bounded_collectives():
            searched = search()
            assert search()["candidate_stats"] == searched["candidate_stats"]
            # A group of one rank shards nothing: resumed without it, as from a one-rank load.
            assert search(own_groups=False)["candidate_stats"] == searched["candidate_stats"]
            # Every rank returns the same state, but for its own calibrations.
            states = [None] * size
            shared = {key: value for key, value in searched.items() if key != "quantizer_states"}
            torch.distributed.all_gather_object(states, shared)
            assert states[0] == states[1]
    finally:
        torch.distributed.destroy_process_group(own[rank])


def test_search_on_ranks_of_their_own_groups(cpu_dist_workers, tmp_path):
    """Ranks holding groups of their own resume each from its own file."""
    cpu_dist_workers.run(_test_search_on_ranks_of_their_own_groups, directory=tmp_path)


def _test_checkpoint_save_failing_on_one_rank(rank, size, directory, step):
    torch.manual_seed(rank)
    data_loader = [SimpleLinear().get_input() for _ in range(2)]
    fails = rank == 1
    if fails and step == "write":  # a file where rank 1's checkpoint directory would be
        (directory / "file").write_text("")
    checkpoint = (
        directory / "file" / "search" if fails and step == "write" else directory / "search"
    )
    error, match = {
        "write": (NotADirectoryError, None),
        "rename": (PermissionError, "read-only"),
    }[step]
    if not fails:
        label = {"write": "", "rename": r" \(rename\)"}[step]
        error, match = (
            RuntimeError,
            f"rank 1 failed to compute AutoQuantize checkpoint save{label}:",
        )
    replace = os.replace

    def replace_unless_staged(src, dst):
        if str(src).endswith(".saving"):
            raise PermissionError("read-only")
        replace(src, dst)

    renames = (
        mock.patch("os.replace", replace_unless_staged)
        if fails and step == "rename"
        else nullcontext()
    )
    with bounded_collectives(), renames, pytest.raises(error, match=match):
        mtq.auto_quantize(
            SimpleLinear(),
            constraints={"effective_bits": 11.0},
            quantization_formats=[mtq.INT8_SMOOTHQUANT_CFG],
            data_loader=data_loader,
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=2,
            num_score_steps=2,
            checkpoint=str(checkpoint),
        )
    if step == "write":
        # Rank 0 wrote its file but kept none: a file ahead of rank 1's would fail the next resume.
        assert not checkpoint.exists() or not any(checkpoint.iterdir())


@pytest.mark.parametrize("step", ["write", "rename"])
def test_checkpoint_save_failing_on_one_rank_raises_on_every_rank(cpu_dist_workers, tmp_path, step):
    cpu_dist_workers.run(_test_checkpoint_save_failing_on_one_rank, directory=tmp_path, step=step)


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX file modes")
def test_checkpoint_save_keeps_the_checkpoint_mode(tmp_path):
    """A re-save keeps an owner-only checkpoint owner-only, as a write over it would."""
    path = tmp_path / "search.pth"
    path.write_bytes(b"")
    path.chmod(0o600)
    searcher = SimpleNamespace(
        _get_checkpoint_path=lambda: str(path), state_dict=lambda: {"step": 1}
    )
    umask = os.umask(0o022)  # under which a new file is 0o644
    try:
        _save_together(searcher, verbose=False, label="AutoQuantize checkpoint save")
    finally:
        os.umask(umask)
    assert path.stat().st_mode & 0o777 == 0o600
    assert safe_load(path) == {"step": 1}


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlink support")
def test_checkpoint_save_writes_through_no_link(tmp_path):
    """Links planted at the staged name a save once used, or at its path, redirect nothing.

    A staged name the save did not create, e.g. a concurrent save's, is left alone, also when it is
    the name a save draws, which the exclusive open then refuses.
    """
    victim = tmp_path / "victim"
    victim.write_bytes(b"kept")
    path = tmp_path / "search.pth"
    (tmp_path / "search.pth.saving").symlink_to(victim)
    other = tmp_path / "search.pth.0123.saving"
    other.write_bytes(b"other")
    path.symlink_to(victim)
    searcher = SimpleNamespace(
        _get_checkpoint_path=lambda: str(path), state_dict=lambda: {"step": 1}
    )
    _save_together(searcher, verbose=False, label="AutoQuantize checkpoint save")
    assert victim.read_bytes() == b"kept"
    assert not path.is_symlink()
    assert safe_load(path) == {"step": 1}
    assert other.read_bytes() == b"other"
    searcher.state_dict = lambda: {"step": 2}
    drawn = SimpleNamespace(hex="0123")  # the other save's name
    with (
        mock.patch("modelopt.torch.quantization.algorithms.uuid.uuid4", return_value=drawn),
        pytest.raises(FileExistsError),
    ):
        _save_together(searcher, verbose=False, label="AutoQuantize checkpoint save")
    assert other.read_bytes() == b"other"
    assert safe_load(path) == {"step": 1}


def _test_refused_on_one_rank_raises_on_every_rank(rank, size, fault, directory):
    # Rank 1 alone makes its loss's gradients infinite from the first of two batches, groups two
    # layers into one decision, which a rule for one of them splits, as a rule can for a group only
    # one pipeline stage holds, is a pipeline stage of its own whose layers, one of them left
    # unquantized, miss the budget, or that searches fewer formats than the format shards split (the
    # other stage's extra layer searching two), holds the vocab-sharded output layer aumann_shapley
    # refuses, or fails its solve.
    staged = fault in ("budget", "format_shard")
    own = [torch.distributed.new_group([r]) for r in range(size)] if staged else None
    torch.manual_seed(0)
    model = SimpleLinear(
        add_linear=(fault == "budget" and rank == 1) or (fault == "format_shard" and rank == 0)
    )
    if own is not None:
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                module._parallel_state = ParallelState(own[rank])
    scale = float("inf") if fault == "nonfinite" and rank == 1 else 1.0
    num_batches = 2 if fault == "nonfinite" else 1
    label, error, match = {
        "nonfinite": ("AutoQuantize finite gradients", RuntimeError, "Non-finite output gradients"),
        "search_groups": ("AutoQuantize search groups", ValueError, "partially matches"),
        "budget": ("AutoQuantize budget", ValueError, "infeasible"),
        "vocab": ("aumann_shapley vocabulary", NotImplementedError, "vocab-sharded"),
        "solve": ("AutoQuantize solve", RuntimeError, "solver failed"),
        "format_shard": ("AutoQuantize source weights", ValueError, "count 2 exceeds 1 searched"),
    }[fault]
    constraints = {"effective_bits": 4.5 if fault == "budget" else 11.0}
    formats = [mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG]
    options = {}
    if fault == "search_groups":
        options = {
            "module_search_spaces": [
                {"module_name_patterns": ["*net.0"], "quantization_formats": formats}
            ]
        }
    if fault == "format_shard":
        options = {
            "format_shard": (0, 2),
            "checkpoint": str(directory),
            "module_search_spaces": [
                {"module_name_patterns": ["*linear1"], "quantization_formats": formats}
            ],
        }
        formats = [mtq.INT8_DEFAULT_CFG]
    if rank == 0:
        error, match = RuntimeError, f"rank 1 failed to compute {label}"
    method = "aumann_shapley" if fault == "vocab" else None
    patches = {
        "search_groups": mock.patch.object(
            AutoQuantizeGradientSearcher,
            "quant_grouping_rules",
            [
                *AutoQuantizeGradientSearcher.quant_grouping_rules,
                lambda model, name: "pair" if name in ("net.0", "net.2") else None,
            ],
        ),
        "vocab": mock.patch.object(
            AutoQuantizeAumannShapleySearcher, "_loss_is_vocab_sharded", return_value=True
        ),
        "solve": mock.patch.object(
            AutoQuantizeGradientSearcher,
            "run_search_with_stats",
            side_effect=RuntimeError("solver failed"),
        ),
    }
    patch = patches[fault] if rank == 1 and fault in patches else nullcontext()
    try:
        with bounded_collectives(), patch, pytest.raises(error, match=match):
            mtq.auto_quantize(
                model,
                constraints=constraints,
                quantization_formats=formats,
                data_loader=[model.get_input()] * num_batches,
                forward_step=lambda model, batch: model(batch),
                loss_func=None if fault == "vocab" else lambda output, data: output.sum() * scale,
                num_calib_steps=1,
                num_score_steps=num_batches,
                method=method,
                disabled_layers=None if fault == "format_shard" else ["*linear1*"],
                **options,
            )
    finally:
        if own is not None:
            torch.distributed.destroy_process_group(own[rank])


@pytest.mark.parametrize(
    "fault",
    ["nonfinite", "search_groups", "budget", "vocab", "solve", "format_shard"],
)
def test_refused_on_one_rank_raises_on_every_rank(cpu_dist_workers, tmp_path, fault):
    cpu_dist_workers.run(
        _test_refused_on_one_rank_raises_on_every_rank, fault=fault, directory=tmp_path
    )


class _UnstartableLoader:
    """A data loader whose workers fail to start."""

    def __iter__(self):
        raise OSError("Too many open files")


def _test_fsdp2_step_refused_on_one_rank(rank, size, fault):
    torch.manual_seed(0)
    model = SimpleLinear()
    fully_shard(model, mesh=init_device_mesh("cpu", (size,)))
    # Rank 1 has one batch where rank 0 has two, whose FSDP2 gathers would leave rank 0 waiting, a
    # loader that fails to start, or infinite gradients, which fail the search at the next step.
    torch.manual_seed(rank)
    num_batches = size - rank if fault == "unequal_batches" else size
    data_loader = [SimpleLinear.get_input() for _ in range(num_batches)]
    if fault == "unstartable_loader" and rank == 1:
        data_loader = _UnstartableLoader()
    scale = float("inf") if fault == "nonfinite" and rank == 1 else 1.0
    scored = []

    def loss_func(output, _):
        scored.append(None)
        return output.sum() * scale

    error, match = {
        "unequal_batches": (ValueError, "same number of batches"),
        "unstartable_loader": (OSError, "Too many open files"),
        "nonfinite": (RuntimeError, "Non-finite output gradients"),
    }[fault]
    if fault == "unstartable_loader" and rank == 0:
        error, match = RuntimeError, "rank 1 failed to compute AutoQuantize batch"
    with bounded_collectives(), pytest.raises(error, match=match):
        mtq.auto_quantize(
            model,
            constraints={"effective_bits": 11.0},
            quantization_formats=[mtq.INT8_DEFAULT_CFG],
            data_loader=data_loader,
            forward_step=lambda model, batch: model(batch),
            loss_func=loss_func,
            # Past the loaders' end, which every rank reaches at the same step: calibration ends.
            num_calib_steps=size + 1 if fault == "nonfinite" else size,
            num_score_steps=size,
        )
    if fault == "nonfinite":
        assert len(scored) == 1  # not every step: each step's batch check carries the failure


# FSDP2's gathers run on the default group, which outwaits bounded_collectives(): a step that
# regressed into a hang fails at this cap, not the default one.
@pytest.mark.timeout(30)
@pytest.mark.parametrize("fault", ["unequal_batches", "unstartable_loader", "nonfinite"])
def test_fsdp2_step_refused_on_one_rank_raises_on_every_rank(cpu_dist_workers, fault):
    cpu_dist_workers.run(_test_fsdp2_step_refused_on_one_rank, fault=fault)


def _test_fsdp2_kl_div_scores(rank, size):
    torch.manual_seed(0)
    model = SimpleLinear()
    fully_shard(model, mesh=init_device_mesh("cpu", (size,)))
    torch.manual_seed(rank)
    with bounded_collectives():
        _, state = mtq.auto_quantize(
            model,
            constraints={"effective_bits": 6.0},
            quantization_formats=[mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG],
            data_loader=[SimpleLinear.get_input() for _ in range(size)],
            forward_step=lambda model, batch: model(batch),
            num_calib_steps=size,
            num_score_steps=size,
            method="kl_div",
        )
        scores = {
            name: [float(score) for score in stats["scores"]]
            for name, stats in state["candidate_stats"].items()
        }
        gathered = [None] * size
        torch.distributed.all_gather_object(gathered, scores)
    assert all(rank_scores == scores for rank_scores in gathered)
    assert any(score > 0 for candidate_scores in scores.values() for score in candidate_scores)


# kl_div scores in inference mode, through the same lockstep; capped as above.
@pytest.mark.timeout(30)
def test_fsdp2_kl_div_scores_alike_on_every_rank(cpu_dist_workers):
    cpu_dist_workers.run(_test_fsdp2_kl_div_scores)


def _test_fsdp2_folds_a_selected_smoothquant_format(rank, size, method):
    torch.manual_seed(0)
    model = SimpleLinear()
    fully_shard(model, mesh=init_device_mesh("cpu", (size,)))
    unfolded = {
        name: weight.full_tensor() for name, weight in model.named_parameters() if "weight" in name
    }
    torch.manual_seed(rank)
    with bounded_collectives():
        _, state = mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0},  # INT8 SmoothQuant everywhere: nothing fits else
            quantization_formats=[mtq.INT8_SMOOTHQUANT_CFG],
            data_loader=[SimpleLinear.get_input() for _ in range(size)],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, _: output.sum(),
            num_calib_steps=size,
            num_score_steps=size,
            method=method,
        )
    assert state["best"]["is_satisfied"]
    for name, module in model.named_modules():
        if name.endswith("weight_quantizer"):  # its scale folded into the weight
            assert getattr(module, "_pre_quant_scale", None) is None, name
    # Written back to the shards, not only to a whole weight the next reshard drops, which kl_div's
    # forwards leave the root holding.
    inputs = SimpleLinear.get_input()
    with torch.no_grad():
        output = model(inputs)
        model.reshard()
        assert torch.equal(model(inputs), output)
    model.reshard()
    for name, weight in model.named_parameters():
        if name in unfolded:
            assert not torch.equal(weight.full_tensor(), unfolded[name]), name


@pytest.mark.parametrize("method", ["gradient", "kl_div"])
def test_fsdp2_folds_a_selected_smoothquant_format(cpu_dist_workers, method):
    """A SmoothQuant format the search selects is folded into each FSDP2-sharded weight, whole only
    in its weight-access window, by either method."""
    cpu_dist_workers.run(_test_fsdp2_folds_a_selected_smoothquant_format, method=method)


def _test_tensor_parallel_resume_of_a_file_recording_no_weight_layouts(
    rank, size, directory, written
):
    def tensor_parallel_model():
        torch.manual_seed(0)
        model = SimpleLinear()
        # Its first projection's weight a DTensor sharded over the ranks, as a tensor-parallel load
        # leaves it, and its output gathered whole.
        mesh = init_device_mesh("cpu", (size,))
        parallelize_module(model.net[0], mesh, ColwiseParallel(output_layouts=Replicate()))
        # Its tensor-parallel group, as the tensor-parallel load's linears seed it.
        model.net[0]._parallel_state = ParallelState(-1, tensor_parallel_group=mesh.get_group())
        return model

    torch.manual_seed(rank)
    data = [SimpleLinear.get_input() for _ in range(2)]

    def search(model):
        return mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0},
            quantization_formats=[mtq.INT8_DEFAULT_CFG],
            data_loader=data,
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, _: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=str(directory),
        )

    with bounded_collectives():
        searched = search(tensor_parallel_model())[1]
        path = directory / f"rank{rank}.pth"
        state = safe_load(path)
        if written == "as_plain_shards":  # as a load that leaves the weight a plain tensor records
            layout = tuple((name, groups) for name, groups, *_ in state["parallel_layout"])
            assert layout != state["parallel_layout"]  # the DTensor's recorded
            state["parallel_layout"] = layout
        else:  # by 0.49, which recorded neither the writer nor any layout
            for key in ("checkpoint_rank", "checkpoint_world_size", "distribution_plan"):
                state.pop(key)
            for key in ("parallel_layout", "search_id"):
                state.pop(key)
        safe_save(state, path)
        torch.distributed.barrier()
        model = tensor_parallel_model()
        refused = {
            "as_plain_shards": "no layout of a DTensor weight's shards",
            "by_0_49": "records no parallel layout",
        }
        with pytest.raises(ValueError, match=refused[written]):
            search(model)
    assert not any(isinstance(module, TensorQuantizer) for module in model.modules())
    # Its scores still re-solve offline, to the formats the search picked.
    constraints = {"effective_bits": 8.0}
    assert mtq.get_auto_quantize_config(safe_load(path), constraints) == (
        mtq.get_auto_quantize_config(searched, constraints)
    )


@pytest.mark.parametrize("written", ["as_plain_shards", "by_0_49"])
def test_tensor_parallel_resume_of_a_file_recording_no_weight_layouts_is_refused(
    cpu_dist_workers, tmp_path, written
):
    """A file that records the weight as plain shards, as a load that leaves it a plain tensor
    writes, holds no tensor-parallel DTensor's mesh and placements, which this run's layout does,
    and one written by 0.49 records no layout at all: neither can show it holds this rank's shards,
    so every rank refuses it, handing back the unconverted model. get_auto_quantize_config still
    re-solves the file's scores."""
    cpu_dist_workers.run(
        _test_tensor_parallel_resume_of_a_file_recording_no_weight_layouts,
        directory=tmp_path,
        written=written,
    )


def _test_data_parallel_moe_score_module(rank, size):
    torch.manual_seed(1234)
    model = _ScoredMoeModel()
    data_loader = [torch.randn(2, 3, 8) for _ in range(2)]
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        model, search_history = mtq.auto_quantize(
            model,
            constraints={"effective_bits": 12.0},
            quantization_formats=[mtq.INT8_DEFAULT_CFG],
            data_loader=data_loader,
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.square().mean(),
            num_calib_steps=2,
            num_score_steps=2,
        )

    hparam = model.layers[0].mlp.experts[0].gate_proj.get_hparam("quant_recipe")
    assert hparam.score_modules == [model.layers[0].mlp]
    assert isinstance(model.layers[0].mlp._hparams_for_scoring, list)

    fallback_warnings = [
        str(warning.message)
        for warning in caught_warnings
        if "no parallel_state is set for score module" in str(warning.message)
    ]
    assert len(fallback_warnings) == len(model.layers[0].mlp._hparams_for_scoring)
    assert all(str(type(model.layers[0].mlp)) in message for message in fallback_warnings)
    assert all("first quantized child" in message for message in fallback_warnings)

    recipe = QuantRecipe(mtq.INT8_DEFAULT_CFG)
    local_score = sum(hparam._importance_dict[recipe][m] for m in hparam.score_modules)
    candidate = next(
        candidate
        for candidate in search_history["candidate_stats"].values()
        if "layers.0.mlp.experts.0.gate_proj" in candidate["module_names"]
    )
    recipe_idx = candidate["formats"].index(recipe)
    torch.testing.assert_close(
        local_score * size,
        torch.tensor(
            candidate["scores"][recipe_idx],
            device=local_score.device,
            dtype=local_score.dtype,
        ),
    )

    scores = {
        name: candidate["scores"] for name, candidate in search_history["candidate_stats"].items()
    }
    rank_zero_scores = DistributedProcessGroup.get_dist_syncd_obj(
        scores if rank == 0 else None,
        DistributedProcessGroup(None),
        lambda values: values[0],
    )
    assert scores == rank_zero_scores


def test_data_parallel_moe_score_module(cpu_dist_workers):
    cpu_dist_workers.run(_test_data_parallel_moe_score_module)


def _tiny_qwen3_moe(experts_implementation):
    # transformers is optional here: the tests that reach this importorskip it.
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    # Widths of 128, whose KL-divergence scores stay well above float32 noise.
    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        num_experts=4,
        num_experts_per_tok=2,
    )
    torch.manual_seed(0)
    model = Qwen3MoeForCausalLM(config)
    model.config._experts_implementation = experts_implementation
    return model.eval()


def _sharded_like_the_expert_parallel_load(model, size):
    """Shard the experts over every rank as transformers' expert-parallel load does from 5.16, with
    the torch_a2a styles the load swaps in, and seed each module's groups as the load does."""
    # transformers is optional here, and model_load_utils imports it.
    from transformers.distributed.tensor_parallel import apply_tensor_parallelism

    from modelopt.torch.utils.plugins.model_load_utils import (
        _seed_parallel_states,
        _swapped_ep_plan,
    )

    mesh = init_device_mesh("cpu", (size,))
    # The load's plan: the model's own expert plan, with the torch_a2a styles swapped in.
    plan = {
        f"model.{name}": style
        for name, style in _swapped_ep_plan(model.config.base_model_ep_plan).items()
    }
    model.tp_plan = plan
    if hasattr(model, "_expand_parallel_plan"):
        # Newer releases keep the expert plan apart, which the forwards' re-plant reads, and apply
        # the plan the load resolves, each `*` replaced by the layer numbers.
        model.ep_plan = plan
        apply_tensor_parallelism(model, mesh, model._expand_parallel_plan(plan))
    else:
        apply_tensor_parallelism(model, mesh)
    model._device_mesh = mesh
    _seed_parallel_states(
        model,
        [f"model.layers.{i}.mlp.experts" for i in range(len(model.model.layers))],
        dense_state=ParallelState(),
        expert_state=ParallelState(-1, expert_model_parallel_group=mesh.get_group()),
    )
    set_distribution_plan(model, DistributionPlan(size, ep_size=size))
    return model


def _int4_in_blocks_of(width):
    config = copy.deepcopy(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    for entry in config["quant_cfg"]:
        if entry["quantizer_name"] == "*weight_quantizer":
            entry["cfg"]["block_sizes"][-1] = width
    return config


def _kv_cache_search():
    """Each layer's K/V cast to FP8 with its calibrated scale or a constant one."""
    return (
        {
            "quantization_formats": [
                (
                    {
                        "quant_cfg": [
                            {
                                "quantizer_name": "*[kv]_bmm_quantizer",
                                "cfg": {"num_bits": (4, 3), "constant_amax": 1.0}
                                if cast
                                else {"num_bits": (4, 3)},
                            }
                        ],
                        "effective_bits": 8.0,
                        "algorithm": None if cast else "max",
                    },
                    "cast_fp8" if cast else "calibrated_fp8",
                )
                for cast in (False, True)
            ]
        },
        lambda model, batch: model(input_ids=batch["input_ids"], use_cache=False).logits,
        {"effective_bits": 8.0, "cost_model": "kv_cache"},
    )


def _test_expert_parallel_auto_quantize(rank, size, methods):
    # model_load_utils imports transformers, which is optional here.
    from modelopt.torch.utils.plugins.model_load_utils import _seed_parallel_states

    register_torch_a2a()
    gen = torch.Generator().manual_seed(1)
    batches = []
    for _ in range(size):
        input_ids = torch.randint(0, 64, (2, 8), generator=gen)
        batches.append({"input_ids": input_ids, "labels": input_ids})
    # INT4 in blocks of 96 pads every 128-wide weight's last block, a padding the KV-cache search
    # after the weight search fingerprints with the weight quantizers before it.
    formats = [_int4_in_blocks_of(96), mtq.INT8_DEFAULT_CFG]
    searches = {
        "gradient": (
            {"quantization_formats": formats, "loss_func": lambda output, _: output.loss},
            lambda model, batch: model(**batch),
            {"effective_bits": 6.0},
        ),
        "aumann_shapley": (  # the experts alone, beside a fixed format
            {
                "fixed_quantization_config": mtq.INT8_DEFAULT_CFG,
                "module_search_spaces": [
                    {"module_name_patterns": ["*mlp.experts"], "quantization_formats": formats}
                ],
            },
            lambda model, batch: model(**batch).logits,
            {"effective_bits": 7.0},
        ),
        "kl_div_weights": (
            {"quantization_formats": formats, "method": "kl_div"},
            lambda model, batch: model(**batch).logits,
            {"effective_bits": 6.0},
        ),
        "kl_div": _kv_cache_search(),
    }

    def auto_quantize(model, data_loader, method):
        search, forward_step, constraints = searches[method]
        return mtq.auto_quantize(
            model,
            constraints=constraints,
            data_loader=data_loader,
            forward_step=forward_step,
            num_calib_steps=len(data_loader),
            num_score_steps=len(data_loader),
            **{"method": method, **search},
        )[1]

    # One process scoring every rank's batches, one per step as the ranks do: its groups unset.
    reference = _tiny_qwen3_moe("grouped_mm")
    _seed_parallel_states(reference, [], ParallelState(-1), None)
    model = _sharded_like_the_expert_parallel_load(_tiny_qwen3_moe("torch_a2a"), size)
    for method in methods:
        if method == "quantize":
            # Weights alone, without a forward loop: nothing re-plants the experts' forwards.
            for quantized in (reference, model):
                mtq.quantize(quantized, mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
            continue
        reference_state = auto_quantize(reference, batches, method)
        state = auto_quantize(model, batches[rank::size], method)

        assert state["best"]["recipe"] == reference_state["best"]["recipe"]
        if method == "kl_div":
            for layer, stats in reference_state["layers"].items():
                # KL of ~3e-5 per token, summed in another order: off by ~3e-4 relative.
                torch.testing.assert_close(
                    torch.tensor(list(state["layers"][layer]["scores"].values())),
                    torch.tensor(list(stats["scores"].values())),
                    rtol=1e-2,
                    atol=0,
                )
                amax = state["quantizer_state"][layer]["calibrated_fp8"]
                for attr, buffers in reference_state["quantizer_state"][layer][
                    "calibrated_fp8"
                ].items():
                    torch.testing.assert_close(amax[attr]["_amax"], buffers["_amax"])
            continue
        # Summed in another order; the damage fit of aumann_shapley amplifies that to ~1e-3. A KL
        # also carries float32 noise of a few 1e-6 from the logits it compares, which an INT8
        # weight's KL of ~1e-6 is at: within a thousandth of the search's largest KL.
        stats = reference_state["candidate_stats"].values()
        atol = 1e-3 * max(max(s["scores"]) for s in stats) if method == "kl_div_weights" else 0
        for name, stat in reference_state["candidate_stats"].items():
            assert state["candidate_stats"][name]["formats"] == stat["formats"], name
            assert state["candidate_stats"][name]["costs"] == stat["costs"], name
            torch.testing.assert_close(
                torch.tensor(state["candidate_stats"][name]["scores"]),
                torch.tensor(stat["scores"]),
                rtol=1e-2,
                atol=atol,
            )


@pytest.mark.parametrize(
    "methods",
    [
        ("gradient", "kl_div"),
        ("kl_div_weights",),
        ("aumann_shapley",),
        ("kl_div",),
        ("quantize", "kl_div"),
    ],
    ids=[
        "gradient_then_kv_cache",
        "kl_div",
        "aumann_shapley",
        "kv_cache",
        "quantize_then_kv_cache",
    ],
)
def test_expert_parallel_auto_quantize_picks_one_processes_formats(cpu_dist_workers, methods):
    """Each rank scores its own batches through the experts it holds, sharded as transformers'
    expert-parallel load leaves them: DTensors over every rank, behind the all-to-all forwards that
    quantizer insertion drops. The search gives the costs, scores and formats of one process scoring
    every rank's batches, by gradient or KL divergence -- and with aumann_shapley over the experts
    alone, whose groups hold no rank's whole data. So does the KV-cache search, on the model as it
    loads, after a weight search, where each rank holds the weight quantizers of its own experts
    alone, and after mtq.quantize without a forward loop, which leaves the experts' forwards
    dropped."""
    transformers = pytest.importorskip("transformers")
    if Version(transformers.__version__) < Version("5.16"):
        pytest.skip("transformers' expert-parallel load shards the experts as DTensors from 5.16")
    cpu_dist_workers.run(_test_expert_parallel_auto_quantize, methods=methods)


def _test_kv_search_refuses_tensor_parallel_shards(rank, size, layout):
    register_torch_a2a()
    search, forward_step, constraints = _kv_cache_search()
    model = _sharded_like_the_expert_parallel_load(_tiny_qwen3_moe("torch_a2a"), size)
    attention = model.model.layers[0].self_attn
    # The caller's own tensor parallelism, on a dense projection of the expert-parallel model.
    own = None  # a group of this rank alone, which the pool would keep
    if layout == "inside_fsdp2":  # in an FSDP2 unit, which then owns the projection too
        mesh = init_device_mesh("cpu", (1, size), mesh_dim_names=("dp", "tp"))
        own = mesh["dp"].get_group()
        parallelize_module(attention.q_proj, mesh["tp"], ColwiseParallel())
        fully_shard(attention, mesh=mesh["dp"])
    else:
        if layout == "beside_fsdp2":  # FSDP2 owns another layer's DTensors, not the projection
            fully_shard(model.model.layers[1].self_attn, mesh=init_device_mesh("cpu", (size,)))
        parallelize_module(attention.q_proj, init_device_mesh("cpu", (size,)), ColwiseParallel())
    gen = torch.Generator().manual_seed(1)
    # Every rank refuses before converting the model.
    try:
        with bounded_collectives(), pytest.raises(NotImplementedError, match="not TP"):
            mtq.auto_quantize(
                model,
                constraints=constraints,
                data_loader=[{"input_ids": torch.randint(0, 64, (2, 8), generator=gen)}],
                forward_step=forward_step,
                num_calib_steps=1,
                num_score_steps=1,
                method="kl_div",
                **search,
            )
    finally:
        if own is not None:
            torch.distributed.destroy_process_group(own)
    assert not any(isinstance(module, TensorQuantizer) for module in model.modules())


@pytest.mark.parametrize("layout", ["alone", "beside_fsdp2", "inside_fsdp2"])
def test_expert_parallel_kv_search_refuses_tensor_parallel_shards(cpu_dist_workers, layout):
    """Only the routed experts' DTensors on the layout the expert-parallel load gives them, and those
    FSDP2 alone shards, are exempt from the KV-cache search's refusal of tensor parallelism, which
    every rank makes before converting the model."""
    transformers = pytest.importorskip("transformers")
    if Version(transformers.__version__) < Version("5.16"):
        pytest.skip("transformers' expert-parallel load shards the experts as DTensors from 5.16")
    cpu_dist_workers.run(_test_kv_search_refuses_tensor_parallel_shards, layout=layout)


def _test_kv_search_refuses_rank_divergent_expert_input_quantizers(rank, size, inputs):
    register_torch_a2a()
    search, forward_step, constraints = _kv_cache_search()
    model = _sharded_like_the_expert_parallel_load(_tiny_qwen3_moe("torch_a2a"), size)
    # Static blocks on every input, the experts' included, quantized dynamically, which no forward
    # has run yet; or a static bias at a constant amax, which calibration never loads, on the
    # experts' inputs alone, with every token routed to the first rank's experts, the other rank's
    # getting none.
    entry = (
        {
            "quantizer_name": "*input_quantizer",
            "cfg": {"num_bits": 8, "block_sizes": {-1: 16}, "type": "dynamic"},
        }
        if inputs == "static_blocks"
        else {
            "quantizer_name": "*mlp.experts.*input_quantizer",
            "cfg": {"num_bits": 8, "constant_amax": 1.0, "bias": {-1: None, "type": "static"}},
        }
    )
    if inputs == "static_bias":
        experts_per_rank = model.config.num_experts // size
        for layer in model.model.layers:
            layer.mlp.gate.register_forward_hook(
                lambda module, args, output: (*output[:2], output[2] % experts_per_rank)
            )
    mtq.quantize(
        model,
        {"quant_cfg": [{"quantizer_name": "*", "enable": False}, entry], "algorithm": "max"},
        forward_loop=None,
    )
    # Batches whose tokens routing sends each rank's experts in other numbers.
    generator = torch.Generator().manual_seed(rank)
    batches = [{"input_ids": torch.randint(0, 64, (2, 8), generator=generator)} for _ in range(2)]
    match = "shaped by the tokens" if inputs == "static_blocks" else "with a static bias"
    with bounded_collectives(), pytest.raises(NotImplementedError, match=match):
        mtq.auto_quantize(
            model,
            constraints=constraints,
            data_loader=batches,
            forward_step=forward_step,
            num_calib_steps=2,
            num_score_steps=1,
            method="kl_div",
            **search,
        )


@pytest.mark.parametrize("inputs", ["static_blocks", "static_bias"])
def test_expert_parallel_kv_search_refuses_rank_divergent_expert_input_quantizers(
    cpu_dist_workers, inputs
):
    """The KV-cache search's forwards run the routed experts' quantizers an earlier quantization left:
    static blocks on their inputs, whose shape the tokens routing sends each rank changes, and a
    static bias at a constant amax, which no rank loaded and only a rank whose experts get tokens
    reads, are refused on every rank before the search runs any forward."""
    transformers = pytest.importorskip("transformers")
    if Version(transformers.__version__) < Version("5.16"):
        pytest.skip("transformers' expert-parallel load shards the experts as DTensors from 5.16")
    cpu_dist_workers.run(
        _test_kv_search_refuses_rank_divergent_expert_input_quantizers, inputs=inputs
    )


def test_a_dtensor_is_whole_over_a_group_its_mesh_holds_or_this_ranks_part():
    assert _whole_over({0, 1, 2, 3}, {0, 1, 2, 3})
    assert _whole_over({0, 1, 2, 3, 4, 5}, {0, 1})  # a mesh beyond the group
    assert not _whole_over({2}, {0, 1, 2, 3})  # this rank's own part, as a plain tensor is
    with pytest.raises(NotImplementedError, match="holds 2 of the 4 ranks"):
        _whole_over({0, 1}, {0, 1, 2, 3})  # half shared with another rank


def _test_cost_counts_each_projection_by_its_own_layout(rank, size, down_proj_as):
    register_torch_a2a()
    model = _sharded_like_the_expert_parallel_load(_tiny_qwen3_moe("torch_a2a"), size)
    mtq.quantize(model, mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    experts = model.model.layers[0].mlp.experts
    whole = experts.gate_up_proj.numel() + experts.down_proj.numel()  # DTensors: the whole sizes
    down_proj = experts.down_proj.to_local()
    own_rank = None  # a mesh of this rank alone, whose group the pool would keep
    if down_proj_as == "own_rank_dtensor":  # whole over a mesh of this rank alone, not the EP group
        own_rank = init_device_mesh("cpu", (size, 1), mesh_dim_names=("ep", "own"))["own"]
        down_proj = DTensor.from_local(down_proj, own_rank, [Replicate()])
    # One projection laid out otherwise than the other's DTensor over the EP group.
    experts.down_proj = torch.nn.Parameter(down_proj)
    hparam = QuantRecipeHparam(
        [QuantRecipe(mtq.INT8_DEFAULT_CFG)],
        quant_modules=[experts],
        quant_module_names=["model.layers.0.mlp.experts"],
    )
    try:
        assert hparam.get_cost(QuantRecipe(quant_cfg=None)) == whole
    finally:
        if own_rank is not None:
            torch.distributed.destroy_process_group(own_rank.get_group())


@pytest.mark.parametrize("down_proj_as", ["plain_shard", "own_rank_dtensor"])
def test_expert_parallel_cost_counts_each_projection_by_its_own_layout(
    cpu_dist_workers, down_proj_as
):
    """A projection is summed over the expert-parallel group unless it is a DTensor whose mesh
    holds the group, whole already."""
    transformers = pytest.importorskip("transformers")
    if Version(transformers.__version__) < Version("5.16"):
        pytest.skip("transformers' expert-parallel load shards the experts as DTensors from 5.16")
    cpu_dist_workers.run(
        _test_cost_counts_each_projection_by_its_own_layout, down_proj_as=down_proj_as
    )


def _test_tensor_parallel_cost_counts_a_dtensor_weight_once(rank, size):
    linear = mtq.quantize(torch.nn.Linear(8, 8), mtq.INT8_DEFAULT_CFG)
    mesh = init_device_mesh("cpu", (size,))
    parallelize_module(linear, mesh, ColwiseParallel())  # its weight a DTensor, whole over the mesh
    linear.parallel_state = ParallelState(-1, tensor_parallel_group=mesh.get_group())
    hparam = QuantRecipeHparam([QuantRecipe(mtq.INT8_DEFAULT_CFG)], quant_modules=[linear])
    assert isinstance(linear.weight, DTensor)
    assert hparam.get_cost(QuantRecipe(quant_cfg=None)) == linear.weight.numel()


def test_tensor_parallel_cost_counts_a_dtensor_weight_once(cpu_dist_workers):
    """A linear sharded tensor-parallel as a DTensor, as transformers shards one from 5.16, counts
    its whole size once, not once per rank of its tensor-parallel group."""
    cpu_dist_workers.run(_test_tensor_parallel_cost_counts_a_dtensor_weight_once)


def _weight_search(model, data_loader, directory):
    return mtq.auto_quantize(
        model,
        constraints={"effective_bits": 6.0},
        quantization_formats=[mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG],
        data_loader=data_loader,
        forward_step=lambda model, batch: model(**batch),
        loss_func=lambda output, _: output.loss,
        num_calib_steps=1,
        num_score_steps=1,
        checkpoint=str(directory),
    )[1]


def _test_expert_parallel_weight_search_resumes(rank, size, directory, files):
    register_torch_a2a()
    gen = torch.Generator().manual_seed(1)
    batches = []
    for _ in range(size):
        input_ids = torch.randint(0, 64, (2, 8), generator=gen)
        batches.append({"input_ids": input_ids, "labels": input_ids})

    def search(model=None):
        model = model or _sharded_like_the_expert_parallel_load(_tiny_qwen3_moe("torch_a2a"), size)
        return _weight_search(model, batches[rank::size], directory)

    searched = search()
    if files == "in_one_process":  # resumed by the test's own process
        return
    if files == "swapped" and rank == 0:  # bounded_collectives waits for it
        first, second, spare = (directory / f"{name}.pth" for name in ("rank0", "rank1", "spare"))
        first.rename(spare)
        second.rename(first)
        spare.rename(second)
    if files == "legacy_swapped" and rank == 0:  # as written before the writer was recorded
        paths = [directory / f"rank{r}.pth" for r in range(size)]
        states = [safe_load(path) for path in paths]
        for state in states:
            for key in ("checkpoint_rank", "checkpoint_world_size", "distribution_plan"):
                state.pop(key)
            for key in ("parallel_layout", "search_id"):
                state.pop(key)
        for path, state in zip(paths, states[::-1]):
            safe_save(state, path)
    if files == "other_plan":  # as one with another expert-parallel degree or dense layout records
        path = directory / f"rank{rank}.pth"
        safe_save({**safe_load(path), "distribution_plan": (size, 1, "replicate")}, path)
    if files == "no_weight_layouts":  # as a search on plain shards, before transformers 5.16, does
        path = directory / f"rank{rank}.pth"
        state = safe_load(path)
        layout = tuple((name, groups) for name, groups, *_ in state["parallel_layout"])
        safe_save({**state, "parallel_layout": layout}, path)
    # Each rank's file holds its own experts' quantizer states, and the same scores and costs.
    with bounded_collectives():
        refused = {
            # The scores agree, but not whose experts they hold.
            "swapped": "written by rank",
            "other_plan": "written under",
            # Each rank's calibration of its own experts, unverifiable.
            "legacy_swapped": "records no parallel layout",
            # The experts' DTensor shards, unverifiable.
            "no_weight_layouts": "no layout of a DTensor weight's shards",
        }
        if files in refused:
            model = _sharded_like_the_expert_parallel_load(_tiny_qwen3_moe("torch_a2a"), size)
            with pytest.raises(ValueError, match=refused[files]):
                search(model)
            # Refused before any candidate calibrates, handing back the unconverted model, which the
            # caller can still search afresh.
            assert not any(isinstance(module, TensorQuantizer) for module in model.modules())
            return
        resumed = search()
    assert resumed["best"]["recipe"] == searched["best"]["recipe"]
    assert resumed["candidate_stats"] == searched["candidate_stats"]


@pytest.mark.parametrize(
    "files",
    ["own", "swapped", "legacy_swapped", "other_plan", "no_weight_layouts", "in_one_process"],
)
def test_expert_parallel_weight_search_resumes_from_its_checkpoint(
    cpu_dist_workers, tmp_path, files
):
    transformers = pytest.importorskip("transformers")
    if Version(transformers.__version__) < Version("5.16"):
        pytest.skip("transformers' expert-parallel load shards the experts as DTensors from 5.16")
    cpu_dist_workers.run(
        _test_expert_parallel_weight_search_resumes, directory=tmp_path, files=files
    )
    if files == "in_one_process":
        # One process takes rank 0's file, whose calibration holds rank 0's experts alone: refused
        # before the model is converted, also with no plan recorded, as Megatron records none.
        path = tmp_path / "rank0.pth"
        safe_save({**safe_load(path), "distribution_plan": None}, path)
        model = _tiny_qwen3_moe("grouped_mm")
        input_ids = torch.randint(0, 64, (2, 8))
        with pytest.raises(ValueError, match="get_auto_quantize_config"):
            _weight_search(model, [{"input_ids": input_ids, "labels": input_ids}], tmp_path)
        assert not any(isinstance(module, TensorQuantizer) for module in model.modules())


def _test_search_refused_on_one_rank(rank, size, method, fault):
    register_torch_a2a()
    model = _sharded_like_the_expert_parallel_load(_tiny_qwen3_moe("torch_a2a"), size)
    # Rank 0 alone handed the model without the mesh its experts are sharded over, with that mesh's
    # ranks in another order or over another communicator, with an expert projection on another
    # communicator of the same ranks, with no distribution plan recorded, with its experts naming a
    # group of rank 0 alone as their expert-parallel group, with an expert projection of the same
    # size sharded on its second dim over the same mesh, or with its experts counting every rank's
    # experts as their own; or every rank counting every rank's experts; or rank 1 holding and
    # counting every rank's experts; or both ranks holding two layers' expert
    # projections over two communicators of the same ranks, the other way round or alike with the
    # layers registered in another order on rank 1; or rank 1 registering a layer's experts before
    # its attention; or rank 0 syncing an attention over another communicator of the same ranks.
    own_group = torch.distributed.new_group(ranks=[0]) if fault == "own_ep_group" else None
    fault_groups = []

    def another_communicator():
        # A short timeout fails a regressed check fast, rather than at the worker job's timeout.
        fault_groups.append(torch.distributed.new_group(timeout=timedelta(seconds=10)))
        return DeviceMesh.from_group(fault_groups[-1], "cpu")

    other_mesh = {
        "reordered_mesh": lambda: DeviceMesh("cpu", torch.arange(size).flip(0)),
        "mesh_over_another_communicator": another_communicator,
        "expert_over_another_communicator": another_communicator,
        "experts_over_swapped_communicators": lambda: [another_communicator() for _ in range(2)],
        "experts_in_another_order": lambda: [another_communicator() for _ in range(2)],
        "dense_over_another_communicator": another_communicator,
    }.get(fault, lambda: None)()
    experts = model.model.layers[0].mlp.experts

    def rewrap(experts, mesh):
        # The same shard on another mesh, not wrapped in a Parameter: its detach would take
        # DTensor's sharding cache, which keys meshes by their ranks, and hand back the model's mesh.
        weight = experts.gate_up_proj
        experts._parameters["gate_up_proj"] = DTensor.from_local(
            weight.to_local(), mesh, weight.placements, run_check=False
        )

    if fault == "experts_over_swapped_communicators":
        for layer, mesh in zip(model.model.layers, other_mesh if rank == 0 else other_mesh[::-1]):
            rewrap(layer.mlp.experts, mesh)
    elif fault == "experts_in_another_order":  # each layer on one communicator, rank 1 reordered
        for layer, mesh in zip(model.model.layers, other_mesh):
            rewrap(layer.mlp.experts, mesh)
        if rank == 1:
            layers = list(model.model.layers._modules.items())
            model.model.layers._modules.clear()
            model.model.layers._modules.update(reversed(layers))
    elif fault == "dense_over_another_communicator":
        if rank == 0:  # its attention's data-parallel group, the same ranks on another communicator
            model.model.layers[0].self_attn._parallel_state = ParallelState(fault_groups[-1])
    elif fault == "dense_and_experts_in_another_order":
        if rank == 1:  # a layer's experts registered before its attention
            children = model.model.layers[0]._modules
            reordered = sorted(children.items(), key=lambda child: child[0] != "mlp")
            children.clear()
            children.update(reordered)
    elif fault.startswith("global_expert_count"):
        # Every rank's own experts plain, as loads before 5.16 keep them.
        if fault.endswith("plain_shards"):
            for layer in model.model.layers:
                for attr in ("gate_up_proj", "down_proj"):
                    weight = getattr(layer.mlp.experts, attr)
                    setattr(layer.mlp.experts, attr, torch.nn.Parameter(weight.to_local()))
        if rank == 0 or fault.endswith("every_rank"):  # counting every rank's experts as its own
            experts.num_experts *= size
    elif fault == "count_unlike_peers":  # plain experts, as loads before 5.16 keep them
        for attr in ("gate_up_proj", "down_proj"):
            local = getattr(experts, attr).to_local()
            # Rank 1's holding every rank's experts, as many as it counts.
            held = torch.cat([local] * size) if rank == 1 else local
            setattr(experts, attr, torch.nn.Parameter(held))
        if rank == 1:
            experts.num_experts *= size
    elif rank == 0 and fault == "no_mesh":
        del model._device_mesh
    elif rank == 0 and fault == "expert_over_another_communicator":
        rewrap(experts, other_mesh)
    elif rank == 0 and fault == "no_plan":
        delattr(model, "_modelopt_distribution_plan")
    elif rank == 0 and other_mesh is not None:
        model._device_mesh = other_mesh
    elif rank == 0 and fault == "own_ep_group":
        experts._parallel_state.expert_model_parallel_group = DistributedProcessGroup(own_group)
    elif rank == 0:
        num_experts, rows, columns = experts.down_proj.shape
        local = experts.down_proj.to_local().reshape(num_experts, rows // size, columns)
        experts.down_proj = torch.nn.Parameter(
            DTensor.from_local(local, experts.down_proj.device_mesh, [Shard(1)], run_check=False),
            requires_grad=False,
        )
    if method == "kl_div":
        search, forward_step, constraints = _kv_cache_search()
    else:
        search = {
            "quantization_formats": [mtq.INT8_DEFAULT_CFG],
            "loss_func": lambda output, _: output.loss,
        }
        forward_step, constraints = (lambda model, batch: model(**batch)), {"effective_bits": 8.0}
    input_ids = torch.randint(0, 64, (2, 8), generator=torch.Generator().manual_seed(rank))
    # The ranks' comparison refuses communicators or a plan they hold otherwise, on every rank.
    if "communicator" in fault:
        error, match = ValueError, "different communicators"
    elif fault.endswith("in_another_order"):
        error, match = ValueError, "different orders"
    elif fault == "no_plan" and method != "kl_div":
        error, match = ValueError, "different distribution plans"
    elif fault == "count_unlike_peers":
        error, match = ValueError, "different numbers of their routed experts"
    elif fault == "global_expert_count_on_every_rank":  # alike across the ranks, each refuses it
        error, match = ValueError, "experts on this rank, but its gate_up_proj holds"
    elif rank == 1:
        error, match = RuntimeError, "rank 0 failed to compute"
    elif fault == "no_plan":
        # The KV-cache search's check of the experts' groups refuses before the plans' comparison.
        error, match = NotImplementedError, "recorded distribution plan is expert-parallel"
    elif fault == "no_mesh":
        error, match = RuntimeError, "carries no device mesh"
    elif fault == "reordered_mesh":
        error, match = ValueError, "expert-parallel mesh spans ranks"
    elif fault.startswith("global_expert_count"):
        error, match = ValueError, "experts on this rank, but its gate_up_proj holds"
    elif method == "kl_div":  # the experts' DTensors refused as TP's
        error, match = NotImplementedError, "not TP"
    else:
        error, match = (
            NotImplementedError,
            "ParallelState to name" if fault == "own_ep_group" else "sharded on their first dim",
        )
    try:
        with bounded_collectives(), pytest.raises(error, match=match):
            mtq.auto_quantize(
                model,
                constraints=constraints,
                data_loader=[{"input_ids": input_ids, "labels": input_ids}],
                forward_step=forward_step,
                num_calib_steps=1,
                num_score_steps=1,
                method=method,
                **search,
            )
    finally:
        if own_group is not None and rank == 0:
            torch.distributed.destroy_process_group(own_group)
        for group in fault_groups:
            torch.distributed.destroy_process_group(group)
    assert not any(isinstance(module, TensorQuantizer) for module in model.modules())


@pytest.mark.parametrize(
    "fault",
    [
        "no_mesh",
        "reordered_mesh",
        "mesh_over_another_communicator",
        "expert_over_another_communicator",
        "experts_over_swapped_communicators",
        "experts_in_another_order",
        "dense_and_experts_in_another_order",
        "dense_over_another_communicator",
        "no_plan",
        "own_ep_group",
        "expert_on_another_dim",
        "global_expert_count",
        "global_expert_count_on_plain_shards",
        "global_expert_count_on_every_rank",
        "count_unlike_peers",
    ],
)
@pytest.mark.parametrize("method", ["gradient", "kl_div"])
def test_expert_parallel_search_refused_on_one_rank_raises_on_every_rank(
    cpu_dist_workers, method, fault
):
    """A rank whose model lacks the mesh its experts are sharded over or holds it in another rank
    order or over another communicator, holds an expert projection on another communicator, records
    no plan, or whose experts name other groups, are sharded on another dim or count every rank's
    experts, every rank so counting, a rank holding more experts than its peers, and ranks
    holding two layers' expert projections over two communicators the other way round, or alike
    but registered in another order, and a rank registering a layer's experts before its attention
    or syncing an attention over another communicator, fail the weight and the KV-cache search on
    every rank before any converts its model."""
    transformers = pytest.importorskip("transformers")
    if Version(transformers.__version__) < Version("5.16"):
        pytest.skip("transformers' expert-parallel load shards the experts as DTensors from 5.16")
    cpu_dist_workers.run(_test_search_refused_on_one_rank, method=method, fault=fault)


def test_a_row_of_ranks_recording_no_plan_is_refused():
    """Four ranks at EP=2 whose first row records no plan, so holds no mesh: each row's meshes agree
    with themselves, so only the plans' comparison across every rank, in the setup collective,
    refuses the row. With the plan on every rank, each row on a communicator of its own passes."""
    experts = "model.layers.0.mlp.experts"
    rows = [
        ([0, 1], "1", "one order", {f"{experts}.gate_up_proj": "1"}, {}, {}),
        ([2, 3], "2", "one order", {f"{experts}.gate_up_proj": "2"}, {}, {}),
    ]
    setups = [((4, 2, "replicate"), rows[rank // 2]) for rank in range(4)]
    model_quant._refuse_unlike_meshes(setups)
    with pytest.raises(ValueError, match="different distribution plans"):
        model_quant._refuse_unlike_meshes([(None, None), (None, None), *setups[2:]])


def test_a_row_of_ranks_walking_its_experts_otherwise_is_refused():
    """Four ranks at EP=2 whose second row registers the experts in another order: each row's meshes
    agree with themselves, but calibration syncs the experts' scales across the rows too, so the
    comparison of the order across every rank refuses it."""
    experts = ["model.layers.0.mlp.experts", "model.layers.1.mlp.experts"]

    def row(ranks, communicator, order):
        weights = {f"{name}.gate_up_proj": communicator for name in order}
        return ranks, communicator, "\n".join(order), weights, {}, {}

    plan = (4, 2, "replicate")
    first, second = row([0, 1], "1", experts), row([2, 3], "2", experts[::-1])
    with pytest.raises(ValueError, match="different orders"):
        model_quant._refuse_unlike_meshes(
            [(plan, first), (plan, first), (plan, second), (plan, second)]
        )


_STATIC_BIAS_INT8 = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
        {
            "quantizer_name": "*input_quantizer",
            "cfg": {"num_bits": 8, "axis": None, "bias": {-1: None, "type": "static"}},
        },
    ],
    "algorithm": "max",
}


# The same bias on an input pinned to a constant amax: calibration loads it no bias, which its
# quantization still reads.
_STATIC_BIAS_CONSTANT_AMAX_INT8 = {
    **_STATIC_BIAS_INT8,
    "quant_cfg": [
        *_STATIC_BIAS_INT8["quant_cfg"][:-1],
        {
            **_STATIC_BIAS_INT8["quant_cfg"][-1],
            "cfg": {**_STATIC_BIAS_INT8["quant_cfg"][-1]["cfg"], "constant_amax": 1.0},
        },
    ],
}
# And on a weight pinned so, whose bias calibration would otherwise load from the weight.
_STATIC_WEIGHT_BIAS_CONSTANT_AMAX_INT8 = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {
            "quantizer_name": "*weight_quantizer",
            "cfg": {**_STATIC_BIAS_INT8["quant_cfg"][-1]["cfg"], "axis": 0, "constant_amax": 1.0},
        },
    ],
    "algorithm": "max",
}
_PINNED_STATIC_BIAS = {
    "constant_amax_on_an_empty_shard": _STATIC_BIAS_CONSTANT_AMAX_INT8,
    "constant_amax_weight_on_an_empty_shard": _STATIC_WEIGHT_BIAS_CONSTANT_AMAX_INT8,
}


def _test_static_bias_refused(rank, size, where):
    register_torch_a2a()
    model = _sharded_like_the_expert_parallel_load(_tiny_qwen3_moe("torch_a2a"), size)
    if where in _PINNED_STATIC_BIAS:
        # Every token to the first rank's experts, the other rank's getting none.
        experts_per_rank = model.config.num_experts // size
        for layer in model.model.layers:
            layer.mlp.gate.register_forward_hook(
                lambda module, args, output: (*output[:2], output[2] % experts_per_rank)
            )
    search = (
        {"quantization_formats": [_STATIC_BIAS_INT8, mtq.INT8_DEFAULT_CFG]}
        if where == "candidate"
        else {  # on the routed experts alone, which the hook leaves one rank no tokens of
            "quantization_formats": [mtq.INT8_DEFAULT_CFG],
            "module_search_spaces": [
                {
                    "module_name_patterns": ["*mlp.experts"],
                    "quantization_formats": [_PINNED_STATIC_BIAS[where], mtq.INT8_DEFAULT_CFG],
                }
            ],
        }
        if where in _PINNED_STATIC_BIAS
        else {
            "fixed_quantization_config": _STATIC_BIAS_INT8,
            "module_search_spaces": [
                {
                    "module_name_patterns": ["*mlp.experts"],
                    "quantization_formats": [mtq.INT8_DEFAULT_CFG],
                }
            ],
        }
    )
    input_ids = torch.randint(0, 64, (2, 8), generator=torch.Generator().manual_seed(rank))
    match = (
        "static bias for model.layers.0.mlp.experts"
        if where.startswith("constant")
        else "static bias"
    )
    with bounded_collectives(), pytest.raises(NotImplementedError, match=match):
        mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0},
            data_loader=[{"input_ids": input_ids, "labels": input_ids}],
            forward_step=lambda model, batch: model(**batch),
            loss_func=lambda output, _: output.loss,
            num_calib_steps=1,
            num_score_steps=1,
            **search,
        )
    assert not any(isinstance(module, TensorQuantizer) for module in model.modules())


@pytest.mark.parametrize("where", ["candidate", "fixed_baseline", *_PINNED_STATIC_BIAS])
def test_expert_parallel_search_refuses_a_static_bias_on_every_rank(cpu_dist_workers, where):
    """A static bias each rank keeps from its own data, and loads alone, failing when routing gave
    its experts no tokens, is refused on every rank before any calibrates, in a candidate or a fixed
    baseline, handing back the unconverted model. So is one on an input or a weight pinned to a
    constant amax, whose quantization reads a bias calibration never loads: with every token routed
    to one rank's experts, that rank would raise in the experts' forward while the other, with none,
    waited."""
    transformers = pytest.importorskip("transformers")
    if Version(transformers.__version__) < Version("5.16"):
        pytest.skip("transformers' expert-parallel load shards the experts as DTensors from 5.16")
    cpu_dist_workers.run(_test_static_bias_refused, where=where)


_STATIC_BIAS_ENTRY = _STATIC_BIAS_INT8["quant_cfg"][-1]
# INT8 formats whose static bias no rank calibrates from its own data: one whose input quantizers'
# entry is disabled, or whose match a later entry disables, and a weight bias, which comes from the
# weight every replica holds alike.
_STATIC_BIAS_OFF_THE_DATA = {
    "entry_disabled": [
        *_STATIC_BIAS_INT8["quant_cfg"][:-1],
        {**_STATIC_BIAS_ENTRY, "enable": False},
    ],
    "disabled_later": [
        *_STATIC_BIAS_INT8["quant_cfg"],
        {"quantizer_name": "*input_quantizer", "enable": False},
    ],
    "weight_bias": [
        {"quantizer_name": "*", "enable": False},
        {
            "quantizer_name": "*weight_quantizer",
            "cfg": {"num_bits": 8, "axis": 0, "bias": {-1: None, "type": "static"}},
        },
    ],
}


def _test_static_bias_off_the_data(rank, size, case):
    model = SimpleLinear()
    set_distribution_plan(model, DistributionPlan(size))
    torch.manual_seed(rank)  # the replicas' weights alike, each rank's batches its own
    model, search_state = mtq.auto_quantize(
        model,
        constraints={"effective_bits": 8.0},
        quantization_formats=[{"quant_cfg": _STATIC_BIAS_OFF_THE_DATA[case], "algorithm": "max"}],
        data_loader=[model.get_input() for _ in range(2)],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        num_calib_steps=1,
        num_score_steps=1,
    )
    assert search_state["best"]["is_satisfied"]
    biases = {
        name: module.bias_value
        for name, module in model.named_modules()
        if isinstance(module, TensorQuantizer) and module.is_enabled and module.bias is not None
    }
    assert bool(biases) == (case == "weight_bias")
    gathered: list = [None] * size
    torch.distributed.all_gather_object(gathered, biases)
    assert all(
        other.keys() == biases.keys() and all(torch.equal(other[n], biases[n]) for n in biases)
        for other in gathered
    )


@pytest.mark.parametrize("case", list(_STATIC_BIAS_OFF_THE_DATA))
def test_data_parallel_search_admits_a_static_bias_off_the_data(cpu_dist_workers, case):
    """A static bias no rank calibrates from its own data, as its entry disables it, or a later entry
    does, or as a weight quantizer's comes from the weight, is admitted on replicas, where the
    selected weight biases agree."""
    cpu_dist_workers.run(_test_static_bias_off_the_data, case=case)


def _test_layerwise_checkpoint_refused(rank, size, directory):
    from _test_utils.torch.transformers_models import get_tiny_llama

    # Transformer layers, which layerwise calibration finds and would checkpoint.
    model = get_tiny_llama(dtype=torch.float32)
    input_ids = torch.randint(0, 32, (1, 8), generator=torch.Generator().manual_seed(rank))
    layerwise = {"enable": True, "checkpoint_dir": str(directory)}
    with pytest.raises(NotImplementedError, match="checkpoint_dir"):
        mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0},
            quantization_formats=[
                {
                    "quant_cfg": mtq.INT8_DEFAULT_CFG["quant_cfg"],
                    "algorithm": {"method": "max", "layerwise": layerwise},
                }
            ],
            data_loader=[{"input_ids": input_ids, "labels": input_ids}],
            forward_step=lambda model, batch: model(**batch),
            loss_func=lambda output, _: output.loss,
            num_calib_steps=1,
            num_score_steps=1,
        )
    assert not any(isinstance(module, TensorQuantizer) for module in model.modules())


def test_search_over_several_processes_refuses_a_layerwise_checkpoint_dir(
    cpu_dist_workers, tmp_path
):
    """Layerwise calibration keeps a checkpoint only in one process: every rank refuses a candidate
    setting checkpoint_dir before any converts its model."""
    pytest.importorskip("transformers")
    cpu_dist_workers.run(_test_layerwise_checkpoint_refused, directory=tmp_path)


# GPTQ rewriting every weight into GGML's q8_0, whose blocks of 32 divide the tiny MoE's widths.
_GPTQ_Q8_0 = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {
            "quantizer_name": "*weight_quantizer",
            "cfg": {
                "num_bits": "q8_0",
                "block_sizes": {-1: 32},
                "backend": "ggml",
                "effective_bits": 8.5,
            },
        },
    ],
    "algorithm": {"method": "gptq", "block_size": 128},
}


def _test_gptq_refused_on_routed_experts(rank, size, experts_as):
    register_torch_a2a()
    model = _sharded_like_the_expert_parallel_load(_tiny_qwen3_moe("torch_a2a"), size)
    if experts_as == "plain_shards":  # each rank's own experts, as the load kept them before 5.16
        for layer in model.model.layers:
            for attr in ("gate_up_proj", "down_proj"):
                weight = getattr(layer.mlp.experts, attr)
                setattr(layer.mlp.experts, attr, torch.nn.Parameter(weight.to_local()))
    input_ids = torch.randint(0, 64, (2, 8), generator=torch.Generator().manual_seed(rank))
    match = "routed experts sharded expert-parallel"
    with bounded_collectives(), pytest.raises(NotImplementedError, match=match):
        mtq.auto_quantize(
            model,
            constraints={"effective_bits": 16.0},
            quantization_formats=[_GPTQ_Q8_0],
            data_loader=[{"input_ids": input_ids, "labels": input_ids}],
            forward_step=lambda model, batch: model(**batch),
            loss_func=lambda output, _: output.loss,
            num_calib_steps=1,
            num_score_steps=1,
        )
    assert not any(isinstance(module, TensorQuantizer) for module in model.modules())


@pytest.mark.parametrize("experts_as", ["dtensors", "plain_shards"])
def test_expert_parallel_search_refuses_gptq_on_routed_experts(cpu_dist_workers, experts_as):
    """GPTQ rewrites the weights it searches, which the routed experts of an expert-parallel load
    hold sharded, as DTensors or, before transformers 5.16, as each rank's plain share: every rank
    refuses it before any calibrates, handing back the unconverted model."""
    transformers = pytest.importorskip("transformers")
    if Version(transformers.__version__) < Version("5.16"):
        pytest.skip("transformers' expert-parallel load shards the experts as DTensors from 5.16")
    cpu_dist_workers.run(_test_gptq_refused_on_routed_experts, experts_as=experts_as)


# Input scales the routed experts' tokens, [tokens, hidden], shape, which routing changes with each
# batch and rank: kept per token, by an axis or by block sizes of None along the hidden dim, and
# static blocks, also on a quantizer that calibrates none.
_EXPERT_INPUT_LAYOUTS = {
    "per_token": {"axis": 0},
    "per_token_blocks": {"block_sizes": {-1: None, "type": "dynamic"}},
    "static_blocks": {"block_sizes": {-1: 16}},
    "static_blocks_quantized_dynamically": {"block_sizes": {-1: 16}, "type": "dynamic"},
}


def _test_expert_input_scale_layout(rank, size, layout):
    register_torch_a2a()
    model = _sharded_like_the_expert_parallel_load(_tiny_qwen3_moe("torch_a2a"), size)
    # Batches of one size, whose tokens routing sends each rank's experts in other numbers.
    generator = torch.Generator().manual_seed(rank)
    batches = [torch.randint(0, 64, (2, 8), generator=generator) for _ in range(2)]

    def search(input_layout):
        int8 = {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
                {"quantizer_name": "*input_quantizer", "cfg": {"num_bits": 8, **input_layout}},
            ],
            "algorithm": "max",
        }
        return mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0},
            quantization_formats=[int8],
            data_loader=[{"input_ids": batch, "labels": batch} for batch in batches],
            forward_step=lambda model, batch: model(**batch),
            loss_func=lambda output, _: output.loss,
            num_calib_steps=2,
            num_score_steps=1,
        )

    with bounded_collectives():
        with pytest.raises(NotImplementedError, match="shaped by the tokens"):
            search(_EXPERT_INPUT_LAYOUTS[layout])
        assert not any(isinstance(module, TensorQuantizer) for module in model.modules())
        # The same model searched again, per channel, a fixed width the tokens do not shape.
        assert search({"axis": -1})[1]["best"]["is_satisfied"]


@pytest.mark.parametrize("layout", list(_EXPERT_INPUT_LAYOUTS))
def test_expert_parallel_search_refuses_expert_input_scales_tokens_shape(cpu_dist_workers, layout):
    """The tokens routing sends a rank's experts change in number with each batch and rank, so a
    static input scale kept per token or in static blocks would change shape on the ranks whose
    count changed: every rank refuses it before any calibrates, handing back the unconverted model,
    which a per-channel scale, of a fixed width, then searches."""
    transformers = pytest.importorskip("transformers")
    if Version(transformers.__version__) < Version("5.16"):
        pytest.skip("transformers' expert-parallel load shards the experts as DTensors from 5.16")
    cpu_dist_workers.run(_test_expert_input_scale_layout, layout=layout)


def _test_aumann_shapley_totals_over_an_expert_parallel_world(rank, size):
    # Under a recorded expert-parallel plan each rank scores a batch of its own, also when no module
    # the search reaches carries a parallel state: the loss and token totals sum over every rank.
    model = torch.nn.Linear(4, 4)
    set_distribution_plan(model, DistributionPlan(size, ep_size=size))
    searcher = AutoQuantizeAumannShapleySearcher()
    searcher.model = model
    total = sum(range(1, size + 1))
    with bounded_collectives():
        assert searcher._reduce_loss_scalar(float(rank + 1)) == total
        assert searcher._reduce_token_count(rank + 1) == total


def test_aumann_shapley_totals_over_an_expert_parallel_world(cpu_dist_workers):
    cpu_dist_workers.run(_test_aumann_shapley_totals_over_an_expert_parallel_world)


def _test_batches_unequal_on_one_rank(rank, size):
    register_torch_a2a()
    model = _sharded_like_the_expert_parallel_load(_tiny_qwen3_moe("torch_a2a"), size)
    # Two batches on rank 0, one on rank 1, whose experts' all-to-alls would leave rank 0 waiting.
    gen = torch.Generator().manual_seed(rank)
    ids = [torch.randint(0, 64, (2, 8), generator=gen) for _ in range(size - rank)]
    with bounded_collectives(), pytest.raises(ValueError, match="same number of batches"):
        mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0},
            quantization_formats=[mtq.INT8_DEFAULT_CFG],
            data_loader=[{"input_ids": i, "labels": i} for i in ids],
            forward_step=lambda model, batch: model(**batch),
            loss_func=lambda output, _: output.loss,
            num_calib_steps=size,
            num_score_steps=size,
        )


def test_expert_parallel_batches_unequal_on_one_rank_raise_on_every_rank(cpu_dist_workers):
    transformers = pytest.importorskip("transformers")
    if Version(transformers.__version__) < Version("5.16"):
        pytest.skip("transformers' expert-parallel load shards the experts as DTensors from 5.16")
    cpu_dist_workers.run(_test_batches_unequal_on_one_rank)


def _test_kv_resume_with_one_stale_expert_shard(rank, size, directory):
    register_torch_a2a()
    search, forward_step, constraints = _kv_cache_search()
    gen = torch.Generator().manual_seed(1)
    batches = [{"input_ids": torch.randint(0, 64, (2, 8), generator=gen)} for _ in range(size)]

    def kv_search(stale):
        model = _sharded_like_the_expert_parallel_load(_tiny_qwen3_moe("torch_a2a"), size)
        mtq.quantize(model, mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
        if stale:
            # This rank's experts no longer hold the weight scales its checkpoint was taken on.
            quantizer = next(
                module
                for name, module in model.named_modules()
                if "mlp.experts" in name
                and isinstance(module, TensorQuantizer)
                and module.is_enabled
            )
            quantizer.amax = quantizer.amax * 2
        mtq.auto_quantize(
            model,
            constraints=constraints,
            data_loader=batches[rank::size],
            forward_step=forward_step,
            num_calib_steps=1,
            num_score_steps=1,
            method="kl_div",
            checkpoint=str(directory),
            **search,
        )

    kv_search(stale=False)
    # No other rank compares this rank's experts' part of its checkpoint, so its verdict joins the
    # cross-rank check: every rank refuses the resume, not this one alone with the others waiting.
    with bounded_collectives(), pytest.raises(ValueError, match="identical search configuration"):
        kv_search(stale=rank == 1)


def test_expert_parallel_kv_resume_refuses_one_stale_expert_shard_on_every_rank(
    cpu_dist_workers, tmp_path
):
    transformers = pytest.importorskip("transformers")
    if Version(transformers.__version__) < Version("5.16"):
        pytest.skip("transformers' expert-parallel load shards the experts as DTensors from 5.16")
    cpu_dist_workers.run(_test_kv_resume_with_one_stale_expert_shard, directory=tmp_path)


def test_score_hparam_registration_preserves_order():
    quant_modules = [
        mtq.quantize(torch.nn.Linear(4, 4), mtq.INT8_DEFAULT_CFG),
        mtq.quantize(torch.nn.Linear(4, 4), mtq.INT8_DEFAULT_CFG),
    ]
    score_module = torch.nn.Identity()
    recipe = QuantRecipe(mtq.INT8_DEFAULT_CFG)

    first = QuantRecipeHparam(
        [recipe],
        quant_modules=[quant_modules[0], quant_modules[1], quant_modules[0]],
        score_modules=[score_module, score_module],
    )
    second = QuantRecipeHparam(
        [recipe],
        quant_modules=[quant_modules[1]],
        score_modules=[score_module],
    )

    assert first.quant_modules == quant_modules
    assert first.score_modules == [score_module]
    assert score_module._hparams_for_scoring == [first, second]


def test_gradient_scoring_tracks_reused_module_invocations():
    """Each autograd use of a shared score module retains its own replay difference."""
    no_quant_recipe = QuantRecipe(quant_cfg=None)
    quant_recipe = QuantRecipe(mtq.INT8_DEFAULT_CFG)

    class TestHparam:
        is_configurable = True
        choices = scored_choices = [no_quant_recipe, quant_recipe]
        active = no_quant_recipe

    class ScoreModule(torch.nn.Module):
        def forward(self, x):
            scale = 1.0 if hparam.active == no_quant_recipe else 2.0
            return scale * x

    class ReusedScoreModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = ScoreModule()

        def forward(self, x):
            first = self.shared(x)
            second = self.shared(3.0 * x)
            # This use does not participate in autograd.
            self.shared(5.0 * x.detach())
            # This output requires grad but is intentionally unused by the loss.
            self.shared(7.0 * x)
            return first.sum() + 2.0 * second.sum()

    model = ReusedScoreModule()
    score_module = model.shared
    hparam = TestHparam()
    hparam._importance_dict = {recipe: {score_module: None} for recipe in hparam.choices}
    score_module._hparams_for_scoring = [hparam]
    inputs = torch.tensor([[1.0, 2.0]], requires_grad=True)

    hparam._importance_dict[quant_recipe][score_module] = None
    delayed_session = _AutoQuantizeGradientScoringSession(model, [score_module], lambda *_: True)
    with delayed_session:
        delayed_loss = model(inputs)
        assert delayed_session._output_grad_hook_handles

    assert not delayed_session._output_grad_hook_handles
    delayed_loss.backward()
    assert hparam._importance_dict[quant_recipe][score_module] is None

    with _AutoQuantizeGradientScoringSession(model, [score_module], lambda *_: True):
        model(inputs).backward()

    # First use: sum(x**2) = 5. Second use: sum((2 * 3x)**2) = 180.
    importance = hparam._importance_dict[quant_recipe][score_module]
    torch.testing.assert_close(
        importance,
        torch.tensor(185.0, device=importance.device),
        rtol=0,
        atol=1e-6,
    )


def test_gradient_scoring_restores_model_after_failure():
    model = SimpleLinear()
    patched_modules = []

    def fail_during_scoring(model, data):
        model(data)
        patched_modules.extend(
            module
            for module in model.modules()
            if getattr(module.forward, "__name__", None) == "patched_forward"
        )
        raise RuntimeError("stop after scoring forward")

    with pytest.raises(RuntimeError, match="stop after scoring forward"):
        mtq.auto_quantize(
            model,
            constraints={"effective_bits": 12.0},
            quantization_formats=[mtq.INT8_DEFAULT_CFG],
            data_loader=[model.get_input()],
            forward_step=lambda model, batch: model(batch),
            forward_backward_step=fail_during_scoring,
            num_calib_steps=1,
            num_score_steps=1,
        )

    assert patched_modules
    assert all(
        getattr(module.forward, "__name__", None) != "patched_forward" for module in patched_modules
    )
    assert all("forward" not in module.__dict__ for module in patched_modules)
    assert all(param.requires_grad for param in model.parameters())
    for module in model.modules():
        for hparam in getattr(module, "_hparams_for_scoring", []):
            assert hparam.active == hparam.original


@pytest.mark.parametrize("cudnn_enabled", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_backward_scoring_session_preserves_sdpa_backends(cudnn_enabled, fail):
    original = torch.backends.cuda.cudnn_sdp_enabled()
    others = (
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
    )
    try:
        torch.backends.cuda.enable_cudnn_sdp(cudnn_enabled)
        with (
            pytest.raises(RuntimeError, match="scoring failed") if fail else nullcontext(),
            _AutoQuantizeGradientScoringSession(torch.nn.Identity(), [], lambda *_: False),
        ):
            assert torch.backends.cuda.cudnn_sdp_enabled() == cudnn_enabled
            assert others == (
                torch.backends.cuda.flash_sdp_enabled(),
                torch.backends.cuda.mem_efficient_sdp_enabled(),
                torch.backends.cuda.math_sdp_enabled(),
            )
            if fail:
                raise RuntimeError("scoring failed")
    finally:
        restored = torch.backends.cuda.cudnn_sdp_enabled()
        torch.backends.cuda.enable_cudnn_sdp(original)
    assert restored == cudnn_enabled


@pytest.mark.parametrize("bad_gradient", [float("nan"), float("inf"), -float("inf")])
def test_auto_quantize_fails_fast_on_nonfinite_gradients(bad_gradient):
    model = SimpleLinear()
    original_cudnn = torch.backends.cuda.cudnn_sdp_enabled()

    def loss_func(output, _data):
        output.register_hook(lambda grad: torch.full_like(grad, bad_gradient))
        return output.sum()

    every_rank_calibrates = []  # in each of the search's forwards

    def forward_step(model, batch):
        every_rank_calibrates.append(model_calib._EVERY_RANK_CALIBRATES)
        return model(batch)

    with pytest.raises(RuntimeError, match="Non-finite output gradients in module") as exc_info:
        mtq.auto_quantize(
            model,
            constraints={"effective_bits": 12.0},
            quantization_formats=[mtq.INT8_DEFAULT_CFG],
            data_loader=[model.get_input()],
            forward_step=forward_step,
            loss_func=loss_func,
            num_calib_steps=1,
            num_score_steps=1,
        )

    assert "torch.backends.cuda.enable_cudnn_sdp(False)" in str(exc_info.value)
    assert torch.backends.cuda.cudnn_sdp_enabled() == original_cudnn
    assert model_calib._ENABLE_FOLDING_PQS_TO_WEIGHTS  # a scoring failure hands back folding
    # The search calibrates with every rank in step, which a group's refusal in the experts' input
    # amax share relies on, and that ends with the search, also when it fails.
    assert every_rank_calibrates and all(every_rank_calibrates)
    assert not model_calib._EVERY_RANK_CALIBRATES
    assert any(
        f"module '{name}'" in str(exc_info.value)
        for name, module in model.named_modules()
        if getattr(module, "_hparams_for_scoring", [])
    )
    for name, module in model.named_modules():
        for hparam in getattr(module, "_hparams_for_scoring", []):
            assert "forward" not in module.__dict__
            assert hparam.active == hparam.original
            for recipe in hparam.choices:
                importance = hparam._importance_dict[recipe][module]
                if f"module '{name}'" in str(exc_info.value):
                    assert importance is None
                else:
                    assert importance is None or torch.isfinite(importance).all()


def test_backward_scoring_session_restores_partial_setup():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    score_module = model[0]
    score_module._hparams_for_scoring = []
    score_module.weight.requires_grad = False
    original_requires_grad = {name: param.requires_grad for name, param in model.named_parameters()}

    def fail_on_second_parameter(name, _model):
        if name.endswith("bias"):
            raise RuntimeError("stop during scoring setup")
        return True

    session = _AutoQuantizeGradientScoringSession(
        model,
        [score_module],
        fail_on_second_parameter,
    )
    with pytest.raises(RuntimeError, match="stop during scoring setup"), session:
        pytest.fail("scoring setup should not complete")

    assert "forward" not in score_module.__dict__
    assert {
        name: param.requires_grad for name, param in model.named_parameters()
    } == original_requires_grad


@pytest.mark.parametrize("instance_override", [False, True])
def test_gradient_scoring_restores_forward_attribute_layout(instance_override):
    module = torch.nn.Identity()
    module._hparams_for_scoring = []

    def original_forward(x):
        return x + 1

    original_override = original_forward
    if instance_override:
        module.forward = original_override

    session = _AutoQuantizeGradientScoringSession(
        module,
        [module],
        lambda _name, _model: False,
    )
    with pytest.raises(RuntimeError, match="stop during scoring"), session:
        assert module.__dict__["forward"] is not original_override
        raise RuntimeError("stop during scoring")

    if instance_override:
        assert module.__dict__["forward"] is original_override
    else:
        assert "forward" not in module.__dict__


def test_auto_quantize_budget_uses_no_quant_candidate_cost():
    class _BudgetCaptureSearcher(AutoQuantizeGradientSearcher):
        def run_search_with_stats(self, max_weight_size, verbose=False):
            self.max_weight_size = max_weight_size
            return {}, True

    searcher = _BudgetCaptureSearcher()
    searcher.reset_search()
    searcher.model = torch.nn.Module()
    searcher.config = {"verbose": False}
    searcher.constraints = {"effective_bits": 8.0}
    searcher.candidate_stats = {
        "local_expert.quant_recipe": {
            "formats": [QuantRecipe(mtq.NVFP4_DEFAULT_CFG), QuantRecipe(None)],
            "scores": [1.0, 0.0],
            "costs": [25.0, 100.0],
        }
    }

    searcher.run_search()

    assert searcher.max_weight_size == 50.0


def test_estimate_quant_compression():
    # NVFP4 weight/input carry effective_bits=4.5 from configs/numerics/nvfp4 -> 4.5/16 = 0.28125.
    nvfp4_affine_kv_cfg = mtq.config.QuantizeConfig(**mtq.NVFP4_AFFINE_KV_CFG)
    assert estimate_quant_compression(nvfp4_affine_kv_cfg) == 0.28125

    nvfp4_awq_clip_cfg = mtq.config.QuantizeConfig(**mtq.NVFP4_AWQ_CLIP_CFG)
    assert estimate_quant_compression(nvfp4_awq_clip_cfg) == 0.28125

    nvfp4_awq_full_cfg = mtq.config.QuantizeConfig(**mtq.NVFP4_AWQ_FULL_CFG)
    assert estimate_quant_compression(nvfp4_awq_full_cfg) == 0.28125

    nvfp4_awq_lite_cfg = mtq.config.QuantizeConfig(**mtq.NVFP4_AWQ_LITE_CFG)
    assert estimate_quant_compression(nvfp4_awq_lite_cfg) == 0.28125

    nvfp4_default_cfg = mtq.config.QuantizeConfig(**mtq.NVFP4_DEFAULT_CFG)
    assert estimate_quant_compression(nvfp4_default_cfg) == 0.28125

    nvfp4_kv_cfg = mtq.config.QuantizeConfig(**mtq.NVFP4_KV_CFG)
    assert estimate_quant_compression(nvfp4_kv_cfg) == 0.28125

    nvfp4_kv_rotate_cfg = mtq.config.QuantizeConfig(**mtq.NVFP4_KV_ROTATE_CFG)
    assert estimate_quant_compression(nvfp4_kv_rotate_cfg) == 0.28125

    nvfp4_svdquant_default_cfg = mtq.config.QuantizeConfig(**mtq.NVFP4_SVDQUANT_DEFAULT_CFG)
    assert estimate_quant_compression(nvfp4_svdquant_default_cfg) == 0.28125

    int8_default_cfg = mtq.config.QuantizeConfig(**mtq.INT8_DEFAULT_CFG)
    assert estimate_quant_compression(int8_default_cfg) == 0.5

    int8_smoothquant_cfg = mtq.config.QuantizeConfig(**mtq.INT8_SMOOTHQUANT_CFG)
    assert estimate_quant_compression(int8_smoothquant_cfg) == 0.5

    fp8_default_cfg = mtq.config.QuantizeConfig(**mtq.FP8_DEFAULT_CFG)
    assert estimate_quant_compression(fp8_default_cfg) == 0.5

    fp8_per_channel_per_token_cfg = mtq.config.QuantizeConfig(**mtq.FP8_PER_CHANNEL_PER_TOKEN_CFG)
    assert estimate_quant_compression(fp8_per_channel_per_token_cfg) == 0.5

    fp8_2d_blockwise_weight_only_cfg = mtq.config.QuantizeConfig(
        **mtq.FP8_2D_BLOCKWISE_WEIGHT_ONLY_CFG
    )
    assert estimate_quant_compression(fp8_2d_blockwise_weight_only_cfg) == 0.5

    int4_blockwise_weight_only_cfg = mtq.config.QuantizeConfig(**mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    assert estimate_quant_compression(int4_blockwise_weight_only_cfg) == 0.25

    int4_awq_cfg = mtq.config.QuantizeConfig(**mtq.INT4_AWQ_CFG)
    assert estimate_quant_compression(int4_awq_cfg) == 0.25

    w4a8_awq_beta_cfg = mtq.config.QuantizeConfig(**mtq.W4A8_AWQ_BETA_CFG)
    assert estimate_quant_compression(w4a8_awq_beta_cfg) == 0.25

    mxfp8_default_cfg = mtq.config.QuantizeConfig(**mtq.MXFP8_DEFAULT_CFG)
    assert estimate_quant_compression(mxfp8_default_cfg) == 0.5

    mxfp6_default_cfg = mtq.config.QuantizeConfig(**mtq.MXFP6_DEFAULT_CFG)
    assert estimate_quant_compression(mxfp6_default_cfg) == 0.375

    mxfp4_default_cfg = mtq.config.QuantizeConfig(**mtq.MXFP4_DEFAULT_CFG)
    assert estimate_quant_compression(mxfp4_default_cfg) == 0.25

    mxint8_default_cfg = mtq.config.QuantizeConfig(**mtq.MXINT8_DEFAULT_CFG)
    assert estimate_quant_compression(mxint8_default_cfg) == 0.5

    fp8_kv_cfg = mtq.config.QuantizeConfig(**mtq.FP8_KV_CFG)
    assert estimate_quant_compression(fp8_kv_cfg) == 0.5

    fp8_affine_kv_cfg = mtq.config.QuantizeConfig(**mtq.FP8_AFFINE_KV_CFG)
    assert estimate_quant_compression(fp8_affine_kv_cfg) == 0.5


def test_estimate_quant_compression_effective_bits_override():
    """Recipe-level ``QuantizeConfig.effective_bits`` overrides the per-entry library default."""
    # NVFP4 weight carries effective_bits=4.5 from configs/numerics/nvfp4 (per-entry default).
    nvfp4_cfg = mtq.config.QuantizeConfig(**mtq.NVFP4_DEFAULT_CFG)
    assert nvfp4_cfg.effective_bits is None  # no recipe-level override
    assert estimate_quant_compression(nvfp4_cfg) == 4.5 / 16.0  # per-entry library default

    # A recipe-level QuantizeConfig.effective_bits override wins over the per-entry default.
    nvfp4_cfg_overridden = mtq.config.QuantizeConfig(**mtq.NVFP4_DEFAULT_CFG, effective_bits=8.0)
    assert estimate_quant_compression(nvfp4_cfg_overridden) == 8.0 / 16.0

    # Override can also represent a higher cost (e.g., conservative for a sensitive recipe).
    nvfp4_cfg_high = mtq.config.QuantizeConfig(**mtq.NVFP4_DEFAULT_CFG, effective_bits=16.0)
    assert estimate_quant_compression(nvfp4_cfg_high) == 1.0

    # Out-of-range values are rejected by the Pydantic validator.
    with pytest.raises(ValueError, match="effective_bits must be in"):
        mtq.config.QuantizeConfig(**mtq.NVFP4_DEFAULT_CFG, effective_bits=0.0)
    with pytest.raises(ValueError, match="effective_bits must be in"):
        mtq.config.QuantizeConfig(**mtq.NVFP4_DEFAULT_CFG, effective_bits=17.0)


def test_estimate_quant_compression_per_entry_effective_bits():
    """Per-entry ``effective_bits`` overrides the heuristic; recipe-level wins over it; min across entries."""
    # num_bits=(2,1) -> heuristic 0.25, but per-entry library default is 4.5.
    cfg = mtq.config.QuantizeConfig(
        quant_cfg=[
            {
                "quantizer_name": "*weight_quantizer",
                "cfg": {"num_bits": (2, 1), "effective_bits": 4.5},
            },
        ],
        algorithm="max",
    )
    assert cfg.effective_bits is None
    assert estimate_quant_compression(cfg) == 4.5 / 16.0

    # Recipe-level override (layer 1) wins over the per-entry value (layer 2).
    cfg_recipe_override = mtq.config.QuantizeConfig(
        quant_cfg=[
            {
                "quantizer_name": "*weight_quantizer",
                "cfg": {"num_bits": (2, 1), "effective_bits": 4.5},
            },
        ],
        algorithm="max",
        effective_bits=8.0,
    )
    assert estimate_quant_compression(cfg_recipe_override) == 8.0 / 16.0

    # min across entries: weight 4.5/16 = 0.28125 vs heuristic fp8 input 0.5 -> 0.28125.
    cfg_mixed = mtq.config.QuantizeConfig(
        quant_cfg=[
            {
                "quantizer_name": "*weight_quantizer",
                "cfg": {"num_bits": (2, 1), "effective_bits": 4.5},
            },
            {"quantizer_name": "*input_quantizer", "cfg": {"num_bits": (4, 3)}},
        ],
        algorithm="max",
    )
    assert estimate_quant_compression(cfg_mixed) == 4.5 / 16.0

    # Per-entry out-of-range is rejected by the QuantizerAttributeConfig validator.
    with pytest.raises(ValueError, match="effective_bits must be in"):
        mtq.config.QuantizeConfig(
            quant_cfg=[
                {
                    "quantizer_name": "*weight_quantizer",
                    "cfg": {"num_bits": (2, 1), "effective_bits": 20.0},
                },
            ],
            algorithm="max",
        )


@pytest.mark.parametrize("method", ["gradient", "kl_div", "aumann_shapley"])
def test_auto_quantize_checkpoint_resume(method, tmp_path, capsys):
    """Test that checkpoint can be used to resume an interrupted search."""
    model = SimpleLinear()
    checkpoint_path = str(tmp_path / "autoquant_resume_checkpoint.pth")

    # First run: save checkpoint
    model_1, state_dict_1 = mtq.auto_quantize(
        model,
        constraints={"effective_bits": 6.0},
        quantization_formats=[mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG],
        data_loader=[model.get_input() for _ in range(2)],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        num_calib_steps=2,
        num_score_steps=2,
        verbose=True,
        method=method,
        checkpoint=checkpoint_path,
    )

    # Clear captured output from first run
    capsys.readouterr()

    # Second run: resume with same constraint should produce same results
    model_2 = SimpleLinear()
    model_2, state_dict_2 = mtq.auto_quantize(
        model_2,
        constraints={"effective_bits": 6.0},  # Same constraint
        quantization_formats=[mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG],
        data_loader=[model_2.get_input() for _ in range(2)],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        num_calib_steps=2,
        num_score_steps=2,
        verbose=True,
        method=method,
        checkpoint=checkpoint_path,
    )

    # Verify the restore message was printed on second run
    captured = capsys.readouterr()
    assert "Restored from checkpoint, skipping scoring" in captured.out, (
        "Expected restore message when resuming from checkpoint"
    )

    # Verify method is correctly persisted in checkpoint and state dicts
    saved = safe_load(checkpoint_path)
    assert saved["method"] == method
    assert state_dict_1["method"] == method
    assert state_dict_2["method"] == method

    # Results should be identical when using same constraint
    assert state_dict_1["candidate_stats"] == state_dict_2["candidate_stats"]
    assert state_dict_1["best"]["recipe"] == state_dict_2["best"]["recipe"]
    assert (
        pytest.approx(state_dict_1["best"]["constraints"]["effective_bits"])
        == state_dict_2["best"]["constraints"]["effective_bits"]
    )

    # Verify calibration was also restored from checkpoint
    assert "Restored calibration for" in captured.out

    # Verify quantizer_states is saved in checkpoint
    assert "quantizer_states" in saved
    assert len(saved["quantizer_states"]) > 0
    for recipe_state in saved["quantizer_states"].values():
        assert "metadata" in recipe_state
        assert "state_dict" in recipe_state

    # Verify resumed model produces identical quantizer_states
    assert state_dict_1["quantizer_states"].keys() == state_dict_2["quantizer_states"].keys()
    for recipe in state_dict_1["quantizer_states"]:
        s1 = state_dict_1["quantizer_states"][recipe]
        s2 = state_dict_2["quantizer_states"][recipe]
        # Verify metadata (quantizer properties + tensor shape/dtype info) match per quantizer
        assert s1["metadata"].keys() == s2["metadata"].keys()
        for qname in s1["metadata"]:
            assert s1["metadata"][qname] == s2["metadata"][qname], (
                f"Metadata mismatch for {qname} in {recipe}"
            )
        # Verify actual tensor values match per quantizer
        assert s1["state_dict"].keys() == s2["state_dict"].keys()
        for qname in s1["state_dict"]:
            for buf_name in s1["state_dict"][qname]:
                torch.testing.assert_close(
                    s1["state_dict"][qname][buf_name], s2["state_dict"][qname][buf_name]
                )

    # Scores of another method or scoring options are refused before the model is converted, so
    # the same model can retry with a new checkpoint.
    other = {
        "gradient": {"method": "kl_div", "context_quant_level": "lowest"},
        "kl_div": {"method": "kl_div", "context_quant_level": "lowest"},
        "aumann_shapley": {"method": "aumann_shapley", "num_path_nodes": 1},
    }[method]
    model_3 = SimpleLinear()

    def search(checkpoint):
        return mtq.auto_quantize(
            model_3,
            constraints={"effective_bits": 6.0},
            quantization_formats=[mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG],
            data_loader=[model_3.get_input() for _ in range(2)],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=2,
            num_score_steps=2,
            method=other,
            checkpoint=checkpoint,
        )

    refusal = "method 'gradient'" if method == "gradient" else "scoring"
    with pytest.raises(ValueError, match=refusal):
        search(checkpoint_path)
    assert not mto.ModeloptStateManager.is_converted(model_3)
    search(str(tmp_path / "other_options.pth"))


def _tensor_parallel_kl_job(rank, size):
    torch.manual_seed(0)
    tokens, vocab = 64, 32 * size
    unquant = torch.randn(tokens, vocab).bfloat16()
    context = (unquant.float() + 3 * torch.randn(tokens, vocab)).bfloat16()
    nudged = context.clone()
    nudged[:, :: vocab // size] += 0.125  # one column in each rank's shard
    shard = slice(rank * vocab // size, (rank + 1) * vocab // size)

    def reference(quant):
        log_p = torch.log_softmax(unquant.double(), -1)[:, shard]
        log_q = torch.log_softmax(quant.double(), -1)[:, shard]
        return (log_p.exp() * (log_p - log_q)).sum()

    lm_head = SimpleNamespace(parallel_state=ParallelState(tensor_parallel_group=None))
    # The compiled function's math, without compiling it on CPU.
    with torch.compiler.set_stance("force_eager"):
        log_prob_unquant = _get_log_prob(unquant[:, shard], lm_head)
        # Summed over batches, as the searcher sums each candidate's scores.
        context_score, nudged_score = (
            sum(_get_kl_div_loss(log_prob_unquant, quant[:, shard], lm_head) for _ in range(8))
            for quant in (context, nudged)
        )
    expected = 8 * (reference(nudged) - reference(context))
    assert reference(nudged).bfloat16() == reference(context).bfloat16()  # bf16 cannot tell them
    torch.testing.assert_close(nudged_score - context_score, expected.float(), rtol=0.05, atol=0)


def test_tensor_parallel_kl_keeps_small_differences_over_a_large_shared_kl(cpu_dist_workers):
    """A KL context adds one large base to every candidate's score. The vocab-sharded log-probs
    of a tensor-parallel LM head stay fp32 so the scores keep the candidates' small differences
    through each batch's KL and the sum over batches; a bf16 KL rounds them away."""
    cpu_dist_workers.run(_tensor_parallel_kl_job)


def test_auto_quantize_resume_recomputes_costs_saved_by_an_older_cost_model(tmp_path):
    """A checkpoint saved before weight sizes were recorded, whose costs and budget denominator an
    older cost model computed (e.g. one that left out half of each non-gated expert), warns when
    re-solved without the model and merges as before. Resumed on the model, even from a single
    extensionless file with renamed formats, it solves with the current costs and denominator and
    its saved scores, and is left unchanged."""
    checkpoint_path = str(tmp_path / "autoquant_stale_costs.pth")
    budget = {"effective_bits": 6.0}
    # Custom configs (presets would keep their preset names), so the names below take effect.
    formats = []
    for preset in (mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG):
        cfg = copy.deepcopy(preset)
        cfg["quant_cfg"].append({"quantizer_name": "unused_quantizer", "enable": False})
        formats.append(cfg)
    old, new = QuantRecipe(formats[0], name="int4_old"), QuantRecipe(formats[0], name="int4_new")
    assert str(old) != str(new) and old.checkpoint_signature == new.checkpoint_signature

    def run(checkpoint, names):
        model = TransformerBlock()
        return mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0},
            quantization_formats=list(zip(formats, names)),
            data_loader=[model.get_input()],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=checkpoint,
        )[1]

    fresh = run(checkpoint_path, ["int4_old", "int8_old"])
    with warnings.catch_warnings():
        # A current checkpoint re-solves without a warning of its own; other libraries' deprecation
        # warnings (e.g. PuLP's solver) are not this test's concern.
        warnings.simplefilter("error", UserWarning)
        mtq.get_auto_quantize_config(fresh, budget, algorithm="max")
    stale = safe_load(checkpoint_path)
    for stats in stale["candidate_stats"].values():
        stats["costs"] = [cost / 2 for cost in stats["costs"]]
        stats["uncompressed_cost"] /= 2
        del stats["weight_size"]
    stale["cost_denominator"] = fresh["cost_denominator"] / 2
    # Saved as a single file without an extension, which a single process resumes from as is.
    checkpoint_path = str(tmp_path / "search")
    safe_save(stale, checkpoint_path)

    with pytest.warns(UserWarning, match="before weight sizes were recorded"):
        mtq.get_auto_quantize_config(stale, budget, algorithm="max")
    merged = model_quant.merge_auto_quantize_shards([{**stale, "format_shard": (0, 1)}])
    with pytest.warns(UserWarning, match="before weight sizes were recorded"):
        mtq.get_auto_quantize_config(merged, budget, algorithm="max")

    # Renaming the formats keeps their identity, so the resume matches them to their saved scores.
    resumed = run(checkpoint_path, ["int4_new", "int8_new"])
    for name, stats in resumed["candidate_stats"].items():
        assert stats["costs"] == fresh["candidate_stats"][name]["costs"]
        assert stats["weight_size"] == fresh["candidate_stats"][name]["weight_size"]
        assert stats["raw_scores"] == stale["candidate_stats"][name]["raw_scores"]
    assert resumed["cost_denominator"] == pytest.approx(fresh["cost_denominator"])
    assert resumed["best"]["recipe"] == fresh["best"]["recipe"]
    # The checkpoint is left as saved, e.g. on a read-only mount; offline it still warns.
    assert os.path.isfile(checkpoint_path)
    saved = safe_load(checkpoint_path)
    assert all("weight_size" not in stats for stats in saved["candidate_stats"].values())
    assert saved["cost_denominator"] == pytest.approx(stale["cost_denominator"])
    with pytest.warns(UserWarning, match="before weight sizes were recorded"):
        mtq.get_auto_quantize_config(saved, budget, algorithm="max")


class _ReorderedAttentionLayer(_AttentionLayer):
    """The same layer with k_proj registered before q_proj, as a model rebuilt another way may."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.k_proj = torch.nn.Linear(32, 32)
        self.q_proj = torch.nn.Linear(32, 32)
        self.v_proj = torch.nn.Linear(32, 32)
        self.o_proj = torch.nn.Linear(32, 32)


def test_auto_quantize_resume_reprices_a_grouped_layer_saved_under_another_member(
    tmp_path, monkeypatch
):
    """A Q/K/V group is saved under its first registered member. Resumed on a model that registers
    another member first, the group is still repriced by its saved name, so stale costs saved for
    that group alone cannot change the solve."""
    checkpoint_path = str(tmp_path / "autoquant_qkv.pth")
    formats = [mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG]

    def run(model, checkpoint):
        torch.manual_seed(0)
        return mtq.auto_quantize(
            model,
            constraints={"effective_bits": 6.0},
            quantization_formats=formats,
            data_loader=[torch.ones(1, 4, 32)],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=checkpoint,
        )[1]

    torch.manual_seed(0)
    fresh = run(TransformerBlock(), checkpoint_path)
    qkv = "attn.q_proj.quant_recipe"
    assert qkv in fresh["candidate_stats"]

    stale = safe_load(checkpoint_path)
    stats = stale["candidate_stats"][qkv]
    stats["costs"] = [cost / 4 for cost in stats["costs"]]
    stats["uncompressed_cost"] /= 4
    del stats["weight_size"]
    stale["cost_denominator"] = None
    safe_save(stale, checkpoint_path)

    torch.manual_seed(0)
    reordered = TransformerBlock()
    reordered.attn = _ReorderedAttentionLayer()
    # Saved rows are repriced from the live prices, in the live order every rank shares: the
    # resume prices each live choice once and nothing in saved-row order (no rank-local collectives).
    priced = []
    get_cost = QuantRecipeHparam.get_cost

    def counting_get_cost(self, recipe, *args, **kwargs):
        priced.append(recipe)
        return get_cost(self, recipe, *args, **kwargs)

    monkeypatch.setattr(QuantRecipeHparam, "get_cost", counting_get_cost)
    resumed = run(reordered, checkpoint_path)
    monkeypatch.undo()
    live_choices = sum(len(stats["formats"]) + 1 for stats in fresh["candidate_stats"].values())
    assert len(priced) <= live_choices + len(fresh["candidate_stats"])
    assert resumed["candidate_stats"][qkv]["costs"] == fresh["candidate_stats"][qkv]["costs"]
    assert resumed["cost_denominator"] == pytest.approx(fresh["cost_denominator"])
    assert resumed["best"]["recipe"] == fresh["best"]["recipe"]
    # The stale costs alone would solve differently, so the repricing decides the recipe.
    budget = {"effective_bits": 6.0}
    with pytest.warns(UserWarning, match="before weight sizes were recorded"):
        stale_config = mtq.get_auto_quantize_config(stale, budget, algorithm="max")
    assert stale_config != mtq.get_auto_quantize_config(fresh, budget, algorithm="max")


def _resume_with_a_shorter_saved_ladder_job(rank, world_size, tmp_path):
    def run(checkpoint):
        torch.manual_seed(0)
        return mtq.auto_quantize(
            TransformerBlock(),
            constraints={"effective_bits": 6.0},
            quantization_formats=[mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG],
            data_loader=[torch.ones(1, 4, 32)],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=checkpoint,
        )[1]

    # In a distributed run each rank saves and restores its own file, autoquant<rank>.pth.
    checkpoint = str(tmp_path / "autoquant.pth")
    fresh = run(checkpoint)
    if rank == 1:
        # Drop a format this rank's search did not select from one saved row: its saved ladder is
        # now shorter than rank 0's for that group.
        rank_file = str(tmp_path / "autoquant1.pth")
        saved = safe_load(rank_file)
        name, index = next(
            (name, i)
            for name, stats in saved["candidate_stats"].items()
            for i, fmt in enumerate(stats["formats"])
            if fmt != fresh["best"]["recipe"][name] and fmt.compression < 1
        )
        stats = saved["candidate_stats"][name]
        length = len(stats["formats"])
        for value in stats.values():
            if isinstance(value, list) and len(value) == length:
                del value[index]
        safe_save(saved, rank_file)

    # The files no longer hold one search's state: every rank refuses them, in the collective that
    # restores them.
    with pytest.raises(ValueError, match="same progress"):
        run(checkpoint)


def test_auto_quantize_resume_with_a_shorter_saved_ladder_on_one_rank(cpu_dist_workers, tmp_path):
    """Ranks resuming from checkpoints whose saved ladders differ refuse them together: the files
    do not hold one search's state."""
    cpu_dist_workers.run(_resume_with_a_shorter_saved_ladder_job, tmp_path=tmp_path)


def test_auto_quantize_checkpoint_rejects_changed_fixed_ptq_baseline(tmp_path):
    checkpoint_path = str(tmp_path / "autoquant_fixed_baseline_checkpoint.pth")

    def run(fixed_config):
        model = TransformerBlock()
        return mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0},
            fixed_quantization_config=fixed_config,
            module_search_spaces=[
                {
                    "module_name_patterns": ["*mlp*"],
                    "quantization_formats": [
                        mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
                        mtq.INT8_DEFAULT_CFG,
                    ],
                }
            ],
            data_loader=[model.get_input()],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=checkpoint_path,
        )

    run(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    with pytest.raises(ValueError, match="fixed_quantization_config does not match"):
        run(mtq.FP8_DEFAULT_CFG)


def test_auto_quantize_calibration_only_checkpoint_validates_module_search_spaces(
    tmp_path, monkeypatch
):
    checkpoint_path = str(tmp_path / "autoquant_calibration_only_checkpoint.pth")
    original_estimate_scores = AutoQuantizeGradientSearcher.estimate_sensitivity_scores

    def interrupt_after_calibration(self):
        raise RuntimeError("interrupt after calibration")

    monkeypatch.setattr(
        AutoQuantizeGradientSearcher,
        "estimate_sensitivity_scores",
        interrupt_after_calibration,
    )
    model = TransformerBlock()
    with pytest.raises(RuntimeError, match="interrupt after calibration"):
        mtq.auto_quantize(
            model,
            constraints={"effective_bits": 6.0},
            quantization_formats=[
                mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
                mtq.INT8_DEFAULT_CFG,
            ],
            module_search_spaces=[
                {
                    "module_name_patterns": ["*mlp*"],
                    "quantization_formats": [mtq.FP8_DEFAULT_CFG],
                    "allow_no_quant": False,
                }
            ],
            data_loader=[model.get_input()],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=checkpoint_path,
        )

    saved = safe_load(checkpoint_path)
    assert saved["quantizer_states"]
    assert not saved["candidate_stats"]

    monkeypatch.setattr(
        AutoQuantizeGradientSearcher,
        "estimate_sensitivity_scores",
        original_estimate_scores,
    )
    resumed_model = TransformerBlock()
    with pytest.raises(ValueError, match="module_search_spaces do not match"):
        mtq.auto_quantize(
            resumed_model,
            constraints={"effective_bits": 6.0},
            quantization_formats=[
                mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
                mtq.INT8_DEFAULT_CFG,
            ],
            module_search_spaces=[
                {
                    "module_name_patterns": ["*mlp*"],
                    "quantization_formats": [mtq.INT8_DEFAULT_CFG],
                    "allow_no_quant": False,
                }
            ],
            data_loader=[resumed_model.get_input()],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=checkpoint_path,
        )


@pytest.mark.parametrize(
    ("initial_disabled", "initial_excluded", "resumed_disabled", "resumed_excluded"),
    [
        (["*mlp*"], None, ["*o_proj*"], None),
        (None, ["*mlp*"], None, ["*o_proj*"]),
    ],
    ids=["disabled-layers", "cost-exclusions"],
)
def test_auto_quantize_calibration_checkpoint_validates_resolved_search_setup(
    tmp_path,
    monkeypatch,
    initial_disabled,
    initial_excluded,
    resumed_disabled,
    resumed_excluded,
):
    checkpoint_path = str(tmp_path / "autoquant_calibration_only_checkpoint.pth")
    original_estimate_scores = AutoQuantizeGradientSearcher.estimate_sensitivity_scores

    def interrupt_after_calibration(self):
        raise RuntimeError("interrupt after calibration")

    def constraints(excluded_patterns):
        result = {"effective_bits": 8.0}
        if excluded_patterns is not None:
            result["cost"] = {EXCLUDED_MODULE_NAME_PATTERNS_KEY: excluded_patterns}
        return result

    monkeypatch.setattr(
        AutoQuantizeGradientSearcher,
        "estimate_sensitivity_scores",
        interrupt_after_calibration,
    )
    model = TransformerBlock()
    with pytest.raises(RuntimeError, match="interrupt after calibration"):
        mtq.auto_quantize(
            model,
            constraints=constraints(initial_excluded),
            quantization_formats=[
                mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
                mtq.INT8_DEFAULT_CFG,
            ],
            disabled_layers=initial_disabled,
            data_loader=[model.get_input()],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=checkpoint_path,
        )

    saved = safe_load(checkpoint_path)
    assert saved["quantizer_states"]
    assert saved["resolved_search_setup_signature"]
    assert not saved["candidate_stats"]

    monkeypatch.setattr(
        AutoQuantizeGradientSearcher,
        "estimate_sensitivity_scores",
        original_estimate_scores,
    )
    resumed_model = TransformerBlock()
    with pytest.raises(ValueError, match="resolved search setup does not match"):
        mtq.auto_quantize(
            resumed_model,
            constraints=constraints(resumed_excluded),
            quantization_formats=[
                mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
                mtq.INT8_DEFAULT_CFG,
            ],
            disabled_layers=resumed_disabled,
            data_loader=[resumed_model.get_input()],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=checkpoint_path,
        )


def test_auto_quantize_calibration_only_checkpoint_validates_global_formats_and_legacy(
    tmp_path, monkeypatch
):
    checkpoint_path = str(tmp_path / "autoquant_calibration_only_checkpoint.pth")
    legacy_checkpoint_path = str(tmp_path / "autoquant_legacy_calibration_only_checkpoint.pth")
    original_estimate_scores = AutoQuantizeGradientSearcher.estimate_sensitivity_scores

    def interrupt_after_calibration(self):
        raise RuntimeError("interrupt after calibration")

    monkeypatch.setattr(
        AutoQuantizeGradientSearcher,
        "estimate_sensitivity_scores",
        interrupt_after_calibration,
    )
    model = TransformerBlock()
    with pytest.raises(RuntimeError, match="interrupt after calibration"):
        mtq.auto_quantize(
            model,
            constraints={"effective_bits": 6.0},
            quantization_formats=[
                mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
                mtq.INT8_DEFAULT_CFG,
            ],
            data_loader=[model.get_input()],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=checkpoint_path,
        )

    saved = safe_load(checkpoint_path)
    assert saved["quantizer_states"]
    assert saved["quantization_formats_signature"]
    legacy_saved = dict(saved)
    legacy_saved.pop("quantization_formats_signature")
    safe_save(legacy_saved, legacy_checkpoint_path)

    monkeypatch.setattr(
        AutoQuantizeGradientSearcher,
        "estimate_sensitivity_scores",
        original_estimate_scores,
    )
    mismatched_model = TransformerBlock()
    with pytest.raises(ValueError, match="quantization_formats do not match"):
        mtq.auto_quantize(
            mismatched_model,
            constraints={"effective_bits": 6.0},
            quantization_formats=[mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.FP8_DEFAULT_CFG],
            data_loader=[mismatched_model.get_input()],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=checkpoint_path,
        )

    legacy_model = TransformerBlock()
    with pytest.raises(ValueError, match="does not record its quantization_formats signature"):
        mtq.auto_quantize(
            legacy_model,
            constraints={"effective_bits": 6.0},
            quantization_formats=[
                mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
                mtq.INT8_DEFAULT_CFG,
            ],
            data_loader=[legacy_model.get_input()],
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.sum(),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=legacy_checkpoint_path,
        )


@pytest.mark.parametrize("method", ["gradient", "kl_div"])
def test_get_auto_quantize_config(method):
    model = TransformerBlock()

    _, search_state = mtq.auto_quantize(
        model,
        constraints={"effective_bits": 6.0},
        quantization_formats=[mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, mtq.INT8_DEFAULT_CFG],
        data_loader=[model.get_input() for _ in range(4)],
        forward_step=lambda model, batch: model(batch),
        loss_func=lambda output, data: output.sum(),
        num_calib_steps=2,
        num_score_steps=2,
        method=method,
    )

    # Verify search_state has method and module_names
    assert search_state["method"] == method
    for stats in search_state["candidate_stats"].values():
        assert "module_names" in stats
        assert len(stats["module_names"]) > 0

    # Use stored best recipe
    config = mtq.get_auto_quantize_config(search_state)
    assert "quant_cfg" in config
    assert isinstance(config["quant_cfg"], list)
    assert any(
        entry["quantizer_name"] == "*" and entry.get("enable") is False
        for entry in config["quant_cfg"]
    )
    assert config["algorithm"] == "max"
    assert mtq.get_auto_quantize_config(search_state, algorithm="gptq")["algorithm"] == "gptq"

    # Re-solve with different constraints
    config_resoled = mtq.get_auto_quantize_config(
        search_state, constraints={"effective_bits": 12.0}
    )
    assert "quant_cfg" in config_resoled

    # Apply config to a fresh model
    fresh_model = TransformerBlock()
    fresh_model = mtq.quantize(fresh_model, config, forward_loop=lambda m: m(model.get_input()))
    output = fresh_model(model.get_input())
    assert output is not None


def test_get_auto_quantize_config_keeps_selected_lm_head_enabled():
    recipe_config = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    recipe_config["quant_cfg"].append({"quantizer_name": "*lm_head*", "enable": False})
    recipe = QuantRecipe(recipe_config, name="explicit_lm_head_disable")
    search_state = {
        "best": {"recipe": {"lm_head.quant_recipe": recipe}},
        "candidate_stats": {"lm_head.quant_recipe": {"module_names": ["lm_head"]}},
        "disabled_layers": ["*visual*", "*mtp*"],
    }

    config = mtq.get_auto_quantize_config(search_state)
    quant_cfg = config["quant_cfg"]
    quantizer_names = [entry["quantizer_name"] for entry in quant_cfg]

    default_disable_idx = next(
        idx for idx, entry in enumerate(quant_cfg) if entry["quantizer_name"] == "*lm_head*"
    )
    weight_idx = next(
        idx
        for idx, entry in enumerate(quant_cfg)
        if entry["quantizer_name"] == "lm_head.weight_quantizer"
    )
    weight_entry = quant_cfg[weight_idx]

    assert "*visual*" in quantizer_names
    assert "*mtp*" in quantizer_names
    assert default_disable_idx < weight_idx
    assert weight_entry["enable"] is True
    assert weight_entry["cfg"]["num_bits"] == (4, 3)


@pytest.mark.parametrize("with_persisted_attrs", [True, False])
def test_get_auto_quantize_config_emits_fused_expert_quantizer_names(with_persisted_attrs):
    recipe = QuantRecipe(copy.deepcopy(mtq.FP8_DEFAULT_CFG), name="fp8")
    module_name = "layers.0.mlp.experts"
    candidate_stat = {"module_names": [module_name]}
    if with_persisted_attrs:
        candidate_stat["quantizer_attrs"] = {
            module_name: [
                "gate_up_proj_input_quantizer",
                "gate_up_proj_weight_quantizer",
                "down_proj_input_quantizer",
                "down_proj_weight_quantizer",
            ]
        }
    search_state = {
        "best": {"recipe": {f"{module_name}.quant_recipe": recipe}},
        "candidate_stats": {f"{module_name}.quant_recipe": candidate_stat},
        "disabled_layers": [],
    }

    config = mtq.get_auto_quantize_config(search_state)
    quantizer_names = {entry["quantizer_name"] for entry in config["quant_cfg"]}

    assert f"{module_name}.gate_up_proj_weight_quantizer" in quantizer_names
    assert f"{module_name}.down_proj_weight_quantizer" in quantizer_names
    assert f"{module_name}.weight_quantizer" not in quantizer_names


@pytest.mark.parametrize("method", ["gradient", "kl_div"])
def test_auto_quantize_stochastic_scoring_uses_nearest(method):
    """Candidate scoring is deterministic while selected training quantizers retain SR."""
    torch.manual_seed(42)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
    data = [torch.randn(2, 8)]
    scores = []
    for rounding, seed in [("nearest", 1), ("stochastic", 2), ("stochastic", 3)]:
        config = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
        for entry in config["quant_cfg"]:
            if entry.get("enable", True) and "cfg" in entry:
                entry["cfg"]["rounding"] = rounding
        torch.manual_seed(seed)
        quantized, history = mtq.auto_quantize(
            copy.deepcopy(model),
            constraints={"effective_bits": 8.0},
            quantization_formats=[(config, "test_int8")],
            data_loader=data,
            forward_step=lambda model, batch: model(batch),
            loss_func=lambda output, data: output.square().sum(),
            num_calib_steps=1,
            num_score_steps=1,
            method=method,
        )
        scores.append([stats["scores"] for stats in history["candidate_stats"].values()])
        enabled = [
            q for q in quantized.modules() if isinstance(q, TensorQuantizer) and q.is_enabled
        ]
        assert enabled
        assert all(q.rounding == rounding for q in enabled)
    assert scores[0] == scores[1] == scores[2]
