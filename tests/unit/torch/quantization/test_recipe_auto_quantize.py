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

"""Tests for ``modelopt.torch.quantization.recipe_auto_quantize``."""

import json
import warnings
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")
from _test_utils.torch.transformers_models import (
    get_tiny_llama,
    get_tiny_qwen3,
    get_tiny_qwen3_5_vl_offline,
)
from safetensors.torch import load_file
from transformers import WhisperConfig, WhisperForConditionalGeneration

import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.recipe_auto_quantize as autoquant
from modelopt.recipe import load_recipe
from modelopt.recipe.config import AutoQuantizeConfig, AutoQuantizeConstraints
from modelopt.recipe.presets import QUANT_CFG_CHOICES
from modelopt.torch.export import export_hf_checkpoint
from modelopt.torch.quantization import tensor_quant
from modelopt.torch.quantization.config import QuantizeConfig
from modelopt.torch.utils.dataset_utils import get_max_batch_size
from modelopt.torch.utils.distributed import DistributionPlan, set_distribution_plan


def _validated_autoquant_config(**updates):
    config = load_recipe("general/auto_quantize/nvfp4_fp8_at_5p4bits").auto_quantize
    values = {name: getattr(config, name) for name in type(config).model_fields}
    return AutoQuantizeConfig.model_validate({**values, **updates})


@pytest.mark.parametrize(
    ("recipe_name", "has_kl", "has_gradient"),
    [
        ("nvfp4_fp8_at_5p4bits", False, True),
        ("nvfp4_fp8_kl_div_at_5p4bits", True, False),
        ("kv_fp8_nvfp4_cast_kl_div_at_5p4bits", True, False),
        ("nvfp4_fp8_gradient_then_kv_fp8_nvfp4_cast_kl_div_at_5p4bits", True, True),
    ],
)
def test_autoquant_memory_probe_and_oom_retry(monkeypatch, recipe_name, has_kl, has_gradient):
    model = get_tiny_llama()
    model.config.use_cache = True
    recipe = load_recipe("general/auto_quantize/" + recipe_name)
    probe = autoquant.get_autoquant_memory_probe(recipe)
    assert (probe is not None) == has_kl
    forwards, kl_tokens, logit_pointers = [], [], []

    def record_forward(module, inputs):
        assert not module.config.use_cache
        forwards.append((inputs[0].shape[0], torch.is_grad_enabled()))

    model.register_forward_pre_hook(record_forward)
    model.register_forward_hook(
        lambda _m, _i, output: logit_pointers.append(output.logits.data_ptr())
    )
    real_kl = autoquant._forward_kl

    def limited_kl(logits, log_prob_ref):
        score = real_kl(logits, log_prob_ref)
        assert not logits.requires_grad and not log_prob_ref.requires_grad
        assert log_prob_ref.dtype == torch.float32
        tokens = logits.numel() // logits.shape[-1]
        kl_tokens.append(tokens)
        assert (logits.data_ptr() == logit_pointers[-1]) == (
            recipe.auto_quantize.constraints.cost_model == "weight"
            and recipe.kv_auto_quantize is None
        )
        # Simulate a GPU limit reached only by scoring, not by the model forward.
        if tokens > 4 * 8:
            raise torch.cuda.OutOfMemoryError
        return score

    monkeypatch.setattr(autoquant, "_forward_kl", limited_kl)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=1000)
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    free_memory = iter((1000, 900))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (next(free_memory), 1000))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: 0)

    result = get_max_batch_size(
        model,
        sample_input_single_batch=torch.ones((1, 8), dtype=torch.long),
        enable_grad=has_gradient,
        forward_step=probe,
    )
    assert model.config.use_cache
    if has_kl:
        assert result == 2
        assert kl_tokens == [8, 8, 80, 40, 16, 16]
        assert [batch for batch, grad in forwards if grad] == (
            [1, 10, 5, 2] if has_gradient else []
        )
    else:
        assert result == 8
        assert forwards == [(1, True), (10, True)]
        assert not kl_tokens


def test_kl_memory_probe_preserves_whisper_generation():
    model = WhisperForConditionalGeneration(
        WhisperConfig(
            vocab_size=32,
            num_mel_bins=8,
            d_model=16,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=32,
            decoder_ffn_dim=32,
            max_source_positions=4,
            max_target_positions=16,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            decoder_start_token_id=1,
            suppress_tokens=[],
            begin_suppress_tokens=[],
        )
    ).eval()
    model.generation_config.max_new_tokens = 2
    outputs = []
    model.register_forward_hook(lambda _m, _i, output: outputs.append(output.logits))
    recipe = load_recipe("general/auto_quantize/nvfp4_fp8_kl_div_at_5p4bits")
    with torch.no_grad():
        autoquant.get_autoquant_memory_probe(recipe)(model, torch.ones((1, 8, 8)))
    assert outputs and all(torch.isfinite(logits).all() for logits in outputs)


def test_autoquant_recipe_builds_mtq_inputs():
    """The recipe path maps an AutoQuantizeConfig to the expected mtq.auto_quantize inputs."""
    aq = load_recipe("general/auto_quantize/nvfp4_fp8_at_5p4bits").auto_quantize
    inputs = autoquant._mtq_inputs_from_auto_quantize_config(aq, "none")

    # The shared base cost-excluded unit is spliced into every general AutoQuantize recipe, so it
    # reaches mtq under constraints.cost (VL vision tower / MTP out of the bit-budget denominator).
    assert inputs["constraints"] == {
        "effective_bits": 5.4,
        "cost_model": "weight",
        "cost": {"excluded_module_name_patterns": ["*visual*", "*mtp*", "*vision_tower*"]},
    }
    assert inputs["kv_cache_quant_cfg"] is None
    assert inputs["method"] == "gradient"
    assert "method_options" not in inputs
    assert inputs["score_size"] == 128
    assert inputs["fixed_quantization_config"] is None
    assert inputs["module_search_spaces"] == []
    # disabled_layers come straight from the recipe (no model introspection).
    assert inputs["disabled_layers"] == aq.disabled_layers
    assert "*output_layer*" in inputs["disabled_layers"]
    # Candidates resolve to the exact preset dicts mtq expects (preset identity preserved).
    assert inputs["quantization_formats"][0] == QUANT_CFG_CHOICES["nvfp4"]
    assert inputs["quantization_formats"][1] == QUANT_CFG_CHOICES["fp8"]


def test_kv_autoquant_recipe_builds_kv_search_inputs():
    aq = load_recipe("general/auto_quantize/kv_fp8_nvfp4_cast_kl_div_at_5p4bits").auto_quantize
    inputs = autoquant._mtq_inputs_from_auto_quantize_config(aq, "fp8_cast")

    assert inputs["search_domain"] == "kv_cache"
    assert inputs["constraints"] == {"effective_bits": 5.4, "cost_model": "kv_cache"}
    assert inputs["method"] == "kl_div"
    assert [config["effective_bits"] for config in inputs["quantization_formats"]] == [8.0, 4.5]
    assert aq.cost_excluded_layers == []
    assert "*mtp*" in inputs["disabled_layers"]
    assert "kv_cache_quant_cfg" not in inputs


def test_followup_kv_autoquant_suppresses_uniform_kv_fallback():
    aq = load_recipe("general/auto_quantize/nvfp4_fp8_at_5p4bits").auto_quantize

    inputs = autoquant._mtq_inputs_from_auto_quantize_config(aq, "fp8_cast", allow_uniform_kv=False)

    assert inputs["kv_cache_quant_cfg"] is None


def test_fixed_ptq_kv_precheck_does_not_widen_scoped_gemm_rule():
    fixed = QuantizeConfig(
        quant_cfg=[
            {
                "quantizer_name": "model.layers.*.mlp.*",
                "cfg": {"num_bits": (4, 3), "constant_amax": 1.0},
            }
        ],
        algorithm="max",
    )

    assert not autoquant.quantize_config_explicitly_enables_kv(fixed.model_dump())


@pytest.mark.parametrize(
    "kv_pattern",
    [
        "model.layers.*.self_attn.*[kv]_bmm_quantizer",
        "*self_attn*k_bmm_quantizer",
        "*.language_model.*.attention.*_bmm_quantizer",
        "*k_bmm*",
        "*self_attn.*",
        "*[kv]_bmm*",
    ],
)
def test_fixed_ptq_kv_precheck_detects_scoped_kv_rules(kv_pattern):
    fixed = QuantizeConfig(
        quant_cfg=[
            {"quantizer_name": "*", "enable": False},
            {
                "quantizer_name": kv_pattern,
                "cfg": {"num_bits": (4, 3), "constant_amax": 1.0},
            },
            {
                "parent_class": "nn.Embedding",
                "quantizer_name": "*",
                "enable": False,
            },
        ],
        algorithm="max",
    )

    assert autoquant.quantize_config_explicitly_enables_kv(fixed.model_dump())


def test_fixed_ptq_kv_precheck_detects_parent_scoped_kv_rule():
    fixed = QuantizeConfig(
        quant_cfg=[
            {"quantizer_name": "*", "enable": False},
            {
                "parent_class": "LlamaAttention",
                "quantizer_name": "*_bmm_quantizer",
                "cfg": {"num_bits": (4, 3), "constant_amax": 1.0},
            },
        ],
        algorithm="max",
    )

    assert autoquant.quantize_config_explicitly_enables_kv(fixed.model_dump())


def test_kv_autoquant_kl_excludes_padding_positions():
    logits = torch.arange(2 * 4 * 3).reshape(2, 4, 3)
    attention_mask = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0]])

    selected = autoquant._select_unpadded_logits(logits, {"attention_mask": attention_mask})

    assert torch.equal(selected, logits[attention_mask.bool()])


def test_kv_autoquant_kl_rejects_misaligned_attention_mask():

    with pytest.raises(ValueError, match="matching token dimensions"):
        autoquant._select_unpadded_logits(
            torch.zeros(2, 4, 3), {"attention_mask": torch.ones(2, 3)}
        )


@pytest.mark.parametrize(
    ("search_domain", "expected_shape"),
    [("weight", (2, 4, 3)), ("kv_cache", (4, 3))],
)
def test_kl_padding_exclusion_is_scoped_to_kv_autoquant(monkeypatch, search_domain, expected_shape):
    inputs = {
        "search_domain": search_domain,
        "constraints": {"effective_bits": 8.0},
        "quantization_formats": [],
        "fixed_quantization_config": None,
        "module_search_spaces": [],
        "disabled_layers": [],
        "kv_cache_quant_cfg": None,
        "method": "kl_div",
        "score_size": 1,
    }
    monkeypatch.setattr(
        autoquant, "_mtq_inputs_from_auto_quantize_config", lambda *_args, **_kwargs: inputs
    )
    logits = torch.arange(2 * 4 * 3).reshape(2, 4, 3).float()
    batch = {
        "input_ids": torch.ones(2, 4, dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0]]),
    }

    class Model(torch.nn.Module):
        def forward(self, **_kwargs):
            return SimpleNamespace(logits=logits, loss=torch.tensor(0.0))

    observed = {}

    def fake_auto_quantize(search_model, **kwargs):
        observed["shape"] = tuple(kwargs["forward_step"](search_model, batch).shape)
        return search_model, {}

    monkeypatch.setattr(autoquant.mtq, "auto_quantize", fake_auto_quantize)
    model = Model()

    autoquant.auto_quantize_from_config(
        model, [batch], SimpleNamespace(), batch_size=1, kv_cache_qformat="none", full_model=model
    )

    assert observed["shape"] == expected_shape


@pytest.mark.parametrize("domain", ["weight", "kv_cache"])
@pytest.mark.parametrize(
    ("plan", "score_steps"),
    [(DistributionPlan(2, dense="fsdp"), 4), (DistributionPlan(2), 8)],
    ids=["fsdp2", "replicated"],
)
def test_autoquant_counts_score_size_over_the_ranks_only_under_fsdp2(
    monkeypatch, domain, plan, score_steps
):
    """Under FSDP2, which the search warns is experimental, score_size counts the samples of all
    ranks; a rank holding a replica scores score_size samples of its own."""
    model = torch.nn.Module()
    inputs = {
        "search_domain": domain,
        "constraints": {"effective_bits": 8.0},
        "quantization_formats": [],
        "fixed_quantization_config": None,
        "module_search_spaces": [],
        "disabled_layers": [],
        "kv_cache_quant_cfg": None,
        "method": "gradient" if domain == "weight" else "kl_div",
        "score_size": 8,
    }
    monkeypatch.setattr(
        autoquant, "_mtq_inputs_from_auto_quantize_config", lambda *_args, **_kwargs: inputs
    )
    observed = {}

    def search(search_model, **kwargs):
        observed.update(kwargs)
        return search_model, {}

    monkeypatch.setattr(autoquant.mtq, "auto_quantize", search)
    set_distribution_plan(model, plan)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        searched = autoquant.auto_quantize_from_config(
            model, [None] * 8, SimpleNamespace(), batch_size=1, kv_cache_qformat="none"
        )
    assert searched is model
    assert any("experimental" in str(w.message) for w in caught) == plan.is_fsdp_dense
    assert observed["num_calib_steps"] == 8
    assert observed["num_score_steps"] == score_steps


def test_finalize_refuses_a_format_shard_that_also_merges_shards(monkeypatch, tmp_path):
    """A format shard scores one share of the formats, and a merge reads every share's scores: the
    finalizer refuses both at once before it writes the merged checkpoint."""
    monkeypatch.setattr(
        autoquant.mtq, "merge_auto_quantize_checkpoints", lambda *_a, **_k: pytest.fail("merged")
    )
    with pytest.raises(ValueError):
        autoquant.auto_quantize_finalize_config(
            load_recipe("general/auto_quantize/nvfp4_fp8_at_5p4bits"),
            checkpoint=str(tmp_path / "search"),
            kv_cache_qformat="none",
            format_shard=(0, 2),
            merge_shards=[str(tmp_path / "shard0"), str(tmp_path / "shard1")],
        )


def test_autoquant_recipe_forwards_aumann_shapley_options():
    aq = _validated_autoquant_config(
        auto_quantize_method="aumann_shapley",
        method_options={"num_path_nodes": 3, "damage_link": "additive"},
    )
    inputs = autoquant._mtq_inputs_from_auto_quantize_config(aq, "none")

    assert inputs["constraints"]["effective_bits"] == 5.4
    assert inputs["method"] == {
        "method": "aumann_shapley",
        "num_path_nodes": 3,
        "damage_link": "additive",
    }
    assert "method_options" not in inputs


def test_autoquant_recipe_damage_bound_omits_default_effective_bits():
    aq = _validated_autoquant_config(
        constraints={},
        cost_excluded_layers=[],
        auto_quantize_method="aumann_shapley",
        method_options={"max_predicted_damage": 0.05},
    )
    inputs = autoquant._mtq_inputs_from_auto_quantize_config(aq, "none")

    assert inputs["constraints"] == {"cost_model": "weight"}
    assert inputs["method"] == {
        "method": "aumann_shapley",
        "max_predicted_damage": 0.05,
    }


@pytest.mark.parametrize(
    ("method", "method_options", "loss_func_is_none"),
    [
        ("kl_div", None, False),
        ("aumann_shapley", {"num_path_nodes": 3, "damage_link": "additive"}, True),
    ],
)
def test_autoquant_label_free_recipe_calls_mtq(
    monkeypatch, method, method_options, loss_func_is_none
):
    aq = _validated_autoquant_config(
        auto_quantize_method=method,
        method_options=method_options,
    )
    batch = {"input_ids": torch.tensor([[1.0, 2.0]])}

    class LogitsModel(torch.nn.Module):
        def forward(self, input_ids):
            return SimpleNamespace(logits=input_ids + 1)

    captured = {}

    def fake_auto_quantize(model, **kwargs):
        captured.update(kwargs)
        assert torch.equal(kwargs["forward_step"](model, batch), batch["input_ids"] + 1)
        # Layerwise calibration of a candidate stops the forward early and returns no output.
        assert kwargs["forward_step"](lambda **_: None, batch) is None
        return model, {}

    monkeypatch.setattr(autoquant.mtq, "auto_quantize", fake_auto_quantize)
    model = LogitsModel()

    assert (
        autoquant.auto_quantize_from_config(
            model, [batch], aq, batch_size=1, kv_cache_qformat="none"
        )
        is model
    )
    expected_method = {"method": method, **method_options} if method_options else method
    assert captured["method"] == expected_method
    assert "method_options" not in captured
    assert (captured["loss_func"] is None) is loss_func_is_none
    assert captured["constraints"]["effective_bits"] == 5.4


@pytest.mark.parametrize("decoder_only", [False, True], ids=["general", "qwen3_5"])
def test_w4a8_awq_recipe_large_head(tmp_path, decoder_only):
    model = get_tiny_qwen3_5_vl_offline(
        vocab_size=4096,
        hidden_size=128,
        intermediate_size=512,
        num_hidden_layers=1,
        head_dim=32,
        num_key_value_heads=4,
        layer_types=["full_attention"],
        use_cache=False,  # Transformers 5.5 expects a linear-attention layer in a Qwen3.5 cache.
    ).eval()
    head = model.lm_head.weight.detach().clone()
    decoder_weights = {
        f"{name}.weight": module.weight.numel()
        for name, module in model.named_modules()
        if name.startswith("model.language_model.layers.") and isinstance(module, torch.nn.Linear)
    }
    assert 0 < sum(decoder_weights.values()) < head.numel()
    recipe_name = "w4a8_awq_beta_fp8_at_6p0bits"
    path = (
        f"model_type/qwen3_5/auto_quantize/{recipe_name}-decoder_only"
        if decoder_only
        else f"general/auto_quantize/{recipe_name}"
    )
    ids = torch.arange(16, 32).unsqueeze(0)
    model = autoquant.auto_quantize_from_config(
        model,
        [{"input_ids": ids, "labels": ids}],
        load_recipe(path).auto_quantize,
        batch_size=1,
        kv_cache_qformat="none",
    )
    export_hf_checkpoint(model, export_dir=tmp_path)
    weights = load_file(tmp_path / "model.safetensors")
    if decoder_only:
        torch.testing.assert_close(weights["lm_head.weight"], head, rtol=0, atol=0)
        quant = json.loads((tmp_path / "hf_quant_config.json").read_text())["quantization"]
        assert "lm_head" not in quant.get("quantized_layers", {})
        assert "lm_head" in quant["exclude_modules"]
    else:
        decoder_weights["lm_head.weight"] = head.numel()
    packed_bits = sum(weights[key].nbytes * 8 for key in decoder_weights)
    assert packed_bits / sum(decoder_weights.values()) <= 6.0


def test_autoquant_recipe_cost_excluded_layers_map_into_cost():
    """Top-level cost_excluded_layers maps to the mtq constraints.cost.excluded_module_name_patterns
    key (distinct from disabled_layers), so a cost-exclusion recipe matches the nested mtq dict."""
    aq = load_recipe(
        "model_type/qwen3_6_moe/auto_quantize/w4a16_nvfp4_fp8_at_6p0bits-active_moe"
    ).auto_quantize
    inputs = autoquant._mtq_inputs_from_auto_quantize_config(aq, "none")

    # cost-exclusion is hoisted to a sibling of disabled_layers but still reaches the mtq cost dict.
    assert aq.cost_excluded_layers == ["*visual*", "*mtp*", "*vision_tower*"]
    assert inputs["constraints"]["cost"] == {
        "active_moe_expert_ratio": 0.03125,
        "excluded_module_name_patterns": ["*visual*", "*mtp*", "*vision_tower*"],
    }
    # The two exclusions are independent: cost-excluded patterns are also disabled here, but the
    # roles (cost-accounting vs search) are tracked separately.
    assert "*visual*" in inputs["disabled_layers"]


def test_autoquant_recipe_maps_module_search_spaces():
    """Fixed PTQ baseline and explicit recipe candidates map to mtq inputs."""
    recipe = load_recipe(
        "model_type/qwen3_6_moe/auto_quantize/w4a16_nvfp4_fp8_module_spaces_at_6p0bits-active_moe"
    )
    inputs = autoquant._mtq_inputs_from_auto_quantize_config(
        recipe.auto_quantize, "none", fixed_quantize_config=recipe.quantize
    )
    model_ptq = load_recipe("model_type/qwen3_5_moe/ptq/w4a16_nvfp4-fp8_attn-kv_fp8_cast")

    assert inputs["quantization_formats"] == []
    assert inputs["fixed_quantization_config"] == model_ptq.quantize.model_dump()
    (searched,) = inputs["module_search_spaces"]
    assert searched["module_name_patterns"] == [
        "*mlp.shared_expert*",
        "*linear_attn*",
        "*self_attn*",
        "*lm_head*",
    ]
    assert searched["quantization_formats"] == [
        QUANT_CFG_CHOICES["w4a16_nvfp4"],
        QUANT_CFG_CHOICES["fp8"],
    ]
    assert searched["allow_no_quant"] is False


def test_autoquant_rejects_non_export_safe_candidate():
    """A candidate that resolves to a preset outside the export-safe set is rejected before search."""
    non_safe = next(k for k in QUANT_CFG_CHOICES if k not in autoquant._AUTO_QUANTIZE_QFORMATS)
    aq = AutoQuantizeConfig(
        constraints=AutoQuantizeConstraints(effective_bits=4.8),
        candidate_formats=[
            QuantizeConfig(**QUANT_CFG_CHOICES["fp8"]),
            QuantizeConfig(**QUANT_CFG_CHOICES[non_safe]),
        ],
    )
    with pytest.raises(ValueError, match="not supported for unified checkpoint export"):
        autoquant._mtq_inputs_from_auto_quantize_config(aq, "none")


def test_autoquant_warns_on_custom_candidate():
    """A candidate matching no shipped preset can't be export-verified, so it warns (not blocks)."""
    custom = QuantizeConfig(quant_cfg=[{"quantizer_name": "*", "enable": False}])
    aq = AutoQuantizeConfig(
        constraints=AutoQuantizeConstraints(effective_bits=4.8),
        candidate_formats=[QuantizeConfig(**QUANT_CFG_CHOICES["fp8"]), custom],
    )
    with pytest.warns(UserWarning, match="export compatibility cannot be verified"):
        autoquant._mtq_inputs_from_auto_quantize_config(aq, "none")


def test_autoquant_export_guard_not_bypassed_by_effective_bits():
    """A non-export-safe preset can't dodge the guard by adding a cost-only effective_bits override."""
    non_safe = next(k for k in QUANT_CFG_CHOICES if k not in autoquant._AUTO_QUANTIZE_QFORMATS)
    tampered = QuantizeConfig(**{**QUANT_CFG_CHOICES[non_safe], "effective_bits": 4.5})
    aq = AutoQuantizeConfig(
        constraints=AutoQuantizeConstraints(effective_bits=5.4),
        candidate_formats=[QuantizeConfig(**QUANT_CFG_CHOICES["fp8"]), tampered],
    )
    with pytest.raises(ValueError, match="not supported for unified checkpoint export"):
        autoquant._mtq_inputs_from_auto_quantize_config(aq, "none")


def test_kv_autoquant_invokes_public_api(monkeypatch):
    """A KV AutoQuantize recipe runs the real public KV AutoQuant path on an offline Qwen fixture."""
    monkeypatch.setattr(
        tensor_quant,
        "dynamic_block_quantize_op",
        lambda inputs, *_args, **_kwargs: torch.zeros_like(inputs),
    )
    model = get_tiny_qwen3(num_hidden_layers=1)
    aq = load_recipe("general/auto_quantize/kv_fp8_nvfp4_cast_kl_div_at_5p4bits").auto_quantize
    data = [{"input_ids": torch.randint(0, model.config.vocab_size, (1, 8))}]

    autoquant.auto_quantize_from_config(
        model, data, aq, batch_size=1, kv_cache_qformat="none", full_model=model
    )

    attention = model.model.layers[0].self_attn
    assert attention.k_bmm_quantizer.num_bits == (2, 1)
    assert attention.v_bmm_quantizer.num_bits == (2, 1)
    assert attention.k_bmm_quantizer.amax == 448.0
    assert attention.v_bmm_quantizer.amax == 448.0


def test_composed_kv_autoquant_rejects_enabled_actual_kv_quantizers():
    model = get_tiny_qwen3(num_hidden_layers=1)
    mtq.quantize(
        model,
        {
            "quant_cfg": [
                {
                    "quantizer_name": "*[kv]_bmm_quantizer",
                    "cfg": {"num_bits": (4, 3), "constant_amax": 1.0},
                }
            ],
            "algorithm": None,
        },
    )
    aq = load_recipe("general/auto_quantize/kv_fp8_nvfp4_cast_kl_div_at_5p4bits").auto_quantize

    with pytest.raises(ValueError, match="preceding quantization stage left K/V"):
        autoquant.auto_quantize_from_config(
            model, [], aq, batch_size=1, kv_cache_qformat="none", full_model=model
        )
