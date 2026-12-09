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

import json

import numpy as np
import pytest
import torch
import torch.nn as nn
from _test_utils.torch.transformers_models import get_tiny_llama, get_tiny_qwen3, get_tiny_qwen3vl

import modelopt.torch.quantization as mtq
from modelopt.torch.export.quant_utils import get_kv_cache_dtype, get_quant_config
from modelopt.torch.quantization import model_quant, tensor_quant
from modelopt.torch.quantization.calib import MaxCalibrator
from modelopt.torch.quantization.config import QuantizeConfig, QuantizerAttributeConfig
from modelopt.torch.quantization.kv_cache_auto_quant import (
    AutoQuantizeKVSearcher,
    QuantKVRecipeHparam,
    _candidate_quantizers,
    _eligible_layers,
    _kv_scalar_weight,
    _quantizer_fingerprint,
    _solve_additive_recipe,
    _validate_kv_only_config,
    _validate_search_inputs,
)
from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.utils.distributed import ParallelState


@pytest.fixture
def nvfp4_fake_quant_stub(monkeypatch):
    """Keep CPU search tests independent of the CUDA-only NVFP4 fake-quant kernel."""

    monkeypatch.setattr(
        tensor_quant,
        "dynamic_block_quantize_op",
        lambda inputs, *_args, **_kwargs: torch.zeros_like(inputs),
    )


def _quantizer_cfg(bits, *, constant_amax=None):
    cfg = {"num_bits": bits}
    if bits == (2, 1):
        cfg["block_sizes"] = {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}
    if constant_amax is not None:
        cfg["constant_amax"] = constant_amax
    return cfg


def _kv_config(bits, effective_bits, *, algorithm="max", constant_amax=None):
    return QuantizeConfig(
        quant_cfg=[
            {
                "quantizer_name": "*[kv]_bmm_quantizer",
                "cfg": _quantizer_cfg(bits, constant_amax=constant_amax),
            }
        ],
        algorithm=algorithm,
        effective_bits=effective_bits,
    )


def _asymmetric_kv_config():
    return QuantizeConfig(
        quant_cfg=[
            {
                "quantizer_name": "*[kv]_bmm_quantizer",
                "cfg": _quantizer_cfg((2, 1), constant_amax=1.0),
            },
            {
                "quantizer_name": "*.k_bmm_quantizer",
                "cfg": _quantizer_cfg((4, 3), constant_amax=1.0),
            },
        ],
        algorithm=None,
        effective_bits=6.25,
    )


def test_kv_candidate_requires_exact_bits_and_both_sides():
    _validate_kv_only_config(_kv_config((4, 3), 8.0))

    with pytest.raises(ValueError, match="config-level effective_bits"):
        _validate_kv_only_config(
            QuantizeConfig(
                quant_cfg=[
                    {
                        "quantizer_name": "*[kv]_bmm_quantizer",
                        "cfg": {"num_bits": (4, 3), "use_constant_amax": True},
                    }
                ]
            )
        )
    with pytest.raises(ValueError, match="completely configure both"):
        _validate_kv_only_config(
            QuantizeConfig(
                quant_cfg=[
                    {
                        "quantizer_name": "*k_bmm_quantizer",
                        "cfg": {"num_bits": (4, 3), "use_constant_amax": True},
                    }
                ],
                effective_bits=8.0,
            )
        )


@pytest.mark.parametrize(("preset", "bits"), [("FP8_KV_CFG", 8.0), ("NVFP4_KV_CFG", 4.5)])
def test_kv_candidate_drops_the_query_cast_of_kv_presets(preset, bits):
    """The KV presets also cast the query to FP8 (scale 1, never exported); the search drops it."""
    raw = {**getattr(mtq, preset), "effective_bits": bits, "algorithm": "max"}
    _, [(_, config)] = _validate_search_inputs(
        {"cost_model": "kv_cache", "effective_bits": 8.0}, [(raw, "preset")], 1, 1
    )
    assert [entry.quantizer_name for entry in config.quant_cfg] == ["*[kv]_bmm_quantizer"]


_FP8_CAST = {"num_bits": (4, 3), "use_constant_amax": True}


@pytest.mark.parametrize(
    "extra_entries",
    [
        # A calibrated query is not the presets' cast.
        [{"quantizer_name": "*q_bmm_quantizer", "cfg": {"num_bits": (4, 3)}}],
        # A rotated query must rotate with K, which the K/V-only search cannot keep.
        [{"quantizer_name": "*q_bmm_quantizer", "cfg": {**_FP8_CAST, "rotate": True}}],
        # A pattern that also covers P configures more than the query.
        [{"quantizer_name": "*[qp]_bmm_quantizer", "cfg": _FP8_CAST}],
    ],
    ids=("calibrated", "rotated", "query-and-p"),
)
def test_kv_candidate_rejects_other_query_entries(extra_entries):
    raw = {**mtq.FP8_KV_CFG, "effective_bits": 8.0, "algorithm": "max"}
    raw = {**raw, "quant_cfg": [*raw["quant_cfg"], *extra_entries]}
    with pytest.raises(ValueError, match="may configure only k_bmm_quantizer"):
        _validate_search_inputs(
            {"cost_model": "kv_cache", "effective_bits": 8.0}, [(raw, "preset")], 1, 1
        )


@pytest.mark.parametrize("algorithm", ["svdquant", {"method": "smoothquant"}, {"method": "mse"}])
def test_kv_candidate_rejects_structural_or_unscoped_algorithms(algorithm):
    config = _kv_config((4, 3), 8.0).model_copy(update={"algorithm": algorithm})

    with pytest.raises(ValueError, match="only non-structural calibration algorithms"):
        _validate_kv_only_config(config)


def test_kv_candidate_rejects_non_json_calibrator():
    config = QuantizeConfig(
        quant_cfg=[
            {
                "quantizer_name": "*[kv]_bmm_quantizer",
                "cfg": {"num_bits": (4, 3), "calibrator": MaxCalibrator},
            }
        ],
        algorithm="max",
        effective_bits=8.0,
    )

    with pytest.raises(ValueError, match="string calibrators"):
        _validate_kv_only_config(config)


def test_kv_additive_solver_spends_fp8_on_more_sensitive_layer():
    selections, status = _solve_additive_recipe(
        layer_names=["layer0", "layer1"],
        layer_widths=[(128, 128), (128, 128)],
        candidate_names=["fp8", "nvfp4"],
        candidate_kv_bits=[(8.0, 8.0), (4.5, 4.5)],
        scores=[[0.0, 10.0], [0.0, 1.0]],
        target_bits=6.25,
        verbose=False,
    )

    assert status == "Optimal"
    assert selections == [0, 1]


def test_kv_scalar_weight_counts_k_and_v_widths():
    module = nn.Module()
    module.k_proj = nn.Linear(32, 24, bias=False)
    module.v_proj = nn.Linear(32, 16, bias=False)

    assert _kv_scalar_weight(module, "attention") == 40


@pytest.mark.parametrize(
    ("config", "expected_format"),
    [
        (_kv_config((4, 3), 8.0), "FP8"),
        (_kv_config((2, 1), 4.5), "NVFP4"),
        (_kv_config((4, 3), 8.0, algorithm=None, constant_amax=1.0), "FP8"),
        (_kv_config((2, 1), 4.5, algorithm=None, constant_amax=1.0), "NVFP4"),
    ],
)
def test_kv_candidate_accepts_export_supported_persistent_formats(config, expected_format):
    _validate_kv_only_config(config)
    quantizers = _candidate_quantizers(config)
    module = nn.Module()
    for name, quantizer in quantizers.items():
        setattr(module, name, quantizer)

    assert get_kv_cache_dtype(module) == expected_format


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (_kv_config((4, 3), 8.0, algorithm=None), "no persistent export scale"),
        (
            QuantizeConfig(
                quant_cfg=[
                    {
                        "quantizer_name": "*[kv]_bmm_quantizer",
                        "cfg": {"num_bits": (4, 3), "use_constant_amax": True},
                    }
                ],
                algorithm="max",
                effective_bits=8.0,
            ),
            "no persistent export scale",
        ),
        (_kv_config(8, 8.0, algorithm=None, constant_amax=1.0), "per-tensor FP8"),
        (_kv_config(4, 4.0, algorithm=None, constant_amax=1.0), "per-tensor FP8"),
        (_kv_config((4, 3), 6.0), "does not match its configured K/V storage cost"),
    ],
)
def test_kv_candidate_rejects_non_exportable_or_incorrect_cost(config, match):
    with pytest.raises(ValueError, match=match):
        _validate_kv_only_config(config)


def test_kv_candidate_rejects_top_level_dynamic_fp8():
    config = QuantizeConfig(
        quant_cfg=[
            {
                "quantizer_name": "*[kv]_bmm_quantizer",
                "cfg": {"num_bits": (4, 3), "type": "dynamic"},
            }
        ],
        algorithm="max",
        effective_bits=8.0,
    )

    with pytest.raises(ValueError, match="top-level dynamic"):
        _validate_kv_only_config(config)


class _ToyKVAttention(nn.Module):
    def __init__(self, width, gain):
        super().__init__()
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.k_bmm_quantizer = nn.Identity()
        self.v_bmm_quantizer = nn.Identity()
        self.gain = gain

    def forward(self, x):
        return x + self.gain * (self.k_bmm_quantizer(x) + self.v_bmm_quantizer(x))


class _ToyKVModel(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.attn0 = _ToyKVAttention(width, gain=0.25)
        self.attn1 = _ToyKVAttention(width, gain=2.0)
        self.lm_head = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return self.lm_head(self.attn1(self.attn0(x)))


def test_kv_autoquant_rejects_missing_scale_after_calibration(monkeypatch):
    model = _ToyKVModel()
    monkeypatch.setattr(model_quant, "calibrate", lambda *_args, **_kwargs: None)

    with pytest.raises(ValueError, match="no persistent export scale after calibration"):
        mtq.auto_quantize(
            model,
            {"effective_bits": 8.0, "cost_model": "kv_cache"},
            [(_kv_config((4, 3), 8.0).model_dump(), "fp8")],
            [torch.randn(1, 2, 8)],
            lambda search_model, batch: search_model(batch),
            num_calib_steps=1,
            num_score_steps=1,
        )

    assert hasattr(model, "_modelopt_state")


def test_kv_eligible_layers_supports_hybrid_attention_mixers_only():
    """Hybrid decoders include attention mixers but exclude nonattention mixers."""
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module(), nn.Module()])
    model.layers[0].mixer = nn.Linear(8, 8, bias=False)
    model.layers[1].mixer = _ToyKVAttention(8, gain=1.0)

    layers = _eligible_layers(model, disabled_layers=None)

    assert [(name, width) for name, _, width in layers] == [("layers.1.mixer", 16)]


def test_kv_eligible_layers_rejects_aliased_attention_boundary():
    """An attention object registered at multiple paths must not be selected by traversal order."""
    model = nn.Module()
    attention = _ToyKVAttention(8, gain=1.0)
    model.attention = attention
    model.attention_alias = attention

    with pytest.raises(ValueError, match="registered through aliases"):
        _eligible_layers(model, disabled_layers=None)


def test_kv_autoquant_scores_and_applies_one_format_per_layer(tmp_path, nvfp4_fake_quant_stub):
    torch.manual_seed(123)
    model = _ToyKVModel()
    data = [torch.randn(2, 3, 8), torch.randn(2, 3, 8)]
    candidates = [
        (
            {
                "quant_cfg": [
                    {
                        "quantizer_name": "*[kv]_bmm_quantizer",
                        "cfg": {"num_bits": (4, 3), "constant_amax": 1.0},
                    }
                ],
                "algorithm": None,
                "effective_bits": 8.0,
            },
            "fp8",
        ),
        (
            {
                "quant_cfg": [
                    {
                        "quantizer_name": "*[kv]_bmm_quantizer",
                        "cfg": {
                            "num_bits": (2, 1),
                            "block_sizes": {
                                -1: 16,
                                "type": "dynamic",
                                "scale_bits": (4, 3),
                            },
                            "constant_amax": 1.0,
                        },
                    }
                ],
                "algorithm": None,
                "effective_bits": 4.5,
            },
            "nvfp4",
        ),
    ]

    model, state = mtq.auto_quantize(
        model,
        {"effective_bits": 6.25, "cost_model": "kv_cache"},
        candidates,
        data,
        lambda model, batch: model(batch),
        num_calib_steps=2,
        num_score_steps=2,
        checkpoint=str(tmp_path / "kv_search.pth"),
    )

    assert state["best"]["constraints"]["effective_bits"] == pytest.approx(6.25)
    assert state["best"]["is_satisfied"]
    json.dumps({key: value for key, value in state.items() if key != "quantizer_state"})
    assert not hasattr(model, "_modelopt_kv_cache_auto_quantize_state")
    assert model.training
    assert {layer["selected"] for layer in state["layers"].values()} == {
        "fp8",
        "nvfp4",
    }
    for layer_name, layer_state in state["layers"].items():
        layer = model.get_submodule(layer_name)
        assert layer.k_bmm_quantizer.num_bits == layer.v_bmm_quantizer.num_bits
        expected_bits = (4, 3) if layer_state["selected"] == "fp8" else (2, 1)
        assert layer.k_bmm_quantizer.num_bits == expected_bits

    restored_model = _ToyKVModel().eval()
    restored_model, restored_state = mtq.auto_quantize(
        restored_model,
        {"effective_bits": 6.25, "cost_model": "kv_cache"},
        candidates,
        data,
        lambda *_: pytest.fail("A compatible checkpoint must skip calibration and scoring."),
        num_calib_steps=2,
        num_score_steps=2,
        checkpoint=str(tmp_path / "kv_search.pth"),
    )

    assert restored_state["best"] == state["best"]
    assert restored_state["layers"] == state["layers"]
    assert not restored_model.training
    for layer_name, layer_state in restored_state["layers"].items():
        layer = restored_model.get_submodule(layer_name)
        expected_bits = (4, 3) if layer_state["selected"] == "fp8" else (2, 1)
        assert layer.k_bmm_quantizer.num_bits == expected_bits

    resolved_config = mtq.get_auto_quantize_config(state, {"effective_bits": 4.5})
    assert resolved_config["algorithm"] is None
    with pytest.raises(ValueError, match="carry no calibration algorithm"):
        mtq.get_auto_quantize_config(state, algorithm="max")
    assert resolved_config["quant_cfg"][0] == {"quantizer_name": "*", "enable": False}
    assert {entry["quantizer_name"] for entry in resolved_config["quant_cfg"]} == {
        "*",
        "attn0.k_bmm_quantizer",
        "attn0.v_bmm_quantizer",
        "attn1.k_bmm_quantizer",
        "attn1.v_bmm_quantizer",
    }

    re_solved_model = _ToyKVModel()
    _, re_solved_state = mtq.auto_quantize(
        re_solved_model,
        {"effective_bits": 4.5, "cost_model": "kv_cache"},
        candidates,
        data,
        lambda *_: pytest.fail("Changing only the budget must re-solve without re-scoring."),
        num_calib_steps=2,
        num_score_steps=2,
        checkpoint=str(tmp_path / "kv_search.pth"),
    )
    assert re_solved_state["best"]["constraints"]["effective_bits"] == pytest.approx(4.5)
    assert {layer["selected"] for layer in re_solved_state["layers"].values()} == {"nvfp4"}


def test_kv_autoquant_replay_preserves_selected_calibration_algorithm():
    candidate = _kv_config((4, 3), 8.0, algorithm="max")
    state = {
        "cost_model": "kv_cache",
        "requested_constraints": {"effective_bits": 8.0, "cost_model": "kv_cache"},
        "candidates": [
            {
                "name": "fp8",
                "k_bits": 8.0,
                "v_bits": 8.0,
                "config": candidate.model_dump(mode="python", exclude_none=True),
            }
        ],
        "layers": {
            "attention": {
                "k_width": 8,
                "v_width": 8,
                "scores": {"fp8": 0.0},
            }
        },
        "best": {"recipe": {"attention": "fp8"}},
    }

    resolved_config = mtq.get_auto_quantize_config(state)

    assert resolved_config["algorithm"] == "max"


def test_kv_autoquant_honors_ordered_qualified_override_and_cost(nvfp4_fake_quant_stub):
    model = _ToyKVModel()
    candidate = _asymmetric_kv_config().model_dump(exclude_none=True)

    model, state = mtq.auto_quantize(
        model,
        {"effective_bits": 6.25, "cost_model": "kv_cache"},
        [candidate],
        [torch.randn(1, 2, 8)],
        lambda search_model, batch: search_model(batch),
        num_calib_steps=1,
        num_score_steps=1,
    )

    assert state["candidates"][0]["effective_bits"] == pytest.approx(6.25)
    assert state["best"]["constraints"]["effective_bits"] == pytest.approx(6.25)
    for layer_state in state["layers"].values():
        assert layer_state["selected"] == "fp8_k_nvfp4_v"
    for layer in (model.attn0, model.attn1):
        assert layer.k_bmm_quantizer.num_bits == (4, 3)
        assert layer.v_bmm_quantizer.num_bits == (2, 1)
    exported = get_quant_config(model)["quantization"]
    assert exported["quant_algo"] is None
    assert exported["kv_cache_quant_algo"] == "FP8_K_NVFP4_V"
    assert {layer["quant_algo"] for layer in exported["kv_cache_quantized_layers"].values()} == {
        "FP8_K_NVFP4_V"
    }


def test_kv_autoquant_rejects_asymmetric_candidate_for_unequal_kv_widths(
    nvfp4_fake_quant_stub,
):
    model = _ToyKVModel()
    model.attn0.k_proj = nn.Linear(8, 12, bias=False)
    model.attn0.v_proj = nn.Linear(8, 8, bias=False)

    with pytest.raises(ValueError, match=r"asymmetric K/V candidates.*unequal K/V widths"):
        mtq.auto_quantize(
            model,
            {"effective_bits": 6.25, "cost_model": "kv_cache"},
            [(_asymmetric_kv_config().model_dump(exclude_none=True), "fp8_k_nvfp4_v")],
            [torch.randn(1, 2, 8)],
            lambda search_model, batch: search_model(batch),
            num_calib_steps=1,
            num_score_steps=1,
        )


def test_kv_autoquant_runtime_failure_leaves_converted_model():
    model = _ToyKVModel()
    candidates = [
        (
            {
                "quant_cfg": [
                    {
                        "quantizer_name": "*[kv]_bmm_quantizer",
                        "cfg": {
                            "num_bits": (2, 1),
                            "block_sizes": {
                                -1: 16,
                                "type": "dynamic",
                                "scale_bits": (4, 3),
                            },
                            "constant_amax": 1.0,
                        },
                    }
                ],
                "algorithm": None,
                "effective_bits": 4.5,
            },
            "nvfp4",
        )
    ]

    with pytest.raises(ValueError, match="non-empty vocabulary dimension"):
        mtq.auto_quantize(
            model,
            {"effective_bits": 4.5, "cost_model": "kv_cache"},
            candidates,
            [torch.randn(2, 3, 8)],
            lambda *_: torch.ones(8),
            num_calib_steps=1,
            num_score_steps=1,
        )

    assert hasattr(model, "_modelopt_state")


def test_kv_autoquant_failed_final_save_leaves_the_model_to_retry(monkeypatch):
    model = _ToyKVModel()
    args = (
        {"effective_bits": 8.0, "cost_model": "kv_cache"},
        [(_kv_config((4, 3), 8.0).model_dump(), "fp8")],
        [torch.randn(1, 2, 8)],
        lambda search_model, batch: search_model(batch),
    )

    def save_search_checkpoint(searcher, verbose=False):
        if searcher.best.get("recipe"):  # the save after the solver picked
            raise OSError("No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(AutoQuantizeKVSearcher, "save_search_checkpoint", save_search_checkpoint)
        with pytest.raises(OSError, match="No space left on device"):
            mtq.auto_quantize(model, *args, num_calib_steps=1, num_score_steps=1)

    _, state = mtq.auto_quantize(model, *args, num_calib_steps=1, num_score_steps=1)
    assert state["best"]["recipe"] == {"attn0": "fp8", "attn1": "fp8"}


def test_public_kv_autoquant_converts_hf_attention_and_searches(tmp_path, nvfp4_fake_quant_stub):
    torch.manual_seed(123)
    model = get_tiny_llama(num_hidden_layers=2)
    data = [{"input_ids": torch.randint(0, model.config.vocab_size, (1, 8))} for _ in range(2)]
    candidates = [
        (
            {
                "quant_cfg": [
                    {
                        "quantizer_name": "*[kv]_bmm_quantizer",
                        "cfg": {"num_bits": (4, 3)},
                    },
                ],
                "algorithm": "max",
                "effective_bits": 8.0,
            },
            "fp8",
        ),
        (
            {
                "quant_cfg": [
                    {
                        "quantizer_name": "*[kv]_bmm_quantizer",
                        "cfg": {
                            "num_bits": (2, 1),
                            "block_sizes": {
                                -1: 16,
                                "type": "dynamic",
                                "scale_bits": (4, 3),
                            },
                            "constant_amax": 1.0,
                        },
                    }
                ],
                "algorithm": None,
                "effective_bits": 4.5,
            },
            "nvfp4",
        ),
    ]

    model, state = mtq.auto_quantize(
        model,
        {"effective_bits": 6.25, "cost_model": "kv_cache"},
        candidates,
        data,
        lambda search_model, batch: search_model(**batch).logits,
        num_calib_steps=2,
        num_score_steps=2,
        checkpoint=str(tmp_path / "hf_kv_search.pth"),
    )

    assert len(state["layers"]) == model.config.num_hidden_layers
    assert state["best"]["constraints"]["effective_bits"] == pytest.approx(6.25)
    assert all(
        layer.self_attn.k_bmm_quantizer.is_enabled and layer.self_attn.v_bmm_quantizer.is_enabled
        for layer in model.model.layers
    )
    non_kv_quantizers = [
        quantizer
        for name, quantizer in model.named_modules()
        if isinstance(quantizer, TensorQuantizer)
        and not name.endswith(("k_bmm_quantizer", "v_bmm_quantizer"))
    ]
    assert non_kv_quantizers
    assert all(not quantizer.is_enabled for quantizer in non_kv_quantizers)
    assert all(
        layer.self_attn.q_proj.weight_quantizer.num_bits == 8 for layer in model.model.layers
    )
    exported_quantization = get_quant_config(model)["quantization"]
    assert exported_quantization["quant_algo"] is None
    assert exported_quantization["quantized_layers"] == {}
    assert exported_quantization["kv_cache_quantized_layers"]
    assert set(exported_quantization["kv_cache_quantized_layers"]) <= {
        f"model.layers.{idx}.self_attn" for idx in range(model.config.num_hidden_layers)
    }

    restored_model = get_tiny_llama(num_hidden_layers=2)
    restored_model, restored_state = mtq.auto_quantize(
        restored_model,
        {"effective_bits": 6.25, "cost_model": "kv_cache"},
        candidates,
        data,
        lambda *_: pytest.fail("A compatible checkpoint must skip calibration and scoring."),
        num_calib_steps=2,
        num_score_steps=2,
        checkpoint=str(tmp_path / "hf_kv_search.pth"),
    )

    assert restored_state["best"] == state["best"]
    assert restored_state["layers"] == state["layers"]
    assert any(
        hasattr(layer.self_attn.k_bmm_quantizer, "_amax")
        for layer in restored_model.model.layers
        if layer.self_attn.k_bmm_quantizer.num_bits == (4, 3)
    )

    replay_config = mtq.get_auto_quantize_config(state)
    replay_model = get_tiny_llama(num_hidden_layers=2)
    replay_model = mtq.quantize(
        replay_model,
        replay_config,
        lambda quantized_model: quantized_model(**data[0]),
    )
    assert all(
        layer.self_attn.k_bmm_quantizer.is_enabled and layer.self_attn.v_bmm_quantizer.is_enabled
        for layer in replay_model.model.layers
    )
    replay_non_kv_quantizers = [
        quantizer
        for name, quantizer in replay_model.named_modules()
        if isinstance(quantizer, TensorQuantizer)
        and not name.endswith(("k_bmm_quantizer", "v_bmm_quantizer"))
    ]
    assert replay_non_kv_quantizers
    assert all(not quantizer.is_enabled for quantizer in replay_non_kv_quantizers)


def test_kv_recipe_hparam_accepts_numpy_solver_index():
    module = torch.nn.Module()
    module.k_bmm_quantizer = TensorQuantizer()
    module.v_bmm_quantizer = TensorQuantizer()
    module.k_proj = torch.nn.Linear(4, 4)
    module.v_proj = torch.nn.Linear(4, 4)
    candidates = [("fp8", _kv_config((4, 3), 8.0, algorithm=None, constant_amax=1.0))]

    hparam = QuantKVRecipeHparam("attention", module, candidates)
    hparam.active = np.int64(0)

    assert hparam.active == 0
    assert isinstance(hparam.active, int)


@pytest.mark.parametrize(
    ("model_factory", "expected_layer", "disabled_layers"),
    [
        (get_tiny_qwen3, "model.layers.0.self_attn", None),
        (get_tiny_qwen3vl, "model.language_model.layers.0.self_attn", "*visual*"),
    ],
)
def test_public_kv_autoquant_selects_qwen_causal_attention_only(
    model_factory, expected_layer, disabled_layers
):
    """Plain and conditional Qwen models expose only causal attention to the KV search."""
    model = model_factory(num_hidden_layers=1)
    text_config = getattr(model.config, "text_config", model.config)
    data = [{"input_ids": torch.randint(0, text_config.vocab_size, (1, 8))}]
    candidate = (
        _kv_config((4, 3), 8.0, algorithm=None, constant_amax=1.0).model_dump(),
        "fp8",
    )

    model, state = mtq.auto_quantize(
        model,
        {"effective_bits": 8.0, "cost_model": "kv_cache"},
        [candidate],
        data,
        lambda search_model, batch: search_model(**batch).logits,
        num_calib_steps=1,
        num_score_steps=1,
        disabled_layers=disabled_layers,
    )

    assert set(state["layers"]) == {expected_layer}
    report = {key: value for key, value in state.items() if key != "quantizer_state"}
    assert json.loads(json.dumps(report))["layers"][expected_layer]["selected"] == "fp8"
    exported = get_quant_config(model)["quantization"]
    assert exported["quant_algo"] is None
    assert exported["quantized_layers"] == {}
    assert exported["kv_cache_quant_algo"] == "FP8"
    assert set(exported["kv_cache_quantized_layers"]) == {expected_layer}


def test_public_kv_autoquant_validation_fails_before_conversion():
    model = get_tiny_llama(num_hidden_layers=1)
    original_types = {name: type(module) for name, module in model.named_modules()}
    invalid_candidate = _kv_config((4, 3), 8.0).model_dump()
    invalid_candidate["algorithm"] = "svdquant"

    with pytest.raises(ValueError, match="only non-structural calibration algorithms"):
        mtq.auto_quantize(
            model,
            {"effective_bits": 8.0, "cost_model": "kv_cache"},
            [invalid_candidate],
            [],
            lambda *_: pytest.fail("Validation must run before model conversion."),
            num_calib_steps=1,
            num_score_steps=1,
        )

    assert not hasattr(model, "_modelopt_state")
    assert {name: type(module) for name, module in model.named_modules()} == original_types


def test_public_kv_autoquant_rejects_unmatched_or_unexportable_candidates_before_conversion():
    model = get_tiny_llama(num_hidden_layers=1)
    original_types = {name: type(module) for name, module in model.named_modules()}
    unmatched = _kv_config((4, 3), 8.0).model_dump()
    unmatched["quant_cfg"].append({"quantizer_name": "q_proj.*_quantizer", "cfg": {"num_bits": 2}})
    invalid_candidates = [
        (unmatched, "does not match a supported qualified K/V quantizer"),
        (_kv_config((4, 3), 8.0, algorithm=None).model_dump(), "no persistent export scale"),
        (
            _kv_config(8, 8.0, algorithm=None, constant_amax=1.0).model_dump(),
            "per-tensor FP8",
        ),
    ]

    for candidate, match in invalid_candidates:
        with pytest.raises(ValueError, match=match):
            mtq.auto_quantize(
                model,
                {"effective_bits": 8.0, "cost_model": "kv_cache"},
                [candidate],
                [],
                lambda *_: pytest.fail("Validation must run before model conversion."),
                num_calib_steps=1,
                num_score_steps=1,
            )
        assert not hasattr(model, "_modelopt_state")
        assert {name: type(module) for name, module in model.named_modules()} == original_types


@pytest.mark.parametrize("unsupported_sharding", [False, True])
def test_public_kv_autoquant_rejects_invalid_inputs_before_mutation(
    monkeypatch, unsupported_sharding
):
    model = get_tiny_llama(num_hidden_layers=1)
    original_types = {name: type(module) for name, module in model.named_modules()}
    if unsupported_sharding:
        monkeypatch.setattr(model_quant.dist, "size", lambda: 2)
        monkeypatch.setattr(model_quant, "_has_tensor_parallel_dtensors", lambda _: True)
        monkeypatch.setattr(model_quant.dist, "is_fsdp2_model", lambda _: False)
    error = NotImplementedError if unsupported_sharding else ValueError
    message = (
        "supports DP/FSDP2 and EP, not TP"
        if unsupported_sharding
        else "non-empty quantization_formats"
    )
    with pytest.raises(error, match=message):
        mtq.auto_quantize(
            model,
            {"effective_bits": 8.0, "cost_model": "kv_cache"},
            [],
            [],
            lambda *_: pytest.fail("Invalid formats must fail before search."),
        )

    assert not hasattr(model, "_modelopt_state")
    assert {name: type(module) for name, module in model.named_modules()} == original_types


@pytest.mark.parametrize(
    ("group", "message"),
    [
        ("tensor_parallel_group", "supports DP/FSDP2 and EP, not TP"),
        # Expert parallelism without the expert-parallel plan that says which ranks hold which experts.
        ("expert_model_parallel_group", "recorded distribution plan is expert-parallel"),
    ],
)
def test_public_kv_autoquant_rejects_tp_ep_before_forward(monkeypatch, group, message):
    model = get_tiny_llama(num_hidden_layers=1)
    original_types = {name: type(module) for name, module in model.named_modules()}
    model._parallel_state = ParallelState()  # as the expert-parallel load seeds it
    monkeypatch.setattr(getattr(model._parallel_state, group), "world_size", lambda: 2)
    with pytest.raises(NotImplementedError, match=message):
        mtq.auto_quantize(
            model,
            {"effective_bits": 8.0, "cost_model": "kv_cache"},
            [_kv_config((4, 3), 8.0).model_dump(exclude_none=True)],
            [torch.ones((1, 8), dtype=torch.long)],
            lambda *_: pytest.fail("TP/EP must be rejected before calibration."),
            num_calib_steps=1,
            num_score_steps=1,
        )
    assert not hasattr(model, "_modelopt_state")
    assert {name: type(module) for name, module in model.named_modules()} == original_types


@pytest.mark.parametrize("weight_format", ["FP8_DEFAULT_CFG", "FP8_PER_CHANNEL_PER_TOKEN_CFG"])
def test_gradient_then_kv_autoquant_resumes_without_forward(tmp_path, monkeypatch, weight_format):
    batches = [torch.arange(16).reshape(1, 16)]
    states = []
    for resume in (False, True):
        model = get_tiny_llama(num_attention_heads=2)
        if resume:
            monkeypatch.setattr(
                model, "forward", lambda *_a, **_kw: pytest.fail("Resume forwarded")
            )
        mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0},
            quantization_formats=[weight_format],
            data_loader=batches,
            forward_step=lambda m, x: m(input_ids=x, labels=x, use_cache=False),
            loss_func=lambda output, _: output.loss,
            num_calib_steps=1,
            num_score_steps=1,
            method="gradient",
            checkpoint=str(tmp_path / "weights.pth"),
            verbose=False,
        )
        _, state = mtq.auto_quantize(
            model,
            constraints={"effective_bits": 8.0, "cost_model": "kv_cache"},
            quantization_formats=[_kv_config((4, 3), 8.0).model_dump(exclude_none=True)],
            data_loader=batches,
            forward_step=lambda m, x: m(input_ids=x, use_cache=False).logits,
            num_calib_steps=1,
            num_score_steps=1,
            method="kl_div",
            checkpoint=str(tmp_path / "kv.pth"),
            verbose=False,
        )
        states.append(state)
    assert states[0]["search_signature"] == states[1]["search_signature"]
    assert states[0]["layers"] == states[1]["layers"]
    assert states[0]["best"] == states[1]["best"]


def test_public_kv_autoquant_preserves_preceding_weight_quantization():
    model = get_tiny_llama(num_hidden_layers=2)
    model = mtq.quantize(
        model,
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*.weight_quantizer",
                    "cfg": {"num_bits": (4, 3), "axis": None, "constant_amax": 1.0},
                    "enable": True,
                },
            ],
            "algorithm": None,
        },
    )
    candidate = {
        "quant_cfg": [
            {
                "quantizer_name": "*[kv]_bmm_quantizer",
                "cfg": {"num_bits": (4, 3), "constant_amax": 1.0},
            }
        ],
        "algorithm": None,
        "effective_bits": 8.0,
    }

    data = [{"input_ids": torch.randint(0, model.config.vocab_size, (1, 8))}]
    weight_quantizer = model.model.layers[0].self_attn.q_proj.weight_quantizer

    model, _ = mtq.auto_quantize(
        model,
        {"effective_bits": 8.0, "cost_model": "kv_cache"},
        [candidate],
        data,
        lambda search_model, batch: search_model(**batch).logits,
        num_calib_steps=1,
        num_score_steps=1,
    )

    assert weight_quantizer.is_enabled
    assert weight_quantizer.num_bits == (4, 3)
    assert weight_quantizer.amax == 1.0
    assert all(
        layer.self_attn.k_bmm_quantizer.is_enabled and layer.self_attn.v_bmm_quantizer.is_enabled
        for layer in model.model.layers
    )


def _quantized_weight_baseline(bits, *, constant_amax=1.0, axis=None):
    quantizer_cfg = _quantizer_cfg(bits, constant_amax=constant_amax)
    quantizer_cfg["axis"] = axis
    return mtq.quantize(
        get_tiny_llama(num_hidden_layers=1),
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*.weight_quantizer",
                    "cfg": quantizer_cfg,
                },
            ],
            "algorithm": None,
        },
    )


def test_kv_autoquant_checkpoint_rejects_changed_preceding_quantization(
    tmp_path, nvfp4_fake_quant_stub
):
    candidate = _kv_config((4, 3), 8.0, algorithm=None, constant_amax=1.0).model_dump()
    data = [{"input_ids": torch.randint(0, 16, (1, 8))}]
    checkpoint = str(tmp_path / "kv_search.pth")

    mtq.auto_quantize(
        _quantized_weight_baseline((4, 3)),
        {"effective_bits": 8.0, "cost_model": "kv_cache"},
        [candidate],
        data,
        lambda model, batch: model(**batch).logits,
        num_calib_steps=1,
        num_score_steps=1,
        checkpoint=checkpoint,
    )

    mtq.auto_quantize(
        _quantized_weight_baseline((4, 3)),
        {"effective_bits": 8.0, "cost_model": "kv_cache"},
        [candidate],
        data,
        lambda *_: pytest.fail("An identical preceding state must restore without rescoring."),
        num_calib_steps=1,
        num_score_steps=1,
        checkpoint=checkpoint,
    )

    with pytest.raises(
        ValueError, match=r"preceding non-K/V quantizer.*recompute KV sensitivities"
    ):
        mtq.auto_quantize(
            _quantized_weight_baseline((2, 1)),
            {"effective_bits": 8.0, "cost_model": "kv_cache"},
            [candidate],
            data,
            lambda *_: pytest.fail("A stale checkpoint must be rejected before scoring."),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=checkpoint,
        )


@pytest.mark.parametrize(
    ("first_kwargs", "second_kwargs", "mutate_second_amax"),
    [
        ({"constant_amax": 1.0}, {"constant_amax": 2.0}, False),
        (
            {"constant_amax": 1.0, "axis": None},
            {"constant_amax": 1.0, "axis": 0},
            False,
        ),
        ({"constant_amax": 1.0}, {"constant_amax": 1.0}, True),
    ],
    ids=("constant-amax", "axis", "calibrated-amax"),
)
def test_kv_autoquant_checkpoint_rejects_changed_preceding_state(
    tmp_path, first_kwargs, second_kwargs, mutate_second_amax
):
    candidate = _kv_config((4, 3), 8.0, algorithm=None, constant_amax=1.0).model_dump()
    data = [{"input_ids": torch.randint(0, 16, (1, 8))}]
    checkpoint = str(tmp_path / "kv_search.pth")

    mtq.auto_quantize(
        _quantized_weight_baseline((4, 3), **first_kwargs),
        {"effective_bits": 8.0, "cost_model": "kv_cache"},
        [candidate],
        data,
        lambda model, batch: model(**batch).logits,
        num_calib_steps=1,
        num_score_steps=1,
        checkpoint=checkpoint,
    )

    second_model = _quantized_weight_baseline((4, 3), **second_kwargs)
    if mutate_second_amax:
        for name, module in second_model.named_modules():
            if name.endswith("weight_quantizer") and module.is_enabled:
                module.amax = module.amax * 2

    with pytest.raises(ValueError, match="preceding non-K/V quantizer"):
        mtq.auto_quantize(
            second_model,
            {"effective_bits": 8.0, "cost_model": "kv_cache"},
            [candidate],
            data,
            lambda *_: pytest.fail("A stale checkpoint must be rejected before scoring."),
            num_calib_steps=1,
            num_score_steps=1,
            checkpoint=checkpoint,
        )


def test_kv_autoquant_fingerprints_a_preceding_quantizer_as_configured():
    """A forward with tokens rewrites per-token block sizes into an axis, which a quantizer that saw
    none, e.g. of experts routing sent no tokens on one rank, never does: the ranks compare the
    configured layout, until an axis set afterwards replaces it."""
    quantizer = TensorQuantizer(
        QuantizerAttributeConfig(num_bits=8, type="dynamic", block_sizes={-1: None})
    )
    configured = _quantizer_fingerprint(quantizer)
    quantizer(torch.empty(0, 8))
    assert quantizer.block_sizes == {-1: None}
    quantizer(torch.randn(4, 8))
    assert quantizer.block_sizes is None and quantizer.axis == (0,)
    assert _quantizer_fingerprint(quantizer) == configured
    quantizer.axis = -1
    assert _quantizer_fingerprint(quantizer) != configured
