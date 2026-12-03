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

"""Tests for translating a transformers-targeted quant_cfg to Megatron-Core names."""

import pytest
from torch import nn

from modelopt.recipe import load_recipe
from modelopt.torch.quantization.config import normalize_quant_cfg_list
from modelopt.torch.quantization.conversion import set_quantizer_by_cfg
from modelopt.torch.quantization.hf_to_megatron import (
    WeightCounterpart,
    quantizer_counterparts,
    translate_quant_cfg_to_megatron,
    unpaired_quantizers,
)
from modelopt.torch.quantization.nn import TensorQuantizer

FP8 = {"num_bits": (4, 3), "axis": None}
DISABLE_ALL = {"quantizer_name": "*", "enable": False}
LINEAR = ("weight_quantizer", "input_quantizer", "output_quantizer")
KV = ("q_bmm_quantizer", "k_bmm_quantizer", "v_bmm_quantizer")
LAYERS = (0, 1)
EXPERTS = 3


def _weights(rows, layers=LAYERS, offset=0, expert_offset=0):
    """The weights a model of ``rows`` has, as Megatron-Bridge pairs them with transformers ones.

    A row is a Megatron weight and its transformers parameters, with ``{l}`` for the layer and
    ``{e}`` for the expert; this rank's layer ``l`` is the model's layer ``l + offset`` and its
    expert ``e`` the model's expert ``e + expert_offset``.
    """
    weights = []
    for megatron, hf in rows:
        for layer in layers if "{l}" in megatron else [0]:
            for expert in range(EXPERTS) if "{e}" in megatron else [None]:
                model = {
                    "l": layer + offset,
                    "e": None if expert is None else expert + expert_offset,
                }
                weights.append(
                    WeightCounterpart(
                        megatron.format(l=layer, e=expert),
                        tuple(name.format(**model) for name in hf),
                        model["e"],
                        megatron.format(**model),
                    )
                )
    return weights


def _pieces(template, pieces):
    return tuple(template.replace("{p}", piece) for piece in pieces)


# A Qwen3-MoE-like model with per-expert (sequential) experts.
QWEN3_MOE = [
    ("output_layer.weight", ("lm_head.weight",)),
    (
        "decoder.layers.{l}.self_attention.linear_proj.weight",
        ("model.layers.{l}.self_attn.o_proj.weight",),
    ),
    (
        "decoder.layers.{l}.self_attention.linear_qkv.weight",
        _pieces("model.layers.{l}.self_attn.{p}_proj.weight", "qkv"),
    ),
    (
        "decoder.layers.{l}.mlp.experts.local_experts.{e}.linear_fc1.weight",
        _pieces("model.layers.{l}.mlp.experts.{e}.{p}_proj.weight", ("gate", "up")),
    ),
    (
        "decoder.layers.{l}.mlp.experts.local_experts.{e}.linear_fc2.weight",
        ("model.layers.{l}.mlp.experts.{e}.down_proj.weight",),
    ),
]
COUNTERPARTS = quantizer_counterparts(_weights(QWEN3_MOE))


def _names(template, suffixes, layers=LAYERS):
    return {
        f"{template.format(l=layer, e=expert)}.{suffix}"
        for layer in layers
        for expert in range(EXPERTS)
        for suffix in suffixes
    }


QKV = "decoder.layers.{l}.self_attention.linear_qkv"
PROJ = "decoder.layers.{l}.self_attention.linear_proj"
ATTN = "decoder.layers.{l}.self_attention.core_attention"
FC1 = "decoder.layers.{l}.mlp.experts.local_experts.{e}.linear_fc1"
FC2 = "decoder.layers.{l}.mlp.experts.local_experts.{e}.linear_fc2"
# The router has quantizers but no transformers counterpart here; translation must not touch it.
ROUTER = "decoder.layers.{l}.mlp.router"
ALL_NAMES = set(COUNTERPARTS) | _names(ROUTER, LINEAR)

# Grouped experts whose transformers experts are one fused parameter.
_PACKED = "model.language_model.layers.{l}.mlp.experts"
GROUPED_PACKED = [
    (
        "language_model.decoder.layers.{l}.mlp.experts.linear_fc1.weight{e}",
        (f"{_PACKED}.gate_up_proj",),
    ),
    (
        "language_model.decoder.layers.{l}.mlp.experts.linear_fc2.weight{e}",
        (f"{_PACKED}.down_proj",),
    ),
]
SEQUENTIAL_PACKED = [
    (megatron.replace("experts.linear", "experts.local_experts.{e}.linear")[:-3], hf)
    for megatron, hf in GROUPED_PACKED
]

# Qwen3.5-MoE as Megatron-Core builds it: three GatedDeltaNet layers and one gated-attention layer,
# each with a MoE MLP, and an MTP layer. Megatron fuses four transformers modules into ``in_proj``.
_HF = "model.language_model.layers.{l}"
_MEGATRON = "language_model.decoder.layers.{l}"
_GATED_DELTA_NET = [
    (
        f"{_MEGATRON}.self_attention.in_proj.weight",
        _pieces(f"{_HF}.linear_attn.in_proj_{{p}}.weight", ("qkv", "z", "b", "a")),
    ),
    (f"{_MEGATRON}.self_attention.out_proj.weight", (f"{_HF}.linear_attn.out_proj.weight",)),
    (f"{_MEGATRON}.self_attention.conv1d.weight", (f"{_HF}.linear_attn.conv1d.weight",)),
]
_ATTENTION = [
    (f"{_MEGATRON}.self_attention.linear_proj.weight", (f"{_HF}.self_attn.o_proj.weight",)),
    (
        f"{_MEGATRON}.self_attention.linear_qkv.weight",
        _pieces(f"{_HF}.self_attn.{{p}}_proj.weight", "qkv"),
    ),
]
_MOE = [
    (f"{_MEGATRON}.mlp.router.weight", (f"{_HF}.mlp.gate.weight",)),
    *GROUPED_PACKED,
    (
        f"{_MEGATRON}.mlp.shared_experts.linear_fc1.weight",
        _pieces(f"{_HF}.mlp.shared_expert.{{p}}_proj.weight", ("gate", "up")),
    ),
    (
        f"{_MEGATRON}.mlp.shared_experts.linear_fc2.weight",
        (f"{_HF}.mlp.shared_expert.down_proj.weight",),
    ),
]
_MTP = "language_model.mtp.layers.0.mtp_model_layer"
QWEN3_5_MOE_WEIGHTS = [
    WeightCounterpart("language_model.output_layer.weight", ("lm_head.weight",)),
    *_weights(_GATED_DELTA_NET, layers=(0, 1, 2)),
    *_weights(_ATTENTION, layers=(3,)),
    *_weights(_MOE, layers=(0, 1, 2, 3)),
    *_weights(
        [
            (
                f"{_MTP}.self_attention.linear_proj.weight",
                ("mtp.layers.0.self_attn.o_proj.weight",),
            ),
            (
                f"{_MTP}.mlp.experts.linear_fc1.weight{{e}}",
                _pieces("mtp.layers.0.mlp.experts.{e}.{p}_proj.weight", ("gate", "up")),
            ),
        ]
    ),
]
QWEN3_5_MOE = quantizer_counterparts(QWEN3_5_MOE_WEIGHTS)


def _formats(cfg, names):
    """The format of every quantizer ``cfg`` enables on a module tree with one quantizer per name."""
    model = nn.Module()
    for name in names:
        *path, quantizer = name.split(".")
        parent = model
        for part in path:
            if not hasattr(parent, part):
                parent.add_module(part, nn.Module())
            parent = getattr(parent, part)
        parent.add_module(quantizer, TensorQuantizer())
    set_quantizer_by_cfg(model, cfg)
    return {
        name: module.num_bits
        for name, module in model.named_modules()
        if isinstance(module, TensorQuantizer) and module.is_enabled
    }


def _apply(cfg, counterparts=COUNTERPARTS, names=ALL_NAMES):
    """Translate ``cfg`` and return the names of the quantizers it enables."""
    translated = translate_quant_cfg_to_megatron([DISABLE_ALL, *cfg], counterparts)
    return set(_formats(translated, names))


def _entry(glob, **kwargs):
    return {"quantizer_name": glob, "cfg": FP8, **kwargs}


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        pytest.param([_entry("*lm_head*")], _names("output_layer", LINEAR), id="rename"),
        pytest.param(
            [_entry("*[qkvo]_proj*weight_quantizer")],
            _names(QKV, LINEAR[:1]) | _names(PROJ, LINEAR[:1]),
            id="fused_qkv_and_glob_class",
        ),
        pytest.param(
            [_entry("*layers.1.self_attn*weight_quantizer")],
            _names(QKV, LINEAR[:1], (1,)) | _names(PROJ, LINEAR[:1], (1,)),
            id="layer_index",
        ),
        pytest.param(
            [_entry("*self_attn*[kv]_bmm_quantizer")], _names(ATTN, KV[1:]), id="kv_cache"
        ),
        pytest.param(
            [_entry("*experts*gate_proj*"), _entry("*experts*up_proj*")],
            _names(FC1, LINEAR),
            id="fused_pieces_selected_by_separate_entries",
        ),
        pytest.param(
            [_entry("*mlp.experts*weight_quantizer"), _entry("*linear_proj*weight_quantizer")],
            _names(FC1, LINEAR[:1]) | _names(FC2, LINEAR[:1]) | _names(PROJ, LINEAR[:1]),
            id="already_matching_or_megatron_spelled",
        ),
        pytest.param(
            [_entry("*experts.[0-9]*.down_proj*")], _names(FC2, LINEAR), id="all_experts_by_class"
        ),
        pytest.param(
            [_entry("*experts.2.down_proj*"), _entry("*layers.0.mlp.experts.[01].down_proj*")],
            _names(FC2, LINEAR, (0,)) | _names(FC2.replace("{e}", "2"), LINEAR, (1,)),
            id="experts_by_index",
        ),
        # A piece configured alone is fine when a later entry settles the fused module as a whole.
        pytest.param([_entry("*q_proj*"), DISABLE_ALL], set(), id="piece_then_disable_all"),
        pytest.param(
            [_entry("*q_proj*"), {"quantizer_name": "*linear_qkv*", "enable": False}],
            set(),
            id="piece_then_disable_the_megatron_module",
        ),
        pytest.param(
            [_entry("*q_proj*"), _entry("*linear_qkv*")],
            _names(QKV, LINEAR),
            id="piece_then_configure_the_megatron_module",
        ),
    ],
)
def test_translated_entries_select_the_megatron_quantizers(entries, expected):
    assert _apply(entries) == expected


def test_entries_that_already_match_are_kept_unchanged():
    cfg = [
        DISABLE_ALL,
        _entry("*weight_quantizer"),
        _entry("*linear_proj*input_quantizer"),
        # Selects by class, not by name, so its transformers-spelled glob must not be translated.
        {"parent_class": "nn.Linear", "quantizer_name": "*lm_head*", "enable": False},
    ]
    assert translate_quant_cfg_to_megatron(cfg, COUNTERPARTS) == normalize_quant_cfg_list(cfg)


def test_an_entry_adds_one_glob_per_quantizer_shape_not_per_layer():
    counterparts = quantizer_counterparts(_weights(QWEN3_MOE, layers=range(48)))
    translated = translate_quant_cfg_to_megatron([_entry("*[qkv]_proj*")], counterparts)
    assert [entry["quantizer_name"] for entry in translated[1:]] == [
        f"decoder.layers.*.self_attention.linear_qkv.{suffix}" for suffix in LINEAR
    ]


def test_globs_do_not_reach_quantizers_of_another_shape():
    # A ``*`` spans dots, so ``decoder.layers.*.mlp.linear_fc1...`` would also select the MLP that
    # GLM-style hybrids nest one level deeper, which the entry does not name.
    counterparts = quantizer_counterparts(
        _weights(
            [
                (
                    "decoder.layers.{l}.mlp.linear_fc1.weight",
                    ("model.layers.{l}.mlp.up_proj.weight",),
                ),
                (
                    "decoder.layers.{l}.inner_layer.mlp.linear_fc1.weight",
                    ("model.layers.{l}.block.ffn.up_proj.weight",),
                ),
            ]
        )
    )
    dense = _names("decoder.layers.{l}.mlp.linear_fc1", LINEAR[:1])
    assert _apply([_entry("*.mlp.up_proj.weight_quantizer")], counterparts, counterparts) == dense


def test_indices_number_the_layers_and_experts_of_the_whole_model():
    # This rank holds the model's layers 2 and 3 as its local layers 0 and 1, and its experts 3 to 5
    # as its local experts 0 to 2.
    counterparts = quantizer_counterparts(_weights(QWEN3_MOE, offset=2, expert_offset=3))
    entries = [_entry("*layers.3.self_attn*weight_quantizer"), _entry("*layers.3.*input_quantizer")]
    inputs = LINEAR[1:2]
    assert _apply(entries, counterparts) == (
        _names(QKV, LINEAR[:1] + inputs, (1,))
        | _names(PROJ, LINEAR[:1] + inputs, (1,))
        | _names(FC1, inputs, (1,))
        | _names(FC2, inputs, (1,))
    )
    # Layer 1 and expert 0 live on other ranks, so their local namesakes must stay untouched.
    assert (
        _apply([_entry("*layers.1.*weight_quantizer"), _entry("*experts.0.*")], counterparts)
        == set()
    )
    # Megatron-Core names number them as the whole model does, too.
    megatron_spelled = [
        _entry("decoder.layers.2.*linear_proj.output_quantizer"),
        _entry("*local_experts.4.linear_fc2*"),
    ]
    assert _apply(megatron_spelled, counterparts) == (
        {"decoder.layers.0.self_attention.linear_proj.output_quantizer"}
        | _names(FC2.replace("{e}", "1"), LINEAR)
    )


@pytest.mark.parametrize("rows", [GROUPED_PACKED, SEQUENTIAL_PACKED], ids=["grouped", "sequential"])
def test_packed_experts_parameter_maps_onto_either_experts_layout(rows):
    counterparts = quantizer_counterparts(_weights(rows))
    weights = {name for name in counterparts if "fc1.weight_quantizer" in name}
    assert len(weights) == len(LAYERS) * EXPERTS
    assert _apply([_entry("*gate_up_proj_weight_quantizer")], counterparts, counterparts) == weights
    assert _apply([_entry("*gate_up_proj_weight_quantizers.1")], counterparts, counterparts) == {
        name
        for name in weights
        if name.endswith("weight_quantizer.1") or ".local_experts.1." in name
    }
    # Transformers gives the fused parameter no output quantizer; Megatron's still pairs.
    outputs = {f"{name.partition('.weight_quantizer')[0]}.output_quantizer" for name in weights}
    assert unpaired_quantizers(outputs, counterparts) == []
    assert _apply([_entry("*gate_up_proj_output_quantizer")], counterparts, counterparts) == outputs


@pytest.mark.parametrize(
    ("entries", "megatron_quantizer"),
    [
        ([_entry("*experts*gate_proj*")], "linear_fc1"),
        ([_entry("*q_proj*"), _entry("*k_proj*")], "linear_qkv"),
        ([_entry("*"), {"quantizer_name": "*v_proj*", "enable": False}], "linear_qkv"),
        # One grouped input quantizer serves all of the module's experts.
        ([_entry("*experts.gate_up_proj_input_quantizers.0")], "linear_fc1.input_quantizer"),
    ],
    ids=["gate_without_up", "q_k_without_v", "v_disabled", "one_expert_of_a_shared_quantizer"],
)
def test_entries_a_megatron_quantizer_cannot_express_raise(entries, megatron_quantizer):
    counterparts = COUNTERPARTS | quantizer_counterparts(_weights(GROUPED_PACKED))
    with pytest.raises(ValueError, match=megatron_quantizer):
        translate_quant_cfg_to_megatron([DISABLE_ALL, *entries], counterparts)


def test_gated_delta_net_gates_do_not_decide_the_fused_in_proj():
    in_proj = _names(f"{_MEGATRON}.self_attention.in_proj", LINEAR[:1], (0, 1, 2))

    def quantized(*entries):
        return _apply(entries, QWEN3_5_MOE, QWEN3_5_MOE)

    # The usual recipe: quantize everything, exclude the gates (Megatron fuses them into ``in_proj``).
    exclude_gates = {"quantizer_name": "*linear_attn.in_proj_[ab]*", "enable": False}
    assert in_proj <= quantized(_entry("*weight_quantizer"), exclude_gates)
    assert quantized(_entry("*linear_attn.in_proj_[ab]*")) == set()
    # The GatedDeltaNet state quantizers sit on the module owning ``in_proj`` in both frameworks.
    assert quantized(_entry("*linear_attn.gdn_state_quantizer")) == _names(
        f"{_MEGATRON}.self_attention", ("gdn_state_quantizer",), (0, 1, 2)
    )


def test_mtp_layers_follow_their_transformers_names():
    # NemotronH nests a block of layers in each MTP layer; transformers numbers them flat.
    block = "mtp.layers.0.mtp_model_layer.layers.{i}.mlp.experts.linear_fc1.weight{{e}}"
    counterparts = quantizer_counterparts(
        _weights(
            [
                (
                    "decoder.layers.{l}.mlp.experts.linear_fc1.weight{e}",
                    ("backbone.layers.{l}.mixer.experts.{e}.up_proj.weight",),
                ),
                *(
                    (block.format(i=i), (f"mtp.layers.{i}.mixer.experts.{{e}}.up_proj.weight",))
                    for i in (0, 1)
                ),
            ]
        )
    )
    experts = {name for name in counterparts if "weight_quantizer" in name}
    assert (
        _apply([_entry("*mixer.experts.*weight_quantizer")], counterparts, counterparts) == experts
    )
    assert _apply([_entry("*mtp.layers.1.*weight_quantizer")], counterparts, counterparts) == {
        name for name in experts if name.startswith("mtp.layers.0.mtp_model_layer.layers.1.")
    }


def test_unpaired_quantizers_are_the_ones_no_weight_pairs():
    names = [*COUNTERPARTS, "decoder.layers.0.mlp.router.weight_quantizer"]
    sequential = "decoder.layers.0.self_attention.linear_proj.weight_quantizer.1"
    assert unpaired_quantizers([*names, sequential], COUNTERPARTS) == [names[-1]]


# The W4A4 NVFP4 / FP8-attention Qwen3.6-MoE recipe written with transformers module names only.
# Megatron fuses the four GatedDeltaNet ``in_proj_*`` modules, so it treats them alike.
QWEN3_6_MOE_TRANSFORMERS_RECIPE = """\
# modelopt-schema: modelopt.recipe.config.ModelOptPTQRecipe
imports:
  base_disable_all: configs/ptq/units/base_disable_all
  fp8: configs/numerics/fp8
  kv_fp8_cast: configs/ptq/units/kv_fp8_cast
  nvfp4: configs/numerics/nvfp4
metadata:
  description: Qwen3.6-MoE W4A4 NVFP4 with FP8 attention, written with transformers module names.
quantize:
  algorithm: max
  quant_cfg:
    - $import: base_disable_all
    - {quantizer_name: '*mlp.experts*weight_quantizer', cfg: {$import: nvfp4}}
    - {quantizer_name: '*mlp.experts*input_quantizer', cfg: {$import: nvfp4}}
    - {quantizer_name: '*mlp.shared_expert.*weight_quantizer', cfg: {$import: nvfp4}}
    - {quantizer_name: '*mlp.shared_expert.*input_quantizer', cfg: {$import: nvfp4}}
    - {quantizer_name: '*self_attn*weight_quantizer', cfg: {$import: fp8}}
    - {quantizer_name: '*self_attn*input_quantizer', cfg: {$import: fp8}}
    - {quantizer_name: '*linear_attn.in_proj*weight_quantizer', cfg: {$import: fp8}}
    - {quantizer_name: '*linear_attn.in_proj*input_quantizer', cfg: {$import: fp8}}
    - {quantizer_name: '*linear_attn.out_proj*weight_quantizer', cfg: {$import: fp8}}
    - {quantizer_name: '*linear_attn.out_proj*input_quantizer', cfg: {$import: fp8}}
    - $import: kv_fp8_cast
    - {quantizer_name: '*lm_head*', enable: false}
    - {quantizer_name: '*mlp.gate.*', enable: false}
    - {quantizer_name: '*mlp.shared_expert_gate.*', enable: false}
    - {quantizer_name: '*linear_attn.conv1d*', enable: false}
    - {quantizer_name: '*mtp*', enable: false}
    - {quantizer_name: '*lm_head.weight_quantizer', cfg: {$import: nvfp4}}
    - {quantizer_name: '*lm_head.input_quantizer', cfg: {$import: nvfp4}}
"""


def test_transformers_form_of_the_mcore_recipe_quantizes_the_same_modules(tmp_path):
    native = load_recipe("model_type/qwen3_6_moe/ptq/w4a4_nvfp4-fp8_attn-kv_fp8_cast_mcore")
    recipe_path = tmp_path / "w4a4_nvfp4-fp8_attn-kv_fp8_cast.yaml"
    recipe_path.write_text(QWEN3_6_MOE_TRANSFORMERS_RECIPE)

    def translate(recipe):
        return translate_quant_cfg_to_megatron(recipe.quantize.quant_cfg, QWEN3_5_MOE)

    expected = _formats(native.quantize.quant_cfg, QWEN3_5_MOE)
    assert _formats(translate(load_recipe(recipe_path)), QWEN3_5_MOE) == expected
    # Translating the Megatron-spelled recipe must not change it: the transformers-named
    # exclusions it imports (``in_proj_a``/``in_proj_b``) must not reach its fused ``in_proj``.
    assert _formats(translate(native), QWEN3_5_MOE) == expected

    # The comparison is not vacuous: NVFP4 on experts and the output layer, FP8 on both attentions.
    nvfp4, fp8, layer = (2, 1), (4, 3), "language_model.decoder.layers"
    assert expected["language_model.output_layer.weight_quantizer"] == nvfp4
    assert expected[f"{layer}.3.mlp.experts.linear_fc1.weight_quantizer.0"] == nvfp4
    assert expected[f"{layer}.0.self_attention.in_proj.weight_quantizer"] == fp8
    assert expected[f"{layer}.3.self_attention.linear_qkv.weight_quantizer"] == fp8
