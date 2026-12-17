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

from copy import deepcopy
from functools import partial

import pytest
import torch
import torch.nn as nn
import yaml

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq
from modelopt.recipe import load_recipe
from modelopt.torch.export.plugins.vllm_fakequant_megatron_checks import (
    get_state_export_recipe,
    resolve_state_export_recipe,
)
from modelopt.torch.quantization.config import QuantizerCfgEntry
from modelopt.torch.quantization.nn import QuantModuleRegistry
from modelopt.torch.quantization.plugins import gated_delta_net
from modelopt.torch.quantization.plugins.gated_delta_net import GatedDeltaNetStateQuantMixin
from modelopt.torch.quantization.plugins.kda import KimiDeltaAttentionStateQuantMixin
from modelopt.torch.quantization.plugins.linear_attention import validate_state_recipe

GDN_STATE_FP8_DYNAMIC = {"num_bits": (4, 3), "axis": (0, 1), "type": "dynamic"}


def chunk_gated_delta_rule(q, k, v, g, beta, **kwargs):
    """CPU stand-in for the optional FLA kernel."""
    return q + k + v, None


@pytest.fixture(autouse=True)
def mock_fla_kernel(monkeypatch):
    monkeypatch.setattr(
        gated_delta_net, "_fla_chunk_gated_delta_rule", lambda: chunk_gated_delta_rule
    )


class TinyGatedDeltaNet(nn.Module):
    """A module that, like Megatron-Core's GatedDeltaNet, calls ``self.gated_delta_rule``."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.gated_delta_rule = chunk_gated_delta_rule

    def forward(self, x):
        out, _ = self.gated_delta_rule(x, x, x, x[..., 0], x[..., 0])
        return self.proj(out)


@QuantModuleRegistry.register({TinyGatedDeltaNet: "TinyGatedDeltaNet"})
class _QuantTinyGatedDeltaNet(GatedDeltaNetStateQuantMixin):
    def forward(self, x):
        gated_delta_rule = self.gated_delta_rule
        self.gated_delta_rule = lambda *a, **kw: self._state_quantized_chunk_gated_delta_rule(
            gated_delta_rule, *a, **kw
        )
        try:
            return super().forward(x)
        finally:
            self.gated_delta_rule = gated_delta_rule


GDN_W_FP8_DYNAMIC = {"num_bits": (4, 3), "axis": (0, 1, 2), "type": "dynamic"}


def quant_cfg(state=True, w=False):
    entries = [{"quantizer_name": "*", "enable": False}]
    if state:
        entries.append({"quantizer_name": "*gdn_state_quantizer", "cfg": GDN_STATE_FP8_DYNAMIC})
    if w:
        entries.append({"quantizer_name": "*gdn_w_quantizer", "cfg": GDN_W_FP8_DYNAMIC})
    return {"quant_cfg": entries, "algorithm": "max"}


@pytest.mark.parametrize(
    "attributes",
    [
        {"num_bits": (4, 3), "axis": (0, 1)},  # static
        {"num_bits": (4, 3), "type": "dynamic"},  # per tensor
        {"num_bits": 8, "axis": (0, 1), "type": "dynamic"},  # int8
        {"num_bits": (4, 3), "type": "dynamic", "block_sizes": {-1: 16}},  # blockwise
    ],
)
def test_validate_state_quantizer_rejects_unsupported(attributes):
    with pytest.raises(ValueError, match="supports only"):
        mtq.quantize(
            TinyGatedDeltaNet(),
            {
                "quant_cfg": [
                    {"quantizer_name": "*", "enable": False},
                    {"quantizer_name": "*gdn_state_quantizer", "cfg": attributes},
                ],
                "algorithm": None,
            },
        )


def test_dynamic_export_removes_linear_attention_attributes():
    model = _QuantTinyGatedDeltaNet.convert(TinyGatedDeltaNet())
    model.export()
    assert type(model) is TinyGatedDeltaNet
    for name in ("gdn_state_quantizer", "gdn_w_quantizer"):
        assert not hasattr(model, name)


def test_disabled_state_quantizer_calls_original_kernel():
    model = TinyGatedDeltaNet()
    x = torch.randn(2, 8, 3, 4)
    expected = model(x)

    disable_all = {"quant_cfg": [{"quantizer_name": "*", "enable": False}], "algorithm": "max"}
    mtq.quantize(model, disable_all, lambda m: m(x))

    assert isinstance(model, _QuantTinyGatedDeltaNet)
    assert not model.gdn_state_quantizer.is_enabled and not model.gdn_w_quantizer.is_enabled
    assert torch.equal(model(x), expected)
    assert model.gated_delta_rule is chunk_gated_delta_rule, "the kernel swap must be undone"


@pytest.mark.parametrize("partial_kernel", [False, True])
def test_enabled_state_quantizer_uses_state_qdq_kernel(monkeypatch, partial_kernel):
    calls = []

    def fake_state_qdq_kernel(*args, **kwargs):
        calls.append(kwargs)
        return chunk_gated_delta_rule(*args)

    monkeypatch.setattr(
        gated_delta_net, "_state_qdq_chunk_gated_delta_rule", lambda: fake_state_qdq_kernel
    )
    model = TinyGatedDeltaNet()
    if partial_kernel:
        model.gated_delta_rule = partial(chunk_gated_delta_rule, output_final_state=True)
    x = torch.randn(2, 8, 3, 4)
    mtq.quantize(model, quant_cfg(), lambda m: m(x))

    model(x)
    assert calls and calls[-1] == {
        "chunk_size": 64,
        "state_qdq": 1,
        "state_qdq_block_v": 64,
        "w_quantizer": None,
        **({"output_final_state": True} if partial_kernel else {}),
    }

    # An unrelated callable must not pass validation merely by copying the FLA name.
    model.gated_delta_rule = lambda *a, **kw: chunk_gated_delta_rule(*a, **kw)
    model.gated_delta_rule.__name__ = "chunk_gated_delta_rule"
    with pytest.raises(NotImplementedError, match="supports only FLA"):
        model(x)


@pytest.mark.parametrize("state", [False, True])
def test_w_quantizer_is_passed_to_the_kernel(monkeypatch, state):
    """``*gdn_w_quantizer`` in the config hands the module's TensorQuantizer to the kernel, with
    or without the state quantizer."""
    calls = []

    def fake_state_qdq_kernel(*args, **kwargs):
        calls.append(kwargs)
        return chunk_gated_delta_rule(*args)

    monkeypatch.setattr(
        gated_delta_net, "_state_qdq_chunk_gated_delta_rule", lambda: fake_state_qdq_kernel
    )
    model = TinyGatedDeltaNet()
    x = torch.randn(2, 8, 3, 4)
    mtq.quantize(model, quant_cfg(state=state, w=True), lambda m: m(x))
    assert model.gdn_w_quantizer.is_enabled and model.gdn_state_quantizer.is_enabled == state

    model(x)
    assert calls[-1]["state_qdq"] == int(state)
    assert calls[-1]["w_quantizer"] is model.gdn_w_quantizer

    # The w quantizer really quantizes: 256 random values per token collapse onto the E4M3 grid,
    # which has at most 127 distinct magnitudes per (row-specific) scale.
    w = torch.randn(1, 1, 1, 256)
    quantized = model.gdn_w_quantizer(w)
    assert not torch.equal(quantized, w)
    assert torch.unique(quantized.abs()).numel() <= 127 < torch.unique(w.abs()).numel()


@pytest.mark.parametrize("site", ["state", "w"])
@pytest.mark.parametrize(
    "overrides",
    [{"pass_through_bwd": False}, {"type": "static"}, {"fake_quant": False}, {"rotate": True}],
)
def test_unsupported_quantizer_fails_during_conversion(site, overrides):
    cfg = quant_cfg(state=site == "state", w=site == "w")
    cfg = deepcopy(cfg)
    cfg["quant_cfg"][-1]["cfg"].update(overrides)
    with pytest.raises(ValueError, match="supports only"):
        mtq.quantize(TinyGatedDeltaNet(), cfg)


@pytest.mark.parametrize("axis", [None, (0, 1), (0, 1, 2)])
def test_w_grouping_is_preserved_during_conversion(axis):
    cfg = deepcopy(quant_cfg(state=False, w=True))
    cfg["algorithm"] = None
    cfg["quant_cfg"][-1]["cfg"]["axis"] = axis
    model = mtq.quantize(TinyGatedDeltaNet(), cfg)
    assert model.gdn_w_quantizer.axis == axis


@pytest.mark.parametrize(("state", "w"), [(True, False), (False, True), (True, True)])
def test_quantizer_roundtrip_and_hybrid_selection(tmp_path, state, w):
    model = nn.Sequential(TinyGatedDeltaNet(), nn.Linear(4, 4))
    cfg = quant_cfg(state=state, w=w)
    cfg["algorithm"] = None
    mtq.quantize(model, cfg)
    if w:
        # Save the actual quantizer settings, including edits after conversion.
        model[0].gdn_w_quantizer.axis = None
    path = tmp_path / "gdn.pth"
    mto.save(model, path)
    restored = nn.Sequential(TinyGatedDeltaNet(), nn.Linear(4, 4))
    mto.restore(restored, path)
    for name, enabled in (("gdn_state_quantizer", state), ("gdn_w_quantizer", w)):
        original = getattr(model[0], name)
        quantizer = getattr(restored[0], name)
        assert quantizer.is_enabled == enabled
        assert quantizer.axis == original.axis
        assert quantizer.num_bits == original.num_bits
        assert quantizer._dynamic == original._dynamic
        assert not hasattr(restored[1], name)


def test_quant_cfg_refinement_updates_and_validates_existing_quantized_module():
    cfg = quant_cfg()
    cfg["algorithm"] = None
    model = mtq.quantize(TinyGatedDeltaNet(), cfg)
    assert model.gdn_state_quantizer.is_enabled
    assert not model.gdn_w_quantizer.is_enabled

    cfg = quant_cfg(state=False, w=True)
    cfg["algorithm"] = None
    mtq.quantize(model, cfg)
    assert not model.gdn_state_quantizer.is_enabled
    assert model.gdn_w_quantizer.is_enabled

    cfg = deepcopy(cfg)
    cfg["quant_cfg"][-1]["cfg"]["pass_through_bwd"] = False
    with pytest.raises(ValueError, match="supports only"):
        mtq.quantize(model, cfg)


def test_restore_legacy_gdn_without_new_quantizer_handles():
    config = {"quant_cfg": [{"quantizer_name": "*", "enable": False}], "algorithm": None}
    model = mtq.quantize(TinyGatedDeltaNet(), config)
    state = mto.modelopt_state(model)
    for _, mode_state in state["modelopt_state_dict"]:
        assert "linear_attention" not in mode_state["config"]
        metadata = mode_state["metadata"]
        assert "linear_attention" not in metadata
        for name in ("gdn_state_quantizer", "gdn_w_quantizer"):
            metadata["quantizer_state"].pop(name, None)
    restored = TinyGatedDeltaNet()
    mto.restore_from_modelopt_state(restored, state)
    restored.load_state_dict(model.state_dict())
    x = torch.randn(2, 8, 3, 4)
    torch.testing.assert_close(restored(x), model(x))
    assert not restored.gdn_state_quantizer.is_enabled
    assert not restored.gdn_w_quantizer.is_enabled


def test_standard_projection_recipe_leaves_gdn_emulation_disabled():
    model = mtq.quantize(
        TinyGatedDeltaNet(), mtq.FP8_DEFAULT_CFG, lambda m: m(torch.randn(2, 8, 3, 4))
    )
    assert not model.gdn_state_quantizer.is_enabled
    assert not model.gdn_w_quantizer.is_enabled


class TinyKimiDeltaAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)


@QuantModuleRegistry.register({TinyKimiDeltaAttention: "TinyKimiDeltaAttention"})
class _QuantTinyKimiDeltaAttention(KimiDeltaAttentionStateQuantMixin):
    pass


@pytest.mark.parametrize(
    ("family", "owner"), [("gdn", TinyGatedDeltaNet), ("kda", TinyKimiDeltaAttention)]
)
@pytest.mark.parametrize("rounding", ["rne_norm", "zbsr"])
def test_fp4_state_round_trip(tmp_path, family, owner, rounding):
    config = load_recipe(f"general/ptq/{family}_state_e2m1_k128_{rounding}").quantize
    model = mtq.quantize(nn.Sequential(owner(), owner()), config)
    path = tmp_path / "state.pth"
    mto.save(model, path)
    restored = nn.Sequential(owner(), owner())
    mto.restore(restored, path)
    assert len(validate_state_recipe(restored, config)) == 2
    for layer in restored:
        handle = getattr(layer, f"{family}_state_quantizer")
        assert handle.maxbound == 6 and handle.block_sizes == {-1: 128}
        assert layer.linear_attention_config.rounding == rounding
        assert not layer.proj.weight_quantizer.is_enabled
    handle.disable()
    with pytest.raises(ValueError, match="state quantizer"):
        validate_state_recipe(restored, config)


def test_fp4_state_recipe_matches_full_paths():
    config = load_recipe("general/ptq/gdn_state_e2m1_k128_rne_norm").quantize
    config.quant_cfg[-1].quantizer_name = "*.gdn_state_quantizer"
    model = mtq.quantize(nn.Sequential(TinyGatedDeltaNet(), TinyGatedDeltaNet()), config)
    assert len(validate_state_recipe(model, config)) == 2
    config.quant_cfg[-1].quantizer_name = "0.gdn_state_quantizer"
    with pytest.raises(ValueError, match="state quantizer on 1"):
        validate_state_recipe(model, config)


def test_fp4_state_recipe_matches_parent_class():
    config = load_recipe("general/ptq/gdn_state_e2m1_k128_rne_norm").quantize
    config.quant_cfg.append(
        QuantizerCfgEntry(
            quantizer_name="*state_quantizer", parent_class="TinyKimiDeltaAttention", enable=False
        )
    )
    model = mtq.quantize(nn.Sequential(TinyGatedDeltaNet()), config)
    assert validate_state_recipe(model, config) == {model[0].gdn_state_quantizer}
    config.quant_cfg[-1].parent_class = "TinyGatedDeltaNet"
    with pytest.raises(ValueError, match="state quantizer on 0"):
        validate_state_recipe(model, config)


@pytest.mark.parametrize("by_parent", [True, False])
def test_fp4_state_recipe_selects_one_family(by_parent):
    config = load_recipe("general/ptq/gdn_state_e2m1_k128_rne_norm").quantize
    rule = config.quant_cfg[-1]
    rule.quantizer_name = "*state_quantizer" if by_parent else "0.*state_quantizer"
    if by_parent:
        rule.parent_class = "TinyGatedDeltaNet"
    config.linear_attention[0].module_name = "0"
    model = mtq.quantize(nn.Sequential(TinyGatedDeltaNet(), TinyKimiDeltaAttention()), config)
    assert model[0].gdn_state_quantizer.is_enabled
    assert not model[1].kda_state_quantizer.is_enabled


@pytest.mark.parametrize(
    "pattern",
    [
        "*.gdn_state_quantizer",
        "0.gdn_state_quantizer",
        "*gdn*quantizer",
        "*layers.1*gdn_state_quantizer",
        "*layers.1*state_quantizer",
    ],
)
def test_fp4_state_requires_matching_family(pattern):
    config = load_recipe("general/ptq/gdn_state_e2m1_k128_rne_norm").quantize
    config.quant_cfg[-1].quantizer_name = pattern
    with pytest.raises(RuntimeError, match="gdn_state_quantizer"):
        mtq.quantize(TinyKimiDeltaAttention(), config)


def test_fp4_state_rejects_selector_without_matching_layer():
    config = load_recipe("general/ptq/gdn_state_e2m1_k128_rne_norm").quantize
    config.quant_cfg[-1].quantizer_name = "9.*state_quantizer"
    with pytest.raises(RuntimeError, match="state_quantizer"):
        mtq.quantize(nn.Sequential(TinyKimiDeltaAttention()), config)


def test_fp4_state_requires_each_parent_class():
    config = load_recipe("general/ptq/gdn_state_e2m1_k128_rne_norm").quantize
    rule = config.quant_cfg[-1]
    rule.quantizer_name = "*state_quantizer"
    rule.parent_class = "TinyGatedDeltaNet"
    config.quant_cfg.append(rule.model_copy(update={"parent_class": "TinyKimiDeltaAttention"}))
    with pytest.raises(RuntimeError, match="TinyKimiDeltaAttention"):
        mtq.quantize(TinyGatedDeltaNet(), config)


def _check_fp4_selectors_across_ranks(rank, size):
    config = load_recipe("general/ptq/gdn_state_e2m1_k128_rne_norm").quantize
    rule = config.quant_cfg[-1]
    rule.quantizer_name = "0.gdn_state_quantizer"
    config.quant_cfg.append(rule.model_copy(update={"quantizer_name": "1.*state_quantizer"}))

    # Each stage satisfies a different selector. Both ranks must reject a typo on either stage.
    stage = nn.ModuleDict({str(rank): TinyGatedDeltaNet()})
    model = mtq.quantize(stage, config)
    assert model[str(rank)].gdn_state_quantizer.is_enabled
    config.quant_cfg[-1].quantizer_name = "9.*state_quantizer"
    with pytest.raises(RuntimeError, match=r"9\.\*state_quantizer"):
        mtq.quantize(nn.ModuleDict({str(rank): TinyGatedDeltaNet()}), config)


def test_fp4_state_selectors_across_ranks(cpu_dist_workers):
    cpu_dist_workers.run(_check_fp4_selectors_across_ranks)


def test_explicit_default_policy_round_trip():
    config = {
        "quant_cfg": [{"quantizer_name": "*", "enable": False}],
        "linear_attention": [{"module_name": "*", "cfg": {}}],
        "algorithm": None,
    }
    model = mtq.quantize(TinyGatedDeltaNet(), config)
    state = mto.modelopt_state(model)
    restored = TinyGatedDeltaNet()
    mto.restore_from_modelopt_state(restored, state)
    assert restored.linear_attention_config == model.linear_attention_config
    assert not restored.gdn_state_quantizer.is_enabled


@pytest.mark.parametrize(
    ("family", "base"), [("gdn", "GatedDeltaNet2Attention"), ("kda", "KimiGatedDeltaNetAttention")]
)
def test_fp4_rejects_partial_coverage(family, base):
    owner = TinyGatedDeltaNet if family == "gdn" else TinyKimiDeltaAttention
    unsupported = type("UnknownHybrid", (type(base, (nn.Module,), {}),), {})()
    config = load_recipe(f"general/ptq/{family}_state_e2m1_k128_zbsr").quantize
    with pytest.raises(RuntimeError, match=f"{family}_state_quantizer"):
        mtq.quantize(nn.Sequential(owner(), unsupported), config)
    wrong = TinyKimiDeltaAttention if family == "gdn" else TinyGatedDeltaNet
    with pytest.raises(RuntimeError, match=f"{family}_state_quantizer"):
        mtq.quantize(wrong(), config)


def test_legacy_normalized_state_checkpoint():
    config = load_recipe("general/ptq/gdn_state_e2m1_k128_rne_norm").quantize
    original = mtq.quantize(nn.Sequential(TinyGatedDeltaNet()), config)
    saved = mto.modelopt_state(original)
    # Calibration modes save a second copy of the per-layer metadata,
    # but only the quantize mode stores the recipe.
    modes = dict(saved["modelopt_state_dict"])
    policies = [modes["quantize"]["config"]["linear_attention"][0]["cfg"]]
    policies.extend(mode["metadata"]["linear_attention"]["0"] for mode in modes.values())
    for policy in policies:
        policy["experimental_state_format"] = policy.pop("state_format")
        policy.update(state_block_v=64, replay_window=1, solve={"method": "exact"})
    restored = nn.Sequential(TinyGatedDeltaNet())
    mto.restore_from_modelopt_state(restored, saved)
    assert len(validate_state_recipe(restored, config)) == 1


@pytest.mark.parametrize("family", ["gdn", "kda"])
@pytest.mark.parametrize("rounding", ["rne_norm", "zbsr"])
def test_fp4_export_preserves_policy(tmp_path, family, rounding):
    owner = TinyKimiDeltaAttention if family == "kda" else TinyGatedDeltaNet
    config = load_recipe(f"general/ptq/{family}_state_e2m1_k128_{rounding}").quantize
    model = mtq.quantize(nn.Sequential(owner(), owner()), config)
    path = tmp_path / "linear_attention_recipe.yaml"
    path.write_text(get_state_export_recipe(model, kimi_linear=family == "kda"))
    assert resolve_state_export_recipe(path) == f"general/ptq/{family}_state_e2m1_k128_{rounding}"
    restored = mtq.quantize(owner(), load_recipe(str(path)).quantize)
    assert restored.linear_attention_config == config.linear_attention[0].cfg
    assert restored._linear_attn_state.is_enabled
    assert restored._linear_attn_state.block_sizes == {-1: 128}
    model[0].proj.weight_quantizer.enable()
    with pytest.raises(ValueError, match="weight_quantizer"):
        get_state_export_recipe(model, kimi_linear=family == "kda")
    model[0].proj.weight_quantizer.disable()
    model[1]._linear_attn_state.disable()
    with pytest.raises(ValueError, match="state quantizer"):
        get_state_export_recipe(model, kimi_linear=family == "kda")


@pytest.mark.parametrize("algorithm", [None, "max"])
def test_state_sidecar_rejects_implicit_and_explicit_calibration(tmp_path, algorithm):
    config = load_recipe("general/ptq/gdn_state_e2m1_k128_rne_norm").quantize
    model = mtq.quantize(TinyGatedDeltaNet(), config)
    data = yaml.safe_load(get_state_export_recipe(model, kimi_linear=False))
    if algorithm is None:
        del data["quantize"]["algorithm"]
    else:
        data["quantize"]["algorithm"] = algorithm
    path = tmp_path / "linear_attention_recipe.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="state-only FP4"):
        resolve_state_export_recipe(path)
