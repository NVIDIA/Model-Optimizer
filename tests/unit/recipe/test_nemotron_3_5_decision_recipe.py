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

"""Placement test for the NVIDIA Nemotron 3.5 Decision 8B NVFP4 / FP8 layer-band recipe.

The recipe makes NVFP4 W4A4 the default for every decoder projection and overrides bands of
layers to FP8 W8A8 with wildcards, so a mistyped glob would silently leave a projection in NVFP4.
This test applies the recipe to a tiny stand-in with the checkpoint's module names (34 decoder
layers) and checks the effective format of every weight and input quantizer, plus that the
embeddings, ``lm_head`` and the KV cache stay unquantized. It mirrors the 139 NVFP4 / 99 FP8
split of ``nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4``.
"""

import pytest
import torch.nn as nn

import modelopt.torch.quantization as mtq
from modelopt.recipe import load_recipe
from modelopt.torch.quantization.nn import QuantModule, QuantModuleRegistry, TensorQuantizer

RECIPE = "models/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/qad/nvfp4_fp8_layer_bands-kv_none"

_H = 32
_NUM_LAYERS = 34
_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
_MLP = ("gate_proj", "up_proj", "down_proj")

# FP8 bands of the released checkpoint.
_FP8_ALL = set(range(4))
_FP8_ATTN = set(range(4, 19)) | {22, 25}
_FP8_MLP = {33}


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        for name in _ATTN:
            setattr(self, name, nn.Linear(_H, _H, bias=False))


class _QuantAttention(QuantModule):
    """The KV quantizers ``register_hf_attentions_on_the_fly`` installs on a real checkpoint."""

    def _setup(self):
        self.k_bmm_quantizer = TensorQuantizer()
        self.v_bmm_quantizer = TensorQuantizer()


class _MLPBlock(nn.Module):
    def __init__(self):
        super().__init__()
        for name in _MLP:
            setattr(self, name, nn.Linear(_H, _H, bias=False))


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attention()
        self.mlp = _MLPBlock()


class _DecisionModel(nn.Module):
    """Tiny stand-in with the Nemotron 3.5 Decision 8B module names."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(64, _H)
        self.model.layers = nn.ModuleList([_Layer() for _ in range(_NUM_LAYERS)])
        self.lm_head = nn.Linear(_H, 64, bias=False)


@pytest.fixture(autouse=True)
def _register_kv_attention():
    mtq.register(original_cls=_Attention, quantized_cls=_QuantAttention)
    yield
    if QuantModuleRegistry.get(_Attention) is not None:
        mtq.unregister(_Attention)


def _is_fp8(quantizer):
    return quantizer.is_enabled and quantizer.num_bits == (4, 3) and not quantizer.block_sizes


def _is_nvfp4(quantizer):
    return (
        quantizer.is_enabled
        and quantizer.num_bits == (2, 1)
        and quantizer.block_sizes is not None
        and quantizer.block_sizes[-1] == 16
    )


def _expected_fp8(layer_idx, block):
    if layer_idx in _FP8_ALL:
        return True
    if block == "self_attn":
        return layer_idx in _FP8_ATTN
    return layer_idx in _FP8_MLP


def test_nemotron_3_5_decision_recipe_layer_bands():
    model = _DecisionModel()
    config = load_recipe(RECIPE).quantize.model_dump()
    # Max calibration is covered elsewhere; this test asserts quantizer placement only.
    config["algorithm"] = None
    mtq.quantize(model, config)

    counts = {"fp8": 0, "nvfp4": 0}
    for idx, layer in enumerate(model.model.layers):
        for block, names in (("self_attn", _ATTN), ("mlp", _MLP)):
            fp8 = _expected_fp8(idx, block)
            for name in names:
                proj = getattr(getattr(layer, block), name)
                where = f"layers.{idx}.{block}.{name}"
                check = _is_fp8 if fp8 else _is_nvfp4
                assert check(proj.weight_quantizer), f"{where} weight_quantizer"
                assert check(proj.input_quantizer), f"{where} input_quantizer"
                counts["fp8" if fp8 else "nvfp4"] += 1

        # No KV-cache quantization.
        assert layer.self_attn.k_bmm_quantizer.is_enabled is False
        assert layer.self_attn.v_bmm_quantizer.is_enabled is False

    assert counts == {"fp8": 99, "nvfp4": 139}

    # lm_head and the embeddings stay BF16.
    assert model.lm_head.weight_quantizer.is_enabled is False
    assert model.lm_head.input_quantizer.is_enabled is False
    assert not any(
        m.is_enabled for m in model.model.embed_tokens.modules() if isinstance(m, TensorQuantizer)
    )
