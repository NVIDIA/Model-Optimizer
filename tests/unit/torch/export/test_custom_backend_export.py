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

"""Tests for the export converter of a custom quantization backend."""

import json
from unittest import mock

import pytest
import torch
from _test_utils.torch.transformers_models import get_tiny_llama

import modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint
from modelopt.torch.export.unified_export_hf import _export_transformers_checkpoint
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import (
    TensorQuantizer,
    register_quant_backend,
    unregister_quant_backend,
)
from modelopt.torch.quantization.nn.modules.tensor_quantizer import _QUANT_BACKEND_EXPORT_CONVERTERS

# Converters run in the order of their backend names: BACKEND's first.
BACKEND = "toy_backend"
OTHER_BACKEND = "toy_backend_2"
TOY_CFG = {"num_bits": 8, "axis": None, "backend": BACKEND}
FP8_CFG = next(
    entry["cfg"]
    for entry in mtq.FP8_DEFAULT_CFG["quant_cfg"]
    if entry["quantizer_name"] == "*weight_quantizer"
)


def _toy_fake_quant(inputs: torch.Tensor, quantizer) -> torch.Tensor:
    """The toy backends' fake quantization: round to a multiple of 1/64."""
    return torch.round(inputs * 64) / 64


def _quantize(model, cfg=TOY_CFG, algorithm=None):
    """Quantize the MLP weights of ``model`` with the quantizer attributes ``cfg``."""
    quant_cfg = [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*mlp*weight_quantizer", "cfg": cfg},
    ]

    def forward_loop(model):
        model(torch.randint(model.config.vocab_size, (2, 8)))

    return mtq.quantize(
        model, {"quant_cfg": quant_cfg, "algorithm": algorithm}, forward_loop if algorithm else None
    )


def _convert_to_fp8(model, backends=(BACKEND,)):
    """Replace each weight quantizer of ``backends`` with a built-in per-tensor FP8 one."""
    for module in model.modules():
        quantizer = getattr(module, "weight_quantizer", None)
        if isinstance(quantizer, TensorQuantizer) and quantizer.backend in backends:
            fp8 = TensorQuantizer(QuantizerAttributeConfig(**FP8_CFG))
            fp8.amax = module.weight.detach().abs().amax().float()
            module.weight_quantizer = fp8


@pytest.fixture
def converter():
    """Register the toy backends, the first with a converter to FP8; unregister them after."""
    converter = mock.Mock(side_effect=_convert_to_fp8)
    register_quant_backend(BACKEND, _toy_fake_quant, export_converter=converter)
    register_quant_backend(OTHER_BACKEND, _toy_fake_quant)
    yield converter
    unregister_quant_backend(BACKEND)
    unregister_quant_backend(OTHER_BACKEND)


def test_the_export_writes_the_quantizers_that_the_converter_makes(converter):
    model = _quantize(get_tiny_llama())
    # The same model, converted by hand: a model with built-in FP8 weight quantizers.
    by_hand = _quantize(get_tiny_llama())
    _convert_to_fp8(by_hand)

    state_dict, quant_config = _export_transformers_checkpoint(model)
    expected_state_dict, expected_quant_config = _export_transformers_checkpoint(by_hand)

    converter.assert_called_once_with(model)
    assert quant_config == expected_quant_config
    assert quant_config["quantization"]["quant_algo"] == "FP8"
    assert state_dict.keys() == expected_state_dict.keys()
    for key, tensor in expected_state_dict.items():
        assert torch.equal(state_dict[key], tensor), key


def test_export_hf_checkpoint_converts_the_quantizers(converter, tmp_path):
    model = _quantize(get_tiny_llama())

    export_hf_checkpoint(model, export_dir=tmp_path)

    converter.assert_called_once_with(model)
    config = json.loads((tmp_path / "config.json").read_text())["quantization_config"]
    assert config["quant_algo"] == "FP8"


def test_no_converter_runs_for_a_model_whose_quantizers_do_not_use_its_backend(converter):
    other = mock.Mock()
    register_quant_backend(OTHER_BACKEND, _toy_fake_quant, export_converter=other)
    model = _quantize(get_tiny_llama(), FP8_CFG, algorithm="max")
    # A disabled quantizer of the backend does not count.
    disabled = model.model.layers[0].mlp.up_proj.weight_quantizer
    disabled.backend = BACKEND
    disabled.disable()

    _export_transformers_checkpoint(model)

    converter.assert_not_called()
    other.assert_not_called()


def test_a_converter_that_also_converts_another_backend_leaves_nothing_for_its_converter(
    converter,
):
    other = mock.Mock()
    register_quant_backend(OTHER_BACKEND, _toy_fake_quant, export_converter=other)
    converter.side_effect = lambda model: _convert_to_fp8(model, (BACKEND, OTHER_BACKEND))
    model = _quantize(get_tiny_llama(), {**TOY_CFG, "backend": OTHER_BACKEND})
    model.model.layers[0].mlp.up_proj.weight_quantizer.backend = BACKEND

    _export_transformers_checkpoint(model)

    converter.assert_called_once_with(model)
    other.assert_not_called()


def test_registering_a_backend_again_or_unregistering_it_drops_its_converter(converter):
    with pytest.warns(UserWarning, match="Overwriting existing backend"):
        register_quant_backend(BACKEND, _toy_fake_quant)
    assert BACKEND not in _QUANT_BACKEND_EXPORT_CONVERTERS

    with pytest.warns(UserWarning, match="Overwriting existing backend"):
        register_quant_backend(BACKEND, _toy_fake_quant, export_converter=converter)
    unregister_quant_backend(BACKEND)
    assert BACKEND not in _QUANT_BACKEND_EXPORT_CONVERTERS


def test_an_export_converter_must_be_callable():
    with pytest.raises(TypeError, match="Export converter must be callable"):
        register_quant_backend(BACKEND, _toy_fake_quant, export_converter="not callable")
    assert BACKEND not in _QUANT_BACKEND_EXPORT_CONVERTERS
