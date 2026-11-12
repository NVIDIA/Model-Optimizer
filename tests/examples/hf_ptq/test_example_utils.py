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
"""Unit tests for ``examples/hf_ptq/example_utils`` helpers."""

import importlib
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from _test_utils.examples.hf_ptq_example_utils import example_utils

import modelopt.torch.quantization as mtq
from modelopt.recipe import load_recipe
from modelopt.torch.quantization.nn import register_quant_backend, unregister_quant_backend


@pytest.mark.parametrize(
    ("model_type", "architectures"),
    [
        ("qwen3_5", None),
        ("qwen3_5_moe", None),
        ("llava", ["LlavaForConditionalGeneration"]),
        ("NemotronH_Nano_VL_V2", ["NemotronH_Nano_VL_V2"]),
    ],
)
@pytest.mark.parametrize(
    ("calib_with_images", "packed_location", "error"),
    [
        (False, None, None),
        (True, None, None),
        (False, "root", "pack-quantized"),
        (False, "text", "pack-quantized"),
    ],
)
def test_fsdp2_vlm_validation(model_type, architectures, calib_with_images, packed_location, error):
    args = SimpleNamespace(local_checkpoint_path="local-model", calib_with_images=calib_with_images)
    config = SimpleNamespace(
        model_type=model_type,
        architectures=architectures,
        vision_config={},
        text_config=SimpleNamespace(),
    )
    if packed_location is not None:
        target = config if packed_location == "root" else config.text_config
        target.quantization_config = {"quant_method": "compressed-tensors"}
    expected = pytest.raises(NotImplementedError, match=error) if error else nullcontext()
    with expected:
        example_utils.validate_fsdp2_supported(args, config)


def test_fsdp2_refuses_a_model_its_spec_lists():
    """Found by model type, not by what the checkpoint path is called."""
    args = SimpleNamespace(local_checkpoint_path="local-model", calib_with_images=False)
    config = SimpleNamespace(model_type="llava_llama", architectures=["LlavaLlamaModel"])
    with pytest.raises(NotImplementedError, match="VILA"):
        example_utils.validate_fsdp2_supported(args, config)


def test_fsdp2_refuses_encoder_decoder():
    args = SimpleNamespace(local_checkpoint_path="local-model", calib_with_images=False)
    config = SimpleNamespace(model_type="t5", architectures=["T5ForConditionalGeneration"])
    config.is_encoder_decoder = True
    with pytest.raises(NotImplementedError, match="encoder-decoder"):
        example_utils.validate_fsdp2_supported(args, config)


class _ImageOnlyVLM(torch.nn.Module):
    def forward(self, pixel_values, input_ids=None):  # e.g. Nemotron Nano VL
        pass


class _TextCapableVLM(torch.nn.Module):
    def forward(self, input_ids=None, pixel_values=None):
        pass


@pytest.mark.parametrize(
    ("model", "requires_images"),
    [(_ImageOnlyVLM, True), (_TextCapableVLM, False), (torch.nn.Linear, False)],
)
def test_forward_requires_images(model, requires_images):
    assert example_utils.forward_requires_images(model) is requires_images
    assert example_utils.forward_requires_images(model.__new__(model)) is requires_images


@pytest.mark.parametrize(
    ("model_class", "calib_with_images", "refused"),
    [(_ImageOnlyVLM, False, True), (_ImageOnlyVLM, True, False), (_TextCapableVLM, False, False)],
)
def test_fsdp2_refuses_image_only_forward_before_loading(
    monkeypatch, model_class, calib_with_images, refused
):
    """Refused from the config alone, before any rank reads the checkpoint, unless images are given."""
    monkeypatch.setattr(example_utils, "resolve_model_class", lambda *_: model_class)
    args = SimpleNamespace(local_checkpoint_path="local-model", calib_with_images=calib_with_images)
    config = SimpleNamespace(model_type="vlm", architectures=["VLM"], vision_config={})
    expected = (
        pytest.raises(NotImplementedError, match="requires image inputs")
        if refused
        else nullcontext()
    )
    with expected:
        example_utils.validate_fsdp2_supported(args, config)


@pytest.mark.parametrize(
    ("ranks", "qformat", "recipe", "refused"),
    [
        (2, "w4a8_awq_beta", None, True),
        (2, "fp8", "general/auto_quantize/w4a8_awq_beta_fp8_at_6p0bits", True),
        (2, "fp8", None, False),
        (1, "w4a8_awq_beta", None, False),
    ],
)
def test_fsdp2_refuses_awq_on_several_ranks_before_loading(
    monkeypatch, ranks, qformat, recipe, refused
):
    """Each rank would fold its own AWQ scale into its weight shard, which the library refuses
    only once the model is loaded: the example refuses at argument validation."""
    monkeypatch.setattr(example_utils.dist_utils, "size", lambda: ranks)
    args = SimpleNamespace(local_checkpoint_path="local-model", qformat=qformat, recipe=recipe)
    expected = (
        pytest.raises(NotImplementedError, match="AWQ calibration") if refused else nullcontext()
    )
    with expected:
        example_utils.validate_fsdp2_supported(args, SimpleNamespace(model_type="llama"))


@pytest.mark.parametrize(
    ("algorithm", "expected"),
    [
        ("max", {"method": "max", "moe_calib_experts_ratio": 0.5}),
        ({"method": "gptq"}, {"method": "gptq", "moe_calib_experts_ratio": 0.5}),
        (
            [{"method": "gptq"}, {"method": "imatrix"}],
            [
                {"method": "gptq", "moe_calib_experts_ratio": 0.5},
                {"method": "imatrix", "moe_calib_experts_ratio": 0.5},
            ],
        ),
    ],
)
def test_build_quant_cfg_sets_moe_calib_experts_ratio_on_every_algorithm(algorithm, expected):
    quant_cfg = example_utils.build_quant_cfg({"quant_cfg": [], "algorithm": algorithm}, None, 0.5)
    assert quant_cfg["algorithm"] == expected


@pytest.mark.parametrize("model_type", ["kimi_k3", "llama"])
def test_a_general_recipe_leaves_what_the_serving_engines_build_unquantized(model_type):
    """Kimi-K3's latent MoE projections sit in the block the experts-only recipe quantizes."""
    moe = torch.nn.Module()
    moe.experts = torch.nn.ModuleList([torch.nn.Linear(16, 16)])
    moe.routed_expert_down_proj = torch.nn.Linear(16, 16)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].block_sparse_moe = moe
    model.config = SimpleNamespace(model_type=model_type)
    recipe = load_recipe("general/ptq/nvfp4_experts_only-kv_fp8_cast").quantize.model_dump()
    args = SimpleNamespace(layerwise_export=False, cast_mxfp4_to_nvfp4=False)

    mtq.quantize(model, example_utils._prepare_quant_cfg(args, recipe, model), forward_loop=None)

    assert moe.experts[0].weight_quantizer.is_enabled
    assert moe.routed_expert_down_proj.weight_quantizer.is_enabled is (model_type != "kimi_k3")


_TOY_BACKEND = {"num_bits": 8, "axis": None, "backend": "toy_backend"}
_INT8 = {"num_bits": 8, "axis": None}
_TOY_WEIGHTS = {"quantizer_name": "*weight_quantizer", "cfg": _TOY_BACKEND}
_EXPORT_ARGS = {"vllm_fakequant_export": False, "sparsity_fmt": "dense", "qformat": "fp8"}


@pytest.mark.parametrize(
    ("entries", "offloaded", "export_converter", "refused"),
    [
        pytest.param([_TOY_WEIGHTS], True, True, True, id="offloaded"),
        pytest.param([_TOY_WEIGHTS], False, True, False, id="not-offloaded"),
        pytest.param([_TOY_WEIGHTS], True, False, False, id="backend-without-converter"),
        pytest.param(
            # A list of quantizer attributes, as W4A8's, the backend's the second.
            [{**_TOY_WEIGHTS, "cfg": [{"num_bits": 4, "block_sizes": {-1: 8}}, _TOY_BACKEND]}],
            True,
            True,
            True,
            id="sequential",
        ),
        pytest.param(
            [_TOY_WEIGHTS, {"quantizer_name": "*weight_quantizer", "cfg": _INT8}],
            True,
            True,
            False,
            id="backend-replaced",
        ),
        pytest.param(
            [_TOY_WEIGHTS, {"quantizer_name": "*weight_quantizer", "enable": False}],
            True,
            True,
            False,
            id="later-disabled",
        ),
        pytest.param(
            [
                {**_TOY_WEIGHTS, "enable": False},
                {"quantizer_name": "*weight_quantizer", "enable": True},
            ],
            True,
            True,
            True,
            id="disabled-then-enabled",
        ),
        pytest.param(
            [
                {"quantizer_name": "*weight_quantizer", "cfg": _INT8},
                {"quantizer_name": "*no_such_layer*weight_quantizer", "cfg": _TOY_BACKEND},
            ],
            True,
            True,
            False,
            id="unmatched-pattern",
        ),
    ],
)
def test_an_offloaded_model_is_refused_if_an_enabled_quantizer_has_a_converter_backend(
    monkeypatch, entries, offloaded, export_converter, refused
):
    """The export runs no export converter on an offloaded model. hf_ptq refuses one from the final
    state of the configured quantizers, which the entries set in order."""
    monkeypatch.setattr(example_utils, "has_accelerate_offload", lambda model: offloaded)
    converter = (lambda model: None) if export_converter else None
    register_quant_backend("toy_backend", lambda inputs, q: inputs, export_converter=converter)
    quant_cfg = {
        "quant_cfg": [{"quantizer_name": "*", "enable": False}, *entries],
        "algorithm": None,
    }
    try:
        model = mtq.quantize(torch.nn.Sequential(torch.nn.Linear(16, 16)), quant_cfg)
        with pytest.raises(NotImplementedError, match="offloaded") if refused else nullcontext():
            example_utils.refuse_offloaded_export_converters(
                SimpleNamespace(**_EXPORT_ARGS), None, model, model
            )
    finally:
        unregister_quant_backend("toy_backend")


@pytest.mark.parametrize(
    ("offloaded", "export", "calibration_only", "refused"),
    [
        pytest.param(True, {}, False, True, id="offloaded"),
        pytest.param(True, {}, True, True, id="offloaded-calibration-only"),
        pytest.param(True, {"vllm_fakequant_export": True}, False, False, id="vllm-fakequant"),
        pytest.param(True, {"sparsity_fmt": "sparsegpt"}, False, False, id="tensorrt-llm"),
        pytest.param(False, {}, False, False, id="not-offloaded"),
    ],
)
def test_hf_ptq_refuses_an_offloaded_converter_backend_before_calibrating(
    monkeypatch, offloaded, export, calibration_only, refused
):
    """On an offloaded model, hf_ptq configures the quantizers before calibrating, so it refuses a
    backend whose export converter the export would not run before the calibration data runs."""
    hf_ptq = importlib.import_module("hf_ptq")
    for module in (hf_ptq, example_utils):
        monkeypatch.setattr(module, "has_accelerate_offload", lambda model: offloaded)
    batches = []
    monkeypatch.setattr(
        hf_ptq,
        "create_forward_loop",
        lambda **kwargs: lambda model: batches.append(model(torch.randn(2, 16))),
    )
    register_quant_backend("toy_backend", lambda inputs, q: inputs, export_converter=lambda m: None)
    entries = [
        {"quantizer_name": "*", "enable": False},
        _TOY_WEIGHTS,
        {"quantizer_name": "*input_quantizer", "cfg": _INT8},
    ]
    quant_cfg = {"quant_cfg": entries, "algorithm": "max"}
    args = SimpleNamespace(
        **{**_EXPORT_ARGS, **export},
        calib_with_images=False,
        use_fsdp2=False,
        specdec_offline_dataset=None,
        layerwise_export=False,
    )
    try:
        model = torch.nn.Sequential(torch.nn.Linear(16, 16))
        if calibration_only:  # as low_memory_mode, which inserts the quantizers at load
            model = mtq.quantize(model, {**quant_cfg, "algorithm": None})
        with pytest.raises(NotImplementedError, match="offloaded") if refused else nullcontext():
            hf_ptq.mono_quantize(
                args,
                quant_cfg,
                model,
                model,
                model_type=None,
                calibration_only=calibration_only,
                calib_dataloader=None,
                vlm_wrapper=False,
            )
        assert len(batches) == (0 if refused else 1)
    finally:
        unregister_quant_backend("toy_backend")
