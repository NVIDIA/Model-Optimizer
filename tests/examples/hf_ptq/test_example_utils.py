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

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from _test_utils.examples.hf_ptq_example_utils import example_utils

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


@pytest.mark.parametrize(
    ("offloaded", "export_converter", "enable", "sequential", "refused"),
    [
        (True, True, True, False, True),
        (True, True, True, True, True),
        (True, False, True, False, False),
        (True, True, False, False, False),
        (False, True, True, False, False),
    ],
    ids=["offloaded", "sequential", "backend-without-converter", "entry-disabled", "not-offloaded"],
)
def test_an_offloaded_model_is_refused_before_calibration_if_its_backend_has_a_converter(
    monkeypatch, offloaded, export_converter, enable, sequential, refused
):
    """The export runs no export converter on an offloaded model, so hf_ptq refuses one once it is
    loaded rather than at the export, after the calibration."""
    monkeypatch.setattr(example_utils, "has_accelerate_offload", lambda model: offloaded)
    converter = (lambda model: None) if export_converter else None
    register_quant_backend("toy_backend", lambda inputs, q: inputs, export_converter=converter)
    cfg = {"num_bits": 8, "axis": None, "backend": "toy_backend"}
    if sequential:  # a list of quantizer attributes, as W4A8's, the backend's the second
        cfg = [{"num_bits": 4, "block_sizes": {-1: 128}}, cfg]
    entry = {"quantizer_name": "*weight_quantizer", "cfg": cfg, "enable": enable}
    quant_cfg = {"quant_cfg": [entry], "algorithm": "max"}
    args = SimpleNamespace(layerwise_export=False, cast_mxfp4_to_nvfp4=False)
    try:
        with pytest.raises(NotImplementedError, match="offloaded") if refused else nullcontext():
            prepared = example_utils._prepare_quant_cfg(args, quant_cfg, torch.nn.Linear(1, 1))
        if not refused:
            assert prepared is quant_cfg
    finally:
        unregister_quant_backend("toy_backend")
