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


def _layerwise(**kwargs):
    return {"enable": True, **kwargs}


def _blocks(quant_cfg):
    algorithm = quant_cfg["algorithm"]
    entries = algorithm if isinstance(algorithm, list) else [algorithm]
    return [e["layerwise"] for e in entries if "layerwise" in e]


@pytest.mark.parametrize(
    ("algorithm", "expected"),
    [
        pytest.param(
            {"method": "max", "layerwise": _layerwise(export_dir="/placeholder")},
            ["/out.layerwise_resume"],
            id="single-entry",
        ),
        pytest.param(
            [
                {"method": "awq", "layerwise": _layerwise()},
                {"method": "max", "layerwise": _layerwise(export_dir="/placeholder")},
            ],
            [None, "/out.layerwise_resume"],
            id="only-the-exporting-entry",
        ),
        pytest.param(
            [
                {"method": "awq", "layerwise": _layerwise(checkpoint_dir="/theirs")},
                {"method": "max", "layerwise": _layerwise(export_dir="/placeholder")},
            ],
            ["/theirs", "/out.layerwise_resume"],
            id="another-entrys-explicit-path-is-not-this-ones",
        ),
    ],
)
def test_default_layerwise_resume_dir_targets_the_exporting_entry(algorithm, expected):
    """Only the pass that exports gets a derived resume dir, and only if it lacks one."""
    updated, changed = example_utils.default_layerwise_resume_dir({"algorithm": algorithm}, "/out")

    assert [b.get("checkpoint_dir") for b in _blocks(updated)] == expected
    assert changed is True


def test_resolve_checkpoint_dir_keeps_each_entrys_base():
    """Two layerwise passes must not resolve onto one manifest."""
    algorithm = [
        {"method": "awq", "layerwise": _layerwise(checkpoint_dir="/theirs")},
        {"method": "max", "layerwise": _layerwise(checkpoint_dir="/ours", export_dir="/ph")},
    ]

    updated, resolved = example_utils.resolve_checkpoint_dir({"algorithm": algorithm}, "/m/Model")

    theirs, ours = (b["checkpoint_dir"] for b in _blocks(updated))
    assert theirs.startswith("/theirs/") and ours.startswith("/ours/")
    assert theirs != ours
    # The exporting pass owns the path the caller reports.
    assert resolved == ours


@pytest.mark.parametrize(
    ("algorithm", "match"),
    [
        pytest.param(
            [
                {"layerwise": _layerwise(export_dir="/a")},
                {"layerwise": _layerwise(export_dir="/b")},
            ],
            "only one calibration pass",
            id="two-exporting-entries",
        ),
        pytest.param(
            [{"layerwise": _layerwise(export_dir="/a")}, {"method": "max"}],
            "must be the last",
            id="a-later-pass-would-change-the-model",
        ),
    ],
)
def test_set_layerwise_export_dir_refuses_ambiguous_ownership(algorithm, match):
    with pytest.raises(ValueError, match=match):
        example_utils.set_layerwise_export_dir({"algorithm": algorithm}, "/out")


class _Block:
    """A config object, as the deprecated ``--auto_quantize_*`` path builds."""

    def __init__(self, **fields):
        self._fields = fields

    def model_dump(self):
        return dict(self._fields)


class _Recipe:
    def __init__(self, algorithm):
        self.quantize = SimpleNamespace(algorithm=algorithm)


@pytest.mark.parametrize(
    ("recipe", "expected"),
    [
        pytest.param(None, [], id="no-recipe"),
        pytest.param(_Recipe(None), [], id="no-algorithm"),
        pytest.param(_Recipe({"method": "max"}), [], id="algorithm-without-layerwise"),
        pytest.param(
            _Recipe({"method": "max", "layerwise": {"enable": True}}),
            [{"enable": True}],
            id="dict-entry",
        ),
        pytest.param(
            _Recipe(
                [
                    {"method": "awq", "layerwise": {"enable": True}},
                    {"method": "max", "layerwise": {"enable": True, "export_dir": "/x"}},
                ]
            ),
            [{"enable": True}, {"enable": True, "export_dir": "/x"}],
            id="list-keeps-algorithm-order",
        ),
        pytest.param(
            _Recipe(SimpleNamespace(layerwise=_Block(enable=True, export_dir="/x"))),
            [{"enable": True, "export_dir": "/x"}],
            id="config-object-entry",
        ),
    ],
)
def test_recipe_layerwise_blocks(recipe, expected):
    """Both recipe shapes normalize to dicts, so callers need no shape-aware access."""
    assert example_utils.recipe_layerwise_blocks(recipe) == expected
