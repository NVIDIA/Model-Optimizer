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

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from modelopt.torch.utils.distributed import DistributionPlan

_EXAMPLES_DIR = Path(__file__).resolve().parents[3] / "examples" / "hf_ptq"


@pytest.fixture
def hf_ptq(monkeypatch):
    monkeypatch.syspath_prepend(str(_EXAMPLES_DIR))
    return importlib.import_module("hf_ptq")


@pytest.mark.parametrize(
    ("recipe", "extracts_language_model"),
    [
        (None, True),
        ("model_type/qwen3_vl/ptq/fp8_vision-kv_none", False),
    ],
)
def test_image_calibration_model_target_follows_recipe(
    hf_ptq, monkeypatch, recipe, extracts_language_model
):
    """Plain PTQ extracts the LM; a recipe keeps the complete VLM as its target."""
    full_model = SimpleNamespace(device=torch.device("cpu"))
    extracted_language_model = object()
    tokenizer = SimpleNamespace(pad_token="<pad>", eos_token="</s>", padding_side="right")
    extraction_calls = []

    args = SimpleNamespace(
        use_fsdp2=False,
        specdec_offline_dataset=None,
        low_memory_mode=False,
        local_checkpoint_path="dummy",
        hub_model_id=None,
        dist_state=SimpleNamespace(device=torch.device("cpu")),
        gpu_max_mem_percentage=0.8,
        trust_remote_code=False,
        use_seq_device_map=False,
        attn_implementation=None,
        experts_implementation=None,
        offload_folder=None,
        max_cpu_memory_gb=None,
        max_gpu_memory_gb=None,
        calib_with_images=True,
        recipe=recipe,
    )

    monkeypatch.setattr(hf_ptq, "get_model", lambda *args, **kwargs: full_model)
    # A single process's plan, decided without reading the "dummy" checkpoint.
    monkeypatch.setattr(hf_ptq, "resolve_distribution", lambda args: (DistributionPlan(), None))
    # A VLM's extracted language model reports its own sub-config type; hf_ptq must keep the root's.
    monkeypatch.setattr(
        hf_ptq,
        "hf_model_type",
        lambda model: "qwen3_vl" if model is full_model else "qwen3_vl_text",
    )
    monkeypatch.setattr(
        hf_ptq.AutoProcessor,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(tokenizer=tokenizer),
    )

    def extract_language_model(model):
        extraction_calls.append(model)
        return extracted_language_model

    monkeypatch.setattr(
        hf_ptq, "extract_and_prepare_language_model_from_vl", extract_language_model
    )

    loaded = hf_ptq.load_model(args)
    quantization_target = loaded[1]
    assert loaded[2] == "qwen3_vl"  # root model_type, even when the language model is extracted

    assert extraction_calls == ([full_model] if extracts_language_model else [])
    assert quantization_target is (
        extracted_language_model if extracts_language_model else full_model
    )


def test_calib_pack_is_refused_for_a_vlm_wrappers_default_image_calibration(hf_ptq, monkeypatch):
    """Without --calib_with_images, which parse_args refuses with --calib_pack, load_model still
    turns on image-text calibration for a VLM wrapper; --calib_pack is refused before any image
    is read."""
    full_model = torch.nn.Linear(2, 2)
    full_model.device = torch.device("cpu")
    tokenizer = SimpleNamespace(pad_token="<pad>", eos_token="</s>", padding_side="right")
    args = SimpleNamespace(
        use_fsdp2=False,
        specdec_offline_dataset=None,
        low_memory_mode=False,
        local_checkpoint_path="dummy",
        hub_model_id=None,
        dist_state=SimpleNamespace(rank=0, device=torch.device("cpu")),
        gpu_max_mem_percentage=0.8,
        trust_remote_code=False,
        use_seq_device_map=False,
        attn_implementation=None,
        experts_implementation=None,
        offload_folder=None,
        max_cpu_memory_gb=None,
        max_gpu_memory_gb=None,
        calib_with_images=False,
        calib_pack=True,
        recipe=None,
        calib_size=[8],
        batch_size=1,
    )
    monkeypatch.setattr(hf_ptq, "get_model", lambda *args, **kwargs: full_model)
    monkeypatch.setattr(hf_ptq, "resolve_distribution", lambda args: (DistributionPlan(), None))
    monkeypatch.setattr(hf_ptq, "hf_model_type", lambda model: "NemotronH_Nano_VL_V2")
    monkeypatch.setattr(
        hf_ptq.AutoProcessor,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(tokenizer=tokenizer),
    )
    monkeypatch.setattr(hf_ptq, "extract_and_prepare_language_model_from_vl", lambda model: None)

    def get_vlm_dataset_dataloader(**kwargs):
        raise AssertionError("refused too late: images were requested")

    monkeypatch.setattr(hf_ptq, "get_vlm_dataset_dataloader", get_vlm_dataset_dataloader)

    _, language_model, model_type, _, processor, tokenizer, device = hf_ptq.load_model(args)
    assert args.calib_with_images
    with pytest.raises(ValueError, match="--calib_pack"):
        hf_ptq.make_calib_dataloader(args, language_model, processor, tokenizer, device, model_type)


def test_image_calibration_uses_full_vlm_forward(hf_ptq, monkeypatch):
    args = SimpleNamespace(
        qformat="fp8",
        calib_with_images=True,
        use_fsdp2=False,
        specdec_offline_dataset=None,
        layerwise_export=False,
    )
    full_model = torch.nn.Module()
    calib_dataloader = object()
    calibration_loop = object()
    calls = {}

    monkeypatch.setattr(hf_ptq, "is_quantized", lambda model: False)
    monkeypatch.setattr(hf_ptq, "need_calibration", lambda quant_cfg: True)

    def create_vlm_loop(model, dataloader):
        calls["loop_model"] = model
        calls["dataloader"] = dataloader
        return calibration_loop

    def quantize(model, quant_cfg, forward_loop):
        calls["quantization_target"] = model
        calls["forward_loop"] = forward_loop
        return model

    monkeypatch.setattr(hf_ptq, "create_vlm_calibration_loop", create_vlm_loop)
    monkeypatch.setattr(
        hf_ptq,
        "get_language_model_from_vl",
        lambda model: pytest.fail("The complete VLM must not be reinserted as its language model"),
    )
    monkeypatch.setattr(
        hf_ptq,
        "create_forward_loop",
        lambda **kwargs: pytest.fail("Text-only calibration loop must not be selected"),
    )
    monkeypatch.setattr(hf_ptq.mtq, "quantize", quantize)

    # Force the VLM-wrapper reinsertion branch: a full-model recipe target must not be assigned as
    # its own nested language model.
    hf_ptq.mono_quantize(
        args,
        {"algorithm": "max"},
        full_model,
        full_model,
        model_type="qwen3_vl",
        calibration_only=False,
        calib_dataloader=calib_dataloader,
        vlm_wrapper=True,
    )

    assert calls == {
        "loop_model": full_model,
        "dataloader": calib_dataloader,
        "quantization_target": full_model,
        "forward_loop": calibration_loop,
    }


@pytest.mark.parametrize(
    "recipe",
    [
        "model_type/qwen3_vl/ptq/fp8_vision-kv_none",
        "model_type/qwen3_vl/ptq/fp8_vision_lm-kv_fp8_cast",
        "model_type/qwen3_5/ptq/fp8_vision-kv_none",
        "model_type/qwen3_5/ptq/fp8_vision_lm-kv_fp8_cast",
    ],
)
def test_vision_recipe_requires_image_calibration(hf_ptq, recipe):
    args = SimpleNamespace(recipe=recipe, calib_with_images=False)

    with pytest.raises(ValueError, match="require --calib_with_images"):
        hf_ptq.quantize_main(
            args,
            full_model=None,
            language_model=None,
            model_type=None,
            calibration_only=False,
            processor=None,
            tokenizer=None,
            device=torch.device("cpu"),
        )
