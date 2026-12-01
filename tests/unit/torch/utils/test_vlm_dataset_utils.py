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

"""Tests for ``modelopt.torch.utils.vlm_dataset_utils``."""

from types import SimpleNamespace

import pytest
import torch

from modelopt.torch.utils.vlm_dataset_utils import create_vlm_calibration_loop


class _Wrapper(torch.nn.Module):
    """Records the kwargs its forward gets; no ``extract_feature``, like an omni wrapper."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.calls: list[dict] = []

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        return torch.zeros(1)


def _vlm_batch():
    return {
        "input_ids": torch.ones(1, 4, dtype=torch.long),
        "pixel_values": torch.zeros(2, 3, 8, 8),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "position_ids": None,
    }


@pytest.mark.parametrize("model_type", ["nemotron_h_omni", "NemotronH_Nano_Omni_Reasoning_V3"])
def test_the_calibration_loop_lets_the_models_plugin_run_the_batch(model_type):
    """An omni wrapper's own calibration forward carries the dtype cast and ``use_cache=False``,
    which the loop's plain forward would bypass."""
    pytest.importorskip("transformers")  # nemotron_h_omni's hooks include Nemotron-H's MTP plugin
    model = _Wrapper(SimpleNamespace(model_type=model_type, is_encoder_decoder=False))
    model.vision_model = SimpleNamespace(config=SimpleNamespace(torch_dtype=torch.bfloat16))

    create_vlm_calibration_loop(model, [_vlm_batch()])(model)

    assert len(model.calls) == 1
    passed = model.calls[0]
    assert passed["use_cache"] is False
    assert passed["pixel_values"].dtype is torch.bfloat16
    assert "position_ids" not in passed


def test_the_calibration_loop_keeps_the_plain_forward_for_encoder_decoder_vlms():
    """An encoder-decoder VLM batch is renamed to ``decoder_input_ids``, which a calibration
    forward looking for ``input_ids`` would not recognise, silently skipping calibration."""
    model = _Wrapper(SimpleNamespace(model_type="nemotron_parse", is_encoder_decoder=True))

    create_vlm_calibration_loop(model, [_vlm_batch()])(model)

    assert len(model.calls) == 1
    passed = model.calls[0]
    assert "decoder_input_ids" in passed, "the encoder-decoder rename reached the model"
    assert "input_ids" not in passed
    assert passed["pixel_values"].dtype is torch.float32, "no calibration forward touched it"
