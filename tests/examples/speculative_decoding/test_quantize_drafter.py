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

"""Every ``--qformat`` that ``quantize_drafter.py`` offers quantizes and exports a drafter."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "examples"
    / "speculative_decoding"
    / "scripts"
    / "quantize_drafter.py"
)


def _load_script():
    spec = importlib.util.spec_from_file_location("quantize_drafter", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


quantize_drafter = _load_script()


@pytest.mark.parametrize("qformat", quantize_drafter.SUPPORTED_QFORMATS)
def test_quantize_drafter_exports_every_qformat(qformat, tmp_path, monkeypatch):
    drafter = tmp_path / "drafter"
    drafter.mkdir()
    torch.manual_seed(0)
    save_file(
        {
            "layers.0.self_attn.q_proj.weight": torch.randn(256, 128, dtype=torch.bfloat16),
            "layers.0.input_layernorm.weight": torch.ones(128, dtype=torch.bfloat16),
        },
        drafter / "model.safetensors",
    )
    (drafter / "config.json").write_text(json.dumps({"hidden_size": 128}))
    export = tmp_path / "export"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "quantize_drafter.py",
            "--drafter_path",
            str(drafter),
            "--qformat",
            qformat,
            "--export_path",
            str(export),
        ],
    )
    quantize_drafter.main()

    exported = {}
    for shard in export.glob("*.safetensors"):
        exported.update(load_file(shard))
    assert "layers.0.self_attn.q_proj.weight_scale" in exported
