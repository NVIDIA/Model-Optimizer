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

import pytest
import torch.nn.init as init

from modelopt.torch.peft.config import PEFTAttributeConfig


def test_init_name_from_torch_nn_init_resolves():
    cfg = PEFTAttributeConfig(lora_a_init="torch.nn.init.zeros_")
    assert cfg.lora_a_init is init.zeros_


@pytest.mark.parametrize("name", ["os.system", "evil_pkg.payload.zeros_"])
def test_init_name_outside_torch_nn_init_is_refused_before_import(monkeypatch, name):
    # A checkpoint's ModelOpt state supplies this string, so importing it would run module code.
    imported = []
    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib, "import_module", lambda mod, *a: imported.append(mod) or real_import(mod, *a)
    )
    with pytest.raises(ValueError):
        PEFTAttributeConfig(lora_b_init=name)
    assert imported == []
