# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Tests for ModelOpt state conversion."""

import torch

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq


def test_modelopt_state_isolates_exported_containers():
    model = torch.nn.Sequential(torch.nn.Linear(16, 8))
    mtq.quantize(model, mtq.INT8_DEFAULT_CFG, lambda m: m(torch.randn(2, 16)))

    live = mto.ModeloptStateManager(model).state_dict()[0][1]
    scale = torch.ones(4)
    live["metadata"]["extra"] = ({"scale": scale},)

    exported = mto.modelopt_state(model)["modelopt_state_dict"][0][1]
    exported["config"]["quant_cfg"].clear()
    exported["metadata"].pop("quantizer_state")

    assert exported["metadata"]["extra"][0].pop("scale") is scale

    assert live["metadata"]["extra"][0]["scale"] is scale
    assert live["config"]["quant_cfg"]
    assert "quantizer_state" in live["metadata"]
