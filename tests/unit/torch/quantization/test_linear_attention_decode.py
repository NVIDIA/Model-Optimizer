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

import pytest
import torch

from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.linear_attention.utils import _state_qdq, state_quantizer_config
from modelopt.torch.quantization.nn import TensorQuantizer


def test_tiled_fp8_state_qdq_matches_tensor_quantizer():
    torch.manual_seed(762)
    # A partial value tile checks grouping and padding against TensorQuantizer.
    value = torch.randn(2, 3, 5, 19, requires_grad=True)
    cfg = {"num_bits": (4, 3), "type": "dynamic", "axis": (0, 1)}
    quantizer = TensorQuantizer(QuantizerAttributeConfig(**cfg))
    expected = torch.cat(
        [quantizer(tile.flatten(-2)).reshape_as(tile) for tile in value.split(16, -1)], -1
    )
    actual = _state_qdq(value, quantizer, 16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    probe = torch.randn_like(value)
    (gradient,) = torch.autograd.grad((actual * probe).sum(), value)
    torch.testing.assert_close(gradient, probe, rtol=0, atol=0)


def test_integer_state_quantization_is_rejected():
    quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=8, type="dynamic", axis=(0, 1)))
    with pytest.raises(ValueError):
        state_quantizer_config(quantizer)
