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

"""Tests for FP8 real quantization on CPU."""

import pytest
import torch

from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import TensorQuantizer


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("amax", [224.0, 448.0, 896.0])
def test_fp8_real_quantize_clips_to_amax(dtype, amax):
    inputs = torch.tensor([[896.0, -896.0, 448.0, -448.0, 0.0, 0.75]], dtype=dtype)
    inputs = inputs * (amax / 448.0)
    expected = torch.tensor([[448.0, -448.0, 448.0, -448.0, 0.0, 0.75]], dtype=dtype)
    expected = expected * (amax / 448.0)
    quantizer = TensorQuantizer(
        QuantizerAttributeConfig(num_bits=(4, 3), fake_quant=False), amax=amax
    )

    assert torch.equal(quantizer.dequantize(quantizer(inputs)), expected)
