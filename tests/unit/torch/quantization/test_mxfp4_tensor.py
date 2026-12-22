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

"""MXFP4 block decoding."""

import torch

from modelopt.torch.quantization.qtensor import MXFP4QTensor


def test_mxfp4_decode_all_pairs():
    packed = torch.arange(256).byte().reshape(2, 8, 16).transpose(0, 1)
    shape = torch.Size((8, 2, 32))
    tensor = MXFP4QTensor(shape, torch.float32, packed)
    scales = torch.arange(120, 136, dtype=torch.uint8).view(8, 2, 1)
    result = tensor.dequantize(scale=scales, block_sizes={-1: 32})
    levels = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6])
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    magnitudes = levels[(codes & 7).long()]
    expected = torch.where(codes >= 8, -magnitudes, magnitudes) * (scales.float() - 127).exp2()
    assert torch.equal(result.view(torch.int32), expected.view(torch.int32))
