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

"""MXFP4 encoding at E2M1 decision boundaries."""

import torch

from modelopt.torch.quantization.qtensor import MXFP4QTensor


def test_mxfp4_midpoints_and_neighbors():
    mid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    # Each row has a maximum of 6, so the block scale is exactly one.
    below = mid.nextafter(torch.zeros_like(mid))
    above = mid.nextafter(torch.full_like(mid, 6.0))
    x = torch.cat((below, mid, above, torch.tensor([0.0, -0.0, 6.0])))
    encoded, scale = MXFP4QTensor.quantize(torch.stack((x, -x)), 24)
    codes = torch.tensor([*range(7), *range(7), *range(1, 8), 8, 8, 7], dtype=torch.uint8)
    expected = torch.stack((codes, codes | 8))
    assert torch.equal(encoded._quantized_data, expected[:, ::2] | (expected[:, 1::2] << 4))
    assert torch.all(scale == 127)
