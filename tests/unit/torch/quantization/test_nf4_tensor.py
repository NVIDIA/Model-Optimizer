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

"""NF4 encoding at adjacent code boundaries."""

import pytest
import torch

from modelopt.torch.quantization.qtensor.nf4_tensor import NF4QTensor, nf4_table


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_nf4_nearest_code(dtype):
    levels = nf4_table.to(dtype)
    mid = (levels[:-1] + levels[1:]) / 2
    below = mid.nextafter(torch.full_like(mid, -1))
    above = mid.nextafter(torch.ones_like(mid))
    values = torch.cat((below, mid, above, levels, levels.new_tensor([0, 1, -1])))
    blocks = torch.stack((values, torch.zeros_like(values)))
    encoded, _ = NF4QTensor.quantize(blocks, 64, 2)
    codes = (values[:, None] - levels).abs().argmin(-1).byte()
    expected = (codes[::2] << 4) | codes[1::2]
    assert torch.equal(encoded._quantized_data.view(2, -1)[0], expected)
    assert not encoded._quantized_data.view(2, -1)[1].any()
