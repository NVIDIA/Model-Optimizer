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

"""NF4 CUDA packing against the FP32 nearest-level reference."""

import torch

from modelopt.torch.quantization.extensions import get_cuda_ext


def test_nf4_cuda_packed_boundaries():
    # The CUDA table uses FP32 literals, unlike the BF16 PyTorch fallback.
    levels = torch.tensor(
        [
            -1.0,
            -0.6962,
            -0.5251,
            -0.3949,
            -0.2844,
            -0.1848,
            -0.0911,
            0.0,
            0.0796,
            0.1609,
            0.2461,
            0.3379,
            0.4407,
            0.5626,
            0.7230,
            1.0,
        ],
        device="cuda",
    )
    mid = (levels[:-1] + levels[1:]) * 0.5
    below = mid.nextafter(torch.full_like(mid, -1))
    above = mid.nextafter(torch.ones_like(mid))
    values = torch.cat((levels, below, mid, above, levels.new_tensor([-1, 0, 1])))
    data = torch.stack((values, values.flip(0) * 2, torch.zeros_like(values)))
    scales = data.abs().amax(dim=1)
    extension = get_cuda_ext(raise_if_failed=True)
    actual = extension.NF4_quantize(data.flatten(), scales, 64)
    codes = ((data / scales[:, None]).reshape(-1, 1) - levels).abs().argmin(-1).byte()
    assert torch.equal(actual, (codes[::2] << 4) | codes[1::2])
