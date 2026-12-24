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

"""Per-tensor FP8 export converts a 2-D weight in row blocks with the same result."""

import pytest
import torch

from modelopt.torch.export.quant_format import QUANTIZATION_FP8
from modelopt.torch.export.quant_utils import _to_fp8_in_row_chunks, to_quantized_weight


@pytest.mark.parametrize("scale_shape", [(), (1,)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fp8_export_matches_whole_tensor_cast(scale_shape, dtype):
    torch.manual_seed(0)
    weight = (torch.randn(37, 129) * 3).to(dtype)
    scale = torch.tensor(0.0071).reshape(scale_shape)
    reference = (weight / scale.reshape(1)).to(torch.float8_e4m3fn)

    exported = to_quantized_weight(weight, scale, QUANTIZATION_FP8)
    chunked = _to_fp8_in_row_chunks(weight, scale.reshape(1), max_chunk_numel=129 * 5)

    for result in (exported, chunked):
        assert result.dtype == torch.float8_e4m3fn
        assert torch.equal(result.view(torch.uint8), reference.view(torch.uint8))
