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

"""CPU tests of mtq.compress."""

import pytest
import torch
from torch import nn

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.compress import is_real_quantized
from modelopt.torch.quantization.nn import GroupedQuantizer
from modelopt.torch.quantization.qtensor import QTensorWrapper


@pytest.mark.parametrize(("width", "rows"), [(192, 4), (160, 3)])
def test_compress_refuses_partial_int4_blocks_before_changing_the_model(width, rows):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(256, width), nn.Linear(width, rows))
    inputs = torch.randn(2, 256)
    mtq.quantize(model, mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, lambda m: m(inputs))
    expected = model(inputs)

    with pytest.raises(NotImplementedError):
        mtq.compress(model)

    assert not is_real_quantized(model)
    torch.testing.assert_close(model(inputs), expected)

    mtq.compress(model, config={"compress": {"default": True, "1.weight_quantizer": False}})
    assert isinstance(model[0].weight, QTensorWrapper)
    assert model[1].weight_quantizer.fake_quant
    torch.testing.assert_close(model(inputs), expected)


@pytest.mark.parametrize("grouped", [False, True], ids=["linear", "grouped"])
def test_compress_refuses_w4a8_weights_before_changing_the_model(grouped):
    """A compressed W4A8 (SequentialQuantizer) weight can neither run forward nor be restored."""
    model = nn.Sequential(nn.Linear(128, 128, bias=False))  # 128 wide for W4A8's INT4 blocks
    mtq.quantize(model, mtq.W4A8_AWQ_BETA_CFG, lambda m: m(torch.randn(2, 128)))
    if grouped:  # one per expert, as Transformer Engine's grouped linear holds them
        model[0].weight_quantizer = GroupedQuantizer(model[0].weight_quantizer)

    with pytest.raises(NotImplementedError, match="W4A8"):
        mtq.compress(model)

    assert not is_real_quantized(model)
