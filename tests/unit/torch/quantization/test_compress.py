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

import copy

import pytest
import torch
from torch import nn

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization import qtensor
from modelopt.torch.quantization.compress import is_real_quantized
from modelopt.torch.quantization.nn import GroupedQuantizer

_NF4_CFG = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {
            "quantizer_name": "*weight_quantizer",
            "cfg": {
                "num_bits": 4,
                "block_sizes": {-1: 64, "scale_bits": 8, "scale_block_sizes": {-1: 256}},
            },
        },
    ],
    "algorithm": "max",
}


@pytest.mark.parametrize(
    ("config", "qtensor_cls"),
    [
        (mtq.FP8_DEFAULT_CFG, qtensor.FP8QTensor),
        (mtq.INT8_DEFAULT_CFG, qtensor.INT8QTensor),
        (mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG, qtensor.INT4QTensor),
        (_NF4_CFG, qtensor.NF4QTensor),
        (mtq.NVFP4_DEFAULT_CFG, qtensor.NVFP4QTensor),
        (mtq.MXFP4_DEFAULT_CFG, qtensor.MXFP4QTensor),
        (mtq.MXFP8_DEFAULT_CFG, qtensor.MXFP8QTensor),
    ],
)
def test_deepcopy_compressed_model(config, qtensor_cls):
    """A copy keeps packed weights and loads new state independently of the original."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(128, 64)).eval()
    x = torch.randn(2, 128)
    config = copy.deepcopy(config)
    if qtensor_cls in (qtensor.NVFP4QTensor, qtensor.MXFP4QTensor, qtensor.MXFP8QTensor):
        # These activation quantizers require CUDA.
        config["quant_cfg"].append({"quantizer_name": "*input_quantizer", "enable": False})
    mtq.quantize(model, config, lambda m: m(x))
    mtq.compress(model)
    weight = model[0].weight
    assert weight.metadata["qtensor_class"] is qtensor_cls
    weight.metadata["extra"] = []

    standalone = copy.deepcopy(weight)
    copied, tied, metadata = copy.deepcopy((model, weight, weight.metadata))
    assert tied is copied[0].weight
    assert metadata is tied.metadata
    for other in (standalone, tied):
        assert isinstance(other, qtensor.QTensorWrapper)
        assert other.is_leaf and not other.requires_grad
        assert other.device == weight.device and other.dtype == weight.dtype
        assert other.data_ptr() != weight.data_ptr()
        assert torch.equal(other.view(torch.uint8), weight.view(torch.uint8))
        assert other.metadata == weight.metadata
        assert other.metadata["shape"] == (64, 128)
        assert other.metadata["extra"] is not weight.metadata["extra"]
    assert torch.equal(copied(x), model(x))

    original_bias = model[0].bias.detach().clone()
    state = {k: v.clone() for k, v in copied.state_dict().items()}
    state["0.weight"].zero_()
    state["0.bias"].fill_(3)
    copied.load_state_dict(state)
    assert isinstance(copied[0].weight, qtensor.QTensorWrapper)
    assert torch.equal(copied[0].weight.view(torch.uint8), state["0.weight"].view(torch.uint8))
    assert torch.equal(copied[0].bias, state["0.bias"])
    assert torch.equal(model[0].weight.view(torch.uint8), standalone.view(torch.uint8))
    assert torch.equal(model[0].bias, original_bias)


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
