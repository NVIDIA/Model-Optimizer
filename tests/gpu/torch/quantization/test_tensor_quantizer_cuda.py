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

"""Tests of tensor quantizer"""

import contextlib

import pytest
import torch
from _test_utils.torch.quantization.tensor_quantizer_common import (
    BlockQuantTester,
    TensorQuantizerTester,
)
from pydantic import ValidationError

from modelopt.torch.quantization import tensor_quant
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.extensions import get_cuda_ext_mx
from modelopt.torch.quantization.model_calib import enable_stats_collection, finish_stats_collection
from modelopt.torch.quantization.nn.modules import tensor_quantizer


class TestTensorQuantizerCuda(TensorQuantizerTester):
    device = "cuda"


class TestBlockQuantCuda(BlockQuantTester):
    device = "cuda"


class TestTensorQuantizerE4M3:
    @pytest.mark.parametrize(
        ("E", "M", "axis"), [(5, 2, None), (4, 3, None), (4, 3, 1), (7, 3, None)]
    )
    def test_e4m3(self, E, M, axis):  # noqa: N803
        is_error_expected = E != 4 or M != 3
        with pytest.raises(ValidationError) if is_error_expected else contextlib.nullcontext():
            e4m3_desc = QuantizerAttributeConfig(num_bits=(E, M), axis=axis)
            e4m3_quantizer = tensor_quantizer.TensorQuantizer(e4m3_desc).cuda()

            x = torch.rand(3, 6, 7, 7).cuda()

            e4m3_x = e4m3_quantizer(x)
            ref = tensor_quant.scaled_e4m3(x, e4m3_quantizer._get_amax(x), None, E, M)
            assert torch.allclose(e4m3_x, ref)

    def test_non_current_gpu(self, need_2_gpus):
        x = torch.randn(3, 4)
        e4m3_desc = QuantizerAttributeConfig(num_bits=(4, 3), axis=None)
        quantizer = tensor_quantizer.TensorQuantizer(e4m3_desc).cuda()
        xq_ref = quantizer(x.to("cuda:0"))
        xq_test = quantizer(x.to("cuda:1"))
        assert torch.allclose(xq_ref, xq_test.to("cuda:0"))


@pytest.mark.skipif(get_cuda_ext_mx() is None, reason="cuda_ext_mx is not available")
class TestTensorQuantizerfp4:
    def test_fp4(self):
        fp4_quantizer = tensor_quantizer.TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=(2, 1), block_sizes={-1: 16, "type": "dynamic", "scale_bits": (4, 3)}
            )
        ).cuda()

        x = torch.rand(2, 1, 16).cuda()

        fp4_x = fp4_quantizer(x)
        ref = tensor_quant.dynamic_block_quant(x, 16, x.abs().amax(), None, (2, 1), (4, 3))
        assert torch.allclose(fp4_x, ref)

        assert fp4_quantizer._get_amax(x) == x.abs().amax()

    @pytest.mark.parametrize("pass_through_bwd", [True, False])
    def test_fp4_backward(self, pass_through_bwd):
        fp4_quantizer = tensor_quantizer.TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=(2, 1),
                block_sizes={-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
                pass_through_bwd=pass_through_bwd,
            )
        ).cuda()

        x = torch.rand(2, 1, 16).cuda()
        with torch.no_grad():
            fp4_quantizer.amax = torch.median(x.abs())

        x.requires_grad = True
        loss = fp4_quantizer(x).sum()
        loss.backward()

        if pass_through_bwd:
            expected_grad = torch.ones_like(x.grad)
        else:
            expected_grad = torch.ones_like(x.grad) * (x.abs() <= fp4_quantizer.amax)
        assert torch.allclose(x.grad, expected_grad)

    def test_fp4_non_contiguous_input(self):
        contiguous_tensor = torch.ones(2, 16).cuda()
        large_tensor = torch.ones(2, 32).cuda()
        large_tensor[:, :16] = torch.randn(2, 16).cuda()
        non_contiguous_tensor = large_tensor[:, 16:].cuda()

        assert torch.equal(contiguous_tensor, non_contiguous_tensor)
        assert contiguous_tensor.is_contiguous()
        assert not non_contiguous_tensor.is_contiguous()

        quantizer = tensor_quantizer.TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=(2, 1),
                block_sizes={-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
                axis=None,
                enable=True,
            )
        ).cuda()
        output_contiguous = quantizer(contiguous_tensor)
        output_non_contiguous = quantizer(non_contiguous_tensor)
        assert torch.equal(output_contiguous, output_non_contiguous)

    def test_fp4_affine_bias(self):
        quantizer = tensor_quantizer.TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=(2, 1),
                block_sizes={-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
                bias={-2: None, -4: None, "type": "static"},
            )
        ).cuda()
        # Centered on the calibrated bias of 128, the values are +-6, exact NVFP4 endpoints.
        x = torch.full((1, 1, 2, 16), 122.0, device="cuda", dtype=torch.bfloat16)
        x[:, :, 1] = 134.0

        enable_stats_collection(quantizer)
        quantizer(x)
        finish_stats_collection(quantizer)

        torch.testing.assert_close(quantizer(x), x, rtol=0, atol=0)

    @pytest.mark.parametrize("use_constant_amax", [False, True])
    def test_fp4_fp8_upcast_matches_fp8_engine(self, use_constant_amax):
        """``fp8_upcast`` reproduces engines that upcast NVFP4 to FP8: global amax / 448, then E4M3."""
        cfg = {"num_bits": (2, 1), "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}}
        x = torch.randn(4, 8, 64, 128, device="cuda", dtype=torch.bfloat16) * 0.05
        x[..., :4] *= 40  # outlier channels, as in K
        quantizers = [
            tensor_quantizer.TensorQuantizer(
                QuantizerAttributeConfig(
                    **cfg, fp8_upcast=upcast, use_constant_amax=use_constant_amax
                )
            ).cuda()
            for upcast in (True, False)
        ]
        if not use_constant_amax:
            for quantizer in quantizers:
                quantizer.amax = x.float().abs().amax()
        amax = 448.0 if use_constant_amax else x.float().abs().amax()

        # The engine's NVFP4 write (block scale block_amax / (6 g) with g = amax / 448), read as FP8.
        g = amax / 448.0
        blocks = x.float().reshape(*x.shape[:-1], -1, 16)
        sf = (blocks.abs().amax(-1, keepdim=True) / (6.0 * g)).to(torch.float8_e4m3fn).float()
        # Normalized by the reciprocal of the block scale, as both kernels do; it decides E2M1 ties.
        scaled = blocks * torch.reciprocal(sf * g)
        grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
        # Round to nearest E2M1, ties to the even mantissa.
        bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device="cuda")
        mag = scaled.abs()
        idx = torch.bucketize(mag, bounds, right=True)
        tie = torch.isin(mag, bounds) & (idx % 2 == 1)
        e2m1 = grid[idx - tie.long()] * scaled.sign()
        ref = ((e2m1 * sf).to(torch.float8_e4m3fn).float() * g).reshape(x.shape).to(x.dtype)

        # The kernel, like vLLM's writer, normalizes with approximate reciprocals, which can break
        # an E2M1 tie the other way than this exactly-rounded reference.
        assert (quantizers[0](x) != ref).float().mean() < 1e-4
        assert (quantizers[1](x) != ref).float().mean() > 0.1

    def test_fp4_fp8_upcast_rounds_ties_like_vllm(self):
        """vLLM's writer normalizes 1.40625 to 1.74999988 in this block, FP4 1.5, not 2."""
        x = torch.zeros(1, 16, device="cuda", dtype=torch.bfloat16)
        x[0, 0], x[0, 1] = 5.0, 1.40625
        quantizer = tensor_quantizer.TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=(2, 1),
                block_sizes={-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
                fp8_upcast=True,
            )
        ).cuda()
        quantizer.amax = torch.tensor(5.0, device="cuda")
        assert quantizer(x)[0, 1].item() == 1.25

    def test_fp8_upcast_rejects_non_nvfp4_after_partial_update(self):
        quantizer = tensor_quantizer.TensorQuantizer(
            QuantizerAttributeConfig(
                num_bits=(2, 1),
                block_sizes={-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
                fp8_upcast=True,
            )
        ).cuda()
        quantizer.set_from_attribute_config(
            {"block_sizes": {-1: 32, "type": "dynamic", "scale_bits": (8, 0)}}
        )
        with pytest.raises(ValueError, match="only to dynamic NVFP4"):
            quantizer(torch.randn(2, 32, device="cuda"))


def test_use_constant_amax_captures_in_cuda_graph():
    """The cast-mode amax makes no host copy, so the quantizer can be captured in a CUDA graph."""
    quantizer = tensor_quantizer.TensorQuantizer(
        QuantizerAttributeConfig(num_bits=(4, 3), use_constant_amax=True)
    ).cuda()
    static_in = torch.randn(8, 64, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        quantizer(static_in)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = quantizer(static_in)

    new_in = torch.randn_like(static_in)
    static_in.copy_(new_in)
    graph.replay()
    assert torch.equal(static_out, quantizer(new_in))
