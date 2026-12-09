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

"""Tests of tensor quantization function and module"""

import os

import pytest
import torch
from _test_utils.torch.quantization.quant_utils import quant
from _test_utils.torch.quantization.tensor_quant_common import FakeTensorQuantTester

import modelopt.torch.kernels.quantization.gemm as triton_kernel
import modelopt.torch.quantization.utils as quant_utils
from modelopt.torch.quantization import tensor_quant
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.extensions import get_cuda_ext, get_cuda_ext_fp8, get_cuda_ext_mx
from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.quantization.qtensor import NVFP4QTensor
from modelopt.torch.quantization.tensor_quant import mx_format_map

if triton_kernel.IS_AVAILABLE:
    import triton
    import triton.language as tl

    from modelopt.torch.kernels.quantization.common.nvfp4_quant import fp8_quantize_scale

    @triton.jit
    def _fp8_quantize_scale_test_kernel(block_amax_ptr, output_ptr, global_scale_ptr):
        block_amax = tl.load(block_amax_ptr).to(tl.float32)
        global_scale = tl.load(global_scale_ptr).to(tl.float32)
        output = fp8_quantize_scale(block_amax, global_scale)
        tl.store(output_ptr, output)


NATIVE_E4M3_AVAILABLE = triton_kernel.IS_AVAILABLE and (
    os.environ.get("TRITON_INTERPRET") == "1" or torch.cuda.get_device_capability() >= (8, 9)
)


class TestFakeTensorQuantCuda(FakeTensorQuantTester):
    device = "cuda"


class TestCudaExt:
    @pytest.mark.parametrize("num_bits", [3, 4, 5, 7, 8, 11])
    @pytest.mark.parametrize("unsigned", [True, False])
    def test_cuda_ext_num_bits(self, num_bits, unsigned):
        x = torch.randn(31).cuda()

        if unsigned:
            x = x.abs()
        assert torch.allclose(
            get_cuda_ext().fake_tensor_quant(x, torch.max(torch.abs(x)), num_bits, unsigned),
            tensor_quant.fake_tensor_quant(x, torch.max(torch.abs(x)), None, num_bits, unsigned),
            rtol=0,
            atol=0,
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_cuda_ext_dtype(self, dtype):
        # Test fp16 and bf16
        x = torch.randn(31).cuda().to(dtype)
        cuda_ext_out = (
            get_cuda_ext().fake_tensor_quant(x, torch.max(torch.abs(x))).to(torch.float32)
        )
        pytorch_out = tensor_quant.fake_tensor_quant(x, torch.max(torch.abs(x)), None).to(
            torch.float32
        )
        assert torch.allclose(cuda_ext_out, pytorch_out, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("num_bits", [3, 4, 5, 7, 8, 11])
    @pytest.mark.parametrize("unsigned", [True, False])
    def test_cuda_ext_with_axis(self, dtype, num_bits, unsigned):
        x = torch.randn(3, 4, 5, 6).cuda().to(dtype)

        # amax along axis 1
        amax_torch = torch.tensor([0.8, 0.9, 0.7, 0.6]).cuda()

        if unsigned:
            x = x.abs()
        cuda_ext_out = (
            get_cuda_ext()
            .fake_tensor_quant_with_axis(x, amax_torch, 1, num_bits, unsigned)
            .to(torch.float32)
        )
        pytorch_out = tensor_quant.fake_tensor_quant(
            x, amax_torch.view(1, -1, 1, 1), None, num_bits, unsigned
        ).to(torch.float32)
        assert torch.allclose(cuda_ext_out, pytorch_out, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_cuda_ext_inplace(self, dtype):
        torch.manual_seed(1234)
        x = torch.randn(31).cuda().to(dtype)
        quant_x_ref = quant(x, torch.max(x.abs()), fake=True)
        get_cuda_ext().fake_tensor_quant_(x, torch.max(torch.abs(x)))
        if dtype == torch.bfloat16:
            assert torch.allclose(x, quant_x_ref, atol=1e-1)
        elif dtype == torch.float16:
            assert torch.allclose(x, quant_x_ref, atol=1e-3)
        else:
            assert torch.allclose(x, quant_x_ref)

    def test_cuda_ext_tiny_amax(self):
        x = torch.rand(2, 3, 4).cuda()
        amax = torch.tensor([1.0, 1.0e-26, 1.0]).cuda().unsqueeze(-1).unsqueeze(1)
        quant_x = get_cuda_ext().fake_tensor_quant_with_axis(x, amax, axis=1)
        assert quant_x[:, 1, :].sum() == 0


class TestScaledE4M3:
    @pytest.mark.parametrize("device", ["cuda", "cpu"])
    def test_e4m3_no_scale(self, device):
        x = torch.randn(4, 4, device=device, dtype=torch.float32)
        xq_ref = tensor_quant.fp8_eager(x, torch.tensor(448.0, device=x.device))
        e4m3_x = tensor_quant.scaled_e4m3(x, None, None, 4, 3)
        assert torch.allclose(e4m3_x, xq_ref, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("device", ["cuda", "cpu"])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_with_amax(self, device, dtype):
        if device == "cpu" and dtype != torch.float32:
            pytest.skip("CPU does not support non-float32 dtype")
        x = torch.randn(4, 4, device=device, dtype=dtype)
        amax = quant_utils.reduce_amax(x, axis=None, keepdims=True)
        xq_ref = tensor_quant.fp8_eager(x, amax)
        xq_test = tensor_quant.scaled_e4m3(x, amax, None, 4, 3)
        assert torch.allclose(xq_test, xq_ref)

    def test_e4m3_incontiguous(self):
        x = torch.randn(4, 4).cuda().transpose(1, 0)
        xq_ref = tensor_quant.fp8_eager(x, torch.tensor(448.0, device=x.device))
        assert not x.is_contiguous()
        e4m3_x = tensor_quant.scaled_e4m3(x, None, None, 4, 3)
        assert torch.allclose(e4m3_x, xq_ref, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("device", ["cuda", "cpu"])
    def test_backward(self, device):
        x = torch.randn(3, 7, requires_grad=True).to(device)
        labels = torch.randint(6, (3,)).type(torch.LongTensor).to(device)
        quant_x = tensor_quant.scaled_e4m3(x, None, None, 4, 3)
        x.retain_grad()
        quant_x.retain_grad()
        criterion = torch.nn.CrossEntropyLoss().to(device)
        loss = criterion(quant_x, labels)
        loss.backward()
        assert torch.allclose(quant_x.grad, x.grad)

    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_e4m3_per_channel(self, axis):
        x = torch.randn(4, 4, 4, dtype=torch.float32).cuda()
        amax = x.abs().amax(dim=[ax for ax in range(x.ndim) if ax != axis], keepdim=True)
        xq_ref = tensor_quant.fp8_eager(x, amax)
        xq_test = tensor_quant.scaled_e4m3(x, amax, None, 4, 3)
        assert torch.allclose(xq_test, xq_ref)

    @pytest.mark.parametrize("device", ["cuda", "cpu"])
    def test_zero_amax_is_finite(self, device):
        x = torch.randn(4, 4, device=device, dtype=torch.float32)
        amax = torch.zeros((1,), device=device)
        xq = tensor_quant.scaled_e4m3(x, amax, None, 4, 3)
        assert torch.isfinite(xq).all()

    def test_zero_amax_per_channel_is_finite(self):
        x = torch.randn(2, 3, 4, device="cuda", dtype=torch.float32)
        amax = torch.tensor([1.0, 0.0, 1.0], device="cuda").view(1, 3, 1)
        xq = tensor_quant.scaled_e4m3(x, amax, None, 4, 3)
        assert torch.isfinite(xq).all()

    @pytest.mark.parametrize("device", ["cuda", "cpu"])
    @pytest.mark.parametrize(
        "amax_dims", [None, (1, 2), (2,)], ids=["per_tensor", "per_channel", "multi_axis"]
    )
    def test_small_amax_scales_output(self, device, amax_dims):
        """Scaling the input and amax by a power of two scales the output by the same factor.

        A positive amax below 2**-24 is not zero and must not flush the tensor to zero.
        """
        torch.manual_seed(0)
        x = torch.randn(4, 3, 16, device=device) * 10
        amax = x.abs().amax() if amax_dims is None else x.abs().amax(amax_dims, keepdim=True)
        reference = tensor_quant.scaled_e4m3(x, amax, None, 4, 3)
        for factor in (2.0**-30, 2.0**-60):
            scaled = tensor_quant.scaled_e4m3(x * factor, amax * factor, None, 4, 3)
            assert torch.equal(scaled, reference * factor)


def _mx_fp4(extension, x, amax):
    e2m1, e4m3 = (getattr(extension.Types, mx_format_map[bits]) for bits in ((2, 1), (4, 3)))
    return extension.fused_amax_convert(x, 16, e2m1, e4m3, amax)


def _int8_inplace(extension, x, amax):
    extension.fake_tensor_quant_(x, amax, 8, False, True)
    return x


# Each extension entry point that launches a kernel: its extension, its kernels' names, whether it
# takes a per-channel amax, and how to call it.
_EXTENSION_LAUNCHES = {
    "fp8": (get_cuda_ext_fp8, "e4m3fy", False, lambda ext, x, amax: ext.fake_e4m3fy(x, amax)),
    "fp8_with_axis": (
        get_cuda_ext_fp8,
        "e4m3fy",
        True,
        lambda ext, x, amax: ext.fake_e4m3fy_with_axis(x, amax.squeeze(), 0),
    ),
    "int8": (
        get_cuda_ext,
        "fake_tensor_quant",
        False,
        lambda ext, x, amax: ext.fake_tensor_quant(x, amax, 8, False, True),
    ),
    "int8_inplace": (get_cuda_ext, "fake_tensor_quant", False, _int8_inplace),
    "int8_with_axis": (
        get_cuda_ext,
        "fake_tensor_quant",
        True,
        lambda ext, x, amax: ext.fake_tensor_quant_with_axis(x, amax.squeeze(), 0, 8, False, True),
    ),
    "mx_fp4": (get_cuda_ext_mx, "amax_and_convert", False, _mx_fp4),
}


@pytest.mark.parametrize("amax_gpu", [1, 0], ids=["amax_with_the_input", "amax_on_the_other_gpu"])
@pytest.mark.parametrize("launch", list(_EXTENSION_LAUNCHES))
def test_extension_runs_on_the_inputs_gpu(need_2_gpus, launch, amax_gpu):
    """A tensor on a GPU other than the current one is quantized by a kernel on its own GPU,
    wherever its amax is."""
    get_extension, kernel, per_channel, quantize = _EXTENSION_LAUNCHES[launch]
    extension = get_extension()
    assert extension is not None, f"the extension behind {launch} is unavailable"
    x = torch.randn(64, 16, device="cuda:1")
    amax = x.abs().amax(dim=1, keepdim=True) if per_channel else x.abs().amax()
    # A TORCH_CUDA_ARCH_LIST set before the build can leave out a GPU's architecture.
    for gpu in (0, 1):
        with torch.cuda.device(gpu):
            try:
                quantize(extension, x.to(gpu, copy=True), amax.to(gpu))
            except RuntimeError as error:
                if "no kernel image is available" not in str(error):
                    raise
                pytest.skip(f"the extension is not built for cuda:{gpu}'s architecture")
    # The reference runs on the input's GPU, current, so only the placement differs.
    with torch.cuda.device(1):
        expected = quantize(extension, x.clone(), amax.to(1))
    with torch.cuda.device(0):
        # Every call gets its own input, made outside the profile: the in-place one changes it.
        inputs, amax = x.clone(), amax.to(amax_gpu)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
            got = quantize(extension, inputs, amax)
            assert torch.cuda.current_device() == 0, "the launch did not restore the device"
    torch.testing.assert_close(got.cpu(), expected.cpu(), rtol=0, atol=0)
    # With peer access, a launch from the wrong GPU, or a kernel reading an amax left on the other
    # GPU, can still compute the right values: check the launch's GPU, and that the amax was copied.
    events = profile.events()
    assert {event.device_index for event in events if kernel in event.name} == {1}
    copied = any(event.name.startswith("Memcpy") for event in events)
    assert copied == (amax_gpu != 1), "the amax should move to the input's GPU, and only then"


class Testfp4:
    @pytest.mark.skipif(
        not hasattr(triton_kernel, "fp4_fake_quant_block"),
        reason="Per-token NVFP4 requires compute >= 8.9",
    )
    def test_nvfp4_per_token_uses_independent_live_scales(self):
        row = torch.tensor(
            [1, 0.5, -0.25, 0.125, 0, 0, 0, 0], dtype=torch.bfloat16, device="cuda"
        ).repeat(2)
        row_factors = row.new_tensor([1, 2**-16, 0]).unsqueeze(-1)
        inputs = torch.cat((row, row * 0.5, row * 0.125)) * row_factors
        quantizer = TensorQuantizer(
            QuantizerAttributeConfig(
                type="dynamic",
                backend="nvfp4_per_token",
                num_bits=(2, 1),
                block_sizes={-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
            )
        ).cuda()
        expected_row = row.new_tensor([1, 0.5, -0.25, 1 / 6, 0, 0, 0, 0]).repeat(2)
        expected = torch.cat((expected_row, expected_row * 0.5, expected_row * 0.125))
        torch.testing.assert_close(quantizer(inputs), expected * row_factors, rtol=0, atol=0)
        assert quantizer.amax is None

    @pytest.mark.skipif(
        not hasattr(triton_kernel, "fp4_fake_quant_block"),
        reason="Per-token NVFP4 requires compute >= 8.9",
    )
    @pytest.mark.parametrize("pass_through_bwd", [True, False])
    def test_nvfp4_per_token_replays_scales_bits_and_router_factor(self, pass_through_bwd):
        inputs = torch.full((1, 3, 80), 0.875, dtype=torch.bfloat16, device="cuda")
        inputs[0, 0] *= 2
        inputs[0, 0, -1] = 8192
        inputs.requires_grad_()
        token_scales = torch.tensor([[2.0, 8.0, 0.0]], device="cuda", requires_grad=True)
        block_scales = (
            inputs.new_tensor([[[1.0] * 5, [0.5] * 5, [0.0] * 5]])
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        rounding_bits = torch.full((1, 3, 10), 255, dtype=torch.uint8, device="cuda")
        valid_rows = torch.tensor([[True, True, False]], device="cuda")
        multiplier = torch.tensor([[1.0, 0.25, 0.0]], device="cuda")
        y = tensor_quant.nvfp4_fake_quant_per_token(
            inputs,
            token_scales=token_scales,
            block_scales=block_scales,
            rounding_bits=rounding_bits,
            valid_rows=valid_rows,
            row_scale_multiplier=multiplier,
            pass_through_bwd=pass_through_bwd,
        )
        expected = inputs.new_tensor([1.0, 0.5, 0.875])[None, :, None].expand_as(inputs).clone()
        expected[0, 0, -1] = 12
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        y.sum().backward()
        expected_grad = torch.ones_like(inputs)
        if not pass_through_bwd:
            expected_grad[0, 0, -1] = 0
        torch.testing.assert_close(inputs.grad, expected_grad)
        assert token_scales.grad is None

    @pytest.mark.skipif(
        not hasattr(triton_kernel, "fp4_fake_quant_block"),
        reason="NVFP4 replay requires compute >= 8.9",
    )
    @pytest.mark.parametrize("pass_through_bwd", [True, False])
    def test_nvfp4_replay_mixed_rows_and_gradient(self, pass_through_bwd):
        sample = torch.tensor(
            [0.875, -0.875, 1, -1.5, 8, -8, 0, 0.25], device="cuda", dtype=torch.bfloat16
        ).repeat(10)
        inputs = torch.stack((2 * sample, sample, sample)).unsqueeze(0)
        inputs[0, 0, -1] = 8192
        inputs.requires_grad_()
        global_amax = torch.tensor(5376.0, device="cuda", requires_grad=True)
        block_scales = (
            torch.tensor([[[1, 1, 1, 1, 1], [2, 2, 2, 2, 0], [0, 0, 0, 0, 0]]], device="cuda")
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        rounding_bits = torch.full((1, 3, 10), 0x55, dtype=torch.uint8, device="cuda")
        valid_rows = torch.tensor([[True, True, False]], device="cuda")
        multiplier = torch.tensor([[1.0, 0.25, 0.0]], device="cuda", requires_grad=True)

        outputs = tensor_quant.nvfp4_fake_quant_with_replay(
            inputs,
            global_amax,
            block_scales,
            rounding_bits,
            valid_rows,
            row_scale_multiplier=multiplier,
            pass_through_bwd=pass_through_bwd,
        )
        rounded = sample.new_tensor([0.5, -1, 1, -1.5, 6, -6, 0, 0]).repeat(10)
        expected_first = 2 * rounded
        expected_first[-1] = 12
        expected_second = rounded.clone()
        expected_second[-16:] = 0
        expected_unguided = tensor_quant.dynamic_block_quant(
            inputs.detach()[:, 2:], 16, global_amax.detach(), None, (2, 1), (4, 3)
        )
        torch.testing.assert_close(outputs[0, 0], expected_first, rtol=0, atol=0)
        torch.testing.assert_close(outputs[0, 1], expected_second, rtol=0, atol=0)
        torch.testing.assert_close(outputs[:, 2:], expected_unguided, rtol=0, atol=0)

        outputs.sum().backward()
        expected_grad = torch.ones_like(inputs)
        if not pass_through_bwd:
            expected_grad[0, 0, -1] = 0
        torch.testing.assert_close(inputs.grad, expected_grad, rtol=0, atol=0)
        assert global_amax.grad is None
        assert multiplier.grad is None

    @pytest.mark.skipif(
        not hasattr(triton_kernel, "fp4_fake_quant_block"),
        reason="NVFP4 replay requires compute >= 8.9",
    )
    def test_nvfp4_replay_matches_packed_quantization_for_same_input(self):
        generator = torch.Generator(device="cuda").manual_seed(123)
        inputs = torch.randn((80, 17), device="cuda", dtype=torch.bfloat16, generator=generator).T
        global_amax = inputs.abs().amax()
        packed, block_scales, global_scale = NVFP4QTensor.quantize(
            inputs.contiguous(), 16, weights_scaling_factor_2=global_amax.float() / 2688.0
        )
        packed_values = packed._quantized_data
        low_bits = torch.stack((packed_values & 1, (packed_values >> 4) & 1), dim=-1)
        shifts = torch.arange(8, device=inputs.device)
        rounding_bits = (low_bits.reshape(17, 10, 8) << shifts).sum(dim=-1).to(torch.uint8)

        outputs = tensor_quant.nvfp4_fake_quant_with_replay(
            inputs,
            global_amax,
            block_scales.view(torch.uint8),
            rounding_bits,
            torch.ones(17, dtype=torch.bool, device=inputs.device),
        )
        expected = packed.dequantize(
            scale=block_scales, double_scale=global_scale, block_sizes={-1: 16}
        )
        torch.testing.assert_close(outputs, expected, rtol=0, atol=0)

    @pytest.mark.skipif(not NATIVE_E4M3_AVAILABLE, reason="Native E4M3 requires compute >= 8.9")
    def test_native_block_scale_underflows_to_zero(self):
        raw_scale = 2**-11  # Below half the smallest E4M3 subnormal (2**-9).
        block_amax = torch.tensor(6.0 * raw_scale, device="cuda")
        output = torch.empty(1, device="cuda")
        global_scale = torch.tensor(1.0, device="cuda")

        _fp8_quantize_scale_test_kernel[(1,)](block_amax, output, global_scale)

        assert torch.equal(output, torch.zeros_like(output))

    @pytest.mark.skipif(not triton_kernel.IS_AVAILABLE, reason="triton kernel is not available")
    def test_zero_block_scale_zeroes_block(self):
        x = torch.ones((1, 16), device="cuda")
        output = triton_kernel.static_blockwise_fp4_fake_quant(
            x,
            amax=torch.zeros(1, device="cuda"),
            quantize_block_scales=False,
        )

        assert torch.equal(output, torch.zeros_like(output))

    @pytest.mark.skipif(not triton_kernel.IS_AVAILABLE, reason="triton kernel is not available")
    def test_static_blockwise_fp4_over_int32_numel(self):
        x = torch.randn(2**31 + 2**20, device="cuda", dtype=torch.bfloat16)
        amax = x.view(-1, 16).abs().amax(-1).float()
        output = triton_kernel.static_blockwise_fp4_fake_quant(x, amax, amax.max())
        tail = triton_kernel.static_blockwise_fp4_fake_quant(x[-4096:], amax[-256:], amax.max())

        assert torch.equal(output[-4096:], tail)

    @pytest.mark.skipif(get_cuda_ext_mx() is None, reason="cuda_ext_mx is not available")
    @pytest.mark.parametrize(
        "set_torch_dtype", [torch.float, torch.float16, torch.bfloat16], indirect=True
    )
    @pytest.mark.parametrize("block_size", [8, 16, 32])
    def test_cuda_ext_fp4(self, set_torch_dtype, block_size):
        cuda_ext_mx = get_cuda_ext_mx()
        # Test with e2m1 table values
        sign = torch.randint(0, 2, (1, 8)).cuda() * 2 - 1

        def _get_test_inputs_outputs(test_in, test_out):
            return torch.concat((test_in,) * (block_size // 8), dim=-1), torch.concat(
                (test_out,) * (block_size // 8), dim=-1
            )

        def _test_fp4_kernel(test_in, test_out, skip_triton=False):
            inputs, expected_outputs = _get_test_inputs_outputs(test_in, test_out)
            quantized_outputs = cuda_ext_mx.fused_amax_convert(
                inputs,
                16,
                getattr(cuda_ext_mx.Types, mx_format_map[(2, 1)]),
                getattr(cuda_ext_mx.Types, mx_format_map[(4, 3)]),
                inputs.abs().amax(),
            )
            assert torch.allclose(quantized_outputs, expected_outputs)
            if hasattr(triton_kernel, "fp4_fake_quant_block") and not skip_triton:
                quantized_outputs_triton = triton_kernel.fp4_fake_quant_block(
                    inputs, inputs.abs().amax()
                )
                assert torch.allclose(quantized_outputs_triton, expected_outputs)

        test_in = torch.tensor([[0, 0.5, 1, 1.5, 2, 3, 4, 6]]).cuda() * sign
        test_out = torch.tensor([[0, 0.5, 1, 1.5, 2, 3, 4, 6]]).cuda() * sign
        _test_fp4_kernel(test_in, test_out)

        # Test with e2m1 boundary values. The even indexes are rounded down and odd indexes are rounded up.
        test_in = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6]]).cuda() * sign
        test_out = torch.tensor([[0.0, 1, 1, 2, 2, 4, 4, 6]]).cuda() * sign
        # The triton kernel has a numerical issue, the values are not exactly at the boundary after scaling,
        # e.g. 0.25 -> 0.250061, this won't cause visible error for real-world quantizations.
        _test_fp4_kernel(test_in, test_out, skip_triton=True)

        # Test slightly below the e2m1 boundary values.
        # Numbers should be quantized down to the corresponding e2m1 value.
        test_in = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6]]).cuda()
        test_in[:, :-1] -= 0.1
        test_in *= sign
        test_out = torch.tensor([[0.0, 0.5, 1, 1.5, 2, 3, 4, 6]]).cuda() * sign
        _test_fp4_kernel(test_in, test_out)

        # Test slightly above the e2m1 boundary values.
        # Numbers should be quantized up to the corresponding e2m1 value.
        test_in = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6]]).cuda()
        test_in[:, :-1] += 0.1
        test_in *= sign
        test_out = torch.tensor([[0.5, 1, 1.5, 2, 3, 4, 6, 6]]).cuda() * sign
        _test_fp4_kernel(test_in, test_out)

    @pytest.mark.skipif(not triton_kernel.IS_AVAILABLE, reason="triton kernel is not available")
    @pytest.mark.parametrize(
        "set_torch_dtype", [torch.float, torch.float16, torch.bfloat16], indirect=True
    )
    @pytest.mark.parametrize("block_size", [8, 16, 32])
    @pytest.mark.parametrize("skip_scale_quant", [True, False])
    def test_static_blockwise_fp4(self, set_torch_dtype, block_size, skip_scale_quant):
        # Test with e2m1 table values
        sign = torch.randint(0, 2, (1, 8)).cuda() * 2 - 1

        def _get_test_inputs_outputs(test_in, test_out, num_blocks=4):
            return torch.concat((test_in,) * (block_size // 8), dim=-1).repeat(
                num_blocks, 1
            ), torch.concat((test_out,) * (block_size // 8), dim=-1).repeat(num_blocks, 1)

        def _test_static_fp4_kernel(test_in, test_out, amax_value=6.0):
            inputs, expected_outputs = _get_test_inputs_outputs(test_in, test_out)
            num_blocks = inputs.shape[0]
            amax = torch.full((num_blocks,), amax_value, device=inputs.device)

            quantized_outputs_triton = triton_kernel.static_blockwise_fp4_fake_quant(
                inputs, amax=amax, quantize_block_scales=not skip_scale_quant
            )

            # Only check exact values when skip_scale_quant=True
            # When scale quantization is enabled, the scale changes slightly, affecting outputs
            if skip_scale_quant:
                assert torch.allclose(quantized_outputs_triton, expected_outputs, atol=1e-6)
            else:
                assert quantized_outputs_triton.shape == expected_outputs.shape

        test_in = torch.tensor([[0, 0.5, 1, 1.5, 2, 3, 4, 6]]).cuda() * sign
        test_out = torch.tensor([[0, 0.5, 1, 1.5, 2, 3, 4, 6]]).cuda() * sign
        _test_static_fp4_kernel(test_in, test_out)

        if skip_scale_quant:
            # Test slightly below the e2m1 boundary values.
            # Numbers should be quantized down to the corresponding e2m1 value.
            test_in = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6]]).cuda()
            test_in[:, :-1] -= 0.1
            test_in *= sign
            test_out = torch.tensor([[0.0, 0.5, 1, 1.5, 2, 3, 4, 6]]).cuda() * sign
            _test_static_fp4_kernel(test_in, test_out)

            # Test slightly above the e2m1 boundary values.
            # Numbers should be quantized up to the corresponding e2m1 value.
            test_in = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6]]).cuda()
            test_in[:, :-1] += 0.1
            test_in *= sign
            test_out = torch.tensor([[0.5, 1, 1.5, 2, 3, 4, 6, 6]]).cuda() * sign
            _test_static_fp4_kernel(test_in, test_out)

    @pytest.mark.skipif(
        not hasattr(triton_kernel, "fp4_fake_quant_block"),
        reason="fp4_fake_quant_block requires compute >= 8.9",
    )
    @pytest.mark.parametrize(
        "set_torch_dtype", [torch.float, torch.float16, torch.bfloat16], indirect=True
    )
    @pytest.mark.parametrize("block_size", [16, 32, 64])
    @pytest.mark.parametrize("num_blocks", [4, 8, 16])
    def test_static_vs_dynamic_fp4_kernels(self, set_torch_dtype, block_size, num_blocks):
        """Test that static kernel with computed scales matches dynamic kernel behavior.

        The dynamic kernel computes scales dynamically from block-wise max values with FP8 quantization.
        This test verifies that the static kernel with pre-computed amax (matching dynamic kernel's logic)
        produces the same results as the dynamic kernel.
        """
        torch.manual_seed(42)

        x = torch.randn(num_blocks, block_size, dtype=torch.float32).cuda() * 10
        block_amax = x.abs().max(dim=1, keepdim=False)[0]
        global_amax = block_amax.max()
        output_static = triton_kernel.static_blockwise_fp4_fake_quant(
            x,
            amax=block_amax,
            global_amax=global_amax,
            quantize_block_scales=True,
        )
        output_dynamic = triton_kernel.fp4_fake_quant_block(
            x,
            global_amax=global_amax,
            block_size=block_size,
            tile_rows=num_blocks,
            tile_cols=block_size,
        )

        assert torch.allclose(output_static, output_dynamic, rtol=1e-3, atol=1e-5), (
            f"Static and dynamic kernels produced different outputs "
            f"(param=amax).\n"
            f"Max abs diff: {(output_static - output_dynamic).abs().max()}\n"
            f"Mean abs diff: {(output_static - output_dynamic).abs().mean()}\n"
            f"Max relative diff: {((output_static - output_dynamic).abs() / (output_dynamic.abs() + 1e-8)).max()}"
        )

    @pytest.mark.skipif(
        not hasattr(triton_kernel, "fp4_fake_quant_block"),
        reason="fp4_fake_quant_block requires compute >= 8.9",
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_fp4_kernel_scales_with_small_inputs(self, dtype):
        """Scaling the input and global amax by a power of two scales the output by the same factor.

        Blocks with small magnitudes must not be flushed to zero by an absolute scale floor.
        """
        torch.manual_seed(0)
        x = (torch.randn(8, 64, device="cuda") * 10).to(dtype)
        reference = triton_kernel.fp4_fake_quant_block(x, x.float().abs().amax())
        assert reference.abs().amax() > 0
        for factor in (2.0**-10, 2.0**-20):
            scaled = triton_kernel.fp4_fake_quant_block(x * factor, x.float().abs().amax() * factor)
            assert torch.equal(scaled, reference * factor)

    @pytest.mark.skipif(
        not hasattr(triton_kernel, "fp4_fake_quant_block"),
        reason="fp4_fake_quant_block requires compute >= 8.9",
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_fp4_kernel_per_slice_global_amax(self, dtype):
        """One global amax per index of dim 0 quantizes each slice as its own call would."""
        torch.manual_seed(0)
        # 10 rows per slice, so 16-row tiles span two slices.
        scale = torch.logspace(-2, 2, 6, device="cuda")[:, None, None]
        x = (torch.randn(6, 10, 64, device="cuda") * scale).to(dtype)
        amax = x.float().abs().amax(dim=(1, 2))
        amax[1] *= 0.5  # saturating block scales
        amax[2] = 0.0  # invalid global amaxes use a unit scale
        amax[3] = float("inf")
        expected = torch.stack(
            [triton_kernel.fp4_fake_quant_block(x[i], amax[i]) for i in range(6)]
        )
        assert torch.equal(triton_kernel.fp4_fake_quant_block(x, amax), expected)
        with pytest.raises(ValueError, match="global_amax"):
            triton_kernel.fp4_fake_quant_block(x, amax[:5])

    @pytest.mark.skipif(not triton_kernel.IS_AVAILABLE, reason="triton kernel is not available")
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_static_fp4_kernel_scales_with_small_inputs(self, dtype):
        """Static counterpart of ``test_fp4_kernel_scales_with_small_inputs``.

        A global amax below 6 * 2**-24 must not zero the FP8-quantized block scales, while an
        all-zero tensor still quantizes to zeros.
        """
        torch.manual_seed(0)
        x = (torch.randn(8, 64, device="cuda") * 10).to(dtype)
        amax = x.float().abs().view(-1, 16).amax(-1)
        reference = triton_kernel.static_blockwise_fp4_fake_quant(x, amax, amax.max())
        assert reference.abs().amax() > 0
        for factor in (2.0**-10, 2.0**-20, 2.0**-30):
            scaled = triton_kernel.static_blockwise_fp4_fake_quant(
                x * factor, amax * factor, amax.max() * factor
            )
            assert torch.equal(scaled, reference * factor)

        zeros = torch.zeros_like(x)
        output = triton_kernel.static_blockwise_fp4_fake_quant(
            zeros, torch.zeros_like(amax), torch.zeros_like(amax.max())
        )
        assert torch.equal(output, zeros)

    @pytest.mark.skipif(
        not hasattr(triton_kernel, "fp4_fake_quant_block"),
        reason="fp4_fake_quant_block requires compute >= 8.9",
    )
    @pytest.mark.parametrize("global_amax", [0.0, float("inf"), float("nan")])
    def test_fp4_kernel_invalid_global_amax_uses_unit_scale(self, global_amax):
        """A zero, inf or NaN global amax uses a unit block scale, like the CUDA extension."""
        torch.manual_seed(0)
        e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
        x = e2m1[torch.randint(0, 8, (8, 64), device="cuda")]
        x = x * (torch.randint(0, 2, x.shape, device="cuda") * 2 - 1)
        output = triton_kernel.fp4_fake_quant_block(x, torch.tensor(global_amax, device="cuda"))
        assert torch.equal(output, x)
