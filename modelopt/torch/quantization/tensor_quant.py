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

"""Basic tensor quantization functions."""

import warnings

import torch
from torch.autograd import Function
from torch.onnx import symbolic_helper

import modelopt.torch.kernels.quantization.gemm as triton_kernel

from .config import QuantizerAttributeConfig
from .extensions import get_cuda_ext, get_cuda_ext_fp8, get_cuda_ext_mx
from .utils.numeric_utils import E4M3_MAX

mx_format_map = {
    (4, 3): "E4M3",
    (5, 2): "E5M2",
    (3, 2): "E3M2",
    (2, 3): "E2M3",
    8: "INT8",
    (8, 0): "E8M0",
    (2, 1): "E2M1",
    (1, 2): "E1M2",
    (0, 3): "E0M3",
    (3, 0): "E3M0",
}

DISABLE_TRITON_KERNEL = False

# An amax at or below this overflows the FP8 scale 448 / amax, so FP8 quantization treats it as zero.
_FP8_ZERO_AMAX_THRESHOLD = 448.0 / torch.finfo(torch.float32).max


def _nvfp4_triton_kernel_enabled() -> bool:
    """Whether dynamic NVFP4 fake quant runs on the Triton kernel (compute >= 8.9, not disabled)."""
    return (
        triton_kernel.IS_AVAILABLE
        and hasattr(triton_kernel, "fp4_fake_quant_block")
        and not DISABLE_TRITON_KERNEL
    )


def _fp8_eager(x, amax=None):
    dtype = x.dtype
    if amax is not None:
        amax = amax.to(torch.float32)
        # Like the CUDA extension, only an amax whose FP8 scale overflows is treated as zero.
        zero_amax_mask = amax <= _FP8_ZERO_AMAX_THRESHOLD
        safe_amax = torch.where(zero_amax_mask, torch.ones_like(amax), amax)
        scale = 448.0 / safe_amax
        scale_inv = 1 / scale
        x = (x.to(torch.float32) * scale).clamp(min=-448.0, max=448.0)
    x = x.to(torch.float8_e4m3fn)
    if amax is not None:
        x = x.to(torch.float32) * scale_inv
    return x.to(dtype)


def fp8_eager(x, amax):
    """Eager mode implementation of FP8 quantization."""
    return _fp8_eager(x, amax)


def scaled_e4m3_impl(
    inputs: torch.Tensor,
    amax: torch.Tensor | None = None,
) -> torch.Tensor:
    """Implementation of fake quantizing input to FP8.

    Args:
        inputs: Torch tensor.
        amax: Absolute max range of the input tensor.

    Returns:
        Input tensors faked quantized to FP8.
    """
    if (not inputs.is_cuda) or amax is None or amax.squeeze().ndim > 1:
        return fp8_eager(inputs, amax)

    cuda_ext_fp8 = get_cuda_ext_fp8(raise_if_failed=False)
    if cuda_ext_fp8 is None:
        return fp8_eager(inputs, amax)

    if amax.numel() == 1:
        outputs = cuda_ext_fp8.fake_e4m3fy(inputs, amax)
    elif amax.squeeze().ndim == 1:
        axis = amax.shape.index(amax.numel())
        outputs = cuda_ext_fp8.fake_e4m3fy_with_axis(inputs, amax.squeeze(), axis)
    return outputs


def fake_quant_impl(
    inputs: torch.Tensor,
    amax: torch.Tensor,
    num_bits=8,
    unsigned=False,
    narrow_range=True,
):
    """Implementation of fake quantizing input according to number of bits."""
    cuda_ext = get_cuda_ext()

    if amax.numel() == 1:
        outputs = cuda_ext.fake_tensor_quant(inputs, amax, num_bits, unsigned, narrow_range)
    else:
        axis = amax.shape.index(amax.numel())
        outputs = cuda_ext.fake_tensor_quant_with_axis(
            inputs, amax.squeeze(), axis, num_bits, unsigned, narrow_range
        )
    return outputs


def _quantize_impl(
    inputs: torch.Tensor,
    amax: torch.Tensor,
    num_bits: int = 8,
    exponent_bits: int = 0,
    unsigned: bool = False,
    narrow_range: bool = True,
    trt_high_precision_dtype: str | None = None,
    block_size: int | None = None,
    axis: int | None = None,
):
    if num_bits == 8 and exponent_bits == 4:
        return scaled_e4m3_impl(inputs=inputs, amax=amax)
    elif isinstance(num_bits, int):
        # CPU export executes this carrier directly; use the same math as the eager CPU fallback.
        quantize_impl = fake_quant_impl if inputs.is_cuda else _tensor_quant
        return quantize_impl(
            inputs=inputs,
            amax=amax,
            num_bits=num_bits,
            unsigned=unsigned,
            narrow_range=narrow_range,
        )
    else:
        raise ValueError(
            f"Invalid combination of (num_bits, exponent_bits): ({num_bits}, {exponent_bits})."
        )


def _quantize_impl_abstract(
    input: torch.Tensor,
    amax: torch.Tensor,
    num_bits: int = 8,
    exponent_bits: int = 0,
    unsigned: bool = False,
    narrow_range: bool = True,
    trt_high_precision_dtype: str | None = None,
    block_size: int | None = None,
    axis: int | None = None,
) -> torch.Tensor:
    """Register an abstract implementation for quantizing tensor.

    This abstract function returns an empty tensor with the same shape and dtype.
    """
    return torch.empty_like(input)


# Argument types: Tensor, int, NoneType, int, int, int, int,
def _dynamic_block_quantize_impl(
    inputs: torch.Tensor,
    block_size: int,
    amax: torch.Tensor,
    num_bits: int,
    exponent_bits: int,
    scale_num_bits: int,
    scale_exponent_bits: int,
    trt_high_precision_dtype: str | None = None,
    onnx_quantizer_type: str | None = None,
):
    scale_bits = (scale_exponent_bits, scale_num_bits - scale_exponent_bits - 1)
    if exponent_bits != 0:
        num_bits = (exponent_bits, num_bits - exponent_bits - 1)
    if num_bits in mx_format_map:
        assert scale_bits in mx_format_map, f"Scale bits should be in {mx_format_map.keys()}"
        if scale_bits != (8, 0):
            assert amax.is_cuda, "amax must be a CUDA tensor for dynamic block quantization."
            if amax.numel() != 1:
                amax = amax.amax()
        if (
            num_bits == (2, 1)  # type: ignore[comparison-overlap]
            and scale_bits == (4, 3)
            and _nvfp4_triton_kernel_enabled()
            and amax is not None
        ):
            return triton_kernel.fp4_fake_quant_block(inputs, amax, block_size=block_size)
        cuda_ext_mx = get_cuda_ext_mx(raise_if_failed=True)
        return cuda_ext_mx.fused_amax_convert(
            inputs,
            block_size,
            getattr(cuda_ext_mx.Types, mx_format_map[num_bits]),
            getattr(cuda_ext_mx.Types, mx_format_map[scale_bits]),
            amax,
        )
    else:
        raise NotImplementedError(
            f"Unsupported num_bits: {num_bits}, scale_bits: {scale_bits} for dynamic block quantization."
        )


def _dynamic_block_quantize_impl_abstract(
    inputs: torch.Tensor,
    block_size: int,
    amax: torch.Tensor,
    num_bits: int,
    exponent_bits: int,
    scale_num_bits: int,
    scale_exponent_bits: int,
    trt_high_precision_dtype: str | None = None,
    onnx_quantizer_type: str | None = None,
):
    """Register an abstract implementation for dynamic block quantization.

    This abstract function returns an empty tensor with the same shape and dtype.
    """
    return torch.empty_like(inputs)


quantize_op = _quantize_impl
dynamic_block_quantize_op = _dynamic_block_quantize_impl
# Define custom operators via torch.library if supported:
# 1. quantize_op: Applies static quantization to the input tensor using a specified amax.
# 2. dynamic_block_quantize_op: Performs blockwise double quantization with dynamically
#    determined scales, governed by the given quantization format (scale_num_bits, scale_exponent_bits).
try:
    torch.library.define(
        "tensorrt::quantize_op",
        "(Tensor input, Tensor amax, int num_bits, int exponent_bits, "
        "bool unsigned, bool narrow_range, str? trt_high_precision_dtype=None, "
        "int? block_size=None, int? axis=None) -> Tensor",
    )
    torch.library.define(
        "tensorrt::dynamic_block_quantize_op",
        "(Tensor input, int block_size, Tensor amax, int num_bits, int exponent_bits, "
        "int scale_num_bits, int scale_exponent_bits, str? trt_high_precision_dtype=None, "
        "str? onnx_quantizer_type=None) -> Tensor",
    )
    torch.library.define(
        "tensorrt::dynamic_block_quantize_op.overload",
        "(Tensor input, int block_size, None amax, int num_bits, int exponent_bits, "
        "int scale_num_bits, int scale_exponent_bits, str? trt_high_precision_dtype=None, "
        "str? onnx_quantizer_type=None) -> Tensor",
    )

    # Implement the None amax case
    def _dynamic_block_quantize_impl_none_amax(
        inputs: torch.Tensor,
        block_size: int,
        amax: None,
        num_bits: int,
        exponent_bits: int,
        scale_num_bits: int,
        scale_exponent_bits: int,
        trt_high_precision_dtype: str | None = None,
        onnx_quantizer_type: str | None = None,
    ):
        return torch.empty_like(inputs)

    # Register the implementation for both CPU and CUDA
    torch.library.impl("tensorrt::quantize_op", ["cpu", "cuda"])(_quantize_impl)
    torch.library.impl("tensorrt::dynamic_block_quantize_op", ["cpu", "cuda"])(
        _dynamic_block_quantize_impl
    )
    torch.library.impl("tensorrt::dynamic_block_quantize_op.overload", ["cpu", "cuda"])(
        _dynamic_block_quantize_impl_none_amax
    )

    # Register the fake implementation
    torch.library.register_fake("tensorrt::quantize_op")(_quantize_impl_abstract)
    torch.library.register_fake("tensorrt::dynamic_block_quantize_op")(
        _dynamic_block_quantize_impl_abstract
    )
    torch.library.register_fake("tensorrt::dynamic_block_quantize_op.overload")(
        _dynamic_block_quantize_impl_abstract
    )

    quantize_op = torch.ops.tensorrt.quantize_op
    dynamic_block_quantize_op = torch.ops.tensorrt.dynamic_block_quantize_op
except (AttributeError, RuntimeError) as e:
    # torch.library is an experimental feature, the function signatures may change overtime.
    warnings.warn(
        "Unable to register operators with torch.library. Exporting quantized models with"
        f" torch.export will not be supported.\n{e}"
    )

# Predefined descriptors
QUANT_DESC_8BIT_PER_TENSOR = QuantizerAttributeConfig(num_bits=8)
QUANT_DESC_UNSIGNED_8BIT_PER_TENSOR = QuantizerAttributeConfig(num_bits=8, unsigned=True)
QUANT_DESC_8BIT_CONV1D_WEIGHT_PER_CHANNEL = QuantizerAttributeConfig(num_bits=8, axis=(0))
QUANT_DESC_8BIT_CONV2D_WEIGHT_PER_CHANNEL = QuantizerAttributeConfig(num_bits=8, axis=(0))
QUANT_DESC_8BIT_CONV3D_WEIGHT_PER_CHANNEL = QuantizerAttributeConfig(num_bits=8, axis=(0))
QUANT_DESC_8BIT_LINEAR_WEIGHT_PER_ROW = QuantizerAttributeConfig(num_bits=8, axis=(0))
QUANT_DESC_8BIT_CONVTRANSPOSE1D_WEIGHT_PER_CHANNEL = QuantizerAttributeConfig(num_bits=8, axis=(0))
QUANT_DESC_8BIT_CONVTRANSPOSE2D_WEIGHT_PER_CHANNEL = QuantizerAttributeConfig(num_bits=8, axis=(0))
QUANT_DESC_8BIT_CONVTRANSPOSE3D_WEIGHT_PER_CHANNEL = QuantizerAttributeConfig(num_bits=8, axis=(0))


@torch.jit.script
def _fake_tensor_quant_backward(inputs, amax: torch.Tensor | None, grad_outputs):
    # Skip clip for MX formats
    if amax is None:
        return grad_outputs

    zero = grad_outputs.new_zeros(1)
    grad_inputs = torch.where(inputs.abs() <= amax, grad_outputs, zero)
    return grad_inputs


def _fake_quant_backward_function(ctx, grad_outputs, num_args=1):
    saved_tensors = ctx.saved_tensors
    if len(saved_tensors) == 0:
        return (grad_outputs,) + (None,) * (num_args - 1)
    inputs, amax = saved_tensors
    return (_fake_tensor_quant_backward(inputs, amax, grad_outputs),) + (None,) * (num_args - 1)


def _save_for_backward_if_needed(ctx, pass_through_bwd, inputs, amax):
    if not pass_through_bwd and amax is not None:
        amax = (
            amax
            if isinstance(amax, torch.Tensor)
            else torch.tensor(amax, device=inputs.device, dtype=inputs.dtype)
        )
        ctx.save_for_backward(inputs, amax)


class FakeTensorQuantFunction(Function):
    """Fake version of TensorQuantFunction use CUDA extension."""

    @staticmethod
    @symbolic_helper.parse_args("v", "t", "t", "i", "b", "b", "s", "b", "i", "i")
    def symbolic(
        g,
        inputs,
        amax,
        bias=None,
        num_bits=8,
        unsigned=False,
        narrow_range=True,
        trt_high_precision_dtype=None,
        pass_through_bwd=False,
        block_size=None,
        axis=None,
    ):
        """ONNX symbolic function."""
        from .export_onnx import export_int4, export_int8

        if num_bits == 4:
            return export_int4(
                g, inputs, amax, num_bits, trt_high_precision_dtype, block_size, axis
            )

        return export_int8(
            g, inputs, amax, num_bits, unsigned, narrow_range, trt_high_precision_dtype
        )

    @staticmethod
    def forward(
        ctx,
        inputs,
        amax,
        bias=None,
        num_bits=8,
        unsigned=False,
        narrow_range=True,
        trt_high_precision_dtype=None,
        pass_through_bwd=False,
        block_size=None,
        axis=None,
    ):
        """Forward method."""
        if bias is not None:
            inputs = inputs - bias

        _save_for_backward_if_needed(ctx, pass_through_bwd, inputs, amax)

        def legacy_quant_func():
            # The LegacyFakeTensorQuantFunction support cpu and amax with any shape that can be broadcasted to inputs.
            return _tensor_quant(inputs, amax, num_bits, unsigned, narrow_range)

        def quantize_op_func():
            return quantize_op(
                inputs,
                amax,
                num_bits=num_bits,
                exponent_bits=0,
                unsigned=unsigned,
                narrow_range=narrow_range,
                trt_high_precision_dtype=trt_high_precision_dtype,
                block_size=block_size,
                axis=axis,
            )

        if torch.compiler.is_exporting():
            outputs = quantize_op_func()
        elif not inputs.is_cuda:
            outputs = legacy_quant_func()
        else:
            try:
                outputs = quantize_op_func()
            except (AttributeError, ValueError):
                # AttributeError: cuda_ext is not imported, possibly due to CPU only installation
                # ValueError: cuda_ext is installed, but trying to perform multidimensional quantization (amax dim > 1)
                outputs = legacy_quant_func()

        if bias is not None:
            outputs = outputs + bias

        return outputs

    @staticmethod
    def backward(ctx, grad_outputs):
        """Implements straight through estimation with clipping."""
        return _fake_quant_backward_function(ctx, grad_outputs, num_args=10)


class ScaledE4M3Function(Function):
    """E4M3fy input with scale."""

    @staticmethod
    @symbolic_helper.parse_args("v", "t", "t", "i", "i", "s", "b")
    def symbolic(
        g,
        inputs,
        amax=None,
        bias=None,
        E=4,  # noqa: N803
        M=3,  # noqa: N803
        trt_high_precision_dtype=None,
        pass_through_bwd=False,
    ):
        """ONNX symbolic function."""
        from .export_onnx import export_fp8

        return export_fp8(g, inputs, amax, trt_high_precision_dtype)

    @staticmethod
    # Default values could cause errors from TorchDynamo during torch.export
    def forward(
        ctx,
        inputs,
        amax,
        bias,
        E,  # noqa: N803
        M,  # noqa: N803
        trt_high_precision_dtype=None,
        pass_through_bwd=False,
    ):
        """Forward method."""
        if E != 4 or M != 3:
            raise NotImplementedError("Only support E=4 & M=3 for now.")

        if bias is not None:
            inputs = inputs - bias

        _save_for_backward_if_needed(ctx, pass_through_bwd, inputs, amax)

        outputs = quantize_op(
            inputs,
            amax,
            num_bits=8,
            exponent_bits=4,
            unsigned=False,
            narrow_range=False,
            trt_high_precision_dtype=trt_high_precision_dtype,
        )

        if bias is not None:
            outputs = outputs + bias

        return outputs

    @staticmethod
    def backward(ctx, grad_outputs):
        """Implements straight through estimation with clipping."""
        return _fake_quant_backward_function(ctx, grad_outputs, num_args=7)


def _dynamic_block_quantize_forward(
    inputs,
    block_size,
    amax,
    num_bits,
    scale_bits,
    trt_high_precision_dtype=None,
    onnx_quantizer_type="dynamic",
):
    """Forward method."""
    if isinstance(num_bits, int):
        # special case for INT dynamic block quantization, e.g. MXINT8
        exponent_bits = 0
    else:
        assert isinstance(num_bits, tuple) and len(num_bits) == 2
        exponent_bits = num_bits[0]
        num_bits = num_bits[0] + num_bits[1] + 1
    assert isinstance(scale_bits, tuple) and len(scale_bits) == 2
    scale_exponent_bits = scale_bits[0]
    scale_num_bits = scale_bits[0] + scale_bits[1] + 1
    return dynamic_block_quantize_op(
        inputs,
        block_size,
        amax,
        num_bits,
        exponent_bits,
        scale_num_bits,
        scale_exponent_bits,
        trt_high_precision_dtype,
        onnx_quantizer_type,
    )


class DynamicBlockQuantizationFunction(Function):
    """Dynamic block quantization functional."""

    @staticmethod
    @symbolic_helper.parse_args("v", "i", "v", "t", "is", "is", "s", "s", "b")
    def symbolic(
        g,
        inputs,
        block_size,
        amax,
        bias,
        num_bits,
        scale_bits,
        trt_high_precision_dtype=None,
        onnx_quantizer_type="dynamic",
        pass_through_bwd=True,
    ):
        """ONNX symbolic function."""
        from .export_onnx import export_fp4, export_mxfp8

        if num_bits == (2, 1) and scale_bits == (4, 3):
            return export_fp4(
                g,
                inputs,
                block_size,
                amax,
                num_bits,
                trt_high_precision_dtype,
                onnx_quantizer_type,
            )
        if num_bits == (4, 3) and scale_bits == (8, 0):
            return export_mxfp8(
                g,
                inputs,
                onnx_quantizer_type,
                block_size,
            )
        raise NotImplementedError(
            f"Unsupported num_bits: {num_bits} and scale_bits: {scale_bits} for ONNX export."
        )

    @staticmethod
    def forward(
        ctx,
        inputs,
        block_size,
        amax,
        bias,
        num_bits,
        scale_bits,
        trt_high_precision_dtype=None,
        onnx_quantizer_type="dynamic",
        pass_through_bwd=True,
    ):
        """Forward method."""
        if bias is not None:
            inputs = inputs - bias

        _save_for_backward_if_needed(ctx, pass_through_bwd, inputs, amax)

        outputs = _dynamic_block_quantize_forward(
            inputs,
            block_size,
            amax,
            num_bits,
            scale_bits,
            trt_high_precision_dtype,
            onnx_quantizer_type,
        )

        if bias is not None:
            outputs = outputs + bias

        return outputs

    @staticmethod
    def backward(ctx, grad_outputs):
        """Implements straight through estimation with clipping."""
        return _fake_quant_backward_function(ctx, grad_outputs, num_args=9)


class _NVFP4ActivationFakeQuantFunction(Function):
    @staticmethod
    def forward(
        ctx,
        inputs,
        global_amax,
        block_scales,
        rounding_bits,
        valid_rows,
        row_scale_multiplier,
        token_scales,
        pass_through_bwd,
    ):
        outputs = triton_kernel.fp4_fake_quant_block(
            inputs,
            global_amax,
            block_scales=block_scales,
            rounding_bits=rounding_bits,
            valid_rows=valid_rows,
            row_scale_multiplier=row_scale_multiplier,
            token_scales=token_scales,
        )
        if not pass_through_bwd:
            amax = global_amax.reshape(()) if global_amax is not None else None
            if token_scales is not None:
                decode_scale = token_scales
                if row_scale_multiplier is not None:
                    decode_scale = decode_scale * row_scale_multiplier
                amax = torch.where(valid_rows, decode_scale * (6.0 * 448.0), torch.inf)
                amax = amax.unsqueeze(-1)
            _save_for_backward_if_needed(ctx, pass_through_bwd, inputs, amax)
        return outputs

    @staticmethod
    def backward(ctx, grad_outputs):
        return _fake_quant_backward_function(ctx, grad_outputs, num_args=8)


def _require_nvfp4_activation_kernel(inputs: torch.Tensor) -> None:
    if (
        not inputs.is_cuda
        or not _nvfp4_triton_kernel_enabled()
        or torch.cuda.get_device_capability(inputs.device) < (8, 9)
    ):
        raise RuntimeError("NVFP4 activation quantization requires Triton and CUDA compute >= 8.9.")


def nvfp4_fake_quant_with_replay(
    inputs: torch.Tensor,
    global_amax: torch.Tensor,
    block_scales: torch.Tensor,
    rounding_bits: torch.Tensor,
    valid_rows: torch.Tensor,
    *,
    row_scale_multiplier: torch.Tensor | None = None,
    pass_through_bwd: bool = True,
) -> torch.Tensor:
    """Fake-quantize NVFP4 activations using recorded scales and rounding decisions.

    Guided rows use the recorded block scales and select the bracketing E2M1
    value whose low bit matches the recorded bit. Exact E2M1 values stay on-grid,
    and values beyond the E2M1 range saturate. Other rows compute their own block
    scales and round to nearest-even using the same global scale.

    Args:
        inputs: FP32, FP16, or BF16 CUDA tensor of shape ``(..., K)``, with ``K``
            a positive multiple of 16. Requires Triton and compute capability >= 8.9.
        global_amax: Positive, finite scalar calibrated amax. The decode scale is
            ``global_amax / (6 * 448)`` and must match the scale used for recording.
        block_scales: Finite, nonnegative E4M3FN scales, stored as raw uint8 bytes with shape
            ``(..., K // 16)`` in input row and block order.
        rounding_bits: Recorded E2M1 code low bits as uint8 with shape
            ``(..., K // 8)``. Bit ``i % 8`` of byte ``i // 8`` is for column ``i``.
        valid_rows: Boolean mask of shape ``(...,)``. Metadata for false rows is ignored.
        row_scale_multiplier: Optional nonnegative, finite float multiplier of shape ``(...,)``
            for guided rows that were scaled before fake quantization. For example,
            use a router probability if training applies it before an expert GEMM
            and rollout applies it afterward.
        pass_through_bwd: Pass gradients through the input. When false, clip the
            straight-through gradient outside the calibrated range.

    Returns:
        Fake-quantized activations in the input shape and dtype. Scales and replay
        metadata are constants for autograd. All tensors must be on the same device.
    """
    _require_nvfp4_activation_kernel(inputs)
    return _NVFP4ActivationFakeQuantFunction.apply(
        inputs,
        global_amax,
        block_scales,
        rounding_bits,
        valid_rows,
        row_scale_multiplier,
        None,
        pass_through_bwd,
    )


def nvfp4_fake_quant_per_token(
    inputs: torch.Tensor,
    *,
    token_scales: torch.Tensor | None = None,
    block_scales: torch.Tensor | None = None,
    rounding_bits: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
    row_scale_multiplier: torch.Tensor | None = None,
    pass_through_bwd: bool = True,
) -> torch.Tensor:
    """Fake-quantize each row of an activation tensor to NVFP4.

    Derive a global scale from each row's live absolute maximum. Each 16-value
    block has its own E4M3 scale. When replay metadata is supplied, guided
    rows use the recorded scales and E2M1 low bits to choose between their
    bracketing codes. The remaining rows use round-to-nearest-even.

    Args:
        inputs: FP32, FP16, or BF16 CUDA tensor of shape ``(..., K)``. Requires
            Triton, compute capability >= 8.9, and a positive multiple of 16 for K.
        token_scales: Recorded FP32 row decode scales with shape ``(...,)``.
        block_scales: Recorded E4M3 scale bytes with shape ``(..., K // 16)``.
        rounding_bits: Recorded E2M1 low bits packed into uint8, least significant
            bit first, with shape ``(..., K // 8)``.
        valid_rows: Boolean mask with shape ``(...,)``. Provide all four replay
            tensors together. The data for false rows is ignored.
        row_scale_multiplier: Optional per-row factor for guided inputs scaled
            before fake quantization, such as a MoE router probability.
        pass_through_bwd: Use a straight-through gradient. When false, clip the
            gradient outside the replayed range of each guided row.

    Returns:
        Fake-quantized activations in the same shape and dtype. Replay metadata
        is constant for autograd. All tensors must be on the input device.
    """
    _require_nvfp4_activation_kernel(inputs)
    return _NVFP4ActivationFakeQuantFunction.apply(
        inputs,
        None,
        block_scales,
        rounding_bits,
        valid_rows,
        row_scale_multiplier,
        token_scales,
        pass_through_bwd,
    )


class StaticBlockwiseFP4FakeQuantFunction(Function):
    """Static blockwise FP4 fake quantization functional."""

    @staticmethod
    def forward(
        ctx,
        x,
        amax,
        global_amax=None,
        quantize_block_scales=True,
        fp8_max_for_normalization=E4M3_MAX,
        out_dtype=None,
        pass_through_bwd=False,
    ):
        """Forward method."""
        if not triton_kernel.IS_AVAILABLE:
            raise RuntimeError(
                "static_blockwise_fp4_fake_quant requires triton. "
                "Install with `pip install triton`."
            )
        _save_for_backward_if_needed(ctx, pass_through_bwd, x, amax)
        return triton_kernel.static_blockwise_fp4_fake_quant(
            x,
            amax,
            global_amax,
            quantize_block_scales,
            fp8_max_for_normalization,
            out_dtype,
        )

    @staticmethod
    def backward(ctx, grad_outputs):
        """Implements straight through estimation with clipping."""
        return _fake_quant_backward_function(ctx, grad_outputs, num_args=len(ctx.needs_input_grad))


class StackedNVFP4FakeQuantFunction(Function):
    """Dynamic NVFP4 fake quantization of stacked tensors, one global amax per slice of dim 0.

    Matches a separate :func:`dynamic_block_quant` call per slice (e.g. per expert of a fused
    ``(E, N, K)`` weight) in a single kernel launch.
    """

    @staticmethod
    def forward(ctx, inputs, amax, pass_through_bwd=True):
        """Forward method; ``amax`` holds one value per slice of ``inputs`` along dim 0."""
        clip_amax = amax.reshape(-1, *([1] * (inputs.dim() - 1)))
        _save_for_backward_if_needed(ctx, pass_through_bwd, inputs, clip_amax)
        return triton_kernel.fp4_fake_quant_block(inputs, amax)

    @staticmethod
    def backward(ctx, grad_outputs):
        """Implements straight through estimation with clipping."""
        return _fake_quant_backward_function(ctx, grad_outputs, num_args=3)


def _nvfp4_fp8_upcast_eager(inputs, amax, block_size):
    """PyTorch ``fp8_upcast`` fake quant, for CPU and GPUs without the Triton kernel.

    Follows the Triton kernel with exact arithmetic where the kernel, like the engines' NVFP4
    KV-cache writers, uses approximate reciprocals and two roundings for the block scale; rarely, an
    E2M1 tie or a block's E4M3 scale rounds differently.
    """
    shape, dtype = inputs.shape, inputs.dtype
    pad = -shape[-1] % block_size
    x = torch.nn.functional.pad(inputs.float(), (0, pad)).unflatten(-1, (-1, block_size))
    k_scale = amax.to(device=x.device, dtype=torch.float32) / 448.0
    # Like the kernel, a zero, inf or NaN amax uses a unit scale.
    k_scale = torch.where((k_scale > 0) & (k_scale < float("inf")), k_scale, 1.0)
    block_scale = x.abs().amax(-1, keepdim=True) / (6.0 * k_scale)
    block_scale = block_scale.clamp(max=448.0).to(torch.float8_e4m3fn).float()
    out_scale = torch.where(block_scale != 0, torch.reciprocal(block_scale * k_scale), 0.0)
    scaled = x.abs() * out_scale
    bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
    codes = torch.searchsorted(bounds, scaled)
    codes += torch.isin(scaled, bounds[1::2])  # ties at 0.75, 1.75 and 3.5 round to the even code
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)[codes]
    # The FP8 read: each E2M1 x block-scale product rounded once to E4M3, saturating.
    out = (e2m1.copysign(x) * block_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (out.float() * k_scale).flatten(-2)[..., : shape[-1]].to(dtype)


class NVFP4FP8UpcastFakeQuantFunction(Function):
    """Dynamic NVFP4 fake quantization read back as FP8, as engines that upcast NVFP4 to FP8 do."""

    @staticmethod
    def forward(ctx, inputs, amax, block_size=16, pass_through_bwd=True):
        """Forward method; the global scale is the FP8 tensor scale ``amax / 448``."""
        if amax.numel() != 1:  # one global scale per tensor, as in dynamic_block_quant
            amax = amax.amax()
        _save_for_backward_if_needed(ctx, pass_through_bwd, inputs, amax)
        if inputs.is_cuda and _nvfp4_triton_kernel_enabled():
            return triton_kernel.fp4_fake_quant_block(
                inputs, amax, block_size=block_size, fp8_upcast=True
            )
        return _nvfp4_fp8_upcast_eager(inputs, amax, block_size)

    @staticmethod
    def backward(ctx, grad_outputs):
        """Implements straight through estimation with clipping."""
        return _fake_quant_backward_function(ctx, grad_outputs, num_args=4)


def _tensor_quant(inputs, amax, num_bits=8, unsigned=False, narrow_range=True):
    """Shared function body between TensorQuantFunction and FakeTensorQuantFunction."""
    # Fine scale, per channel scale will be handled by broadcasting, which could be tricky. Pop a warning.
    if unsigned and inputs.min() < 0.0:
        raise TypeError("Negative values encountered in unsigned quantization.")

    # Computation can be done in FP32 to prevent potential over flow.
    input_dtype = inputs.dtype
    inputs = inputs.float()
    amax = amax.float()

    min_amax = amax.min()
    if min_amax < 0:
        raise ValueError("Negative values in amax")

    max_bound = torch.tensor((2.0 ** (num_bits - 1 + int(unsigned))) - 1.0, device=amax.device)
    if unsigned:
        min_bound = 0
    elif narrow_range:
        min_bound = -max_bound
    else:
        min_bound = -max_bound - 1
    scale = max_bound / amax

    epsilon = 1.0 / (1 << 24)
    if min_amax <= epsilon:  # Treat amax smaller than minimum representable of fp16 0
        zero_amax_mask = amax <= epsilon
        scale[zero_amax_mask] = 0  # Value quantized with amax=0 should all be 0

    outputs = torch.clamp((inputs * scale).round_(), min_bound, max_bound)

    if min_amax <= epsilon:
        scale[zero_amax_mask] = (
            1.0  # Return 1 makes more sense for values quantized to 0 with amax=0
        )
    outputs = outputs / scale

    outputs = outputs.to(input_dtype)
    return outputs


class FP4CastSTEFunction(Function):
    """FP4 cast with STE backward -- no scale/descale, just rounding."""

    @staticmethod
    def forward(ctx, x, out_dtype=None):
        """Forward pass: cast to FP4 using triton kernel.

        Args:
            x: Input tensor of shape [NUM_BLOCKS, BLOCK_SIZE].
            out_dtype: Output dtype. Defaults to x.dtype.
        """
        if not triton_kernel.IS_AVAILABLE:
            raise RuntimeError("FP4CastSTEFunction requires triton.")
        ctx.save_for_backward(x)
        return triton_kernel.static_blockwise_fp4_cast(x, out_dtype)

    @staticmethod
    def backward(ctx, grad_outputs):
        """Backward pass: STE with clip mask at ``|x| <= 6.0``."""
        (x,) = ctx.saved_tensors
        grad = torch.where(x.abs() <= 6.0, grad_outputs, torch.zeros_like(grad_outputs))
        return grad, None


class IntCastSTEFunction(Function):
    """Integer quantization cast with STE backward, analogous to FP4CastSTEFunction."""

    @staticmethod
    def forward(ctx, x, num_bits, unsigned=False, narrow_range=True):
        """Forward pass: clamp-round to integer range."""
        max_bound = (2.0 ** (num_bits - 1 + int(unsigned))) - 1.0
        if unsigned:
            min_bound = 0
        elif narrow_range:
            min_bound = -max_bound
        else:
            min_bound = -max_bound - 1
        ctx.save_for_backward(x)
        ctx.min_bound = min_bound
        ctx.max_bound = max_bound
        return torch.clamp(x.round(), min_bound, max_bound)

    @staticmethod
    def backward(ctx, grad_outputs):
        """Backward pass: STE with clip mask."""
        (x,) = ctx.saved_tensors
        grad = torch.where(
            (x >= ctx.min_bound) & (x <= ctx.max_bound),
            grad_outputs,
            torch.zeros_like(grad_outputs),
        )
        return grad, None, None, None


fake_tensor_quant = FakeTensorQuantFunction.apply
scaled_e4m3 = ScaledE4M3Function.apply
dynamic_block_quant = DynamicBlockQuantizationFunction.apply
static_blockwise_fp4_fake_quant = StaticBlockwiseFP4FakeQuantFunction.apply
stacked_nvfp4_fake_quant = StackedNVFP4FakeQuantFunction.apply
nvfp4_fp8_upcast_fake_quant = NVFP4FP8UpcastFakeQuantFunction.apply
fp4_cast_ste = FP4CastSTEFunction.apply
int_cast_ste = IntCastSTEFunction.apply
