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

"""Private ONNXScript translations for quantized Dynamo export."""

import contextlib

import onnx
import onnxscript
import torch
from onnxscript.function_libs.torch_lib.tensor_typing import TFloat
from onnxscript.onnx_types import FLOAT4E2M1, FLOAT8E4M3FN
from torch import nn

from .export_onnx import onnx_dtype_map
from .nn import TensorQuantizer
from .nn.functional import normalized_hadamard_transform
from .tensor_quant import _FP8_ZERO_AMAX_THRESHOLD

__all__ = []

_OPSET = onnxscript.opset23
_TRT_OPSET = onnxscript.values.Opset(domain="trt", version=1)


@onnxscript.script(_TRT_OPSET)
def _fp8_qdq(inputs: TFloat, scale: TFloat) -> TFloat:
    quantized = _TRT_OPSET.TRT_FP8QuantizeLinear(inputs, scale)
    return _TRT_OPSET.TRT_FP8DequantizeLinear(quantized, scale)


@onnxscript.script(_TRT_OPSET)
def _int4_dq(inputs: TFloat, scale: TFloat, axis: int, block_size: int) -> TFloat:
    return _TRT_OPSET.DequantizeLinear(inputs, scale, axis=axis, block_size=block_size)


@onnxscript.script(_TRT_OPSET)
def _fp4_qdq(inputs: TFloat, block_size: int) -> TFloat:
    return _TRT_OPSET.TRT_FP4QDQ(inputs, block_size=block_size)


@onnxscript.script(_TRT_OPSET)
def _fp4_dynamic_quantize(
    inputs: TFloat, scale: TFloat, block_size: int
) -> tuple[FLOAT4E2M1[...], FLOAT8E4M3FN[...]]:
    quantized, dynamic_scale = _TRT_OPSET.TRT_FP4DynamicQuantize(
        inputs, scale, axis=-1, block_size=block_size, scale_type=17
    )
    return quantized, dynamic_scale


@onnxscript.script(_TRT_OPSET)
def _mxfp8_dynamic_qdq(inputs: TFloat, block_size: int, output_dtype: int) -> TFloat:
    quantized, scale = _TRT_OPSET.TRT_MXFP8DynamicQuantize(
        inputs, axis=-1, block_size=block_size, output_dtype=17
    )
    return _TRT_OPSET.TRT_MXFP8DequantizeLinear(
        quantized,
        scale,
        axis=-1,
        block_size=block_size,
        output_dtype=output_dtype,
    )


@onnxscript.script(_TRT_OPSET)
def _mxfp8_static_dq(inputs: TFloat, scale: TFloat, block_size: int, output_dtype: int) -> TFloat:
    return _TRT_OPSET.TRT_MXFP8DequantizeLinear(
        inputs,
        scale,
        axis=-1,
        block_size=block_size,
        output_dtype=output_dtype,
    )


def _cast(inputs, dtype: int):
    return inputs if int(inputs.dtype) == dtype else _OPSET.Cast(inputs, to=dtype)


def _resolve_dtype(inputs, high_precision_dtype: str | None) -> int:
    return (
        int(inputs.dtype) if high_precision_dtype is None else onnx_dtype_map[high_precision_dtype]
    )


def _static_shape(value) -> list[int]:
    try:
        return [int(dim) for dim in value.shape]
    except (AttributeError, TypeError, ValueError):
        raise NotImplementedError("Dynamo ONNX export does not support dynamic shapes.") from None


def _classify_quantizer(quantizer, name: str) -> str | None:
    if quantizer is None or not quantizer.is_enabled:
        return None

    num_bits = quantizer._num_bits
    block_sizes = quantizer.block_sizes or {}
    if not block_sizes and num_bits in {(4, 3), 8}:
        quant_format = "fp8" if num_bits == (4, 3) else "int8"
    elif (
        num_bits == 4
        and block_sizes.get(-1) == 128
        and block_sizes.get("type", "static") == "static"
        and "scale_bits" not in block_sizes
    ):
        quant_format = "int4"
    elif (
        num_bits == (2, 1)
        and block_sizes.get(-1) == 16
        and block_sizes.get("type") == "dynamic"
        and block_sizes.get("scale_bits") == (4, 3)
    ):
        quant_format = "nvfp4"
    elif (
        num_bits == (4, 3)
        and block_sizes.get(-1) == 32
        and block_sizes.get("type") == "dynamic"
        and block_sizes.get("scale_bits") == (8, 0)
    ):
        quant_format = "mxfp8"
    else:
        raise NotImplementedError(
            f"Dynamo ONNX export does not support quantizer '{name}' with "
            f"num_bits={num_bits!r} and block_sizes={block_sizes!r}."
        )

    # The INT4 packer clips to [-8, 7], so a narrow [-7, 7] range would change clipped weights.
    if quant_format == "int4" and (quantizer._unsigned or quantizer._narrow_range):
        raise NotImplementedError("Dynamo ONNX export supports signed full-range INT4 only.")
    if quant_format == "int8" and not quantizer._unsigned and quantizer._narrow_range:
        raise NotImplementedError("ONNX does not support signed narrow-range INT8.")
    if quant_format != "mxfp8":
        amax = getattr(quantizer, "_amax", None)
        if amax is None:
            raise ValueError(
                f"Quantizer '{name}' has not been calibrated. Calibrate it before Dynamo export."
            )
        if not torch.isfinite(amax).all() or (amax < 0).any():
            raise ValueError(f"Quantizer '{name}' has an invalid amax tensor.")
        if quant_format == "fp8" and amax.numel() != 1:
            raise NotImplementedError("Dynamo FP8 export requires per-tensor scalar amax.")
        if quant_format == "int8" and amax.squeeze().ndim > 1:
            raise NotImplementedError("Dynamo ONNX export does not support multi-axis INT8.")
    if quantizer._if_calib:
        raise ValueError(f"Quantizer '{name}' is still in calibration mode.")
    return quant_format


def _check_int8_scale_underflow(quantizer, name: str, tensor: torch.Tensor | None) -> None:
    # Eager zeroes values whose INT8 scale underflows FP16 and keeps other scales in FP32. ONNX
    # cannot, and subnormal Half scales shift clipping, so accept them only where weights are zero.
    amax = quantizer._amax.float()
    underflow = amax <= 2.0**-24
    if quantizer.trt_high_precision_dtype == "Half":
        half_scale = (amax / quantizer.maxbound).half()
        underflow |= half_scale < torch.finfo(torch.float16).smallest_normal
    if not underflow.any():
        return
    if tensor is None or tensor.detach()[torch.broadcast_to(underflow, tensor.shape)].any():
        raise ValueError(
            f"Quantizer '{name}' has an INT8 scale that underflows FP16, which Dynamo ONNX export "
            "cannot match. Calibrate it with data that reaches this layer, use Float Q/DQ "
            "precision, or disable it."
        )


def _check_nvfp4_amax(quantizer, name: str, weight: torch.Tensor | None) -> None:
    if weight is None:
        if not quantizer._amax.any():
            # Eager falls back to unit block scales, which TRT_FP4DynamicQuantize can't use.
            raise ValueError(
                f"Quantizer '{name}' has a zero NVFP4 range, which Dynamo ONNX export cannot "
                "match. Calibrate it with data that reaches this layer or disable it."
            )
        return
    # NVFP4 packing recomputes the per-tensor scale from the weight, so the calibrated amax must
    # match the weight's range. ``aminmax`` avoids a full-size ``abs`` temporary.
    effective_weight = weight.detach()
    if quantizer.rotate_is_enabled:
        try:
            effective_weight = quantizer._rotate_inputs(effective_weight)
        except ModuleNotFoundError:
            effective_weight = normalized_hadamard_transform(
                effective_weight,
                rotate_fp32=quantizer.rotate_is_fp32,
                block_size=quantizer.rotate_block_size,
                force_torch=True,
            )
    weight_amax = torch.stack(effective_weight.aminmax()).abs().amax().float()
    calib_amax = quantizer._amax.float().reshape(-1)
    if quantizer.rotate_is_enabled:
        matches = (
            bool((calib_amax == 0).all())
            if weight_amax.item() == 0.0
            else torch.allclose(calib_amax, weight_amax.reshape(1), rtol=1e-4, atol=0.0)
        )
    else:
        matches = torch.equal(calib_amax, weight_amax.reshape(1))
    if not matches:
        raise ValueError(
            f"Quantizer '{name}' has an NVFP4 amax that differs from its weight's range, which "
            "Dynamo ONNX export cannot preserve. Recalibrate it with max calibration."
        )


@contextlib.contextmanager
def _validate_dynamo_quantization(model: nn.Module):
    """Validate the helper-owned Dynamo contract and observe block-quantized ranks."""
    formats = set()
    conv_formats = set()
    block_quantizers = {}
    quantized_weights = {}
    slot_quantizers = set()
    block_formats = {"int4", "nvfp4", "mxfp8"}
    qdq_formats = {"fp8", "int8", "nvfp4", "mxfp8"}
    for module_name, module in model.named_modules():
        input_quantizer = getattr(module, "input_quantizer", None)
        weight_quantizer = getattr(module, "weight_quantizer", None)
        if input_quantizer is None and weight_quantizer is None:
            continue
        input_format = _classify_quantizer(input_quantizer, f"{module_name}.input_quantizer")
        weight_format = _classify_quantizer(weight_quantizer, f"{module_name}.weight_quantizer")
        if input_format is None and weight_format is None:
            continue
        is_conv = isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d))
        # Activation-only modules, such as quantized pooling, have no weight quantizer to match.
        if input_format in qdq_formats and (
            weight_quantizer is None or weight_format == input_format
        ):
            module_format = input_format
        elif input_format is None and (
            weight_format == "int4" or (is_conv and weight_format == "fp8")
        ):
            module_format = weight_format
        else:
            raise NotImplementedError(
                f"Dynamo ONNX export does not support the quantizer combination on '{module_name}': "
                f"input={input_format}, weight={weight_format}."
            )

        if module_format in block_formats and is_conv:
            raise NotImplementedError("Dynamo ONNX export does not support block-quantized Conv.")
        if (
            weight_format is not None
            and weight_quantizer is not None
            and weight_quantizer.rotate_back_is_enabled
        ):
            raise NotImplementedError(
                f"Dynamo ONNX export does not support rotate_back on weight quantizer "
                f"'{module_name}.weight_quantizer'; use mode='rotate' instead."
            )
        weight = getattr(module, "weight", None)
        if weight is not None:
            previous = quantized_weights.setdefault(id(weight), module_name)
            if previous != module_name:
                raise NotImplementedError(
                    "Dynamo ONNX export does not support shared quantized weights: "
                    f"'{previous}' and '{module_name}'."
                )
        for suffix, quantizer, quant_format, tensor in (
            ("input_quantizer", input_quantizer, input_format, None),
            ("weight_quantizer", weight_quantizer, weight_format, weight),
        ):
            slot_quantizers.add(id(quantizer))
            if quant_format in block_formats:
                assert quantizer is not None
                block_quantizers[id(quantizer)] = (quantizer, f"{module_name}.{suffix}")
            if quant_format == "int8":
                _check_int8_scale_underflow(quantizer, f"{module_name}.{suffix}", tensor)
            elif quant_format == "nvfp4":
                _check_nvfp4_amax(quantizer, f"{module_name}.{suffix}", tensor)
        (conv_formats if is_conv else formats).add(module_format)

    # Output and standalone quantizers emit Q/DQ too, so they need the same range checks.
    for name, module in model.named_modules():
        if not (
            isinstance(module, TensorQuantizer)
            and id(module) not in slot_quantizers
            and module.is_enabled
        ):
            continue
        amax = getattr(module, "_amax", None)
        if module._num_bits == (2, 1) and module.block_sizes and amax is not None:
            _check_nvfp4_amax(module, name, None)
        if module._num_bits != 8:
            continue
        # Preflight cannot check a runtime INT8 range for the FP16 underflow that eager zeroes.
        if amax is not None:
            _check_int8_scale_underflow(module, name, None)
        elif not module._use_constant_amax:
            raise ValueError(
                f"Quantizer '{name}' computes its INT8 range at runtime, which Dynamo ONNX export "
                "cannot check for FP16 underflow. Calibrate a static range for it or disable it."
            )

    if len(formats) > 1 and formats != {"fp8", "nvfp4"}:
        raise NotImplementedError(
            "Dynamo ONNX export supports mixed AutoQuant only for FP8 with NVFP4."
        )
    # TensorRT quantizes Conv only in FP8 or INT8, so each format pairs with one Conv format.
    expected_conv_format = "int8" if formats & {"int8", "int4"} else "fp8"
    if len(conv_formats) > 1 or (formats and conv_formats - {expected_conv_format}):
        raise NotImplementedError(
            "Dynamo ONNX export supports one Conv format per model: FP8 with FP8, NVFP4 and MXFP8 "
            "layers, and INT8 with INT8 and INT4 layers."
        )

    hooks = []
    for quantizer, name in block_quantizers.values():
        block_size = quantizer.block_sizes[-1]

        def check_shape(_module, args, *, block_size=block_size, name=name):
            inputs = args[0]
            if inputs.ndim not in (2, 3):
                raise NotImplementedError(
                    f"Dynamo ONNX block quantizer '{name}' supports rank 2 or 3 only."
                )
            if inputs.shape[-1] % block_size:
                raise NotImplementedError(
                    f"Dynamo ONNX block size {block_size} must divide the last dimension "
                    f"{inputs.shape[-1]} for '{name}'."
                )

        hooks.append(quantizer.register_forward_pre_hook(check_shape))
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


def _block_activation_shape(
    inputs, block_size: int, quantizer_type: str | None
) -> list[int] | None:
    if quantizer_type != "dynamic":
        return None
    shape = _static_shape(inputs)
    if len(shape) not in (2, 3):
        raise NotImplementedError("Dynamo ONNX block activation export supports rank 2 or 3 only.")
    if shape[-1] % block_size:
        raise NotImplementedError(
            f"Dynamo ONNX block size {block_size} must divide the last dimension {shape[-1]}."
        )
    return shape


def _translate_quantize_op(
    inputs,
    amax,
    num_bits: int,
    exponent_bits: int,
    unsigned: bool,
    narrow_range: bool,
    high_precision_dtype: str | None = None,
    block_size: int | None = None,
    axis: int | None = None,
):
    if num_bits == 8 and exponent_bits == 4:
        source_dtype = int(inputs.dtype)
        inputs = _cast(inputs, onnx.TensorProto.FLOAT)
        if amax is None:
            scale = _OPSET.CastLike(1.0, inputs)
        elif any(dim != 1 for dim in _static_shape(amax)):
            raise AssertionError(
                "E4M3 supports ONNX export only for per-tensor quantization with scalar amax."
            )
        else:
            amax = _OPSET.CastLike(amax, inputs)
            amax = _OPSET.Where(
                _OPSET.LessOrEqual(amax, _FP8_ZERO_AMAX_THRESHOLD),
                _OPSET.CastLike(1.0, amax),
                amax,
            )
            scale = _OPSET.Div(amax, _OPSET.CastLike(448.0, amax))
        output = _fp8_qdq(inputs, scale)
        return (
            output
            if source_dtype == onnx.TensorProto.FLOAT
            else _OPSET.Cast(output, to=source_dtype)
        )

    output_dtype = _resolve_dtype(inputs, high_precision_dtype)
    if num_bits == 8 and exponent_bits == 0:
        source_dtype = int(inputs.dtype)
        input_shape = _static_shape(inputs)
        if not unsigned:
            assert not narrow_range, "ONNX does not support signed narrow-range INT8."
        assert output_dtype in (
            source_dtype,
            onnx.TensorProto.FLOAT,
            onnx.TensorProto.BFLOAT16,
        ), "TensorRT strongly typed mode requires Q/DQ in the input dtype, FP32, or BF16."
        inputs = _cast(inputs, output_dtype)
        input_rank = len(input_shape)
        amax_shape = _static_shape(amax)
        quantized_axes = [index for index, dim in enumerate(amax_shape) if dim != 1]
        if len(quantized_axes) > 1:
            raise AssertionError("ONNX does not support multi-axis quantization.")
        if axis is not None:
            if not -input_rank <= axis < input_rank:
                raise ValueError(f"INT8 axis {axis} is out of bounds for input rank {input_rank}.")
            axis %= input_rank
        if not quantized_axes:
            axis = None
        elif axis is None:
            if len(amax_shape) != input_rank:
                raise ValueError("INT8 per-channel amax requires an explicit input axis.")
            axis = quantized_axes[0]
        elif len(amax_shape) == input_rank and quantized_axes[0] != axis:
            inferred_axis = quantized_axes[0]
            raise ValueError(f"INT8 axis {axis} does not match amax axis {inferred_axis}.")
        amax = _OPSET.Cast(amax, to=onnx.TensorProto.FLOAT)
        amax = _OPSET.Squeeze(amax) if axis is None else _OPSET.Reshape(amax, [-1])
        # Divide in FP32 like eager, then round the scale once to the Q/DQ dtype.
        scale = _OPSET.Div(amax, float((1 << (7 + int(unsigned))) - 1))
        if output_dtype != onnx.TensorProto.FLOAT:
            scale = _OPSET.Cast(scale, to=output_dtype)
        scale = _OPSET.Where(
            _OPSET.Equal(scale, _OPSET.CastLike(0.0, scale)), _OPSET.CastLike(1.0, scale), scale
        )
        zero_point_dtype = onnx.TensorProto.UINT8 if unsigned else onnx.TensorProto.INT8
        zero_point = _OPSET.Cast(_OPSET.Mul(amax, 0.0), to=zero_point_dtype)
        if axis is None:
            quantized = _OPSET.QuantizeLinear(inputs, scale, zero_point)
            output = _OPSET.DequantizeLinear(quantized, scale, zero_point)
        else:
            quantized = _OPSET.QuantizeLinear(inputs, scale, zero_point, axis=axis)
            output = _OPSET.DequantizeLinear(quantized, scale, zero_point, axis=axis)
        return output if output_dtype == source_dtype else _OPSET.Cast(output, to=source_dtype)

    if num_bits == 4 and exponent_bits == 0:
        if unsigned:
            raise NotImplementedError("Dynamo ONNX export supports signed INT4 only.")
        if block_size is None or axis is None:
            raise ValueError("INT4 ONNX export requires block_size and axis.")
        if amax is None:
            raise ValueError("INT4 ONNX export requires amax.")
        source_dtype = int(inputs.dtype)
        amax = _OPSET.Cast(amax, to=output_dtype)
        scale = _OPSET.Div(amax, _OPSET.CastLike(7.0, amax))
        # INT4 carriers pass a calibration axis; ONNX blocks follow the last dimension.
        output = _int4_dq(inputs, scale, -1, block_size)
        # The TRT carrier has no schema to infer metadata when input and scale dtypes differ.
        output.dtype = onnxscript.ir.DataType(output_dtype)
        output.shape = inputs.shape
        return output if output_dtype == source_dtype else _OPSET.Cast(output, to=source_dtype)

    raise NotImplementedError(
        f"Unsupported num_bits={num_bits}, exponent_bits={exponent_bits} for ONNX export."
    )


def _translate_dynamic_block_quantize_op(
    inputs,
    block_size: int,
    amax,
    num_bits: int,
    exponent_bits: int,
    scale_num_bits: int,
    scale_exponent_bits: int,
    high_precision_dtype: str | None = None,
    quantizer_type: str | None = None,
):
    activation_shape = _block_activation_shape(inputs, block_size, quantizer_type)
    format_bits = (num_bits, exponent_bits, scale_num_bits, scale_exponent_bits)

    if format_bits == (4, 2, 8, 4):
        if quantizer_type != "dynamic":
            # Keep a standard-domain op so older ONNXScript retains the default opset import.
            return _OPSET.Identity(_fp4_qdq(inputs, block_size))
        assert activation_shape is not None
        source_dtype = int(inputs.dtype)
        output_dtype = _resolve_dtype(inputs, high_precision_dtype)
        inputs = _cast(inputs, output_dtype)
        if amax is None:
            scale = _OPSET.Constant(value_float=1.0)
        else:
            scale = _OPSET.Div(_OPSET.Cast(amax, to=onnx.TensorProto.FLOAT), 2688.0)
            scale = _OPSET.Where(_OPSET.Equal(scale, 0.0), _OPSET.CastLike(1.0, scale), scale)
        quantized, dynamic_scale = _fp4_dynamic_quantize(inputs, scale, block_size)
        # ONNXScript before 0.6 may drop custom multi-output metadata during inlining.
        quantized.dtype = onnxscript.ir.DataType.FLOAT4E2M1
        dynamic_scale.dtype = onnxscript.ir.DataType.FLOAT8E4M3FN
        quantized.shape = onnxscript.ir.Shape(activation_shape)
        scale_shape = [*activation_shape[:-1], activation_shape[-1] // block_size]
        dynamic_scale.shape = onnxscript.ir.Shape(scale_shape)
        dequantized_scale = _OPSET.DequantizeLinear(dynamic_scale, scale)
        output = _OPSET.DequantizeLinear(
            quantized, dequantized_scale, axis=-1, block_size=block_size
        )
        return _OPSET.Cast(output, to=source_dtype)

    if format_bits == (8, 4, 9, 8):
        output_dtype = int(inputs.dtype)
        if quantizer_type == "dynamic":
            output = _mxfp8_dynamic_qdq(inputs, block_size, output_dtype)
        else:
            output = _mxfp8_static_dq(
                inputs, _OPSET.CastLike(1.0, inputs), block_size, output_dtype
            )
        # Keep a standard-domain op so older ONNXScript retains the default opset import.
        return _OPSET.Identity(output)

    raise NotImplementedError(
        "Unsupported block format "
        f"({exponent_bits}, {num_bits - exponent_bits - 1}) with scale format "
        f"({scale_exponent_bits}, {scale_num_bits - scale_exponent_bits - 1})."
    )


def _get_dynamo_onnx_translation_table() -> dict:
    dynamic_op = torch.ops.tensorrt.dynamic_block_quantize_op
    return {
        torch.ops.tensorrt.quantize_op.default: _translate_quantize_op,
        dynamic_op.default: _translate_dynamic_block_quantize_op,
        dynamic_op.overload: _translate_dynamic_block_quantize_op,
    }
