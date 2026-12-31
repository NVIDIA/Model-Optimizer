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

"""Implements NVFP4 quantization for efficient tensor storage and computation."""

import torch
from torch.distributed.tensor import DTensor

from ..backends.utils import fp4_compatible
from ..qtensor.base_qtensor import BaseQuantizedTensor
from ..utils import reduce_amax, reduce_block_amax, reduce_block_padding
from ..utils.numeric_utils import E2M1_MAX, E4M3_MAX, fp8_max_for_normalization

# Define conversion tables
e2m1_bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5])
e2m1_values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])

__all__ = ["NVFP4QTensor"]


def _cast_per_block_scale_to_fp8(
    per_block_scale: torch.Tensor,
    per_block_scale_max: torch.Tensor | None = None,
    fp8_max_for_normalization: float = E4M3_MAX,
) -> torch.Tensor:
    """Clamp to FP8 E4M3FN range [2**-9, 448] and cast — avoids underflow→0 / overflow→NaN.

    When ``per_block_scale_max`` is provided, first rescales as
    ``per_block_scale.float() * fp8_max_for_normalization / per_block_scale_max`` — the static-export
    path needs this because the ``[==0]=1.0`` safety net combined with a small
    ``global_amax`` can drive the rescaled value above 448 (see PR #1397).
    """
    if per_block_scale_max is not None:
        per_block_scale = per_block_scale.float() * fp8_max_for_normalization / per_block_scale_max
    return per_block_scale.clamp(min=2**-9, max=E4M3_MAX).to(torch.float8_e4m3fn)


def cutlass_fp4_scale_to_modelopt_fp4_scale(
    cutlass_scale: torch.Tensor, weight_shape: tuple[int, int]
) -> torch.Tensor:
    """Undo the cuBLAS/cutlass tiled swizzle of NVFP4 block scales (TensorRT-LLM ``fp4_quantize``).

    The swizzled scale holds 128x4 tiles, each stored as ``[row % 32, row // 32, col]``; this is the
    inverse of the rearrangement in ``swizzle_nvfp4_scales``. Returns the ``[m, n // 16]`` E4M3
    scales of an ``[m, n]`` weight with block size 16.
    """
    m, n = weight_shape
    n //= 16
    row_blocks, col_blocks = -(-m // 128), -(-n // 4)
    tiles = cutlass_scale.reshape(row_blocks, col_blocks, 32, 4, 4)
    padded = tiles.permute(0, 3, 2, 1, 4).reshape(row_blocks * 128, col_blocks * 4)
    # contiguous(): the slice is a strided view, and fp4_dequantize indexes the scale flatly.
    return padded[:m, :n].contiguous().view(torch.float8_e4m3fn)


def _reject_fp8_upcast(quantizer) -> None:
    # The NVFP4 scales exported here use the global scale amax / (6 * 448); fp8_upcast simulates amax / 448.
    if getattr(quantizer, "is_nvfp4_fp8_upcast", False):
        raise NotImplementedError("fp8_upcast quantizers export only as KV-cache scales.")


class NVFP4QTensor(BaseQuantizedTensor):
    """Implements the NVFP4 quantization on tensors for more efficient storage or computation.

    Attributes:
        quantized_data (torch.Tensor): The quantized data stored as a packed uint8 tensor.
    """

    e2m1_values_on_device = {}
    e2m1_bounds_on_device = {}
    _cast_per_block_scale_to_fp8 = staticmethod(_cast_per_block_scale_to_fp8)

    @classmethod
    def get_e2m1_values(cls, device):
        """Returns the e2m1 values on the device."""
        if device not in cls.e2m1_values_on_device:
            cls.e2m1_values_on_device[device] = e2m1_values.to(device)
        return cls.e2m1_values_on_device[device]

    @classmethod
    def get_e2m1_bounds(cls, device):
        """Returns the e2m1 values on the device."""
        if device not in cls.e2m1_bounds_on_device:
            cls.e2m1_bounds_on_device[device] = e2m1_bounds.to(device)
        return cls.e2m1_bounds_on_device[device]

    @classmethod
    def _is_static_quantizer(cls, weight_quantizer) -> bool:
        """Check if the weight quantizer is a static NVFP4 quantizer with pre-computed amax."""
        global_amax = cls._get_static_global_amax(weight_quantizer)
        return global_amax is not None

    @classmethod
    def _get_static_global_amax(cls, weight_quantizer):
        """Return global amax from live or restored static NVFP4 quantizers."""
        global_amax = getattr(weight_quantizer, "global_amax", None)
        if global_amax is None:
            global_amax = getattr(weight_quantizer, "_global_amax", None)
        return global_amax

    @classmethod
    def get_weights_scaling_factor_2_from_quantizer(cls, weight_quantizer):
        """Returns per tensor weight scaling factor from the weight_quantizer.

        Handles both static NVFP4 quantizers (using global_amax) and
        dynamic quantizers (using _amax).

        Args:
            weight_quantizer: The weight quantizer (static or dynamic).

        Returns:
            The global scaling factor as a float tensor.
        """
        _reject_fp8_upcast(weight_quantizer)
        m_fp8 = fp8_max_for_normalization(weight_quantizer)
        global_amax = cls._get_static_global_amax(weight_quantizer)
        if global_amax is not None:
            return global_amax.float() / (E2M1_MAX * m_fp8)
        else:
            assert hasattr(weight_quantizer, "_amax"), (
                "Weight quantizer does not have attribute amax"
            )
            return weight_quantizer._amax.float() / (E2M1_MAX * m_fp8)

    @classmethod
    def get_weights_scaling_factor_from_quantizer(
        cls,
        weight_quantizer,
        weight: torch.Tensor,
        weights_scaling_factor_2: torch.Tensor | None = None,
        keep_high_precision: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns quantized per block weight scaling factor from quantizer.

        Handles both static NVFP4 quantizers (with pre-computed per-block amax)
        and dynamic quantizers (computing from weight tensor).

        Args:
            weight_quantizer: The weight quantizer (static or dynamic).
            weight: The weight tensor (used for shape in static, values in dynamic).
            weights_scaling_factor_2: Optional pre-computed global scale.
            keep_high_precision: Whether to keep scales in high precision.

        Returns:
            Tuple of (per_block_scale, weights_scaling_factor_2).
        """
        block_size = weight_quantizer.block_sizes[-1]

        if weights_scaling_factor_2 is None:
            weights_scaling_factor_2 = cls.get_weights_scaling_factor_2_from_quantizer(
                weight_quantizer
            )

        if cls._is_static_quantizer(weight_quantizer):
            # Static path: use pre-computed per-block amax values from quantizer
            global_amax = cls._get_static_global_amax(weight_quantizer).float()
            # LSQ moves the per-block amax out of ``_amax``: ``amax`` resolves tied LSQ to the
            # learned ``_amax_post`` and refuses untied LSQ, whose two amaxes one scale cannot
            # hold. Plain quantizers, and the functional export's stand-ins, keep ``_amax``.
            if getattr(weight_quantizer, "_lsq", False):
                per_block_amax = weight_quantizer.amax.detach().float()
            else:
                per_block_amax = weight_quantizer._amax.float()

            # Compute scales in float
            per_block_scale_max = global_amax / E2M1_MAX
            per_block_scale = per_block_amax / E2M1_MAX
            # torch.where, to match the dynamic path below, which must avoid index_put_ on a DTensor.
            per_block_scale = torch.where(per_block_scale == 0, 1.0, per_block_scale)

            # Reshape per_block_scale to match weight's block structure
            num_blocks_per_row = weight.shape[-1] // block_size
            expected_shape = (*weight.shape[:-1], num_blocks_per_row)
            per_block_scale = per_block_scale.view(expected_shape)

            # 4/6 M=4/M=6 is folded into _amax during MSE weight calibration.
            if not keep_high_precision:
                per_block_scale = _cast_per_block_scale_to_fp8(
                    per_block_scale,
                    per_block_scale_max,
                    fp8_max_for_normalization=fp8_max_for_normalization(weight_quantizer),
                )
            return per_block_scale, weights_scaling_factor_2
        else:
            # Dynamic path: compute from weight tensor
            return cls.get_weights_scaling_factor(
                weight, block_size, weights_scaling_factor_2, keep_high_precision
            )

    @classmethod
    def get_weights_scaling_factor(
        cls,
        input: torch.Tensor,
        block_size: int,
        weights_scaling_factor_2: torch.Tensor | None = None,
        keep_high_precision: bool = False,
    ):
        """Returns quantized per block weight scaling factor from weight tensor.

        This is the dynamic path that computes scales directly from the weight values.
        For quantizers with pre-computed amax, use get_weights_scaling_factor_from_quantizer.
        """
        if weights_scaling_factor_2 is None:
            weights_scaling_factor_2 = cls.get_weights_scaling_factor_2(input)

        # Get per_block amax
        assert block_size != 0, "Block size is zero. Cannot return per_block amax for given input."

        assert input.shape[-1] % block_size == 0, (
            "Weight shape is not divisible for block size for block quantization."
        )

        # Get per block amax
        per_block_amax = reduce_block_amax(input, block_sizes={-1: block_size}).float()
        # Get per-block-scale (default M=6)
        per_block_scale = per_block_amax / (
            E2M1_MAX * weights_scaling_factor_2.to(per_block_amax.device)
        )
        # Set all zero values in scale to 1.0. torch.where, not a boolean-mask assignment: that lowers
        # to index_put_, which DTensor (a sharded weight in the distributed export) cannot dispatch.
        per_block_scale = torch.where(per_block_scale == 0, 1.0, per_block_scale)

        if not keep_high_precision:
            per_block_scale = _cast_per_block_scale_to_fp8(per_block_scale)
        return per_block_scale, weights_scaling_factor_2

    @classmethod
    def get_weights_scaling_factor_2(cls, input: torch.Tensor):
        """Returns per tensor weight scaling factor."""
        return reduce_amax(input).float() / (E2M1_MAX * E4M3_MAX)

    @classmethod
    def get_activation_scaling_factor(cls, quantizer):
        """Returns the activation scaling factor for export."""
        # TODO: Update to use module and not quantizer
        if not quantizer.is_enabled:
            return None

        _reject_fp8_upcast(quantizer)
        amax = quantizer.export_amax()

        if amax is None:
            return None

        activation_scaling_factor = amax.float() / (quantizer.maxbound * E4M3_MAX)

        assert torch.all(activation_scaling_factor > 0), (
            f" activation scaling factor {activation_scaling_factor} not positive."
        )

        return activation_scaling_factor

    @classmethod
    def _cast_fp4(cls, weight: torch.Tensor):
        """Converts tensor to uint4."""
        # A DTensor is cast on its local shard: the steps below mix it with plain tensors, which
        # DTensor refuses. The cast is elementwise, so rewrapping the result gives the same tensor.
        sharded = weight if isinstance(weight, DTensor) else None
        if sharded is not None:
            weight = sharded.to_local()
        device = weight.device

        # Extract sign and compute absolute values in one pass
        sign_bit = torch.signbit(weight).to(torch.uint8)
        weight_abs = weight.abs_()

        # Get bounds and compute ordinal values
        e2m1_bounds = cls.get_e2m1_bounds(device)
        ord = torch.searchsorted(e2m1_bounds, weight_abs, out_int32=True).to(torch.uint8)

        # Efficiently check for rounding at odd-indexed bounds [0.75, 1.75, 3.5]
        # Only need to check bounds at indices 1, 3, 5
        odd_bounds = e2m1_bounds[[1, 3, 5]]  # [0.75, 1.75, 3.5]
        equals_odd_bounds = torch.any(weight_abs.unsqueeze(-1) == odd_bounds, dim=-1).to(
            torch.uint8
        )

        # Combine sign, ordinal, and rounding adjustment
        packed = (sign_bit << 3) + ord + equals_odd_bounds
        if sharded is None:
            return packed
        # The global shape and stride as given: from_local would infer local x world, wrong for an
        # uneven shard.
        return DTensor.from_local(
            packed,
            sharded.device_mesh,
            sharded.placements,
            run_check=False,
            shape=sharded.shape,
            stride=sharded.stride(),
        )

    @classmethod
    def quantize(
        cls,
        input: torch.Tensor,
        block_size: int,
        weights_scaling_factor: torch.Tensor | None = None,
        weights_scaling_factor_2: torch.Tensor | None = None,
        keep_high_precision: bool = False,
        try_tensorrt: bool = False,
    ):
        """Converting a tensor to a quantized format based on NVFP4 quantization.

        Args:
            input (torch.Tensor): The input tensor to be quantized.
            block_size (int): The size of each block for quantization.
            weights_scaling_factor (torch.Tensor): The scaling factor for the weights.
            weights_scaling_factor_2 (torch.Tensor): The scaling factor for the weights.
            keep_high_precision (bool): Whether to keep output scales at high precision.

        Returns:
        tuple: Contains quantized data, quantized per block scaling factor, and per tensor scaling factor.
        """
        if (
            isinstance(input, DTensor)
            and weights_scaling_factor is not None
            and not isinstance(weights_scaling_factor, DTensor)
        ):
            # A plain per-block scale, as a static quantizer's, covers the whole weight.
            raise NotImplementedError(
                "NVFP4 packs a DTensor shard with the per-block scale computed off the shard "
                "(get_weights_scaling_factor), not a plain one such as a static quantizer's."
            )
        # Get original input shape
        input_shape = input.shape
        input_dtype = input.dtype

        # pad the input if needed
        input = reduce_block_padding(input, block_sizes={-1: block_size})

        if weights_scaling_factor_2 is None:
            weights_scaling_factor_2 = cls.get_weights_scaling_factor_2(input)

        # try call trtllm fp4 quantization if possible
        if (
            try_tensorrt
            and block_size == 16
            and input.is_cuda
            and input.dtype in [torch.half, torch.bfloat16]
            and weights_scaling_factor is None
            and fp4_compatible()
        ):
            try:
                import tensorrt_llm  # noqa: F401

                packed_weight, weights_scaling_factor = torch.ops.trtllm.fp4_quantize(
                    input, 1.0 / weights_scaling_factor_2, block_size, False
                )
                # weights_scaling_factor is ready for nvfp4_gemm to use;
                # however, it is different from the non trtllm version, so when dequantize,
                # it will be converted.
                return (
                    cls(input_shape, input_dtype, packed_weight),
                    weights_scaling_factor,
                    weights_scaling_factor_2,
                )
            except ImportError:
                pass

        if weights_scaling_factor is None:
            weights_scaling_factor, _ = cls.get_weights_scaling_factor(
                input, block_size, weights_scaling_factor_2
            )

        # Reshape the weight and scale factors
        original_shape = input.shape
        input = input.view((*tuple(input.shape[:-1]), -1, block_size))

        # Multiply by the correctly rounded reciprocal, as the NVFP4 fake quant kernels do: division
        # can pick a different E2M1 code at a rounding boundary. The clamp keeps the reciprocal of a
        # tiny scale finite, so zeros stay zero.
        inv_scale = (
            (weights_scaling_factor.to(torch.float32) * weights_scaling_factor_2)
            .reciprocal_()
            .clamp_(max=torch.finfo(torch.float32).max)
        )
        scaled_weight = input * inv_scale.unsqueeze(-1)

        # Reshape weights to original
        scaled_weight = scaled_weight.view(original_shape)

        if keep_high_precision:
            return scaled_weight
        # Cast weights to fp4
        q_weight = cls._cast_fp4(scaled_weight)
        # Pack weights. torch.bitwise_left_shift, not ``<< 4``: on a DTensor the operator is a silent
        # no-op, which would pack unrelated codes on the distributed export path.
        packed_weight = torch.bitwise_left_shift(q_weight[..., 1::2], 4) | q_weight[..., 0::2]
        return (
            cls(input_shape, input_dtype, packed_weight),
            weights_scaling_factor,
            weights_scaling_factor_2,
        )

    def dequantize(self, dtype: torch.dtype = None, fast=False, **kwarg):
        """Dequantze NVFP4 packed tensor to a target dtype."""
        if dtype is None:
            dtype = self.metadata["dtype"]

        def _unpack_tensor(input: torch.Tensor):
            # Initialize storage for unpacked tensor
            unpacked_shape = list(input.shape)
            unpacked_shape[-1] = unpacked_shape[-1] * 2
            unpacked = torch.empty(unpacked_shape, dtype=dtype, device=input.device)

            unpacked[..., 1::2] = input >> 4
            unpacked[..., 0::2] = input & 0x0F

            unpacked = unpacked.reshape(-1)
            unpacked = self.get_e2m1_values(input.device)[unpacked.long()]

            return unpacked.reshape(unpacked_shape)

        # Get scales from kwargs
        if kwarg["scale"].dtype == torch.uint8 and kwarg["scale"].ndim == 1:
            # If quantization is done by trtllm, convert cutlass fp4 scale to modelopt fp4 scale
            kwarg["scale"] = cutlass_fp4_scale_to_modelopt_fp4_scale(
                kwarg["scale"], self.metadata["shape"][-2:]
            )

        if fast:
            from modelopt.torch.kernels.quantization.gemm.fp4_kernel import fp4_dequantize

            return fp4_dequantize(
                self._quantized_data,
                kwarg["scale"],
                kwarg["double_scale"],
                block_size=kwarg["block_sizes"][-1],
                dtype=dtype,
            ).reshape(self.metadata["shape"])
        else:
            q_per_block_scale = (
                kwarg["scale"].to(torch.float32)
                if kwarg["scale"].dtype == torch.float8_e4m3fn
                else kwarg["scale"]
            )
            block_size = kwarg["block_sizes"][-1]
            per_block_quant_scale = kwarg["double_scale"]

            # Dequantize scales
            per_block_scale = q_per_block_scale * per_block_quant_scale

            # Unpack and unscale weights
            deq_data = _unpack_tensor(self._quantized_data)

            deq_data = deq_data.view(
                (*tuple(deq_data.shape[:-1]), -1, block_size)
            ) * per_block_scale.unsqueeze(-1)
            return deq_data.reshape(self.metadata["shape"]).to(dtype)
