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

"""NVFP4 quantization exporter."""

import math
from collections import defaultdict
from collections.abc import Collection, Sequence
from typing import Any

import numpy as np
import onnx
import torch
from onnx import numpy_helper

from modelopt.onnx import utils
from modelopt.onnx.logging_config import logger
from modelopt.onnx.quantization.graph_indexing import (
    get_tensor_consumer_nodes,
    get_tensor_producer_nodes,
)
from modelopt.onnx.quantization.qdq_utils import onnx_dtype_map
from modelopt.onnx.quantization.quant_utils import (
    get_weights_scaling_factor,
    get_weights_scaling_factor_2,
    quantize,
)
from modelopt.torch.quantization.qtensor import NVFP4QTensor

from .base_exporter import ONNXQuantExporter

_LARGE_CONSTANT_PROMOTION_THRESHOLD_BYTES = 64 * 1024
_MAX_CONSTANT_FOLD_TENSOR_BYTES = 1 * 1024**3
_MAX_CONSTANT_FOLD_TOTAL_BYTES = 2 * 1024**3

_ONNX_TO_TORCH_DTYPE: dict[int, torch.dtype] = {
    onnx.TensorProto.FLOAT: torch.float32,
    onnx.TensorProto.FLOAT16: torch.float16,
    onnx.TensorProto.BFLOAT16: torch.bfloat16,
    onnx.TensorProto.DOUBLE: torch.float64,
    onnx.TensorProto.INT64: torch.int64,
    onnx.TensorProto.INT32: torch.int32,
    onnx.TensorProto.INT16: torch.int16,
    onnx.TensorProto.INT8: torch.int8,
    onnx.TensorProto.UINT8: torch.uint8,
    onnx.TensorProto.BOOL: torch.bool,
}

_ONNX_DTYPE_ELEMENT_BYTES: dict[int, int] = {
    onnx.TensorProto.FLOAT: 4,
    onnx.TensorProto.FLOAT16: 2,
    onnx.TensorProto.BFLOAT16: 2,
    onnx.TensorProto.DOUBLE: 8,
    onnx.TensorProto.INT64: 8,
    onnx.TensorProto.UINT64: 8,
    onnx.TensorProto.INT32: 4,
    onnx.TensorProto.UINT32: 4,
    onnx.TensorProto.INT16: 2,
    onnx.TensorProto.UINT16: 2,
    onnx.TensorProto.INT8: 1,
    onnx.TensorProto.UINT8: 1,
    onnx.TensorProto.BOOL: 1,
    onnx.TensorProto.FLOAT8E4M3FN: 1,
    onnx.TensorProto.FLOAT8E4M3FNUZ: 1,
    onnx.TensorProto.FLOAT8E5M2: 1,
    onnx.TensorProto.FLOAT8E5M2FNUZ: 1,
}

_FOLDABLE_CONSTANT_OPS = {
    "Add",
    "Cast",
    "CastLike",
    "Concat",
    "Constant",
    "ConstantOfShape",
    "Div",
    "Equal",
    "Expand",
    "Flatten",
    "Gather",
    "Gemm",
    "Identity",
    "MatMul",
    "Mul",
    "Neg",
    "Reshape",
    "Shape",
    "Slice",
    "Split",
    "Sqrt",
    "Squeeze",
    "Sub",
    "Transpose",
    "Unsqueeze",
    "Where",
}

_POST_QDQ_TRANSFORM_OPS = {
    "Add",
    "Cast",
    "Concat",
    "Identity",
    "Mul",
    "Reshape",
    "Split",
    "Sub",
    "Transpose",
}


def _tensor_proto_nbytes(tensor: onnx.TensorProto) -> int:
    """Return the storage size in bytes of an ONNX TensorProto without requiring ml_dtypes."""
    if tensor.raw_data:
        return len(tensor.raw_data)
    elem_bytes = _ONNX_DTYPE_ELEMENT_BYTES.get(tensor.data_type)
    if elem_bytes is not None:
        return math.prod(tensor.dims) * elem_bytes
    return int(numpy_helper.to_array(tensor).nbytes)


def _tensor_proto_to_torch(tensor: onnx.TensorProto) -> torch.Tensor:
    """Convert an ONNX TensorProto (including BF16) to a CPU torch.Tensor."""
    if tensor.data_type == onnx.TensorProto.BFLOAT16:
        shape = tuple(tensor.dims)
        if tensor.raw_data:
            raw_u16 = np.frombuffer(tensor.raw_data, dtype=np.uint16).copy()
        elif tensor.int32_data:
            raw_u16 = np.asarray(tensor.int32_data, dtype=np.uint16).copy()
        else:
            raw_u16 = np.empty(0, dtype=np.uint16)
        return torch.from_numpy(raw_u16).view(torch.bfloat16).reshape(shape)
    return torch.from_numpy(np.array(numpy_helper.to_array(tensor), copy=True))


def _torch_to_tensor_proto(tensor: torch.Tensor, name: str) -> onnx.TensorProto:
    """Convert a CPU torch.Tensor (including BF16) to an ONNX TensorProto."""
    cpu_tensor = tensor.detach().cpu().contiguous()
    if cpu_tensor.dtype == torch.bfloat16:
        return onnx.helper.make_tensor(
            name=name,
            data_type=onnx.TensorProto.BFLOAT16,
            dims=list(cpu_tensor.shape),
            vals=cpu_tensor.view(torch.uint16).numpy().tobytes(),
            raw=True,
        )
    return numpy_helper.from_array(cpu_tensor.numpy(), name)


def _get_node_attrs(node: onnx.NodeProto) -> dict[str, Any]:
    return {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}


def _check_alloc_budget(shape: Sequence[int], elem_bytes: int, budget_bytes: int) -> None:
    if any(d < 0 for d in shape):
        raise ValueError(f"Invalid negative tensor dimension in shape {tuple(shape)}.")
    if math.prod(shape) * elem_bytes > budget_bytes:
        raise ValueError("Constant-folding output exceeds memory budget.")


def _infer_matmul_shape(shape_a: Sequence[int], shape_b: Sequence[int]) -> tuple[int, ...]:
    if not shape_a or not shape_b:
        raise ValueError("MatMul does not support scalar operands.")
    if len(shape_a) == 1 and len(shape_b) == 1:
        if shape_a[0] != shape_b[0]:
            raise ValueError(f"MatMul dimension mismatch: {shape_a} vs {shape_b}.")
        return ()
    if len(shape_a) == 1:
        if shape_a[0] != shape_b[-2]:
            raise ValueError(f"MatMul dimension mismatch: {shape_a} vs {shape_b}.")
        return (*shape_b[:-2], shape_b[-1])
    if len(shape_b) == 1:
        if shape_a[-1] != shape_b[0]:
            raise ValueError(f"MatMul dimension mismatch: {shape_a} vs {shape_b}.")
        return tuple(shape_a[:-1])
    if shape_a[-1] != shape_b[-2]:
        raise ValueError(f"MatMul dimension mismatch: {shape_a} vs {shape_b}.")
    batch_shape = tuple(torch.broadcast_shapes(tuple(shape_a[:-2]), tuple(shape_b[:-2])))
    return (*batch_shape, shape_a[-2], shape_b[-1])


def _needs_matmul_operand_copy(
    tensor: torch.Tensor,
    batch_dims: Sequence[int],
    mat2d: tuple[int, int],
    *,
    prepend_1d: bool,
    after_upcast: bool,
) -> bool:
    """Return True if CPU MatMul must copy ``tensor`` for batch flattening or GEMM strides."""
    meta_t = torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype, device="meta")
    if after_upcast and tensor.dtype != torch.float32:
        meta_t = meta_t.float()
    if tensor.ndim == 1:
        t_2d = meta_t.unsqueeze(0) if prepend_1d else meta_t.unsqueeze(-1)
    else:
        t_2d = meta_t
    batch_count = math.prod(batch_dims) if batch_dims else 1
    expanded_shape = (*batch_dims, *mat2d) if batch_dims else mat2d
    flat_shape = (batch_count, *mat2d)
    try:
        flat_view = t_2d.expand(expanded_shape).view(flat_shape)
    except RuntimeError:
        return True
    rows, cols = mat2d
    if batch_count == 0 or rows == 0 or cols == 0:
        return False
    s_batch, s_row, s_col = flat_view.stride()
    if batch_count > 1 and s_batch < rows * cols:
        return True
    row_major_ok = (cols <= 1 or s_col == 1) and (rows <= 1 or s_row >= cols)
    col_major_ok = (rows <= 1 or s_row == 1) and (cols <= 1 or s_col >= rows)
    return not (row_major_ok or col_major_ok)


def _extract_constant_node_tensor(node: onnx.NodeProto, budget_bytes: int) -> torch.Tensor:
    attrs = _get_node_attrs(node)
    if "value" in attrs and isinstance(attrs["value"], onnx.TensorProto):
        if _tensor_proto_nbytes(attrs["value"]) > budget_bytes:
            raise ValueError("Constant node tensor exceeds memory budget.")
        return _tensor_proto_to_torch(attrs["value"])
    if "value_float" in attrs:
        _check_alloc_budget((), 4, budget_bytes)
        return torch.tensor(float(attrs["value_float"]), dtype=torch.float32)
    if "value_floats" in attrs:
        vals_f = list(attrs["value_floats"])
        _check_alloc_budget((len(vals_f),), 4, budget_bytes)
        return torch.tensor(vals_f, dtype=torch.float32)
    if "value_int" in attrs:
        _check_alloc_budget((), 8, budget_bytes)
        return torch.tensor(int(attrs["value_int"]), dtype=torch.int64)
    if "value_ints" in attrs:
        vals_i = list(attrs["value_ints"])
        _check_alloc_budget((len(vals_i),), 8, budget_bytes)
        return torch.tensor(vals_i, dtype=torch.int64)
    raise NotImplementedError(f"Unsupported Constant node attributes on '{node.name}'.")


def _evaluate_constant_node(
    node: onnx.NodeProto,
    inputs: list[torch.Tensor | None],
    *,
    max_tensor_bytes: int = _MAX_CONSTANT_FOLD_TENSOR_BYTES,
    remaining_budget_bytes: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Evaluate a single constant-foldable ONNX node on CPU under torch.no_grad."""
    op = node.op_type
    attrs = _get_node_attrs(node)
    budget_bytes = (
        max_tensor_bytes
        if remaining_budget_bytes is None
        else min(max_tensor_bytes, remaining_budget_bytes)
    )

    if op == "Constant":
        return (_extract_constant_node_tensor(node, budget_bytes),)
    if op == "Identity":
        assert inputs[0] is not None
        return (inputs[0],)
    if op == "Cast":
        assert inputs[0] is not None
        to_dtype = _ONNX_TO_TORCH_DTYPE.get(int(attrs["to"]))
        if to_dtype is None:
            raise NotImplementedError(f"Unsupported Cast target dtype {attrs['to']}.")
        if to_dtype != inputs[0].dtype:
            _check_alloc_budget(
                inputs[0].shape, torch.empty((), dtype=to_dtype).element_size(), budget_bytes
            )
        return (inputs[0].to(to_dtype),)
    if op == "CastLike":
        assert inputs[0] is not None and inputs[1] is not None
        if inputs[1].dtype != inputs[0].dtype:
            _check_alloc_budget(inputs[0].shape, inputs[1].element_size(), budget_bytes)
        return (inputs[0].to(inputs[1].dtype),)
    if op == "Neg":
        assert inputs[0] is not None
        _check_alloc_budget(inputs[0].shape, inputs[0].element_size(), budget_bytes)
        return (-inputs[0],)
    if op == "Sqrt":
        assert inputs[0] is not None
        x = inputs[0]
        if x.dtype in (torch.float16, torch.bfloat16):
            _check_alloc_budget(x.shape, 4, budget_bytes)
            if math.prod(x.shape) * (4 + x.element_size()) > budget_bytes:
                raise ValueError("Sqrt temporary allocation exceeds memory budget.")
            return (x.float().sqrt_().to(x.dtype),)
        _check_alloc_budget(x.shape, x.element_size(), budget_bytes)
        return (torch.sqrt(x),)
    if op in {"Add", "Sub", "Mul", "Div"}:
        assert inputs[0] is not None and inputs[1] is not None
        a, b = inputs[0], inputs[1]
        out_shape = tuple(torch.broadcast_shapes(a.shape, b.shape))
        out_dtype = (
            torch.get_default_dtype()
            if op == "Div"
            and (a.is_floating_point() or b.is_floating_point())
            and not (a.is_floating_point() and b.is_floating_point())
            else torch.promote_types(a.dtype, b.dtype)
        )
        _check_alloc_budget(
            out_shape, torch.empty((), dtype=out_dtype).element_size(), budget_bytes
        )
        if op == "Add":
            return (a + b,)
        if op == "Sub":
            return (a - b,)
        if op == "Mul":
            return (a * b,)
        if not a.is_floating_point() and not b.is_floating_point():
            return (torch.div(a, b, rounding_mode="trunc"),)
        return (a / b,)
    if op == "Equal":
        assert inputs[0] is not None and inputs[1] is not None
        out_shape = tuple(torch.broadcast_shapes(inputs[0].shape, inputs[1].shape))
        _check_alloc_budget(out_shape, 1, budget_bytes)
        return (inputs[0] == inputs[1],)
    if op == "Where":
        assert inputs[0] is not None and inputs[1] is not None and inputs[2] is not None
        out_shape = tuple(torch.broadcast_shapes(inputs[0].shape, inputs[1].shape, inputs[2].shape))
        out_dtype = torch.promote_types(inputs[1].dtype, inputs[2].dtype)
        _check_alloc_budget(
            out_shape, torch.empty((), dtype=out_dtype).element_size(), budget_bytes
        )
        return (torch.where(inputs[0].bool(), inputs[1], inputs[2]),)
    if op == "Reshape":
        assert inputs[0] is not None and inputs[1] is not None
        data = inputs[0]
        shape = [int(d) for d in inputs[1].to(torch.int64).tolist()]
        if not int(attrs.get("allowzero", 0)):
            shape = [data.shape[i] if d == 0 else d for i, d in enumerate(shape)]
        return (data.reshape(shape),)
    if op == "Flatten":
        assert inputs[0] is not None
        data = inputs[0]
        axis = int(attrs.get("axis", 1))
        if axis < 0:
            axis += data.ndim
        return (data.reshape(math.prod(data.shape[:axis]), math.prod(data.shape[axis:])),)
    if op == "Shape":
        assert inputs[0] is not None
        dims = list(inputs[0].shape)
        start = int(attrs.get("start", 0))
        end = attrs.get("end")
        end_idx = None if end is None else int(end)
        sliced_dims = dims[start:end_idx]
        _check_alloc_budget((len(sliced_dims),), 8, budget_bytes)
        return (torch.tensor(sliced_dims, dtype=torch.int64),)
    if op == "ConstantOfShape":
        assert inputs[0] is not None
        shape = [int(d) for d in inputs[0].to(torch.int64).tolist()]
        val_attr = attrs.get("value")
        if isinstance(val_attr, onnx.TensorProto):
            fill_tensor = _tensor_proto_to_torch(val_attr).reshape(())
            _check_alloc_budget(shape, fill_tensor.element_size(), budget_bytes)
            return (torch.full(shape, fill_tensor.item(), dtype=fill_tensor.dtype),)
        _check_alloc_budget(shape, 4, budget_bytes)
        return (torch.zeros(shape, dtype=torch.float32),)
    if op == "Expand":
        assert inputs[0] is not None and inputs[1] is not None
        target_shape = tuple(int(d) for d in inputs[1].to(torch.int64).tolist())
        if any(d < 0 for d in target_shape):
            raise ValueError(f"Invalid negative dimension in Expand: {target_shape}.")
        broadcast_shape = torch.broadcast_shapes(inputs[0].shape, target_shape)
        _check_alloc_budget(broadcast_shape, inputs[0].element_size(), budget_bytes)
        return (inputs[0].expand(broadcast_shape),)
    if op == "Transpose":
        assert inputs[0] is not None
        perm = attrs.get("perm")
        if perm is None:
            perm_list = list(reversed(range(inputs[0].ndim)))
        else:
            perm_list = [int(p) for p in perm]
        return (inputs[0].permute(perm_list),)
    if op == "Concat":
        axis = int(attrs["axis"])
        tensors = [t for t in inputs if t is not None]
        if not tensors:
            raise ValueError("Concat requires at least one tensor input.")
        axis_norm = axis + tensors[0].ndim if axis < 0 else axis
        concat_shape = list(tensors[0].shape)
        concat_shape[axis_norm] = sum(t.shape[axis_norm] for t in tensors)
        _check_alloc_budget(concat_shape, tensors[0].element_size(), budget_bytes)
        return (torch.cat(tensors, dim=axis),)
    if op == "Split":
        assert inputs[0] is not None
        data = inputs[0]
        axis = int(attrs.get("axis", 0))
        if len(inputs) > 1 and inputs[1] is not None:
            split_sizes = [int(s) for s in inputs[1].to(torch.int64).tolist()]
            return tuple(torch.split(data, split_sizes, dim=axis))
        if "split" in attrs:
            split_sizes = [int(s) for s in attrs["split"]]
            return tuple(torch.split(data, split_sizes, dim=axis))
        num_outputs = int(attrs.get("num_outputs", len(node.output)))
        if num_outputs <= 0:
            raise ValueError(f"Invalid Split num_outputs={num_outputs}.")
        dim_size = data.shape[axis]
        if dim_size == 0:
            split_sizes = [0] * num_outputs
        else:
            chunk_size = math.ceil(dim_size / num_outputs)
            last_size = dim_size - chunk_size * (num_outputs - 1)
            if last_size <= 0:
                raise ValueError(
                    f"Cannot split dimension of size {dim_size} into {num_outputs} non-empty chunks."
                )
            split_sizes = [chunk_size] * (num_outputs - 1) + [last_size]
        return tuple(torch.split(data, split_sizes, dim=axis))
    if op == "Unsqueeze":
        assert inputs[0] is not None
        data = inputs[0]
        raw_axes = (
            inputs[1].to(torch.int64).tolist()
            if len(inputs) > 1 and inputs[1] is not None
            else list(attrs["axes"])
        )
        out_rank = data.ndim + len(raw_axes)
        axes = sorted(int(ax) + out_rank if int(ax) < 0 else int(ax) for ax in raw_axes)
        out = data
        for ax in axes:
            out = out.unsqueeze(ax)
        return (out,)
    if op == "Squeeze":
        assert inputs[0] is not None
        data = inputs[0]
        if len(inputs) > 1 and inputs[1] is not None:
            raw_axes = inputs[1].to(torch.int64).tolist()
        elif "axes" in attrs:
            raw_axes = list(attrs["axes"])
        else:
            return (data.squeeze(),)
        axes = sorted(
            (int(ax) + data.ndim if int(ax) < 0 else int(ax) for ax in raw_axes), reverse=True
        )
        out = data
        for ax in axes:
            out = out.squeeze(ax)
        return (out,)
    if op == "Gather":
        assert inputs[0] is not None and inputs[1] is not None
        data, raw_indices = inputs[0], inputs[1]
        axis = int(attrs.get("axis", 0))
        if axis < 0:
            axis += data.ndim
        gather_shape = (*data.shape[:axis], *raw_indices.shape, *data.shape[axis + 1 :])
        _check_alloc_budget(gather_shape, data.element_size(), budget_bytes)
        indices = raw_indices.to(torch.int64)
        dim_size = data.shape[axis]
        indices = torch.where(indices < 0, indices + dim_size, indices)
        sel: list[slice | torch.Tensor] = [slice(None)] * axis + [indices]
        return (data[tuple(sel)],)
    if op == "Slice":
        assert inputs[0] is not None
        data = inputs[0]
        if len(inputs) >= 3 and inputs[1] is not None and inputs[2] is not None:
            starts = [int(v) for v in inputs[1].to(torch.int64).tolist()]
            ends = [int(v) for v in inputs[2].to(torch.int64).tolist()]
            axes = (
                [int(v) for v in inputs[3].to(torch.int64).tolist()]
                if len(inputs) >= 4 and inputs[3] is not None
                else list(range(len(starts)))
            )
            steps = (
                [int(v) for v in inputs[4].to(torch.int64).tolist()]
                if len(inputs) >= 5 and inputs[4] is not None
                else [1] * len(starts)
            )
        else:
            starts = [int(v) for v in attrs["starts"]]
            ends = [int(v) for v in attrs["ends"]]
            axes = [int(v) for v in attrs["axes"]] if "axes" in attrs else list(range(len(starts)))
            steps = [1] * len(starts)
        out = data
        for st_val, en_val, ax_val, step_val in zip(starts, ends, axes, steps):
            if step_val == 0:
                raise ValueError("Slice step cannot be zero.")
            ax = ax_val + out.ndim if ax_val < 0 else ax_val
            dim_len = out.shape[ax]
            if dim_len == 0:
                s, e, slice_len = 0, 0, 0
            elif step_val > 0:
                s = max(0, min(dim_len, st_val + dim_len if st_val < 0 else st_val))
                e = max(0, min(dim_len, en_val + dim_len if en_val < 0 else en_val))
                slice_len = max(0, math.ceil((e - s) / step_val))
            else:
                s = max(0, min(dim_len - 1, st_val + dim_len if st_val < 0 else st_val))
                e = max(-1, min(dim_len - 1, en_val + dim_len if en_val < 0 else en_val))
                slice_len = max(0, math.ceil((s - e) / (-step_val)))
            step_shape = (*out.shape[:ax], slice_len, *out.shape[ax + 1 :])
            _check_alloc_budget(step_shape, out.element_size(), budget_bytes)
            idx = (
                torch.arange(s, e, step_val, dtype=torch.int64)
                if slice_len > 0
                else torch.empty(0, dtype=torch.int64)
            )
            sel_slice: list[slice | torch.Tensor] = [slice(None)] * ax + [idx]
            out = out[tuple(sel_slice)]
        return (out,)
    if op == "MatMul":
        assert inputs[0] is not None and inputs[1] is not None
        a, b = inputs[0], inputs[1]
        matmul_shape = _infer_matmul_shape(a.shape, b.shape)
        out_dtype = torch.promote_types(a.dtype, b.dtype)
        out_elem_bytes = torch.empty((), dtype=out_dtype).element_size()
        use_fp32 = a.dtype in (torch.float16, torch.bfloat16) or b.dtype in (
            torch.float16,
            torch.bfloat16,
        )
        work_elem_bytes = 4 if use_fp32 else out_elem_bytes
        _check_alloc_budget(matmul_shape, work_elem_bytes, budget_bytes)
        work_out_bytes = math.prod(matmul_shape) * work_elem_bytes
        upcast_bytes = (a.numel() * 4 if use_fp32 and a.dtype != torch.float32 else 0) + (
            b.numel() * 4 if use_fp32 and b.dtype != torch.float32 else 0
        )
        backend_copy_bytes = 0
        if a.ndim > 1 or b.ndim > 1:
            batch_dims = (
                matmul_shape[:-2]
                if a.ndim >= 2 and b.ndim >= 2
                else (matmul_shape[:-1] if (a.ndim > 2 or b.ndim > 2) else ())
            )
            batch_count = math.prod(batch_dims) if batch_dims else 1
            a_mat2d = (1, a.shape[0]) if a.ndim == 1 else (a.shape[-2], a.shape[-1])
            b_mat2d = (b.shape[0], 1) if b.ndim == 1 else (b.shape[-2], b.shape[-1])
            if _needs_matmul_operand_copy(
                a, batch_dims, a_mat2d, prepend_1d=True, after_upcast=use_fp32
            ):
                backend_copy_bytes += batch_count * math.prod(a_mat2d) * work_elem_bytes
            if _needs_matmul_operand_copy(
                b, batch_dims, b_mat2d, prepend_1d=False, after_upcast=use_fp32
            ):
                backend_copy_bytes += batch_count * math.prod(b_mat2d) * work_elem_bytes
        extra_copy_bytes = upcast_bytes + backend_copy_bytes
        convert_out_bytes = (
            math.prod(matmul_shape) * out_elem_bytes
            if use_fp32 and out_dtype != torch.float32
            else 0
        )
        if (
            max(work_out_bytes + extra_copy_bytes, work_out_bytes + convert_out_bytes)
            > budget_bytes
        ):
            raise ValueError("MatMul temporary allocation exceeds memory budget.")
        if use_fp32:
            return (torch.matmul(a.float(), b.float()).to(out_dtype),)
        return (torch.matmul(a, b),)
    if op == "Gemm":
        assert inputs[0] is not None and inputs[1] is not None
        a, b = inputs[0], inputs[1]
        alpha = float(attrs.get("alpha", 1.0))
        beta = float(attrs.get("beta", 1.0))
        if int(attrs.get("transA", 0)):
            a = a.T
        if int(attrs.get("transB", 0)):
            b = b.T
        mm_shape = _infer_matmul_shape(a.shape, b.shape)
        gemm_shape = (
            tuple(torch.broadcast_shapes(mm_shape, inputs[2].shape))
            if len(inputs) > 2 and inputs[2] is not None
            else mm_shape
        )
        out_dtype = a.dtype
        out_elem_bytes = a.element_size()
        use_fp32 = a.dtype in (torch.float16, torch.bfloat16) or b.dtype in (
            torch.float16,
            torch.bfloat16,
        )
        _check_alloc_budget(gemm_shape, 4 if use_fp32 else out_elem_bytes, budget_bytes)
        if use_fp32:
            fp32_out_bytes = math.prod(gemm_shape) * 4
            upcast_bytes = (a.numel() * 4 if a.dtype != torch.float32 else 0) + (
                b.numel() * 4 if b.dtype != torch.float32 else 0
            )
            bias_phase_bytes = fp32_out_bytes + (
                inputs[2].numel() * 4
                if len(inputs) > 2 and inputs[2] is not None and inputs[2].dtype != torch.float32
                else 0
            )
            if mm_shape != gemm_shape:
                bias_phase_bytes += math.prod(mm_shape) * 4
            convert_out_bytes = (
                math.prod(gemm_shape) * out_elem_bytes if out_dtype != torch.float32 else 0
            )
            if (
                max(
                    fp32_out_bytes + upcast_bytes,
                    bias_phase_bytes,
                    fp32_out_bytes + convert_out_bytes,
                )
                > budget_bytes
            ):
                raise ValueError("Gemm temporary allocation exceeds memory budget.")
            out = torch.matmul(a.float(), b.float())
            if alpha != 1.0:
                out.mul_(alpha)
            if len(inputs) > 2 and inputs[2] is not None:
                if out.shape == gemm_shape:
                    out.add_(inputs[2].float(), alpha=beta)
                else:
                    out = out + beta * inputs[2].float()
            return (out.to(out_dtype),)
        out = alpha * torch.matmul(a, b)
        if len(inputs) > 2 and inputs[2] is not None:
            out = out + beta * inputs[2]
        return (out,)
    raise NotImplementedError(f"Unsupported constant-folding op '{op}'.")


def _collect_outer_scope_captures(subgraph: onnx.GraphProto) -> set[str]:
    local_names = {value.name for value in subgraph.input if value.name} | {
        init.name for init in subgraph.initializer if init.name
    }
    local_names.update(output_name for node in subgraph.node for output_name in node.output)
    captures: set[str] = set()
    for node in subgraph.node:
        captures.update(
            input_name for input_name in node.input if input_name and input_name not in local_names
        )
        for attr in node.attribute:
            nested = []
            if attr.type == onnx.AttributeProto.GRAPH:
                nested.append(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                nested.extend(attr.graphs)
            for nested_graph in nested:
                captures.update(
                    input_name
                    for input_name in _collect_outer_scope_captures(nested_graph)
                    if input_name not in local_names
                )
    return captures


def _collect_referenced_tensor_names(graph: onnx.GraphProto) -> set[str]:
    """Return all tensor names still referenced by nodes, graph outputs, or nested subgraphs."""
    referenced = {out.name for out in graph.output if out.name}
    for node in graph.node:
        referenced.update(inp for inp in node.input if inp)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                referenced.update(_collect_outer_scope_captures(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    referenced.update(_collect_outer_scope_captures(subgraph))
    return referenced


_DERIVED_FP4_SUFFIXES = ("_f4", "_f8_scale", "_f8_scale_f32_scale", "_f32_scale")


def _collect_used_graph_names(graph: onnx.GraphProto) -> set[str]:
    used_names = {
        val.name for val in (*graph.input, *graph.output, *graph.value_info) if val.name
    } | {init.name for init in graph.initializer if init.name}
    used_names.update(
        sparse.values.name for sparse in graph.sparse_initializer if sparse.values.name
    )
    for node in graph.node:
        used_names.update(name for name in node.input if name)
        used_names.update(name for name in node.output if name)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                used_names.update(_collect_used_graph_names(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    used_names.update(_collect_used_graph_names(subgraph))
    return used_names


def _has_derived_fp4_collision(base_name: str, used_names: Collection[str]) -> bool:
    return any(f"{base_name}{suffix}" in used_names for suffix in _DERIVED_FP4_SUFFIXES)


def _make_unique_tensor_name(
    graph: onnx.GraphProto,
    base_name: str,
    *,
    reserve_fp4_derived: bool = False,
    used_names: set[str] | None = None,
) -> str:
    """Mint a tensor/initializer name that does not collide with any existing name in ``graph``."""
    if used_names is None:
        used_names = _collect_used_graph_names(graph)

    def _is_available(candidate: str) -> bool:
        if candidate in used_names:
            return False
        return not (reserve_fp4_derived and _has_derived_fp4_collision(candidate, used_names))

    if _is_available(base_name):
        return base_name
    suffix = 1
    while not _is_available(f"{base_name}_{suffix}"):
        suffix += 1
    return f"{base_name}_{suffix}"


def _materialize_weight_initializer(
    graph: onnx.GraphProto,
    target_name: str,
    *,
    initializers: dict[str, onnx.TensorProto] | None = None,
    producers: dict[str, Any] | None = None,
    consumer_node: onnx.NodeProto | None = None,
    consumer_input_index: int = 0,
    max_tensor_bytes: int = _MAX_CONSTANT_FOLD_TENSOR_BYTES,
    max_total_bytes: int = _MAX_CONSTANT_FOLD_TOTAL_BYTES,
) -> bool:
    """Fold a static Constant or constant subgraph into a graph initializer with safe DCE."""
    graph_inputs = {inp.name for inp in graph.input if inp.name}
    if target_name in graph_inputs:
        return False
    if initializers is None:
        initializers = {init.name: init for init in graph.initializer}
    static_initializers = {
        name: init for name, init in initializers.items() if name not in graph_inputs
    }
    if target_name in static_initializers:
        return True
    producer_map: dict[str, Any] = (
        get_tensor_producer_nodes(graph, get_initializer_producers=True)
        if producers is None
        else producers
    )
    if target_name not in producer_map or not isinstance(producer_map[target_name], onnx.NodeProto):
        return False

    # Iterative post-order topological sort of the upstream constant subgraph.
    # Key nodes by their unique SSA output tuple rather than id(node) because protobuf upb
    # wrappers can be reallocated across iterations and GraphProto mutations.
    def _node_key(node: onnx.NodeProto) -> tuple[str, ...]:
        return tuple(node.output)

    state: dict[str, int] = {}
    subgraph_nodes: list[onnx.NodeProto] = []
    seen_nodes: set[tuple[str, ...]] = set()
    stack: list[tuple[str, bool]] = [(target_name, False)]

    while stack:
        tensor_name, post_visit = stack.pop()
        if post_visit:
            state[tensor_name] = 2
            producer = producer_map.get(tensor_name)
            if isinstance(producer, onnx.NodeProto):
                key = _node_key(producer)
                if key not in seen_nodes:
                    seen_nodes.add(key)
                    subgraph_nodes.append(producer)
            continue

        if tensor_name in graph_inputs:
            return False
        if tensor_name in static_initializers:
            continue
        cur_state = state.get(tensor_name, 0)
        if cur_state == 2:
            continue
        if cur_state == 1:
            return False

        producer = producer_map.get(tensor_name)
        if not isinstance(producer, onnx.NodeProto):
            return False
        if (
            producer.domain not in {"", "ai.onnx"}
            or producer.op_type not in _FOLDABLE_CONSTANT_OPS
            or not any(producer.output)
        ):
            return False
        if any(
            attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
            for attr in producer.attribute
        ):
            return False

        state[tensor_name] = 1
        stack.append((tensor_name, True))
        stack.extend(
            (inp_name, False)
            for inp_name in reversed(producer.input)
            if inp_name and inp_name not in static_initializers and state.get(inp_name, 0) != 2
        )

    # Reference-count intermediate values so dead temporaries are evicted promptly and enforce
    # per-tensor + cumulative retained byte budgets during CPU evaluation.
    remaining_uses: dict[str, int] = defaultdict(int)
    remaining_uses[target_name] += 1
    for node in subgraph_nodes:
        for inp_name in node.input:
            if inp_name:
                remaining_uses[inp_name] += 1

    env: dict[str, torch.Tensor] = {}
    env_bytes: dict[str, int] = {}
    retained_bytes = 0

    def _eval_step(node: onnx.NodeProto) -> bool:
        nonlocal retained_bytes
        node_inputs: list[torch.Tensor | None] = []
        for inp_name in node.input:
            if not inp_name:
                node_inputs.append(None)
            elif inp_name in env:
                node_inputs.append(env[inp_name])
            elif inp_name in static_initializers:
                init_proto = static_initializers[inp_name]
                proto_bytes = _tensor_proto_nbytes(init_proto)
                if proto_bytes > max_tensor_bytes or retained_bytes + proto_bytes > max_total_bytes:
                    return False
                val = _tensor_proto_to_torch(init_proto)
                val_bytes = val.numel() * val.element_size()
                if val_bytes > max_tensor_bytes or retained_bytes + val_bytes > max_total_bytes:
                    return False
                env[inp_name] = val
                env_bytes[inp_name] = val_bytes
                retained_bytes += val_bytes
                node_inputs.append(val)
            else:
                return False
        remaining_budget = max_total_bytes - retained_bytes
        if remaining_budget < 0:
            return False
        outputs = _evaluate_constant_node(
            node,
            node_inputs,
            max_tensor_bytes=max_tensor_bytes,
            remaining_budget_bytes=remaining_budget,
        )
        if len(outputs) != len(node.output):
            return False
        for out_name, out_val in zip(node.output, outputs):
            if not out_name:
                continue
            out_bytes = out_val.numel() * out_val.element_size()
            if out_bytes > max_tensor_bytes:
                return False
            if remaining_uses.get(out_name, 0) > 0:
                if retained_bytes + out_bytes > max_total_bytes:
                    return False
                if out_val.untyped_storage().nbytes() > out_bytes:
                    out_val = out_val.clone()
                env[out_name] = out_val
                env_bytes[out_name] = out_bytes
                retained_bytes += out_bytes
        for inp_name in node.input:
            if not inp_name:
                continue
            remaining_uses[inp_name] -= 1
            if remaining_uses[inp_name] == 0 and inp_name in env:
                retained_bytes -= env_bytes.pop(inp_name, 0)
                env.pop(inp_name, None)
        return True

    try:
        with torch.no_grad():
            for node in subgraph_nodes:
                if not _eval_step(node):
                    return False
    except (KeyError, ValueError, RuntimeError, NotImplementedError, TypeError):
        return False

    if target_name not in env:
        return False

    # Safe dead-code elimination for nodes and initializers owned exclusively by the folded subgraph.
    use_counts: dict[str, int] = defaultdict(int)
    for node in graph.node:
        for inp_name in node.input:
            if inp_name:
                use_counts[inp_name] += 1

    pinned_tensors = {out.name for out in graph.output if out.name}
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                pinned_tensors.update(_collect_outer_scope_captures(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    pinned_tensors.update(_collect_outer_scope_captures(subgraph))

    used_names = _collect_used_graph_names(graph)
    target_producer = producer_map[target_name]
    assert isinstance(target_producer, onnx.NodeProto)
    can_replace_producer = (
        target_name not in pinned_tensors
        and not _has_derived_fp4_collision(target_name, used_names)
        and all(
            not out_name
            or (
                out_name not in pinned_tensors
                and (out_name == target_name or use_counts[out_name] == 0)
            )
            for out_name in target_producer.output
        )
    )

    if can_replace_producer:
        init_name = target_name
    else:
        if consumer_node is None:
            return False
        init_name = _make_unique_tensor_name(
            graph,
            f"{target_name}_fp4_init",
            reserve_fp4_derived=True,
            used_names=used_names,
        )
        consumer_node.input[consumer_input_index] = init_name
        use_counts[target_name] -= 1
        use_counts[init_name] += 1

    materialized = _torch_to_tensor_proto(env[target_name], init_name)
    graph.initializer.append(materialized)
    initializers[init_name] = materialized
    producer_map[init_name] = materialized

    replaced_output = target_name if can_replace_producer else None
    dead_node_keys: set[tuple[str, ...]] = set()
    dead_initializer_names: set[str] = set()
    for node in reversed(subgraph_nodes):
        can_remove = True
        for out_name in node.output:
            if not out_name:
                continue
            if out_name in pinned_tensors:
                can_remove = False
                break
            if out_name != replaced_output and use_counts[out_name] > 0:
                can_remove = False
                break
        if not can_remove:
            continue
        dead_node_keys.add(_node_key(node))
        for out_name in node.output:
            if out_name and out_name != replaced_output:
                producer_map.pop(out_name, None)
        for inp_name in node.input:
            if not inp_name:
                continue
            use_counts[inp_name] -= 1
            if (
                inp_name in static_initializers
                and inp_name != init_name
                and use_counts[inp_name] == 0
                and inp_name not in pinned_tensors
            ):
                dead_initializer_names.add(inp_name)

    if dead_node_keys:
        for idx in reversed(range(len(graph.node))):
            if _node_key(graph.node[idx]) in dead_node_keys:
                del graph.node[idx]
    if dead_initializer_names:
        for idx in reversed(range(len(graph.initializer))):
            if graph.initializer[idx].name in dead_initializer_names:
                del graph.initializer[idx]
        for name in dead_initializer_names:
            initializers.pop(name, None)
            producer_map.pop(name, None)

    return True


def _reject_overridable_fp4_weight_inputs(
    graph: onnx.GraphProto, fp4_qdq_nodes: Sequence[onnx.NodeProto]
) -> None:
    graph_input_names = {inp.name for inp in graph.input if inp.name}
    for node in fp4_qdq_nodes:
        if node.input and node.input[0] in graph_input_names:
            raise ValueError(
                f"TRT_FP4QDQ weight '{node.input[0]}' is an overridable graph input and cannot be "
                "statically packed."
            )


def _needs_fp4_weight_materialization(
    graph: onnx.GraphProto,
    fp4_qdq_nodes: Sequence[onnx.NodeProto],
    initializer_names: Collection[str],
) -> bool:
    marker_inputs = [node.input[0] for node in fp4_qdq_nodes]
    if any(name not in initializer_names for name in marker_inputs) or len(
        set(marker_inputs)
    ) < len(marker_inputs):
        return True
    used_names = _collect_used_graph_names(graph)
    return any(_has_derived_fp4_collision(name, used_names) for name in marker_inputs)


def _materialize_fp4_weight_initializers(onnx_model: onnx.ModelProto) -> None:
    """Materialize static TRT_FP4QDQ weight inputs and give each marker a distinct weight name."""
    graph = onnx_model.graph
    fp4_qdq_nodes = [node for node in graph.node if node.op_type == "TRT_FP4QDQ"]
    if not fp4_qdq_nodes:
        return
    _reject_overridable_fp4_weight_inputs(graph, fp4_qdq_nodes)
    initializers = {init.name: init for init in graph.initializer}
    if not _needs_fp4_weight_materialization(graph, fp4_qdq_nodes, initializers):
        return
    producers: dict[str, Any] = get_tensor_producer_nodes(graph, get_initializer_producers=True)
    used_names = _collect_used_graph_names(graph)
    claimed_weights: set[str] = set()
    cloned_sources: set[str] = set()
    for node in fp4_qdq_nodes:
        weight_name = node.input[0]
        if weight_name not in initializers:
            if _materialize_weight_initializer(
                graph,
                weight_name,
                initializers=initializers,
                producers=producers,
                consumer_node=node,
                consumer_input_index=0,
            ):
                weight_name = node.input[0]
                used_names = _collect_used_graph_names(graph)
        if weight_name in initializers and (
            weight_name in claimed_weights or _has_derived_fp4_collision(weight_name, used_names)
        ):
            orig_weight_name = weight_name
            dup_name = _make_unique_tensor_name(
                graph,
                f"{weight_name}_fp4_init",
                reserve_fp4_derived=True,
                used_names=used_names,
            )
            dup_proto = onnx.TensorProto()
            dup_proto.CopyFrom(initializers[weight_name])
            dup_proto.name = dup_name
            graph.initializer.append(dup_proto)
            initializers[dup_name] = dup_proto
            producers[dup_name] = dup_proto
            node.input[0] = dup_name
            weight_name = dup_name
            used_names.add(dup_name)
            cloned_sources.add(orig_weight_name)
        if weight_name in initializers:
            claimed_weights.add(weight_name)
            used_names.update(f"{weight_name}{suffix}" for suffix in _DERIVED_FP4_SUFFIXES)
    if cloned_sources:
        graph_inputs = {inp.name for inp in graph.input if inp.name}
        dead_cloned = cloned_sources - _collect_referenced_tensor_names(graph) - graph_inputs
        if dead_cloned:
            for idx in reversed(range(len(graph.initializer))):
                if graph.initializer[idx].name in dead_cloned:
                    del graph.initializer[idx]


def _promote_large_constants_to_initializers(
    graph: onnx.GraphProto,
    size_threshold_bytes: int = _LARGE_CONSTANT_PROMOTION_THRESHOLD_BYTES,
) -> int:
    """Promote inline Constant nodes >= threshold bytes to graph initializers for external data."""
    initializer_names = {init.name for init in graph.initializer}
    nested_scope_names: set[str] = set()
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                nested_scope_names.update(_collect_used_graph_names(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    nested_scope_names.update(_collect_used_graph_names(subgraph))
    protected_names = {
        val.name for val in (*graph.input, *graph.output) if val.name
    } | nested_scope_names
    promoted_indices: list[int] = []

    for idx, node in enumerate(graph.node):
        if (
            node.domain not in {"", "ai.onnx"}
            or node.op_type != "Constant"
            or len(node.output) != 1
        ):
            continue
        out_name = node.output[0]
        if not out_name or out_name in initializer_names or out_name in protected_names:
            continue
        value_attr = next(
            (
                attr
                for attr in node.attribute
                if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR
            ),
            None,
        )
        if value_attr is None or _tensor_proto_nbytes(value_attr.t) < size_threshold_bytes:
            continue
        tensor_proto = onnx.TensorProto()
        tensor_proto.CopyFrom(value_attr.t)
        tensor_proto.name = out_name
        graph.initializer.append(tensor_proto)
        initializer_names.add(out_name)
        promoted_indices.append(idx)

    for idx in reversed(promoted_indices):
        del graph.node[idx]
    return len(promoted_indices)


def _find_downstream_compute_nodes(
    start_tensor: str,
    tensor_consumers: dict[str, list[onnx.NodeProto]],
) -> list[onnx.NodeProto]:
    """Find downstream MatMul/Gemm nodes reachable through post-QDQ transform nodes."""
    targets: list[onnx.NodeProto] = []
    seen_targets: set[tuple[str, str, tuple[str, ...]]] = set()
    visited_tensors: set[str] = set()
    queue: list[str] = [start_tensor]

    while queue:
        tensor_name = queue.pop(0)
        if tensor_name in visited_tensors:
            continue
        visited_tensors.add(tensor_name)
        for consumer in tensor_consumers.get(tensor_name, []):
            if consumer.domain not in {"", "ai.onnx"}:
                continue
            if consumer.op_type in {"MatMul", "Gemm"}:
                target_key = (consumer.op_type, consumer.name, tuple(consumer.output))
                if target_key not in seen_targets:
                    seen_targets.add(target_key)
                    targets.append(consumer)
            elif consumer.op_type in _POST_QDQ_TRANSFORM_OPS:
                queue.extend(
                    out_name
                    for out_name in consumer.output
                    if out_name and out_name not in visited_tensors
                )
    return targets


def _cast_fp4(array: np.ndarray) -> np.ndarray:
    """Cast a numpy array to FLOAT4E2M1 using PyTorch.

    Note: The first dimension of the array must be divisible by 2
    as two FP4 values are packed into a single byte.

    Also reused by the deprecated ``modelopt.onnx.quantization.qdq_utils.fp4qdq_to_2dq``
    compatibility shim. Do not rename or change the signature without updating that
    shim (it is a load-bearing re-export for TensorRT-Edge-LLM 0.6.1).
    """
    array_f32_t = torch.from_numpy(array)
    array_f32_t_shape = array_f32_t.shape
    assert array_f32_t_shape[0] % 2 == 0, "array_f32_t_shape[0] must be divisible by 2"
    array_f4_t_shape = (array_f32_t_shape[0] // 2, *array_f32_t_shape[1:])
    if torch.cuda.is_available():
        array_f32_t = array_f32_t.cuda()
    array_f4_t = NVFP4QTensor._cast_fp4(array_f32_t)
    array_f4_t = array_f4_t.flatten()
    array_f4_t_packed = (array_f4_t[::2] | (array_f4_t[1::2] << 4)).reshape(array_f4_t_shape)
    array_f4 = array_f4_t_packed.cpu().numpy().astype(np.uint8)
    return array_f4


def _encode_nvfp4_block_scale(array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return FP8-rounded block scales as FP32 values and encoded bytes."""
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError("NVFP4 block scales must be finite and nonnegative.")

    array_f32_t = torch.from_numpy(array)
    if torch.cuda.is_available():
        array_f32_t = array_f32_t.cuda()
    array_f8_t = NVFP4QTensor._cast_per_block_scale_to_fp8(array_f32_t)
    array_f32 = array_f8_t.float().cpu().numpy()
    array_f8 = array_f8_t.view(torch.uint8).cpu().numpy().astype(np.uint8)

    return array_f32, array_f8


def _replace_fp4qdq_with_2dq(
    graph: onnx.GraphProto,
    node: onnx.NodeProto,
    initializer_indices: dict[str, int],
    value_info_map: dict[str, onnx.ValueInfoProto],
    graph_inputs: set[str],
    w_f4: np.ndarray,
    sw_f32_per_tensor: np.ndarray,
    sw_f8_per_block: np.ndarray,
    block_size: int,
    *,
    used_names: set[str] | None = None,
):
    """Replaces the given node in the ONNX graph with a subgraph consisting of two DequantizeLinear nodes.

    Also reused by the deprecated ``modelopt.onnx.quantization.qdq_utils.fp4qdq_to_2dq``
    compatibility shim. Do not rename or change the signature without updating that
    shim (it is a load-bearing re-export for TensorRT-Edge-LLM 0.6.1).

    Args:
        graph: The ONNX graph containing the node to replace.
        node: The node to be replaced.
        initializer_indices: A dictionary mapping initializer names to their indices in the graph.
        value_info_map: A dictionary mapping value info names to their ValueInfoProto objects.
        graph_inputs: A set of graph input names.
        w_f4: NumPy array for w_f4.
        sw_f32_per_tensor: NumPy array for sw_f32_per_tensor.
        sw_f8_per_block: NumPy array for sw_f8_per_block.
        block_size: Block size used in block quantization.
    """

    def _add_initializer(initializer):
        assert initializer.name not in initializer_indices, (
            f"{initializer.name} already in graph initializers."
        )
        initializer_indices[initializer.name] = len(graph.initializer)
        graph.initializer.append(initializer)

    def _add_input_value_info(graph, tensor_proto):
        assert tensor_proto.name not in graph_inputs, (
            f"{tensor_proto.name} already in graph inputs."
        )
        assert tensor_proto.name not in value_info_map, (
            f"{tensor_proto.name} already in value info."
        )

        value_info = onnx.helper.make_tensor_value_info(
            tensor_proto.name, tensor_proto.data_type, tensor_proto.dims
        )
        graph.input.append(value_info)
        graph_inputs.add(tensor_proto.name)

    weight_name = node.input[0]

    # Generate unique names for the initializers and verify namespace before removing the marker.
    w_f4_name = weight_name + "_f4"
    sw_f8_per_block_name = weight_name + "_f8_scale"
    sw_f32_per_tensor_name = sw_f8_per_block_name + "_f32_scale"
    sw_f32_name = weight_name + "_f32_scale"
    for derived_init_name in (w_f4_name, sw_f8_per_block_name, sw_f32_per_tensor_name):
        assert derived_init_name not in initializer_indices, (
            f"{derived_init_name} already in graph initializers."
        )
        assert derived_init_name not in graph_inputs, (
            f"{derived_init_name} already in graph inputs."
        )
        assert derived_init_name not in value_info_map, (
            f"{derived_init_name} already in value info."
        )

    # Remove the original node from the graph
    graph.node.remove(node)

    # Create TensorProto for initializers
    w_f4_proto = onnx.helper.make_tensor(
        name=w_f4_name,
        data_type=onnx_dtype_map["Float4"],
        dims=graph.initializer[initializer_indices[weight_name]].dims,
        vals=w_f4.tobytes(),
        raw=True,
    )
    sw_f32_per_tensor_proto = onnx.numpy_helper.from_array(
        sw_f32_per_tensor, sw_f32_per_tensor_name
    )
    sw_f8_per_block_proto = onnx.numpy_helper.from_array(sw_f8_per_block, sw_f8_per_block_name)
    sw_f8_per_block_proto = onnx.helper.make_tensor(
        name=sw_f8_per_block_name,
        data_type=onnx_dtype_map["Float8"],
        dims=[*sw_f8_per_block.shape],
        vals=sw_f8_per_block.tobytes(),
        raw=True,
    )

    # Add ValueInfo for the initializers if not present
    _add_input_value_info(graph, w_f4_proto)
    _add_input_value_info(graph, sw_f32_per_tensor_proto)
    _add_input_value_info(graph, sw_f8_per_block_proto)

    # Add the initializers to the graph
    _add_initializer(w_f4_proto)
    _add_initializer(sw_f32_per_tensor_proto)
    _add_initializer(sw_f8_per_block_proto)

    # Create DequantizeLinear_1 node: (sw_f8_per_block, sw_f32_per_tensor) -> sw_f32
    dequant1 = onnx.helper.make_node(
        "DequantizeLinear",
        inputs=[sw_f8_per_block_proto.name, sw_f32_per_tensor_proto.name],
        outputs=[sw_f32_name],
        name=weight_name + "_DequantizeLinear",
    )

    # Create DequantizeLinear_2 node: (w_f4, sw_f32) -> w_32.
    # If the marker output is a graph output declared with a non-FLOAT dtype (e.g. FP16/BF16),
    # emit an internal FLOAT DQ output and cast it to the declared public graph output dtype.
    public_out_name = node.output[0]
    graph_output_elem_type = next(
        (
            out.type.tensor_type.elem_type
            for out in graph.output
            if out.name == public_out_name and out.type.HasField("tensor_type")
        ),
        0,
    )
    is_graph_output = any(out.name == public_out_name for out in graph.output)
    needs_output_cast = graph_output_elem_type not in (0, onnx_dtype_map["Float"])
    w32_name = (
        _make_unique_tensor_name(graph, f"{public_out_name}_f32", used_names=used_names)
        if needs_output_cast
        else public_out_name
    )
    if used_names is not None:
        used_names.update(
            (w_f4_name, sw_f8_per_block_name, sw_f32_per_tensor_name, sw_f32_name, w32_name)
        )
    dequant2 = onnx.helper.make_node(
        "DequantizeLinear",
        inputs=[w_f4_proto.name, sw_f32_name],
        outputs=[w32_name],
        name=weight_name + "_DequantizeLinear_1",
        axis=-1,
        block_size=block_size,
    )

    # Add value_info for sw_f32
    sw_f32_type_proto = onnx.helper.make_tensor_type_proto(
        elem_type=onnx_dtype_map["Float"], shape=sw_f8_per_block.shape
    )
    sw_f16_value_info = onnx.helper.make_value_info(name=sw_f32_name, type_proto=sw_f32_type_proto)
    graph.value_info.append(sw_f16_value_info)
    value_info_map[sw_f32_name] = sw_f16_value_info

    if w32_name in value_info_map:
        value_info_map[w32_name].type.tensor_type.elem_type = onnx_dtype_map["Float"]
    elif not is_graph_output or needs_output_cast:
        w32_type_proto = onnx.helper.make_tensor_type_proto(
            elem_type=onnx_dtype_map["Float"],
            shape=graph.initializer[initializer_indices[weight_name]].dims,
        )
        w32_value_info = onnx.helper.make_value_info(name=w32_name, type_proto=w32_type_proto)
        graph.value_info.append(w32_value_info)
        value_info_map[w32_name] = w32_value_info

    new_nodes = [dequant1, dequant2]
    if needs_output_cast:
        new_nodes.append(
            onnx.helper.make_node(
                "Cast",
                inputs=[w32_name],
                outputs=[public_out_name],
                name=f"{w32_name}_output_cast",
                to=graph_output_elem_type,
            )
        )

    # Add the new nodes to the graph
    graph.node.extend(new_nodes)


class NVFP4QuantExporter(ONNXQuantExporter):
    """Exporter for NVFP4 quantization.

    Converts FP32/FP16 weights of an ONNX model to FP4 weights and scaling factors.
    TRT_FP4QDQ nodes will get removed from the weights and replaced with two DQ nodes
    with converted FP4 weights and scaling factors.
    """

    @staticmethod
    def pre_process(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
        """Pre-processes the ONNX model for NVFP4 quantization.

        Materializes static Constant and constant-subgraph TRT_FP4QDQ weight inputs as
        graph initializers so scale computation and weight compression can process them.
        """
        _materialize_fp4_weight_initializers(onnx_model)
        return onnx_model

    @staticmethod
    def compute_scales(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
        """Computes the scales for the weights in the ONNX model for NVFP4 quantization.

        Stores computed scales as node attributes for use in compress_weights.
        """
        logger.info("Computing scales for NVFP4 quantization")
        graph = onnx_model.graph
        fp4_qdq_nodes = [node for node in graph.node if node.op_type == "TRT_FP4QDQ"]
        logger.debug(f"Found {len(fp4_qdq_nodes)} FP4QDQ nodes to process")

        _reject_overridable_fp4_weight_inputs(graph, fp4_qdq_nodes)
        initializer_indices = {
            initializer.name: idx for idx, initializer in enumerate(graph.initializer)
        }
        if _needs_fp4_weight_materialization(graph, fp4_qdq_nodes, initializer_indices):
            _materialize_fp4_weight_initializers(onnx_model)
            initializer_indices = {
                initializer.name: idx for idx, initializer in enumerate(graph.initializer)
            }
        initializers = graph.initializer

        for node in fp4_qdq_nodes:
            idx = initializer_indices.get(node.input[0])
            assert idx is not None, f"Initializer for weight '{node.input[0]}' not found."

            tensor = initializers[idx]
            w32 = utils.read_f16_tensor_as_fp32(tensor)

            # Compute scales
            sw_f32_per_tensor = get_weights_scaling_factor_2(w32)
            block_size = node.attribute[0].i
            sw_f32_per_block = get_weights_scaling_factor(w32, block_size, sw_f32_per_tensor)

            logger.debug(f"Computed scales for weight {node.input[0]} with block size {block_size}")

            # Store scales as node attributes for use in compress_weights
            sw_per_tensor_attr = node.attribute.add()
            sw_per_tensor_attr.name = "_sw_f32_per_tensor"
            sw_per_tensor_attr.floats.extend(sw_f32_per_tensor.flatten().tolist())

            sw_per_block_attr = node.attribute.add()
            sw_per_block_attr.name = "_sw_f32_per_block"
            sw_per_block_attr.floats.extend(sw_f32_per_block.flatten().tolist())

            sw_per_block_shape_attr = node.attribute.add()
            sw_per_block_shape_attr.name = "_sw_f32_per_block_shape"
            sw_per_block_shape_attr.ints.extend(sw_f32_per_block.shape)

        return onnx_model

    @staticmethod
    def compress_weights(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
        """Compresses the weights in the ONNX model for NVFP4 quantization.

        Converts weights to FP4 format and scales to FP8 format.
        """
        logger.info("Compressing weights for NVFP4 quantization")
        graph = onnx_model.graph
        fp4_qdq_nodes = [node for node in graph.node if node.op_type == "TRT_FP4QDQ"]
        _reject_overridable_fp4_weight_inputs(graph, fp4_qdq_nodes)
        initializer_indices = {
            initializer.name: idx for idx, initializer in enumerate(graph.initializer)
        }
        if _needs_fp4_weight_materialization(graph, fp4_qdq_nodes, initializer_indices):
            _materialize_fp4_weight_initializers(onnx_model)
            initializer_indices = {
                initializer.name: idx for idx, initializer in enumerate(graph.initializer)
            }
        initializers = graph.initializer

        for node in fp4_qdq_nodes:
            idx = initializer_indices.get(node.input[0])
            assert idx is not None, f"Initializer for weight '{node.input[0]}' not found."

            tensor = initializers[idx]
            w32 = utils.read_f16_tensor_as_fp32(tensor)
            block_size = node.attribute[0].i

            # Retrieve scales from node attributes
            sw_f32_per_tensor = None
            sw_f32_per_block = None
            sw_per_block_shape = None

            for attr in node.attribute:
                if attr.name == "_sw_f32_per_tensor":
                    sw_f32_per_tensor = np.array(list(attr.floats), dtype=np.float32)
                elif attr.name == "_sw_f32_per_block":
                    sw_f32_per_block = np.array(list(attr.floats), dtype=np.float32)
                elif attr.name == "_sw_f32_per_block_shape":
                    sw_per_block_shape = tuple(attr.ints)

            assert sw_f32_per_tensor is not None, f"Scales not found for {node.input[0]}"
            assert sw_f32_per_block is not None, f"Block scales not found for {node.input[0]}"
            assert sw_per_block_shape is not None, (
                f"Block scale shape not found for {node.input[0]}"
            )

            sw_f32_per_block = sw_f32_per_block.reshape(sw_per_block_shape)

            sw_f32_per_block, sw_f8_per_block = _encode_nvfp4_block_scale(sw_f32_per_block)
            w_f32 = quantize(w32, block_size, sw_f32_per_block, sw_f32_per_tensor)
            # FP4 packs elements in flat order, so odd rows only need an even element count.
            w_f4 = _cast_fp4(w_f32.reshape(-1))

            # Store compressed data as node attributes for post_process
            w_f4_attr = node.attribute.add()
            w_f4_attr.name = "_w_f4"
            w_f4_attr.t.CopyFrom(numpy_helper.from_array(w_f4, "w_f4"))

            sw_f8_attr = node.attribute.add()
            sw_f8_attr.name = "_sw_f8_per_block"
            sw_f8_attr.t.CopyFrom(numpy_helper.from_array(sw_f8_per_block, "sw_f8"))

            logger.debug(f"Compressed weight {node.input[0]} to FP4")

        return onnx_model

    @staticmethod
    def post_process(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
        """Post-processes the ONNX model for NVFP4 quantization.

        Replaces TRT_FP4QDQ nodes with two DequantizeLinear nodes and handles
        precision casting for inputs.
        """
        logger.info("Post-processing NVFP4 quantization")
        graph = onnx_model.graph
        initializers_to_delete = []
        fp4_qdq_nodes = [node for node in graph.node if node.op_type == "TRT_FP4QDQ"]
        _reject_overridable_fp4_weight_inputs(graph, fp4_qdq_nodes)
        initializer_indices = {
            initializer.name: idx for idx, initializer in enumerate(graph.initializer)
        }
        if _needs_fp4_weight_materialization(graph, fp4_qdq_nodes, initializer_indices):
            _materialize_fp4_weight_initializers(onnx_model)
            initializer_indices = {
                initializer.name: idx for idx, initializer in enumerate(graph.initializer)
            }
        tensor_consumers = get_tensor_consumer_nodes(graph)
        value_info_map = {vi.name: vi for vi in graph.value_info}
        graph_inputs = {inp.name for inp in graph.input}
        used_names = _collect_used_graph_names(graph)
        cast_output_cache: dict[tuple[str, str], str] = {}
        casted_compute_nodes: set[tuple[str, str, tuple[str, ...]]] = set()

        def _get_precision_dtype() -> str:
            # Check initializers to determine the precision of the weights
            precision_dtype = "Half"
            for initializer in graph.initializer:
                if initializer.data_type == 16:
                    precision_dtype = "BFloat16"
                    break  # Assuming all weights are of the same precision
            return precision_dtype

        def _cast_input_dtypes(node: onnx.NodeProto, precision_dtype: str):
            # Change the input types of downstream MatMul/Gemm nodes to match weight precision.
            assert node.op_type in {"MatMul", "Gemm"}
            compute_key = (node.op_type, node.name, tuple(node.output))
            if compute_key in casted_compute_nodes:
                return
            casted_compute_nodes.add(compute_key)

            max_inputs = 3 if node.op_type == "Gemm" else 2
            for i, input_name in enumerate(node.input[:max_inputs]):
                if not input_name:
                    continue
                cast_output_name = cast_output_cache.get((input_name, precision_dtype))
                if cast_output_name is None:
                    cast_output_suffix = "bf16" if precision_dtype == "BFloat16" else "f16"
                    cast_output_name = _make_unique_tensor_name(
                        graph,
                        f"{input_name}_{cast_output_suffix}",
                        used_names=used_names,
                    )
                    used_names.add(cast_output_name)
                    cast_output_cache[(input_name, precision_dtype)] = cast_output_name

                    # Create a Cast node to convert the input to FP16/BF16
                    cast_node = onnx.helper.make_node(
                        "Cast",
                        inputs=[input_name],  # Original input of the target node
                        outputs=[cast_output_name],
                        name=f"{cast_output_name}_cast",
                        to=onnx_dtype_map[precision_dtype],  # Cast to FP16/BF16
                    )

                    # Insert the Cast node into the graph
                    graph.node.extend([cast_node])

                # Update the target node input to use the cast node output
                node.input[i] = cast_output_name

        precision_dtype = _get_precision_dtype()
        logger.debug(f"Using precision dtype: {precision_dtype}")

        logger.debug(f"Found {len(fp4_qdq_nodes)} FP4QDQ nodes to convert")

        for node in fp4_qdq_nodes:
            idx = initializer_indices.get(node.input[0])
            assert idx is not None, f"Initializer for weight '{node.input[0]}' not found."
            initializers_to_delete.append(graph.initializer[idx].name)

            # Retrieve compressed data from node attributes
            block_size = node.attribute[0].i
            w_f4 = None
            sw_f8_per_block = None
            sw_f32_per_tensor = None

            for attr in node.attribute:
                if attr.name == "_w_f4":
                    w_f4 = numpy_helper.to_array(attr.t)
                elif attr.name == "_sw_f8_per_block":
                    sw_f8_per_block = numpy_helper.to_array(attr.t)
                elif attr.name == "_sw_f32_per_tensor":
                    sw_f32_per_tensor = np.array(list(attr.floats), dtype=np.float32)

            assert w_f4 is not None, f"Compressed weights not found for {node.input[0]}"
            assert sw_f8_per_block is not None, f"FP8 scales not found for {node.input[0]}"
            assert sw_f32_per_tensor is not None, f"Per-tensor scales not found for {node.input[0]}"

            logger.debug(f"Replacing FP4QDQ node for weight {node.input[0]} with 2 DQ nodes")

            marker_output = node.output[0]
            _replace_fp4qdq_with_2dq(
                graph,
                node,
                initializer_indices,
                value_info_map,
                graph_inputs,
                w_f4,
                sw_f32_per_tensor,
                sw_f8_per_block,
                block_size,
                used_names=used_names,
            )

            # Cast input dtypes for downstream compute node(s)
            for compute_node in _find_downstream_compute_nodes(marker_output, tensor_consumers):
                _cast_input_dtypes(compute_node, precision_dtype)

        # Remove old initializers only when no remaining node, graph output, or subgraph references them.
        still_referenced = _collect_referenced_tensor_names(graph)
        removable_initializers = set(initializers_to_delete) - still_referenced
        for idx in reversed(range(len(graph.initializer))):
            if graph.initializer[idx].name in removable_initializers:
                del graph.initializer[idx]
        logger.info(f"Removed {len(removable_initializers)} initializers")

        promoted_count = _promote_large_constants_to_initializers(graph)
        if promoted_count:
            logger.debug(f"Promoted {promoted_count} large Constant nodes to initializers")

        utils.topologically_sort_graph_nodes(graph)

        if fp4_qdq_nodes:
            default_opset = next(
                opset for opset in onnx_model.opset_import if opset.domain in {"", "ai.onnx"}
            )
            default_opset.version = max(default_opset.version, 23)

        return onnx_model
