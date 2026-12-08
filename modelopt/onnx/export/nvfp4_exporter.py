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


def _extract_constant_node_tensor(node: onnx.NodeProto) -> torch.Tensor:
    attrs = _get_node_attrs(node)
    if "value" in attrs and isinstance(attrs["value"], onnx.TensorProto):
        return _tensor_proto_to_torch(attrs["value"])
    if "value_float" in attrs:
        return torch.tensor(float(attrs["value_float"]), dtype=torch.float32)
    if "value_floats" in attrs:
        return torch.tensor(list(attrs["value_floats"]), dtype=torch.float32)
    if "value_int" in attrs:
        return torch.tensor(int(attrs["value_int"]), dtype=torch.int64)
    if "value_ints" in attrs:
        return torch.tensor(list(attrs["value_ints"]), dtype=torch.int64)
    raise NotImplementedError(f"Unsupported Constant node attributes on '{node.name}'.")


def _evaluate_constant_node(
    node: onnx.NodeProto,
    inputs: list[torch.Tensor | None],
) -> tuple[torch.Tensor, ...]:
    """Evaluate a single constant-foldable ONNX node on CPU under torch.no_grad."""
    op = node.op_type
    attrs = _get_node_attrs(node)

    if op == "Constant":
        return (_extract_constant_node_tensor(node),)
    if op == "Identity":
        assert inputs[0] is not None
        return (inputs[0],)
    if op == "Cast":
        assert inputs[0] is not None
        to_dtype = _ONNX_TO_TORCH_DTYPE.get(int(attrs["to"]))
        if to_dtype is None:
            raise NotImplementedError(f"Unsupported Cast target dtype {attrs['to']}.")
        return (inputs[0].to(to_dtype),)
    if op == "CastLike":
        assert inputs[0] is not None and inputs[1] is not None
        return (inputs[0].to(inputs[1].dtype),)
    if op == "Neg":
        assert inputs[0] is not None
        return (-inputs[0],)
    if op == "Sqrt":
        assert inputs[0] is not None
        x = inputs[0]
        if x.dtype in (torch.float16, torch.bfloat16):
            return (torch.sqrt(x.float()).to(x.dtype),)
        return (torch.sqrt(x),)
    if op == "Add":
        assert inputs[0] is not None and inputs[1] is not None
        return (inputs[0] + inputs[1],)
    if op == "Sub":
        assert inputs[0] is not None and inputs[1] is not None
        return (inputs[0] - inputs[1],)
    if op == "Mul":
        assert inputs[0] is not None and inputs[1] is not None
        return (inputs[0] * inputs[1],)
    if op == "Div":
        assert inputs[0] is not None and inputs[1] is not None
        a, b = inputs[0], inputs[1]
        if not a.is_floating_point() and not b.is_floating_point():
            return (torch.div(a, b, rounding_mode="trunc"),)
        return (a / b,)
    if op == "Equal":
        assert inputs[0] is not None and inputs[1] is not None
        return (inputs[0] == inputs[1],)
    if op == "Where":
        assert inputs[0] is not None and inputs[1] is not None and inputs[2] is not None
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
        return (torch.tensor(dims[start:end_idx], dtype=torch.int64),)
    if op == "ConstantOfShape":
        assert inputs[0] is not None
        shape = [int(d) for d in inputs[0].to(torch.int64).tolist()]
        val_attr = attrs.get("value")
        if isinstance(val_attr, onnx.TensorProto):
            fill_tensor = _tensor_proto_to_torch(val_attr).reshape(())
            return (torch.full(shape, fill_tensor.item(), dtype=fill_tensor.dtype),)
        return (torch.zeros(shape, dtype=torch.float32),)
    if op == "Expand":
        assert inputs[0] is not None and inputs[1] is not None
        target_shape = tuple(int(d) for d in inputs[1].to(torch.int64).tolist())
        broadcast_shape = torch.broadcast_shapes(inputs[0].shape, target_shape)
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
        return tuple(torch.tensor_split(data, num_outputs, dim=axis))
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
        data, indices = inputs[0], inputs[1].to(torch.int64)
        axis = int(attrs.get("axis", 0))
        if axis < 0:
            axis += data.ndim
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
            ax = ax_val + out.ndim if ax_val < 0 else ax_val
            dim_len = out.shape[ax]
            if step_val > 0:
                s = max(0, min(dim_len, st_val + dim_len if st_val < 0 else st_val))
                e = max(0, min(dim_len, en_val + dim_len if en_val < 0 else en_val))
                idx = torch.arange(s, e, step_val, dtype=torch.int64)
            else:
                s = max(-1, min(dim_len - 1, st_val + dim_len if st_val < 0 else st_val))
                e = max(-1, min(dim_len - 1, en_val + dim_len if en_val < 0 else en_val))
                idx = torch.arange(s, e, step_val, dtype=torch.int64)
            sel_slice: list[slice | torch.Tensor] = [slice(None)] * ax + [idx]
            out = out[tuple(sel_slice)]
        return (out,)
    if op == "MatMul":
        assert inputs[0] is not None and inputs[1] is not None
        a, b = inputs[0], inputs[1]
        if a.dtype in (torch.float16, torch.bfloat16) or b.dtype in (torch.float16, torch.bfloat16):
            return (torch.matmul(a.float(), b.float()).to(a.dtype),)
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
        out_dtype = a.dtype
        if a.dtype in (torch.float16, torch.bfloat16) or b.dtype in (torch.float16, torch.bfloat16):
            out = alpha * torch.matmul(a.float(), b.float())
            if len(inputs) > 2 and inputs[2] is not None:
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


def _materialize_weight_initializer(
    graph: onnx.GraphProto,
    target_name: str,
    *,
    initializers: dict[str, onnx.TensorProto] | None = None,
    producers: dict[str, Any] | None = None,
) -> bool:
    """Fold a static Constant or constant subgraph into a graph initializer with safe DCE."""
    if initializers is None:
        initializers = {init.name: init for init in graph.initializer}
    if target_name in initializers:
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

        if tensor_name in initializers:
            continue
        cur_state = state.get(tensor_name, 0)
        if cur_state == 2:
            continue
        if cur_state == 1:
            return False

        producer = producer_map.get(tensor_name)
        if not isinstance(producer, onnx.NodeProto):
            return False
        if producer.op_type not in _FOLDABLE_CONSTANT_OPS or not any(producer.output):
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
            if inp_name and inp_name not in initializers and state.get(inp_name, 0) != 2
        )

    # Evaluate the collected subgraph on CPU.
    env: dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for node in subgraph_nodes:
                node_inputs: list[torch.Tensor | None] = []
                for inp_name in node.input:
                    if not inp_name:
                        node_inputs.append(None)
                    elif inp_name in env:
                        node_inputs.append(env[inp_name])
                    elif inp_name in initializers:
                        val = _tensor_proto_to_torch(initializers[inp_name])
                        env[inp_name] = val
                        node_inputs.append(val)
                    else:
                        return False
                outputs = _evaluate_constant_node(node, node_inputs)
                if len(outputs) != len(node.output):
                    return False
                env.update(
                    {
                        out_name: out_val
                        for out_name, out_val in zip(node.output, outputs)
                        if out_name
                    }
                )
    except (KeyError, ValueError, RuntimeError, NotImplementedError, TypeError):
        return False

    if target_name not in env:
        return False

    materialized = _torch_to_tensor_proto(env[target_name], target_name)
    graph.initializer.append(materialized)
    initializers[target_name] = materialized
    producer_map[target_name] = materialized

    # Safe dead-code elimination for nodes and initializers owned exclusively by the folded subgraph.
    use_counts: dict[str, int] = defaultdict(int)
    graph_nodes = list(graph.node)
    for node in graph_nodes:
        for inp_name in node.input:
            if inp_name:
                use_counts[inp_name] += 1

    pinned_tensors = {out.name for out in graph.output if out.name}
    graph_inputs = {inp.name for inp in graph.input if inp.name}
    for node in graph_nodes:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                pinned_tensors.update(_collect_outer_scope_captures(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    pinned_tensors.update(_collect_outer_scope_captures(subgraph))

    dead_node_keys: set[tuple[str, ...]] = set()
    dead_initializer_names: set[str] = set()
    for node in reversed(subgraph_nodes):
        # target_name is now an initializer, so consumers of target_name no longer depend on its producer.
        can_remove = True
        for out_name in node.output:
            if not out_name:
                continue
            if out_name in pinned_tensors:
                can_remove = False
                break
            if out_name != target_name and use_counts[out_name] > 0:
                can_remove = False
                break
        if not can_remove:
            continue
        dead_node_keys.add(_node_key(node))
        for out_name in node.output:
            if out_name and out_name != target_name:
                producer_map.pop(out_name, None)
        for inp_name in node.input:
            if not inp_name:
                continue
            use_counts[inp_name] -= 1
            if (
                inp_name in initializers
                and inp_name != target_name
                and use_counts[inp_name] == 0
                and inp_name not in pinned_tensors
                and inp_name not in graph_inputs
            ):
                dead_initializer_names.add(inp_name)

    if dead_node_keys:
        kept_nodes = [node for node in graph_nodes if _node_key(node) not in dead_node_keys]
        graph.ClearField("node")
        graph.node.extend(kept_nodes)
    if dead_initializer_names:
        kept_inits = [init for init in graph.initializer if init.name not in dead_initializer_names]
        graph.ClearField("initializer")
        graph.initializer.extend(kept_inits)
        for name in dead_initializer_names:
            initializers.pop(name, None)
            producer_map.pop(name, None)

    return True


def _materialize_fp4_weight_initializers(onnx_model: onnx.ModelProto) -> None:
    """Materialize any Constant/subgraph weight inputs of TRT_FP4QDQ nodes into graph initializers."""
    graph = onnx_model.graph
    fp4_qdq_nodes = [node for node in graph.node if node.op_type == "TRT_FP4QDQ"]
    if not fp4_qdq_nodes:
        return
    initializers = {init.name: init for init in graph.initializer}
    if all(node.input[0] in initializers for node in fp4_qdq_nodes):
        return
    producers: dict[str, Any] = get_tensor_producer_nodes(graph, get_initializer_producers=True)
    for node in fp4_qdq_nodes:
        weight_name = node.input[0]
        if weight_name not in initializers:
            _materialize_weight_initializer(
                graph,
                weight_name,
                initializers=initializers,
                producers=producers,
            )


def _promote_large_constants_to_initializers(
    graph: onnx.GraphProto,
    size_threshold_bytes: int = _LARGE_CONSTANT_PROMOTION_THRESHOLD_BYTES,
) -> int:
    """Promote inline Constant nodes >= threshold bytes to graph initializers for external data."""
    initializer_names = {init.name for init in graph.initializer}
    protected_names = {val.name for val in (*graph.input, *graph.output) if val.name}
    graph_nodes = list(graph.node)
    promoted_indices: set[int] = set()

    for idx, node in enumerate(graph_nodes):
        if node.op_type != "Constant" or len(node.output) != 1:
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
        promoted_indices.add(idx)

    if promoted_indices:
        kept_nodes = [node for idx, node in enumerate(graph_nodes) if idx not in promoted_indices]
        graph.ClearField("node")
        graph.node.extend(kept_nodes)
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
        if initializer.name not in initializer_indices:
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

    # Remove the original node from the graph
    graph.node.remove(node)
    weight_name = node.input[0]

    # Generate unique names for the initializers
    w_f4_name = weight_name + "_f4"
    sw_f8_per_block_name = weight_name + "_f8_scale"
    sw_f32_per_tensor_name = sw_f8_per_block_name + "_f32_scale"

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
    sw_f32_name = weight_name + "_f32_scale"
    dequant1 = onnx.helper.make_node(
        "DequantizeLinear",
        inputs=[sw_f8_per_block_proto.name, sw_f32_per_tensor_proto.name],
        outputs=[sw_f32_name],
        name=weight_name + "_DequantizeLinear",
    )

    # Create DequantizeLinear_2 node: (w_f4, sw_f32) -> w_32
    w32_name = node.output[0]
    dequant2 = onnx.helper.make_node(
        "DequantizeLinear",
        inputs=[w_f4_proto.name, sw_f32_name],
        outputs=[w32_name],
        name=weight_name + "_DequantizeLinear_1",
        axis=-1,
        block_size=block_size,
    )

    # Add value_info for sw_f32
    # Assuming sw_f16 has the same shape as sw_f8_per_block
    sw_f32_type_proto = onnx.helper.make_tensor_type_proto(
        elem_type=onnx_dtype_map["Float"], shape=sw_f8_per_block.shape
    )
    sw_f16_value_info = onnx.helper.make_value_info(name=sw_f32_name, type_proto=sw_f32_type_proto)
    graph.value_info.append(sw_f16_value_info)

    # Change the data type of w16 (output of 2nd DQ) to model weight precision type
    if w32_name in value_info_map:
        value_info_map[w32_name].type.tensor_type.elem_type = onnx_dtype_map["Float"]
    else:
        w32_type_proto = onnx.helper.make_tensor_type_proto(
            elem_type=onnx_dtype_map["Float"],
            shape=graph.initializer[initializer_indices[weight_name]].dims,
        )
        w32_value_info = onnx.helper.make_value_info(name=w32_name, type_proto=w32_type_proto)
        graph.value_info.append(w32_value_info)
        value_info_map[w32_name] = w32_value_info

    # Add the new nodes to the graph
    graph.node.extend([dequant1, dequant2])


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

        initializer_indices = {
            initializer.name: idx for idx, initializer in enumerate(graph.initializer)
        }
        if any(node.input[0] not in initializer_indices for node in fp4_qdq_nodes):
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
        initializer_indices = {
            initializer.name: idx for idx, initializer in enumerate(graph.initializer)
        }
        if any(node.input[0] not in initializer_indices for node in fp4_qdq_nodes):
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
        initializer_indices = {
            initializer.name: idx for idx, initializer in enumerate(graph.initializer)
        }
        if any(node.input[0] not in initializer_indices for node in fp4_qdq_nodes):
            _materialize_fp4_weight_initializers(onnx_model)
            initializer_indices = {
                initializer.name: idx for idx, initializer in enumerate(graph.initializer)
            }
        tensor_consumers = get_tensor_consumer_nodes(graph)
        value_info_map = {vi.name: vi for vi in graph.value_info}
        graph_inputs = {inp.name for inp in graph.input}
        cast_output_cache: dict[tuple[str, str], str] = {}

        def _get_precision_dtype() -> str:
            # Check initializers to determine the precision of the weights
            precision_dtype = "Half"
            for initializer in graph.initializer:
                if initializer.data_type == 16:
                    precision_dtype = "BFloat16"
                    break  # Assuming all weights are of the same precision
            return precision_dtype

        def _cast_input_dtypes(node: onnx.NodeProto, precision_dtype: str):
            # Change the input types to match weight precision (precision_dtype)
            if node.op_type == "Transpose":
                maybe_matmul = tensor_consumers[node.output[0]][0]
                assert maybe_matmul.op_type in {"MatMul", "Gemm"}
                node = maybe_matmul

            # Create Cast nodes for each input of the target node except bias
            for i, input_name in enumerate(node.input[:2]):
                cast_output_name = cast_output_cache.get((input_name, precision_dtype))
                if cast_output_name is None:
                    cast_output_suffix = "bf16" if precision_dtype == "BFloat16" else "f16"
                    cast_output_name = f"{input_name}_{cast_output_suffix}"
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
            )

            # Cast input dtypes for downstream compute node(s)
            next_nodes = tensor_consumers.get(node.output[0], [])
            if len(next_nodes) == 1 and next_nodes[0].op_type in {"MatMul", "Gemm", "Transpose"}:
                _cast_input_dtypes(next_nodes[0], precision_dtype)
            else:
                for compute_node in _find_downstream_compute_nodes(
                    node.output[0], tensor_consumers
                ):
                    _cast_input_dtypes(compute_node, precision_dtype)

        # Remove old initializers
        new_initializers = [
            init for init in graph.initializer if init.name not in initializers_to_delete
        ]
        graph.ClearField("initializer")
        graph.initializer.extend(new_initializers)
        logger.info(f"Removed {len(initializers_to_delete)} initializers")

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
