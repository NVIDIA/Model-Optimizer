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

"""Dynamo-only normalization and validation for quantized ONNX graphs."""

import itertools
from collections.abc import Iterable

import numpy as np
import onnx
from onnx import numpy_helper

from modelopt.onnx.autocast.utils import walk_subgraphs_recursive
from modelopt.onnx.export.nvfp4_exporter import (
    _make_unique_tensor_name,
    _materialize_weight_initializer,
)
from modelopt.onnx.quantization.graph_indexing import (
    get_tensor_consumer_nodes,
    get_tensor_producer_nodes,
)

__all__ = []

_CARRIER_OPS = {"quantize_op", "dynamic_block_quantize_op"}
_STATIC_MARKERS = {"TRT_FP4QDQ", "TRT_FP8QuantizeLinear", "TRT_FP8DequantizeLinear"}
_ALLOWED_TRT_OPS = {
    "TRT_FP4DynamicQuantize",
    "TRT_MXFP8DynamicQuantize",
    "TRT_MXFP8DequantizeLinear",
}
_DYNAMO_BLOCK_QUANT_OPS = _ALLOWED_TRT_OPS | {"TRT_FP4QDQ"}
_DYNAMO_INT4_NODE_PREFIX = "__modelopt_dynamo_int4__"
_DYNAMO_MXFP8_NODE_PREFIX = "__modelopt_dynamo_mxfp8__"


def _attribute(node: onnx.NodeProto, name: str):
    attribute = next((item for item in node.attribute if item.name == name), None)
    return onnx.helper.get_attribute_value(attribute) if attribute is not None else None


def _single_consumer(consumers, name: str, weight_name: str) -> onnx.NodeProto:
    matches = consumers.get(name, [])
    if len(matches) != 1:
        raise NotImplementedError(
            f"Unsupported Dynamo quantized weight topology for '{weight_name}': "
            f"expected one consumer; found {len(matches)}."
        )
    return matches[0]


def _constant_tensor(producers, name: str) -> onnx.TensorProto:
    producer = producers.get(name)
    if isinstance(producer, onnx.TensorProto):
        return producer
    if isinstance(producer, onnx.NodeProto) and producer.op_type == "Constant":
        value = _attribute(producer, "value")
        if isinstance(value, onnx.TensorProto):
            return value
    raise NotImplementedError("Dynamo ONNX export requires constant weight shapes and scales.")


def _replace_initializer(graph: onnx.GraphProto, tensor: onnx.TensorProto) -> None:
    existing = next((item for item in graph.initializer if item.name == tensor.name), None)
    if existing is None:
        graph.initializer.append(tensor)
    else:
        existing.CopyFrom(tensor)


def _sync_initializer_metadata(graph: onnx.GraphProto) -> None:
    """Match declared types to initializers, and retype weight DQ outputs and their Casts."""
    declarations = {}
    for value in (*graph.input, *graph.value_info, *graph.output):
        declarations.setdefault(value.name, []).append(value)
    for tensor in graph.initializer:
        for value in declarations.get(tensor.name, []):
            value.type.CopyFrom(
                onnx.helper.make_tensor_value_info(tensor.name, tensor.data_type, tensor.dims).type
            )

    initializers = {tensor.name: tensor for tensor in graph.initializer}
    synchronized_outputs = set()
    for node in graph.node:
        if node.domain != "" or node.op_type != "DequantizeLinear":
            continue
        weight = initializers.get(node.input[0])
        values = declarations.get(node.output[0], [])
        if weight is None or not values:
            continue
        scale = initializers.get(node.input[1])
        # Opset 23 DQ outputs its explicit output_dtype, else the scale's type.
        elem_type = _attribute(node, "output_dtype") or (
            scale.data_type if scale is not None else values[0].type.tensor_type.elem_type
        )
        for value in values:
            value.CopyFrom(
                onnx.helper.make_tensor_value_info(node.output[0], elem_type, weight.dims)
            )
        synchronized_outputs.add(node.output[0])

    for node in graph.node:
        if node.domain != "" or node.op_type != "Cast" or node.input[0] not in synchronized_outputs:
            continue
        input_values = declarations.get(node.input[0], [])
        output_values = declarations.get(node.output[0], [])
        output_dtype = _attribute(node, "to")
        if not input_values or not output_values or output_dtype is None:
            continue
        for output_value in output_values:
            output_value.type.CopyFrom(input_values[0].type)
            output_value.type.tensor_type.elem_type = output_dtype
        synchronized_outputs.add(node.output[0])


def _remove_nodes(graph: onnx.GraphProto, nodes: Iterable[onnx.NodeProto]) -> None:
    output_names = {output for node in nodes for output in node.output}
    for index in reversed(range(len(graph.node))):
        if not output_names.isdisjoint(graph.node[index].output):
            del graph.node[index]


def _path_after_marker(
    consumers, value_name: str, weight_name: str
) -> tuple[list[onnx.NodeProto], onnx.NodeProto]:
    path = []
    passthrough_order = {"Identity": 0, "Reshape": 1, "Cast": 1, "Transpose": 2}
    seen = set()
    previous_order = -1
    node = _single_consumer(consumers, value_name, weight_name)
    while node.op_type in passthrough_order:
        current_order = passthrough_order[node.op_type]
        if node.op_type in seen or current_order < previous_order:
            raise NotImplementedError(
                f"Unsupported Dynamo quantized weight topology for '{weight_name}': "
                f"unexpected {node.op_type} ordering."
            )
        seen.add(node.op_type)
        previous_order = current_order
        path.append(node)
        value_name = node.output[0]
        node = _single_consumer(consumers, value_name, weight_name)
    if node.op_type not in {"MatMul", "Gemm"} or len(node.input) < 2 or node.input[1] != value_name:
        raise NotImplementedError(
            f"Unsupported Dynamo quantized weight topology for '{weight_name}': "
            f"expected terminal MatMul/Gemm at input 1 (found {node.op_type}; "
            "post-quantization transforms such as rotate_back are not supported on weights)."
        )
    return path, node


def _weight_source(graph, producers, consumers, marker: onnx.NodeProto):
    initializers = {item.name: item for item in graph.initializer}
    graph_inputs = {item.name for item in graph.input if item.name}
    marker_input = marker.input[0]
    producer = producers.get(marker_input)
    reshape = (
        producer if isinstance(producer, onnx.NodeProto) and producer.op_type == "Reshape" else None
    )
    weight_name = reshape.input[0] if reshape is not None else marker_input
    if weight_name not in initializers or weight_name in graph_inputs:
        raise NotImplementedError(
            f"Unsupported Dynamo quantized weight '{marker_input}': "
            "data input must be a static initializer."
        )
    _single_consumer(consumers, weight_name, weight_name)
    if reshape is not None:
        _single_consumer(consumers, marker_input, weight_name)
        _constant_tensor(producers, reshape.input[1])
    return initializers[weight_name], reshape


def _is_static_value(producers, name: str, cache: dict[str, bool]) -> bool:
    stack: list[tuple[str, list[str] | None]] = [(name, None)]
    visiting = set()
    while stack:
        current, inputs = stack.pop()
        if current in cache:
            continue
        if inputs is not None:
            cache[current] = all(cache[input_name] for input_name in inputs)
            visiting.remove(current)
            continue
        producer = producers.get(current)
        if isinstance(producer, onnx.TensorProto):
            cache[current] = True
        elif not isinstance(producer, onnx.NodeProto):
            cache[current] = False
        elif producer.op_type == "Constant":
            cache[current] = True
        elif current in visiting or not any(producer.input):
            cache[current] = False
        else:
            inputs = [input_name for input_name in producer.input if input_name]
            visiting.add(current)
            stack.append((current, inputs))
            stack.extend((input_name, None) for input_name in reversed(inputs))
    return cache[name]


def _has_static_weight_source(producers, name: str, cache: dict[str, bool]) -> bool:
    producer = producers.get(name)
    if isinstance(producer, onnx.TensorProto):
        return True
    if (
        isinstance(producer, onnx.NodeProto)
        and producer.op_type == "Reshape"
        and isinstance(producers.get(producer.input[0]), onnx.TensorProto)
    ):
        return True
    # Shape and index inputs can be dynamic; only input 0 carries the weight data.
    data_name = name
    seen = set()
    while (
        isinstance(producer, onnx.NodeProto)
        and producer.op_type
        in {
            "Identity",
            "Reshape",
            "Cast",
            "Transpose",
            "Slice",
            "Gather",
            "GatherElements",
            "GatherND",
            "Expand",
            "Squeeze",
            "Unsqueeze",
            "Flatten",
        }
        and producer.input[0] not in seen
    ):
        data_name = producer.input[0]
        seen.add(data_name)
        producer = producers.get(data_name)
    if _is_static_value(producers, data_name, cache):
        raise NotImplementedError(
            f"Unsupported Dynamo quantized weight '{name}': unsupported static or dynamic transformation "
            "before the quantization marker."
        )
    return False


def _validate_restoring_reshape(
    path, weight: onnx.TensorProto, producers, format_name: str
) -> None:
    reshape = next((node for node in path if node.op_type == "Reshape"), None)
    if reshape is None:
        return
    restored_shape = [
        int(dim) for dim in numpy_helper.to_array(_constant_tensor(producers, reshape.input[1]))
    ]
    if restored_shape != list(weight.dims):
        raise NotImplementedError(
            f"Unsupported Dynamo {format_name} weight '{weight.name}': restoring Reshape does "
            "not match the source initializer shape."
        )


def _fold_prefix_reshape(
    graph: onnx.GraphProto,
    marker: onnx.NodeProto,
    weight: onnx.TensorProto,
    reshape: onnx.NodeProto | None,
    producers,
) -> None:
    if reshape is None:
        return
    shape = [
        int(dim) for dim in numpy_helper.to_array(_constant_tensor(producers, reshape.input[1]))
    ]
    values = numpy_helper.to_array(weight).reshape(shape)
    _replace_initializer(graph, numpy_helper.from_array(values, weight.name))
    marker.input[0] = weight.name
    _remove_nodes(graph, [reshape])


def _split_scale(
    graph, producers, consumers, marker: onnx.NodeProto, *, materialize_initializer: bool
) -> None:
    if len(marker.input) < 2:
        return
    scale_name = marker.input[1]
    tensor = _constant_tensor(producers, scale_name)
    if (
        materialize_initializer
        and len(consumers.get(scale_name, [])) == 1
        and isinstance(producers.get(scale_name), onnx.TensorProto)
    ):
        return
    array = np.asarray(numpy_helper.to_array(tensor))
    unique_name = f"{scale_name}_{marker.output[0]}"
    marker.input[1] = unique_name
    scale_tensor = numpy_helper.from_array(array, unique_name)
    if materialize_initializer:
        _replace_initializer(graph, scale_tensor)
    else:
        marker_index = next(
            index for index, node in enumerate(graph.node) if node.output[0] == marker.output[0]
        )
        graph.node.insert(
            marker_index,
            onnx.helper.make_node(
                "Constant", [], [unique_name], name=f"{unique_name}_constant", value=scale_tensor
            ),
        )


def _remove_identity(graph, path: list[onnx.NodeProto], marker_output: str) -> list[onnx.NodeProto]:
    if not path or path[0].op_type != "Identity":
        return path
    identity = path.pop(0)
    replacement = identity.output[0]
    for node in graph.node:
        for index, input_name in enumerate(node.input):
            if input_name == replacement:
                node.input[index] = marker_output
    if replacement in {out.name for out in graph.output if out.name}:
        identity.input[0] = marker_output
    else:
        _remove_nodes(graph, [identity])
    return path


def _normalize_int4_path(
    graph: onnx.GraphProto,
    marker: onnx.NodeProto,
    weight: onnx.TensorProto,
    prefix_reshape: onnx.NodeProto | None,
    path: list[onnx.NodeProto],
    terminal: onnx.NodeProto,
    producers,
) -> None:
    original_shape = list(weight.dims)
    block_size = int(_attribute(marker, "block_size") or 0)
    if block_size <= 0 or not original_shape or original_shape[-1] % block_size:
        raise NotImplementedError(
            f"Unsupported Dynamo INT4 weight '{weight.name}': invalid block size {block_size}."
        )

    if prefix_reshape is not None:
        blocked_shape = [
            int(dim)
            for dim in numpy_helper.to_array(_constant_tensor(producers, prefix_reshape.input[1]))
        ]
        if not blocked_shape or blocked_shape[-1] != block_size:
            raise NotImplementedError(
                f"Unsupported Dynamo INT4 weight '{weight.name}': pre-Reshape must use "
                f"block size {block_size}."
            )
    else:
        blocked_shape = [-1, block_size]
    marker_rank = len(blocked_shape if prefix_reshape is not None else original_shape)
    marker_axis = _attribute(marker, "axis")
    if (1 if marker_axis is None else marker_axis) not in {-1, marker_rank - 1}:
        raise NotImplementedError(
            f"Unsupported Dynamo INT4 weight '{weight.name}': only last-axis blocks are supported."
        )
    _validate_restoring_reshape(path, weight, producers, "INT4")
    blocked_weight = numpy_helper.to_array(weight).reshape(blocked_shape)
    _replace_initializer(graph, numpy_helper.from_array(blocked_weight, weight.name))
    marker.input[0] = weight.name

    path = _remove_identity(graph, path, marker.output[0])
    reshape = next((node for node in path if node.op_type == "Reshape"), None)

    # INT4QuantExporter.compute_scales sets the final DQ axis from these two attributes.
    marker.attribute.append(onnx.helper.make_attribute("_target_shape", original_shape))
    transpose = next((node for node in path if node.op_type == "Transpose"), None)
    if transpose is not None:
        perm = list(_attribute(transpose, "perm") or [])
        if sorted(perm) != list(range(len(original_shape))):
            raise NotImplementedError(
                f"Unsupported Dynamo INT4 weight '{weight.name}': invalid transpose permutation."
            )
        marker.attribute.append(onnx.helper.make_attribute("_transpose_perm", perm))

    cast = next((node for node in path if node.op_type == "Cast"), None)
    if cast is not None:
        cast.input[0] = marker.output[0]
        weight_output = cast.output[0]
    else:
        weight_output = marker.output[0]
    terminal.input[1] = weight_output
    _remove_nodes(
        graph,
        [node for node in (prefix_reshape, reshape, transpose) if node is not None],
    )

    scale = next(item for item in graph.initializer if item.name == marker.input[1])
    scale_values = numpy_helper.to_array(scale).reshape(-1, 1)
    _replace_initializer(graph, numpy_helper.from_array(scale_values, scale.name))


def _has_shared_weight_initializer(producers, consumers, target_name: str) -> bool:
    """Return True if an upstream 2D+ float initializer feeding target_name has multiple consumers."""
    visited: set[str] = set()
    stack: list[str] = [target_name]
    float_dtypes = {
        onnx.TensorProto.FLOAT,
        onnx.TensorProto.FLOAT16,
        onnx.TensorProto.BFLOAT16,
        onnx.TensorProto.DOUBLE,
    }
    while stack:
        name = stack.pop()
        if not name or name in visited:
            continue
        visited.add(name)
        producer = producers.get(name)
        if isinstance(producer, onnx.TensorProto):
            if (
                producer.data_type in float_dtypes
                and len(producer.dims) >= 2
                and len(consumers.get(name, [])) != 1
            ):
                return True
        elif isinstance(producer, onnx.NodeProto):
            stack.extend(inp for inp in producer.input if inp and inp not in visited)
    return False


def _normalize_nvfp4_path(
    graph: onnx.GraphProto,
    marker: onnx.NodeProto,
    weight: onnx.TensorProto,
    prefix_reshape: onnx.NodeProto | None,
    path: list[onnx.NodeProto],
    terminal: onnx.NodeProto,
    producers,
) -> None:
    graph_outputs = {out.name for out in graph.output if out.name}
    graph_output_elem_types = {
        out.name: out.type.tensor_type.elem_type
        for out in graph.output
        if out.name and out.type.HasField("tensor_type")
    }
    full_path = list(path)
    reshape = next((node for node in full_path if node.op_type == "Reshape"), None)
    if prefix_reshape is None and reshape is not None:
        raise NotImplementedError(
            f"Unsupported Dynamo NVFP4 weight '{weight.name}': restoring Reshape requires a "
            "pre-Reshape."
        )
    if prefix_reshape is not None:
        if reshape is None:
            raise NotImplementedError(
                f"Unsupported Dynamo NVFP4 weight '{weight.name}': missing restoring Reshape."
            )
        _validate_restoring_reshape(full_path, weight, producers, "NVFP4")

    transpose = next((node for node in full_path if node.op_type == "Transpose"), None)
    if (
        transpose is not None
        and terminal.op_type == "Gemm"
        and list(_attribute(transpose, "perm") or []) != [1, 0]
    ):
        raise NotImplementedError(
            f"Unsupported Dynamo NVFP4 weight '{weight.name}': only a rank-2 transpose is supported."
        )

    nodes_to_remove: list[onnx.NodeProto] = []
    helper_nodes_after_marker: list[onnx.NodeProto] = []
    orig_marker_output = marker.output[0]
    canonical_fp32 = orig_marker_output
    blocked_fp32: str | None = None

    if prefix_reshape is not None:
        marker.input[0] = weight.name
        if prefix_reshape.output[0] not in graph_outputs:
            nodes_to_remove.append(prefix_reshape)
        if orig_marker_output in graph_outputs:
            canonical_fp32 = _make_unique_tensor_name(graph, f"{orig_marker_output}_canonical")
            marker.output[0] = canonical_fp32
            marker_out_dtype = graph_output_elem_types.get(orig_marker_output, 0)
            if marker_out_dtype not in (0, onnx.TensorProto.FLOAT):
                blocked_fp32 = _make_unique_tensor_name(graph, f"{canonical_fp32}_blocked")
                helper_nodes_after_marker.extend(
                    [
                        onnx.helper.make_node(
                            "Reshape",
                            [canonical_fp32, prefix_reshape.input[1]],
                            [blocked_fp32],
                            name=f"{blocked_fp32}_reshape",
                        ),
                        onnx.helper.make_node(
                            "Cast",
                            [blocked_fp32],
                            [orig_marker_output],
                            name=f"{orig_marker_output}_output_cast",
                            to=marker_out_dtype,
                        ),
                    ]
                )
            else:
                blocked_fp32 = orig_marker_output
                helper_nodes_after_marker.append(
                    onnx.helper.make_node(
                        "Reshape",
                        [canonical_fp32, prefix_reshape.input[1]],
                        [orig_marker_output],
                        name=f"{orig_marker_output}_blocked_reshape",
                    )
                )

    last_public_idx = max(
        (idx for idx, node in enumerate(full_path) if node.output[0] in graph_outputs),
        default=None,
    )
    cast = next((node for node in full_path if node.op_type == "Cast"), None)

    reused_matmul_transpose = False
    if transpose is not None and terminal.op_type == "Gemm":
        trans_b = next((item for item in terminal.attribute if item.name == "transB"), None)
        if trans_b is None:
            terminal.attribute.append(onnx.helper.make_attribute("transB", 1))
        else:
            trans_b.i = 1 - trans_b.i
        terminal.input[1] = canonical_fp32
    elif transpose is not None and terminal.op_type == "MatMul":
        transpose_public_non_fp32 = transpose.output[
            0
        ] in graph_outputs and graph_output_elem_types.get(transpose.output[0], 0) not in (
            0,
            onnx.TensorProto.FLOAT,
        )
        if transpose.output[0] in graph_outputs and (cast is not None or transpose_public_non_fp32):
            compute_trans_out = _make_unique_tensor_name(
                graph, f"{transpose.output[0]}_nvfp4_compute"
            )
            perm = list(_attribute(transpose, "perm") or [])
            compute_transpose_node = (
                onnx.helper.make_node(
                    "Transpose",
                    [canonical_fp32],
                    [compute_trans_out],
                    name=f"{compute_trans_out}_transpose",
                    perm=perm,
                )
                if perm
                else onnx.helper.make_node(
                    "Transpose",
                    [canonical_fp32],
                    [compute_trans_out],
                    name=f"{compute_trans_out}_transpose",
                )
            )
            helper_nodes_after_marker.append(compute_transpose_node)
            terminal.input[1] = compute_trans_out
        else:
            reused_matmul_transpose = True
            transpose.input[0] = canonical_fp32
            terminal.input[1] = transpose.output[0]
    else:
        terminal.input[1] = canonical_fp32

    kept_outputs: set[str] = set()
    if reused_matmul_transpose and transpose is not None:
        kept_outputs.add(transpose.output[0])

    if last_public_idx is not None:
        public_chain = full_path[: last_public_idx + 1]
        if public_chain[0].op_type == "Identity" and public_chain[0].output[0] not in graph_outputs:
            public_chain = public_chain[1:]
        if (
            reshape is not None
            and public_chain
            and public_chain[0].output[0] == reshape.output[0]
            and reshape.output[0] not in graph_outputs
        ):
            public_chain = public_chain[1:]

        if public_chain:
            reshape_idx_in_full = (
                next(
                    (i for i, n in enumerate(full_path) if n.output[0] == reshape.output[0]),
                    None,
                )
                if reshape is not None
                else None
            )
            first_idx_in_full = next(
                i for i, n in enumerate(full_path) if n.output[0] == public_chain[0].output[0]
            )
            needs_blocked_input = (
                prefix_reshape is not None
                and reshape_idx_in_full is not None
                and first_idx_in_full < reshape_idx_in_full
            )
            if needs_blocked_input:
                assert prefix_reshape is not None
                if blocked_fp32 is None:
                    blocked_fp32 = _make_unique_tensor_name(graph, f"{canonical_fp32}_blocked")
                    helper_nodes_after_marker.append(
                        onnx.helper.make_node(
                            "Reshape",
                            [canonical_fp32, prefix_reshape.input[1]],
                            [blocked_fp32],
                            name=f"{blocked_fp32}_reshape",
                        )
                    )
                chain_entry = blocked_fp32
            else:
                chain_entry = canonical_fp32

            pre_cast_public_dtype = next(
                (
                    graph_output_elem_types.get(n.output[0], 0)
                    for n in itertools.takewhile(lambda n: n.op_type != "Cast", public_chain)
                    if n.output[0] in graph_outputs
                    and graph_output_elem_types.get(n.output[0], 0) != 0
                ),
                0,
            )
            if pre_cast_public_dtype not in (0, onnx.TensorProto.FLOAT):
                cast_entry = _make_unique_tensor_name(graph, f"{chain_entry}_public_cast")
                helper_nodes_after_marker.append(
                    onnx.helper.make_node(
                        "Cast",
                        [chain_entry],
                        [cast_entry],
                        name=f"{cast_entry}_node",
                        to=pre_cast_public_dtype,
                    )
                )
                chain_entry = cast_entry

            public_chain[0].input[0] = chain_entry
            for prev_node, next_node in itertools.pairwise(public_chain):
                next_node.input[0] = prev_node.output[0]
            kept_outputs.update(n.output[0] for n in public_chain)

    nodes_to_remove.extend(node for node in full_path if node.output[0] not in kept_outputs)

    if helper_nodes_after_marker:
        marker_index = next(
            idx for idx, n in enumerate(graph.node) if n.output and n.output[0] == marker.output[0]
        )
        for offset, helper_node in enumerate(helper_nodes_after_marker, start=1):
            graph.node.insert(marker_index + offset, helper_node)

    _remove_nodes(graph, nodes_to_remove)


def _validate_marker_domain(marker: onnx.NodeProto, expected_domain: str) -> None:
    if marker.domain != expected_domain:
        raise NotImplementedError(
            f"Unsupported Dynamo quantization marker '{marker.op_type}': unexpected domain "
            f"'{marker.domain}'."
        )


def normalize_dynamo_weight_paths(model: onnx.ModelProto) -> onnx.ModelProto:
    """Normalize supported Dynamo static-weight paths for the legacy format packers."""
    graph = model.graph
    producers = get_tensor_producer_nodes(graph, get_initializer_producers=True)
    consumers = get_tensor_consumer_nodes(graph)
    static_values: dict[str, bool] = {}

    for marker in list(graph.node):
        kind = None
        marker_output = marker.output[0]
        if marker.op_type == "TRT_FP4QDQ":
            _validate_marker_domain(marker, "trt")
            kind = "nvfp4"
        elif marker.op_type == "TRT_MXFP8DequantizeLinear" and _has_static_weight_source(
            producers, marker.input[0], static_values
        ):
            _validate_marker_domain(marker, "trt")
            kind = "mxfp8"
        elif marker.op_type == "DequantizeLinear" and (_attribute(marker, "block_size") or 0) > 0:
            producer = producers.get(marker.input[0])
            if (
                not isinstance(producer, onnx.NodeProto)
                or producer.op_type != "TRT_FP4DynamicQuantize"
            ):
                if marker.domain != "trt":
                    _validate_marker_domain(marker, "")
                kind = "int4"
        elif marker.op_type in {
            "TRT_FP8QuantizeLinear",
            "QuantizeLinear",
        } and _has_static_weight_source(producers, marker.input[0], static_values):
            expected_domain = "trt" if marker.op_type == "TRT_FP8QuantizeLinear" else ""
            _validate_marker_domain(marker, expected_domain)
            dq = _single_consumer(consumers, marker.output[0], marker.input[0])
            expected_dq = (
                "TRT_FP8DequantizeLinear"
                if marker.op_type == "TRT_FP8QuantizeLinear"
                else "DequantizeLinear"
            )
            if dq.op_type != expected_dq or dq.domain != marker.domain:
                raise NotImplementedError(
                    f"Unsupported Dynamo quantized weight '{marker.input[0]}': expected a matching "
                    f"{expected_dq}."
                )
            if list(dq.input[1:]) != list(marker.input[1:]):
                raise NotImplementedError(
                    f"Unsupported Dynamo quantized weight '{marker.input[0]}': "
                    "Q/DQ scale and zero-point inputs must match."
                )
            kind = "fp8" if marker.op_type.startswith("TRT_") else "int8"
            marker_output = dq.output[0]
        if kind is None:
            continue

        if kind in {"fp8", "int8"}:
            conv_weight = marker_output
            direct_consumers = consumers.get(conv_weight, [])
            # FP8 Q/DQ runs in FP32, so a lower-precision Conv weight arrives through one Cast.
            if len(direct_consumers) == 1 and direct_consumers[0].op_type == "Cast":
                conv_weight = direct_consumers[0].output[0]
                direct_consumers = consumers.get(conv_weight, [])
            if (
                len(direct_consumers) == 1
                and direct_consumers[0].op_type == "Conv"
                and len(direct_consumers[0].input) > 1
                and direct_consumers[0].input[1] == conv_weight
            ):
                continue

        if kind == "nvfp4":
            marker_input = marker.input[0]
            input_producer = producers.get(marker_input)
            is_direct_or_reshaped_init = isinstance(input_producer, onnx.TensorProto) or (
                isinstance(input_producer, onnx.NodeProto)
                and input_producer.op_type == "Reshape"
                and isinstance(producers.get(input_producer.input[0]), onnx.TensorProto)
            )
            if (
                not is_direct_or_reshaped_init
                and len(consumers.get(marker_input, [])) == 1
                and _is_static_value(producers, marker_input, static_values)
                and not _has_shared_weight_initializer(producers, consumers, marker_input)
                and _materialize_weight_initializer(graph, marker_input, consumer_node=marker)
            ):
                producers = get_tensor_producer_nodes(graph, get_initializer_producers=True)
                consumers = get_tensor_consumer_nodes(graph)

        weight, prefix_reshape = _weight_source(graph, producers, consumers, marker)
        path, terminal = _path_after_marker(consumers, marker_output, weight.name)
        if kind in {"fp8", "int8", "mxfp8"}:
            _validate_restoring_reshape(path, weight, producers, kind.upper())
            _fold_prefix_reshape(graph, marker, weight, prefix_reshape, producers)
        if kind in {"int4", "mxfp8"}:
            _split_scale(
                graph,
                producers,
                consumers,
                marker,
                materialize_initializer=kind == "int4",
            )
        if kind == "int4":
            if not marker.name.startswith(_DYNAMO_INT4_NODE_PREFIX):
                marker.name = f"{_DYNAMO_INT4_NODE_PREFIX}{marker.name}"
            _normalize_int4_path(graph, marker, weight, prefix_reshape, path, terminal, producers)
            marker.domain = ""
        elif kind == "mxfp8" and not marker.name.startswith(_DYNAMO_MXFP8_NODE_PREFIX):
            marker.name = f"{_DYNAMO_MXFP8_NODE_PREFIX}{marker.name}"
        elif kind == "nvfp4":
            _normalize_nvfp4_path(graph, marker, weight, prefix_reshape, path, terminal, producers)

    return model


def _is_unlowered_marker(node: onnx.NodeProto) -> bool:
    return (
        node.op_type in _CARRIER_OPS
        or node.op_type in _STATIC_MARKERS
        or node.name.startswith((_DYNAMO_INT4_NODE_PREFIX, _DYNAMO_MXFP8_NODE_PREFIX))
    )


def _reject_quantized_subgraphs(graph, _parent_node, is_subgraph):
    if is_subgraph and any(
        node.domain not in {"", "ai.onnx"}
        or _is_unlowered_marker(node)
        or node.op_type in _ALLOWED_TRT_OPS
        or node.op_type in {"QuantizeLinear", "DequantizeLinear"}
        for node in graph.node
    ):
        raise NotImplementedError(
            "Dynamo ONNX export does not support quantized or custom-domain subgraphs."
        )


def finalize_dynamo_export(model: onnx.ModelProto, expected_opset: int) -> onnx.ModelProto:
    """Normalize final domains and reject unresolved Dynamo export artifacts."""
    walk_subgraphs_recursive(model.graph, _reject_quantized_subgraphs)
    producers = get_tensor_producer_nodes(model.graph)
    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    for node in model.graph.node:
        if node.domain == "trt" and node.op_type == "QuantizeLinear":
            node.domain = ""
        elif node.domain == "trt" and node.op_type == "DequantizeLinear":
            producer = producers.get(node.input[0])
            initializer = initializers.get(node.input[0])
            if (isinstance(producer, onnx.NodeProto) and producer.op_type == "QuantizeLinear") or (
                initializer is not None and initializer.data_type == onnx.TensorProto.FLOAT8E4M3FN
            ):
                node.domain = ""

    unresolved = [
        f"{node.domain}::{node.op_type}"
        for node in model.graph.node
        if _is_unlowered_marker(node)
        or node.domain not in {"", "ai.onnx", "trt"}
        or (node.op_type in _ALLOWED_TRT_OPS and node.domain != "trt")
        or (node.domain == "trt" and node.op_type not in _ALLOWED_TRT_OPS)
    ]
    if unresolved:
        raise RuntimeError(
            "Dynamo ONNX export left unresolved quantization operators: "
            + ", ".join(sorted(set(unresolved)))
        )
    if model.functions:
        raise RuntimeError("Dynamo ONNX export left local ONNX functions in the model.")

    default_opset = next(
        (item for item in model.opset_import if item.domain in {"", "ai.onnx"}), None
    )
    if default_opset is None or default_opset.version != expected_opset:
        actual = None if default_opset is None else default_opset.version
        raise RuntimeError(f"Expected ONNX opset {expected_opset}; found {actual}.")
    trt_nodes = [node for node in model.graph.node if node.domain == "trt"]
    trt_import = next((item for item in model.opset_import if item.domain == "trt"), None)
    if trt_nodes and (trt_import is None or trt_import.version != 1):
        raise RuntimeError("TensorRT-domain operators require trt opset 1.")
    if not trt_nodes and trt_import is not None:
        model.opset_import.remove(trt_import)

    _sync_initializer_metadata(model.graph)
    return model
