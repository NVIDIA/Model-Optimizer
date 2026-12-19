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

"""Various utils to support inserting Q/DQ nodes."""

import warnings
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import torch
from onnx import numpy_helper

from modelopt.onnx.logging_config import logger
from modelopt.onnx.quantization.graph_indexing import (
    get_tensor_consumer_nodes,
    get_tensor_from_name,
    get_tensor_producer_nodes,
)
from modelopt.onnx.quantization.graph_rewrites import remove_redundant_cast_nodes
from modelopt.onnx.quantization.quant_utils import (
    compute_e8m0,
    get_amax,
    get_num_bits,
    get_weights_scaling_factor,
    get_weights_scaling_factor_2,
    pack_weights_to_int4,
    quantize,
)
from modelopt.onnx.utils import export_onnx, get_attribute, has_attribute, read_f16_tensor_as_fp32

QUANTIZE_NODE_NAME = "QuantizeLinear"
DEQUANTIZE_NODE_NAME = "DequantizeLinear"

onnx_dtype_map = {
    "BFloat16": onnx.TensorProto.BFLOAT16,
    "Float": onnx.TensorProto.FLOAT,
    "Float4": onnx.TensorProto.FLOAT4E2M1,
    "Float8": onnx.TensorProto.FLOAT8E4M3FN,
    "Half": onnx.TensorProto.FLOAT16,
    "INT8": onnx.TensorProto.INT8,
    "UINT8": onnx.TensorProto.UINT8,
    "INT4": onnx.TensorProto.INT4,
    "UINT4": onnx.TensorProto.UINT4,
}
onnx_bit_dtype_signed_map = {4: "INT4", 8: "INT8"}
onnx_bit_dtype_unsigned_map = {4: "UINT4", 8: "UINT8"}

# Integer weight types qdq_to_dq can emit, keyed by the zero point's ONNX type. The
# DequantizeLinear left in the graph keeps its zero point, so the weight must match it.
qdq_weight_np_dtype_map = {
    onnx.TensorProto.INT8: np.int8,
    onnx.TensorProto.UINT8: np.uint8,
}

np_dtype_map = {
    "Float": np.float32,
    "Half": np.float16,
    "INT8": np.int8,
    "UINT8": np.uint8,
}


def use_trt_qdq_ops():
    """Globally set node names to TRT custom names."""
    logger.debug("Using TRT QDQ ops")
    global QUANTIZE_NODE_NAME
    QUANTIZE_NODE_NAME = "TRT_INT4QuantizeLinear"
    global DEQUANTIZE_NODE_NAME
    DEQUANTIZE_NODE_NAME = "TRT_INT4DequantizeLinear"


def _wq_name(name: str):
    return name + "_i4"


def _scale_name(name: str):
    return name + "_scale"


def _awq_scale_name(name: str):
    return name + "_awq_scale"


def _zp_name(name: str):
    return name + "_zp"


def _q_name(name: str):
    return name + "_QuantizeLinear"


def _q_out_name(name: str):
    return name + "_QuantizeLinear_Output"


def _dq_name(name: str):
    return name + "_DequantizeLinear"


def _pqs_name(name: str):
    return name + "_PQS"


def _dq_out_name(name: str):
    return name + "_DequantizeLinear_Output"


def _pqs_out_name(name: str):
    return name + "_PQS_Tensor"


def make_gs_quantized_weight(name: str, wq: np.ndarray, dtype) -> gs.Constant:
    """Create a GraphSurgeon tensor from a quantized weight tensor.

    `name` is the desired _basename_ of the tensor.
    """
    return gs.make_constant(_wq_name(name), np.asarray(wq), dtype)


def make_gs_zp(name: str, shape: Sequence[int], dtype) -> gs.Constant:
    """Create a GraphSurgeon zero-point tensor of all zeroes with the given shape.

    `name` is the desired _basename_ of the tensor.
    """
    return gs.make_constant(
        _zp_name(name),
        np.zeros(shape, dtype=onnx.helper.tensor_dtype_to_np_dtype(dtype)),
        dtype,
    )


def make_gs_scale(name: str, scale: np.ndarray) -> gs.Constant:
    """Create a GraphSurgeon scale tensor from the given numpy array.

    `name` is the desired _basename_ of the tensor.
    """
    return gs.Constant(_scale_name(name), np.asarray(scale))


def make_gs_awq_scale(name: str, scale: np.ndarray) -> gs.Constant:
    """Create a GraphSurgeon scale tensor from the given numpy array.

    `name` is the desired _basename_ of the tensor.
    """
    return gs.Constant(_awq_scale_name(name), np.asarray(scale))


def make_gs_quantize_output(
    name: str, shape: Sequence[int], dtype: onnx.TensorProto.DataType
) -> gs.Variable:
    """Create a GraphSurgeon variable representing the output of a quantize node.

    `name` is the desired _basename_ of the node.
    """
    return gs.make_variable(_q_out_name(name), dtype=dtype, shape=shape)


def make_gs_quantize_node(
    name: str,
    inputs: Sequence[gs.Tensor],
    outputs: Sequence[gs.Tensor],
    attributes: dict[str, Any] | None = None,
) -> gs.Node:
    """Create a GraphSurgeon Quantize node.

    `name` is the desired _basename_ of the node.
    """
    return gs.Node(
        QUANTIZE_NODE_NAME,
        name=_q_name(name),
        inputs=inputs,
        outputs=outputs,
        attrs=attributes,
    )


def make_gs_pre_quant_scale_output(
    name: str,
    shape: Sequence[int],
    dtype: np.dtype,
) -> gs.Variable:
    """Create a GraphSurgeon variable representing the output of a quantize node.

    `name` is the desired _basename_ of the node.
    """
    return gs.Variable(_pqs_out_name(name), dtype=dtype, shape=shape)


def make_gs_dequantize_output(
    name: str,
    shape: Sequence[int],
    dtype: np.dtype,
) -> gs.Variable:
    """Create a GraphSurgeon variable representing the output of a quantize node.

    `name` is the desired _basename_ of the node.
    """
    return gs.Variable(_dq_out_name(name), dtype=dtype, shape=shape)


def make_gs_pre_quant_scale_node(
    name: str, inputs: Sequence[gs.Tensor], outputs: Sequence[gs.Tensor]
) -> gs.Node:
    """Create a GraphSurgeon Dequantize node.

    `name` is the desired _basename_ of the node.
    """
    return gs.Node(
        "Mul",
        name=_pqs_name(name),
        inputs=inputs,
        outputs=outputs,
    )


def make_gs_dequantize_node(
    name: str,
    inputs: Sequence[gs.Tensor],
    outputs: Sequence[gs.Tensor],
    attributes: dict[str, Any] | None = None,
) -> gs.Node:
    """Create a GraphSurgeon Dequantize node.

    `name` is the desired _basename_ of the node.
    """
    return gs.Node(
        DEQUANTIZE_NODE_NAME,
        name=_dq_name(name),
        inputs=inputs,
        outputs=outputs,
        attrs=attributes,
    )


def _postprocess_qdq(
    graph: gs.Graph,
    orig_weight_names: set[str],
    q_nodes: dict[str, gs.Node] = {},
    dq_nodes: dict[str, gs.Node] = {},
):
    # Inserts all newly created nodes to graph.
    # Update all consumers of original initializers to point to the DQ nodes.
    logger.debug(f"Postprocessing QDQ nodes for {len(orig_weight_names)} weights")
    for node in graph.nodes:
        for i in range(len(node.inputs)):
            key = node.inputs[i].name
            if key not in orig_weight_names:
                continue
            node.inputs[i] = dq_nodes[key].outputs[0]

    # Insert new nodes.
    graph.nodes.extend(q_nodes.values())
    graph.nodes.extend(dq_nodes.values())

    graph.cleanup()
    graph.toposort()
    logger.debug(f"Added {len(q_nodes)} Q nodes and {len(dq_nodes)} DQ nodes")


def insert_pre_quant_scale_nodes(
    graph: gs.Graph, input_tensors: dict[str, str], pre_quant_scale: dict[str, np.ndarray]
):
    """Insert new mul nodes into graph.

    Args:
        graph: The graph to modify.
        input_tensors: A dictionary of weight tensor names mapped to corresponding input tensor names
        pre_quant_scale: A map from ONNX input tensor name to corresponding pre-quant scale.
    """
    logger.debug(f"Inserting pre-quant scale nodes for {len(pre_quant_scale)} tensors")

    def _insert_helper(
        weight_tensor_name: str,
        input_tensor_name: str,
        scale: np.ndarray,
        mul_nodes: list[gs.Node],
    ):
        pre_quant_scale_tensor = make_gs_awq_scale(weight_tensor_name, scale)
        # The weight was quantized as W * scale, so every MatMul/Gemm that reads it needs its
        # activation divided by the scale. A shared weight can have several consumers, and they
        # may read different activations: give each activation tensor one Mul.
        consumers = [
            node
            for node in graph.nodes
            if node.op in ["Gemm", "MatMul"]
            and len(node.inputs) > 1
            and node.inputs[1].name == _dq_out_name(weight_tensor_name)
        ]
        consumers.sort(key=lambda node: node.inputs[0].name != input_tensor_name)
        act_to_mul: dict[tuple[str, bool], gs.Node] = {}
        transposed_scale_tensor = None
        for node in consumers:
            pqs_in = node.inputs[0]
            # A Gemm with transA=1 reads its activation as [K, M], so the scale goes on axis 0.
            trans_a = node.op == "Gemm" and bool(node.attrs.get("transA", 0))
            mul_node = act_to_mul.get((pqs_in.name, trans_a))
            if mul_node is None:
                # The first Mul keeps the usual names; extra ones are named after their input,
                # with a counter if that name is already taken.
                name = weight_tensor_name
                if act_to_mul:
                    base = name = f"{weight_tensor_name}_{pqs_in.name}"
                    suffix = 1
                    while _pqs_name(name) in taken_names or _pqs_out_name(name) in taken_names:
                        name = f"{base}_{suffix}"
                        suffix += 1
                taken_names.update((_pqs_name(name), _pqs_out_name(name)))
                pqs_out = make_gs_pre_quant_scale_output(
                    name, shape=pqs_in.shape, dtype=scale.dtype
                )
                scale_tensor = pre_quant_scale_tensor
                if trans_a:
                    if transposed_scale_tensor is None:
                        transposed_name = f"{pre_quant_scale_tensor.name}_transposed"
                        suffix = 1
                        while transposed_name in taken_names:
                            transposed_name = f"{pre_quant_scale_tensor.name}_transposed_{suffix}"
                            suffix += 1
                        taken_names.add(transposed_name)
                        transposed_scale_tensor = gs.Constant(
                            transposed_name, np.asarray(scale).reshape(-1, 1)
                        )
                    scale_tensor = transposed_scale_tensor
                mul_node = make_gs_pre_quant_scale_node(
                    name, inputs=[pqs_in, scale_tensor], outputs=[pqs_out]
                )
                act_to_mul[(pqs_in.name, trans_a)] = mul_node
                mul_nodes.append(mul_node)
            node.inputs[0] = mul_node.outputs[0]

    taken_names = set(graph.tensors()) | {node.name for node in graph.nodes}
    mul_nodes: list[gs.Node] = []
    for w_name, scale in pre_quant_scale.items():
        inv_scale = 1.0 / scale
        _insert_helper(w_name, input_tensors[w_name], inv_scale, mul_nodes)

    graph.nodes.extend(mul_nodes)

    graph.cleanup()
    graph.toposort()


def get_tensor_dtype(num_bits: int = 4, has_zero_point: bool = False) -> int:
    """Get the appropriate tensor dtype based on precision info and zero point presence.

    Args:
        num_bits: Number of bits for quantization
        has_zero_point: Whether the tensor has a zero point
    Returns:
        ONNX tensor data type constant
    """
    if has_zero_point:
        dtype_str = onnx_bit_dtype_unsigned_map[num_bits]
    else:
        dtype_str = onnx_bit_dtype_signed_map[num_bits]
    return onnx_dtype_map[dtype_str]


def update_attributes_for_per_channel_nodes(
    attributes: dict[str, Any] | None = None, num_bits: int = 4
) -> dict[str, Any] | None:
    """Get the attributes for per-channel nodes."""
    attrs = attributes.copy() if attributes is not None else None
    if ((attrs is not None) and (attrs.get("block_size", None) == -1)) or (num_bits == 8):
        if attrs is not None:
            attrs["axis"] = 1
            if "block_size" in attrs:
                del attrs["block_size"]
    return attrs


def validate_scale_shape_for_per_channel_nodes(
    scale: np.ndarray, attrs: dict[str, Any] | None = None, num_bits: int = 4
):
    """Validate the shape of the scale tensor for per-channel nodes."""
    if attrs is not None:
        if ("block_size" not in attrs) or (num_bits == 8):
            assert scale.ndim == 1, "Scale shape is not valid for per-channel nodes"


def insert_dq_nodes(
    graph: gs.Graph,
    scales: dict[str, np.ndarray],
    quantized_weights: dict[str, np.ndarray],
    attributes: dict[str, Any] | None = None,
    zero_points: dict[str, np.ndarray] | None = None,
    layer_info: dict[str, dict] | None = None,
    transposed_weights: set[str] | None = None,
    column_major: bool = False,
):
    """Insert new initializers and DQ nodes into graph.

    Args:
        graph: The graph to modify.
        weights: A map from ONNX initializer name to tensor.
        scales: A map from ONNX initializer name to desired scale factor for that initializer.
        dq_only: Whether to only insert dq nodes.
        layer_info: Optional dictionary mapping tensor names to precision (old format) or
            to layer configuration dict (new format with precision, block_size, axis).
        transposed_weights: Weights of a ``Gemm`` with ``transB=1``, stored as ``[N, K]`` (or as
            ``[K, N]`` after the column-major transpose). Other weights are stored as ``[K, N]``
            (or ``[N, K]``). The per-channel DQ axis follows the stored layout.
        column_major: Whether ``apply_column_major_transformation`` was applied to the weights.
    """
    logger.debug(f"Inserting DQ nodes for {len(scales)} weights")

    def _insert_helper(
        name: str,
        wq: np.ndarray,
        scale: np.ndarray,
        dq_nodes: dict[str, gs.Node],
        zp: np.ndarray,
        attrs: dict[str, Any] | None = None,
        num_bits: int = 4,
    ):
        tensor_dtype = get_tensor_dtype(num_bits, zp is not None)

        wq_tensor = make_gs_quantized_weight(name, wq, tensor_dtype)
        scale_tensor = make_gs_scale(name, scale)
        dq_out = make_gs_dequantize_output(name, shape=wq.shape, dtype=scale.dtype)
        inputs = [wq_tensor, scale_tensor]
        if zp is not None:
            zp_tensor = gs.make_constant(_zp_name(name), zp, tensor_dtype)
            inputs.append(zp_tensor)
        dq_node = make_gs_dequantize_node(
            name,
            inputs=inputs,
            outputs=[dq_out],
            attributes=attrs,
        )
        dq_nodes[name] = dq_node

    dq_nodes = {}
    for name, scale in scales.items():
        zp = None
        if zero_points is not None:
            zp = zero_points.get(name)
            assert zp is not None, "zero-point is enabled but zero-point values not found"

        num_bits = get_num_bits(layer_info, name)
        # Updating the attributes for per-channel nodes.
        attrs = update_attributes_for_per_channel_nodes(attributes, num_bits)
        if attrs is not None and attrs.get("block_size", 0) > 0:
            # Gemm and column-major paths can transpose the stored weights and scales.
            blocked_axes = [
                axis
                for axis, (weight_dim, scale_dim) in enumerate(
                    zip(quantized_weights[name].shape, scale.shape, strict=True)
                )
                if weight_dim != scale_dim
            ]
            if len(blocked_axes) == 1:
                attrs["axis"] = blocked_axes[0]
        validate_scale_shape_for_per_channel_nodes(scale, attrs, num_bits)
        is_transposed = bool(transposed_weights) and name in transposed_weights
        if attrs is not None and "block_size" not in attrs and (is_transposed or column_major):
            # One scale per output channel (N). The stored weight is [K, N] (MatMul,
            # Gemm transB=0) or [N, K] (Gemm transB=1), and the column-major transpose swaps
            # it, so N is axis 1 when both or neither apply and axis 0 otherwise. Blocked
            # weights get their axis from the shapes above.
            attrs["axis"] = 1 if is_transposed == column_major else 0
        _insert_helper(
            name,
            quantized_weights[name],
            scale,
            dq_nodes,
            zp,
            attrs,
            num_bits=num_bits,
        )

    _postprocess_qdq(
        graph,
        orig_weight_names=set(scales.keys()),
        dq_nodes=dq_nodes,
    )


def insert_qdq_nodes(
    graph: gs.Graph,
    scales: dict[str, np.ndarray],
    weight_map: dict[str, gs.Tensor],
    layer_info: dict[str, dict] | None = None,
    attributes: dict[str, Any] | None = None,
):
    """Insert scales and QDQ nodes into graph.

    Args:
        graph: The graph to modify.
        scales: A map from ONNX initializer name to desired scale factor for that initializer.
        weight_map: A map from ONNX initializer name to graphsurgeon tensor.
        layer_info: Optional dictionary mapping tensor names to precision (old format) or
            to layer configuration dict (new format with precision, block_size, axis).
        attributes: Quantization axis and block size for the Q/DQ nodes.
    """
    logger.debug(f"Inserting QDQ nodes for {len(scales)} weights")

    def _insert_helper(
        name: str,
        weight_to_quantize: gs.Tensor,
        scale: np.ndarray,
        q_nodes: dict[str, gs.Node],
        dq_nodes: dict[str, gs.Node],
        attrs: dict[str, Any] | None = None,
        num_bits: int = 4,
    ):
        tensor_dtype = get_tensor_dtype(num_bits)

        scale_tensor = make_gs_scale(name, scale)
        zp_tensor = make_gs_zp(name, scale.shape, tensor_dtype)
        q_out = make_gs_quantize_output(name, weight_to_quantize.shape, tensor_dtype)
        q_node = make_gs_quantize_node(
            name,
            inputs=[weight_to_quantize, scale_tensor, zp_tensor],
            outputs=[q_out],
            attributes=attrs,
        )
        dq_out = make_gs_dequantize_output(name, shape=weight_to_quantize.shape, dtype=scale.dtype)
        dq_node = make_gs_dequantize_node(
            name, inputs=[q_out, scale_tensor, zp_tensor], outputs=[dq_out], attributes=attrs
        )
        q_nodes[name] = q_node
        dq_nodes[name] = dq_node

    q_nodes, dq_nodes = {}, {}
    for name, scale in scales.items():
        num_bits = get_num_bits(layer_info, name)
        attrs = update_attributes_for_per_channel_nodes(attributes, num_bits)
        _insert_helper(
            name,
            weight_map[name],
            scale,
            q_nodes,
            dq_nodes,
            attrs=attrs,
            num_bits=num_bits,
        )

    _postprocess_qdq(
        graph,
        orig_weight_names=set(scales.keys()),
        q_nodes=q_nodes,
        dq_nodes=dq_nodes,
    )


def replace_scale_values(graph: onnx.GraphProto, act_scales_dict: dict[str, float]) -> None:
    """Replace scale values in the graph with values from calibration cache.

    Args:
        graph: ONNX graph to modify
        act_scales_dict: Dictionary mapping original tensor names plus '_scale' to new values
    """
    logger.debug(f"Replacing scale values for {len(act_scales_dict)} tensors")
    initializer_indices = {init.name: idx for idx, init in enumerate(graph.initializer)}
    graph_outputs = {output.name for output in graph.output}
    output_scale_names = {
        node.input[0]: node.output[0] + "_scale"
        for node in graph.node
        if node.op_type == "DequantizeLinear" and node.output[0] in graph_outputs
    }

    for node in graph.node:
        if node.op_type != "QuantizeLinear":
            continue

        scale_name = node.input[1]
        # Recover the cached tensor identity when generated parameter names collide.
        # ORT also renames the Q input when DQ restores an original graph output.
        cache_scale_name = scale_name
        if cache_scale_name not in act_scales_dict and node.input[0] not in initializer_indices:
            cache_scale_name = output_scale_names.get(node.output[0], node.input[0] + "_scale")
        if cache_scale_name in act_scales_dict:
            if scale_name not in initializer_indices:
                raise ValueError(f"Scale tensor '{scale_name}' not found in graph initializers")

            scale = onnx.numpy_helper.from_array(
                np.float32(act_scales_dict[cache_scale_name]), scale_name
            )
            graph.initializer[initializer_indices[scale_name]].CopyFrom(scale)
            logger.debug(f"Updated scale value for {scale_name}")
        else:
            # For weight quantizers, verify the weight tensor exists
            weight_name = node.input[0]
            if weight_name not in initializer_indices:
                raise ValueError(f"Weight tensor '{weight_name}' not found in graph initializers")


def has_qdq_nodes(onnx_model: onnx.ModelProto):
    """Check if the onnx graph already has QDQ nodes."""
    qdq_ops = {QUANTIZE_NODE_NAME, DEQUANTIZE_NODE_NAME}
    return any(node.op_type in qdq_ops for node in onnx_model.graph.node)


def _get_graph_metadata(
    graph: onnx.GraphProto,
) -> tuple[dict[str, onnx.TensorProto], dict[str, onnx.NodeProto], dict[str, list[onnx.NodeProto]]]:
    """Get helper dictionaries for efficient graph traversal and node analysis.

    Args:
        graph: ONNX graph to analyze

    Returns:
        Tuple containing:
            - initializers: Maps initializer names to their TensorProto objects
            - tensor_producers: Maps tensor names to their producer nodes
            - tensor_consumers: Maps tensor names to their consumer nodes
    """
    initializers = {init.name: init for init in graph.initializer}
    tensor_producers = get_tensor_producer_nodes(graph)
    tensor_consumers = get_tensor_consumer_nodes(graph)
    return initializers, tensor_producers, tensor_consumers


def _get_scale_and_zp(
    node: onnx.NodeProto,
    initializers: dict[str, onnx.TensorProto],
    tensor_producers: dict[str, onnx.NodeProto],
) -> tuple[onnx.TensorProto, onnx.TensorProto]:
    """Get scale and zero point tensors for a node.

    Args:
        node: ONNX node to get scale and zero point for
        initializers: Dictionary of initializers
        tensor_producers: Dictionary of tensor producers

    Returns:
        Tuple of (scale_tensor, zero_point_tensor)

    Raises:
        ValueError: If scale or zero point cannot be found
    """
    # Get scale tensor
    scale_name = node.input[1]
    if scale_name in initializers:
        scale = initializers[scale_name]
    else:
        producer = tensor_producers.get(scale_name)
        if not producer or not producer.attribute:
            raise ValueError(f"Invalid scale producer for {scale_name}")
        scale = producer.attribute[0].t

    # Get zero point tensor
    zp_name = node.input[2]
    if zp_name in initializers:
        zp = initializers[zp_name]
    else:
        producer = tensor_producers.get(zp_name)
        if not producer or not producer.attribute:
            raise ValueError(f"Invalid zero point producer for {zp_name}")
        zp = producer.attribute[0].t

    return scale, zp


# Consumers whose quantized weights qdq_to_dq knows how to convert.
_REAL_QUANT_WEIGHT_CONSUMERS = {"Conv", "ConvTranspose", "Gemm", "MatMul"}


def _quantization_axis(node: onnx.NodeProto) -> int:
    """Returns a Q/DQ node's quantization axis; ONNX defaults the attribute to 1."""
    return next((attr.i for attr in node.attribute if attr.name == "axis"), 1)


def _get_successive_consumers(
    node: onnx.NodeProto, tensor_consumers: dict[str, list[onnx.NodeProto]]
) -> tuple[onnx.NodeProto, onnx.NodeProto]:
    """Get the DequantizeLinear node and its consumer node for a given QuantizeLinear node.

    This function validates and retrieves the next two nodes in the quantization chain:
    QuantizeLinear -> DequantizeLinear -> [Cast | Transpose]* -> Operation

    Args:
        node: The QuantizeLinear node to find consumers for
        tensor_consumers: Dictionary mapping tensor names to their consumer nodes

    Returns:
        Tuple containing:
            - dq_node: The DequantizeLinear node that consumes the QuantizeLinear output
            - quantized_node: The operation node that consumes the DequantizeLinear output
    """
    dq_node = tensor_consumers.get(node.output[0], [None])[0]
    if not dq_node or dq_node.op_type != "DequantizeLinear":
        raise ValueError(f"Invalid consumer for {node.name}")

    quantized_node = tensor_consumers.get(dq_node.output[0], [None])[0]
    if not quantized_node:
        raise ValueError(f"No consumer found for {dq_node.name}")

    while quantized_node.op_type in ("Cast", "Transpose"):
        next_node = tensor_consumers.get(quantized_node.output[0], [None])[0]
        if not next_node:
            raise ValueError(
                f"No consumer found after {quantized_node.op_type} for {quantized_node.name}"
            )
        quantized_node = next_node

    return dq_node, quantized_node


def _convert_weight(
    weight_array: np.ndarray,
    scale: onnx.TensorProto,
    zp: onnx.TensorProto,
    quantized_node: onnx.NodeProto,
    *,
    dq_axis: int | None = None,
) -> np.ndarray:
    """Convert a weight tensor to INT8/FP8 format based on scale and zero point.

    Args:
        weight_array: The weight tensor to convert
        scale: The scale tensor for quantization
        zp: The zero point tensor for quantization
        quantized_node: The operation node that will use the converted weight
        dq_axis: The axis declared by the source Q/DQ pair, if it declares one

    Returns:
        The converted weight tensor as a numpy array

    Raises:
        ValueError: If scale shape doesn't match weight shape for the operation

    Note:
        - Integer weights are clipped to the range of the zero point's type
        - FP8 weights use float8e4m3fn format
    """
    weight_shape = weight_array.shape
    op_type = quantized_node.op_type

    # Convert onnx tensors to numpy array
    scale_array = onnx.numpy_helper.to_array(scale)
    zp_array = onnx.numpy_helper.to_array(zp)

    if op_type not in _REAL_QUANT_WEIGHT_CONSUMERS:
        raise ValueError(f"Unsupported op_type for real weight quantization: {op_type}")

    # A single scale covers the whole weight, so it broadcasts and no axis applies to it.
    reshape_dims = [1] * len(weight_shape)
    if scale_array.size > 1:
        # Per-axis: the DequantizeLinear left in the graph dequantizes along the axis it
        # declares, and that axis indexes the stored weight whatever the consumer's layout is.
        axis = 1 if dq_axis is None else dq_axis
        if not -len(weight_shape) <= axis < len(weight_shape):
            raise ValueError(
                f"Quantization axis {axis} is out of range for weight shape {weight_shape}"
            )
        axis %= len(weight_shape)
        if scale_array.shape[0] != weight_shape[axis]:
            raise ValueError(
                f"Scale shape {scale_array.shape} does not match weight shape {weight_shape} along axis {axis}"
            )
        reshape_dims[axis] = scale_array.shape[0]

    scale_array = scale_array.reshape(*reshape_dims)
    zp_array = zp_array.reshape(*reshape_dims)

    # Convert to integer/FP8
    if zp.data_type == onnx_dtype_map["Float8"]:
        scaled = np.asarray(weight_array / scale_array) + zp_array
    else:
        weight_dtype = _qdq_weight_dtype(zp)
        bounds = np.iinfo(weight_dtype)
        scaled = np.asarray((weight_array / scale_array).round())
        np.clip(scaled + zp_array, bounds.min, bounds.max, out=scaled)

    return scaled


def _qdq_weight_dtype(zp: onnx.TensorProto) -> type[np.signedinteger | np.unsignedinteger]:
    """Returns the numpy type a converted weight must use for this zero point."""
    weight_dtype = qdq_weight_np_dtype_map.get(zp.data_type)
    if weight_dtype is None:
        raise ValueError(
            f"Unsupported zero point type for real weight quantization: "
            f"{onnx.TensorProto.DataType.Name(zp.data_type)}"
        )
    return weight_dtype


def _cast_fp8(array: np.ndarray) -> np.ndarray:
    """Cast a numpy array to FLOAT8E4M3FN using PyTorch."""
    array_f32_t = torch.from_numpy(array)
    if torch.cuda.is_available():
        array_f32_t = array_f32_t.cuda()
    array_f8_t = array_f32_t.clamp(min=-448, max=448).to(torch.float8_e4m3fn).view(torch.uint8)
    array_f8 = array_f8_t.cpu().numpy().astype(np.uint8)
    return array_f8


def _create_fp8_tensor(scaled: np.ndarray, weight_name: str) -> onnx.TensorProto:
    """Create a FLOAT8E4M3FN tensor directly from numpy array."""
    fp8_data = _cast_fp8(scaled)
    tensor = onnx.numpy_helper.from_array(fp8_data, weight_name)
    tensor.data_type = onnx_dtype_map["Float8"]
    return tensor


def qdq_to_dq(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
    """Convert FP32/FP16 weights of the given ONNX model to INT8/FP8 weights.

    This function converts a model with QDQ (QuantizeLinear-DequantizeLinear) nodes to a model
    with only DQ nodes for weights. It:
    1. Converts FP32/FP16 weights to INT8/FP8
    2. Updates the graph to maintain proper connections
    3. Removes redundant cast nodes in the quantized model (additional optimization for diffusers)

    Args:
        onnx_model: ONNX model protobuf to convert

    Returns:
        ONNX model protobuf with only DQ nodes for weights

    Raises:
        ValueError: If the model is invalid or conversion fails
        RuntimeError: If graph operations fail
    """
    logger.info("Converting model with QDQ nodes to DQ only model")
    if not isinstance(onnx_model, onnx.ModelProto):
        raise ValueError("Input must be an ONNX model protobuf")

    graph = onnx_model.graph
    if not graph.node:
        raise ValueError("Model graph is empty")

    initializers, tensor_producers, tensor_consumers = _get_graph_metadata(graph)
    graph_outputs = {output.name for output in graph.output}
    q_nodes = [
        (idx, node) for idx, node in enumerate(graph.node) if node.op_type == "QuantizeLinear"
    ]
    q_indices = []

    for node_idx, node in q_nodes:
        if not node.input:
            raise ValueError(f"QuantizeLinear node {node.name} has no inputs")
        weight_name = node.input[0]
        logger.debug(f"Processing QDQ node for weight {weight_name}")

        # Nothing to do for non-const weight inputs
        if weight_name in tensor_producers:
            continue

        try:
            # Get weight tensor
            if weight_name not in initializers:
                raise ValueError(f"Weight {weight_name} not found in initializers")
            weight = initializers[weight_name]
            weight_array = onnx.numpy_helper.to_array(weight)

            # Get scale and zero point
            scale, zp = _get_scale_and_zp(node, initializers, tensor_producers)

            # Validate Q->DQ->Op pattern and get consumers
            dq_node, quantized_node = _get_successive_consumers(node, tensor_consumers)

            # Convert weight. The conversion follows the DQ and drops the Q, so a per-axis
            # pair that disagrees on the axis would silently change the output.
            dq_axis, q_axis = _quantization_axis(dq_node), _quantization_axis(node)
            if int(np.prod(scale.dims)) > 1 and (
                q_axis % weight_array.ndim != dq_axis % weight_array.ndim
            ):
                raise ValueError(
                    f"QuantizeLinear axis {q_axis} disagrees with DequantizeLinear axis {dq_axis}"
                )
            scaled = _convert_weight(weight_array, scale, zp, quantized_node, dq_axis=dq_axis)

            # Create and update new weight tensor
            if zp.data_type == onnx_dtype_map["Float8"]:
                new_weight = _create_fp8_tensor(scaled, weight_name)
                logger.debug(f"Converted {weight_name} to FP8")
            else:
                weight_dtype = _qdq_weight_dtype(zp)
                new_weight = onnx.numpy_helper.from_array(scaled.astype(weight_dtype), weight_name)
                logger.debug(f"Converted {weight_name} to {weight_dtype.__name__.upper()}")
            if len(tensor_consumers[weight_name]) > 1 or weight_name in graph_outputs:
                # Keep the float value for other consumers and reuse the removed Q output name.
                new_weight.name = node.output[0]
                graph.initializer.append(new_weight)
            else:
                weight.CopyFrom(new_weight)

            # Track QuantizeLinear node indices for cleanup
            # Note. Scale and zero point tensors are shared between Q and DQ nodes and should not be deleted
            q_indices.append(node_idx)

            # Update following DQ nodes input name, each q should only have one dq consumer
            consumers = tensor_consumers[node.output[0]]
            assert len(consumers) == 1, f"Expected exactly one consumer for {node.name}"
            dq_node = consumers[0]
            assert dq_node.op_type == "DequantizeLinear", (
                f"Expected DequantizeLinear consumer for {node.name}"
            )
            dq_node.input[0] = new_weight.name

        except Exception as e:
            raise RuntimeError(f"Failed to convert node {node.name}: {e!s}")

    # Remove processed nodes
    for node_idx in sorted(q_indices, reverse=True):
        del graph.node[node_idx]

    # Remove redundant cast nodes in the quantized model
    # Note. This optimization is used by diffusers through --dq_only option, so keeping it here as well
    remove_redundant_cast_nodes(graph)
    logger.info(f"Removed {len(q_indices)} Q nodes and redundant cast nodes")

    return onnx_model


def remove_input_dq_and_output_q(
    onnx_model: onnx.ModelProto, quantizable_custom_ops: dict
) -> onnx.ModelProto:
    """Remove DQ nodes from the input and Q from the output of quantized custom ops for TensorRT compatibility.

    TensorRT requires only Q nodes in the inputs and only DQ nodes in the outputs of custom ops.
    For more information, see https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html#q-dq-interaction-with-plugins

    Args:
        onnx_model: ONNX model protobuf to convert
        quantizable_custom_ops: dictionary of custom ops and I/O indices to perform Q and DQ deletions as needed.

    Returns:
        ONNX model protobuf with only Q in the inputs and only DQ in the outputs of custom ops.

    Raises:
        ValueError: If the model is invalid or removal fails
        RuntimeError: If graph operations fail
    """
    logger.info("Deleting DQ nodes in the input and Q nodes in the output of custom ops.")
    if not isinstance(onnx_model, onnx.ModelProto):
        raise ValueError("Input must be an ONNX model protobuf")

    graph = onnx_model.graph
    if not graph.node:
        raise ValueError("Model graph is empty")

    initializers, tensor_producers, tensor_consumers = _get_graph_metadata(graph)
    q_nodes = [
        (idx, node) for idx, node in enumerate(graph.node) if node.op_type == "QuantizeLinear"
    ]
    dq_nodes = [
        (idx, node) for idx, node in enumerate(graph.node) if node.op_type == "DequantizeLinear"
    ]
    q_indices = []
    dq_indices = []

    # Remove DQ nodes in the input of custom ops
    for node_idx, node in dq_nodes:
        consumers = tensor_consumers[node.output[0]]
        for inp_name in node.input:
            logger.debug(f"Processing QDQ node for input {inp_name}")

            # Ignore initializers (scale, zero_point)
            if inp_name in initializers:
                continue

            try:
                # Update the previous Q node output name, each DQ should only have one Q producer
                q_node = tensor_producers[inp_name]
                assert isinstance(q_node, onnx.NodeProto), (
                    f"Expected producer {node.name} to be of type NodeProto"
                )
                assert q_node.op_type == "QuantizeLinear", (
                    f"Expected QuantizeLinear producer for {node.name}"
                )

                # Only remove DQs from the inputs of custom ops
                has_cast = consumers[0].op_type == "Cast"
                consumers_2 = tensor_consumers[consumers[0].output[0]] if has_cast else consumers
                if consumers_2[0].op_type not in quantizable_custom_ops:
                    continue

                if has_cast:
                    # Assume that this input tensor is not meant to be quantized as there's a Cast node between DQ
                    # and the custom op. Keep the Cast node and delete both Q/DQ nodes.
                    q_node_prev = tensor_producers.get(q_node.input[0], None)
                    consumers[0].input[0] = (
                        q_node_prev.output[0] if q_node_prev else q_node.input[0]
                    )
                else:
                    # Rewire graph to connect Q with the node after DQ (skip DQ)
                    for consumer in consumers:
                        for cons_idx, cons_inp in enumerate(consumer.input):
                            if cons_inp == node.output[0]:
                                # If the input tensor is meant to be quantized, delete DQ. Otherwise, delete both Q/DQ.
                                if cons_idx in quantizable_custom_ops[consumer.op_type]["inp"]:
                                    consumer.input[cons_idx] = q_node.output[0]
                                else:
                                    q_node_prev = tensor_producers.get(q_node.input[0], None)
                                    consumer.input[cons_idx] = (
                                        q_node_prev.output[0] if q_node_prev else q_node.input[0]
                                    )
                                break

                # Track DequantizeLinear node indices for cleanup
                dq_indices.append(node_idx)

            except Exception as e:
                raise RuntimeError(f"Failed to convert node {node.name}: {e!s}")

    # Remove Q nodes in the output of custom ops
    for node_idx, node in q_nodes:
        for out_name in node.output:
            logger.debug(f"Processing QDQ node for output {out_name}")

            try:
                # Update the Q node output name, each Q should only have one DQ consumer
                dq_node = tensor_consumers[out_name]
                assert len(dq_node) == 1, f"Expected single consumer for {node.name}"
                assert dq_node[0].op_type == "DequantizeLinear", (
                    f"Expected DequantizeLinear producer for {node.name}"
                )

                # Only remove Qs from the output of custom ops
                if (
                    node.input[0] in initializers
                    or get_tensor_from_name(graph, node.input[0]) in graph.input
                ):
                    continue
                producer = tensor_producers[node.input[0]]
                if producer.op_type not in quantizable_custom_ops:
                    continue

                # Rewire graph to connect the output of custom op to the input of DQ (skip Q)
                # If the output tensor is meant to be quantized, delete Q. Otherwise, delete both Q/DQ.
                if quantizable_custom_ops[producer.op_type]["out"]:
                    dq_node[0].input[0] = producer.output[0]
                else:
                    dq_node_next = tensor_consumers.get(dq_node[0].output[0], None)
                    if dq_node_next:
                        dq_node_next[0].input[0] = producer.output[0]
                    else:
                        dq_node[0].input[0] = producer.output[0]

                # Track QuantizeLinear node indices for cleanup
                q_indices.append(node_idx)

            except Exception as e:
                raise RuntimeError(f"Failed to convert node {node.name}: {e!s}")

    # Remove processed nodes
    for node_idx in sorted(q_indices + dq_indices, reverse=True):
        del graph.node[node_idx]

    logger.info(
        f"Removed {len(q_indices)} Q node{'' if len(q_indices) == 1 else 's'} and"
        f" {len(dq_indices)} DQ node{'' if len(dq_indices) == 1 else 's'}"
    )

    # Cleanup graph to remove any dangling Q/DQ nodes
    graph = gs.import_onnx(onnx_model)
    graph.cleanup()
    onnx_model = export_onnx(graph)

    # TODO: remove manual ir_version change once ORT supports ir_version 11
    onnx_model.ir_version = 10

    return onnx_model


def remove_graph_input_q(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
    """Remove Q nodes from the inputs of a quantized ONNX model.

    This supports generating quantized models with low-precision graph I/O.

    Args:
        onnx_model: ONNX model protobuf to convert

    Returns:
        ONNX model protobuf with only DQ in the inputs whenever possible.

    Raises:
        ValueError: If the model is invalid or removal fails
        RuntimeError: If graph operations fail
    """
    logger.info("Deleting Q nodes in the input of a quantized ONNX model.")
    if not isinstance(onnx_model, onnx.ModelProto):
        raise ValueError("Input must be an ONNX model protobuf")

    graph = onnx_model.graph
    if not graph.node:
        raise ValueError("Model graph is empty")

    initializers, _, tensor_consumers = _get_graph_metadata(graph)
    q_nodes = [
        (idx, node) for idx, node in enumerate(graph.node) if node.op_type == "QuantizeLinear"
    ]
    q_indices = []
    graph_input_names = {inp.name: inp for inp in graph.input}

    # Remove Q nodes in the graph inputs
    for node_idx, node in q_nodes:
        if not any(inp in graph_input_names for inp in node.input):
            continue

        inp = node.input[0]
        for out_name in node.output:
            logger.debug(f"Processing QDQ node for output {out_name}")

            try:
                # Update the Q node output name, each Q should only have one DQ consumer
                dq_node = tensor_consumers[out_name]
                assert len(dq_node) == 1, f"Expected single consumer for {node.name}"
                assert dq_node[0].op_type == "DequantizeLinear", (
                    f"Expected DequantizeLinear producer for {node.name}"
                )

                # Rewire graph to connect the graph input to the output of the Q node
                dq_node[0].input[0] = inp

                # Set the input precision to match the zero-point precision in the DQ node
                inp_tensor = graph_input_names[inp]
                inp_tensor.type.tensor_type.elem_type = initializers[dq_node[0].input[2]].data_type

                # Track QuantizeLinear node indices for cleanup
                q_indices.append(node_idx)

            except Exception as e:
                raise RuntimeError(f"Failed to convert node {node.name}: {e!s}")

    # Remove processed nodes
    for node_idx in sorted(q_indices, reverse=True):
        del graph.node[node_idx]

    logger.info(f"Removed {len(q_indices)} Q node{'' if len(q_indices) == 1 else 's'}")

    # TODO: remove manual ir_version change once ORT supports ir_version 11
    onnx_model.ir_version = 10

    return onnx_model


def replace_zero_scale_with_smallest_nonzero(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
    """Replace zero scale values with smallest nonzero fp16 value in the ONNX model."""
    graph = onnx_model.graph
    fp16_smallest_nonzero = np.float16(6e-08)
    qdq_op_types = {
        "QuantizeLinear",
        "DequantizeLinear",
        "TRT_INT4QuantizeLinear",
        "TRT_INT4DequantizeLinear",
    }
    scale_tensor_names = {
        node.input[1]
        for node in graph.node
        if node.op_type in qdq_op_types and len(node.input) >= 2
    }
    # Scales stored as graph initializers (e.g. INT4_AWQ / TRT_INT4DequantizeLinear exports).
    for init in graph.initializer:
        if init.name in scale_tensor_names:
            tensor = numpy_helper.to_array(init)
            if tensor.dtype.kind == "f":
                new_tensor = np.where(tensor == 0, fp16_smallest_nonzero, tensor).astype(
                    tensor.dtype
                )
                init.CopyFrom(numpy_helper.from_array(new_tensor, init.name))
    # Scales emitted by Constant nodes (legacy QDQ export path).
    for node in graph.node:
        if node.op_type == "Constant" and node.output[0] in scale_tensor_names:
            for attr in node.attribute:
                if attr.name == "value":
                    tensor = numpy_helper.to_array(attr.t)
                    if tensor.dtype.kind == "f":
                        new_tensor = np.where(tensor == 0, fp16_smallest_nonzero, tensor).astype(
                            tensor.dtype
                        )
                        attr.t.CopyFrom(numpy_helper.from_array(new_tensor, attr.t.name))
    return onnx_model


# =============================================================================
# Column-major weight storage transformation for execution providers that need it
# =============================================================================


def _apply_transpose_perm_to_shape(shape, perm):
    """Apply transpose permutation to a shape to get the output shape.

    Args:
        shape: Input shape as a list/tuple
        perm: Permutation indices

    Returns:
        Transposed shape or None if inputs are None
    """
    if shape is None or perm is None:
        return None
    return [shape[i] for i in perm]


def _graph_names(graph: gs.Graph) -> set[str]:
    """Return the tensor and node names used in ``graph`` and in all of its nested subgraphs."""
    names = set(graph.tensors().keys()) | {node.name for node in graph.nodes if node.name}
    for node in graph.nodes:
        for attr in node.attrs.values():
            subgraphs = attr if isinstance(attr, (list, tuple)) else [attr]
            for subgraph in subgraphs:
                if isinstance(subgraph, gs.Graph):
                    names |= _graph_names(subgraph)
    return names


def insert_transpose_nodes_for_column_major(
    graph: gs.Graph, weight_names: Iterable[str] | None = None
):
    """Add a single Transpose node after each DequantizeLinear for column-major weights.

    This implements the simple transformation: A @ B = A @ ((B^T)^T)
    where B^T is stored in the DequantizeLinear node, and we add a Transpose
    node after DQ to recover B before the MatMul.

    Graph transformation:
        Before: DQ(W) -> MatMul/Gemm
        After:  DQ(W^T) -> Transpose -> W -> MatMul/Gemm

    Args:
        graph: ONNX GraphSurgeon graph to modify in-place
        weight_names: Weights that were stored transposed (see ``apply_column_major_transformation``).
            Only their DQ outputs are rewritten; other DQ nodes in the graph are left alone. If
            None, every DQ output feeding a MatMul/Gemm is rewritten.
    """
    nodes_to_add = []
    dq_outputs = None if weight_names is None else {_dq_out_name(w) for w in weight_names}
    # One Transpose per DQ output tensor, shared by every MatMul/Gemm(transB=0) that reads it.
    transposed_outputs: dict[str, gs.Variable] = {}
    # New tensor and node names must not shadow anything already in the graph, including the
    # subgraphs of If/Loop/Scan nodes, which may not redefine a name from an enclosing graph.
    used_names = _graph_names(graph)

    def _unique_name(base: str) -> str:
        name, i = base, 1
        while name in used_names:
            name, i = f"{base}_{i}", i + 1
        used_names.add(name)
        return name

    for node in graph.nodes:
        if node.op in ["MatMul", "Gemm"]:
            # Check if second input (weight) is from DequantizeLinear
            weight_input = node.inputs[1]
            if not isinstance(weight_input, gs.Variable):
                continue

            # Find the producer of the weight input
            producer_nodes = [n for n in graph.nodes if weight_input in n.outputs]
            if not producer_nodes:
                continue

            producer_node = producer_nodes[0]
            if producer_node.op != DEQUANTIZE_NODE_NAME:
                continue
            if dq_outputs is not None and weight_input.name not in dq_outputs:
                continue

            # For Gemm nodes with transB=1, flip to transB=0 since weights are already transposed
            # Original: Gemm expects W and internally computes A @ W^T
            # After column-major: weight is W^T, so set transB=0 to use W^T directly -> A @ W^T
            # This is done for every such consumer, since a weight can feed several Gemm nodes.
            if node.op == "Gemm":
                if hasattr(node, "attrs") and "transB" in node.attrs and node.attrs["transB"] > 0:
                    logger.debug(
                        f"Gemm node {node.name} has transB=1, flipping to transB=0 for column-major"
                    )
                    node.attrs["transB"] = 0
                    continue

            if weight_input.name not in transposed_outputs:
                # Get weight shape and dtype from DQ output
                # DQ outputs W^T (transposed), shape is [N, K] instead of [K, N]
                weight_shape = weight_input.shape if hasattr(weight_input, "shape") else None
                weight_dtype = weight_input.dtype if hasattr(weight_input, "dtype") else None

                # Permutation for 2D weights: [1, 0] to transpose back
                # The stored weight is B^T (transposed), we need to get B back
                # For 2D [N, K] (stored as transposed): perm [1, 0] -> [K, N] (original)
                perm = [1, 0]

                # Compute the transposed shape (original weight shape)
                transposed_weight_shape = _apply_transpose_perm_to_shape(weight_shape, perm)

                # Create output variable for the transpose node
                transpose_out = gs.Variable(
                    _unique_name(f"{weight_input.name}_transposed_back"),
                    dtype=weight_dtype,
                    shape=transposed_weight_shape,
                )

                # Create transpose node: (B^T)^T = B
                transpose_node = gs.Node(
                    op="Transpose",
                    name=_unique_name(f"{weight_input.name}_transpose_back"),
                    inputs=[weight_input],
                    outputs=[transpose_out],
                    attrs={"perm": perm},
                )
                nodes_to_add.append(transpose_node)
                transposed_outputs[weight_input.name] = transpose_out

            # Update MatMul/Gemm to use the transposed weight
            node.inputs[1] = transposed_outputs[weight_input.name]

    # Add all new nodes to graph
    if nodes_to_add:
        graph.nodes.extend(nodes_to_add)
        logger.info(f"Added {len(nodes_to_add)} transpose nodes for column-major optimization")

    # Clean up and reorder graph
    graph.cleanup().toposort()


def apply_column_major_transformation(
    gemm_weights_quantized: dict,
    scales: dict,
    zero_points: dict | None = None,
) -> None:
    """Transpose quantized weights and scales in-place for column-major storage.

    Note: After calling this function and inserting DQ nodes with axis=1,
    you should call insert_transpose_nodes_for_column_major() on the graph.

    Args:
        gemm_weights_quantized: Dictionary mapping weight names to quantized weight arrays
        scales: Dictionary mapping weight names to scale arrays
        zero_points: Optional dictionary mapping weight names to zero-point arrays, which keep
            the same layout as the scales
    """
    logger.info("Applying column-major storage optimization")

    # Transpose weights and scales in-place
    for name in list(gemm_weights_quantized.keys()):
        gemm_weights_quantized[name] = gemm_weights_quantized[name].T

    for name in list(scales.keys()):
        scales[name] = scales[name].T

    if zero_points:
        for name in list(zero_points.keys()):
            zero_points[name] = zero_points[name].T


def cast_initializer_to_dtype(
    node: onnx.NodeProto, dtype: str, initializer_map: dict[str, onnx.TensorProto]
):
    """Casts the initializer to the given dtype."""
    input_id = None
    for id, input_name in enumerate(node.input):
        if input_name in initializer_map:
            input_id = id
    if input_id is None:
        return
    input_name = node.input[input_id]
    input = numpy_helper.to_array(initializer_map[input_name])
    input = input.astype(np_dtype_map[dtype])
    input_onnx = onnx.numpy_helper.from_array(input, input_name)
    input_onnx.data_type = onnx_dtype_map[dtype]
    initializer_map[input_name].CopyFrom(input_onnx)


def get_quantized_tensors(onnx_model: onnx.ModelProto) -> set[str]:
    """Get the names of all quantized tensors from an ONNX model.

    This function identifies all DequantizeLinear nodes in the ONNX model
    and extracts the names of tensors being dequantized (the first input of
    each DequantizeLinear node, excluding scale and zero-point inputs).

    Args:
        onnx_model: ONNX model protobuf to analyze

    Returns:
        Set of tensor names that are inputs to DequantizeLinear nodes
        (i.e., the tensors being dequantized)
    """
    quantized_tensors = set()

    for node in onnx_model.graph.node:
        if node.op_type == "DequantizeLinear":
            # First input is the tensor being dequantized
            # (inputs[1] is scale, inputs[2] is zero-point)
            if node.input and len(node.input) > 0:
                quantized_tensors.add(node.input[0])

    logger.debug(f"Found {len(quantized_tensors)} dequantized tensors in ONNX model")
    return quantized_tensors


_LEGACY_LLM_EXPORT_DEPRECATION_MSG = (
    "{name} in modelopt.onnx.quantization.qdq_utils is deprecated and will be "
    "removed in a future release. Use modelopt.onnx.export "
    "(INT4QuantExporter / NVFP4QuantExporter / MXFP8QuantExporter), or migrate to "
    "TensorRT-Edge-LLM (https://github.com/NVIDIA/TensorRT-Edge-LLM)."
)


def quantize_weights_to_int4(
    onnx_model: onnx.ModelProto,
) -> onnx.ModelProto:
    """Deprecated: convert ONNX model weights to INT4 with graph optimization.

    Preserved as a compatibility shim for TensorRT-Edge-LLM 0.6.1 and earlier.
    New code should use :class:`modelopt.onnx.export.int4_exporter.INT4QuantExporter`.
    """
    warnings.warn(
        _LEGACY_LLM_EXPORT_DEPRECATION_MSG.format(name="quantize_weights_to_int4"),
        DeprecationWarning,
        stacklevel=2,
    )

    graph = onnx_model.graph
    initializer_map = {initializer.name: initializer for initializer in graph.initializer}
    value_info_map = {value_info.name: value_info for value_info in graph.value_info}
    weight_dq_nodes = [node for node in graph.node if node.op_type == "DequantizeLinear"]
    tensor_producer_map = get_tensor_producer_nodes(graph)

    nodes_to_remove = []
    for node in weight_dq_nodes:
        weight_name = node.input[0]
        scale_name = node.input[1]
        logger.debug(f"Processing INT4 conversion for weight {weight_name}")
        weight = numpy_helper.to_array(initializer_map[weight_name])
        if scale_name in initializer_map:
            scale = numpy_helper.to_array(initializer_map[scale_name])
        else:
            scale_constant_node = tensor_producer_map[scale_name]
            for attr in scale_constant_node.attribute:
                if attr.name == "value":
                    tensor = attr.t
                    scale = numpy_helper.to_array(tensor)

        weight = weight / scale
        block_size = weight.shape[-1]

        # Convert DequantizeLinear -> Reshape -> Transpose -> MatMul/Gemm to DequantizeLinear -> Matmul/Gemm
        dq_child_nodes = [n for n in graph.node if node.output[0] in n.input]
        reshape_node = dq_child_nodes[0]
        nodes_to_remove.append(reshape_node.name)
        assert reshape_node.op_type == "Reshape", f"Expected Reshape node for {node.name}"
        reshape_node_output = reshape_node.output[0]

        # Remove constant node from reshape node
        shape_constant_name = next(input for input in reshape_node.input if "Constant" in input)
        nodes_to_remove.append(tensor_producer_map[shape_constant_name].name)

        # Get the shape of the output of the reshape node
        reshape_output_value_info = value_info_map.get(reshape_node_output)
        if reshape_output_value_info is not None:
            weight_shape = [
                dim.dim_value for dim in reshape_output_value_info.type.tensor_type.shape.dim
            ]
        else:
            raise ValueError(f"Unable to determine shape of weight tensor {weight_name}")

        # Reshape weights and scales
        weight = weight.reshape(weight_shape)
        assert weight_shape[-1] % block_size == 0, (
            f"Block size {block_size} is not divisible by {weight_shape[-1]}"
        )
        scale_shape = [*weight_shape[:-1], weight_shape[-1] // block_size]
        scale = scale.reshape(scale_shape)
        reshape_child_nodes = [n for n in graph.node if reshape_node.output[0] in n.input]
        assert len(reshape_child_nodes) == 1, f"Expected exactly one child node for {node.name}"

        # Check if there's an optional Cast node between Reshape and Transpose/MatMul/Gemm
        next_node = reshape_child_nodes[0]
        if next_node.op_type == "Cast":
            # Remove unnecessary Cast node
            cast_node = next_node
            nodes_to_remove.append(cast_node.name)
            cast_child_nodes = [n for n in graph.node if cast_node.output[0] in n.input]
            next_node = cast_child_nodes[0]

        # Transpose weights and scales if present
        if next_node.op_type == "Transpose":
            transpose_node = next_node
            nodes_to_remove.append(transpose_node.name)
            assert transpose_node.op_type == "Transpose", f"Expected Transpose node for {node.name}"
            perm = None
            for attr in transpose_node.attribute:
                if attr.name == "perm":
                    perm = list(attr.ints)
            assert perm is not None, f"Permutation not found for {node.name}"
            weight = weight.transpose(perm)
            scale = scale.transpose(perm)
            transpose_child_nodes = [n for n in graph.node if transpose_node.output[0] in n.input]
            assert len(transpose_child_nodes) == 1, (
                f"Expected exactly one matmul node for {node.name}"
            )
            matmul_node = transpose_child_nodes[0]
        else:
            matmul_node = next_node
        assert matmul_node.op_type in ["MatMul", "Gemm"], (
            f"Expected MatMul or Gemm node for {node.name}"
        )
        matmul_node.input[1] = node.output[0]

        if scale_name not in initializer_map:
            # Remove scale producer if it's a Constant node
            scale_name = node.input[1]
            scale_producer = tensor_producer_map[scale_name]
            if scale_producer.op_type == "Constant":
                graph.node.remove(scale_producer)

            # Create a new scale tensor
            scale_name = scale_name.replace("Constant_output_0", "scale")
            scale_tensor = onnx.numpy_helper.from_array(scale, scale_name)
            graph.initializer.append(scale_tensor)
            node.input[1] = scale_name
        else:
            scale_tensor = onnx.numpy_helper.from_array(scale, scale_name)
            initializer_map[scale_name].CopyFrom(scale_tensor)

        # Convert weights to INT4 precision
        weight_shape = weight.shape
        weights_int4_np = pack_weights_to_int4(weight)
        weights_int4_onnx = onnx.numpy_helper.from_array(weights_int4_np, weight_name)
        weights_int4_onnx.data_type = onnx.TensorProto.INT4
        weights_int4_onnx.dims[0] = weight_shape[0]
        initializer_map[weight_name].CopyFrom(weights_int4_onnx)
        logger.debug(f"Converted {weight_name} to INT4 precision")

    def is_pre_quant_scale_node(node: onnx.NodeProto) -> bool:
        has_pqs_input = any(input for input in node.input if "_pre_quant_scale" in input)
        return node.op_type == "Mul" and has_pqs_input

    # Remove unnecessary Cast after Pre-quant scale
    for node in graph.node:
        if is_pre_quant_scale_node(node):
            pqs_child_nodes = [n for n in graph.node if node.output[0] in n.input]
            assert len(pqs_child_nodes) == 1, f"Expected exactly one child node for {node.name}"
            cast_node = pqs_child_nodes[0]
            assert cast_node.op_type == "Cast", f"Expected Cast node for {node.name}"
            node.output.clear()
            node.output.extend(cast_node.output)
            nodes_to_remove.append(cast_node.name)

    # Remove transpose and reshape nodes
    new_nodes = [node for node in graph.node if node.name not in nodes_to_remove]
    del graph.node[:]
    graph.node.extend(new_nodes)

    # Cast bias to float16
    for node in graph.node:
        if node.op_type == "Add" and "proj/Add" in node.name:
            cast_initializer_to_dtype(node, "Half", initializer_map)

    # Cast pre quant scales of o_proj and down_proj to float16
    for node in graph.node:
        if node.op_type == "Mul" and (
            any(
                x in node.name
                for x in ("o_proj/input_quantizer/Mul", "down_proj/input_quantizer/Mul")
            )
        ):
            cast_initializer_to_dtype(node, "Half", initializer_map)

    return onnx_model


def quantize_weights_to_mxfp8(
    onnx_model: onnx.ModelProto,
) -> onnx.ModelProto:
    """Deprecated: convert weights to MXFP8 (FP8 with e8m0 per-block scales).

    Preserved as a compatibility shim for TensorRT-Edge-LLM 0.6.1 and earlier.
    New code should use :class:`modelopt.onnx.export.mxfp8_exporter.MXFP8QuantExporter`.
    """
    warnings.warn(
        _LEGACY_LLM_EXPORT_DEPRECATION_MSG.format(name="quantize_weights_to_mxfp8"),
        DeprecationWarning,
        stacklevel=2,
    )

    logger.info("Converting weights to MXFP8 precision")
    graph = onnx_model.graph
    initializer_map = {initializer.name: initializer for initializer in graph.initializer}
    tensor_producer_map = get_tensor_producer_nodes(graph)
    e8_m0_bias = 127
    weight_dq_nodes = [
        node
        for node in graph.node
        if node.op_type == "TRT_MXFP8DequantizeLinear"
        and any(".weight" in input for input in node.input)
    ]
    gelu_nodes = [node for node in graph.node if node.op_type == "Gelu"]
    logger.debug(f"Found {len(weight_dq_nodes)} weight DQ nodes and {len(gelu_nodes)} GELU nodes")

    for node in weight_dq_nodes:
        # Get weights and node attributes
        weight_name = node.input[0]
        logger.debug(f"Processing MXFP8 conversion for weight {weight_name}")
        weight = numpy_helper.to_array(initializer_map[weight_name])
        if has_attribute(node, "axis"):
            quant_axis = int(get_attribute(node, "axis"))
        else:
            quant_axis = -1
            logger.warning(
                "axis attribute not found for MXFP8DequantizeLinear node. Setting axis to -1"
            )

        if has_attribute(node, "block_size"):
            block_size = int(get_attribute(node, "block_size"))
        else:
            block_size = 32
            logger.warning(
                "block_size attribute not found for MXFP8DequantizeLinear node. Setting block_size to 32"
            )

        # Compute and save scales as uint8
        amax = get_amax(weight, quant_axis, block_size)
        se8m0_fp32 = compute_e8m0(amax, weight.shape, quant_axis, block_size)
        se8m0 = se8m0_fp32.astype(np.uint8)

        # Remove scale producer if it's a Constant node
        scale_name = node.input[1]
        scale_producer = tensor_producer_map[scale_name]
        if scale_producer.op_type == "Constant":
            graph.node.remove(scale_producer)

        # Create a new scale tensor
        scale_name = scale_name.replace("Constant_output_0", "scale")
        scale_tensor = onnx.numpy_helper.from_array(se8m0, scale_name)
        graph.initializer.append(scale_tensor)
        node.input[1] = scale_name

        # Convert weights to FP8
        # Expand block array so that it can be broadcasted with weight
        se8m0_fp32 = np.repeat(se8m0_fp32, block_size, axis=quant_axis)
        scaled_weight = weight / np.exp2(se8m0_fp32 - e8_m0_bias)
        weights_e4m3 = onnx.helper.make_tensor(
            name=weight_name,
            data_type=onnx_dtype_map["Float8"],
            dims=[*scaled_weight.shape],
            vals=_cast_fp8(scaled_weight).tobytes(),
            raw=True,
        )
        initializer_map[weight_name].CopyFrom(weights_e4m3)
        logger.debug(f"Converted {weight_name} to MXFP8")

    # set output type of DQ to FP16
    for node in graph.node:
        if node.op_type == "TRT_MXFP8DequantizeLinear":
            for attr in node.attribute:
                if attr.name == "output_dtype":
                    attr.i = onnx_dtype_map["Half"]

    # Currently only tanh approximation is supported for Gelu
    for node in gelu_nodes:
        for attr in node.attribute:
            if attr.name == "approximate":
                attr.s = b"tanh"
                logger.debug(f"Updated GELU node {node.name} to use tanh approximation")

    return onnx_model


def fp4qdq_to_2dq(onnx_model: onnx.ModelProto, verbose: bool = False) -> onnx.ModelProto:
    """Deprecated: convert FP32/FP16 weights of TRT_FP4QDQ nodes to FP4 + 2 DQ subgraph.

    Preserved as a compatibility shim for TensorRT-Edge-LLM 0.6.1 and earlier.
    New code should use :class:`modelopt.onnx.export.nvfp4_exporter.NVFP4QuantExporter`.
    """
    warnings.warn(
        _LEGACY_LLM_EXPORT_DEPRECATION_MSG.format(name="fp4qdq_to_2dq"),
        DeprecationWarning,
        stacklevel=2,
    )

    # Lazy import to avoid a circular import: nvfp4_exporter imports from this module.
    from modelopt.onnx.export.nvfp4_exporter import (
        _cast_fp4,
        _encode_nvfp4_block_scale,
        _replace_fp4qdq_with_2dq,
    )

    logger.info("Converting model with FP4QDQ nodes to 2DQ only model")
    graph = onnx_model.graph
    initializers = graph.initializer
    initializers_to_delete = []
    tensor_consumers = get_tensor_consumer_nodes(graph)
    initializer_indices = {
        initializer.name: idx for idx, initializer in enumerate(graph.initializer)
    }
    value_info_map = {vi.name: vi for vi in graph.value_info}
    graph_inputs = {inp.name for inp in graph.input}

    def _cast_input_dtypes(node: onnx.NodeProto, precision_dtype: str):
        # Change the input types to match weight precision (precision_dtype)
        if node.op_type == "Transpose":
            maybe_matmul = tensor_consumers[node.output[0]][0]
            assert maybe_matmul.op_type == "MatMul"
            node = maybe_matmul

        # Create Cast nodes for each input of the target node except bias
        for i, input_name in enumerate(node.input[:2]):
            cast_output_name = input_name + "_f16"

            cast_node = onnx.helper.make_node(
                "Cast",
                inputs=[input_name],
                outputs=[cast_output_name],
                to=onnx_dtype_map[precision_dtype],
            )

            graph.node.extend([cast_node])
            node.input[i] = cast_output_name

    def _get_precision_dtype() -> str:
        precision_dtype = "Half"
        for initializer in graph.initializer:
            if initializer.data_type == onnx.TensorProto.BFLOAT16:
                precision_dtype = "BFloat16"
                break
        return precision_dtype

    if verbose:
        logger.info("Post-processing TRT_FP4QDQ nodes for TRT deployment")
    precision_dtype = _get_precision_dtype()
    logger.debug(f"Using precision dtype: {precision_dtype}")
    fp4_qdq_nodes = [node for node in graph.node if node.op_type == "TRT_FP4QDQ"]
    logger.debug(f"Found {len(fp4_qdq_nodes)} FP4QDQ nodes to convert")

    for node in fp4_qdq_nodes:
        idx1 = initializer_indices.get(node.input[0])
        assert idx1 is not None, f"Initializer for weight '{node.input[0]}' not found."
        block_size_attr = next((attr for attr in node.attribute if attr.name == "block_size"), None)
        assert block_size_attr is not None, f"block_size attribute not found for {node.name}"
        block_size = block_size_attr.i
        initializers_to_delete.append(initializers[idx1].name)
        logger.debug(
            f"Processing FP4QDQ node for weight {node.input[0]} with block size {block_size}"
        )

        tensor = initializers[idx1]
        w32 = read_f16_tensor_as_fp32(tensor)
        sw_f32_per_tensor = get_weights_scaling_factor_2(w32)
        sw_f32_per_block = get_weights_scaling_factor(w32, block_size, sw_f32_per_tensor)
        sw_f32_per_block, sw_f8_per_block = _encode_nvfp4_block_scale(sw_f32_per_block)
        w_f32 = quantize(w32, block_size, sw_f32_per_block, sw_f32_per_tensor)

        w_f4 = _cast_fp4(w_f32)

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

        # We need to change the bias etc. type
        next_node = tensor_consumers[node.output[0]][0]
        _cast_input_dtypes(next_node, precision_dtype)

        if verbose:
            logger.debug(f"Replaced {node.name} with 2 DQ nodes")

    new_initializers = [
        init for init in graph.initializer if init.name not in initializers_to_delete
    ]
    graph.ClearField("initializer")
    graph.initializer.extend(new_initializers)
    logger.info(f"Removed {len(initializers_to_delete)} initializers")

    return onnx_model
