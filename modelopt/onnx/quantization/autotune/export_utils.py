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

"""Utilities for Q/DQ model export and insertion in ONNX autotune."""

import dataclasses
import hashlib
from collections.abc import Callable

import numpy as np
import onnx
import onnx_graphsurgeon as gs

from modelopt.onnx.logging_config import logger
from modelopt.onnx.quantization.autotune.common import Config
from modelopt.onnx.quantization.autotune.insertion_points import (
    ResolvedInsertionPoint,
    get_covered_inputs,
    get_quantized_node_indices,
    merge_resolved_insertion_points,
)
from modelopt.onnx.quantization.fp8 import _rescale_int8_scales_to_fp8, int8_to_fp8
from modelopt.onnx.quantization.graph_indexing import get_tensor_consumer_node_indices
from modelopt.onnx.quantization.qdq_graph import (
    group_scale_sharing_tensors,
    remove_scalar_input_qdq,
)
from modelopt.onnx.utils import export_onnx

__all__ = [
    "build_activation_scales",
    "build_scale_group_map",
    "build_tensor_map",
    "create_qdq_nodes",
    "export_qdq_onnx",
    "fix_zero_point_initializers",
    "get_tensor_metadata",
    "get_zero_point_for_quant_type",
    "insert_qdq_at_tensors",
    "resolve_dtype",
]

_DTYPE_MAP = {
    "int8": np.int8,
    "uint8": np.uint8,
    "float16": np.float16,
    "float32": np.float32,
}


def resolve_dtype(
    dtype_str: str, default: np.dtype = np.int8, dtype_map: dict | None = None
) -> np.dtype:
    """Resolve a dtype string (quant or DQ output) to a numpy dtype."""
    if dtype_map is None:
        dtype_map = _DTYPE_MAP
    if dtype_str == "fp8":
        try:
            return np.dtype(np.float8_e4m3fn)
        except (AttributeError, TypeError):
            logger.warning(
                "FP8 dtype not available (requires numpy >= 2.0), "
                "using uint8 as placeholder. Note: This may not produce "
                "correct results without proper FP8 support."
            )
            return np.uint8
    if hasattr(np, "bfloat16") and dtype_str == "bfloat16":
        return np.bfloat16
    if dtype_str in dtype_map:
        return dtype_map[dtype_str]
    logger.warning(f"Unknown dtype '{dtype_str}', using default {default}")
    return default


def get_zero_point_for_quant_type(quant_type: str, quant_dtype: np.dtype) -> int:
    """Return default zero point for quant type and validate it is in-range for the dtype.

    int8 uses 0 (signed); uint8 uses 128 (unsigned midpoint); fp8/other use 0.
    Raises ValueError if the default zero point is not in the valid range for quant_dtype.
    """
    default_zp = 128 if quant_type == "uint8" else 0
    if quant_dtype == np.int8:
        low, high = -128, 127
        if not (low <= default_zp <= high):
            raise ValueError(
                f"Zero point {default_zp} out of range for int8 (must be in [{low}, {high}])"
            )
    elif quant_dtype == np.uint8:
        low, high = 0, 255
        if not (low <= default_zp <= high):
            raise ValueError(
                f"Zero point {default_zp} out of range for uint8 (must be in [{low}, {high}])"
            )
    return default_zp


def build_tensor_map(graph: gs.Graph) -> dict[str, gs.Tensor]:
    """Build mapping from tensor names to tensor objects."""
    tensor_map = {t.name: t for t in graph.inputs if hasattr(t, "name") and t.name}
    for node in graph.nodes:
        for t in node.inputs:
            if hasattr(t, "name") and t.name:
                tensor_map[t.name] = t
        for t in node.outputs:
            if isinstance(t, gs.Constant) and hasattr(t, "name") and t.name:
                tensor_map[t.name] = t
    return tensor_map


def get_tensor_metadata(
    tensor: gs.Tensor, is_constant: bool, default_dtype: np.dtype
) -> tuple[tuple | None, np.dtype]:
    """Extract shape and dtype metadata from a tensor."""
    if is_constant and hasattr(tensor, "values") and tensor.values is not None:
        return tensor.values.shape, tensor.values.dtype
    if hasattr(tensor, "shape"):
        dtype = (
            tensor.dtype if hasattr(tensor, "dtype") and tensor.dtype is not None else default_dtype
        )
        return tensor.shape, dtype
    return None, default_dtype


def fix_zero_point_initializers(model: onnx.ModelProto) -> None:
    """Fix INT8 zero_point initializers to use int32_data instead of raw_data."""
    fixed_count = 0
    for initializer in model.graph.initializer:
        if (
            "_zp_" in initializer.name
            and initializer.data_type == onnx.TensorProto.INT8
            and len(initializer.raw_data) > 0
            and len(initializer.int32_data) == 0
        ):
            np_array = onnx.numpy_helper.to_array(initializer)
            int32_values = np_array.astype(np.int32).flatten().tolist()
            new_tensor = onnx.helper.make_tensor(
                initializer.name,
                onnx.TensorProto.INT8,
                list(initializer.dims),
                int32_values,
            )
            initializer.CopyFrom(new_tensor)
            fixed_count += 1
    if fixed_count > 0:
        logger.debug(f"Fixed {fixed_count} zero_point initializers (int32_data format)")


def create_qdq_nodes(
    tensor_name: str,
    qdq_input: gs.Tensor,
    output_shape: tuple | None,
    output_dtype: np.dtype,
    quant_dtype: np.dtype,
    q_scale: float,
    q_zero_point: int,
) -> tuple[gs.Node, gs.Node]:
    """Create QuantizeLinear and DequantizeLinear node pair."""
    q_name = f"QDQ_Q_{tensor_name}".replace("/", "_").replace(":", "_")
    dq_name = f"QDQ_DQ_{tensor_name}".replace("/", "_").replace(":", "_")
    dtype_map = {"float16": np.float16, "float32": np.float32}
    if hasattr(np, "bfloat16"):
        dtype_map["bfloat16"] = np.bfloat16
    scale_dtype = dtype_map.get(np.dtype(output_dtype).name, np.float32)

    logger.debug(
        f"Creating Q/DQ pair for '{tensor_name}' (scale_dtype={np.dtype(scale_dtype).name})"
    )

    q_scale_values = np.array([q_scale], dtype=scale_dtype)
    q_zp_values = np.array([q_zero_point], dtype=quant_dtype)
    q_inputs = [
        qdq_input,
        gs.Constant(f"q_scale_{tensor_name}", values=q_scale_values),
        gs.Constant(f"q_zp_{tensor_name}", values=q_zp_values),
    ]
    q_node = gs.Node(
        op="QuantizeLinear",
        name=q_name,
        inputs=q_inputs,
        outputs=[gs.Variable(f"{tensor_name}_quantized", dtype=quant_dtype, shape=output_shape)],
    )

    dq_scale_values = np.array([q_scale], dtype=scale_dtype)
    dq_zp_values = np.array([q_zero_point], dtype=quant_dtype)
    dq_inputs = [
        q_node.outputs[0],
        gs.Constant(f"dq_scale_{tensor_name}", values=dq_scale_values),
        gs.Constant(f"dq_zp_{tensor_name}", values=dq_zp_values),
    ]
    dq_node = gs.Node(
        op="DequantizeLinear",
        name=dq_name,
        inputs=dq_inputs,
        outputs=[gs.Variable(f"{tensor_name}_dequantized", dtype=output_dtype, shape=output_shape)],
    )
    return q_node, dq_node


# Activation scales are drawn log-uniformly from this range.
_ACTIVATION_SCALE_RANGE = (1e-4, 1e0)


def _hashed_scale(key: str) -> float:
    """Return a scale for a key, log-uniform over _ACTIVATION_SCALE_RANGE."""
    low, high = _ACTIVATION_SCALE_RANGE
    digest = int(hashlib.md5(key.encode(), usedforsecurity=False).hexdigest()[:8], 16)
    return float(np.exp(np.log(low) + (np.log(high) - np.log(low)) * digest / 0xFFFFFFFF))


def build_scale_group_map(
    graph: gs.Graph,
    quantized_tensors: set[str],
    *,
    quantized_nodes: set[int] | None = None,
    concat_elimination: bool = True,
) -> dict[str, str]:
    """Map each quantized tensor to the representative of its scale group.

    Tensors in one group get one scale, as they do in the quantized model:

    * The inputs and the output of a Concat, as the ``concat_elimination`` pass unifies them
      when it runs. A tensor joins when a node of ``quantized_nodes`` reads it, as in the
      quantizer, so a tensor without Q/DQ of its own can still join the groups of two Concats
      into one.
    * Tensors joined by rearranging ops, including chains of such ops through tensors this
      candidate leaves unquantized, since they hold the same values. A member of a Concat group
      stays out and takes the group's scale instead, except the output of a group formed by one
      Concat, whose range is already the group's.

    The groups come from :func:`~modelopt.onnx.quantization.qdq_graph.group_scale_sharing_tensors`,
    which the quantizer also uses for concat elimination.

    Args:
        graph: Graph the candidate is built from.
        quantized_tensors: Names of the (activation) tensors that receive Q/DQ.
        quantized_nodes: Indices of the nodes the final quantization quantizes, from
            :func:`~modelopt.onnx.quantization.autotune.insertion_points.get_quantized_node_indices`.
            Defaults to the nodes for Q/DQ on every reader of ``quantized_tensors``.
        concat_elimination: Whether the final quantization applies the concat_elimination pass.

    Returns:
        Mapping from every name in ``quantized_tensors`` to its group representative, which
        is the tensor itself when it shares a scale with nothing.
    """
    if quantized_nodes is None:
        points = (ResolvedInsertionPoint(tensor_name=name) for name in quantized_tensors)
        quantized_nodes = get_quantized_node_indices(graph, get_covered_inputs(graph, points))
    # Without the pass no Concat group forms, so no node counts as quantized for it.
    concat_nodes = (
        {id(graph.nodes[idx]) for idx in quantized_nodes} if concat_elimination else set()
    )
    representatives = group_scale_sharing_tensors(
        graph, lambda node: id(node) in concat_nodes, through_rearrange_ops=True
    )
    return {name: representatives.get(name, name) for name in quantized_tensors}


def _final_quantized_nodes(graph: gs.Graph, placement_nodes: set[int], config: Config) -> set[int]:
    """Indices of the nodes the final quantization quantizes for a placement.

    As INT8/FP8 ``quantize()`` select them: ``config.final_nodes_to_quantize`` replace the nodes
    the placement implies, and ``config.final_nodes_to_exclude`` are removed from either.
    """
    if config.final_nodes_to_quantize:
        wanted = set(config.final_nodes_to_quantize)
        placement_nodes = {idx for idx, node in enumerate(graph.nodes) if node.name in wanted}
    excluded = set(config.final_nodes_to_exclude or ())
    return {idx for idx in placement_nodes if graph.nodes[idx].name not in excluded}


def _to_grid(value: float, bfloat16: bool) -> int:
    """Return the 16-bit pattern of the float16 or bfloat16 value nearest to ``value``."""
    if bfloat16:
        bits = int(np.array(value, dtype=np.float32).view(np.uint32))
        return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return int(np.array(value, dtype=np.float16).view(np.uint16))


def _from_grid(bits: int, bfloat16: bool) -> float:
    """Inverse of :func:`_to_grid`."""
    if bfloat16:
        return float(np.array(bits << 16, dtype=np.uint32).view(np.float32))
    return float(np.array(bits, dtype=np.uint16).view(np.float16))


def build_activation_scales(
    quantized_tensors: set[str],
    scale_group_map: dict[str, str],
    *,
    bfloat16: bool = False,
    fp8: bool = False,
) -> dict[str, float]:
    """Give every scale group its own activation scale.

    Two tensors carrying the same scale have nothing to requantize between them and the
    compiler drops the rescale, so a candidate only represents the work a calibrated model
    performs when scales repeat exactly where quantization would unify them. Each group's
    scale is hashed from its representative, so it is reproducible across runs and resumed
    processes.

    Hashes of unrelated groups collide once rounded to 16 bits, so scales are placed on the
    float16 grid (bfloat16 when the candidate runs in it; float32 holds either exactly), and
    one that another group already took moves to the next free grid value, wrapping within
    ``_ACTIVATION_SCALE_RANGE``. For FP8 candidates the check applies to the scale after
    ``int8_to_fp8`` rescales it, which merges some adjacent grid values. Groups share a
    scale by accident only when they outnumber the distinct values in the range (13,683
    for float16 and 1,711 for bfloat16; 12,194 and 1,523 after the FP8 rescale).

    Args:
        quantized_tensors: Names of the (activation) tensors that receive Q/DQ.
        scale_group_map: Tensor name to scale-group representative, from
            :func:`build_scale_group_map`.
        bfloat16: Place the scales on the bfloat16 grid instead of the float16 one.
        fp8: The candidate is converted to FP8 after export, so keep the converted scales
            distinct.

    Returns:
        Mapping from tensor name to the scale its Q/DQ should carry.
    """
    low = _to_grid(_ACTIVATION_SCALE_RANGE[0], bfloat16)
    high = _to_grid(_ACTIVATION_SCALE_RANGE[1], bfloat16)
    grid = np.arange(low, high + 1, dtype=np.uint16)
    if fp8:
        grid_dtype = onnx.helper.tensor_dtype_to_np_dtype(
            onnx.TensorProto.BFLOAT16 if bfloat16 else onnx.TensorProto.FLOAT16
        )
        carried = _rescale_int8_scales_to_fp8(grid.view(grid_dtype), grid_dtype).view(np.uint16)
    else:
        carried = grid
    # final[bits - low]: bits of the scale the candidate carries for grid value ``bits``.
    final: list[int] = carried.tolist()
    capacity = len(set(final))

    roots = sorted({scale_group_map.get(t, t) for t in quantized_tensors})
    if len(roots) > capacity:
        logger.warning(
            f"{len(roots)} activation scale groups exceed the {capacity} distinct scales "
            "available; some unrelated groups will share a scale"
        )

    taken: set[int] = set()
    group_scales: dict[str, float] = {}
    for root in roots:
        bits = _to_grid(_hashed_scale(root), bfloat16)
        for _ in range(len(final)):
            if final[bits - low] not in taken:
                break
            bits = low if bits >= high else bits + 1
        taken.add(final[bits - low])
        group_scales[root] = _from_grid(bits, bfloat16)
    return {t: group_scales[scale_group_map.get(t, t)] for t in quantized_tensors}


def _insertion_target(
    graph: gs.Graph, tensor_map: dict[str, gs.Tensor], insertion_point: ResolvedInsertionPoint
) -> tuple[gs.Tensor, gs.Node | None]:
    """Return the tensor an insertion point quantizes and the node it targets, if node-level.

    Raises:
        IndexError, KeyError, ValueError: If the insertion point does not fit ``graph``.
    """
    tensor_name = insertion_point.tensor_name
    node_index = insertion_point.node_index
    input_index = insertion_point.input_index
    if node_index is None:
        if tensor_name not in tensor_map:
            raise KeyError(f"Tensor {tensor_name!r} not found in tensor map")
        if input_index is not None:
            raise ValueError("Input index must be None when node index is None")
        return tensor_map[tensor_name], None
    if node_index < 0 or node_index >= len(graph.nodes):
        raise IndexError(
            f"Node index out of range: {node_index} (graph has {len(graph.nodes)} nodes)"
        )
    target_node = graph.nodes[node_index]
    if input_index is None:
        raise ValueError("Input index must be set when node index is set")
    if input_index < 0 or input_index >= len(target_node.inputs):
        raise IndexError(
            f"Input index out of range for node {target_node.name}: "
            f"{input_index} (node has {len(target_node.inputs)} inputs)"
        )
    original_tensor = target_node.inputs[input_index]
    if tensor_name != original_tensor.name:
        raise ValueError(
            f"Tensor name mismatch for node {target_node.name} input {input_index}: "
            f"expected {tensor_name!r}, got {original_tensor.name!r}"
        )
    return original_tensor, target_node


def insert_qdq_at_tensors(
    graph: gs.Graph,
    resolved_insertion_points: set[ResolvedInsertionPoint],
    config: Config,
    *,
    tensor_users_map: dict[str, list[int]] | None = None,
    fp8_conversion: bool = False,
) -> None:
    """Insert Q/DQ (Quantize/Dequantize) node pairs at specified locations.

    Modifies the graph in-place. Builds tensor map and tensor-to-users map,
    processes each resolved insertion point, and runs graph cleanup/toposort.

    Args:
        graph: Graph to modify in-place.
        resolved_insertion_points: Set of ResolvedInsertionPoint specifying where to insert Q/DQ.
        config: Config with default_q_scale, default_q_zero_point, default_quant_type, default_dq_dtype.
        tensor_users_map: Optional precomputed tensor name -> list of node indices. If None, computed.
        fp8_conversion: The INT8 Q/DQ inserted here are converted to FP8 afterwards, which
            rescales them; keep the activation scales distinct after that conversion.
    """
    q_scale = config.default_q_scale
    q_zero_point = config.default_q_zero_point
    quant_type = config.default_quant_type
    quant_dtype = resolve_dtype(quant_type, np.int8, _DTYPE_MAP)

    logger.debug(f"Q/DQ parameters: type={quant_type}, scale={q_scale}, zero_point={q_zero_point}")

    resolved_insertion_points = merge_resolved_insertion_points(graph, resolved_insertion_points)

    tensor_map = build_tensor_map(graph)
    if tensor_users_map is None:
        tensor_users_map = get_tensor_consumer_node_indices(graph)
    logger.debug(
        f"Built tensor maps: {len(tensor_map)} tensors, {len(tensor_users_map)} with users"
    )
    # Validate every insertion point before anything below indexes the graph with it.
    targets = [(ip, *_insertion_target(graph, tensor_map, ip)) for ip in resolved_insertion_points]

    activation_scales: dict[str, float] = {}
    if config.use_varied_activation_scales:
        quantized_activations = {
            ip.tensor_name
            for ip in resolved_insertion_points
            if not isinstance(tensor_map.get(ip.tensor_name), gs.Constant)
        }
        # The nodes get_ort_quantization_config would hand the quantizer for this placement,
        # after the selection the final quantization applies to them.
        quantized_nodes = _final_quantized_nodes(
            graph,
            get_quantized_node_indices(
                graph, get_covered_inputs(graph, resolved_insertion_points, tensor_users_map)
            ),
            config,
        )
        scale_group_map = build_scale_group_map(
            graph,
            quantized_activations,
            quantized_nodes=quantized_nodes,
            concat_elimination=config.concat_elimination,
        )
        activation_scales = build_activation_scales(
            quantized_activations,
            scale_group_map,
            bfloat16=config.default_dq_dtype == "bfloat16",
            fp8=fp8_conversion,
        )

    default_dq_dtype = resolve_dtype(config.default_dq_dtype, np.float32, _DTYPE_MAP)

    for insertion_point, original_tensor, target_node in targets:
        tensor_name = insertion_point.tensor_name
        node_index = insertion_point.node_index
        input_index = insertion_point.input_index

        is_constant = isinstance(original_tensor, gs.Constant)
        output_shape, output_dtype = get_tensor_metadata(
            original_tensor, is_constant, default_dtype=default_dq_dtype
        )

        unique_suffix = "qdq"
        if node_index is not None:
            unique_suffix = f"n{node_index}_i{input_index}"
        unique_tensor_name = f"{tensor_name}_{unique_suffix}"

        point_scale = q_scale if is_constant else activation_scales.get(tensor_name, q_scale)

        q_node, dq_node = create_qdq_nodes(
            unique_tensor_name,
            original_tensor,
            output_shape,
            output_dtype,
            quant_dtype,
            point_scale,
            q_zero_point,
        )

        graph.nodes.extend([q_node, dq_node])

        if target_node is not None:
            target_node.inputs[input_index] = dq_node.outputs[0]
            logger.debug(
                f"  Q/DQ inserted: tensor '{tensor_name}' → node #{node_index} "
                f"({target_node.name}) input #{input_index}"
            )
        else:
            users = tensor_users_map[tensor_name]
            for user_index in users:
                user_node = graph.nodes[user_index]
                for i, input_tensor in enumerate(user_node.inputs):
                    if hasattr(input_tensor, "name") and input_tensor.name == tensor_name:
                        user_node.inputs[i] = dq_node.outputs[0]
                        break
            logger.debug(f"  Q/DQ inserted: tensor '{tensor_name}' → {len(users)} users")

    logger.debug("Running graph cleanup and topological sort")
    try:
        graph.cleanup().toposort()
        logger.debug("Graph cleanup completed")
    except (ValueError, RuntimeError) as exc:
        logger.error("Graph cleanup failed: %s", exc)
        raise RuntimeError(f"Graph cleanup failed after Q/DQ insertion: {exc}") from exc


def export_qdq_onnx(
    source: onnx.ModelProto | gs.Graph,
    resolved_insertion_points: set[ResolvedInsertionPoint],
    config: Config,
    *,
    insert_qdq: bool = True,
    needs_fp8_conversion: bool = False,
    model_transform: Callable[[onnx.ModelProto], onnx.ModelProto] | None = None,
) -> onnx.ModelProto:
    """Export ONNX model with optional Q/DQ insertion and optional INT8→FP8 conversion.

    Does not modify the source; works on a copy of the graph.

    Args:
        source: ONNX model or GraphSurgeon graph to export from.
        resolved_insertion_points: Set of insertion points (used when insert_qdq is True).
        config: Config for Q/DQ parameters and dtypes.
        insert_qdq: If True, insert Q/DQ at resolved points before exporting.
        needs_fp8_conversion: If True, build as INT8 then convert to FP8 (e.g. when config.default_quant_type is fp8).
        model_transform: Optional transform applied before INT8-to-FP8 conversion.

    Returns:
        Exported ONNX ModelProto (with Q/DQ and/or FP8 as requested).
    """
    if isinstance(source, onnx.ModelProto):
        graph_copy = gs.import_onnx(source)
    else:
        graph_copy = gs.import_onnx(export_onnx(source))
    graph_copy.toposort()

    if insert_qdq and resolved_insertion_points:
        if needs_fp8_conversion:
            logger.debug("FP8 conversion: creating INT8 model first")
            config_int8 = dataclasses.replace(config, default_quant_type="int8")
            insert_qdq_at_tensors(
                graph_copy, resolved_insertion_points, config_int8, fp8_conversion=True
            )
        else:
            insert_qdq_at_tensors(graph_copy, resolved_insertion_points, config)
        # A per-tensor Q/DQ on a rank-0 constant breaks TensorRT's ONNX parser
        # (convertAxis asserts the axis lies in [0, nbDims] but nbDims == 0), so
        # strip it from any constant operand before export/benchmarking.
        remove_scalar_input_qdq(graph_copy)

    logger.debug("Serializing to ONNX format")
    model = export_onnx(graph_copy)

    if insert_qdq and resolved_insertion_points:
        fix_zero_point_initializers(model)

    if model_transform is not None:
        model = model_transform(model)

    if needs_fp8_conversion:
        logger.debug("Converting INT8 to FP8")
        model = int8_to_fp8(model)

    return model
