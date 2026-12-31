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

"""Utility functions related to onnx."""

import atexit
import contextlib
import copy
import io
import os
import sys
import tempfile
import uuid
from collections import deque
from collections.abc import Collection, Iterator, Mapping
from typing import Any

import numpy as np
import onnx
import onnx_graphsurgeon as gs
from onnx.helper import get_attribute_value
from onnx_graphsurgeon import Constant, Node, Variable
from onnx_graphsurgeon.exporters.onnx_exporter import OnnxExporter
from onnx_graphsurgeon.ir.tensor import SparseValues

from modelopt.onnx.logging_config import logger

# Base minimum opset for quantization (opset 19 is the first to support fp16 scales)
BASE_MIN_OPSET = 19

_GraphPath = tuple[tuple[int, str], ...]


def _graph_paths(graph: gs.Graph) -> Iterator[tuple[_GraphPath, gs.Graph]]:
    """Yield graphs with root-relative (node position, graph attribute name) path steps.

    The root path is empty. Copy/export must preserve node order; no sorting occurs here.
    GraphSurgeon supports single-Graph attributes (If/Loop/Scan), not lists of Graphs.
    """
    yield (), graph
    for node_index, node in enumerate(graph.nodes):
        for name, value in node.attrs.items():
            if isinstance(value, gs.Graph):
                for path, subgraph in _graph_paths(value):
                    yield ((node_index, name), *path), subgraph


# Upstream: https://github.com/NVIDIA/TensorRT/issues/4899
# https://github.com/onnx/onnx/issues/8681
def export_onnx(graph: gs.Graph, **kwargs) -> onnx.ModelProto:
    """Export a GraphSurgeon graph without serializing oversized initializers during copying.

    Remove this guard when minimum supported GraphSurgeon/ONNX versions pass the real
    >2 GiB export regression without it, including nested graphs and external-data saving.
    """
    originals = {path: subgraph.tensors() for path, subgraph in _graph_paths(graph)}
    large = {
        path: {
            name: tensor
            for name, tensor in tensors.items()
            if isinstance(tensor, gs.Constant)
            and not isinstance(tensor._values, SparseValues)
            and tensor._values.nbytes >= onnx.checker.MAXIMUM_PROTOBUF
        }
        for path, tensors in originals.items()
    }
    if not any(large.values()):
        return gs.export_onnx(graph, **kwargs)

    graph = graph.copy()
    for path, subgraph in _graph_paths(graph):
        original_tensors = originals[path]
        for name, tensor in subgraph.tensors().items():
            original = original_tensors[name]
            if hasattr(original, "explicit_dtype"):
                tensor.explicit_dtype = original.explicit_dtype
            if isinstance(original, gs.Variable):
                tensor.type = original.type
            if isinstance(tensor, gs.Constant):
                tensor.data_location = original.data_location
            if name in large[path]:
                tensor.to_variable(dtype=tensor.dtype, shape=tensor.shape)
                tensor.type = "tensor_type"

    model = gs.export_onnx(graph, **kwargs)
    for path, tensors in large.items():
        if not tensors:
            continue
        exported_graph = model.graph
        for node_index, name in path:
            attr = next(a for a in exported_graph.node[node_index].attribute if a.name == name)
            exported_graph = attr.g
        for name, tensor in tensors.items():
            # Captures still need placeholders above: Graph.copy may duplicate constants.
            if any(tensor is originals[path[:depth]].get(name) for depth in range(len(path))):
                continue
            # Repeated-field extend serializes each message; CopyFrom avoids that size limit.
            exported_graph.initializer.add().CopyFrom(OnnxExporter.export_tensor_proto(tensor))
        for value_info in list(exported_graph.value_info):
            if value_info.name in tensors:
                exported_graph.value_info.remove(value_info)
    return model


# ONNX Runtime's fused RMSNorm op, used by onnx-community LLM exports; ONNX doesn't define it.
_SIMPLIFIED_LAYER_NORM_OP = "SimplifiedLayerNormalization"


def _infer_simplified_layer_norm(ctx: Any) -> None:
    """Type Y like scale and shape it like X; type the optional inv_std_var from stash_type."""
    x_type, scale_type = ctx.get_input_type(0), ctx.get_input_type(1)
    if x_type is None or scale_type is None or not scale_type.tensor_type.elem_type:
        return
    y_type = onnx.TypeProto()
    y_type.tensor_type.elem_type = scale_type.tensor_type.elem_type
    if x_type.tensor_type.HasField("shape"):
        y_type.tensor_type.shape.CopyFrom(x_type.tensor_type.shape)
    ctx.set_output_type(0, y_type)
    if ctx.get_num_outputs() > 1 and ctx.has_output(1):
        stash_type = ctx.get_attribute("stash_type")
        inv_std_type = onnx.TypeProto()
        inv_std_type.tensor_type.elem_type = stash_type.i if stash_type else onnx.TensorProto.FLOAT
        ctx.set_output_type(1, inv_std_type)


def _simplified_layer_norm_schema() -> onnx.defs.OpSchema:
    """ONNX Runtime's SimplifiedLayerNormalization interface, version 1."""
    op_schema = onnx.defs.OpSchema
    float_types = ["tensor(float16)", "tensor(float)", "tensor(double)", "tensor(bfloat16)"]
    schema = op_schema(
        _SIMPLIFIED_LAYER_NORM_OP,
        "",
        1,
        inputs=[op_schema.FormalParameter("X", "T"), op_schema.FormalParameter("scale", "V")],
        outputs=[
            op_schema.FormalParameter("Y", "V"),
            op_schema.FormalParameter(
                "inv_std_var", "U", param_option=op_schema.FormalParameterOption.Optional
            ),
        ],
        type_constraints=[
            ("T", float_types, ""),
            ("U", ["tensor(float)", "tensor(double)"], ""),
            ("V", float_types, ""),
        ],
        # Known gap: ONNX Runtime allows unknown attributes on this op, but OpSchema can't express
        # that, so onnx.checker rejects them.
        attributes=[
            op_schema.Attribute("axis", onnx.helper.make_attribute("axis", -1)),
            op_schema.Attribute("epsilon", onnx.helper.make_attribute("epsilon", 1e-5)),
            op_schema.Attribute("stash_type", onnx.helper.make_attribute("stash_type", 1)),
        ],
    )
    schema.set_type_and_shape_inference_function(_infer_simplified_layer_norm)
    return schema


def _deregister_simplified_layer_norm_schema() -> None:
    with contextlib.suppress(onnx.defs.SchemaError):
        onnx.defs.deregister_schema(_SIMPLIFIED_LAYER_NORM_OP, 1, "")


def register_simplified_layer_norm_schema() -> None:
    """Register ONNX Runtime's SimplifiedLayerNormalization with ONNX once per process."""
    if onnx.defs.has(_SIMPLIFIED_LAYER_NORM_OP, ""):
        return
    try:
        onnx.defs.register_schema(_simplified_layer_norm_schema())
    except onnx.defs.SchemaError:
        if not onnx.defs.has(_SIMPLIFIED_LAYER_NORM_OP, ""):
            raise
        return  # another thread registered it first
    # ONNX 1.21 crashes at exit if a Python inference function is still registered.
    atexit.register(_deregister_simplified_layer_norm_schema)


def get_input_names_from_bytes(model_bytes: bytes, external_inputs_only: bool = True) -> list[str]:
    """This function returns the inputs names of the given onnx model in bytes.

    Args:
        model_bytes: Onnx model in bytes.

    Returns:
        List of input names of the model.
    """
    logger.debug("Getting input names from model bytes")
    model = onnx.load_from_string(model_bytes)
    return get_input_names(model, external_inputs_only)


def get_all_input_names(model: onnx.ModelProto) -> list[str]:
    """This function returns the inputs names of the given onnx model."""
    return [graph_input.name for graph_input in model.graph.input]


def _get_initializer_names(model: onnx.ModelProto) -> list[str]:
    return [initializer.name for initializer in model.graph.initializer]


def get_input_names(model: onnx.ModelProto, external_inputs_only: bool = True) -> list[str]:
    """This function returns the external inputs names of the given onnx model.

    Note: external_input_names = input_names - initializer_names

    Args:
        model: Loaded in-memory onnx ModelProto.

    Returns:
        List of external input names of the model.
    """
    input_names = get_all_input_names(model)
    if not external_inputs_only:
        return input_names

    initializer_names = _get_initializer_names(model)
    external_input_names = list(np.setdiff1d(input_names, initializer_names))
    return external_input_names


def get_output_names_from_bytes(model_bytes: bytes) -> list[str]:
    """This function returns the output names of the given onnx model in bytes.

    Args:
        model_bytes: Onnx model in bytes.

    Returns:
        List of output names of the model.
    """
    model = onnx.load_from_string(model_bytes)
    return get_output_names(model)


def get_output_names(model: onnx.ModelProto) -> list[str]:
    """This function returns the output names of the given onnx model.

    Args:
        model: Loaded in-memory onnx ModelProto.

    Returns:
        List of output names of the model.
    """
    return [output.name for output in model.graph.output]


def get_node_names_from_bytes(model_bytes: bytes) -> list[str]:
    """This function returns all node names from the given onnx model in bytes.

    Args:
        model: onnx model in bytes.

    Returns:
        List of node names of the model.
    """
    model = onnx.load_from_string(model_bytes)
    return get_node_names(model)


def get_node_names(model: onnx.ModelProto) -> list[str]:
    """This function returns all node names from the given onnx model.

    Args:
        model: Loaded in-memory onnx ModelProto.

    Returns:
        List of node names of the model.
    """
    return [node.name for node in model.graph.node]


def _get_tensor_shape(tensor: onnx.ValueInfoProto) -> list[int]:
    """This function returns the shape of the input onnx tensor.

    Onnx tensors are of type ValueInfoProto and their dimensions are stored in a
    RepeatedCompositeContainer. Each of these dimensions is of type onnx.Dimension.
    In a loop we access each of the Dimension object and create a shape list to return.
    Dynamic dimensions are replaced with 1. A dim_param, an unset dimension, and a
    dim_value of -1 are dynamic. An unset dimension keeps its place so the rank
    does not shrink.

    Args:
        tensor: Onnx tensor object for which the shape needs to be computed.

    Returns:
        Shape of the input tensor.
    """
    if not hasattr(tensor.type, "tensor_type"):
        raise NotImplementedError("Only tensor type inputs are supported.")

    dimensions = tensor.type.tensor_type.shape.dim
    shape = []
    for dim in dimensions:
        if dim.HasField("dim_param") or not dim.HasField("dim_value") or dim.dim_value == -1:
            shape.append(1)
        else:
            shape.append(dim.dim_value)

    return shape


def get_dynamic_graph_inputs(onnx_model: onnx.ModelProto):
    """This function returns the dynamic inputs of an ONNX model.

    Args:
        onnx_model: ONNX model to obtain dynamic inputs from.

    Returns:
        List of dynamic inputs.
    """
    graph = gs.import_onnx(onnx_model)
    return [inp for inp in graph.inputs if any(isinstance(s, str) or s <= 0 for s in inp.shape)]


def _get_all_shapes(container: Any) -> dict[str, list[int]]:
    """This method returns the shape of tensors within a RepeatedCompositeContainer.

    Args:
        container: Model graph input/output container.

    Returns:
        Dictionary of tensor names and shape of the tensors within the container.
    """
    results = {}
    for tensor in container:
        results[tensor.name] = _get_tensor_shape(tensor)
    return results


def _get_selected_shapes(container: Any, inputs_to_include: list[str]) -> dict[str, list[int]]:
    """This method returns the shape tensors within a RepeatedCompositeContainer.

    It only computes the shape of the tensors with name containing in `inputs_to_include` list.

    Args:
        container: Model graph input/output container.

    Returns:
        Dictionary of tensor names in inputs_to_include and their shapes.
    """
    results = {}
    for tensor in container:
        if tensor.name in inputs_to_include:
            results[tensor.name] = _get_tensor_shape(tensor)
    return results


def get_input_shapes_from_bytes(model_bytes: bytes) -> dict[str, list[int]]:
    """This function returns the input shapes of the given onnx model in bytes.

    Args:
        model_bytes: Onnx model in bytes.

    Returns:
        Dictionary of inputs names and shapes.
    """
    model = onnx.load_from_string(model_bytes)
    return get_input_shapes(model)


def get_input_shapes(
    model: onnx.ModelProto, external_inputs_only: bool = True
) -> dict[str, list[int]]:
    """This function returns the inputs shapes for the given onnx model."""
    logger.debug("Getting input shapes from model")
    if external_inputs_only:
        return _get_selected_shapes(model.graph.input, get_input_names(model))
    return _get_all_shapes(model.graph.input)


def get_output_shapes(model: onnx.ModelProto) -> dict[str, list[int]]:
    """This function returns the output shapes for the given onnx model."""
    return _get_all_shapes(model.graph.output)


def parse_shapes_spec(shapes_spec: str) -> dict[str, list[int]]:
    """Parse shapes spec and returns them in a dictionary.

    Example shapes spec: input0:1x3x256x256,input1:1x3x128x128
    """
    shapes = shapes_spec.split(",")
    shape_dict = {}

    for shape_def in shapes:
        tensor_name, shape_str = shape_def.rsplit(":", 1)
        shape_list = list(map(int, shape_str.split("x")))
        shape_dict[tensor_name.strip()] = shape_list

    return shape_dict


def _get_tensor_type(tensor: onnx.ValueInfoProto) -> int:
    if not hasattr(tensor.type, "tensor_type"):
        raise NotImplementedError("Only tensor type inputs are supported.")
    type_ = tensor.type.tensor_type.elem_type
    return type_


def _get_container_types(container, inputs_to_include: list[str] | None = None) -> dict[str, int]:
    results = {}
    for tensor in container:
        if inputs_to_include is not None and tensor.name not in inputs_to_include:
            continue
        t_type = _get_tensor_type(tensor)
        results[tensor.name] = t_type
    return results


def _get_input_types(model: onnx.ModelProto, external_inputs_only: bool = True) -> dict[str, int]:
    inputs_to_include = get_input_names(model, external_inputs_only)
    return _get_container_types(model.graph.input, inputs_to_include)


def _get_output_types(model: onnx.ModelProto) -> dict[str, int]:
    results = _get_container_types(model.graph.output)
    return results


def _convert_types_to_np(types: dict[str, int] | list[int] | int) -> Any:
    if isinstance(types, dict):
        types_np = {}
        for name in types:
            types_np[name] = onnx.helper.tensor_dtype_to_np_dtype(types[name])
        return types_np
    elif isinstance(types, list):
        return [onnx.helper.tensor_dtype_to_np_dtype(type_) for type_ in types]
    else:
        return onnx.helper.tensor_dtype_to_np_dtype(types)


def get_tensor_by_name(
    onnx_model: onnx.ModelProto, tensor_name: str
) -> onnx.ValueInfoProto | onnx.TensorProto | None:
    """This function returns a tensor from its name.

    This function searches for a tensor in the model's:
    1. Value info (shape/type info, no data)
    2. Initializers (TensorProto, contains actual data)
    3. Inputs and outputs

    Args:
        onnx_model: ONNX model.
        tensor_name: tensor name.

    Returns:
        tensor
    """
    tensor_val = next(
        (tens for tens in onnx_model.graph.value_info if tens.name == tensor_name), None
    )
    tensor_init = next(
        (tens for tens in onnx_model.graph.initializer if tens.name == tensor_name), None
    )
    tensor_inp = next((tens for tens in onnx_model.graph.input if tens.name == tensor_name), None)
    tensor_out = next((tens for tens in onnx_model.graph.output if tens.name == tensor_name), None)
    return tensor_val or tensor_init or tensor_inp or tensor_out


def gen_random_inputs(
    model: onnx.ModelProto, shapes_spec: str | None = None
) -> dict[str, np.ndarray]:
    """This function generates random inputs for an onnx model.

    Args:
        model: Loaded in-memory onnx ModelProto.
        shapes_spec: A string representing the shape of each input tensors. The format is
        "<tensor1>:<d1>x<d2>,<tensor2>:<d1>,...". If the shape is not provided for an input tensor, the shape is
        inferred from the onnx model directly, with all the unknown dims filled with 1.

    Returns:
        Dictionary of numpy tensors.
    """
    logger.info("Generating random inputs for model")
    input_dict = {}
    types = _get_input_types(model)
    types_np = _convert_types_to_np(types)
    input_shapes = {} if shapes_spec is None else parse_shapes_spec(shapes_spec)
    logger.debug(f"Using input shapes: {input_shapes}")

    for graph_input in model.graph.input:
        # Generate tensors for external inputs only
        if graph_input.name not in types_np:
            continue

        shape_arr = (
            input_shapes[graph_input.name]
            if graph_input.name in input_shapes
            else _get_tensor_shape(graph_input)
        )

        target_np_type = types_np[graph_input.name]
        if np.issubdtype(target_np_type, np.integer):
            # For integer types, generate random integers in a representative range
            # Example: if it's int32, maybe -1000 to 1000, or 0 to 1000 if non-negative.
            # This needs to be context-aware or have a sensible default.
            # For token IDs (e.g. input_ids), a typical vocab size might be ~50000
            if "ids" in graph_input.name:  # Heuristic for tokenizers
                min_val, max_val = 0, 50000
            elif "mask" in graph_input.name:  # Heuristic for attention masks (0 or 1)
                min_val, max_val = 0, 2  # np.random.randint excludes high, so use 2 for 0,1
            else:  # General integer case, small range
                min_val, max_val = 0, 100
            input_dict[graph_input.name] = np.random.randint(
                min_val, max_val, size=shape_arr
            ).astype(target_np_type)
        elif np.issubdtype(target_np_type, np.floating):
            # For float types, np.random.uniform() is fine, but ensure a decent range
            # if default (0,1) is not good enough. E.g., np.random.uniform(-1.0, 1.0, size=shape_arr)
            input_dict[graph_input.name] = np.random.uniform(
                low=0.0, high=1.0, size=shape_arr
            ).astype(target_np_type)
        else:  # Fallback for other types (e.g. bool)
            input_dict[graph_input.name] = np.random.uniform(size=shape_arr).astype(target_np_type)

    return input_dict


def remove_weights_data(onnx_bytes: bytes) -> bytes:
    """Removes raw weight data from the onnx model."""
    logger.info("Removing weights data from ONNX model")
    model = onnx.load_from_string(onnx_bytes)
    inits = model.graph.initializer
    weights_removed = 0

    for idx, init in enumerate(inits):
        # Only remove arrays with dimension larger than 1
        if len(init.dims) > 1:
            dtype = onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
            if dtype in ["float16", "float32", "float64"]:
                # Setting up some metadata to randomize the weights later
                np_tensor = np.frombuffer(init.raw_data, dtype=dtype)
                meta = model.metadata_props.add()
                meta.key = init.name + "_avg"
                meta.value = str(np.average(np_tensor))

                meta = model.metadata_props.add()
                meta.key = init.name + "_var"
                meta.value = str(np.var(np_tensor))

                # Note that, onnx.checker will fail due to data cleaning
                # We should not check the model till weights are reassigned
                model.graph.initializer[idx].raw_data = b""
                weights_removed += 1

    logger.debug(f"Removed weights data from {weights_removed} tensors")
    buffer = io.BytesIO()
    onnx.save_model(model, buffer)
    buffer.seek(0, 0)

    return buffer.read()


def randomize_weights(onnx_path: str) -> None:
    """Assigns random values to the onnx model weights."""
    with open(onnx_path, "rb") as f:
        onnx_bytes = f.read()
        onnx_bytes = randomize_weights_onnx_bytes(onnx_bytes)

    with open(onnx_path, "wb") as f:
        # Write the modified onnx model to the same path
        f.write(onnx_bytes)


def randomize_weights_onnx_bytes(onnx_bytes: bytes, seed: int = 0) -> bytes:
    """Assigns random values to the onnx model weights."""
    model = onnx.load_from_string(onnx_bytes)
    inits = model.graph.initializer
    np.random.seed(seed)
    weight_metadata = {item.key: item.value for item in model.metadata_props}

    for idx, init in enumerate(inits):
        # Randomize only the arrays with dimension larger than 1
        if len(init.dims) > 1:
            dtype = onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
            if dtype in ["float16", "float32", "float64"]:
                avg = weight_metadata.get(init.name + "_avg")
                var = weight_metadata.get(init.name + "_var")
                if avg and var:
                    numpy_array = np.random.normal(float(avg), float(var), size=init.dims).astype(
                        dtype
                    )
                    tensor = onnx.numpy_helper.from_array(numpy_array, init.name)
                    model.graph.initializer[idx].CopyFrom(tensor)

    buffer = io.BytesIO()
    onnx.save_model(model, buffer)
    buffer.seek(0, 0)

    return buffer.read()


def validate_onnx(onnx_bytes: bytes) -> bool:
    """Returns True if the onnx_bytes is valid, else False."""
    logger.info("Validating ONNX model")
    if not onnx_bytes:
        logger.error("Empty ONNX bytes provided")
        return False

    try:
        onnx_model = onnx.load_from_string(onnx_bytes)
        return onnx_model is not None
    except Exception:
        return False


def validate_batch_size(onnx_bytes: bytes, batch_size: int) -> bool:
    """Returns True if all the model inputs has batch dimension equal to batch_size."""
    input_shapes = list(get_input_shapes_from_bytes(onnx_bytes).values())
    return all(shape[0] == batch_size for shape in input_shapes)


def get_batch_size(model: onnx.ModelProto) -> int:
    """Returns the batch size of the given onnx model.

    Assertion will fail if batch size is not same over all the inputs.
    """
    input_shapes = list(get_input_shapes(model).values())
    batch_size = input_shapes[0][0]
    for shape in input_shapes:
        if batch_size != shape[0]:
            # The model does not have the batch dimension
            return 1

    return batch_size


def get_batch_size_from_bytes(onnx_bytes: bytes) -> int:
    """Returns the batch size of the given onnx model.

    Assertion will fail if batch size is not same over all the inputs.
    """
    model = onnx.load_from_string(onnx_bytes)
    return get_batch_size(model)


def save_onnx_bytes_to_dir(onnx_bytes: bytes, onnx_dir: str, onnx_name: str) -> None:
    """Saves the onnx bytes to a directory with specified file name."""
    os.makedirs(onnx_dir, exist_ok=True)
    file_path = os.path.join(onnx_dir, onnx_name + ".onnx")

    try:
        with open(file_path, "wb") as f:
            f.write(onnx_bytes)
        logger.info(f"Onnx model saved as {file_path}")
    except Exception as e:
        logger.error(f"Onnx model exporting as {file_path} failed, error {e!s}")


def name_onnx_nodes(graph: onnx.GraphProto) -> bool:
    """Assigns name to the onnx nodes if not present and return the modified status."""
    is_modified = False
    node_names = {node.name for node in graph.node}
    start_id = len(node_names)
    for node in graph.node:
        if not node.name:
            new_name = f"{node.op_type}_{start_id}"
            while new_name in node_names:
                start_id += 1
                new_name = f"{node.op_type}_{start_id}"

            node.name = new_name
            node_names.add(new_name)
            is_modified = True

    return is_modified


def duplicate_shared_constants(onnx_model: onnx.ModelProto) -> tuple[onnx.ModelProto, bool]:
    """Duplicate constant tensors if they are shared."""
    graph = onnx_model.graph
    initializers = {initializer.name: initializer for initializer in graph.initializer}
    # Initializers exposed as inputs are runtime-overridable, not constants.
    graph_inputs = {value.name for value in graph.input}
    use_counts = dict.fromkeys(initializers.keys() - graph_inputs, 0)
    for node in graph.node:
        for input_name in node.input:
            if input_name in use_counts:
                use_counts[input_name] += 1
    for output in graph.output:
        if output.name in use_counts:
            use_counts[output.name] += 1

    shared_names = {name for name, count in use_counts.items() if count > 1}
    if not shared_names:
        return onnx_model, False

    used_names = set(initializers)
    used_names.update(
        sparse_initializer.values.name for sparse_initializer in graph.sparse_initializer
    )
    for value_info in list(graph.input) + list(graph.output) + list(graph.value_info):
        used_names.add(value_info.name)
    for node in graph.node:
        used_names.update(name for name in node.input if name)
        used_names.update(name for name in node.output if name)

    def _get_nested_graphs(node: onnx.NodeProto):
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.GRAPH:
                yield attribute.g
            elif attribute.type == onnx.AttributeProto.GRAPHS:
                yield from attribute.graphs

    def _find_captured_names(nested_graph: onnx.GraphProto, outer_names: set[str]) -> set[str]:
        local_names = {value_info.name for value_info in nested_graph.input}
        local_names.update(initializer.name for initializer in nested_graph.initializer)
        local_names.update(
            sparse_initializer.values.name for sparse_initializer in nested_graph.sparse_initializer
        )
        for nested_node in nested_graph.node:
            local_names.update(name for name in nested_node.output if name)

        visible_outer_names = outer_names - local_names
        captured_names = {
            output.name for output in nested_graph.output if output.name in visible_outer_names
        }
        for nested_node in nested_graph.node:
            captured_names.update(
                input_name for input_name in nested_node.input if input_name in visible_outer_names
            )
            for child_graph in _get_nested_graphs(nested_node):
                captured_names.update(_find_captured_names(child_graph, visible_outer_names))
        return captured_names

    captured_names = set()
    for node in graph.node:
        for nested_graph in _get_nested_graphs(node):
            captured_names.update(_find_captured_names(nested_graph, shared_names))

    next_suffix: dict[str, int] = {}

    def _get_unique_name(old_name: str) -> str:
        suffix = next_suffix.get(old_name, 1)
        new_name = f"{old_name}_{suffix}"
        while new_name in used_names:
            suffix += 1
            new_name = f"{old_name}_{suffix}"
        next_suffix[old_name] = suffix + 1
        used_names.add(new_name)
        return new_name

    for node in graph.node:
        for input_index, input_name in enumerate(node.input):
            if input_name not in shared_names:
                continue

            duplicated_initializer = graph.initializer.add()
            duplicated_initializer.CopyFrom(initializers[input_name])
            duplicated_initializer.name = _get_unique_name(input_name)
            node.input[input_index] = duplicated_initializer.name

    retained_names = captured_names | {
        output.name for output in graph.output if output.name in shared_names
    }
    removed_initializer_names = shared_names - retained_names
    for initializer in initializers.values():
        if initializer.name in removed_initializer_names:
            graph.initializer.remove(initializer)
    for graph_input in list(graph.input):
        if graph_input.name in removed_initializer_names:
            graph.input.remove(graph_input)

    return onnx_model, True


def is_model_too_large_for_protobuf(model: onnx.ModelProto) -> bool:
    """Return whether a model cannot safely use an in-memory protobuf API."""
    try:
        model_size = model.ByteSize()
    except Exception as e:
        logger.warning(
            "Failed to compute model size with ByteSize (%s). Using external data path.", e
        )
        return True

    max_model_size = onnx.checker.MAXIMUM_PROTOBUF - sys.getsizeof(b"")
    return model_size <= 0 or model_size > max_model_size


def check_model(model: onnx.ModelProto) -> None:
    """Checks if the given model is valid."""
    if is_model_too_large_for_protobuf(model):
        with tempfile.TemporaryDirectory() as temp_dir:
            # ONNX also looks in CWD, so we need to use a unique id
            unique_id = str(uuid.uuid4())[:8]
            onnx_tmp_path = os.path.join(temp_dir, f"model_{unique_id}.onnx")
            save_onnx(model, onnx_tmp_path, save_as_external_data=True)
            onnx.checker.check_model(onnx_tmp_path)
    else:
        onnx.checker.check_model(model)


def find_lowest_common_ancestor(node1: Node, node2: Node) -> tuple[str | None, int, int]:
    """Function to find the lowest common ancestor of two nodes.

    Args:
        node1: First node name.
        node2: Second node name.

    Returns:
        LCA node.
        Distance from first node.
        Distance from second node.
    """

    def _find_ancestors(node: Node):
        ancestors = {node.name: 0}
        stack = [(node, 0)]
        while stack:
            cur_node, distance = stack.pop()
            for parent_node in get_parent_nodes(cur_node):
                if parent_node.name not in ancestors:
                    ancestors[parent_node.name] = distance + 1
                    stack.append((parent_node, distance + 1))

        return ancestors

    ancestors1 = _find_ancestors(node1)
    ancestors2 = _find_ancestors(node2)

    # Find the lowest common ancestor
    common_ancestors = set(ancestors1.keys()).intersection(ancestors2.keys())
    if common_ancestors:
        lowest_common_ancestor = common_ancestors.pop()
        distance = ancestors1[lowest_common_ancestor]
        for t in common_ancestors:
            if ancestors1[t] < distance:
                distance = ancestors1[t]
                lowest_common_ancestor = t
        distance1 = ancestors1[lowest_common_ancestor]
        distance2 = ancestors2[lowest_common_ancestor]
        return lowest_common_ancestor, distance1, distance2
    else:
        return None, -1, -1  # No common ancestor found


def get_parent_nodes(node: Node) -> list[Node]:
    """Returns list of input producer nodes for the given node."""
    # If the tensor is not a constant or graph input and has a producer,
    # the producer is a parent of node `node`
    parents = [tensor.inputs[0] for tensor in node.inputs if len(tensor.inputs) == 1]

    return parents


def get_child_nodes(node: Node) -> list[Node]:
    """Returns list of output consumer nodes for the given node."""
    children = [consumer for tensor in node.outputs for consumer in tensor.outputs]
    return children


def get_variable_inputs(node: Node) -> list[Variable]:
    """Returns the variable inputs of the given Node."""
    var_inputs = [
        tensor
        for tensor in node.inputs
        if isinstance(tensor, Variable)
        and (not tensor.inputs or (tensor.inputs and tensor.inputs[0].op != "Constant"))
    ]
    return var_inputs


def save_onnx(model: onnx.ModelProto, onnx_path: str, save_as_external_data: bool = False):
    """Save an ONNX model to given path. If a model is larger than 2GB, will save with external data."""
    size_threshold = 2 * (1024**3)  # 2GB
    if not save_as_external_data:
        try:
            model_proto = model.SerializeToString()
        except Exception as e:
            logger.warning("Failed to serialize model. Saving tensors as external data. (%s)", e)
            save_as_external_data = True
        else:
            model_size = len(model_proto)
            save_as_external_data = model_size > size_threshold
            logger.debug(
                f"Model size: {model_size} bytes, using external data: {save_as_external_data}"
            )

    # Set ir_version to 10, remove it once ORT supports ir_version 11
    model.ir_version = 10
    if save_as_external_data:
        external_data_name = os.path.basename(onnx_path) + "_data"
        external_data_path = os.path.join(os.path.dirname(onnx_path), external_data_name)
        # Unloaded weights still need their existing offsets; new weights can append safely.
        sidecar_is_referenced = any(
            onnx.external_data_helper.uses_external_data(tensor)
            and not tensor.HasField("raw_data")
            and os.path.realpath(
                os.path.join(
                    os.path.dirname(onnx_path),
                    onnx.external_data_helper.ExternalDataInfo(tensor).location,
                )
            )
            == os.path.realpath(external_data_path)
            for tensor in onnx.external_data_helper._get_all_tensors(model)
        )
        if os.path.exists(external_data_path) and not sidecar_is_referenced:
            logger.warning(f"Removing existing external data file: {external_data_path}")
            os.remove(external_data_path)

        # Copy so the onnx.ModelProto object will not be modified
        model_copy = copy.deepcopy(model)
        # ONNX's converter checks location in cwd, even when the model is saved elsewhere.
        for tensor in onnx.external_data_helper._get_initializer_tensors(model_copy):
            if tensor.HasField("raw_data") and len(tensor.raw_data) >= 1024:
                onnx.external_data_helper.set_external_data(tensor, external_data_name)
        onnx.save_model(model_copy, onnx_path)
    else:
        onnx.save(model, onnx_path)


def update_domain(onnx_model: onnx.ModelProto, op_type: str, domain: str) -> onnx.ModelProto:
    """Updates the domain of all the nodes of the specified op_type to the specified domain."""
    for node in onnx_model.graph.node:
        if node.op_type == op_type:
            node.domain = domain

    return onnx_model


def get_opset_version(model: onnx.ModelProto) -> int:
    """Returns the opset version of the given model."""
    ai_onnx_domain = [
        opset
        for opset in model.opset_import
        if not opset.domain or opset.domain in ["ai.onnx", "ai.onnx.contrib", "trt.plugins"]
    ]
    return ai_onnx_domain[0].version


def check_model_uses_external_data(model: onnx.ModelProto) -> bool:
    """Checks if the model uses external data. True if any initializer tensor has data_location set to EXTERNAL."""
    return any(
        init.HasField("data_location") and init.data_location == onnx.TensorProto.EXTERNAL
        for init in model.graph.initializer
    )


def get_qdq_precisions(model: onnx.ModelProto) -> set:
    """Gets the Q/DQ precision types present in the model.

    Args:
        model: Loaded in-memory onnx ModelProto.

    Returns:
        set: Set of Q/DQ precision types present in the model (e.g., 'float8_e4m3fn', 'int8',
             'int4', 'float4_e2m1fn').
    """
    graph = gs.import_onnx(model)
    precisions = set()

    # Check for custom 'NVFP4' nodes
    custom_fp4_q_nodes = [node for node in graph.nodes if node.op == "TRT_FP4DynamicQuantize"]
    if custom_fp4_q_nodes:
        precisions.add("float4_e2m1fn")

    # Check for precision in DQ nodes
    dq_nodes = [node for node in graph.nodes if node.op == "DequantizeLinear"]
    for dq_node in dq_nodes:
        if len(dq_node.inputs) >= 3 and dq_node.inputs[2] is not None:
            # If zero-point is set, return that as the quantization mode
            if isinstance(dq_node.inputs[2], Constant) and dq_node.inputs[2].values is not None:
                precisions.add(dq_node.inputs[2].values.dtype.name)
        elif isinstance(dq_node.inputs[0], Constant) and dq_node.inputs[0].values is not None:
            # Else, return the node's input precision (ex: 'NVFP4' weight quantization)
            precisions.add(dq_node.inputs[0].values.dtype.name)

    return precisions


# Minimum opset requirements by quantization mode/precision
# Base minimum is 19 (first opset that allows fp16 scales in Q/DQ nodes)
# Supports both quantize modes (e.g., "fp8") and dtype prefixes (e.g., "float8" for "float8_e4m3fn")
QDQ_PRECISION_MIN_OPSET = {
    "int8": BASE_MIN_OPSET,
    "float8_e4m3fn": BASE_MIN_OPSET,
    "int4": 21,
    "uint4": 21,
    "float4_e2m1fn": 23,
}


def get_min_opset_for_precisions(precisions: set) -> int:
    """Gets the minimum required opset version for a set of Q/DQ precision types.

    Args:
        precisions: Set of precision type strings (e.g., 'float8_e4m3fn', 'int4').

    Returns:
        int: Minimum required opset version for the given precisions.
    """
    min_opset = BASE_MIN_OPSET  # Base minimum for fp16 scales support
    for precision in precisions:
        # Direct lookup first
        if precision in QDQ_PRECISION_MIN_OPSET:
            min_opset = max(min_opset, QDQ_PRECISION_MIN_OPSET[precision])
    return min_opset


def bfloat16_to_float32(bf16_array):
    """Converts a bfloat16 array (as raw data) to a float32 array."""
    uint32_array = bf16_array.astype(np.uint32) << 16
    return uint32_array.view(np.float32)


def read_f16_tensor_as_fp32(tensor):
    """Reads a float16 or bfloat16 tensor as a float32 numpy ndarray."""
    if tensor.data_type == onnx.TensorProto.BFLOAT16:
        raw_data = tensor.raw_data
        uint16_array = np.frombuffer(raw_data, dtype=np.uint16)
        float32_array = bfloat16_to_float32(uint16_array)
        tensor_shape = tuple(dim for dim in tensor.dims)
        return float32_array.reshape(tensor_shape)

    # Read FLOAT16 tensor and return
    return onnx.numpy_helper.to_array(tensor).astype(np.float32)


def has_attribute(node: onnx.NodeProto, attr_name: str) -> bool:
    """Checks if the given node has the specified attribute."""
    return any(attr.name == attr_name for attr in node.attribute)


def get_attribute(node: onnx.NodeProto, attr_name: str) -> Any:
    """Returns the value of the specified attribute."""
    for attr in node.attribute:
        if attr.name == attr_name:
            return get_attribute_value(attr)
    raise ValueError(f"Attribute {attr_name} not found in node {node.name}")


def _infer_types_only(model: onnx.ModelProto) -> onnx.ModelProto:
    """Infers types (but not shapes) of the onnx graph using local implementation.

    This is an internal function. Use infer_types() as the public API.

    This is a workaround for cases when ONNX's shape inference fails.
    ONNX's infer_shapes performs both shape and type inference together, but for AutoCast, we only
    need type inference.

    Args:
        model: ONNX model to infer types for.

    Returns:
        onnx.ModelProto: Model with inferred types updated in value_info and outputs.
    """
    from modelopt.onnx.autocast import utils as autocast_utils

    # Get opset version
    opset = get_opset_version(model)

    # Process each graph (main graph and all subgraphs) recursively
    def infer_types_for_graph(
        graph: onnx.GraphProto, parent_node: onnx.NodeProto = None, is_subgraph: bool = False
    ) -> None:
        """Infer types for a single graph (main or subgraph).

        Args:
            graph: The graph to infer types for.
            parent_node: The parent node containing this subgraph (None for main graph).
            is_subgraph: Whether this is a subgraph (True) or the main graph (False).
        """
        # Use graphsurgeon to topologically sort nodes for efficient single-pass traversal
        # Create a temporary model with just this graph for graphsurgeon
        temp_model = onnx.ModelProto()
        temp_model.graph.CopyFrom(graph)
        temp_model.opset_import.add().version = opset
        temp_model.ir_version = model.ir_version

        try:
            gs_graph = gs.import_onnx(temp_model)
            gs_graph.toposort()
            # Convert back to ONNX to get topologically sorted nodes
            sorted_model = export_onnx(gs_graph)
            sorted_graph = sorted_model.graph
        except Exception as e:
            logger.debug(
                f"Graphsurgeon toposort failed for {'subgraph' if is_subgraph else 'main graph'},"
                f"using original order: {e!s}"
            )
            # Fallback: process nodes in original order
            sorted_graph = graph

        # Create mappings for quick lookup for this graph
        initializer_map = {init.name: init for init in graph.initializer}
        value_info_map = {vi.name: vi for vi in graph.value_info}
        output_names = {out.name for out in graph.output}

        # Map tensor names to their inferred types (scoped to this graph)
        tensor_types = {}

        # Initialize types from inputs and initializers
        for inp in graph.input:
            if inp.type.HasField("tensor_type"):
                tensor_types[inp.name] = inp.type.tensor_type.elem_type

        for init_name, init in initializer_map.items():
            tensor_types[init_name] = init.data_type

        # Helper function to get tensor type
        def get_tensor_type_from_name(tensor_name: str) -> int | None:
            if tensor_name in tensor_types:
                return tensor_types[tensor_name]
            if tensor_name in value_info_map:
                vi = value_info_map[tensor_name]
                return _get_tensor_type(vi)
            return None

        # Process nodes in topological order (single pass)
        for node in sorted_graph.node:
            # Get input types for this node
            input_types = []
            for inp_name in node.input:
                # an empty tensor name is typically a sign of an optional input, skip it
                if not inp_name:
                    continue
                inp_type = get_tensor_type_from_name(inp_name)
                if inp_type is None:
                    raise ValueError(f"Input {inp_name} of node {node.name} has unknown type")
                input_types.append(inp_type)

            # Infer output types for this node
            output_types = []

            if node.op_type == "Cast":
                # Cast node: output type is the 'to' attribute
                cast_to_type = None
                for attr in node.attribute:
                    if attr.name == "to":
                        cast_to_type = attr.i
                        break
                if cast_to_type is None:
                    raise ValueError(f"Cast node {node.name} has unknown target type")
                output_types = [cast_to_type]
            elif node.op_type == "DequantizeLinear":
                # DequantizeLinear: output type is determined by output_dtype attribute if present,
                # otherwise use the scale type (input[1])
                # inputs: [data, scale, zero_point (optional)]
                output_dtype = None
                for attr in node.attribute:
                    if attr.name == "output_dtype":
                        output_dtype = attr.i
                        break

                if output_dtype is not None:
                    output_types = [output_dtype]
                elif len(node.input) >= 2 and node.input[1]:
                    scale_type = get_tensor_type_from_name(node.input[1])
                    if scale_type is not None:
                        output_types = [scale_type]
                    else:
                        # Fallback: use first input type or FLOAT
                        output_types = [input_types[0] if input_types else onnx.TensorProto.FLOAT]
                else:
                    # Fallback: use first input type or FLOAT
                    output_types = [input_types[0] if input_types else onnx.TensorProto.FLOAT]
            elif node.op_type == "QuantizeLinear":
                # QuantizeLinear: output type is determined by output_dtype attribute if present,
                # otherwise use the zero_point type (input[2])
                # inputs: [data, scale, zero_point]
                output_dtype = None
                for attr in node.attribute:
                    if attr.name == "output_dtype":
                        output_dtype = attr.i
                        break

                if output_dtype is not None:
                    output_types = [output_dtype] * len(node.output)
                elif len(node.input) >= 3 and node.input[2]:
                    zero_point_type = get_tensor_type_from_name(node.input[2])
                    if zero_point_type is not None:
                        output_types = [zero_point_type]
                    else:
                        # Fallback: use INT8 as fallback, since TRT doesn't support UINT8
                        output_types = [onnx.TensorProto.INT8]
                else:
                    # Fallback: use INT8 as fallback, since TRT doesn't support UINT8
                    output_types = [onnx.TensorProto.INT8]
            elif node.op_type == "Constant":
                # Constant: output type is from the value attribute's tensor data_type
                const_type = None
                for attr in node.attribute:
                    if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                        if attr.t.HasField("data_type"):
                            const_type = attr.t.data_type
                            break
                assert const_type is not None
                output_types = [const_type]
            elif node.op_type == "ConstantOfShape":
                # ConstantOfShape: output type is from the value attribute's tensor data_type
                # If no value attribute, defaults to FLOAT
                # Note: Schema allows multiple types, so we need to check the value attribute
                const_type = None
                for attr in node.attribute:
                    if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                        if attr.t.HasField("data_type"):
                            const_type = attr.t.data_type
                            break
                assert const_type is not None
                output_types = [const_type]
            elif node.op_type == "Split":
                # Split schema allows multiple outputs, but the schema only specifies one output type
                output_types = [input_types[0]] * len(node.output)
            else:
                # Check if this node has subgraphs (GRAPH or GRAPHS attributes)
                # Common nodes with subgraphs: If, Loop, Scan
                subgraphs = []
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH:
                        subgraphs.append(attr.g)
                    elif attr.type == onnx.AttributeProto.GRAPHS:
                        subgraphs.extend(attr.graphs)

                # If node has subgraphs, infer types for them first
                if subgraphs:
                    for subgraph in subgraphs:
                        infer_types_for_graph(subgraph, parent_node=node, is_subgraph=True)

                    # For nodes with subgraphs, try to infer output types from subgraph outputs
                    # This avoids incorrectly matching to control inputs (e.g., condition for If, trip_count for Loop)
                    output_types = []
                    if len(node.output) > 0:
                        # Use the first subgraph as reference (works for If, Loop, Scan)
                        first_subgraph = subgraphs[0]
                        for out_idx, out_name in enumerate(node.output):
                            if out_idx < len(first_subgraph.output):
                                subgraph_out = first_subgraph.output[out_idx]
                                # Typically we only have one subgraph, but If nodes have two subgraphs
                                # (then_branch and else_branch). In any case, the output types of the
                                # subgraphs must be identical, so we check just the first one
                                if (
                                    subgraph_out.type.HasField("tensor_type")
                                    and subgraph_out.type.tensor_type.elem_type
                                    != onnx.TensorProto.UNDEFINED
                                ):
                                    output_types.append(subgraph_out.type.tensor_type.elem_type)
                            else:
                                output_types.append(onnx.TensorProto.FLOAT)
                    else:
                        # Fallback if we can't infer from subgraphs
                        output_types = None

                    # If we couldn't infer from subgraphs, fall through to schema-based inference
                    if output_types is None or len(output_types) != len(node.output):
                        output_types = None
                else:
                    # No subgraphs, proceed with normal inference
                    output_types = None

                # If output_types not set yet, use schema-based inference
                if output_types is None:
                    default_type = input_types[0] if input_types else onnx.TensorProto.FLOAT
                    # Use ONNX operator schema to determine output types
                    try:
                        schema = onnx.defs.get_schema(node.op_type, opset, domain=node.domain or "")
                        assert schema.outputs and len(schema.outputs) >= len(node.output)
                    except Exception as e:
                        # Fallback: if schema lookup fails, propagate first input type
                        logger.debug(
                            f"Node {node.name}: Failed to get schema for {node.op_type}: {e}, "
                            "propagate first input type"
                        )
                        default_type = input_types[0] if input_types else onnx.TensorProto.FLOAT
                        output_types = [default_type] * len(node.output)
                    else:
                        # Try to infer from schema
                        input_schemas = [
                            schema.inputs[i].type_str for i in range(len(schema.inputs))
                        ]
                        output_schemas = [
                            schema.outputs[i].type_str for i in range(len(schema.outputs))
                        ]
                        output_types = [None] * len(node.output)

                        for output_idx in range(len(node.output)):
                            # explicit type is set in schema, use it
                            if "tensor" in output_schemas[output_idx]:
                                found_type = onnx_type_str_to_enum(output_schemas[output_idx])
                                output_types[output_idx] = found_type
                                continue
                            # sometimes output type is set with a placeholder name despite supporting a single type
                            # e.g. Shape operator is constrained to int64, but the type_str is "T1"
                            for constraint in schema.type_constraints:
                                # If output type constraint has only one allowed type, use it directly
                                if constraint.type_param_str == output_schemas[output_idx]:
                                    if len(constraint.allowed_type_strs) == 1:
                                        found_type = onnx_type_str_to_enum(
                                            constraint.allowed_type_strs[0]
                                        )
                                        output_types[output_idx] = found_type
                                        break
                            else:
                                # We have a placeholder name "T", "T1", "T2", etc that should
                                # match one of the input types
                                try:
                                    input_match_idx = input_schemas.index(
                                        output_schemas[output_idx]
                                    )
                                except ValueError:
                                    input_match_idx = None
                                if input_match_idx is not None:
                                    found_type = input_types[input_match_idx]
                                else:
                                    found_type = default_type
                                    logger.debug(
                                        f"Node {node.name}: Failed to infer type for output "
                                        f"#{output_idx}, propagate first input type"
                                    )
                                output_types[output_idx] = found_type

            # Update output tensor types
            for out_idx, out_name in enumerate(node.output):
                if not out_name or out_idx >= len(output_types):
                    continue

                output_type = output_types[out_idx]
                tensor_types[out_name] = output_type

                # Update value_info if it exists
                if out_name in value_info_map:
                    value_info_map[out_name].type.tensor_type.elem_type = output_type
                elif out_name not in output_names:
                    # Create new value_info for intermediate tensor
                    new_vi = graph.value_info.add()
                    new_vi.name = out_name
                    new_vi.type.tensor_type.elem_type = output_type
                    value_info_map[out_name] = new_vi

        # Update output types for this graph
        for out in graph.output:
            if out.name in tensor_types:
                out.type.tensor_type.elem_type = tensor_types[out.name]

    # Process main graph and all subgraphs recursively
    autocast_utils.walk_subgraphs_recursive(model.graph, infer_types_for_graph, is_subgraph=False)
    infer_types_verification(model)
    return model


def infer_types_verification(model: onnx.ModelProto) -> onnx.ModelProto:
    """Verify that all reachable tensors have a defined type.

    This is necessary because some nodes may be removed during the inference process,
    leaving unreachable value_info entries.
    """
    reachable_tensors = set()

    # Add graph inputs as reachable
    for inp in model.graph.input:
        reachable_tensors.add(inp.name)

    # Add initializers as reachable
    for init in model.graph.initializer:
        reachable_tensors.add(init.name)

    # Traverse nodes to find all reachable tensor outputs
    for node in model.graph.node:
        # A node is reachable if any of its inputs are reachable
        # (or if it has no inputs - rare but possible)
        node_is_reachable = not node.input or any(
            inp in reachable_tensors for inp in node.input if inp
        )

        if node_is_reachable:
            # All outputs of a reachable node are reachable
            for out in node.output:
                if out:  # Skip empty output names
                    reachable_tensors.add(out)

    is_undefined = False
    # Check value_info for reachable tensors
    for vi in model.graph.value_info:
        if vi.name in reachable_tensors:
            if vi.type.tensor_type.elem_type == onnx.TensorProto.UNDEFINED:
                logger.error(
                    f"Infer types verification failed. Value info {vi.name} has undefined type"
                )
                is_undefined = True

    # Graph outputs should always be reachable
    for out in model.graph.output:
        if out.type.tensor_type.elem_type == onnx.TensorProto.UNDEFINED:
            logger.error(f"Infer types verification failed. Output {out.name} has undefined type")
            is_undefined = True
    if is_undefined:
        raise ValueError(
            "Infer types verification failed. Undefined types found in the model - see logs for details."
        )
    return model


def infer_shapes(model: onnx.ModelProto, **kwargs):
    """Infers shapes of the onnx graph, handles large models."""
    if is_model_too_large_for_protobuf(model):
        with tempfile.TemporaryDirectory() as temp_dir:
            # ONNX also looks in CWD, so we need to use a unique id
            unique_id = str(uuid.uuid4())[:8]
            onnx_orig_path = os.path.join(temp_dir, f"model_{unique_id}.onnx")
            onnx_inferred_path = os.path.join(temp_dir, f"inferred_{unique_id}.onnx")
            save_onnx(model, onnx_orig_path, save_as_external_data=True)
            onnx.shape_inference.infer_shapes_path(onnx_orig_path, onnx_inferred_path, **kwargs)
            model = onnx.load(onnx_inferred_path)
        return model
    else:
        return onnx.shape_inference.infer_shapes(model, **kwargs)


def infer_types(
    model: onnx.ModelProto, use_standalone_type_inference: bool = False, **kwargs
) -> onnx.ModelProto:
    """Infers types (and optionally shapes) based on the use_standalone_type_inference flag.

    When use_standalone_type_inference is True, uses a standalone type inference implementation
    that only infers types. Otherwise, uses ONNX's infer_shapes which infers both types and shapes.

    ONNX's ``infer_shapes`` can fail on weakly-typed models -- with ``strict_mode=True`` it raises
    on an op it cannot resolve (e.g. a ``TopK`` whose axis it resolves to a stale dimension)
    instead of silently leaving that node's outputs untyped. On any shape-inference failure this
    falls back to the standalone type inferencer, which derives types from operator schemas
    regardless of shapes, so downstream type lookups (e.g. in AutoCast) do not fail. Callers that
    need a fully typed graph should pass ``strict_mode=True`` so incomplete inference surfaces as
    an exception that triggers the fallback.

    Args:
        model: ONNX model to infer types/shapes for.
        use_standalone_type_inference: If True, use standalone type inference (_infer_types_only).
                                       If False, use ONNX's shape inference (infer_shapes).
        **kwargs: Additional arguments passed to infer_shapes when not using standalone type
            inference (e.g. ``strict_mode``, ``check_type``, ``data_prop``).

    Returns:
        onnx.ModelProto: Model with inferred types (and shapes if not using standalone type inference).
    """
    if use_standalone_type_inference:
        return _infer_types_only(model)

    try:
        return infer_shapes(model, **kwargs)
    except Exception as e:
        logger.debug("ONNX shape inference failed (%s); using standalone type inference.", e)
        return _infer_types_only(model)


def onnx_type_str_to_enum(dtype: str) -> int:
    """Converts ONNX type in string format to onnx.TensorProto format.

    Example: 'tensor(float16)' becomes onnx.TensorProto.FLOAT16

    Args:
        dtype: ONNX type in string format.

    Returns:
        int: ONNX type in enum format.
    """
    dtype = dtype.split("tensor(")[-1].split(")")[0]
    dtype = "FLOAT" if dtype == "float32" else dtype.upper()
    return getattr(onnx.TensorProto, dtype)


def get_cast_to_type(cast_node: onnx.NodeProto) -> int:
    """Get the target type from a Cast node.

    Args:
        cast_node: The Cast node to extract type from.

    Returns:
        int: The target type value from the Cast node's 'to' attribute.

    Raises:
        ValueError: If the Cast node does not have a 'to' attribute.
    """
    for attr in cast_node.attribute:
        if attr.name == "to":
            return attr.i
    raise ValueError("Cast node does not have 'to' attribute")


def get_consumer_nodes(model: onnx.ModelProto, tensor_name: str) -> list[onnx.NodeProto]:
    """Get all consumer nodes for a given tensor name.

    Args:
        model: The ONNX model to search.
        tensor_name: Name of the tensor to find consumers for.

    Returns:
        list[onnx.NodeProto]: List of nodes that consume the tensor.
    """
    return [n for n in model.graph.node if tensor_name in n.input]


def get_producer_nodes(model: onnx.ModelProto, tensor_name: str) -> list[onnx.NodeProto]:
    """Get all producer nodes for a given tensor name.

    Args:
        model: The ONNX model to search.
        tensor_name: Name of the tensor to find producers for.

    Returns:
        list[onnx.NodeProto]: List of nodes that produce the tensor.
    """
    return [n for n in model.graph.node if tensor_name in n.output]


def _build_tensor_type_map(model: onnx.ModelProto) -> dict[str, int]:
    """Build an O(1) name-to-element-type lookup from all graph tensors."""
    type_map: dict[str, int] = {}
    for vi in model.graph.value_info:
        type_map[vi.name] = vi.type.tensor_type.elem_type
    for init in model.graph.initializer:
        type_map[init.name] = init.data_type
    for inp in model.graph.input:
        type_map[inp.name] = inp.type.tensor_type.elem_type
    for out in model.graph.output:
        type_map[out.name] = out.type.tensor_type.elem_type
    # Constant node outputs are often not in value_info — extract type from the attribute.
    for node in model.graph.node:
        if (
            node.domain in {"", "ai.onnx"}
            and node.op_type == "Constant"
            and node.output
            and node.output[0] not in type_map
        ):
            for attr in node.attribute:
                if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                    type_map[node.output[0]] = attr.t.data_type
                    break
    return type_map


def _get_tensor_type_by_name(
    model: onnx.ModelProto, tensor_name: str, type_map: dict[str, int] | None = None
):
    """Get the tensor element type. Searches value_info, initializers, inputs, and outputs.

    Args:
        model: The ONNX model (used as fallback when type_map is not provided).
        tensor_name: Name of the tensor to look up.
        type_map: Pre-built lookup from _build_tensor_type_map for O(1) access.
            When called in a loop, pass this to avoid repeated linear scans.
    """
    if type_map is not None:
        if tensor_name in type_map:
            return type_map[tensor_name]
        raise Exception(f"did not find tensor {tensor_name}")
    for vi in model.graph.value_info:
        if vi.name == tensor_name:
            return vi.type.tensor_type.elem_type
    for init in model.graph.initializer:
        if init.name == tensor_name:
            return init.data_type
    for inp in model.graph.input:
        if inp.name == tensor_name:
            return inp.type.tensor_type.elem_type
    for out in model.graph.output:
        if out.name == tensor_name:
            return out.type.tensor_type.elem_type
    for node in model.graph.node:
        if (
            node.domain in {"", "ai.onnx"}
            and node.op_type == "Constant"
            and node.output
            and node.output[0] == tensor_name
        ):
            for attr in node.attribute:
                if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                    return attr.t.data_type
    raise Exception(f"did not find tensor {tensor_name}")


def _replace_tensor_name(
    consumers: list[onnx.NodeProto], original_tensor_name: str, new_tensor_name: str
) -> None:
    """Replace occurrences of a tensor name in the given consumers' inputs with a new tensor name."""
    for consumer in consumers:
        for idx, inp in enumerate(consumer.input):
            if inp == original_tensor_name:
                consumer.input[idx] = new_tensor_name


def _is_same_type_cast(
    model: onnx.ModelProto, node: onnx.NodeProto, type_map: dict[str, int] | None = None
) -> bool:
    assert node.op_type == "Cast"
    input_types = [_get_tensor_type_by_name(model, inp, type_map) for inp in node.input]
    output_type = get_cast_to_type(node)
    return bool(input_types) and all(inp_type == output_type for inp_type in input_types)


def _is_sequential_cast(model: onnx.ModelProto, node: onnx.NodeProto) -> bool:
    assert node.op_type == "Cast"
    output_type = get_cast_to_type(node)

    # Cast to high precision -> cast to low precision, first cast has no impact and can be safely removed
    # Cast to low precision -> cast to high precision affects precision and should not be removed
    precision_order = [
        onnx.TensorProto.DOUBLE,
        onnx.TensorProto.FLOAT,
        onnx.TensorProto.FLOAT16,
        onnx.TensorProto.BFLOAT16,
    ]
    consumers = [n for n in get_consumer_nodes(model, node.output[0]) if n.op_type == "Cast"]

    # If the first cast has additional consumers, we should not remove it
    if len(consumers) != 1:
        return False

    next_node = consumers[0]
    first_cast_type = output_type
    second_cast_type = get_cast_to_type(next_node)

    return (
        first_cast_type in precision_order
        and second_cast_type in precision_order
        and precision_order.index(first_cast_type) <= precision_order.index(second_cast_type)
    )


def _bypass_cast_node(model: onnx.ModelProto, node: onnx.NodeProto) -> None:
    # handling only a single input and output, as we only remove cast nodes
    assert len(node.input) == 1
    assert len(node.output) == 1

    input_tensor = node.input[0]
    output_tensor = node.output[0]

    # Check if the cast output is also a graph output
    is_output_producer = any(output.name == output_tensor for output in model.graph.output)

    # If the removed cast node is producing a network output, update the producer of the cast input so
    # the network output name is preserved.
    if is_output_producer:
        producers = get_producer_nodes(model, input_tensor)
        for producer in producers:
            for i, prod_out in enumerate(producer.output):
                if prod_out == input_tensor:
                    producer.output[i] = output_tensor
                    consumers = get_consumer_nodes(model, prod_out)
                    if len(consumers) > 1:
                        _replace_tensor_name(consumers, prod_out, output_tensor)
    else:
        # Reconnect consumers of the cast output to use the cast input instead
        consumers = get_consumer_nodes(model, output_tensor)
        for consumer in consumers:
            for i, input_name in enumerate(consumer.input):
                if input_name == output_tensor:
                    consumer.input[i] = input_tensor


_DQ_OPS = {"DequantizeLinear", "TRT_FP8DequantizeLinear"}
_Q_OPS = {"QuantizeLinear", "TRT_FP8QuantizeLinear"}


def _scale_fp32_to_fp16(scale_init: onnx.TensorProto) -> None:
    """Convert a scalar Q/DQ scale initializer in-place from FP32 to FP16.

    Warns if any non-zero scale saturates to 0/inf in FP16 (out of FP16 representable range).
    """
    if scale_init.data_type != onnx.TensorProto.FLOAT:
        return
    scale_data = np.frombuffer(scale_init.raw_data, dtype=np.float32)
    if not scale_data.size:
        scale_data = np.array(scale_init.float_data, dtype=np.float32)
    fp16_data = scale_data.astype(np.float16)
    if np.any(np.isinf(fp16_data)) or (np.any(fp16_data == 0) and np.any(scale_data != 0)):
        logger.warning(f"Q/DQ scale '{scale_init.name}' overflows or underflows when cast to FP16")
    scale_init.data_type = onnx.TensorProto.FLOAT16
    scale_init.raw_data = fp16_data.tobytes()
    del scale_init.float_data[:]


def fold_q_fp16_to_fp32_casts(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
    """Remove ``Cast(FP16→FP32) → Q`` patterns inserted by ``convert_float_to_float16``.

    The Q scale is rewritten to FP16 so Q consumes the FP16 graph directly. Skipped for
    opsets below ``BASE_MIN_OPSET`` since FP16 Q scales require opset >= 19.
    """
    if get_opset_version(onnx_model) < BASE_MIN_OPSET:
        logger.debug(
            f"Skipping fold_q_fp16_to_fp32_casts: opset < {BASE_MIN_OPSET} (FP16 Q scale unsupported)"
        )
        return onnx_model

    consumer_map: dict[str, list[onnx.NodeProto]] = {}
    for node in onnx_model.graph.node:
        for inp in node.input:
            consumer_map.setdefault(inp, []).append(node)
    initializers = {init.name: init for init in onnx_model.graph.initializer}

    to_remove = []
    for node in onnx_model.graph.node:
        if node.op_type != "Cast":
            continue
        cast_to = next((a.i for a in node.attribute if a.name == "to"), None)
        if cast_to != onnx.TensorProto.FLOAT:
            continue
        consumers = consumer_map.get(node.output[0], [])
        if not consumers or not all(c.op_type in _Q_OPS for c in consumers):
            continue

        for q_node in consumers:
            if len(q_node.input) >= 2 and q_node.input[1] in initializers:
                _scale_fp32_to_fp16(initializers[q_node.input[1]])

        _bypass_cast_node(onnx_model, node)
        to_remove.append(node)

    logger.debug(f"Folded {len(to_remove)} Cast(FP16->FP32) -> Q patterns")
    for node in to_remove:
        onnx_model.graph.node.remove(node)
    return onnx_model


def _is_foldable_constant_cast_pattern(model: onnx.ModelProto, node: onnx.NodeProto) -> bool:
    """Check if a Constant -> Cast pattern can be folded."""
    assert node.op_type == "Cast"
    cast_producers = get_producer_nodes(model, node.input[0])
    if len(cast_producers) == 1 and cast_producers[0].op_type == "Constant":
        consumers = get_consumer_nodes(model, cast_producers[0].output[0])
        return len(consumers) == 1
    return False


def _convert_constant_values(
    onnx_model: onnx.ModelProto, constant_node: onnx.NodeProto, cast_node: onnx.NodeProto
) -> None:
    """Convert the Constant node's values to the Cast node's target type."""
    cast_to_type = get_cast_to_type(cast_node)
    for attr in constant_node.attribute:
        if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
            # Read input tensor — bfloat16 tensors use raw_data and need special handling
            if attr.t.data_type == onnx.TensorProto.BFLOAT16:
                np_array = read_f16_tensor_as_fp32(attr.t)
            else:
                np_array = onnx.numpy_helper.to_array(attr.t)

            # Write output tensor — bfloat16 cannot use numpy_helper.from_array
            if cast_to_type == onnx.TensorProto.BFLOAT16:
                import ml_dtypes

                new_tensor = onnx.TensorProto()
                new_tensor.dims.extend(np_array.shape)
                new_tensor.name = attr.t.name
                new_tensor.data_type = onnx.TensorProto.BFLOAT16
                bf16_bytes = np_array.astype(np.float32).astype(ml_dtypes.bfloat16)
                new_tensor.raw_data = bf16_bytes.view(np.uint16).tobytes()
            else:
                target_np_type = onnx.helper.tensor_dtype_to_np_dtype(cast_to_type)
                new_array = np_array.astype(target_np_type)
                new_tensor = onnx.numpy_helper.from_array(new_array, attr.t.name)

            attr.t.CopyFrom(new_tensor)
            if not _sync_value_info_elem_type(
                onnx_model.graph, constant_node.output[0], cast_to_type
            ):
                onnx_model.graph.value_info.append(
                    onnx.helper.make_tensor_value_info(
                        constant_node.output[0], cast_to_type, list(new_tensor.dims)
                    )
                )
            break


def _sync_value_info_elem_types(
    graph: onnx.GraphProto,
    type_updates: Mapping[str, int],
    *,
    include_graph_io: bool = True,
    _shadowed_scopes: list[set[str]] | None = None,
) -> bool:
    """Synchronize declarations in a single traversal for tensors whose producer dtypes changed."""
    if not type_updates:
        return False
    shadow_stack = [] if _shadowed_scopes is None else _shadowed_scopes
    updated = False
    declarations = (
        (*graph.value_info, *graph.input, *graph.output) if include_graph_io else graph.value_info
    )
    for value_info in declarations:
        name = value_info.name
        elem_type = type_updates.get(name)
        if (
            elem_type is not None
            and value_info.type.HasField("tensor_type")
            and not any(name in scope for scope in shadow_stack)
        ):
            value_info.type.tensor_type.elem_type = elem_type
            updated = True

    for node in graph.node:
        for attr in node.attribute:
            subgraphs: list[onnx.GraphProto] = []
            if attr.type == onnx.AttributeProto.GRAPH:
                subgraphs.append(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                subgraphs.extend(attr.graphs)
            for subgraph in subgraphs:
                local_defs = {val.name for val in subgraph.input if val.name} | {
                    init.name for init in subgraph.initializer if init.name
                }
                local_defs.update(
                    sparse.values.name
                    for sparse in subgraph.sparse_initializer
                    if sparse.values.name
                )
                local_defs.update(
                    out for sub_node in subgraph.node for out in sub_node.output if out
                )
                shadow_stack.append(local_defs)
                try:
                    updated = (
                        _sync_value_info_elem_types(
                            subgraph,
                            type_updates,
                            include_graph_io=False,
                            _shadowed_scopes=shadow_stack,
                        )
                        or updated
                    )
                finally:
                    shadow_stack.pop()
    return updated


def _sync_value_info_elem_type(graph: onnx.GraphProto, tensor_name: str, elem_type: int) -> bool:
    """Synchronize declarations for a tensor whose producer dtype changed."""
    return _sync_value_info_elem_types(graph, {tensor_name: elem_type})


def remove_redundant_casts(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
    """Removes both sequential casts and casts that don't change precision.

    This method optimizes the graph by removing unnecessary cast operations that either:
    1. Don't actually change the data type
    2. Could be replaced by a single cast operation
    3. Can be folded into a preceding Constant node

    Args:
        onnx_model: The ONNX model to optimize.

    Returns:
        onnx.ModelProto: Model with redundant casts removed.
    """
    type_map = _build_tensor_type_map(onnx_model)
    nodes_to_remove = []
    for node in onnx_model.graph.node:
        if node.op_type == "Cast":
            # Find cast nodes that don't change precision
            if _is_same_type_cast(onnx_model, node, type_map):
                nodes_to_remove.append(node)
                _bypass_cast_node(onnx_model, node)
                logger.debug(f"Found redundant same-type cast: {node.name}")
                continue

            # Find sequential casts that don't change precision
            if _is_sequential_cast(onnx_model, node):
                nodes_to_remove.append(node)
                _bypass_cast_node(onnx_model, node)
                logger.debug(f"Found removable double-cast: {node.name}")
                continue

            # Find foldable Constant -> Cast. Initializers are handled by _convert_initializers.
            if _is_foldable_constant_cast_pattern(onnx_model, node):
                nodes_to_remove.append(node)
                cast_producers = get_producer_nodes(onnx_model, node.input[0])
                assert len(cast_producers) == 1 and cast_producers[0].op_type == "Constant"
                constant_producer = cast_producers[0]
                _convert_constant_values(onnx_model, constant_producer, node)
                _bypass_cast_node(onnx_model, node)
                logger.debug(f"Found foldable Constant->Cast pattern, removing {node.name}")

    logger.debug(f"Removing redundant casts: {[n.name for n in nodes_to_remove]}")
    for node in nodes_to_remove:
        onnx_model.graph.node.remove(node)

    return onnx_model


def fold_dq_fp32_to_fp16_casts(
    onnx_model: onnx.ModelProto, keep_fp32_dq_nodes: Collection[str] = ()
) -> onnx.ModelProto:
    """Remove Cast(FP32->FP16) nodes after DequantizeLinear by setting DQ output to FP16.

    When convert_float_to_float16 blocks DequantizeLinear, it inserts Cast nodes to bridge
    the FP32 DQ output to the FP16 graph. This function removes those Cast nodes by:
    1. Converting the DQ scale initializer from FP32 to FP16
    2. Updating the DQ output type to FP16 in value_info
    3. Bypassing and removing the Cast node

    NVFP4 uses a nested DQ chain (scale is itself a DQ output). When the outer DQ's scale
    is produced by another DQ, recursively retype the inner DQ's chain so the whole
    chain produces FP16 tensors under strongly-typed TRT parsing.

    Args:
        onnx_model: The ONNX model with DQ -> Cast(FP32->FP16) patterns.
        keep_fp32_dq_nodes: Names of nodes left in FP32 because FP16 cannot hold their scale.
            Casts of their DQ outputs stay.

    Returns:
        The ONNX model with Cast nodes removed and DQ outputs set to FP16.
    """
    if get_opset_version(onnx_model) < BASE_MIN_OPSET:
        logger.debug(
            f"Skipping fold_dq_fp32_to_fp16_casts: opset < {BASE_MIN_OPSET} "
            "(FP16 DQ scale unsupported)"
        )
        return onnx_model

    dq_ops = {"DequantizeLinear", "TRT_FP8DequantizeLinear"}

    # Build a map of tensor name -> producer node
    producer_map: dict[str, onnx.NodeProto] = {}
    for node in onnx_model.graph.node:
        for out in node.output:
            producer_map[out] = node

    # Build initializer lookup
    initializer_map: dict[str, onnx.TensorProto] = {
        init.name: init for init in onnx_model.graph.initializer
    }

    value_info_map: dict[str, onnx.ValueInfoProto] = {
        vi.name: vi for vi in onnx_model.graph.value_info
    }

    retyped_dq_outputs: set[str] = set()

    def _dq_chain(dq_node: onnx.NodeProto) -> list[onnx.NodeProto]:
        """Return the DQ and the DQs that produce its scale, outermost first."""
        chain = [dq_node]
        while len(chain) <= 4 and len(chain[-1].input) >= 2:
            scale_producer = producer_map.get(chain[-1].input[1])
            if scale_producer is None or scale_producer.op_type not in dq_ops:
                break
            chain.append(scale_producer)
        return chain

    # A kept DQ needs its whole scale chain in FP32, including scales other chains share.
    kept_chains = [
        _dq_chain(node) for node in onnx_model.graph.node if node.name in keep_fp32_dq_nodes
    ]
    kept_dq_outputs = {dq.output[0] for chain in kept_chains for dq in chain}
    kept_scales = {dq.input[1] for chain in kept_chains for dq in chain if len(dq.input) >= 2}

    def _convert_fp32_init_to_fp16(init: onnx.TensorProto) -> None:
        scale_data = np.frombuffer(init.raw_data, dtype=np.float32)
        if not scale_data.size:
            scale_data = np.array(init.float_data, dtype=np.float32)
        init.data_type = onnx.TensorProto.FLOAT16
        init.raw_data = scale_data.astype(np.float16).tobytes()
        del init.float_data[:]

    def _retype_dq_chain(chain: list[onnx.NodeProto]) -> None:
        """Propagate FP16 output type down through a DQ's scale chain."""
        for dq in chain:
            scale_init = initializer_map.get(dq.input[1]) if len(dq.input) >= 2 else None
            if scale_init is not None and scale_init.data_type == onnx.TensorProto.FLOAT:
                _convert_fp32_init_to_fp16(scale_init)
        retyped_dq_outputs.update(dq.output[0] for dq in chain[1:])

    nodes_to_remove = []
    for node in onnx_model.graph.node:
        if node.op_type != "Cast":
            continue

        cast_to = None
        for attr in node.attribute:
            if attr.name == "to":
                cast_to = attr.i
        if cast_to != onnx.TensorProto.FLOAT16:
            continue

        producer = producer_map.get(node.input[0])
        if producer is None or producer.op_type not in dq_ops:
            continue
        chain = _dq_chain(producer)
        if any(
            dq.output[0] in kept_dq_outputs or (len(dq.input) >= 2 and dq.input[1] in kept_scales)
            for dq in chain
        ):
            continue

        _retype_dq_chain(chain)

        _bypass_cast_node(onnx_model, node)
        nodes_to_remove.append(node)

        dq_output_name = producer.output[0]
        retyped_dq_outputs.add(dq_output_name)

    for name in retyped_dq_outputs:
        vi = value_info_map.get(name)
        if vi is not None:
            vi.type.tensor_type.elem_type = onnx.TensorProto.FLOAT16

    logger.debug(f"Folded {len(nodes_to_remove)} DQ -> Cast(FP32->FP16) patterns")
    for node in nodes_to_remove:
        onnx_model.graph.node.remove(node)

    return onnx_model


def fold_qdq_scale_fp16_to_fp32_casts(onnx_model: onnx.ModelProto) -> onnx.ModelProto:
    """Remove Cast(FP16->FP32) nodes feeding into Q/DQ scale inputs.

    When convert_float_to_float16 blocks QuantizeLinear/DequantizeLinear, it inserts
    Cast(FP16->FP32) nodes before every scale input. In opset >=20 Q/DQ natively accept
    FP16 scales, and leaving the cast in place forces DQ outputs to FP32, breaking
    downstream FP16 matmul/add operations under strongly-typed TRT parsing.

    This function bypasses each such Cast and, when the upstream Constant is FP16,
    wires the DQ output to FP16 in value_info so shape inference stays consistent.

    Args:
        onnx_model: The ONNX model with Cast(FP16->FP32) -> Q/DQ.scale patterns.

    Returns:
        The ONNX model with redundant scale-path casts removed.
    """
    if get_opset_version(onnx_model) < BASE_MIN_OPSET:
        logger.debug(
            f"Skipping fold_qdq_scale_fp16_to_fp32_casts: opset < {BASE_MIN_OPSET} "
            "(FP16 Q/DQ scale unsupported)"
        )
        return onnx_model

    qdq_ops = {
        "QuantizeLinear",
        "DequantizeLinear",
        "TRT_FP8QuantizeLinear",
        "TRT_FP8DequantizeLinear",
    }

    producer_map: dict[str, onnx.NodeProto] = {}
    consumer_map: dict[str, list[tuple[onnx.NodeProto, int]]] = {}
    for node in onnx_model.graph.node:
        for out in node.output:
            producer_map[out] = node
        for idx, inp in enumerate(node.input):
            if inp:
                consumer_map.setdefault(inp, []).append((node, idx))

    type_map = _build_tensor_type_map(onnx_model)

    nodes_to_remove: list[onnx.NodeProto] = []
    dq_outputs_retyped: set[str] = set()
    visited_casts: set[int] = set()
    for node in onnx_model.graph.node:
        if node.op_type not in qdq_ops or len(node.input) < 2:
            continue

        scale_name = node.input[1]
        cast_node = producer_map.get(scale_name)
        if cast_node is None or cast_node.op_type != "Cast":
            continue
        if id(cast_node) in visited_casts:
            # Already handled (e.g. shared scale Cast across paired Q/DQ).
            if node.op_type.endswith("DequantizeLinear"):
                dq_outputs_retyped.add(node.output[0])
            continue
        if get_cast_to_type(cast_node) != onnx.TensorProto.FLOAT:
            continue
        if type_map.get(cast_node.input[0]) != onnx.TensorProto.FLOAT16:
            continue

        # Only bypass when every consumer of this Cast is a Q/DQ scale input; otherwise
        # other ops would silently receive FP16 instead of the FP32 they requested.
        cast_output = cast_node.output[0]
        consumers = consumer_map.get(cast_output, [])
        if not consumers or not all(c.op_type in qdq_ops and i == 1 for c, i in consumers):
            continue

        # Bypass the cast so the scale stays FP16
        _bypass_cast_node(onnx_model, cast_node)
        nodes_to_remove.append(cast_node)
        visited_casts.add(id(cast_node))

        # For DQ nodes, the output type follows the scale type — update value_info.
        if node.op_type.endswith("DequantizeLinear"):
            dq_outputs_retyped.add(node.output[0])

    for vi in onnx_model.graph.value_info:
        if vi.name in dq_outputs_retyped:
            vi.type.tensor_type.elem_type = onnx.TensorProto.FLOAT16

    logger.debug(f"Folded {len(nodes_to_remove)} Cast(FP16->FP32) -> Q/DQ.scale patterns")
    for cast_node in nodes_to_remove:
        if cast_node in onnx_model.graph.node:
            onnx_model.graph.node.remove(cast_node)

    return onnx_model


def remove_node_training_mode(onnx_model: onnx.ModelProto, node_op_type: str) -> onnx.ModelProto:
    """Remove `training_mode` attribute and extra training outputs from nodes of a given op type.

    This also removes the unused outputs from the training_mode nodes.

    Args:
        onnx_model: The onnx model.
        node_op_type: The node type to remove training_mode attribute from.

    Returns:
        The onnx model with the training_mode attribute removed.
    """
    removed_output_names = set()
    all_inputs = {inp for n in onnx_model.graph.node for inp in n.input}
    graph_outputs = {o.name for o in onnx_model.graph.output}
    keep = all_inputs | graph_outputs

    for node in onnx_model.graph.node:
        if node.op_type != node_op_type:
            continue

        is_training_mode = False
        # Drop the 'training_mode' attribute if present
        for idx, attr in enumerate(list(node.attribute)):
            if attr.name == "training_mode":
                del node.attribute[idx]
                if attr.i == 1:
                    is_training_mode = True
                break

        # If the node has extra outputs, remove them all including the training outputs
        if is_training_mode:
            to_remove = []
            for name in node.output:
                if name not in keep:
                    removed_output_names.add(name)
                    to_remove.append(name)

            for name in to_remove:
                node.output.remove(name)

    if removed_output_names:
        # Clean up corresponding value_info entries
        keep = [vi for vi in onnx_model.graph.value_info if vi.name not in removed_output_names]
        del onnx_model.graph.value_info[:]
        onnx_model.graph.value_info.extend(keep)

    return onnx_model


def _collect_subgraph_captured_tensors(graph: onnx.GraphProto) -> set[str]:
    """Return tensor names from ``graph`` that are captured as free variables by nested subgraphs."""

    def _captures_in_subgraph(subgraph: onnx.GraphProto) -> set[str]:
        local_names = {val.name for val in subgraph.input if val.name} | {
            init.name for init in subgraph.initializer if init.name
        }
        local_names.update(
            sparse.values.name for sparse in subgraph.sparse_initializer if sparse.values.name
        )
        local_names.update(out for node in subgraph.node for out in node.output if out)
        captured: set[str] = {
            out.name for out in subgraph.output if out.name and out.name not in local_names
        }
        for sub_node in subgraph.node:
            captured.update(inp for inp in sub_node.input if inp and inp not in local_names)
            for attr in sub_node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    captured.update(_captures_in_subgraph(attr.g) - local_names)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for nested in attr.graphs:
                        captured.update(_captures_in_subgraph(nested) - local_names)
        return captured

    outer_captures: set[str] = set()
    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                outer_captures.update(_captures_in_subgraph(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    outer_captures.update(_captures_in_subgraph(subgraph))
    return outer_captures


_ALL_IO_SAME_FLOAT_OPS = {
    "Abs",
    "Acos",
    "Add",
    "Asin",
    "Atan",
    "Ceil",
    "Clip",
    "Concat",
    "Cos",
    "Cosh",
    "Div",
    "Elu",
    "Erf",
    "Exp",
    "Flatten",
    "Floor",
    "Gelu",
    "HardSigmoid",
    "HardSwish",
    "Identity",
    "LeakyRelu",
    "Log",
    "Max",
    "Mean",
    "Min",
    "Mish",
    "Mul",
    "Neg",
    "Reciprocal",
    "Relu",
    "Round",
    "Selu",
    "Sigmoid",
    "Sin",
    "Sinh",
    "Softplus",
    "Softsign",
    "Sqrt",
    "Sub",
    "Sum",
    "Tan",
    "Tanh",
    "Transpose",
}
_FIRST_OUTPUT_SAME_FLOAT_OPS = {"LayerNormalization"}
_SUPPORTED_FP16_RETARGET_OPS = _ALL_IO_SAME_FLOAT_OPS | _FIRST_OUTPUT_SAME_FLOAT_OPS


def _target_float_outputs(node: onnx.NodeProto) -> list[str]:
    if node.op_type in _FIRST_OUTPUT_SAME_FLOAT_OPS:
        return [node.output[0]] if node.output and node.output[0] else []
    if node.op_type in _ALL_IO_SAME_FLOAT_OPS:
        return [out for out in node.output if out]
    return []


def change_casts_to_fp16(
    model: onnx.ModelProto,
    target_op_types: list[str],
    skip_node_names: Collection[str] = (),
) -> onnx.ModelProto:
    """Change FP16-to-FP32 Cast nodes whose entire fanout feeds target ops to cast to FP16 instead.

    Args:
        model: The ONNX model to modify.
        target_op_types: List of op types to check for. Cast nodes feeding exclusively into
            these will be changed from FP32 to FP16.
        skip_node_names: Node names that must remain in FP32 even if their op_type is in
            ``target_op_types``. Casts feeding any skipped node are left unchanged.

    Returns:
        The modified ONNX model with Cast nodes updated.
    """
    eligible_ops = set(target_op_types) & _SUPPORTED_FP16_RETARGET_OPS
    if not eligible_ops:
        return model

    declared_types = _build_tensor_type_map(model)
    type_map = dict(declared_types)
    for node in model.graph.node:
        if node.domain not in {"", "ai.onnx"}:
            continue
        if node.op_type == "Cast" and node.output and node.output[0]:
            cast_to = get_cast_to_type(node)
            if cast_to is not None:
                type_map[node.output[0]] = cast_to
        elif node.op_type in _SUPPORTED_FP16_RETARGET_OPS and node.input:
            in_types = [type_map.get(inp) for inp in node.input if inp]
            if in_types and all(t == in_types[0] and t is not None for t in in_types):
                assert in_types[0] is not None
                for out_name in _target_float_outputs(node):
                    type_map.setdefault(out_name, in_types[0])

    # Build node-index producer and consumer maps for O(V + E) bipartite invalidation.
    tensor_consumers_idx: dict[str, list[int]] = {}
    tensor_producer_idx: dict[str, int] = {}
    for idx, node in enumerate(model.graph.node):
        for inp in dict.fromkeys(inp for inp in node.input if inp):
            tensor_consumers_idx.setdefault(inp, []).append(idx)
        for out_name in node.output:
            if out_name:
                tensor_producer_idx[out_name] = idx

    subgraph_captures = _collect_subgraph_captured_tensors(model.graph)
    graph_output_types = {
        out.name: out.type.tensor_type.elem_type for out in model.graph.output if out.name
    }
    skip_set = set(skip_node_names)

    # Collect initial candidate FP16->FP32 Cast nodes whose immediate fanout feeds eligible target ops.
    candidate_casts: dict[str, onnx.NodeProto] = {}
    for node in model.graph.node:
        if (
            node.domain not in {"", "ai.onnx"}
            or node.op_type != "Cast"
            or not node.input
            or not node.output
            or not node.output[0]
        ):
            continue

        # Only retarget FP16->FP32 casts; leave other casts (e.g. FP64->FP32) alone
        cast_to = get_cast_to_type(node)
        if cast_to != onnx.TensorProto.FLOAT:
            continue
        source_type = type_map.get(node.input[0])
        if source_type != onnx.TensorProto.FLOAT16:
            continue
        out_name = node.output[0]
        if out_name in subgraph_captures or out_name in graph_output_types:
            continue

        cons_indices = tensor_consumers_idx.get(out_name, [])
        if not cons_indices or not all(
            model.graph.node[c_idx].domain in {"", "ai.onnx"}
            and model.graph.node[c_idx].op_type in eligible_ops
            and model.graph.node[c_idx].name not in skip_set
            for c_idx in cons_indices
        ):
            continue
        candidate_casts[out_name] = node

    if not candidate_casts:
        return model

    # Discover all downstream eligible target nodes and float outputs transitioning to FLOAT16.
    transitioning_tensors: set[str] = set(candidate_casts)
    transitioning_nodes: set[int] = set()
    bfs: deque[str] = deque(candidate_casts)
    while bfs:
        tensor_name = bfs.popleft()
        for c_idx in tensor_consumers_idx.get(tensor_name, []):
            consumer = model.graph.node[c_idx]
            if consumer.domain not in {"", "ai.onnx"} or consumer.op_type == "Cast":
                continue
            if (
                consumer.op_type in eligible_ops
                and consumer.name not in skip_set
                and c_idx not in transitioning_nodes
            ):
                transitioning_nodes.add(c_idx)
                for out_name in _target_float_outputs(consumer):
                    if out_name not in transitioning_tensors:
                        transitioning_tensors.add(out_name)
                        bfs.append(out_name)

    bad_tensors: deque[str] = deque()
    bad_nodes: deque[int] = deque()

    def _invalidate_tensor(name: str) -> None:
        if name in transitioning_tensors:
            transitioning_tensors.remove(name)
            bad_tensors.append(name)

    def _invalidate_node(n_idx: int) -> None:
        if n_idx in transitioning_nodes:
            transitioning_nodes.remove(n_idx)
            bad_nodes.append(n_idx)

    # Check each transitioning operator's inputs once (requiring non-transitioning inputs to be known FP16).
    for n_idx in list(transitioning_nodes):
        node = model.graph.node[n_idx]
        present_inputs = [inp for inp in node.input if inp]
        if not any(inp in transitioning_tensors for inp in present_inputs) or any(
            inp not in transitioning_tensors and type_map.get(inp) != onnx.TensorProto.FLOAT16
            for inp in present_inputs
        ):
            _invalidate_node(n_idx)

    # Check each transitioning tensor's boundary/consumer constraints once.
    for tensor_name in list(transitioning_tensors):
        if tensor_name in subgraph_captures or (
            tensor_name in graph_output_types
            and graph_output_types[tensor_name] != onnx.TensorProto.FLOAT16
        ):
            _invalidate_tensor(tensor_name)
            continue
        cons_indices = tensor_consumers_idx.get(tensor_name, [])
        if tensor_name in candidate_casts and not cons_indices:
            _invalidate_tensor(tensor_name)
            continue
        already_fp16 = (
            tensor_name not in candidate_casts
            and declared_types.get(tensor_name) == onnx.TensorProto.FLOAT16
        )
        for c_idx in cons_indices:
            consumer = model.graph.node[c_idx]
            if consumer.domain in {"", "ai.onnx"} and consumer.op_type == "Cast":
                continue
            if c_idx in transitioning_nodes:
                continue
            if consumer.name in skip_set or not already_fp16:
                _invalidate_tensor(tensor_name)
                break

    while bad_tensors or bad_nodes:
        while bad_nodes:
            n_idx = bad_nodes.popleft()
            node = model.graph.node[n_idx]
            for inp in node.input:
                if inp:
                    _invalidate_tensor(inp)
            for out_name in _target_float_outputs(node):
                _invalidate_tensor(out_name)
        while bad_tensors:
            tensor_name = bad_tensors.popleft()
            if tensor_name not in candidate_casts:
                p_idx = tensor_producer_idx.get(tensor_name)
                if p_idx is not None:
                    _invalidate_node(p_idx)
            for c_idx in tensor_consumers_idx.get(tensor_name, []):
                _invalidate_node(c_idx)

    for out_name, node in candidate_casts.items():
        if out_name not in transitioning_tensors:
            continue
        for attr in node.attribute:
            if attr.name == "to":
                attr.i = onnx.TensorProto.FLOAT16
                break

    if transitioning_tensors:
        updated_tensor_types = dict.fromkeys(transitioning_tensors, onnx.TensorProto.FLOAT16)
        _sync_value_info_elem_types(model.graph, updated_tensor_types, include_graph_io=False)

    return model


def _reconcile_stale_output_shapes(model: onnx.ModelProto) -> int:
    """Re-derive stale ``graph.output`` shapes from the operator graph.

    Weakly-typed models (e.g. exported from TensorFlow) can declare an output rank
    that conflicts with the graph topology -- most commonly a leftover rank-0
    (scalar) annotation on a tensor that is really rank-2+. Such a stale rank poisons
    downstream shape inference: ORT fails while augmenting the model for INT8
    calibration (``axis must be in [-rank, rank-1]. Input rank was 0``), and
    ``onnx.shape_inference`` with ``strict_mode=True`` raises ``Inferred shape and
    existing shape differ in rank`` during fp16 autocast.

    Strategy: snapshot the declared output shapes, clear them, and re-derive them from
    the operator graph -- preferring ORT's symbolic shape inference (it resolves ops
    such as ``TopK`` that ONNX's static inference gives up on) and falling back to the
    size-aware ``infer_shapes`` wrapper. A declared shape is only overwritten when it is
    genuinely stale -- a rank mismatch (the rank-0-vs-rank-N bug) or a conflicting
    concrete dimension. Outputs that merely differ in symbolic ``dim_param`` names (e.g.
    a re-derived ``unk__0`` vs a declared ``batch``) keep their original declaration, so
    healthy models -- including dynamic batch/sequence dims -- are left untouched. A
    graph output is never left without a shape (``onnx.checker`` requires the field).

    Args:
        model: Loaded in-memory onnx ModelProto, ideally with ``value_info`` already
            cleared so re-inference derives shapes from the operator graph.

    Returns:
        Number of graph outputs whose shape was changed.
    """
    outputs = model.graph.output
    if not outputs:
        return 0

    def _outputs_with_shapes(m: onnx.ModelProto) -> dict[str, onnx.TensorShapeProto]:
        return {
            o.name: o.type.tensor_type.shape
            for o in m.graph.output
            if o.type.tensor_type.HasField("shape")
        }

    def _is_stale(declared: onnx.TensorShapeProto | None, inferred: onnx.TensorShapeProto | None):
        # Only treat a declaration as stale when inference contradicts it: a different
        # rank, or a concrete dim that disagrees with an inferred concrete dim. A missing
        # declaration is "stale" (adopt whatever was inferred); a missing inference is not
        # (keep the declaration). Symbolic dim_param renames are intentionally ignored.
        if inferred is None:
            return False
        if declared is None:
            return True
        if len(declared.dim) != len(inferred.dim):
            return True
        return any(
            d.HasField("dim_value") and i.HasField("dim_value") and d.dim_value != i.dim_value
            for d, i in zip(declared.dim, inferred.dim)
        )

    # Snapshot declared shapes, then clear them so re-inference starts from the
    # topology instead of being biased by the stale annotations.
    declared: dict[str, onnx.TensorShapeProto | None] = {}
    for o in outputs:
        tt = o.type.tensor_type
        if tt.HasField("shape"):
            snapshot = onnx.TensorShapeProto()
            snapshot.CopyFrom(tt.shape)
            declared[o.name] = snapshot
        else:
            declared[o.name] = None
        tt.ClearField("shape")

    # Re-derive output shapes from the cleared model (neither inference call mutates it):
    # prefer ORT symbolic shape inference, then fall back to the size-aware infer_shapes
    # wrapper if it is unavailable or yields nothing.
    inferred: dict[str, onnx.TensorShapeProto] = {}
    try:
        from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

        inferred = _outputs_with_shapes(SymbolicShapeInference.infer_shapes(model, auto_merge=True))
    except Exception as e:
        logger.debug("Symbolic shape inference unavailable/failed: %s", e)
    if not inferred:
        try:
            inferred = _outputs_with_shapes(infer_shapes(model, strict_mode=False, data_prop=True))
        except Exception as e:
            logger.debug("ONNX shape inference for output reconciliation failed: %s", e)

    changed = 0
    for o in outputs:
        decl = declared[o.name]
        inf = inferred.get(o.name)
        # Adopt the inferred shape only when the declaration is genuinely stale; otherwise
        # restore the declared shape (never leaving a graph output shapeless).
        if _is_stale(decl, inf):
            o.type.tensor_type.shape.CopyFrom(inf)
            changed += 1
        elif decl is not None:
            o.type.tensor_type.shape.CopyFrom(decl)
    return changed


def clear_stale_value_info(model: onnx.ModelProto) -> int:
    """Clear stale type/shape metadata that would otherwise trip ORT's type checker.

    Walks every ``Cast`` node and forces the ``elem_type`` of any ``graph.output``
    entry produced by that Cast to match the Cast's ``to`` attribute (the spec-defined
    contract for a Cast's output dtype). Clears ``value_info`` so ORT/shape-inference
    re-derives intermediate-tensor types from the operator graph during session setup
    -- except entries for outputs of ``trt.plugins`` custom-op nodes, whose types ORT
    cannot infer. Finally, reconciles stale ``graph.output`` *shapes* (e.g. a leftover
    rank-0 scalar on a tensor that is really rank-2+) which would otherwise propagate a
    wrong rank into downstream shape inference.

    Args:
        model: Loaded in-memory onnx ModelProto.

    Returns:
        Total number of entries reconciled or cleared.
    """
    cast_to_by_output = {
        node.output[0]: get_cast_to_type(node)
        for node in model.graph.node
        if node.op_type == "Cast" and node.output
    }

    fixed_outputs = 0
    for o in model.graph.output:
        to_attr = cast_to_by_output.get(o.name)
        if to_attr is not None and o.type.tensor_type.elem_type != to_attr:
            o.type.tensor_type.elem_type = to_attr
            fixed_outputs += 1

    # Outputs of TensorRT-plugin nodes carry types ORT cannot infer so they must survive the
    # value_info clear, otherwise ORT fails output type inference for the custom op.
    preserve_names = {
        out for node in model.graph.node if node.domain == "trt.plugins" for out in node.output
    }
    preserved = [vi for vi in model.graph.value_info if vi.name in preserve_names]
    n_cleared = len(model.graph.value_info) - len(preserved)
    if n_cleared:
        del model.graph.value_info[:]
        model.graph.value_info.extend(preserved)

    # Reconcile output shapes after value_info is cleared so the re-inference inside
    # the helper derives shapes cleanly from the operator graph.
    fixed_shapes = _reconcile_stale_output_shapes(model)

    return fixed_outputs + fixed_shapes + n_cleared


def topologically_sort_graph_nodes(graph: onnx.GraphProto) -> None:
    """Stable-sort graph nodes so tensor producers precede consumers.

    Unlike GraphSurgeon topological sorting, this operates directly on GraphProto
    nodes and does not import/export tensor metadata that may include ONNX enum
    dtypes such as BF16, which can be misinterpreted as NumPy dtypes during
    conversion.
    """

    def get_graph_outer_scope_inputs(subgraph: onnx.GraphProto) -> set[str]:
        local_names = {
            value.name for value in (*subgraph.input, *subgraph.initializer) if value.name
        }
        local_names.update(output_name for node in subgraph.node for output_name in node.output)

        outer_scope_inputs = set()
        for node in subgraph.node:
            outer_scope_inputs.update(
                input_name
                for input_name in node.input
                if input_name and input_name not in local_names
            )
            for attr in node.attribute:
                graphs = []
                if attr.type == onnx.AttributeProto.GRAPH:
                    graphs.append(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    graphs.extend(attr.graphs)

                for nested_graph in graphs:
                    outer_scope_inputs.update(
                        input_name
                        for input_name in get_graph_outer_scope_inputs(nested_graph)
                        if input_name not in local_names
                    )
        return outer_scope_inputs

    nodes = list(graph.node)
    producer_by_tensor: dict[str, int] = {}
    for node_index, node in enumerate(nodes):
        for output_name in node.output:
            if not output_name:
                continue
            if output_name in producer_by_tensor:
                raise ValueError(f"Duplicate producer for tensor {output_name!r}.")
            producer_by_tensor[output_name] = node_index

    dependencies: list[set[int]] = [set() for _ in nodes]
    dependents: list[set[int]] = [set() for _ in nodes]

    for consumer_index, node in enumerate(nodes):
        input_names = set(node.input)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                input_names.update(get_graph_outer_scope_inputs(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    input_names.update(get_graph_outer_scope_inputs(subgraph))

        for input_name in input_names:
            producer_index = producer_by_tensor.get(input_name)
            if producer_index is None:
                continue
            if producer_index == consumer_index:
                raise ValueError(f"Node {node.name!r} consumes its own output {input_name!r}.")
            dependencies[consumer_index].add(producer_index)
            dependents[producer_index].add(consumer_index)

    ready = [node_index for node_index, dependency in enumerate(dependencies) if not dependency]
    sorted_nodes: list[onnx.NodeProto] = []
    while ready:
        node_index = ready.pop(0)
        sorted_nodes.append(nodes[node_index])
        for dependent_index in sorted(dependents[node_index]):
            dependencies[dependent_index].remove(node_index)
            if not dependencies[dependent_index]:
                ready.append(dependent_index)
        ready.sort()

    if len(sorted_nodes) != len(nodes):
        raise ValueError("Cycle detected while sorting ONNX graph nodes.")

    graph.ClearField("node")
    graph.node.extend(sorted_nodes)
