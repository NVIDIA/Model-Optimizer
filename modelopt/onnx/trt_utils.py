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

"""This module contains TensorRT utils."""

import copy
import ctypes
import os
import platform
import tempfile

import lief
import onnx
import onnx_graphsurgeon as gs
from onnxruntime.capi._pybind_state import get_all_operator_schema

from modelopt.onnx.logging_config import logger
from modelopt.onnx.utils import (
    export_onnx,
    get_dynamic_graph_inputs,
    get_tensor_by_name,
    parse_shapes_spec,
    register_simplified_layer_norm_schema,
    save_onnx,
)

try:
    import tensorrt as trt

    TRT_PYTHON_AVAILABLE = True
except ImportError:
    TRT_PYTHON_AVAILABLE = False

MAX_IR_VERSION = 10


class _TensorRTUnavailableError(RuntimeError):
    """TensorRT bindings are installed but its builder cannot initialize."""


def _canonical_attr_default(raw: onnx.AttributeProto | bytes | None) -> object:
    proto = onnx.AttributeProto.FromString(raw) if isinstance(raw, bytes) else raw
    if not proto or proto.type == onnx.AttributeProto.UNDEFINED:
        return None
    val = onnx.helper.get_attribute_value(proto)
    return (
        tuple(val)
        if isinstance(val, list)
        else val.SerializeToString(deterministic=True)
        if hasattr(val, "SerializeToString")
        else val
    )


def _schema_signature(schema, *, is_ort: bool) -> tuple:
    """Build a comparable signature for an ONNX or ONNX Runtime operator schema."""
    type_attr = "typeStr" if is_ort else "type_str"

    def _params(formal_params) -> tuple:
        return tuple(
            (p.name, getattr(p, type_attr), getattr(p.option, "name", None)) for p in formal_params
        )

    attrs = tuple(
        sorted(
            (
                name,
                getattr(attr.type, "name", None),
                bool(attr.required),
                _canonical_attr_default(
                    getattr(attr, "_default_value", b"") if is_ort else attr.default_value
                ),
            )
            for name, attr in schema.attributes.items()
        )
    )
    return (
        is_ort or bool(schema.file and schema.file != "unknown"),
        schema.since_version,
        _params(schema.inputs),
        _params(schema.outputs),
        attrs,
    )


def _has_only_standard_onnx_ops(model: onnx.ModelProto) -> bool:
    # Resolve each node's ONNX schema with its original domain/opset before normalizing ``ai.onnx``
    # for ORT, rejecting caller-registered overrides and conflicting domain aliases.
    opsets: dict[str, int] = {}
    ort_opsets: dict[str, int] = {}
    for imp in model.opset_import:
        ort_domain = "" if imp.domain == "ai.onnx" else imp.domain
        if imp.domain in opsets or (
            ort_domain in ort_opsets and ort_opsets[ort_domain] != imp.version
        ):
            return False
        opsets[imp.domain] = imp.version
        ort_opsets[ort_domain] = imp.version

    ort_schemas: dict[tuple[str, str], list] = {}
    for schema in get_all_operator_schema():
        if schema.domain in ("", "ai.onnx.ml"):
            ort_schemas.setdefault((schema.domain, schema.name), []).append(schema)

    seen_ops: set[tuple[str, str]] = set()
    graphs = [model.graph]
    while graphs:
        for node in graphs.pop().node:
            op_key = (node.domain, node.op_type)
            if op_key not in seen_ops:
                opset = opsets.get(node.domain)
                ort_domain = "" if node.domain == "ai.onnx" else node.domain
                candidates = [
                    s
                    for s in ort_schemas.get((ort_domain, node.op_type), ())
                    if opset is not None and s.since_version <= opset
                ]
                if opset is None or not candidates:
                    return False
                try:
                    onnx_selected = onnx.defs.get_schema(node.op_type, opset, node.domain)
                except onnx.defs.SchemaError:
                    return False
                ort_selected = max(candidates, key=lambda s: s.since_version)
                if _schema_signature(onnx_selected, is_ort=False) != _schema_signature(
                    ort_selected, is_ort=True
                ):
                    return False
                seen_ops.add(op_key)
            graphs.extend(
                attribute.g
                for attribute in node.attribute
                if attribute.type == onnx.AttributeProto.GRAPH
            )
    return True


def _ensure_standard_onnx_ops(model: onnx.ModelProto, cause: Exception | None = None) -> None:
    if not _has_only_standard_onnx_ops(model):
        raise _TensorRTUnavailableError(
            "Cannot inspect custom ONNX operators without a usable TensorRT runtime "
            "and CUDA device for plugin discovery."
        ) from cause


def _is_static_plugin(plugin_path: str) -> bool:
    """Check if a plugin is statically linked against 'libnvinfer'.

    Args:
        plugin_path: Path to the plugin .so file.

    Returns:
        True if plugin is statically linked, False otherwise.
    """
    try:
        return any(dep.startswith("libnvinfer.so") for dep in lief.parse(plugin_path).libraries)
    except Exception as e:
        logger.debug(
            f"Could not find 'libnvinfer.so' link in {plugin_path}: {e}. Assuming it's dynamically linked."
        )
        return False


def _load_trt_plugin(plugin_path: str, registry) -> None:
    """Load a TensorRT plugin using the appropriate method.

    Static plugins (linked against 'libnvinfer') are loaded with ctypes.CDLL to avoid double-loading TensorRT and
    thus avoid SegFault error. Dynamic plugins use registry.load_library for proper TensorRT registration.

    Args:
        plugin_path: Path to the plugin .so file.
        registry: TensorRT plugin registry.
    """
    is_static = _is_static_plugin(plugin_path)
    logger.debug(f"Loading {'static' if is_static else 'dynamic'} plugin: {plugin_path}")

    if is_static:
        # Static plugins: use ctypes.CDLL to avoid double-loading 'libnvinfer'.
        ctypes.CDLL(plugin_path)
    else:
        # Dynamic plugins: use registry.load_library for proper TensorRT registration, falling back to ctypes.CDLL
        # as needed.
        try:
            registry.load_library(plugin_path)
        except Exception as e:
            logger.warning(f"registry.load_library() failed: {e}, falling back to ctypes.CDLL()")
            ctypes.CDLL(plugin_path)


def _requires_file_backed_parse(model: onnx.ModelProto) -> bool:
    """Return True if the model must be parsed from a file rather than in-memory bytes.

    TensorRT's in-memory ``OnnxParser.parse(bytes)`` can silently return an empty network
    (0 layers/0 tensors) for models at or above the protobuf 2 GiB limit, even though
    ``SerializeToString()`` succeeds. In that regime we must serialize to an external-data
    file and use ``parse_from_file()`` instead. If the size cannot even be computed
    (e.g. ``ByteSize()`` overflows), we conservatively route through the file path as well.

    Args:
        model: In-memory ONNX model.

    Returns:
        True if the model should be parsed via a temporary external-data file.
    """
    try:
        return model.ByteSize() >= onnx.checker.MAXIMUM_PROTOBUF
    except Exception as e:
        logger.debug(f"Could not compute model ByteSize ({e}); using file-backed TRT parsing.")
        return True


def get_custom_layers(
    onnx_path: str | onnx.ModelProto,
    trt_plugins: list[str] | None,
    strongly_typed: bool = False,
) -> tuple[list[str], dict]:
    """Gets custom layers in ONNX model.

    Args:
        onnx_path: Path or ModelProto of the input ONNX model.
        trt_plugins: list with paths to custom TensorRT plugins.
        strongly_typed: Boolean indicating whether to run TensorRT inference in stronglyTyped mode or not.

    Returns:
        List of custom layers.
        Dictionary containing tensors information: {'tensor_name': {'shape': tensor.shape, 'dtype': tensor.dtype}}
    """
    if not TRT_PYTHON_AVAILABLE:
        raise ImportError(
            "TensorRT Python bindings could not be imported and are required for custom-layer "
            "introspection. Install or repair a compatible TensorRT installation."
        )

    logger.debug("Checking for custom TensorRT ops")

    # Initialize TensorRT logger and plugins
    trt_logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(trt_logger, "")

    # Load custom TensorRT plugins
    if trt_plugins:
        logger.debug(f"Loading {len(trt_plugins)} TensorRT plugin(s)")
        registry = trt.get_plugin_registry()

        for plugin in trt_plugins:
            _load_trt_plugin(plugin, registry)

        logger.debug(f"Total registered plugin creators: {len(registry.all_creators)}")
    try:
        builder = trt.Builder(trt_logger)
    except (TypeError, RuntimeError) as e:
        raise _TensorRTUnavailableError(
            "TensorRT custom-layer inspection requires a usable CUDA device and TensorRT runtime."
        ) from e
    network = (
        builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        if strongly_typed
        else builder.create_network()
    )
    logger.debug("Created TensorRT builder and network")

    # Parse ONNX file.
    #
    # For an in-memory ModelProto at or above the protobuf 2 GiB limit, TensorRT's
    # `parser.parse(bytes)` can silently build an empty network (0 layers/0 tensors) even
    # though `SerializeToString()` succeeds. Route such models through a temporary
    # external-data file and `parse_from_file()` (the same branch used for string paths, and
    # matching ModelOpt's file-backed policy in `save_onnx()`/`load_onnx_model()`).
    parser = trt.OnnxParser(network, trt_logger)
    if isinstance(onnx_path, str):
        parse_ok = parser.parse_from_file(onnx_path)
    elif _requires_file_backed_parse(onnx_path):
        with tempfile.TemporaryDirectory(prefix="modelopt_trt_") as tmpdir:
            model_path = os.path.join(tmpdir, "model.onnx")
            # Deep-copy so externalization doesn't strip weights from the caller's model.
            model_copy = copy.deepcopy(onnx_path)
            onnx.save(
                model_copy,
                model_path,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location="model.data",
                size_threshold=0,
            )
            parse_ok = parser.parse_from_file(model_path)
    else:
        parse_ok = parser.parse(onnx_path.SerializeToString())
    if not parse_ok:
        error_str = [str(parser.get_error(error)) for error in range(parser.num_errors)]
        raise Exception(f"Failed to parse ONNX file: {''.join(error_str)}")

    # Obtain layer info
    custom_layers = []
    all_tensor_info = {}
    for layer_idx in range(network.num_layers):
        layer = network.get_layer(layer_idx)

        # Obtain plugin layer names
        if "PLUGIN" in str(layer.type):
            custom_layers.append(layer.name)
            logger.debug(f"Found custom layer: {layer.name}")

        # Collect all tensors' type and shape.
        # Replace dynamic axis representation from -1 to 'unk' for 'onnxsim' support if enabled.
        for i in range(layer.num_inputs):
            input_tensor = layer.get_input(i)
            if input_tensor:
                all_tensor_info[input_tensor.name] = {
                    "shape": ["unk" if (s == -1) else s for s in input_tensor.shape],
                    "dtype": input_tensor.dtype,
                }

        for i in range(layer.num_outputs):
            output_tensor = layer.get_output(i)
            if output_tensor and not all_tensor_info.get(output_tensor.name):
                all_tensor_info[output_tensor.name] = {
                    "shape": ["unk" if (s == -1) else s for s in output_tensor.shape],
                    "dtype": output_tensor.dtype,
                }

    logger.info(f"Found {len(custom_layers)} custom layers and {len(all_tensor_info)} tensors")
    return custom_layers, all_tensor_info


def infer_types_shapes(model: onnx.ModelProto, all_tensor_info: dict) -> onnx.ModelProto:
    """Updates tensor shapes in ONNX graph.

    Args:
        model: ONNX model.
        all_tensor_info: Dictionary containing tensors information.

    Returns:
        onnx.ModelProto: ONNX model with inferred types and shapes.
    """
    logger.debug("Inferring types and shapes for graph tensors")

    def _map_trt_to_onnx_type(trt_type: trt.DataType):
        trt_to_onnx_dtype_mapping = {
            trt.float32: onnx.TensorProto.FLOAT,
            trt.float16: onnx.TensorProto.FLOAT16,
            trt.bfloat16: onnx.TensorProto.BFLOAT16,
            trt.int4: onnx.TensorProto.INT4,
            trt.int8: onnx.TensorProto.INT8,
            trt.uint8: onnx.TensorProto.UINT8,
            trt.int32: onnx.TensorProto.INT32,
            trt.int64: onnx.TensorProto.INT64,
            trt.bool: onnx.TensorProto.BOOL,
            trt.fp8: onnx.TensorProto.FLOAT8E4M3FN,
            trt.fp4: onnx.TensorProto.FLOAT4E2M1,
        }
        try:
            return trt_to_onnx_dtype_mapping[trt_type]
        except TypeError as e:
            logger.warning(f"{e}. TRT datatype: {trt_type}. Setting to None")
            return None

    def _create_tensor_shape_proto_from_np_arr(np_arr):
        new_shape_proto = onnx.TensorShapeProto()
        for dim_val in np_arr:
            dim = onnx.TensorShapeProto.Dimension()
            setattr(dim, "dim_param" if isinstance(dim_val, str) else "dim_value", dim_val)
            new_shape_proto.dim.append(dim)
        return new_shape_proto

    for node in model.graph.node:
        for out in node.output:
            if out not in all_tensor_info:
                continue

            tensor = get_tensor_by_name(model, out)
            if isinstance(tensor, onnx.ValueInfoProto):
                if not tensor.type.tensor_type.elem_type:
                    tensor.type.tensor_type.elem_type = _map_trt_to_onnx_type(
                        all_tensor_info[tensor.name]["dtype"]
                    )
                if all_tensor_info[tensor.name]["shape"]:
                    tensor.type.tensor_type.shape.CopyFrom(
                        _create_tensor_shape_proto_from_np_arr(
                            all_tensor_info[tensor.name]["shape"]
                        )
                    )
            elif tensor is None:
                tensor = onnx.helper.make_tensor_value_info(
                    name=out,
                    elem_type=_map_trt_to_onnx_type(all_tensor_info[out]["dtype"]),
                    shape=all_tensor_info[out]["shape"],
                )
                model.graph.value_info.append(tensor)

    logger.info("Updated tensors with type and shape information")

    # Topologically sort graph
    graph = gs.import_onnx(model)
    graph.cleanup().toposort()
    model = export_onnx(graph)

    return model


def set_trt_plugin_domain(model: onnx.ModelProto, custom_ops: list[str]) -> onnx.ModelProto:
    """Set TensorRT plugin domain info in the graph.

    Args:
        model: ONNX model to set custom op domain.
        custom_ops: list of custom ops.

    Returns:
        onnx.ModelProto: ONNX model with domain set in custom ops.
    """
    logger.info(f"Found custom operators: {custom_ops}")
    trt_plugin_domain = "trt.plugins"
    trt_plugin_version = 1

    graph = gs.import_onnx(model)
    for node in graph.nodes:
        if node.op in custom_ops:
            # Add TRT domain to each custom node
            node.domain = trt_plugin_domain

    # Add TRT domain and version to the graph
    model = export_onnx(graph)
    model.opset_import.append(onnx.helper.make_opsetid(trt_plugin_domain, trt_plugin_version))
    logger.info(f"Added TRT plugin domain {trt_plugin_domain} version {trt_plugin_version}")
    return model


def infer_types_shapes_tensorrt(
    model: onnx.ModelProto,
    trt_plugins: list[str] = [],
    all_tensor_info: dict = {},
    strongly_typed: bool = False,
) -> onnx.ModelProto:
    """Update tensor types and shapes from TensorRT inference data.

    Args:
        model: ONNX model to infer types and shapes.
        trt_plugins: list of TensorRT plugin library paths in .so format (compiled shared library).
        all_tensor_info: dictionary with tensor data from TensorRT run.
        strongly_typed: boolean indicating if the TensorRT run should be stronglyTyped or not.

    Returns:
        onnx.ModelProto: ONNX model with inferred types and shapes.
    """
    # Obtain tensor data if not given
    if not all_tensor_info:
        _, all_tensor_info = get_custom_layers(model, trt_plugins, strongly_typed)

    # Ensure that all tensors in the graph have type and shape info
    return infer_types_shapes(model, all_tensor_info)


def _load_onnx_model(
    onnx_path: str,
    trt_plugins: list[str] | None = None,
    override_shapes: str | None = None,
    use_external_data_format: bool = False,
    intermediate_generated_files: list[str] | None = None,
    allow_cpu_fallback: bool = True,
) -> tuple[onnx.ModelProto, bool, list[str], str, bool, bool]:
    """Internal implementation of ``load_onnx_model()`` that also reports TensorRT unavailability.

    Accepts ``allow_cpu_fallback`` and returns an additional sixth boolean (``trt_unavailable``)
    so ``quantize()`` can narrow calibration EPs and revalidate standard ONNX ops without changing
    the public 5-tuple return signature of ``load_onnx_model()``.
    """
    custom_ops = []
    has_custom_op = False
    trt_unavailable = False

    # Before shape inference, so ONNX can infer and check this ONNX Runtime op.
    register_simplified_layer_norm_schema()

    # Infer shapes
    onnx.shape_inference.infer_shapes_path(onnx_path)

    # Load the model and weights
    onnx_model = onnx.load(onnx_path, load_external_data=True)
    if not use_external_data_format:
        try:
            model_size = onnx_model.ByteSize()
        except Exception as e:
            logger.warning(
                "Failed to compute model size with ByteSize (%s). Saving tensors as external data.",
                e,
            )
            use_external_data_format = True
        else:
            if model_size <= 0 or model_size >= onnx.checker.MAXIMUM_PROTOBUF:
                use_external_data_format = True
                logger.debug(
                    "Model is too large to save as a single file but 'use_external_data_format'"
                    " is False. Saving tensors as external data, regardless."
                )

    # If inputs are dynamic and override shapes are given, set them as static
    dynamic_inputs = get_dynamic_graph_inputs(onnx_model)
    static_shaped_onnx_path = None
    if len(dynamic_inputs) > 0:
        input_names = [inp.name for inp in dynamic_inputs]
        logger.info(f"Model has dynamic inputs: {input_names}")

        if override_shapes:
            override_shapes_arr = parse_shapes_spec(override_shapes)
            for graph_input in onnx_model.graph.input:
                if graph_input.name not in input_names:
                    continue
                inp_shapes = override_shapes_arr[graph_input.name]
                logger.info(f"Setting '{graph_input.name}' shape to {inp_shapes}")
                for idx, (d, s) in enumerate(
                    zip(graph_input.type.tensor_type.shape.dim, inp_shapes)
                ):
                    if not d.dim_value:
                        graph_input.type.tensor_type.shape.dim[idx].dim_value = s

            static_shaped_onnx_path = onnx_path.replace(".onnx", "_static.onnx")
            save_onnx(onnx_model, static_shaped_onnx_path, use_external_data_format)
            if intermediate_generated_files is not None:
                intermediate_generated_files.append(static_shaped_onnx_path)

    if TRT_PYTHON_AVAILABLE and platform.system() != "Windows":
        # Check if there's a custom TensorRT op in the ONNX model. If so, make it ORT compatible by adding
        # `trt.plugins to the ONNX graph.
        try:
            custom_layers, all_tensor_info = get_custom_layers(
                static_shaped_onnx_path or onnx_path, trt_plugins
            )
        except _TensorRTUnavailableError as e:
            if not allow_cpu_fallback or trt_plugins is not None:
                raise
            _ensure_standard_onnx_ops(onnx_model, e)
            trt_unavailable = True
            logger.warning("%s Continuing with standard ONNX operators.", e)
            custom_layers, all_tensor_info = [], {}
        has_custom_op = bool(custom_layers)

        if has_custom_op:
            logger.debug(f"Found custom layers: {custom_layers}")
            custom_ops = {
                node.op_type for node in onnx_model.graph.node if node.name in custom_layers
            }

            # Set TensorRT plugin domain info in the graph for ORT compatibility
            onnx_model = set_trt_plugin_domain(onnx_model, custom_ops)

            # Infer types and shapes in the graph for ORT compatibility
            onnx_model = infer_types_shapes_tensorrt(onnx_model, trt_plugins or [], all_tensor_info)

    # Ensure nodes are topologically sorted
    graph = gs.import_onnx(onnx_model)
    graph.toposort()
    onnx_model = export_onnx(graph)

    # Enforce IR version = 10
    ir_version_onnx_path = None
    if onnx_model.ir_version > MAX_IR_VERSION:
        onnx_model.ir_version = MAX_IR_VERSION
        ir_version_onnx_path = (
            static_shaped_onnx_path.replace(".onnx", f"_ir{MAX_IR_VERSION}.onnx")
            if static_shaped_onnx_path
            else onnx_path.replace(".onnx", f"_ir{MAX_IR_VERSION}.onnx")
        )
        save_onnx(onnx_model, ir_version_onnx_path, use_external_data_format)
        if intermediate_generated_files is not None:
            intermediate_generated_files.append(ir_version_onnx_path)

    # Check that the model is valid
    if use_external_data_format:
        # For large models, use the file path to avoid protobuf size limitation
        model_path_to_check = ir_version_onnx_path or static_shaped_onnx_path or onnx_path
        onnx.checker.check_model(model_path_to_check)
    else:
        # For smaller models, checking the model object is fine
        onnx.checker.check_model(onnx_model)

    return (
        onnx_model,
        has_custom_op,
        custom_ops,
        ir_version_onnx_path or static_shaped_onnx_path or onnx_path,
        use_external_data_format,
        trt_unavailable,
    )


def load_onnx_model(
    onnx_path: str,
    trt_plugins: list[str] | None = None,
    override_shapes: str | None = None,
    use_external_data_format: bool = False,
    intermediate_generated_files: list[str] | None = None,
) -> tuple[onnx.ModelProto, bool, list[str], str, bool]:
    """Load ONNX model. If 'tensorrt' is installed, check if the model has custom ops and ensure it's supported by ORT.

    Args:
        onnx_path: Path to the input ONNX model.
        trt_plugins: List with paths to custom TensorRT plugins.
        override_shapes: Override model input shapes with static shapes.
        use_external_data_format: If True, separate data path will be used to store the weights of the quantized model.
        intermediate_generated_files: List of paths of intermediate ONNX files, generated during quantization.

    Returns:
        Loaded ONNX model supported by ORT.
        Boolean indicating whether the model has custom ops or not.
        List of custom ops in the ONNX model.
        Path to new intermediary ONNX model.
        Boolean indicating whether we should use external data format for the intermediate and quantized models.
    """
    onnx_model, has_custom_op, custom_ops, loaded_path, use_external_data_format, _ = (
        _load_onnx_model(
            onnx_path,
            trt_plugins,
            override_shapes,
            use_external_data_format,
            intermediate_generated_files,
        )
    )
    return onnx_model, has_custom_op, custom_ops, loaded_path, use_external_data_format


def interpret_trt_plugins_precision_flag(
    onnx_model: onnx.ModelProto,
    trt_plugins_precision: list[str],
    quantize_mode: str = "int8",
) -> tuple[dict, dict]:
    """Convert custom ops precision flag to dictionaries with custom op and I/O indices to be cast/quantized.

    Args:
        onnx_model: ONNX model to detect with nodes need to be cast/quantized.
        trt_plugins_precision: List indicating the precision for each custom op.
        quantize_mode: String indicating the quantization mode.

    Returns:
        Dictionary with custom ops to cast containing the I/O indices to cast.
        Dictionary with custom ops to quantize containing the I/O indices to quantize.
    """
    # If custom op precisions are given, check if they're supported (fp32, fp16, int8, fp8)
    custom_ops_to_cast = {}
    custom_ops_to_quantize = {}
    supported_precisions = ["fp32", "fp16", "int8", "fp8"]
    logger.debug("Processing custom op precisions")

    graph = gs.import_onnx(onnx_model)

    for trt_plugin_precision in trt_plugins_precision:
        assert trt_plugin_precision.count(":") in [1, 2], (
            "Plugin precision is incorrectly formatted."
            " Please check that it's in the format <op_type>:<precision> or"
            " <op_type>:[<inp1_precision>,<inp2_precision>,...]:[<out1_precision>,<out2_precision>,...]."
        )
        # Split only on the first ":" to get 'op_type'
        op_type, precision = trt_plugin_precision.split(":", 1)
        custom_op_nodes = [node for node in graph.nodes if node.op == op_type]
        if not custom_op_nodes:
            logger.warning(f"No nodes of type {op_type} were found. Skipping.")
            continue
        num_inps = max([len(node.inputs) for node in custom_op_nodes])
        num_outs = max([len(node.outputs) for node in custom_op_nodes])

        # Now split the remainder of the string to get the I/O precisions
        if trt_plugin_precision.count(":") == 1:
            if precision not in supported_precisions:
                logger.warning(f"Precision {precision} is not supported. Skipping.")
            if precision in ["fp16", "fp32"]:
                custom_ops_to_cast[precision] = {
                    op_type: {
                        "inp": list(range(num_inps)),
                        "out": list(range(num_outs)),
                    }
                }
            if precision in ["int8", "fp8"]:
                if precision != quantize_mode:
                    precision = quantize_mode
                    logger.warning(
                        f"Requested custom op precision ({precision}) is different than quantize mode: "
                        f"{quantize_mode}. Mixed {precision}+{quantize_mode} precision is not yet supported. "
                        f"Setting the custom op precision to be the same as quantize mode."
                    )
                custom_ops_to_quantize[op_type] = {
                    "inp": list(range(num_inps)),
                    "out": list(range(num_outs)),
                }
        else:
            inp_precision, out_precision = precision.split(":")
            inp_precision = inp_precision.strip("[]").split(",")
            out_precision = out_precision.strip("[]").split(",")
            if not all(p in supported_precisions for p in inp_precision + out_precision):
                logger.warning(
                    f"One or more precisions in {inp_precision + out_precision} are not supported. Skipping those."
                )
            assert len(inp_precision) == num_inps, (
                f"Number of inputs doesn't match expectation: {len(inp_precision)} vs {num_inps}."
            )
            assert len(out_precision) == num_outs, (
                f"Number of outputs doesn't match expectation: {len(out_precision)} vs {num_outs}."
            )

            if any(
                p in ["int8", "fp8"] and p != quantize_mode for p in inp_precision + out_precision
            ):
                logger.warning(
                    f"Requested custom op precision ('inp': {inp_precision}, 'out': {out_precision}) is different "
                    f"than quantize mode: {quantize_mode}. Such mixed precision is not yet supported. "
                    f"Setting the custom op precision to be the same as quantize mode."
                )

            # Will cast the inputs to FP16/FP32 and the outputs back to FP32
            for precision in ["fp16", "fp32"]:
                inp_precision_cast = [i for i, p in enumerate(inp_precision) if p == precision]
                out_precision_cast = [i for i, p in enumerate(out_precision) if p == precision]
                if inp_precision_cast:
                    custom_ops_to_cast[precision] = {
                        op_type: {"inp": inp_precision_cast, "out": out_precision_cast}
                    }

            # Will add Q/DQ nodes in the requested I/O indices
            inp_precision_quant = [i for i, p in enumerate(inp_precision) if p in ["int8", "fp8"]]
            out_precision_quant = [i for i, p in enumerate(out_precision) if p in ["int8", "fp8"]]
            if inp_precision_quant or out_precision_quant:
                custom_ops_to_quantize[op_type] = {
                    "inp": inp_precision_quant,
                    "out": out_precision_quant,
                }

    return custom_ops_to_cast, custom_ops_to_quantize
