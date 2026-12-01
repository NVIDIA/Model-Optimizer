# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import logging
from unittest.mock import Mock

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

import modelopt.onnx.autocast.graphsanitizer as graphsanitizer
from modelopt.onnx.autocast.graphsanitizer import GraphSanitizer


def test_find_custom_nodes_treats_simplified_layer_norm_as_known():
    """ORT's default-domain SimplifiedLayerNormalization is not a TensorRT plugin."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    scale = numpy_helper.from_array(np.ones(4, dtype=np.float32), name="scale")
    node = helper.make_node(
        "SimplifiedLayerNormalization",
        ["X", "scale"],
        ["Y"],
        name="layer_norm",
    )
    graph = helper.make_graph([node], "simplified_layer_norm_test", [x], [y], [scale])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    sanitizer = GraphSanitizer(model)

    sanitizer.find_custom_nodes()

    assert sanitizer.custom_ops == set()
    assert sanitizer.model.graph.node[0].domain == ""
    assert all(opset.domain != "trt.plugins" for opset in sanitizer.model.opset_import)


def test_simplified_layer_norm_in_other_domain_stays_custom(monkeypatch):
    """Only the default-domain op is exempt; a same-named op elsewhere keeps main's handling."""
    monkeypatch.setattr(graphsanitizer, "TRT_PYTHON_AVAILABLE", False)
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    scale = numpy_helper.from_array(np.ones(4, dtype=np.float32), name="scale")
    node = helper.make_node(
        "SimplifiedLayerNormalization", ["X", "scale"], ["Y"], domain="com.microsoft"
    )
    graph = helper.make_graph([node], "contrib_layer_norm_test", [x], [y], [scale])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    sanitizer = GraphSanitizer(model)

    sanitizer.find_custom_nodes()
    sanitizer.replace_custom_domain_nodes()

    assert sanitizer.custom_ops == {"SimplifiedLayerNormalization"}
    assert sanitizer.model.graph.node[0].domain == "com.microsoft"


def test_trt_plugin_namesake_keeps_default_domain_simplified_layer_norm(monkeypatch):
    """A same-named TensorRT plugin in another domain must not move ORT's default-domain op."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    scale = numpy_helper.from_array(np.ones(4, dtype=np.float32), name="scale")
    nodes = [
        helper.make_node(
            "SimplifiedLayerNormalization",
            ["X", "scale"],
            ["ort_out", "inv_std"],
            name="ort_norm",
        ),
        helper.make_node(
            "SimplifiedLayerNormalization",
            ["ort_out", "scale"],
            ["Y"],
            name="plugin_norm",
            domain="custom.plugins",
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "mixed_domain_layer_norm",
        [x],
        [y, helper.make_tensor_value_info("inv_std", TensorProto.FLOAT, [1, 1])],
        [scale],
        value_info=[helper.make_tensor_value_info("ort_out", TensorProto.FLOAT, [1, 4])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("custom.plugins", 1)],
    )
    monkeypatch.setattr(graphsanitizer, "TRT_PYTHON_AVAILABLE", True)
    monkeypatch.setattr(graphsanitizer, "get_custom_layers", lambda *args: (["plugin_norm"], {}))
    monkeypatch.setattr(
        graphsanitizer, "infer_types_shapes_tensorrt", lambda model, *args, **kwargs: model
    )
    # Per-I/O override sized for the one-output plugin; the two-output ORT node must not count.
    sanitizer = GraphSanitizer(
        model, trt_plugins_precision=["SimplifiedLayerNormalization:[fp16,fp16]:[fp16]"]
    )

    sanitizer.find_custom_nodes()

    domains = {node.name: node.domain for node in sanitizer.model.graph.node}
    assert sanitizer.trt_plugin_ops == {"SimplifiedLayerNormalization"}
    assert domains == {"ort_norm": "", "plugin_norm": "trt.plugins"}

    # The plugin precision override must not cast or force the ORT node to low precision.
    sanitizer.ensure_custom_ops_precision()

    nodes = {node.name: node for node in sanitizer.model.graph.node}
    producers = {out: node for node in sanitizer.model.graph.node for out in node.output}
    assert list(nodes["ort_norm"].input) == ["X", "scale"]
    assert list(nodes["ort_norm"].output) == ["ort_out", "inv_std"]
    assert all(producers[name].op_type == "Cast" for name in nodes["plugin_norm"].input)
    assert producers["Y"].op_type == "Cast"
    assert sanitizer.custom_ops_low_precision_nodes == ["plugin_norm"]


def create_layernorm_model(input_shape, epsilon=1e-5, axis=-1, add_scale=True, add_bias=True):
    """Helper function to create an ONNX model with a decomposed LayerNorm pattern"""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape)
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, input_shape)

    # Create nodes for LayerNorm pattern
    mean = helper.make_node("ReduceMean", ["X"], ["mean"], axes=[axis])
    sub1 = helper.make_node("Sub", ["X", "mean"], ["sub1"])
    pow_node = helper.make_node("Pow", ["sub1", "pow_const"], ["pow_out"])
    var_mean = helper.make_node("ReduceMean", ["pow_out"], ["var_mean"], axes=[axis])
    add_eps = helper.make_node("Add", ["var_mean", "epsilon"], ["add_eps"])
    sqrt = helper.make_node("Sqrt", ["add_eps"], ["sqrt_out"])
    div = helper.make_node("Div", ["sub1", "sqrt_out"], ["div_out"])

    nodes = [mean, sub1, pow_node, var_mean, add_eps, sqrt, div]

    # Add scale and bias if requested
    if add_scale:
        scale_mul = helper.make_node("Mul", ["div_out", "scale"], ["scale_out"])
        nodes.append(scale_mul)
    if add_bias:
        bias_input = "scale_out" if add_scale else "div_out"
        bias_add = helper.make_node("Add", [bias_input, "bias"], ["Y"])
        nodes.append(bias_add)
    else:
        nodes[-1].output[0] = "Y"

    # Create initializers
    initializers = [
        helper.make_tensor("pow_const", TensorProto.FLOAT, [], [2.0]),
        helper.make_tensor("epsilon", TensorProto.FLOAT, [], [epsilon]),
    ]

    if add_scale:
        scale = np.random.random(input_shape[axis:]).astype(np.float32)
        initializers.append(numpy_helper.from_array(scale, name="scale"))
    if add_bias:
        bias = np.random.random(input_shape[axis:]).astype(np.float32)
        initializers.append(numpy_helper.from_array(bias, name="bias"))

    # Create graph and model
    graph = helper.make_graph(
        nodes=nodes, name="layernorm_test", inputs=[x], outputs=[y], initializer=initializers
    )

    model = helper.make_model(graph, producer_name="layernorm_test")
    model.opset_import[0].version = 13
    return model


@pytest.mark.parametrize("axis", [-1, -2, 1, 2])
def test_layernorm_with_axis(axis):
    """Test LayerNorm pattern replacement with different axes and scale/bias combinations."""
    input_shape = [2, 3, 4, 5]  # Multi-dimensional input
    model = create_layernorm_model(input_shape, axis=axis)

    sanitizer = GraphSanitizer(model)
    sanitizer.replace_layernorm_pattern()

    # Check that LayerNormalization node was created
    ln_nodes = [n for n in sanitizer.model.graph.node if n.op_type == "LayerNormalization"]
    assert len(ln_nodes) == 1

    ln_node = ln_nodes[0]
    assert ln_node.attribute[0].name == "axis"
    assert ln_node.attribute[1].name == "epsilon"


@pytest.mark.parametrize("add_bias", [True, False])
def test_layernorm_with_bias(add_bias):
    """Test LayerNorm pattern replacement with scale and bias"""
    model = create_layernorm_model([1, 32, 128], add_scale=True, add_bias=add_bias)
    sanitizer = GraphSanitizer(model)
    sanitizer.sanitize()

    # Verify the transformation
    ln_nodes = [n for n in sanitizer.model.graph.node if n.op_type == "LayerNormalization"]
    assert len(ln_nodes) == 1
    ln_node = ln_nodes[0]

    # Should have 2-3 inputs: input, scale [, bias]
    # If scale does not exist, it is created by the sanitizer
    expected_inputs = 3 if add_bias else 2
    assert len(ln_node.input) == expected_inputs
    assert ln_node.input[0] == "X"
    assert "scale" in ln_node.input[1]
    if add_bias:
        assert "bias" in ln_node.input[2]


def test_layernorm_different_epsilon():
    """Test LayerNorm pattern replacement with different epsilon values"""
    epsilon = 1e-8
    model = create_layernorm_model([1, 32, 128], epsilon=epsilon)
    sanitizer = GraphSanitizer(model)
    sanitizer.sanitize()

    ln_nodes = [n for n in sanitizer.model.graph.node if n.op_type == "LayerNormalization"]
    assert len(ln_nodes) == 1
    ln_node = ln_nodes[0]

    # Verify epsilon attribute
    epsilon_attr = next(attr for attr in ln_node.attribute if attr.name == "epsilon")
    assert np.isclose(epsilon_attr.f, epsilon)


def test_no_layernorm_pattern():
    """Test that non-LayerNorm patterns are not modified even with similar ops"""
    # Create a model with similar ops to LayerNorm but in different order/pattern
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 32, 128])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 32, 128])

    # Constants
    epsilon = helper.make_tensor("epsilon", TensorProto.FLOAT, [1], [1e-5])
    pow_const = helper.make_tensor("pow_const", TensorProto.FLOAT, [1], [2.0])

    # Create nodes in a different order than LayerNorm
    pow_node = helper.make_node("Pow", ["X", "pow_const"], ["pow_out"])
    mean_node = helper.make_node("ReduceMean", ["pow_out"], ["mean"], axes=[-1], keepdims=1)
    add_node = helper.make_node("Add", ["mean", "epsilon"], ["add_out"])
    sqrt_node = helper.make_node("Sqrt", ["add_out"], ["sqrt_out"])
    div_node = helper.make_node("Div", ["X", "sqrt_out"], ["Y"])

    graph = helper.make_graph(
        nodes=[pow_node, mean_node, add_node, sqrt_node, div_node],
        name="not_layernorm",
        inputs=[x],
        outputs=[y],
        initializer=[epsilon, pow_const],
    )

    model = helper.make_model(graph)
    model.opset_import[0].version = 13

    sanitizer = GraphSanitizer(model)
    sanitizer.sanitize()

    # Verify no LayerNorm transformation occurred despite similar ops
    assert len(sanitizer.model.graph.node) == 5
    assert not any(node.op_type == "LayerNormalization" for node in sanitizer.model.graph.node)
    assert [node.op_type for node in sanitizer.model.graph.node] == [
        "Pow",
        "ReduceMean",
        "Add",
        "Sqrt",
        "Div",
    ]


def test_invalid_layernorm_pattern():
    """Test that invalid LayerNorm-like patterns are not transformed"""
    # Create a pattern that's similar to LayerNorm but with wrong power value
    model = create_layernorm_model([1, 32, 128])
    # Modify the power constant to 3 instead of 2
    for initializer in model.graph.initializer:
        if initializer.name == "pow_const":
            initializer.float_data[0] = 3.0

    sanitizer = GraphSanitizer(model)
    sanitizer.sanitize()

    # Verify no LayerNorm transformation occurred
    assert not any(node.op_type == "LayerNormalization" for node in sanitizer.model.graph.node)


def test_convert_fp64_initializers():
    """Test conversion of FP64 initializers to FP32."""
    # Create a model with FP64 initializers
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])

    # Create FP64 initializers
    fp64_weights = np.array([[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]], dtype=np.float64)
    fp64_bias = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    fp32_weights = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    initializers = [
        numpy_helper.from_array(fp64_weights, name="fp64_weights"),
        numpy_helper.from_array(fp64_bias, name="fp64_bias"),
        numpy_helper.from_array(fp32_weights, name="fp32_weights"),
    ]

    # Verify the FP64 initializers have correct data type
    assert initializers[0].data_type == TensorProto.DOUBLE
    assert initializers[1].data_type == TensorProto.DOUBLE
    assert initializers[2].data_type == TensorProto.FLOAT

    add_node = helper.make_node("Add", ["X", "fp64_weights"], ["Y"])

    graph = helper.make_graph(
        nodes=[add_node], name="fp64_test", inputs=[x], outputs=[y], initializer=initializers
    )

    model = helper.make_model(graph)
    sanitizer = GraphSanitizer(model)

    # Test the conversion
    result = sanitizer._convert_fp64_initializers()
    assert result is True

    # Verify all initializers are now FP32
    for init in sanitizer.model.graph.initializer:
        if init.name in ["fp64_weights", "fp64_bias"]:
            assert init.data_type == TensorProto.FLOAT
            # Verify data integrity
            converted_data = numpy_helper.to_array(init)
            assert converted_data.dtype == np.float32
        elif init.name == "fp32_weights":
            assert init.data_type == TensorProto.FLOAT


def test_convert_fp64_initializers_clamps_out_of_range_values():
    """Values FP32 cannot represent must be clamped, not cast to infinity."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])
    fp64_max = np.finfo(np.float64).max

    graph = helper.make_graph(
        nodes=[
            helper.make_node("Clip", ["X", "lower", "upper"], ["Y"], name="clip"),
        ],
        name="fp64_out_of_range",
        inputs=[x],
        outputs=[y],
        initializer=[
            numpy_helper.from_array(np.array([-fp64_max], np.float64), name="lower"),
            numpy_helper.from_array(np.array([fp64_max], np.float64), name="upper"),
        ],
    )
    sanitizer = GraphSanitizer(helper.make_model(graph))

    assert sanitizer._convert_fp64_initializers() is True

    fp32_max = np.finfo(np.float32).max
    converted = {
        init.name: numpy_helper.to_array(init) for init in sanitizer.model.graph.initializer
    }
    for name in ("lower", "upper"):
        assert np.all(np.isfinite(converted[name])), f"{name} was cast to infinity"
    assert converted["lower"] == -fp32_max
    assert converted["upper"] == fp32_max


def test_convert_fp64_initializers_preserves_infinity():
    """An infinity the model already held is not a value FP32 cannot represent."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3])
    # An oversized finite value alongside the infinities must not drag them down with it.
    values = np.array([np.inf, -np.inf, np.finfo(np.float64).max], dtype=np.float64)

    graph = helper.make_graph(
        nodes=[helper.make_node("Mul", ["X", "mixed"], ["Y"], name="mul")],
        name="fp64_with_infinity",
        inputs=[x],
        outputs=[y],
        initializer=[numpy_helper.from_array(values, name="mixed")],
    )
    sanitizer = GraphSanitizer(helper.make_model(graph))

    assert sanitizer._convert_fp64_initializers() is True

    converted = numpy_helper.to_array(
        next(init for init in sanitizer.model.graph.initializer if init.name == "mixed")
    )
    assert converted[0] == np.inf
    assert converted[1] == -np.inf
    assert converted[2] == np.finfo(np.float32).max


@pytest.mark.parametrize("op_type", ["Constant", "ConstantOfShape"])
def test_convert_fp64_nodes_clamps_out_of_range_values(op_type):
    """A node's FP64 value attribute must be clamped the same way an initializer is."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])
    value = numpy_helper.from_array(
        np.array([np.finfo(np.float64).max], np.float64), name="big_value"
    )

    initializer = []
    if op_type == "ConstantOfShape":
        producer = helper.make_node(
            "ConstantOfShape", ["shape"], ["big"], name="big_node", value=value
        )
        initializer.append(numpy_helper.from_array(np.array([2], dtype=np.int64), name="shape"))
    else:
        producer = helper.make_node("Constant", [], ["big"], name="big_node", value=value)

    graph = helper.make_graph(
        nodes=[producer, helper.make_node("Mul", ["X", "big"], ["Y"], name="mul")],
        name="fp64_node_out_of_range",
        inputs=[x],
        outputs=[y],
        initializer=initializer,
    )
    sanitizer = GraphSanitizer(helper.make_model(graph))

    assert sanitizer._convert_fp64_nodes() is True

    converted = next(
        numpy_helper.to_array(attr.t)
        for node in sanitizer.model.graph.node
        if node.name == "big_node"
        for attr in node.attribute
        if attr.name == "value"
    )
    assert np.all(np.isfinite(converted)), f"{op_type} value was cast to infinity"
    assert converted == np.finfo(np.float32).max


def test_convert_fp64_nodes_warning_names_the_output_tensor(caplog):
    """The clamp warning must name the Constant's output tensor, not the node.

    Regression test: the warning was built from f"{node.op_type} node {node.name}",
    which identifies the node, not the tensor whose values are out of range -- the
    same mistake _convert_fp64_initializers avoids by passing initializer.name.
    """
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])
    value = numpy_helper.from_array(
        np.array([np.finfo(np.float64).max], np.float64), name="big_value"
    )
    producer = helper.make_node("Constant", [], ["big_output"], name="big_node", value=value)

    graph = helper.make_graph(
        nodes=[producer, helper.make_node("Mul", ["X", "big_output"], ["Y"], name="mul")],
        name="fp64_node_warning_name",
        inputs=[x],
        outputs=[y],
    )
    sanitizer = GraphSanitizer(helper.make_model(graph))

    with caplog.at_level(logging.WARNING):
        assert sanitizer._convert_fp64_nodes() is True

    assert any("big_output" in record.message for record in caplog.records)
    assert not any("big_node" in record.message for record in caplog.records)


def test_convert_fp64_io_types():
    """Test conversion of FP64 input/output types to FP32."""
    # Create inputs and outputs with FP64 types
    x_fp64 = helper.make_tensor_value_info("X_fp64", TensorProto.DOUBLE, [2, 3])
    y_fp64 = helper.make_tensor_value_info("Y_fp64", TensorProto.DOUBLE, [2, 3])
    x_fp32 = helper.make_tensor_value_info("X_fp32", TensorProto.FLOAT, [2, 3])

    # Create value_info with FP64 type
    value_info_fp64 = helper.make_tensor_value_info("intermediate", TensorProto.DOUBLE, [2, 3])
    value_info_fp32 = helper.make_tensor_value_info("intermediate2", TensorProto.FLOAT, [2, 3])

    add_node = helper.make_node("Add", ["X_fp64", "X_fp32"], ["Y_fp64"])

    graph = helper.make_graph(
        nodes=[add_node],
        name="fp64_io_test",
        inputs=[x_fp64, x_fp32],
        outputs=[y_fp64],
        value_info=[value_info_fp64, value_info_fp32],
    )

    model = helper.make_model(graph)
    sanitizer = GraphSanitizer(model)

    # Test the conversion
    result = sanitizer._convert_fp64_io_types()
    assert result is True

    # Verify inputs are converted
    assert sanitizer.model.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert sanitizer.model.graph.input[1].type.tensor_type.elem_type == TensorProto.FLOAT

    # Verify outputs are converted
    assert sanitizer.model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT

    # Verify value_info are converted
    for vi in sanitizer.model.graph.value_info:
        assert vi.type.tensor_type.elem_type == TensorProto.FLOAT


def test_convert_fp64_nodes():
    """Test conversion of specific node types from FP64 to FP32."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])

    # Create FP64 constant tensor for ConstantOfShape and Constant nodes
    fp64_value = numpy_helper.from_array(np.array([1.5], dtype=np.float64))
    fp64_shape_value = numpy_helper.from_array(np.array([2.5], dtype=np.float64))

    # Create nodes that use FP64
    cast_node = helper.make_node("Cast", ["X"], ["cast_out"], to=TensorProto.DOUBLE)
    constant_node = helper.make_node("Constant", [], ["const_out"], value=fp64_value)
    constant_shape_node = helper.make_node(
        "ConstantOfShape", ["shape"], ["shape_out"], value=fp64_shape_value
    )
    add_node = helper.make_node("Add", ["cast_out", "const_out"], ["Y"])

    # Shape input for ConstantOfShape
    shape_init = numpy_helper.from_array(np.array([2, 3], dtype=np.int64), name="shape")

    graph = helper.make_graph(
        nodes=[cast_node, constant_node, constant_shape_node, add_node],
        name="fp64_nodes_test",
        inputs=[x],
        outputs=[y],
        initializer=[shape_init],
    )

    model = helper.make_model(graph)
    sanitizer = GraphSanitizer(model)

    # Test the conversion
    result = sanitizer._convert_fp64_nodes()
    assert result is True

    # Verify Cast node is converted
    cast_nodes = [n for n in sanitizer.model.graph.node if n.op_type == "Cast"]
    assert len(cast_nodes) == 1
    cast_attr = next(attr for attr in cast_nodes[0].attribute if attr.name == "to")
    assert cast_attr.i == TensorProto.FLOAT

    # Verify Constant node is converted
    constant_nodes = [n for n in sanitizer.model.graph.node if n.op_type == "Constant"]
    assert len(constant_nodes) == 1
    const_attr = next(attr for attr in constant_nodes[0].attribute if attr.name == "value")
    assert const_attr.t.data_type == TensorProto.FLOAT

    # Verify ConstantOfShape node is converted
    const_shape_nodes = [n for n in sanitizer.model.graph.node if n.op_type == "ConstantOfShape"]
    assert len(const_shape_nodes) == 1
    shape_attr = next(attr for attr in const_shape_nodes[0].attribute if attr.name == "value")
    assert shape_attr.t.data_type == TensorProto.FLOAT


def test_convert_fp64_to_fp32_integration():
    """Test the main convert_fp64_to_fp32 method with mixed FP64/FP32 content."""
    # Create a model with mixed FP64 and FP32 content
    x_fp64 = helper.make_tensor_value_info("X", TensorProto.DOUBLE, [2, 3])
    y_fp32 = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])

    # FP64 initializer
    fp64_weights = numpy_helper.from_array(
        np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float64), name="weights"
    )

    # FP64 constant value
    fp64_const_value = numpy_helper.from_array(np.array([0.5], dtype=np.float64))

    # Create nodes
    cast_node = helper.make_node("Cast", ["X"], ["cast_out"], to=TensorProto.DOUBLE)
    constant_node = helper.make_node("Constant", [], ["const_out"], value=fp64_const_value)
    add_node = helper.make_node("Add", ["cast_out", "const_out"], ["Y"])

    graph = helper.make_graph(
        nodes=[cast_node, constant_node, add_node],
        name="mixed_fp64_test",
        inputs=[x_fp64],
        outputs=[y_fp32],
        initializer=[fp64_weights],
    )

    model = helper.make_model(graph)
    sanitizer = GraphSanitizer(model)

    # Test the main conversion method
    sanitizer.convert_fp64_to_fp32()

    # Verify all FP64 content has been converted
    # Check input types
    assert sanitizer.model.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT

    # Check initializers
    for init in sanitizer.model.graph.initializer:
        assert init.data_type == TensorProto.FLOAT

    # Check Cast node
    cast_nodes = [n for n in sanitizer.model.graph.node if n.op_type == "Cast"]
    cast_attr = next(attr for attr in cast_nodes[0].attribute if attr.name == "to")
    assert cast_attr.i == TensorProto.FLOAT

    # Check Constant node
    constant_nodes = [n for n in sanitizer.model.graph.node if n.op_type == "Constant"]
    const_attr = next(attr for attr in constant_nodes[0].attribute if attr.name == "value")
    assert const_attr.t.data_type == TensorProto.FLOAT


def test_convert_fp64_no_changes_needed():
    """Test that conversion methods return False when no FP64 content exists."""
    # Create a model with only FP32 content
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])

    fp32_weights = numpy_helper.from_array(
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), name="weights"
    )
    fp32_const_value = numpy_helper.from_array(np.array([0.5], dtype=np.float32))

    cast_node = helper.make_node("Cast", ["X"], ["cast_out"], to=TensorProto.FLOAT)
    constant_node = helper.make_node("Constant", [], ["const_out"], value=fp32_const_value)
    add_node = helper.make_node("Add", ["cast_out", "const_out"], ["Y"])

    graph = helper.make_graph(
        nodes=[cast_node, constant_node, add_node],
        name="fp32_only_test",
        inputs=[x],
        outputs=[y],
        initializer=[fp32_weights],
    )

    model = helper.make_model(graph)
    sanitizer = GraphSanitizer(model)

    # Test that no conversions are needed
    assert sanitizer._convert_fp64_initializers() is False
    assert sanitizer._convert_fp64_io_types() is False
    assert sanitizer._convert_fp64_nodes() is False


def test_sanitize_large_external_initializer_metadata():
    external_data_bytes = onnx.checker.MAXIMUM_PROTOBUF + 2048
    initializer = TensorProto(
        name="weight",
        data_type=TensorProto.FLOAT,
        dims=[external_data_bytes // 4],
        data_location=TensorProto.EXTERNAL,
    )
    for key, value in (
        ("location", "weight.bin"),
        ("offset", "0"),
        ("length", str(external_data_bytes)),
    ):
        initializer.external_data.add(key=key, value=value)

    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, initializer.dims)
    identity = helper.make_node("Identity", [initializer.name], [output.name])
    graph = helper.make_graph(
        [identity], "large_external_initializer", [], [output], initializer=[initializer]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 22)])
    model.ir_version = 10
    assert model.ByteSize() < 1024

    sanitizer = GraphSanitizer(model, min_opset=22)
    sanitizer.sanitize()

    initializer = sanitizer.model.graph.initializer[0]
    assert initializer.data_location == TensorProto.EXTERNAL
    assert not initializer.raw_data
    assert {entry.key: entry.value for entry in initializer.external_data} == {
        "location": "weight.bin",
        "offset": "0",
        "length": str(external_data_bytes),
    }
    assert [node.op_type for node in sanitizer.model.graph.node] == ["Identity"]


@pytest.mark.parametrize("is_trt_plugin", [False, True])
@pytest.mark.parametrize("node_name", ["custom", ""])
def test_find_custom_nodes_uses_source_model_path(tmp_path, monkeypatch, is_trt_plugin, node_name):
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])
    standard_name = "standard" if node_name else ""
    standard_node = helper.make_node("Relu", [x.name], ["standard_out"], name=standard_name)
    custom_node = helper.make_node("CustomOp", ["standard_out"], [y.name], name=node_name)
    graph = helper.make_graph([standard_node, custom_node], "custom_graph", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 22)])
    model_path = tmp_path / "custom.onnx"
    tensor_info = {"Y": {"dtype": TensorProto.FLOAT, "shape": [1]}}
    layer_name = node_name or "node_of_Y"
    plugin_layers = [standard_name or "node_of_standard_out"]
    if is_trt_plugin:
        plugin_layers.append(layer_name)
    get_custom_layers = Mock(return_value=(plugin_layers, tensor_info))
    infer_types_shapes = Mock(return_value=model)

    monkeypatch.setattr(graphsanitizer, "TRT_PYTHON_AVAILABLE", True)
    set_trt_plugin_domain = Mock(return_value=model)
    monkeypatch.setattr(graphsanitizer, "set_trt_plugin_domain", set_trt_plugin_domain)
    monkeypatch.setattr(graphsanitizer, "get_custom_layers", get_custom_layers)
    monkeypatch.setattr(graphsanitizer, "infer_types_shapes_tensorrt", infer_types_shapes)

    sanitizer = GraphSanitizer(model, min_opset=22, onnx_path=str(model_path))
    sanitizer.find_custom_nodes()

    get_custom_layers.assert_called_once_with(str(model_path.resolve()), [])
    infer_types_shapes.assert_called_once_with(model, [], all_tensor_info=tensor_info)
    assert sanitizer.trt_plugin_ops == ({"CustomOp"} if is_trt_plugin else set())
    if is_trt_plugin:
        set_trt_plugin_domain.assert_called_once_with(model, {"CustomOp"}, keep_ort_ops=True)
    else:
        set_trt_plugin_domain.assert_not_called()
