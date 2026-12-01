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

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from _test_utils.onnx.lib_test_models import build_if_outer_scope_model
from onnx import TensorProto, helper, numpy_helper

import modelopt.onnx.autocast.utils as utils
import modelopt.onnx.utils as onnx_utils
from modelopt.onnx.autocast.convert import convert_to_f16, convert_to_mixed_precision
from modelopt.onnx.autocast.graphsanitizer import GraphSanitizer
from modelopt.onnx.autocast.logging_config import configure_logging
from modelopt.onnx.autocast.precisionconverter import PrecisionConverter

configure_logging("DEBUG")

LATEST_IR_VERSION_SUPPORTED_BY_ORT = 10


def low_precision_onnx_type(low_precision_type_str):
    return TensorProto.FLOAT16 if low_precision_type_str == "fp16" else TensorProto.BFLOAT16


def setup_mappings(
    model: onnx.ModelProto, use_standalone_type_inference: bool = False
) -> tuple[onnx.ModelProto, dict, dict, dict]:
    # Setup internal mappings
    model = onnx_utils.infer_types(model, use_standalone_type_inference)
    value_info_map, initializer_map, node_to_init_map = utils.setup_mappings(model)
    return model, value_info_map, initializer_map, node_to_init_map


####################################################################################################
# Testing with a basic GEMM->Add->Relu graph
####################################################################################################
@pytest.fixture
def simple_model():
    # Create a simple model with a GEMM->Add->Relu chain
    input_shape = [1, 5]
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape)
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3])
    gemm_init_numpy = np.random.randn(5, 3).astype(np.float32)
    add_init_numpy = np.random.randn(1, 3).astype(np.float32)
    gemm_init = numpy_helper.from_array(gemm_init_numpy, name="gemm_init")
    add_init = numpy_helper.from_array(add_init_numpy, name="add_init")
    gemm_node = helper.make_node("MatMul", ["X", "gemm_init"], ["gemm_output"], name="gemm")
    add_node = helper.make_node("Add", ["gemm_output", "add_init"], ["add_output"], name="add")
    relu_node = helper.make_node("Relu", ["add_output"], ["Y"], name="relu")
    graph = helper.make_graph(
        [gemm_node, add_node, relu_node], "model_base", [x], [y], [gemm_init, add_init]
    )
    model = helper.make_model(graph, producer_name="model_base")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)

    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    return model, value_info_map, initializer_map, node_to_init_map


@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_graph_converter_init(simple_model, use_standalone_type_inference):
    model, value_info_map, initializer_map, node_to_init_map = simple_model
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    assert converter.model == model
    assert converter.value_info_map == value_info_map
    assert converter.initializer_map == initializer_map
    assert converter.keep_io_types


def test_convert_preserves_cast_chain_graph_output(tmp_path):
    x = helper.make_tensor_value_info("in0", TensorProto.FLOAT, [2])
    y = helper.make_tensor_value_info("t2", TensorProto.FLOAT, [2])
    cast_to_float16 = helper.make_node(
        "Cast", ["in0"], ["t1"], name="cast_to_float16", to=TensorProto.FLOAT16
    )
    cast_to_float = helper.make_node(
        "Cast", ["t1"], ["t2"], name="cast_to_float", to=TensorProto.FLOAT
    )
    graph = helper.make_graph([cast_to_float16, cast_to_float], "g", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "cast_chain_output.onnx"
    onnx.save(model, model_path)

    converted_model = convert_to_mixed_precision(
        onnx_path=str(model_path), low_precision_type="fp16", providers=["cpu"]
    )

    onnx.checker.check_model(converted_model)
    output_producers = [
        node
        for node in converted_model.graph.node
        if converted_model.graph.output[0].name in node.output
    ]
    assert len(output_producers) == 1
    assert output_producers[0].op_type == "Cast"


def test_remove_same_type_graph_output_cast_with_stable_producer():
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4])
    init_weight = numpy_helper.from_array(np.random.randn(3, 4).astype(np.float32), name="weight")

    add_node = helper.make_node("Add", ["X", "weight"], ["add_out"], name="add")
    cast_node = helper.make_node("Cast", ["add_out"], ["Y"], name="cast", to=TensorProto.FLOAT)
    graph = helper.make_graph(
        [add_node, cast_node], "same_type_output_cast", [x], [y], [init_weight]
    )
    model = helper.make_model(graph, producer_name="same_type_output_cast")
    model.opset_import[0].version = 20
    model.ir_version = 10
    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
    )
    converter._remove_preexisting_casts()

    onnx.checker.check_model(converter.model)
    assert all(node.op_type != "Cast" for node in converter.model.graph.node)
    assert converter.model.graph.node[0].output[0] == "Y"


def test_deduplicate_network_output_producers_keeps_consumers_on_cast_output():
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4])
    z = helper.make_tensor_value_info("Z", TensorProto.FLOAT, [3, 4])
    init_weight = numpy_helper.from_array(np.random.randn(3, 4).astype(np.float32), name="weight")

    add_node = helper.make_node("Add", ["X", "weight"], ["Y"], name="add")
    cast_down_node = helper.make_node(
        "Cast", ["Y"], ["Y_cast_to_fp16"], name="cast_down", to=TensorProto.FLOAT16
    )
    cast_up_node = helper.make_node(
        "Cast", ["Y_cast_to_fp16"], ["Y"], name="cast_up", to=TensorProto.FLOAT
    )
    relu_node = helper.make_node("Relu", ["Y"], ["Z"], name="relu")
    graph = helper.make_graph(
        [add_node, cast_down_node, cast_up_node, relu_node],
        "duplicate_output",
        [x],
        [y, z],
        [init_weight],
    )
    model = helper.make_model(graph, producer_name="duplicate_output")
    model.opset_import[0].version = 20
    model.ir_version = 10
    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
    )
    converter._deduplicate_network_output_producers()

    onnx.checker.check_model(converter.model)
    assert converter.model.graph.node[0].output[0] == "Y_pre_cast"
    assert converter.model.graph.node[1].input[0] == "Y_pre_cast"
    assert converter.model.graph.node[2].output[0] == "Y"
    assert converter.model.graph.node[3].input[0] == "Y"


@pytest.mark.parametrize("keep_io_types", [True, False])
@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_simple_convert(
    simple_model, keep_io_types, low_precision_type, use_standalone_type_inference
):
    model, value_info_map, initializer_map, node_to_init_map = simple_model
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=keep_io_types,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # Convert add node to fp16, keep mul in fp32
    converted_model = converter.convert(
        high_precision_nodes=["gemm", "add"], low_precision_nodes=["relu"]
    )

    converted_value_info = {value.name: value for value in converted_model.graph.value_info}
    for name in ("gemm_output", "add_output"):
        shape = converted_value_info[name].type.tensor_type.shape
        assert [dim.dim_value for dim in shape.dim] == [1, 3]

    # Verify input type changed to fp16
    expected_io_type = (
        TensorProto.FLOAT if keep_io_types else low_precision_onnx_type(low_precision_type)
    )
    assert converted_model.graph.input[0].type.tensor_type.elem_type == expected_io_type
    assert converted_model.graph.output[0].type.tensor_type.elem_type == expected_io_type

    # Verify cast nodes were added in the expected locations
    assert len(converted_model.graph.node) == 5
    if keep_io_types:
        assert converted_model.graph.node[0].op_type == "MatMul"
        assert converted_model.graph.node[1].op_type == "Add"
        assert converted_model.graph.node[2].op_type == "Cast"
        assert converted_model.graph.node[3].op_type == "Relu"
        assert converted_model.graph.node[4].op_type == "Cast"
    else:
        assert converted_model.graph.node[0].op_type == "Cast"
        assert converted_model.graph.node[1].op_type == "MatMul"
        assert converted_model.graph.node[2].op_type == "Add"
        assert converted_model.graph.node[3].op_type == "Cast"
        assert converted_model.graph.node[4].op_type == "Relu"

    # Verify that the model is valid
    onnx.checker.check_model(converted_model)


@pytest.mark.parametrize("low_precision_type", ["int8", "fp8", "fp4", "fp32", "typo"])
def test_unsupported_precision_type(simple_model, low_precision_type):
    model, value_info_map, initializer_map, node_to_init_map = simple_model
    with pytest.raises(ValueError, match=f"Unsupported precision type: {low_precision_type}"):
        PrecisionConverter(
            model,
            value_info_map,
            initializer_map,
            node_to_init_map,
            keep_io_types=False,
            low_precision_type=low_precision_type,
        )


@pytest.mark.parametrize("keep_io_types", [True, False])
@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_convert_no_disabled_nodes(
    simple_model, keep_io_types, low_precision_type, use_standalone_type_inference
):
    model, value_info_map, initializer_map, node_to_init_map = simple_model
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=keep_io_types,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # Convert all nodes to fp16
    converted_model = converter.convert(
        high_precision_nodes=[], low_precision_nodes=["gemm", "add", "relu"]
    )

    # Verify input type changed to fp16
    expected_io_type = (
        TensorProto.FLOAT if keep_io_types else low_precision_onnx_type(low_precision_type)
    )
    assert converted_model.graph.input[0].type.tensor_type.elem_type == expected_io_type
    assert converted_model.graph.output[0].type.tensor_type.elem_type == expected_io_type

    # Verify cast nodes were added only for keep_io_types=True
    cast_nodes = [n for n in converted_model.graph.node if n.op_type == "Cast"]
    expected_cast_nodes = 2 if keep_io_types else 0
    assert len(cast_nodes) == expected_cast_nodes

    # Verify that the model is valid
    onnx.checker.check_model(converted_model)


@pytest.mark.parametrize("keep_io_types", [True, False])
@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_get_tensors_to_cast(
    simple_model, keep_io_types, low_precision_type, use_standalone_type_inference
):
    model, value_info_map, initializer_map, node_to_init_map = simple_model
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=keep_io_types,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # Test when relu node is in low precision
    cast_down, cast_up, _ = converter._get_tensors_to_cast(["relu"])
    assert "add_output" in cast_down  # Input to relu should be cast down
    assert "Y" in cast_up  # Output of relu should be cast up
    if not keep_io_types:
        assert (
            "X" in cast_up
        )  # Input to gemm should be cast up, because network input are converted to FP16

    # Test when add node is in low precision
    cast_down, cast_up, _ = converter._get_tensors_to_cast(["add"])
    assert "gemm_output" in cast_down  # Input to add should be cast down
    assert "add_init" not in cast_down  # Initializer should not be in cast list
    assert "add_output" in cast_up  # Output of add should be cast up


@pytest.mark.parametrize("keep_io_types", [True, False])
@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_keep_io_names(
    simple_model, keep_io_types, low_precision_type, use_standalone_type_inference
):
    model, value_info_map, initializer_map, node_to_init_map = simple_model
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=keep_io_types,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # Convert all nodes to low precision
    converted_model = converter.convert(
        high_precision_nodes=["gemm", "add"], low_precision_nodes=["relu"]
    )

    # Verify that the input and output names are the same as in the original model
    for i in range(len(model.graph.input)):
        assert converted_model.graph.input[i].name == model.graph.input[i].name
    for i in range(len(model.graph.output)):
        assert converted_model.graph.output[i].name == model.graph.output[i].name


####################################################################################################
# Graph with multiple consumers for a single input and multiple consumers for a single initializer
####################################################################################################
@pytest.fixture
def model_with_multiple_consumers():
    # Create a model where a single input and a single initializer are consumed by multiple nodes
    input_shape = [1, 5]
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, input_shape)
    y1 = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [1, 3])
    y2 = helper.make_tensor_value_info("Y2", TensorProto.FLOAT, [1, 3])
    y3 = helper.make_tensor_value_info("Y3", TensorProto.FLOAT, [1, 3])

    # Create initializers
    gemm1_init_numpy = np.random.randn(5, 3).astype(np.float32)
    add_init_numpy = np.random.randn(1, 3).astype(np.float32)
    gemm2_init_numpy = np.random.randn(5, 3).astype(np.float32)
    gemm1_init = numpy_helper.from_array(gemm1_init_numpy, name="gemm1_init")
    add_init = numpy_helper.from_array(add_init_numpy, name="add_init")
    gemm2_init = numpy_helper.from_array(gemm2_init_numpy, name="gemm2_init")

    # Create nodes where X is used by both gemm1 and gemm2
    gemm1_node = helper.make_node("MatMul", ["X", "gemm1_init"], ["gemm1_output"], name="gemm1")
    gemm2_node = helper.make_node("MatMul", ["X", "gemm2_init"], ["gemm2_output"], name="gemm2")
    add1_node = helper.make_node("Add", ["gemm1_output", "add_init"], ["Y1"], name="add1")
    add2_node = helper.make_node("Add", ["gemm2_output", "add_init"], ["Y2"], name="add2")
    add3_node = helper.make_node("Add", ["gemm1_output", "add_init"], ["Y3"], name="add3")

    graph = helper.make_graph(
        [gemm1_node, gemm2_node, add1_node, add2_node, add3_node],
        "model_multi_consumer",
        [x],
        [y1, y2, y3],
        [gemm1_init, add_init, gemm2_init],
    )
    model = helper.make_model(graph, producer_name="model_multi_consumer")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)

    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    return model, value_info_map, initializer_map, node_to_init_map


@pytest.mark.parametrize("keep_io_types", [True, False])
@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_convert_with_multiple_consumers(
    model_with_multiple_consumers, keep_io_types, low_precision_type, use_standalone_type_inference
):
    model, value_info_map, initializer_map, node_to_init_map = model_with_multiple_consumers
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=keep_io_types,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # Only gemm1 and add1 are converted to fp32, gemm2 and add2 are fp16
    converted_model = converter.convert(
        high_precision_nodes=["gemm1", "add1"], low_precision_nodes=["gemm2", "add2"]
    )

    # Verify input type changed to low precision according to keep_io_types
    expected_input_type = (
        TensorProto.FLOAT if keep_io_types else low_precision_onnx_type(low_precision_type)
    )
    assert converted_model.graph.input[0].type.tensor_type.elem_type == expected_input_type

    # Verify cast nodes were added
    cast_nodes = [n for n in converted_model.graph.node if n.op_type == "Cast"]
    assert len(cast_nodes) > 0

    # Verify that the model is valid
    onnx.checker.check_model(converted_model)


@pytest.mark.parametrize("keep_io_types", [True, False])
@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_get_tensors_to_cast_multiple_consumers(
    model_with_multiple_consumers, keep_io_types, low_precision_type, use_standalone_type_inference
):
    model, value_info_map, initializer_map, node_to_init_map = model_with_multiple_consumers
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=keep_io_types,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # Test when gemm2 and add1 nodes are in low precision
    cast_down, cast_up, _ = converter._get_tensors_to_cast(["gemm2", "add1"])
    assert "X" in cast_down  # Input to gemm2 should be cast down
    assert "gemm2_output" in cast_up  # Output of gemm2 should be cast up
    assert "Y1" in cast_up  # Output of add1 should be cast up

    # Test when all nodes except gemm1 are in low precision
    cast_down, cast_up, _ = converter._get_tensors_to_cast(["gemm2", "add1", "add2"])
    assert "gemm1_output" in cast_down  # Input to gemm2 should be cast down
    assert "Y1" in cast_up  # Output of add1 should be cast up
    assert "Y2" in cast_up  # Output of add2 should be cast up


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_convert_initializers(
    model_with_multiple_consumers, low_precision_type, use_standalone_type_inference
):
    model, value_info_map, initializer_map, node_to_init_map = model_with_multiple_consumers
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # Test successful cast, add1 and add2 share add_init and operate in different precisions
    add1_node = next(n for n in converter.model.graph.node if n.name == "add1")
    add2_node = next(n for n in converter.model.graph.node if n.name == "add2")
    add3_node = next(n for n in converter.model.graph.node if n.name == "add3")
    assert add1_node.input[1] == add2_node.input[1] == add3_node.input[1]

    converter._convert_initializers(
        low_precision_nodes=["add1"], high_precision_nodes=["add2", "add3"]
    )

    assert add1_node.input[1] != add2_node.input[1]  # add1 and add2 have different initializers
    assert add2_node.input[1] == add3_node.input[1]  # add2 and add3 share the same initializer
    init_names = [init.name for init in converter.model.graph.initializer]
    assert len(init_names) == len(set(init_names))  # no duplicate initializers
    assert "add_init" in init_names
    assert f"add_init_{low_precision_type}" in init_names

    # Test successful cast, add1, add2, add3 share add_init.and all operate in FP16
    converter2 = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    add1_node = next(n for n in converter2.model.graph.node if n.name == "add1")
    add2_node = next(n for n in converter2.model.graph.node if n.name == "add2")
    add3_node = next(n for n in converter2.model.graph.node if n.name == "add3")
    assert add1_node.input[1] == add2_node.input[1] == add3_node.input[1]

    converter2._convert_initializers(
        low_precision_nodes=["add1", "add2", "add3"], high_precision_nodes=[]
    )

    assert add1_node.input[1] == add2_node.input[1] == add3_node.input[1]
    init_names = [init.name for init in converter2.model.graph.initializer]
    assert len(init_names) == len(set(init_names))  # no duplicate initializers
    assert "add_init" in init_names
    assert f"add_init_{low_precision_type}" not in init_names

    # Test successful cast, add1 and add2 share add_init and both operate in FP16, 'add3' is kept in FP32
    converter3 = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    add1_node = next(n for n in converter3.model.graph.node if n.name == "add1")
    add2_node = next(n for n in converter3.model.graph.node if n.name == "add2")
    add3_node = next(n for n in converter3.model.graph.node if n.name == "add3")
    assert add1_node.input[1] == add2_node.input[1] == add3_node.input[1]

    converter3._convert_initializers(
        low_precision_nodes=["add1", "add2"], high_precision_nodes=["add3"]
    )

    assert (
        add1_node.input[1] == add2_node.input[1]
    )  # after cast, add1 and add2 have the same initializer
    assert add1_node.input[1] != add3_node.input[1]  # add1 and add3 have different initializers
    init_names = [init.name for init in converter3.model.graph.initializer]
    assert len(init_names) == len(set(init_names))  # no duplicate initializers
    assert "add_init" in init_names
    assert f"add_init_{low_precision_type}" in init_names


@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_clamping_fp16_initializers_out_of_range(
    model_with_multiple_consumers, use_standalone_type_inference
):
    model, value_info_map, initializer_map, node_to_init_map = model_with_multiple_consumers

    # Initializer is out of FP16 range, node is converted to FP16
    add_init_out_of_range = np.array([[-70000.0, 70000.0]], dtype=np.float32)
    add_init = numpy_helper.from_array(add_init_out_of_range, name="add_init")
    model.graph.initializer[1].CopyFrom(add_init)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converter._convert_initializers(low_precision_nodes=["add1", "add2"], high_precision_nodes=[])

    # Verify initializer is clamped
    add_init_converted = [
        init for init in converter.model.graph.initializer if init.name == "add_init"
    ]
    assert len(add_init_converted) == 1
    add_init_converted_array = numpy_helper.to_array(add_init_converted[0])
    assert add_init_converted_array.dtype == np.float16
    assert add_init_converted_array.shape == (1, 2)
    assert add_init_converted_array[0, 0] == np.finfo(np.float16).min
    assert add_init_converted_array[0, 1] == np.finfo(np.float16).max

    # Initializer is out of FP16 range, node is kept in FP32
    converter2 = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converter2._convert_initializers(low_precision_nodes=[], high_precision_nodes=["add1", "add2"])

    # Verify initializer is not clamped
    add_init_converted = [
        init for init in converter2.model.graph.initializer if init.name == "add_init"
    ]
    assert len(add_init_converted) == 1
    add_init_converted_array = numpy_helper.to_array(add_init_converted[0])
    assert add_init_converted_array.dtype == np.float32
    assert add_init_converted_array.shape == (1, 2)
    assert np.all(add_init_converted_array == add_init_out_of_range)

    # Initializer is out of FP16 range, one consumer is converted to FP16, the other is kept in FP32
    converter3 = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converter3._convert_initializers(low_precision_nodes=["add1"], high_precision_nodes=["add2"])

    # Verify initializer is duplicated, and the FP16 copy is clamped
    add_init_fp16 = [
        init for init in converter3.model.graph.initializer if init.name == "add_init_fp16"
    ]
    add_init_fp32 = [init for init in converter3.model.graph.initializer if init.name == "add_init"]
    assert len(add_init_fp16) == 1
    assert len(add_init_fp32) == 1
    add_init_fp16_array = numpy_helper.to_array(add_init_fp16[0])
    add_init_fp32_array = numpy_helper.to_array(add_init_fp32[0])
    assert add_init_fp16_array.dtype == np.float16
    assert add_init_fp32_array.dtype == np.float32
    assert np.all(
        add_init_fp16_array
        == np.asarray([np.finfo(np.float16).min, np.finfo(np.float16).max], dtype=np.float16)
    )
    assert np.all(add_init_fp32_array == add_init_out_of_range)


@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_underflowing_fp16_initializers_keep_their_sign(
    model_with_multiple_consumers, use_standalone_type_inference
):
    """A value too small for FP16 is replaced by the smallest subnormal of the same sign."""
    model, value_info_map, initializer_map, node_to_init_map = model_with_multiple_consumers

    smallest = np.finfo(np.float16).smallest_subnormal
    add_init_underflow = np.array([[-1e-10, 1e-10]], dtype=np.float32)
    model.graph.initializer[1].CopyFrom(
        numpy_helper.from_array(add_init_underflow, name="add_init")
    )

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converter._convert_initializers(low_precision_nodes=["add1", "add2"], high_precision_nodes=[])

    converted = next(
        numpy_helper.to_array(init)
        for init in converter.model.graph.initializer
        if init.name == "add_init"
    )
    assert converted.dtype == np.float16
    assert converted[0, 0] == -smallest, "a negative value must not come back positive"
    assert converted[0, 1] == smallest


@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_bf16_no_clamping_initializers_out_of_range(
    model_with_multiple_consumers, use_standalone_type_inference
):
    model, value_info_map, initializer_map, node_to_init_map = model_with_multiple_consumers

    # Initializer is out of FP16 range, but that does not affect BF16 conversion
    add_init_out_of_range = np.array([[2 << 16, 2 << 17]], dtype=np.float32)
    add_init = numpy_helper.from_array(add_init_out_of_range, name="add_init")
    model.graph.initializer[1].CopyFrom(add_init)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        low_precision_type="bf16",
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converter._convert_initializers(low_precision_nodes=["add1", "add2"], high_precision_nodes=[])

    # Verify initializer is not clamped
    add_init_converted = [
        init for init in converter.model.graph.initializer if init.name == "add_init"
    ]
    assert len(add_init_converted) == 1
    add_init_converted_array = onnx_utils.read_f16_tensor_as_fp32(add_init_converted[0])
    print(add_init_out_of_range)
    print(add_init_converted_array)
    assert add_init_converted_array.shape == (1, 2)
    assert np.all(add_init_converted_array == add_init_out_of_range)


@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_bf16_conversion_accepts_fp16_initializer(use_standalone_type_inference):
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [2])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [2])
    weight = numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float16), "weight")
    add = helper.make_node("Add", ["X", "weight"], ["Y"], name="add")
    graph = helper.make_graph([add], "fp16_init", [x], [y], initializer=[weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = LATEST_IR_VERSION_SUPPORTED_BY_ORT
    onnx.checker.check_model(model)

    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(
        model, use_standalone_type_inference
    )
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        low_precision_type="bf16",
        use_standalone_type_inference=use_standalone_type_inference,
    )

    converted_model = converter.convert(high_precision_nodes=[], low_precision_nodes=["add"])

    converted_weight = next(
        init for init in converted_model.graph.initializer if init.name == "weight"
    )
    assert converted_weight.data_type == TensorProto.BFLOAT16
    assert converted_model.graph.output[0].type.tensor_type.elem_type == TensorProto.BFLOAT16
    np.testing.assert_allclose(
        onnx_utils.read_f16_tensor_as_fp32(converted_weight),
        np.array([1.0, 2.0], dtype=np.float32),
    )


####################################################################################################
# Testing with dynamic shapes, since shape_inference invoked in PrecisionConverter
####################################################################################################
@pytest.fixture
def model_with_dynamic_shapes():
    # Create inputs with different dynamic shapes
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 4])  # Dynamic batch size
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [8, None])  # Dynamic second dimension
    z = helper.make_tensor_value_info("Z", TensorProto.FLOAT, [8, 4])  # Output shape

    # Create initializers
    weight = np.random.randn(4, 8).astype(np.float32)
    bias = np.random.randn(8).astype(np.float32)
    weight_init = numpy_helper.from_array(weight, name="weight")
    bias_init = numpy_helper.from_array(bias, name="bias")

    # Create nodes with shape-changing operations
    matmul_node = helper.make_node("MatMul", ["X", "weight"], ["matmul_out"], name="matmul")
    transpose_node = helper.make_node("Transpose", ["Y"], ["transpose_out"], name="transpose")
    concat_node = helper.make_node(
        "Concat", ["matmul_out", "transpose_out"], ["concat_out"], name="concat1", axis=0
    )
    size_y = helper.make_node("Size", ["concat_out"], ["total_size"], name="size")
    const_4 = numpy_helper.from_array(np.array([4], dtype=np.int64), name="const_4")
    first_dim = helper.make_node("Div", ["total_size", "const_4"], ["first_dim"], name="div")
    concat_dims_node = helper.make_node(
        "Concat", ["first_dim", "const_4"], ["final_shape"], name="concat2", axis=0
    )
    reshape_node = helper.make_node("Reshape", ["concat_out", "final_shape"], ["Z"], name="reshape")

    # Create graph and model
    graph = helper.make_graph(
        [
            matmul_node,
            transpose_node,
            concat_node,
            size_y,
            first_dim,
            concat_dims_node,
            reshape_node,
        ],
        "model_dynamic",
        [x, y],
        [z],
        [weight_init, bias_init, const_4],
    )
    model = helper.make_model(graph, producer_name="model_dynamic")
    model.opset_import[0].version = 20
    model.ir_version = 10
    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    return model, value_info_map, initializer_map, node_to_init_map


@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_dynamic_model_conversion(model_with_dynamic_shapes, use_standalone_type_inference):
    model, value_info_map, initializer_map, node_to_init_map = model_with_dynamic_shapes

    # Test mixed precision conversion
    converter2 = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    high_precision_nodes = ["matmul"]
    low_precision_nodes = ["transpose", "concat1", "size", "div", "concat2", "reshape"]

    converted_model = converter2.convert(high_precision_nodes, low_precision_nodes)
    # Verify model is valid
    onnx.checker.check_model(converted_model)


####################################################################################################
# Cast cleanup logic
####################################################################################################
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_cast_output_pattern(use_standalone_type_inference):
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4])
    y1 = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [3, 4])
    y2 = helper.make_tensor_value_info("Y2", TensorProto.FLOAT, [3, 4])

    init_weight = numpy_helper.from_array(np.random.randn(3, 4).astype(np.float32), name="weight")

    node1 = helper.make_node("Add", ["X", "weight"], ["Y1"], name="node1")
    node2 = helper.make_node("Reciprocal", ["Y1"], ["Y2"], name="node2")

    graph = helper.make_graph(
        [node1, node2],
        "model_output_cast",
        [x],
        [y1, y2],
        [init_weight],
    )
    model = helper.make_model(graph, producer_name="model_double_cast")
    model.opset_import[0].version = 20
    model.ir_version = 10
    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # Setting all nodes to FP16 means that the final graph should have no cast nodes
    converted_model = converter.convert(
        high_precision_nodes=[], low_precision_nodes=["node1", "node2"]
    )

    # Verify all cast nodes were removed
    cast_nodes = [n for n in converted_model.graph.node if n.op_type == "Cast"]
    assert len(cast_nodes) == 0
    assert len(converted_model.graph.node) == 2
    # Verify that the output names are the same as in the original model
    for i in range(len(model.graph.output)):
        assert converted_model.graph.output[i].name == model.graph.output[i].name


@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_cast_output_pattern_mixed_precision(use_standalone_type_inference):
    x1 = helper.make_tensor_value_info("X1", TensorProto.FLOAT, [3, 4])
    x2 = helper.make_tensor_value_info("X2", TensorProto.FLOAT, [3, 4])
    y0 = helper.make_tensor_value_info("Y0", TensorProto.FLOAT, [3, 4])
    y1 = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [3, 4])
    y2 = helper.make_tensor_value_info("Y2", TensorProto.FLOAT, [3, 4])

    init_weight = numpy_helper.from_array(np.random.randn(3, 4).astype(np.float32), name="weight")

    node0 = helper.make_node("Add", ["X1", "weight"], ["Y0"], name="node0")
    node1 = helper.make_node("Mul", ["X2", "Y0"], ["Y1"], name="node1")
    node2 = helper.make_node("Div", ["X2", "Y0"], ["Y2"], name="node2")

    graph = helper.make_graph(
        [node0, node1, node2],
        "model_output_cast",
        [x1, x2],
        [y0, y1, y2],
        [init_weight],
    )
    model = helper.make_model(graph, producer_name="model_double_cast")
    model.opset_import[0].version = 20
    model.ir_version = 10
    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # Network output Y0 has two consumers, one is FP16 and the other is FP32
    converted_model = converter.convert(
        high_precision_nodes=["node0", "node2"], low_precision_nodes=["node1"]
    )

    # Verify that the output names are the same as in the original model
    for i in range(len(model.graph.output)):
        assert converted_model.graph.output[i].name == model.graph.output[i].name


@pytest.mark.parametrize("keep_io_types", [True, False])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_chain_of_casts_pattern(keep_io_types, use_standalone_type_inference):
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 4])

    init_weight = numpy_helper.from_array(np.random.randn(3, 4).astype(np.float32), name="weight")
    cast1_node = helper.make_node("Cast", ["X"], ["cast1_out"], name="cast1", to=TensorProto.FLOAT)
    cast2_node = helper.make_node(
        "Cast", ["cast1_out"], ["cast2_out"], name="cast2", to=TensorProto.FLOAT
    )
    cast3_node = helper.make_node(
        "Cast", ["cast2_out"], ["cast3_out"], name="cast3", to=TensorProto.FLOAT
    )
    cast4_node = helper.make_node(
        "Cast", ["cast3_out"], ["cast4_out"], name="cast4", to=TensorProto.FLOAT
    )
    add_node = helper.make_node("Add", ["cast4_out", "weight"], ["add_out"], name="add")
    cast5_node = helper.make_node(
        "Cast", ["add_out"], ["cast5_out"], name="cast5", to=TensorProto.FLOAT16
    )
    cast6_node = helper.make_node(
        "Cast", ["cast5_out"], ["cast6_out"], name="cast6", to=TensorProto.FLOAT16
    )
    cast7_node = helper.make_node(
        "Cast", ["cast6_out"], ["cast7_out"], name="cast7", to=TensorProto.FLOAT16
    )
    cast8_node = helper.make_node(
        "Cast", ["cast7_out"], ["Y"], name="cast8", to=TensorProto.FLOAT16
    )

    graph = helper.make_graph(
        [
            cast1_node,
            cast2_node,
            cast3_node,
            cast4_node,
            add_node,
            cast5_node,
            cast6_node,
            cast7_node,
            cast8_node,
        ],
        "model_cast_chain",
        [x],
        [y],
        [init_weight],
    )
    model = helper.make_model(graph, producer_name="model_cast_chain")
    model.opset_import[0].version = 20
    model.ir_version = 10
    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=keep_io_types,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converter.convert(high_precision_nodes=["add"], low_precision_nodes=[])

    # Verify cast chain was removed
    cast_nodes = [n for n in converter.model.graph.node if n.op_type == "Cast"]
    expected_cast_nodes = 0 if keep_io_types else 2
    assert len(cast_nodes) == expected_cast_nodes


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_existing_low_precision_output(low_precision_type, use_standalone_type_inference):
    # Create a simple model with FP16 output
    x = helper.make_tensor_value_info("X", low_precision_onnx_type(low_precision_type), [3, 4])
    y = helper.make_tensor_value_info("Y", low_precision_onnx_type(low_precision_type), [3, 4])
    add_node = helper.make_node("Add", ["X", "X"], ["Y"], name="add")
    graph = helper.make_graph([add_node], "model_add", [x], [y], [])
    model = helper.make_model(graph, producer_name="model_add")
    model.opset_import[0].version = 20
    model.ir_version = 10

    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converter.convert(high_precision_nodes=["add"], low_precision_nodes=[])

    assert len(converter.model.graph.node) == 3
    assert converter.model.graph.node[0].op_type == "Cast"
    assert converter.model.graph.node[1].op_type == "Add"
    assert converter.model.graph.node[2].op_type == "Cast"

    # check that the I/O remains in low precision
    assert converter.model.graph.input[0].type.tensor_type.elem_type == low_precision_onnx_type(
        low_precision_type
    )
    assert converter.model.graph.output[0].type.tensor_type.elem_type == low_precision_onnx_type(
        low_precision_type
    )


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_output_cast_output_pattern(low_precision_type, use_standalone_type_inference):
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4])
    y1 = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [3, 4])
    y2 = helper.make_tensor_value_info("Y2", low_precision_onnx_type(low_precision_type), [3, 4])

    init_weight = numpy_helper.from_array(np.random.randn(3, 4).astype(np.float32), name="weight")

    cast_to = low_precision_onnx_type(low_precision_type)
    add_node = helper.make_node("Add", ["X", "weight"], ["Y1"], name="add")
    cast_node = helper.make_node("Cast", ["Y1"], ["Y2"], name="cast", to=cast_to)

    graph = helper.make_graph(
        [add_node, cast_node],
        "model_output_cast_output",
        [x],
        [y1, y2],
        [init_weight],
    )
    model = helper.make_model(graph, producer_name="model_output_cast_output")
    model.opset_import[0].version = 20
    model.ir_version = 10
    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # Setting nodes precision to match I/O type means that the final graph should have no cast nodes
    converted_model = converter.convert(high_precision_nodes=["add"], low_precision_nodes=[])

    assert len(converted_model.graph.node) == 2
    assert converted_model.graph.node[0].op_type == "Add"
    assert converted_model.graph.node[1].op_type == "Cast"

    y1_out = next(y for y in converted_model.graph.output if y.name == "Y1")
    y2_out = next(y for y in converted_model.graph.output if y.name == "Y2")
    assert y1_out.type.tensor_type.elem_type == TensorProto.FLOAT
    assert y2_out.type.tensor_type.elem_type == low_precision_onnx_type(low_precision_type)


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_cast_output_keep_io_types_pattern(low_precision_type, use_standalone_type_inference):
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4])
    y1 = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [3, 4])
    y2 = helper.make_tensor_value_info("Y2", TensorProto.FLOAT, [3, 4])

    init_weight = numpy_helper.from_array(np.random.randn(3, 4).astype(np.float32), name="weight")

    add1_node = helper.make_node("Add", ["X", "weight"], ["Y1"], name="add1")
    add2_node = helper.make_node("Add", ["Y1", "weight"], ["Y2"], name="add2")
    graph = helper.make_graph(
        [add1_node, add2_node],
        "model_cast_output_keep_io_types",
        [x],
        [y1, y2],
        [init_weight],
    )
    model = helper.make_model(graph, producer_name="model_cast_output_keep_io_types")
    model.opset_import[0].version = 20
    model.ir_version = 10
    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converter.convert(high_precision_nodes=[], low_precision_nodes=["add1", "add2"])

    # Outputs should be FP32
    assert converter.model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert converter.model.graph.output[1].type.tensor_type.elem_type == TensorProto.FLOAT


@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_unsupported_op_types_model(use_standalone_type_inference):
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3, 4])
    roi = helper.make_tensor_value_info("roi", TensorProto.FLOAT, [3, 4])
    scales = helper.make_tensor_value_info("scales", TensorProto.FLOAT, [4])
    boxes = helper.make_tensor_value_info("boxes", TensorProto.FLOAT, [3, 4, 4])
    scores = helper.make_tensor_value_info("scores", TensorProto.FLOAT, [3, 4])
    celu_out = helper.make_tensor_value_info("celu_out", TensorProto.FLOAT, [3, 4])
    resize_out = helper.make_tensor_value_info("resize_out", TensorProto.FLOAT, [3, 4])
    nms_out = helper.make_tensor_value_info("nms_out", TensorProto.INT64, [-1, 3])

    node1 = helper.make_node("Celu", ["X"], ["celu_out"], name="celu")
    node2 = helper.make_node("Resize", ["X", "roi", "scales"], ["resize_out"], name="resize")
    node3 = helper.make_node("NonMaxSuppression", ["boxes", "scores"], ["nms_out"], name="nms")
    graph = helper.make_graph(
        [node1, node2, node3],
        "model_celu",
        [x, roi, scales, boxes, scores],
        [celu_out, resize_out, nms_out],
        [],
    )
    model = helper.make_model(graph, producer_name="model_celu")
    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converter.convert(high_precision_nodes=[], low_precision_nodes=["celu", "resize", "nms"])
    onnx.checker.check_model(converter.model)


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("empty_tensor_target", ["low_precision", "high_precision"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_empty_tensor_handling(
    low_precision_type, empty_tensor_target, use_standalone_type_inference
):
    """Test empty tensor handling for both low and high precision node targets."""
    # Create model with empty float tensor from Constant layer
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2])

    # Create Constant node that outputs empty float tensor
    empty_tensor = np.array([], dtype=np.float32)  # Empty float array
    constant_node = helper.make_node(
        "Constant",
        [],
        ["empty_tensor"],
        name="constant_empty",
        value=numpy_helper.from_array(empty_tensor, name="empty_value"),
    )

    # Use empty tensor in Concat operation (concatenating with itself effectively)
    concat_node = helper.make_node(
        "Concat", ["X", "empty_tensor"], ["concat_output"], name="concat", axis=0
    )
    relu_node = helper.make_node("Relu", ["concat_output"], ["Y"], name="relu")

    graph = helper.make_graph(
        [constant_node, concat_node, relu_node], "model_empty_tensor", [x], [y], []
    )
    model = helper.make_model(graph, producer_name="model_empty_tensor")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)

    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # Test empty tensor detection
    assert converter._is_empty_tensor("empty_tensor")
    assert not converter._is_empty_tensor("X")

    # Convert based on target
    if empty_tensor_target == "low_precision":
        converted_model = converter.convert(
            high_precision_nodes=["relu"], low_precision_nodes=["concat"]
        )
    else:
        converted_model = converter.convert(
            high_precision_nodes=["concat"], low_precision_nodes=["relu"]
        )

    # Verify model is valid and empty tensor type is updated in value_info
    onnx.checker.check_model(converted_model)
    empty_tensor_info = next(
        vi for vi in converted_model.graph.value_info if vi.name == "empty_tensor"
    )
    expected_type = (
        low_precision_onnx_type(low_precision_type)
        if empty_tensor_target == "low_precision"
        else TensorProto.FLOAT
    )
    assert empty_tensor_info.type.tensor_type.elem_type == expected_type


####################################################################################################
# Graph with an empty tensor (a dimension of size 0) as a network input
####################################################################################################
@pytest.fixture
def model_with_empty_network_input():
    # Concat(X[2, 1], X_empty[2, 0]) -> Relu -> Y[2, 1] along axis=1, mirroring the bug's empty-input Concat.
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 1])
    x_empty = helper.make_tensor_value_info("X_empty", TensorProto.FLOAT, [2, 0])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 1])

    concat_node = helper.make_node(
        "Concat", ["X", "X_empty"], ["concat_output"], name="concat", axis=1
    )
    relu_node = helper.make_node("Relu", ["concat_output"], ["Y"], name="relu")

    graph = helper.make_graph([concat_node, relu_node], "model_empty_input", [x, x_empty], [y], [])
    model = helper.make_model(graph, producer_name="model_empty_input")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)

    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    return model, value_info_map, initializer_map, node_to_init_map


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_empty_tensor_network_input_keep_io_types(
    model_with_empty_network_input, low_precision_type, use_standalone_type_inference
):
    """Empty network I/O tensors must keep their type when keep_io_types=True (nvbug 6058870).

    An empty tensor consumed by a low-precision node used to be "fake-cast" (retyped in place).
    Because setup_mappings aliases the graph.input ValueInfoProto, this silently changed the
    network input's type to the low precision type, breaking the keep_io_types contract and
    failing the sanity check. A real Cast must be inserted instead.
    """
    model, value_info_map, initializer_map, node_to_init_map = model_with_empty_network_input
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    assert converter._is_empty_tensor("X_empty")

    converted_model = converter.convert(
        high_precision_nodes=["relu"], low_precision_nodes=["concat"]
    )

    onnx.checker.check_model(converted_model)
    # The empty network input (and all I/O) must remain FP32 - this is the regression guard.
    for io in list(converted_model.graph.input) + list(converted_model.graph.output):
        assert io.type.tensor_type.elem_type == TensorProto.FLOAT, (
            f"I/O tensor {io.name} type changed despite keep_io_types=True"
        )
    # A real Cast must bridge the empty input to the low-precision Concat (not a metadata-only retype).
    cast_consumers = [
        n for n in converted_model.graph.node if n.op_type == "Cast" and "X_empty" in n.input
    ]
    assert len(cast_consumers) == 1
    assert onnx_utils.get_cast_to_type(cast_consumers[0]) == low_precision_onnx_type(
        low_precision_type
    )


@pytest.fixture
def model_with_constant_cast_patterns():
    """Create a model with constant->cast patterns for testing folding logic."""
    # Create inputs and outputs
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])

    # Create constant values with different data types
    fp32_scalar = np.array(2.5, dtype=np.float32)  # 0-dimensional tensor
    fp32_array = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

    # Create constant nodes
    const_scalar = helper.make_node(
        "Constant",
        [],
        ["const_scalar"],
        name="const_scalar",
        value=numpy_helper.from_array(fp32_scalar, name="scalar_value"),
    )

    const_array = helper.make_node(
        "Constant",
        [],
        ["const_array"],
        name="const_array",
        value=numpy_helper.from_array(fp32_array, name="array_value"),
    )
    # Create consumer nodes
    add1 = helper.make_node("Add", ["X", "const_scalar"], ["add1_out"], name="add1")
    add2 = helper.make_node("Add", ["X", "const_array"], ["add2_out"], name="add2")

    # Create output node
    mean = helper.make_node("Mean", ["add1_out", "add2_out"], ["Y"], name="mean")

    graph = helper.make_graph(
        [
            const_scalar,
            const_array,
            add1,
            add2,
            mean,
        ],
        "model_constant_cast_patterns",
        [x],
        [y],
        [],
    )

    model = helper.make_model(graph, producer_name="model_constant_cast_patterns")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)

    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    return model, value_info_map, initializer_map, node_to_init_map


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_constant_cast_folding(
    model_with_constant_cast_patterns, low_precision_type, use_standalone_type_inference
):
    """Test constant->cast folding as part of the full conversion process."""
    model, value_info_map, initializer_map, node_to_init_map = model_with_constant_cast_patterns

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # Convert with some nodes in low precision to trigger cast insertion
    converted_model = converter.convert(
        high_precision_nodes=["add3"],
        low_precision_nodes=["add1", "add2", "mean"],
    )

    # Verify the model is valid
    onnx.checker.check_model(converted_model)

    # Check Constant nodes are converted to low precision
    const_scalar = next(
        n
        for n in converted_model.graph.node
        if n.op_type == "Constant" and n.name == "const_scalar"
    )
    const_array = next(
        n for n in converted_model.graph.node if n.op_type == "Constant" and n.name == "const_array"
    )
    assert const_scalar.attribute[0].t.data_type == low_precision_onnx_type(low_precision_type)
    assert const_array.attribute[0].t.data_type == low_precision_onnx_type(low_precision_type)

    # Check that the constant nodes are consumed directly by the Add nodes
    assert len(onnx_utils.get_consumer_nodes(converted_model, "const_scalar")) == 1
    assert onnx_utils.get_consumer_nodes(converted_model, "const_scalar")[0].op_type == "Add"
    assert len(onnx_utils.get_consumer_nodes(converted_model, "const_array")) == 1
    assert onnx_utils.get_consumer_nodes(converted_model, "const_array")[0].op_type == "Add"


@pytest.fixture
def model_with_multiple_output_node_casted_to_output():
    """Create a model with a Cast node connecting a consumer with multiple outputs to a graph output."""
    # Create inputs and outputs
    x1 = helper.make_tensor_value_info("X1", TensorProto.FLOAT, [1, 2, 16, 16])
    x2 = helper.make_tensor_value_info("X2", TensorProto.FLOAT, [1, 3, 16, 16])
    x3 = helper.make_tensor_value_info("X3", TensorProto.FLOAT, [1, 4, 16, 16])
    y1 = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [1, 5, 16, 16])
    y2 = helper.make_tensor_value_info("Y2", TensorProto.FLOAT, [1, 9, 16, 16])

    # Create computation nodes
    concat_1_node = helper.make_node(
        "Concat",
        ["X1", "X2"],
        ["concat_1_out"],
        name="concat_1",
        axis=1,
    )
    concat_2_node = helper.make_node(
        "Concat",
        ["concat_1_out", "X3"],
        ["Y2"],
        name="concat_2",
        axis=1,
    )

    # Create a Cast node between 'concat_1' and the graph output
    cast_node = helper.make_node(
        "Cast",
        ["concat_1_out"],
        ["Y1"],
        name="cast_0",
        to=TensorProto.FLOAT,
    )

    graph = helper.make_graph(
        [concat_1_node, concat_2_node, cast_node],
        "model_with_multiple_output_node_casted_to_output",
        [x1, x2, x3],
        [y1, y2],
        [],
    )

    model = helper.make_model(
        graph, producer_name="model_with_multiple_output_node_casted_to_output"
    )
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)

    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    return model, value_info_map, initializer_map, node_to_init_map


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_multiple_output_node_casted_to_output(
    model_with_multiple_output_node_casted_to_output,
    low_precision_type,
    use_standalone_type_inference,
):
    model, value_info_map, initializer_map, node_to_init_map = (
        model_with_multiple_output_node_casted_to_output
    )

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converted_model = converter.convert(
        high_precision_nodes=[], low_precision_nodes=["concat_1", "concat_2"]
    )
    onnx.checker.check_model(converted_model)


@pytest.fixture
def model_with_casted_input_to_output():
    """Create a model with an output produced by a Cast node."""
    # Create input and outputs
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    y1 = helper.make_tensor_value_info("Y1", TensorProto.FLOAT, [2, 3])  # Intermediate output
    y2 = helper.make_tensor_value_info("Y2", TensorProto.FLOAT, [2, 3])  # Final output

    # Create constant value
    const = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)

    # Create constant node
    const_node = helper.make_node(
        "Constant",
        [],
        ["const"],
        name="const",
        value=numpy_helper.from_array(const, name="const_value"),
    )

    # Create computation nodes
    add1 = helper.make_node("Add", ["X", "const"], ["add1_out"], name="add1")
    add2 = helper.make_node("Add", ["add1_out", "const"], ["Y2"], name="add2")

    # Create cast node that feeds directly from input to output
    cast_input = helper.make_node("Cast", ["X"], ["Y1"], name="cast_input", to=TensorProto.FLOAT)

    graph = helper.make_graph(
        [const_node, add1, add2, cast_input],
        "model_with_casted_output",
        [x],
        [y1, y2],
        [],
    )

    model = helper.make_model(graph, producer_name="model_with_casted_output")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)

    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    return model, value_info_map, initializer_map, node_to_init_map


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("keep_io_types", [True, False])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_casted_input_to_output_model(
    model_with_casted_input_to_output,
    low_precision_type,
    keep_io_types,
    use_standalone_type_inference,
):
    model, value_info_map, initializer_map, node_to_init_map = model_with_casted_input_to_output

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=keep_io_types,
        low_precision_type=low_precision_type,
        min_opset=22 if low_precision_type == "bf16" else 13,
        max_ir_version=LATEST_IR_VERSION_SUPPORTED_BY_ORT,
        trt_plugins=[],
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converted_model = converter.convert(
        high_precision_nodes=["cast_input"], low_precision_nodes=["add1", "add2"]
    )
    onnx.checker.check_model(converted_model)


@pytest.fixture
def create_model_with_resize_op():
    """
    Creates an ONNX model that contains a resize operation in the middle of the computation flow.

    The model structure:
    X -> Add -> Resize -> Relu -> Y
    """
    # Create inputs and outputs
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 32, 32])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3, 64, 64])

    # Create initializer for add operation
    add_const = np.ones((1, 3, 32, 32), dtype=np.float32)
    add_init = numpy_helper.from_array(add_const, name="add_const")

    # Create resize parameters
    roi_empty = numpy_helper.from_array(np.array([], dtype=np.float32), name="roi")
    scales = numpy_helper.from_array(
        np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), name="scales"
    )

    # Create nodes: Add -> Resize -> Relu
    add_node = helper.make_node("Add", ["X", "add_const"], ["add_out"], name="add")
    resize_node = helper.make_node(
        "Resize", ["add_out", "roi", "scales"], ["resize_out"], name="resize", mode="nearest"
    )
    relu_node = helper.make_node("Relu", ["resize_out"], ["Y"], name="relu")

    # Build the graph
    graph = helper.make_graph(
        [add_node, resize_node, relu_node],
        "model_with_resize",
        [x],
        [y],
        [add_init, roi_empty, scales],
    )

    model = helper.make_model(graph, producer_name="model_with_resize")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)

    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    return model, value_info_map, initializer_map, node_to_init_map


@pytest.fixture
def create_model_with_resize_op_tensor_scales():
    """
    Creates an ONNX model that contains a resize operation where the scales
    are computed from a second network input through an Add operation.

    The model structure:
    X -> Add -> Resize -> Relu -> Y
    scales_input -> Add -> scales_tensor /
    """
    # Create inputs and outputs
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 32, 32])
    scales_input = helper.make_tensor_value_info("scales_input", TensorProto.FLOAT, [4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3, 64, 64])

    # Create initializers
    add_const = np.ones((1, 3, 32, 32), dtype=np.float32)
    add_init = numpy_helper.from_array(add_const, name="add_const")

    # Create scales computation initializer (add small offset to input scales)
    scales_offset = np.array(
        [0.0, 0.0, 1.0, 1.0], dtype=np.float32
    )  # Will result in [1,1,2,2] when added to [1,1,1,1] input
    scales_offset_init = numpy_helper.from_array(scales_offset, name="scales_offset")

    # Create resize parameters
    roi_empty = numpy_helper.from_array(np.array([], dtype=np.float32), name="roi")

    # Create nodes
    add_node = helper.make_node("Add", ["X", "add_const"], ["add_out"], name="add")
    scales_add_node = helper.make_node(
        "Add", ["scales_input", "scales_offset"], ["scales_tensor"], name="scales_add"
    )
    resize_node = helper.make_node(
        "Resize", ["add_out", "roi", "scales_tensor"], ["resize_out"], name="resize", mode="nearest"
    )
    relu_node = helper.make_node("Relu", ["resize_out"], ["Y"], name="relu")

    # Build the graph
    graph = helper.make_graph(
        [add_node, scales_add_node, resize_node, relu_node],
        "model_with_resize_tensor_scales",
        [x, scales_input],  # Two network inputs
        [y],
        [add_init, scales_offset_init, roi_empty],
    )

    model = helper.make_model(graph, producer_name="model_with_resize_tensor_scales")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)

    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    return model, value_info_map, initializer_map, node_to_init_map


@pytest.mark.parametrize("keep_io_types", [True, False])
@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_resize_op_initializer_conversion(
    create_model_with_resize_op, keep_io_types, low_precision_type, use_standalone_type_inference
):
    model, value_info_map, initializer_map, node_to_init_map = create_model_with_resize_op

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=keep_io_types,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converted_model = converter.convert(
        high_precision_nodes=[], low_precision_nodes=[node.name for node in model.graph.node]
    )
    onnx.checker.check_model(converted_model)


@pytest.mark.parametrize("keep_io_types", [True, False])
@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_resize_op_tensor_scales_conversion(
    create_model_with_resize_op_tensor_scales,
    keep_io_types,
    low_precision_type,
    use_standalone_type_inference,
):
    model, value_info_map, initializer_map, node_to_init_map = (
        create_model_with_resize_op_tensor_scales
    )

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=keep_io_types,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converted_model = converter.convert(
        high_precision_nodes=[], low_precision_nodes=[node.name for node in model.graph.node]
    )
    onnx.checker.check_model(converted_model)


####################################################################################################
# Testing subgraph support, using If - Then Else subgraphs with initializers
####################################################################################################
@pytest.fixture
def model_with_if_subgraph():
    """Create a model with an If operation containing subgraphs with initializers.

    The model has a preprocessing Add on X, then If branches use initializers.
    This tests both external inputs (X flows through Add) and subgraph initializers.
    """
    # Main graph inputs/outputs
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    condition = helper.make_tensor_value_info("condition", TensorProto.BOOL, [])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 4])

    # Add a preprocessing node in main graph to use external input X
    preprocess_weight = numpy_helper.from_array(
        np.ones((2, 3), dtype=np.float32), name="preprocess_weight"
    )
    preprocess_node = helper.make_node(
        "Add", ["X", "preprocess_weight"], ["X_processed"], name="preprocess"
    )

    # Create "then" branch subgraph with initializers
    then_y = helper.make_tensor_value_info("then_y", TensorProto.FLOAT, [2, 4])

    w_true = np.random.randn(2, 4).astype(np.float32)
    b_true = np.random.randn(2, 4).astype(np.float32)
    w_true_init = numpy_helper.from_array(w_true, name="W_true")
    b_true_init = numpy_helper.from_array(b_true, name="b_true")

    then_add = helper.make_node("Add", ["W_true", "b_true"], ["then_y"], name="then_add")

    then_graph = helper.make_graph(
        [then_add],
        "then_branch",
        [],
        [then_y],
        [w_true_init, b_true_init],
    )

    # Create "else" branch subgraph with different initializers
    else_y = helper.make_tensor_value_info("else_y", TensorProto.FLOAT, [2, 4])

    w_false = np.random.randn(2, 4).astype(np.float32) * 2  # Different values
    b_false = np.random.randn(2, 4).astype(np.float32) * 2
    w_false_init = numpy_helper.from_array(w_false, name="W_false")
    b_false_init = numpy_helper.from_array(b_false, name="b_false")

    else_add = helper.make_node("Add", ["W_false", "b_false"], ["else_y"], name="else_add")

    else_graph = helper.make_graph(
        [else_add],
        "else_branch",
        [],
        [else_y],
        [w_false_init, b_false_init],
    )

    # Create If node
    if_node = helper.make_node(
        "If",
        inputs=["condition"],
        outputs=["Y"],
        name="if_node",
        then_branch=then_graph,
        else_branch=else_graph,
    )

    # Create main graph with preprocessing using external input
    main_graph = helper.make_graph(
        [preprocess_node, if_node],
        "model_with_if",
        [x, condition],
        [y],
        [preprocess_weight],
    )

    model = helper.make_model(main_graph, producer_name="model_with_if")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)

    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)
    return model, value_info_map, initializer_map, node_to_init_map


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("if_precision", ["low", "high"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_if_subgraph_initializer_conversion(
    model_with_if_subgraph, low_precision_type, if_precision, use_standalone_type_inference
):
    """Test that initializers in If subgraphs are converted based on parent node precision."""
    model, value_info_map, initializer_map, node_to_init_map = model_with_if_subgraph

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # Classify the If node based on test parameter
    if if_precision == "low":
        high_precision_nodes = []
        low_precision_nodes = ["if_node"]
        expected_init_type = low_precision_onnx_type(low_precision_type)
    else:
        high_precision_nodes = ["if_node"]
        low_precision_nodes = []
        expected_init_type = TensorProto.FLOAT

    converted_model = converter.convert(high_precision_nodes, low_precision_nodes)

    # Verify the model is valid
    onnx.checker.check_model(converted_model)

    # Find the If node and check its subgraph initializers
    if_node = next(n for n in converted_model.graph.node if n.op_type == "If")

    then_branch = None
    else_branch = None
    for attr in if_node.attribute:
        if attr.name == "then_branch":
            then_branch = attr.g
        elif attr.name == "else_branch":
            else_branch = attr.g

    assert then_branch is not None, "If node should have a then_branch attribute"
    assert else_branch is not None, "If node should have an else_branch attribute"

    # Check that subgraph initializers in both branches were converted
    assert len(then_branch.initializer) == 2, (
        "Then branch should have 2 initializers (W_true, b_true)"
    )
    assert len(else_branch.initializer) == 2, (
        "Else branch should have 2 initializers (W_false, b_false)"
    )

    for init in then_branch.initializer:
        assert init.data_type == expected_init_type, (
            f"Then branch initializer '{init.name}' should be {expected_init_type}, "
            f"but is {init.data_type}"
        )

    for init in else_branch.initializer:
        assert init.data_type == expected_init_type, (
            f"Else branch initializer '{init.name}' should be {expected_init_type}, "
            f"but is {init.data_type}"
        )


@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_bf16_if_subgraph_conversion_accepts_fp16_initializers(
    model_with_if_subgraph, use_standalone_type_inference
):
    model, value_info_map, initializer_map, node_to_init_map = model_with_if_subgraph
    for node in model.graph.node:
        if node.op_type != "If":
            continue
        for attr in node.attribute:
            if attr.name not in ("then_branch", "else_branch"):
                continue
            for init in attr.g.initializer:
                init.CopyFrom(
                    numpy_helper.from_array(
                        numpy_helper.to_array(init).astype(np.float16), init.name
                    )
                )

    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(
        model, use_standalone_type_inference
    )
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=False,
        low_precision_type="bf16",
        use_standalone_type_inference=use_standalone_type_inference,
    )

    converted_model = converter.convert(high_precision_nodes=[], low_precision_nodes=["if_node"])

    if_node = next(n for n in converted_model.graph.node if n.op_type == "If")
    for attr in if_node.attribute:
        if attr.name in ("then_branch", "else_branch"):
            assert all(init.data_type == TensorProto.BFLOAT16 for init in attr.g.initializer)


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_if_subgraph_mixed_precision_boundary(
    model_with_if_subgraph, low_precision_type, use_standalone_type_inference
):
    """Test that types are correctly handled at If subgraph boundaries in mixed precision."""
    model, value_info_map, initializer_map, node_to_init_map = model_with_if_subgraph

    # Add another node after the If to create a mixed precision scenario
    add_weight = numpy_helper.from_array(np.ones((2, 4), dtype=np.float32), name="add_weight")
    model.graph.initializer.append(add_weight)

    add_node = helper.make_node("Add", ["Y", "add_weight"], ["output"], name="add_after_if")
    model.graph.node.append(add_node)

    # Update output
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 4])
    model.graph.output.append(output_tensor)

    # Refresh mappings
    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )

    # If in low precision, Add in high precision
    converted_model = converter.convert(
        high_precision_nodes=["add_after_if"], low_precision_nodes=["if_node"]
    )

    # Verify the model is valid (this tests type inference through subgraph boundaries)
    onnx.checker.check_model(converted_model)

    # Verify a cast was inserted between If output and Add input
    cast_nodes = [n for n in converted_model.graph.node if n.op_type == "Cast"]
    assert len(cast_nodes) > 0, "Should have cast nodes for mixed precision"


@pytest.fixture
def model_with_if_outer_scope_reference():
    """Create mappings for a model whose If branches reference an outer-scope value."""
    model = build_if_outer_scope_model()
    value_info_map, initializer_map, node_to_init_map = utils.setup_mappings(model)
    return model, value_info_map, initializer_map, node_to_init_map


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
def test_if_subgraph_outer_scope_type_preservation(
    model_with_if_outer_scope_reference, low_precision_type
):
    """Test that outer scope variable types are preserved in If subgraphs during conversion.

    Without preserving X's value_info in subgraphs, shape inference fails with
    "Element type of input 0 unknown".
    """
    model, value_info_map, initializer_map, node_to_init_map = model_with_if_outer_scope_reference

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
    )

    converted_model = converter.convert(high_precision_nodes=["if_node"], low_precision_nodes=[])
    onnx.checker.check_model(converted_model)

    # Verify X's value_info is preserved in both subgraphs
    if_node = next(n for n in converted_model.graph.node if n.op_type == "If")
    then_branch = next(attr.g for attr in if_node.attribute if attr.name == "then_branch")
    else_branch = next(attr.g for attr in if_node.attribute if attr.name == "else_branch")

    then_x_info = [vi for vi in then_branch.value_info if vi.name == "X"]
    else_x_info = [vi for vi in else_branch.value_info if vi.name == "X"]

    assert len(then_x_info) > 0, "X value_info should be preserved in then branch"
    assert len(else_x_info) > 0, "X value_info should be preserved in else branch"
    assert then_x_info[0].type.tensor_type.elem_type != onnx.TensorProto.UNDEFINED
    assert else_x_info[0].type.tensor_type.elem_type != onnx.TensorProto.UNDEFINED


@pytest.mark.parametrize("value_info_elem_type", [TensorProto.FLOAT, TensorProto.UNDEFINED])
def test_folded_constant_cast_updates_value_info_type(value_info_elem_type):
    const_tensor = numpy_helper.from_array(
        np.array([1.0, 2.0], dtype=np.float32), name="const_value"
    )
    const_node = helper.make_node(
        "Constant", [], ["const_out"], name="const_node", value=const_tensor
    )
    cast_node = helper.make_node(
        "Cast", ["const_out"], ["cast_out"], name="cast_to_fp16", to=TensorProto.FLOAT16
    )
    identity_node = helper.make_node("Identity", ["cast_out"], ["Y"], name="identity")

    graph = helper.make_graph(
        [const_node, cast_node, identity_node],
        "constant_cast_value_info",
        [],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [2])],
        [],
        value_info=[helper.make_tensor_value_info("const_out", value_info_elem_type, [2])],
    )
    model = helper.make_model(graph, producer_name="constant_cast_value_info")
    model.opset_import[0].version = 19
    model.ir_version = 10

    folded = onnx_utils.remove_redundant_casts(model)

    assert [node.op_type for node in folded.graph.node] == ["Constant", "Identity"]
    const_out = next(vi for vi in folded.graph.value_info if vi.name == "const_out")
    assert const_out.type.tensor_type.elem_type == TensorProto.FLOAT16
    onnx.shape_inference.infer_shapes(folded, strict_mode=True, check_type=True)


def test_custom_op_mode_uses_schema_shape_for_standard_gathernd():
    data = helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 4, 2])
    plugin_in = helper.make_tensor_value_info("plugin_in", TensorProto.FLOAT, [1, 4, 2])
    indices_init = numpy_helper.from_array(
        np.array([[[0, 0], [3, 1]]], dtype=np.int64), name="indices"
    )
    custom_node = helper.make_node(
        "FakeTensorRTPlugin", ["plugin_in"], ["plugin_out"], name="fake_plugin"
    )
    gather_node = helper.make_node(
        "GatherND",
        ["data", "indices"],
        ["last_token_embed"],
        name="shape_changing_gathernd",
        batch_dims=1,
    )
    graph = helper.make_graph(
        [custom_node, gather_node],
        "custom_op_gathernd_shape",
        [data, plugin_in],
        [
            helper.make_tensor_value_info("plugin_out", TensorProto.FLOAT, [1, 4, 2]),
            helper.make_tensor_value_info("last_token_embed", TensorProto.FLOAT, None),
        ],
        [indices_init],
    )
    model = helper.make_model(graph, producer_name="custom_op_gathernd_shape")
    model.opset_import[0].version = 19
    model.ir_version = 10
    value_info_map, initializer_map, node_to_init_map = utils.setup_mappings(model)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        custom_ops={"FakeTensorRTPlugin"},
    )
    propagated = converter._propagate_types_shapes_custom_ops(model)

    output = next(vi for vi in propagated.graph.output if vi.name == "last_token_embed")
    assert [dim.dim_value for dim in output.type.tensor_type.shape.dim] == [1, 2]


def test_custom_op_mode_preserves_scalar_gathernd_shape():
    data = helper.make_tensor_value_info("data", TensorProto.FLOAT, [4])
    plugin_in = helper.make_tensor_value_info("plugin_in", TensorProto.FLOAT, [4])
    indices_init = numpy_helper.from_array(np.array([2], dtype=np.int64), name="indices")
    custom_node = helper.make_node(
        "FakeTensorRTPlugin", ["plugin_in"], ["plugin_out"], name="fake_plugin"
    )
    gather_node = helper.make_node(
        "GatherND",
        ["data", "indices"],
        ["selected_scalar"],
        name="scalar_gathernd",
    )
    graph = helper.make_graph(
        [custom_node, gather_node],
        "custom_op_scalar_gathernd_shape",
        [data, plugin_in],
        [
            helper.make_tensor_value_info("plugin_out", TensorProto.FLOAT, [4]),
            helper.make_tensor_value_info("selected_scalar", TensorProto.FLOAT, None),
        ],
        [indices_init],
    )
    model = helper.make_model(graph, producer_name="custom_op_scalar_gathernd_shape")
    model.opset_import[0].version = 19
    model.ir_version = 10
    value_info_map, initializer_map, node_to_init_map = utils.setup_mappings(model)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        custom_ops={"FakeTensorRTPlugin"},
    )
    propagated = converter._propagate_types_shapes_custom_ops(model)

    output = next(vi for vi in propagated.graph.output if vi.name == "selected_scalar")
    assert [dim.dim_value for dim in output.type.tensor_type.shape.dim] == []


def test_custom_op_mode_uses_schema_shapes_for_standard_rank_changes():
    gather_data = helper.make_tensor_value_info("gather_data", TensorProto.FLOAT, [4])
    unsqueeze_data = helper.make_tensor_value_info("unsqueeze_data", TensorProto.FLOAT, [4])
    plugin_in = helper.make_tensor_value_info("plugin_in", TensorProto.FLOAT, [1])
    gather_index = numpy_helper.from_array(np.array(0, dtype=np.int64), "gather_index")
    unsqueeze_axes = numpy_helper.from_array(np.array([0], dtype=np.int64), "unsqueeze_axes")
    gather_node = helper.make_node(
        "Gather", ["gather_data", "gather_index"], ["gather_y_pre_cast"], name="gather"
    )
    gather_cast = helper.make_node(
        "Cast", ["gather_y_pre_cast"], ["gather_y"], name="gather_cast", to=TensorProto.FLOAT
    )
    unsqueeze_node = helper.make_node(
        "Unsqueeze",
        ["unsqueeze_data", "unsqueeze_axes"],
        ["unsqueeze_y_pre_cast"],
        name="unsqueeze",
    )
    unsqueeze_cast = helper.make_node(
        "Cast",
        ["unsqueeze_y_pre_cast"],
        ["unsqueeze_y"],
        name="unsqueeze_cast",
        to=TensorProto.FLOAT,
    )
    custom_node = helper.make_node(
        "FakePlugin", ["plugin_in"], ["plugin_y"], name="plugin", domain="test.plugins"
    )
    graph = helper.make_graph(
        [gather_node, gather_cast, unsqueeze_node, unsqueeze_cast, custom_node],
        "custom_op_standard_rank_changes",
        [gather_data, unsqueeze_data, plugin_in],
        [
            helper.make_tensor_value_info("gather_y", TensorProto.FLOAT, []),
            helper.make_tensor_value_info("unsqueeze_y", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("plugin_y", TensorProto.FLOAT, [1]),
        ],
        [gather_index, unsqueeze_axes],
    )
    model = helper.make_model(
        graph,
        producer_name="custom_op_standard_rank_changes",
        opset_imports=[helper.make_opsetid("", 19), helper.make_opsetid("test.plugins", 1)],
        ir_version=10,
    )
    value_info_map, initializer_map, node_to_init_map = utils.setup_mappings(model)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        custom_ops={"FakePlugin"},
    )
    propagated = converter._propagate_types_shapes_custom_ops(model)

    value_infos = {vi.name: vi for vi in [*propagated.graph.value_info, *propagated.graph.output]}
    assert [
        dim.dim_value for dim in value_infos["gather_y_pre_cast"].type.tensor_type.shape.dim
    ] == []
    assert [
        dim.dim_value for dim in value_infos["unsqueeze_y_pre_cast"].type.tensor_type.shape.dim
    ] == [1, 4]
    assert [dim.dim_value for dim in value_infos["gather_y"].type.tensor_type.shape.dim] == []
    assert [dim.dim_value for dim in value_infos["unsqueeze_y"].type.tensor_type.shape.dim] == [
        1,
        4,
    ]
    onnx.checker.check_model(propagated, full_check=True)


def test_custom_op_mode_preserves_known_scalar_custom_op_shape():
    plugin_in = helper.make_tensor_value_info("plugin_in", TensorProto.FLOAT, [4])
    custom_node = helper.make_node(
        "FakePlugin", ["plugin_in"], ["plugin_scalar"], name="plugin", domain="test.plugins"
    )
    graph = helper.make_graph(
        [custom_node],
        "custom_op_known_scalar_shape",
        [plugin_in],
        [helper.make_tensor_value_info("plugin_scalar", TensorProto.FLOAT, [])],
        [],
    )
    model = helper.make_model(
        graph,
        producer_name="custom_op_known_scalar_shape",
        opset_imports=[helper.make_opsetid("", 19), helper.make_opsetid("test.plugins", 1)],
        ir_version=10,
    )
    value_info_map, initializer_map, node_to_init_map = utils.setup_mappings(model)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        custom_ops={"FakePlugin"},
    )
    propagated = converter._propagate_types_shapes_custom_ops(model)

    output = next(vi for vi in propagated.graph.output if vi.name == "plugin_scalar")
    assert [dim.dim_value for dim in output.type.tensor_type.shape.dim] == []


def test_custom_op_mode_types_simplified_layer_norm_outputs_per_input():
    """Y follows scale and inv_std_var follows stash_type, not X, in the custom-op path."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [2, 4])
    plugin_in = helper.make_tensor_value_info("plugin_in", TensorProto.FLOAT, [4])
    scale = numpy_helper.from_array(np.ones(4, dtype=np.float32), name="scale")
    nodes = [
        helper.make_node(
            "SimplifiedLayerNormalization", ["X", "scale"], ["normalized", "inv_std"], name="norm"
        ),
        helper.make_node("Relu", ["normalized"], ["activated"], name="relu"),
        helper.make_node(
            "FakePlugin", ["plugin_in"], ["plugin_out"], name="plugin", domain="test.plugins"
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "custom_op_simplified_layer_norm",
        [x, plugin_in],
        [
            helper.make_tensor_value_info("activated", TensorProto.FLOAT, [2, 4]),
            helper.make_tensor_value_info("inv_std", TensorProto.FLOAT, [2, 1]),
            helper.make_tensor_value_info("plugin_out", TensorProto.FLOAT, [4]),
        ],
        [scale],
        value_info=[helper.make_tensor_value_info("normalized", TensorProto.FLOAT, [2, 4])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("test.plugins", 1)],
        ir_version=10,
    )
    value_info_map, initializer_map, node_to_init_map = utils.setup_mappings(model)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        custom_ops={"FakePlugin"},
    )
    propagated = converter._propagate_types_shapes_custom_ops(model)

    types = {
        vi.name: vi.type.tensor_type.elem_type
        for vi in [*propagated.graph.value_info, *propagated.graph.output]
    }
    assert types["normalized"] == TensorProto.FLOAT
    assert types["activated"] == TensorProto.FLOAT
    assert types["inv_std"] == TensorProto.FLOAT


def test_custom_op_mode_types_simplified_layer_norm_custom_consumer():
    """A walk from an FP16 producer stops at the norm, so Y's custom consumer keeps scale's type."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [2, 4])
    scale = numpy_helper.from_array(np.ones(4, dtype=np.float32), name="scale")
    nodes = [
        helper.make_node("Identity", ["X"], ["x_id"], name="identity"),
        helper.make_node("SimplifiedLayerNormalization", ["x_id", "scale"], ["Y"], name="norm"),
        helper.make_node("FakePlugin", ["Y"], ["Z"], name="plugin", domain="test.plugins"),
    ]
    graph = helper.make_graph(
        nodes,
        "custom_op_simplified_layer_norm_consumer",
        [x],
        [helper.make_tensor_value_info("Z", TensorProto.FLOAT, [2, 4])],
        [scale],
        value_info=[helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 4])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("test.plugins", 1)],
        ir_version=10,
    )
    value_info_map, initializer_map, node_to_init_map = utils.setup_mappings(model)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        custom_ops={"FakePlugin"},
    )
    propagated = converter._propagate_types_shapes_custom_ops(model)

    types = {
        vi.name: vi.type.tensor_type.elem_type
        for vi in [*propagated.graph.value_info, *propagated.graph.output]
    }
    assert types["x_id"] == TensorProto.FLOAT16
    assert types["Y"] == TensorProto.FLOAT
    assert types["Z"] == TensorProto.FLOAT


@pytest.mark.parametrize("plugin_out_declared", [False, True])
@pytest.mark.parametrize("inv_std_is_graph_output", [False, True])
def test_custom_op_mode_types_simplified_layer_norm_inv_std_custom_consumer(
    inv_std_is_graph_output, plugin_out_declared
):
    """Custom ops after inv_std_var get their type from stash_type, not from Y.

    The second custom op's output is reached also when the first one's is already typed.
    """
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [2, 4])
    scale = numpy_helper.from_array(np.ones(4, dtype=np.float16), name="scale")
    nodes = [
        helper.make_node(
            "SimplifiedLayerNormalization", ["X", "scale"], ["Y", "inv_std"], name="norm"
        ),
        helper.make_node(
            "FakePlugin", ["inv_std"], ["plugin_out"], name="plugin", domain="test.plugins"
        ),
        helper.make_node(
            "FakePlugin", ["plugin_out"], ["tail"], name="plugin_2", domain="test.plugins"
        ),
        helper.make_node("Relu", ["tail"], ["Z"], name="relu"),
    ]
    graph = helper.make_graph(
        nodes,
        "custom_op_simplified_layer_norm_inv_std_consumer",
        [x],
        [
            helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [2, 4]),
            helper.make_tensor_value_info("Z", TensorProto.FLOAT, [2, 1]),
            *(
                [helper.make_tensor_value_info("inv_std", TensorProto.FLOAT, [2, 1])]
                if inv_std_is_graph_output
                else []
            ),
        ],
        [scale],
        value_info=(
            [helper.make_tensor_value_info("plugin_out", TensorProto.FLOAT, [2, 1])]
            if plugin_out_declared
            else []
        ),
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("test.plugins", 1)],
        ir_version=10,
    )
    value_info_map, initializer_map, node_to_init_map = utils.setup_mappings(model)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        custom_ops={"FakePlugin"},
    )
    propagated = converter._propagate_types_shapes_custom_ops(model)

    types = {
        vi.name: vi.type.tensor_type.elem_type
        for vi in [*propagated.graph.value_info, *propagated.graph.output]
    }
    assert types["Y"] == TensorProto.FLOAT16
    assert types["inv_std"] == TensorProto.FLOAT
    assert types.get("plugin_out") == TensorProto.FLOAT
    assert types.get("tail") == TensorProto.FLOAT


@pytest.mark.parametrize(("axis", "inv_std_shape"), [(-1, [2, 1]), (0, [1, 1])])
def test_custom_op_mode_shapes_simplified_layer_norm_outputs(axis, inv_std_shape):
    """inv_std_var gets X's shape reduced from axis onward, not X's full shape."""
    x = numpy_helper.from_array(np.ones((2, 4), dtype=np.float16), name="X")
    scale = numpy_helper.from_array(np.ones(4, dtype=np.float32), name="scale")
    plugin_in = helper.make_tensor_value_info("plugin_in", TensorProto.FLOAT, [4])
    nodes = [
        helper.make_node(
            "SimplifiedLayerNormalization",
            ["X", "scale"],
            ["normalized", "inv_std"],
            name="norm",
            axis=axis,
        ),
        helper.make_node("Relu", ["inv_std"], ["inv_std_relu"], name="relu"),
        helper.make_node(
            "FakePlugin", ["plugin_in"], ["plugin_out"], name="plugin", domain="test.plugins"
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "custom_op_simplified_layer_norm_shapes",
        [plugin_in],
        [
            helper.make_tensor_value_info("normalized", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("inv_std_relu", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("plugin_out", TensorProto.FLOAT, [4]),
        ],
        [x, scale],
        # Typed but unshaped, as standalone type inference leaves it.
        value_info=[helper.make_tensor_value_info("inv_std", TensorProto.FLOAT, None)],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("test.plugins", 1)],
        ir_version=10,
    )
    value_info_map, initializer_map, node_to_init_map = utils.setup_mappings(model)

    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        custom_ops={"FakePlugin"},
    )
    propagated = converter._propagate_types_shapes_custom_ops(model)

    values = {vi.name: vi for vi in [*propagated.graph.value_info, *propagated.graph.output]}
    assert _shape_of(values["normalized"]) == [2, 4]
    assert _shape_of(values["inv_std"]) == inv_std_shape


def _shape_of(value):
    shape = []
    for dim in value.type.tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            shape.append(dim.dim_value)
        elif dim.HasField("dim_param"):
            shape.append(dim.dim_param)
        else:
            shape.append(None)
    return shape


def test_convert_to_f16_restores_public_io_metadata_from_entry_boundary():
    graph_input = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
    graph_output = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, None])
    graph_output.doc_string = "Public output dimensions intentionally unspecified"
    node = helper.make_node("Identity", ["X"], ["Y"], name="Identity_0")
    graph = helper.make_graph([node], "public_io_boundary", [graph_input], [graph_output])
    model = helper.make_model(
        graph,
        producer_name="public_io_boundary",
        opset_imports=[helper.make_opsetid("", 19)],
        ir_version=10,
    )

    converted = convert_to_f16(
        model, keep_io_types=True, op_block_list=[], trt_plugins=[], opset=19
    )

    output = next(vi for vi in converted.graph.output if vi.name == "Y")
    assert output.type.tensor_type.elem_type == TensorProto.FLOAT
    assert _shape_of(output) == [None, None]
    assert output.doc_string == graph_output.doc_string
    onnx.checker.check_model(converted, full_check=True)


def test_convert_to_f16_preserves_declared_output_type_after_inference_changes_it():
    graph_input = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [2, 3])
    graph_output = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])
    node = helper.make_node("Identity", ["X"], ["Y"], name="Identity_0")
    graph = helper.make_graph([node], "inferred_output_type", [graph_input], [graph_output])
    model = helper.make_model(
        graph,
        producer_name="inferred_output_type",
        opset_imports=[helper.make_opsetid("", 19)],
        ir_version=10,
    )

    converted = convert_to_f16(
        model, keep_io_types=True, op_block_list=[], trt_plugins=[], opset=19
    )

    output = next(vi for vi in converted.graph.output if vi.name == "Y")
    assert output.type.tensor_type.elem_type == TensorProto.FLOAT
    output_producers = [node for node in converted.graph.node if "Y" in node.output]
    assert len(output_producers) == 1
    assert output_producers[0].op_type == "Cast"
    assert next(attr.i for attr in output_producers[0].attribute if attr.name == "to") == (
        TensorProto.FLOAT
    )
    onnx.checker.check_model(converted, full_check=True)


def test_convert_to_f16_combines_op_and_node_exclusions(simple_model):
    model, *_ = simple_model
    converted = convert_to_f16(
        model,
        keep_io_types=False,
        op_block_list=["MatMul"],
        nodes_to_exclude=[r"^add$"],
    )

    value_types = {
        value.name: value.type.tensor_type.elem_type
        for value in (*converted.graph.output, *converted.graph.value_info)
    }
    assert value_types["gemm_output"] == TensorProto.FLOAT
    assert value_types["add_output"] == TensorProto.FLOAT
    assert value_types["Y"] == TensorProto.FLOAT16
    onnx.checker.check_model(converted, full_check=True)


def test_convert_to_f16_refreshes_gathernd_pre_cast_declaration(monkeypatch):
    def discover_test_plugins_without_trt(self):
        self.custom_ops = {
            node.op_type for node in self.model.graph.node if node.domain == "test.plugins"
        }
        self.custom_ops_low_precision_nodes = []

    monkeypatch.setattr(GraphSanitizer, "find_custom_nodes", discover_test_plugins_without_trt)

    data = helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 4, 2])
    plugin_in = helper.make_tensor_value_info("plugin_in", TensorProto.FLOAT, [1])
    last_token_embed = helper.make_tensor_value_info("last_token_embed", TensorProto.FLOAT, [1, 2])
    plugin_y = helper.make_tensor_value_info("plugin_y", TensorProto.FLOAT, [1])
    indices = numpy_helper.from_array(np.array([[3]], dtype=np.int64), name="indices")
    gathernd = helper.make_node(
        "GatherND",
        ["data", "indices"],
        ["last_token_embed"],
        name="/lm_head/GatherND",
        batch_dims=1,
    )
    plugin = helper.make_node(
        "FakePlugin",
        ["plugin_in"],
        ["plugin_y"],
        name="synthetic_plugin",
        domain="test.plugins",
    )
    graph = helper.make_graph(
        [gathernd, plugin],
        "public_gathernd_pre_cast_declaration",
        [data, plugin_in],
        [last_token_embed, plugin_y],
        initializer=[indices],
    )
    model = helper.make_model(
        graph,
        producer_name="public_gathernd_pre_cast_declaration",
        opset_imports=[helper.make_opsetid("", 19), helper.make_opsetid("test.plugins", 1)],
        ir_version=10,
    )

    converted = convert_to_f16(
        model,
        keep_io_types=True,
        op_block_list=["FakePlugin"],
        low_precision_type="fp16",
    )

    declarations = {
        value.name: value
        for value in (*converted.graph.input, *converted.graph.output, *converted.graph.value_info)
    }
    pre_cast = declarations["last_token_embed_pre_cast"]
    assert pre_cast.type.tensor_type.elem_type == TensorProto.FLOAT16
    assert _shape_of(pre_cast) == [1, 2]
    assert declarations["last_token_embed"].type.tensor_type.elem_type == TensorProto.FLOAT
    assert _shape_of(declarations["last_token_embed"]) == [1, 2]
    onnx.checker.check_model(converted, full_check=True)


####################################################################################################
# Regression tests for bug 6058841: inconsistent tensor types on control-flow If nodes during
# ONNX FP16/BF16 conversion.
#
# Converting a model with control-flow subgraphs to FP16 used to blindly convert every subgraph
# initializer to the parent node's precision, which broke models where a subgraph node also consumes
# a float activation/outer-scope tensor (e.g. a Gemm reading a network input) or whose inputs must
# stay in high precision per the ONNX spec (e.g. Resize 'scales').
####################################################################################################
@pytest.fixture
def model_if_subgraph_gemm_outer_input():
    """If branches with a Gemm consuming an outer-scope input plus subgraph weight initializers."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    condition = helper.make_tensor_value_info("condition", TensorProto.BOOL, [])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3])

    def _branch(name):
        w = numpy_helper.from_array(np.random.randn(4, 3).astype(np.float32), name=f"w_{name}")
        b = numpy_helper.from_array(np.random.randn(3).astype(np.float32), name=f"b_{name}")
        out = helper.make_tensor_value_info(f"{name}_out", TensorProto.FLOAT, [1, 3])
        gemm = helper.make_node(
            "Gemm", ["X", f"w_{name}", f"b_{name}"], [f"{name}_out"], name=f"{name}_gemm"
        )
        return helper.make_graph([gemm], f"{name}_branch", [], [out], [w, b])

    if_node = helper.make_node(
        "If",
        ["condition"],
        ["Y"],
        name="if_node",
        then_branch=_branch("then"),
        else_branch=_branch("else"),
    )
    main_graph = helper.make_graph([if_node], "model_if_gemm", [x, condition], [y])
    model = helper.make_model(main_graph, producer_name="model_if_gemm")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)
    return setup_mappings(model)


@pytest.mark.parametrize("keep_io_types", [True, False])
@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_if_subgraph_gemm_with_outer_scope_input(
    model_if_subgraph_gemm_outer_input,
    keep_io_types,
    low_precision_type,
    use_standalone_type_inference,
):
    """A Gemm inside an If branch consuming an outer-scope input must not end up with fp16 weights
    feeding alongside an fp32 activation (regression test for bug 6058841)."""
    model, value_info_map, initializer_map, node_to_init_map = model_if_subgraph_gemm_outer_input
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=keep_io_types,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converted_model = converter.convert(high_precision_nodes=[], low_precision_nodes=["if_node"])
    onnx.checker.check_model(converted_model)
    # Strict type checking must pass; this is what failed before the fix.
    onnx.shape_inference.infer_shapes(converted_model, strict_mode=True, check_type=True)


@pytest.fixture
def model_if_subgraph_resize():
    """If branches containing a Resize whose 'roi'/'scales' inputs must remain in high precision."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])
    condition = helper.make_tensor_value_info("condition", TensorProto.BOOL, [])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3, 16, 16])

    def _branch(name):
        roi = numpy_helper.from_array(np.array([], dtype=np.float32), name=f"roi_{name}")
        scales = numpy_helper.from_array(
            np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), name=f"scales_{name}"
        )
        out = helper.make_tensor_value_info(f"{name}_out", TensorProto.FLOAT, [1, 3, 16, 16])
        resize = helper.make_node(
            "Resize",
            ["X", f"roi_{name}", f"scales_{name}"],
            [f"{name}_out"],
            name=f"{name}_resize",
            mode="nearest",
        )
        return helper.make_graph([resize], f"{name}_branch", [], [out], [roi, scales])

    if_node = helper.make_node(
        "If",
        ["condition"],
        ["Y"],
        name="if_node",
        then_branch=_branch("then"),
        else_branch=_branch("else"),
    )
    main_graph = helper.make_graph([if_node], "model_if_resize", [x, condition], [y])
    model = helper.make_model(main_graph, producer_name="model_if_resize")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)
    return setup_mappings(model)


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
@pytest.mark.parametrize("use_standalone_type_inference", [True, False])
def test_if_subgraph_resize_scales_stay_high_precision(
    model_if_subgraph_resize, low_precision_type, use_standalone_type_inference
):
    """Resize 'scales' inside an If branch must remain FP32 (regression test for bug 6058841)."""
    model, value_info_map, initializer_map, node_to_init_map = model_if_subgraph_resize
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
        use_standalone_type_inference=use_standalone_type_inference,
    )
    converted_model = converter.convert(high_precision_nodes=[], low_precision_nodes=["if_node"])
    onnx.checker.check_model(converted_model)
    onnx.shape_inference.infer_shapes(converted_model, strict_mode=True, check_type=True)

    # The 'scales' (and 'roi') initializers must stay FP32 in both branches.
    if_node = next(n for n in converted_model.graph.node if n.op_type == "If")
    for attr in if_node.attribute:
        if attr.type == onnx.AttributeProto.GRAPH:
            scales = [init for init in attr.g.initializer if init.name.startswith("scales_")]
            assert scales, "scales initializer should be present in the branch"
            for init in scales:
                assert init.data_type == TensorProto.FLOAT, (
                    f"Resize scales must remain FP32, but '{init.name}' is {init.data_type}"
                )


@pytest.fixture
def model_chained_if_capture():
    """Two chained If nodes; the second's subgraph captures the first If node's output."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    cond1 = helper.make_tensor_value_info("cond1", TensorProto.BOOL, [])
    cond2 = helper.make_tensor_value_info("cond2", TensorProto.BOOL, [])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3])

    def _gemm_branch(name, data, k, n):
        w = numpy_helper.from_array(np.random.randn(k, n).astype(np.float32), name=f"w_{name}")
        out = helper.make_tensor_value_info(f"{name}_out", TensorProto.FLOAT, [1, n])
        gemm = helper.make_node("Gemm", [data, f"w_{name}"], [f"{name}_out"], name=f"{name}_gemm")
        return helper.make_graph([gemm], f"{name}_branch", [], [out], [w])

    if1 = helper.make_node(
        "If",
        ["cond1"],
        ["mid"],
        name="if1",
        then_branch=_gemm_branch("then1", "X", 4, 3),
        else_branch=_gemm_branch("else1", "X", 4, 3),
    )
    if2 = helper.make_node(
        "If",
        ["cond2"],
        ["Y"],
        name="if2",
        then_branch=_gemm_branch("then2", "mid", 3, 3),
        else_branch=_gemm_branch("else2", "mid", 3, 3),
    )
    main_graph = helper.make_graph([if1, if2], "chained_if", [x, cond1, cond2], [y])
    model = helper.make_model(main_graph, producer_name="chained_if")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)
    return setup_mappings(model)


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
def test_chained_if_subgraph_capture(model_chained_if_capture, low_precision_type):
    """An If subgraph capturing another control-flow node's output must reconcile its precision
    (regression test for bug 6058841; an If subgraph capturing another If node's output)."""
    model, value_info_map, initializer_map, node_to_init_map = model_chained_if_capture
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
    )
    converted_model = converter.convert(high_precision_nodes=[], low_precision_nodes=["if1", "if2"])
    onnx.checker.check_model(converted_model)
    onnx.shape_inference.infer_shapes(converted_model, strict_mode=True, check_type=True)


@pytest.fixture
def model_nested_if_capture():
    """An inner If captures a low-precision tensor produced in its enclosing If branch."""
    cond_outer = helper.make_tensor_value_info("cond_outer", TensorProto.BOOL, [])
    cond_inner = helper.make_tensor_value_info("cond_inner", TensorProto.BOOL, [])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])

    def _inner_branch(name, captured):
        bias = numpy_helper.from_array(np.ones([1], dtype=np.float32), name=f"{name}_bias")
        out = helper.make_tensor_value_info(f"{name}_out", TensorProto.FLOAT, [1])
        add = helper.make_node("Add", [captured, bias.name], [out.name], name=f"{name}_inner_add")
        return helper.make_graph([add], f"{name}_inner_branch", [], [out], [bias])

    def _outer_branch(name):
        lhs = numpy_helper.from_array(np.ones([1], dtype=np.float32), name=f"{name}_lhs")
        rhs = numpy_helper.from_array(np.ones([1], dtype=np.float32), name=f"{name}_rhs")
        captured = f"{name}_low"
        low_add = helper.make_node("Add", [lhs.name, rhs.name], [captured], name=f"{name}_low_add")
        out = helper.make_tensor_value_info(f"{name}_out", TensorProto.FLOAT, [1])
        inner_if = helper.make_node(
            "If",
            ["cond_inner"],
            [out.name],
            name=f"{name}_inner_if",
            then_branch=_inner_branch(f"{name}_then", captured),
            else_branch=_inner_branch(f"{name}_else", captured),
        )
        return helper.make_graph([low_add, inner_if], f"{name}_outer_branch", [], [out], [lhs, rhs])

    outer_if = helper.make_node(
        "If",
        ["cond_outer"],
        ["Y"],
        name="outer_if",
        then_branch=_outer_branch("then"),
        else_branch=_outer_branch("else"),
    )
    graph = helper.make_graph([outer_if], "nested_if", [cond_outer, cond_inner], [y])
    model = helper.make_model(graph, producer_name="nested_if")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)
    return setup_mappings(model)


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
def test_nested_if_capture_uses_enclosing_scope_precision(
    model_nested_if_capture, low_precision_type
):
    model, value_info_map, initializer_map, node_to_init_map = model_nested_if_capture
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
    )
    converted_model = converter.convert(high_precision_nodes=[], low_precision_nodes=["outer_if"])
    onnx.checker.check_model(converted_model)
    onnx.shape_inference.infer_shapes(converted_model, strict_mode=True, check_type=True)

    outer_if = next(node for node in converted_model.graph.node if node.name == "outer_if")
    for outer_attr in outer_if.attribute:
        if outer_attr.type != onnx.AttributeProto.GRAPH:
            continue
        inner_if = next(node for node in outer_attr.g.node if node.op_type == "If")
        for inner_attr in inner_if.attribute:
            if inner_attr.type == onnx.AttributeProto.GRAPH:
                assert any(
                    node.op_type == "Cast"
                    and node.input[0].endswith("_low")
                    and onnx_utils.get_cast_to_type(node) == TensorProto.FLOAT
                    for node in inner_attr.g.node
                )


@pytest.fixture
def model_if_duplicate_unnamed_nodes():
    """If branches containing distinct unnamed nodes with different precision requirements."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])
    cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])

    def _branch(name):
        lhs = numpy_helper.from_array(np.ones([1], dtype=np.float32), name=f"{name}_lhs")
        rhs = numpy_helper.from_array(np.ones([1], dtype=np.float32), name=f"{name}_rhs")
        bias = numpy_helper.from_array(np.ones([1], dtype=np.float32), name=f"{name}_bias")
        low_mid = f"{name}_low_mid"
        high_mid = f"{name}_high_mid"
        out = helper.make_tensor_value_info(f"{name}_out", TensorProto.FLOAT, [1])
        nodes = [
            helper.make_node("Add", [lhs.name, rhs.name], [low_mid]),
            helper.make_node("Add", ["X", bias.name], [high_mid]),
            helper.make_node("Add", [low_mid, high_mid], [out.name], name=f"{name}_merge"),
        ]
        return helper.make_graph(nodes, f"{name}_branch", [], [out], [lhs, rhs, bias])

    if_node = helper.make_node(
        "If",
        ["cond"],
        ["Y"],
        name="if_node",
        then_branch=_branch("then"),
        else_branch=_branch("else"),
    )
    graph = helper.make_graph([if_node], "duplicate_unnamed", [x, cond], [y])
    model = helper.make_model(graph, producer_name="duplicate_unnamed")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)
    return setup_mappings(model)


@pytest.mark.parametrize(
    ("low_precision_type", "expected_type"),
    [("fp16", TensorProto.FLOAT16), ("bf16", TensorProto.BFLOAT16)],
)
def test_subgraph_node_precision_uses_identity(
    model_if_duplicate_unnamed_nodes, low_precision_type, expected_type
):
    model, value_info_map, initializer_map, node_to_init_map = model_if_duplicate_unnamed_nodes
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
    )
    converted_model = converter.convert(high_precision_nodes=[], low_precision_nodes=["if_node"])
    onnx.checker.check_model(converted_model)
    onnx.shape_inference.infer_shapes(converted_model, strict_mode=True, check_type=True)

    if_node = next(node for node in converted_model.graph.node if node.name == "if_node")
    for attr in if_node.attribute:
        if attr.type != onnx.AttributeProto.GRAPH:
            continue
        initializer_types = {init.name: init.data_type for init in attr.g.initializer}
        branch_name = attr.g.name.removesuffix("_branch")
        assert initializer_types[f"{branch_name}_lhs"] == expected_type
        assert initializer_types[f"{branch_name}_rhs"] == expected_type
        assert initializer_types[f"{branch_name}_bias"] == TensorProto.FLOAT


@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
def test_constant_cast_fold_refreshes_value_info(low_precision_type):
    """Folding a Constant->Cast must refresh the constant's value_info, otherwise a same-type
    constrained consumer (e.g. Greater) sees a stale, conflicting type and strict type inference
    fails (regression test for bug 6058841; Constant feeding a same-type-constrained Greater)."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [4])
    y = helper.make_tensor_value_info("Y", TensorProto.BOOL, [4])
    w = numpy_helper.from_array(np.ones([4], dtype=np.float32), name="w")
    nodes = [
        helper.make_node("Mul", ["X", "w"], ["m0"], name="mul0"),
        helper.make_node(
            "Constant",
            [],
            ["c0"],
            name="const0",
            value=numpy_helper.from_array(np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32), "cv"),
        ),
        helper.make_node("Greater", ["m0", "c0"], ["Y"], name="greater0"),
    ]
    graph = helper.make_graph(nodes, "const_greater", [x], [y], [w])
    model = helper.make_model(graph, producer_name="const_greater")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)
    model, value_info_map, initializer_map, node_to_init_map = setup_mappings(model)
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=True,
        low_precision_type=low_precision_type,
    )
    converted_model = converter.convert(
        high_precision_nodes=[], low_precision_nodes=["mul0", "greater0"]
    )
    onnx.checker.check_model(converted_model)
    onnx.shape_inference.infer_shapes(converted_model, strict_mode=True, check_type=True)


@pytest.fixture
def model_loop_subgraph_capture():
    """A Loop whose body captures a low-precision outer-scope activation.

    A main-graph ``Mul`` runs in low precision and produces ``pre``; the high-precision Loop body
    reads ``pre`` (an outer-scope capture) alongside its float loop-carried state var, so the body
    must reconcile the captured tensor's precision with a ``Cast``.
    """
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3])
    trip_count = helper.make_tensor_value_info("M", TensorProto.INT64, [])
    cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
    acc_init = helper.make_tensor_value_info("acc_init", TensorProto.FLOAT, [1, 3])
    acc_final = helper.make_tensor_value_info("acc_final", TensorProto.FLOAT, [1, 3])

    iter_num = helper.make_tensor_value_info("iter_num", TensorProto.INT64, [])
    cond_in = helper.make_tensor_value_info("cond_in", TensorProto.BOOL, [])
    acc_in = helper.make_tensor_value_info("acc_in", TensorProto.FLOAT, [1, 3])
    cond_out = helper.make_tensor_value_info("cond_out", TensorProto.BOOL, [])
    acc_out = helper.make_tensor_value_info("acc_out", TensorProto.FLOAT, [1, 3])
    body = helper.make_graph(
        [
            helper.make_node("Add", ["acc_in", "pre"], ["acc_out"], name="body_acc"),
            helper.make_node("Identity", ["cond_in"], ["cond_out"], name="body_cond"),
        ],
        "loop_body",
        [iter_num, cond_in, acc_in],
        [cond_out, acc_out],
    )

    scale = numpy_helper.from_array(np.ones((1, 3), dtype=np.float32), name="scale")
    pre = helper.make_node("Mul", ["X", "scale"], ["pre"], name="pre_mul")
    loop = helper.make_node(
        "Loop", ["M", "cond", "acc_init"], ["acc_final"], name="loop_node", body=body
    )
    main_graph = helper.make_graph(
        [pre, loop], "model_loop", [x, trip_count, cond, acc_init], [acc_final], [scale]
    )
    model = helper.make_model(main_graph, producer_name="model_loop")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)
    return setup_mappings(model)


@pytest.mark.parametrize("keep_io_types", [True, False])
@pytest.mark.parametrize("low_precision_type", ["fp16", "bf16"])
def test_loop_subgraph_high_precision_capture(
    model_loop_subgraph_capture, keep_io_types, low_precision_type
):
    """A high-precision Loop body capturing a low-precision outer-scope activation must reconcile it
    with a ``Cast`` so the subgraph stays a single precision (regression test for bug 6058841;
    control-flow subgraph capture). Low-precision Loop/Scan bodies with float loop-carried inputs are
    tracked separately and not exercised here."""
    model, value_info_map, initializer_map, node_to_init_map = model_loop_subgraph_capture
    converter = PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        keep_io_types=keep_io_types,
        low_precision_type=low_precision_type,
    )
    converted_model = converter.convert(
        high_precision_nodes=["loop_node"], low_precision_nodes=["pre_mul"]
    )
    onnx.checker.check_model(converted_model)
    onnx.shape_inference.infer_shapes(converted_model, strict_mode=True, check_type=True)


def test_dynamic_rope_shapes_do_not_alias():
    """AutoCast must not alias unrelated unknown dimensions with one symbolic name."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", 2, "sequence", 64])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", 2, "sequence", 64])

    def int64_initializer(name, values):
        return numpy_helper.from_array(np.array(values, dtype=np.int64), name=name)

    initializers = [
        int64_initializer("width_index", 3),
        int64_initializer("two", 2),
        int64_initializer("unsqueeze_axis", [0]),
        int64_initializer("zero", [0]),
        int64_initializer("slice_axis", [3]),
        numpy_helper.from_array(np.ones((1, 1, 1, 64), dtype=np.float32), name="scale"),
    ]
    nodes = [
        helper.make_node("Shape", ["X"], ["shape"], name="shape"),
        helper.make_node("Gather", ["shape", "width_index"], ["width"], name="gather_width"),
        helper.make_node("Div", ["width", "two"], ["half_width"], name="half_width"),
        helper.make_node("Unsqueeze", ["width", "unsqueeze_axis"], ["width_1d"], name="width_1d"),
        helper.make_node(
            "Unsqueeze",
            ["half_width", "unsqueeze_axis"],
            ["half_width_1d"],
            name="half_width_1d",
        ),
        helper.make_node(
            "Slice",
            ["X", "half_width_1d", "width_1d", "slice_axis"],
            ["upper_half"],
            name="slice_upper_half",
        ),
        helper.make_node(
            "Slice",
            ["X", "zero", "half_width_1d", "slice_axis"],
            ["lower_half"],
            name="slice_lower_half",
        ),
        helper.make_node("Neg", ["upper_half"], ["negated_half"], name="negate"),
        helper.make_node(
            "Concat",
            ["negated_half", "lower_half"],
            ["rotated"],
            name="rotate_half",
            axis=3,
        ),
        helper.make_node("Mul", ["rotated", "scale"], ["Y"], name="rope_mul"),
    ]
    value_info = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", 2, "sequence", width])
        for name, width in [
            ("upper_half", 32),
            ("lower_half", 32),
            ("negated_half", 32),
            ("rotated", 64),
        ]
    ]
    graph = helper.make_graph(nodes, "dynamic_rope", [x], [y], initializers, value_info=value_info)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = LATEST_IR_VERSION_SUPPORTED_BY_ORT

    converted_model = convert_to_f16(model, keep_io_types=True)

    onnx.checker.check_model(converted_model)
    assert all(
        dim.dim_param != "unk"
        for value in [*converted_model.graph.value_info, *converted_model.graph.output]
        for dim in value.type.tensor_type.shape.dim
    )
    value_info_map = {value.name: value for value in converted_model.graph.value_info}
    half_width = value_info_map["upper_half"].type.tensor_type.shape.dim[3]
    full_width = value_info_map["rotated"].type.tensor_type.shape.dim[3]
    for width, expected in [(half_width, 32), (full_width, 64)]:
        if width.HasField("dim_value"):
            assert width.dim_value == expected
        else:
            assert width.dim_param
    assert half_width != full_width

    session = ort.InferenceSession(
        converted_model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    output = session.run(None, {"X": np.ones((1, 2, 5, 64), dtype=np.float32)})[0]

    assert output.shape == (1, 2, 5, 64)
    np.testing.assert_array_equal(output[..., :32], -1)
    np.testing.assert_array_equal(output[..., 32:], 1)


@pytest.mark.parametrize("nodes_to_exclude", [None, ["matmul"]])
@pytest.mark.parametrize("keep_io_types", [False, True])
def test_output_dims_survive_shape_inference_fallback(monkeypatch, keep_io_types, nodes_to_exclude):
    """Output dims that type-only inference cannot re-derive must keep their original value."""
    weight = numpy_helper.from_array(np.ones((3, 4), dtype=np.float32), name="weight")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["X", "weight"], ["Y"], name="matmul")],
        "matmul",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", 3])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", 4])],
        [weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = LATEST_IR_VERSION_SUPPORTED_BY_ORT

    def failing_infer_shapes(*args, **kwargs):
        raise RuntimeError("forced ONNX shape inference failure")

    # Force infer_types onto its type-only fallback, which cannot re-derive cleared dims. Keeping
    # the output's producer in FP32 adds a cast that cleanup later renames to the graph output.
    monkeypatch.setattr(onnx_utils, "infer_shapes", failing_infer_shapes)
    converted_model = convert_to_f16(
        model, keep_io_types=keep_io_types, nodes_to_exclude=nodes_to_exclude
    )

    output_dims = converted_model.graph.output[0].type.tensor_type.shape.dim
    assert [dim.dim_param or dim.dim_value for dim in output_dims] == ["batch", 4]
    assert onnx_utils.get_output_shapes(converted_model) == {"Y": [1, 4]}


@pytest.mark.parametrize("kind", ["sanitizer", "converter"])
def test_default_plugin_lists_are_isolated(simple_model, kind):
    model, value_info_map, initializer_map, node_to_init_map = simple_model

    def create():
        if kind == "sanitizer":
            return GraphSanitizer(model)
        return PrecisionConverter(model, value_info_map, initializer_map, node_to_init_map)

    first = create()
    first.trt_plugins.append("custom_plugin.so")
    assert create().trt_plugins == []


def test_tensor_block_dict_does_not_change_default_skip_rules(simple_model):
    model, value_info_map, initializer_map, node_to_init_map = simple_model
    PrecisionConverter(
        model,
        value_info_map,
        initializer_map,
        node_to_init_map,
        tensor_block_dict={"Add": {"inp": [0, 1]}},
    )
    converter = PrecisionConverter(model, value_info_map, initializer_map, node_to_init_map)
    assert "Add" not in converter.skip_inputs_map
