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

import os
from pathlib import Path

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import onnxruntime as ort
import pytest
from _test_utils.onnx.lib_test_models import build_conv_isinf_model, build_conv_resize_model

import modelopt.onnx.autocast.convert as convert
import modelopt.onnx.autocast.graphsanitizer as graphsanitizer
import modelopt.onnx.autocast.utils as utils
import modelopt.onnx.utils as onnx_utils
from modelopt.onnx.autocast import convert_to_mixed_precision
from modelopt.onnx.autocast.__main__ import get_parser, main
from modelopt.onnx.autocast.convert import convert_to_f16
from modelopt.onnx.autocast.graphsanitizer import GraphSanitizer
from modelopt.onnx.autocast.logging_config import configure_logging

configure_logging("DEBUG")


@pytest.fixture
def simple_model():
    # Create a model with multiple nodes and initializers
    input_shape = [1, 5]
    x = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, input_shape)
    y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 3])

    # Create initializers
    gemm_weight = np.random.randn(5, 3).astype(np.float32)
    gemm_bias = np.random.randn(3).astype(np.float32)
    add_const = np.random.randn(1, 3).astype(np.float32)

    gemm_w_init = onnx.numpy_helper.from_array(gemm_weight, name="gemm_weight")
    gemm_b_init = onnx.numpy_helper.from_array(gemm_bias, name="gemm_bias")
    add_init = onnx.numpy_helper.from_array(add_const, name="add_const")

    # Create nodes
    gemm_node = onnx.helper.make_node(
        "Gemm", inputs=["X", "gemm_weight", "gemm_bias"], outputs=["gemm_out"], name="gemm_node"
    )

    add_node = onnx.helper.make_node(
        "Add", inputs=["gemm_out", "add_const"], outputs=["add_out"], name="add_node"
    )

    relu_node = onnx.helper.make_node("Relu", inputs=["add_out"], outputs=["Y"], name="relu_node")

    graph = onnx.helper.make_graph(
        [gemm_node, add_node, relu_node],
        "test_complex_graph",
        [x],
        [y],
        [gemm_w_init, gemm_b_init, add_init],
    )

    model = onnx.helper.make_model(graph)
    model.opset_import[0].version = 20
    model.ir_version = 10
    return model


@pytest.fixture
def temp_model_path(tmp_path, simple_model):
    model_path = tmp_path / "model.onnx"
    onnx.save(simple_model, str(model_path))
    return str(model_path)


@pytest.fixture
def temp_output_path(tmp_path):
    return str(tmp_path / "output_model.onnx")


def test_invalid_model_path():
    with pytest.raises(FileNotFoundError):
        convert_to_mixed_precision(onnx_path="nonexistent.onnx")


def test_convert_contrib_op_without_tensorrt(tmp_path, monkeypatch):
    x = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 4])
    y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 4])
    bias = onnx.numpy_helper.from_array(np.ones(4, dtype=np.float32), name="bias")
    node = onnx.helper.make_node("BiasGelu", ["X", "bias"], ["Y"], domain="com.microsoft")
    graph = onnx.helper.make_graph([node], "contrib_graph", [x], [y], [bias])
    model = onnx.helper.make_model(
        graph,
        opset_imports=[
            onnx.helper.make_opsetid("", 21),
            onnx.helper.make_opsetid("com.microsoft", 1),
        ],
        ir_version=10,
    )
    model_path = tmp_path / "contrib.onnx"
    onnx.save(model, model_path)
    providers = ["cpu"]
    monkeypatch.setattr(graphsanitizer, "TRT_PYTHON_AVAILABLE", False)

    converted = convert_to_mixed_precision(str(model_path), providers=providers, keep_io_types=True)

    assert providers == ["cpu"]
    assert (
        next(n for n in converted.graph.node if n.op_type == "BiasGelu").domain == "com.microsoft"
    )
    assert all(opset.domain != "trt.plugins" for opset in converted.opset_import)
    onnx.checker.check_model(converted)

    inputs = {"X": np.array([[-2.0, -0.5, 0.5, 2.0]], dtype=np.float32)}
    original_session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    converted_session = ort.InferenceSession(
        converted.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    np.testing.assert_allclose(
        converted_session.run(None, inputs)[0],
        original_session.run(None, inputs)[0],
        rtol=2e-3,
        atol=2e-3,
    )


def test_convert_contrib_rotary_embedding(tmp_path, monkeypatch):
    """AutoCast keeps ONNX Runtime's RotaryEmbedding in its contrib domain."""
    monkeypatch.setattr(graphsanitizer, "TRT_PYTHON_AVAILABLE", False)
    seq, hidden, num_heads, max_positions = 4, 16, 2, 8
    half_head = hidden // num_heads // 2
    rng = np.random.default_rng(0)
    angles = rng.uniform(0, np.pi, (max_positions, half_head)).astype(np.float32)
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node("MatMul", ["X", "W"], ["proj"], name="proj"),
            onnx.helper.make_node(
                "RotaryEmbedding",
                ["proj", "position_ids", "cos", "sin"],
                ["Y"],
                name="rope",
                domain="com.microsoft",
                num_heads=num_heads,
            ),
        ],
        "rotary",
        [
            onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, seq, hidden]),
            onnx.helper.make_tensor_value_info("position_ids", onnx.TensorProto.INT64, [1, seq]),
        ],
        [onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, seq, hidden])],
        [
            onnx.numpy_helper.from_array(
                rng.standard_normal((hidden, hidden), dtype=np.float32), name="W"
            ),
            onnx.numpy_helper.from_array(np.cos(angles), name="cos"),
            onnx.numpy_helper.from_array(np.sin(angles), name="sin"),
        ],
    )
    # Opset 14 predates ONNX's own RotaryEmbedding (opset 23), as in ONNX Runtime LLM exports.
    model = onnx.helper.make_model(
        graph,
        opset_imports=[
            onnx.helper.make_opsetid("", 14),
            onnx.helper.make_opsetid("com.microsoft", 1),
        ],
        ir_version=8,
    )
    model_path = tmp_path / "rotary.onnx"
    onnx.save(model, model_path)
    inputs = {
        "X": rng.standard_normal((1, seq, hidden), dtype=np.float32),
        "position_ids": np.arange(seq, dtype=np.int64)[None],
    }
    calibration_path = tmp_path / "calibration.npz"
    np.savez(calibration_path, **inputs)

    converted = convert_to_mixed_precision(
        str(model_path), calibration_data=str(calibration_path), keep_io_types=True
    )

    assert next(n for n in converted.graph.node if n.name == "rope").domain == "com.microsoft"
    original_session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    converted_session = ort.InferenceSession(
        converted.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    np.testing.assert_allclose(
        converted_session.run(None, inputs)[0],
        original_session.run(None, inputs)[0],
        rtol=1e-2,
        atol=1e-2,
    )


def test_convert_contrib_unique(tmp_path, monkeypatch):
    """AutoCast keeps ONNX Runtime's Unique, whose outputs differ from ONNX Unique, in its domain."""
    monkeypatch.setattr(graphsanitizer, "TRT_PYTHON_AVAILABLE", False)
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node("Relu", ["X"], ["relu"], name="relu"),
            onnx.helper.make_node(
                "Unique", ["relu"], ["Y", "idx", "counts"], name="unique", domain="com.microsoft"
            ),
        ],
        "unique",
        [onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [6])],
        [
            onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, ["unique"]),
            onnx.helper.make_tensor_value_info("idx", onnx.TensorProto.INT64, [6]),
            onnx.helper.make_tensor_value_info("counts", onnx.TensorProto.INT64, ["unique"]),
        ],
    )
    model = onnx.helper.make_model(
        graph,
        opset_imports=[
            onnx.helper.make_opsetid("", 21),
            onnx.helper.make_opsetid("com.microsoft", 1),
        ],
        ir_version=10,
    )
    model_path = tmp_path / "unique.onnx"
    onnx.save(model, model_path)

    converted = convert_to_mixed_precision(str(model_path), keep_io_types=True)

    assert next(n for n in converted.graph.node if n.name == "unique").domain == "com.microsoft"
    inputs = {"X": np.array([3, 1, 3, 2, 1, 3], dtype=np.float32)}
    original_session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    converted_session = ort.InferenceSession(
        converted.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    for converted_output, original_output in zip(
        converted_session.run(None, inputs), original_session.run(None, inputs), strict=True
    ):
        np.testing.assert_array_equal(converted_output, original_output)


@pytest.mark.parametrize("entry_point", ["convert_to_mixed_precision", "convert_to_f16"])
def test_convert_simplified_layer_norm(tmp_path, monkeypatch, entry_point):
    """AutoCast accepts ONNX Runtime's default-domain SimplifiedLayerNormalization."""
    # Start unregistered, as in a process that has not run quantize() first.
    onnx_utils._deregister_simplified_layer_norm_schema()
    monkeypatch.setattr(graphsanitizer, "TRT_PYTHON_AVAILABLE", False)
    rng = np.random.default_rng(0)
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node(
                "SimplifiedLayerNormalization", ["X", "scale"], ["normalized"], name="sln"
            ),
            onnx.helper.make_node("MatMul", ["normalized", "W"], ["Y"], name="matmul"),
        ],
        "simplified_layer_norm",
        [onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 4])],
        [onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 4])],
        [
            onnx.numpy_helper.from_array(np.ones(4, dtype=np.float32), name="scale"),
            onnx.numpy_helper.from_array(rng.standard_normal((4, 4), dtype=np.float32), name="W"),
        ],
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 21)], ir_version=10
    )
    model_path = tmp_path / "simplified_layer_norm.onnx"
    onnx.save(model, model_path)

    if entry_point == "convert_to_mixed_precision":
        converted = convert_to_mixed_precision(str(model_path), keep_io_types=True)
    else:
        converted = convert_to_f16(model, keep_io_types=True)

    onnx.checker.check_model(converted)
    initializer_types = {init.name: init.data_type for init in converted.graph.initializer}
    assert initializer_types["scale"] == onnx.TensorProto.FLOAT16
    assert initializer_types["W"] == onnx.TensorProto.FLOAT16
    inputs = {"X": rng.standard_normal((1, 4), dtype=np.float32)}
    original_session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    converted_session = ort.InferenceSession(
        converted.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    np.testing.assert_allclose(
        converted_session.run(None, inputs)[0],
        original_session.run(None, inputs)[0],
        rtol=2e-3,
        atol=2e-3,
    )


def test_setup_mappings(simple_model):
    simple_model = onnx_utils.infer_shapes(simple_model)
    value_info_map, initializer_map, node_to_init_map = utils.setup_mappings(simple_model)

    # Test value_info_map
    assert len(value_info_map) == 4  # X, Y, gemm_out, add_out
    assert all(name in value_info_map for name in ["X", "Y", "gemm_out", "add_out"])
    assert value_info_map["X"].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert value_info_map["Y"].type.tensor_type.elem_type == onnx.TensorProto.FLOAT

    # Test initializer_map
    assert len(initializer_map) == 3  # gemm_weight, gemm_bias, add_const
    assert all(name in initializer_map for name in ["gemm_weight", "gemm_bias", "add_const"])
    assert initializer_map["gemm_weight"].data_type == onnx.TensorProto.FLOAT
    assert initializer_map["gemm_bias"].data_type == onnx.TensorProto.FLOAT
    assert initializer_map["add_const"].data_type == onnx.TensorProto.FLOAT

    # Test node_to_init_map
    assert len(node_to_init_map) == 3  # gemm_node, add_node, relu_node
    assert "gemm_node" in node_to_init_map
    assert "add_node" in node_to_init_map
    assert "relu_node" in node_to_init_map
    assert len(node_to_init_map["gemm_node"]) == 2  # gemm_weight, gemm_bias
    assert len(node_to_init_map["add_node"]) == 1  # add_const
    assert len(node_to_init_map["relu_node"]) == 0  # no initializers


@pytest.mark.parametrize("keep_io_types", [True, False])
def test_convert_simple_model(temp_model_path, temp_output_path, keep_io_types):
    # Convert the model
    converted_model = convert_to_mixed_precision(
        onnx_path=temp_model_path, keep_io_types=keep_io_types
    )

    # Save the converted model
    onnx.save(converted_model, temp_output_path)

    assert isinstance(converted_model, onnx.ModelProto)
    assert Path(temp_output_path).exists()

    # Load and verify the saved model
    loaded_model = onnx.load(temp_output_path)
    if keep_io_types:
        assert len(loaded_model.graph.node) == 5
        assert loaded_model.graph.node[0].op_type == "Cast"
        assert loaded_model.graph.node[1].op_type == "Gemm"
        assert loaded_model.graph.node[2].op_type == "Add"
        assert loaded_model.graph.node[3].op_type == "Relu"
        assert loaded_model.graph.node[4].op_type == "Cast"
    else:
        assert len(loaded_model.graph.node) == 3
        assert loaded_model.graph.node[0].op_type == "Gemm"
        assert loaded_model.graph.node[1].op_type == "Add"
        assert loaded_model.graph.node[2].op_type == "Relu"

    # Verify input/output types
    expected_io_type = onnx.TensorProto.FLOAT if keep_io_types else onnx.TensorProto.FLOAT16
    assert loaded_model.graph.input[0].type.tensor_type.elem_type == expected_io_type
    assert loaded_model.graph.output[0].type.tensor_type.elem_type == expected_io_type

    onnx.checker.check_model(loaded_model)


def test_convert_with_per_node_calibration(temp_model_path):
    converted_model = convert_to_mixed_precision(onnx_path=temp_model_path, calibrate_per_node=True)

    assert isinstance(converted_model, onnx.ModelProto)
    onnx.checker.check_model(converted_model)


def test_convert_external_data_sanitizes_once_and_materializes_initializers(
    tmp_path, simple_model, monkeypatch
):
    model_path = tmp_path / "external_model.onnx"
    onnx.save_model(
        simple_model,
        model_path,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="external_model.data",
        size_threshold=0,
    )

    sanitize_calls = []
    original_sanitize = GraphSanitizer.sanitize

    def record_sanitize(sanitizer):
        initializer = sanitizer.model.graph.initializer[0]
        sanitize_calls.append(
            (sanitizer.onnx_path, initializer.data_location, bool(initializer.raw_data))
        )
        return original_sanitize(sanitizer)

    monkeypatch.setattr(GraphSanitizer, "sanitize", record_sanitize)

    converted_model = convert_to_mixed_precision(onnx_path=str(model_path), data_max=np.inf)

    assert sanitize_calls == [(str(model_path.resolve()), onnx.TensorProto.EXTERNAL, False)]
    for initializer in converted_model.graph.initializer:
        assert initializer.data_location != onnx.TensorProto.EXTERNAL
        assert not initializer.external_data
        assert initializer.raw_data
        assert initializer.data_type == onnx.TensorProto.FLOAT16
    onnx.checker.check_model(converted_model)


def test_convert_external_data_with_per_node_calibration(tmp_path, simple_model):
    model_path = tmp_path / "external_model.onnx"
    onnx.save_model(
        simple_model,
        model_path,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="external_model.data",
        size_threshold=0,
    )

    converted_model = convert_to_mixed_precision(onnx_path=str(model_path), calibrate_per_node=True)

    assert all(
        initializer.data_location != onnx.TensorProto.EXTERNAL
        for initializer in converted_model.graph.initializer
    )
    onnx.checker.check_model(converted_model)


def assert_input_precision(nodes, dtype="float16"):
    for node in nodes:
        for inp in node.inputs:
            assert inp.dtype == dtype, (
                f"Node of type {node.op} has type {inp.dtype} but should have type {dtype}"
            )
    return True


@pytest.mark.parametrize("opset_version", [13, 21])
def test_conv_isinf_conversion(tmp_path, opset_version):
    onnx_model = build_conv_isinf_model(opset_version)
    onnx_path = os.path.join(tmp_path, f"conv_isinf_model_opset{opset_version}.onnx")
    onnx.save(onnx_model, onnx_path)

    # Convert the model
    converted_model = convert_to_mixed_precision(onnx_path=onnx_path, keep_io_types=True)

    # Output model should be produced in the same tmp_path
    output_onnx_path = onnx_path.replace(".onnx", ".fp16.onnx")
    onnx.save(converted_model, output_onnx_path)

    # Load the output model
    graph = gs.import_onnx(converted_model)

    # Check that Conv is converted
    conv_nodes = [n for n in graph.nodes if "Conv" in n.op]
    assert assert_input_precision(conv_nodes)

    # Check that IsInf is running in the lowest supported precision:
    # - FP32 if opset < 20, or
    # - FP16 if opset >= 20
    isinf_nodes = [n for n in graph.nodes if n.op == "IsInf"]
    opset_version = onnx_utils.get_opset_version(converted_model)
    supported_dtype = "float32" if opset_version < 20 else "float16"
    assert assert_input_precision(isinf_nodes, dtype=supported_dtype)


def test_conv_resize_conversion(tmp_path):
    onnx_model = build_conv_resize_model()
    onnx_path = os.path.join(tmp_path, "conv_resize_model.onnx")
    onnx.save(onnx_model, onnx_path)

    # Convert the model
    converted_model = convert_to_mixed_precision(onnx_path=onnx_path)

    graph = gs.import_onnx(converted_model)

    # Check that Resize is correctly converted:
    # - Data and ROI inputs (indices 0 and 1) should be FP16
    # - The remaining inputs (scales/sizes) should be kept in their original precisions
    resize_node = next(n for n in graph.nodes if n.op == "Resize")
    assert all(inp.dtype == np.float16 for inp in resize_node.inputs[0:2]), (
        "Resize data and ROI inputs should be FP16"
    )
    assert resize_node.inputs[1].name != resize_node.inputs[2].name


@pytest.mark.parametrize("target_opset", [13, 17, 19, 21])
def test_opset_parameter(temp_model_path, target_opset):
    """Test that the opset parameter correctly sets the output model's opset version."""
    # Convert with specific opset
    converted_model = convert_to_mixed_precision(
        onnx_path=temp_model_path, low_precision_type="fp16", opset=target_opset
    )

    # Verify the output model has the correct opset
    output_opset = onnx_utils.get_opset_version(converted_model)
    assert output_opset >= target_opset, f"Expected opset >= {target_opset}, got {output_opset}"

    # Validate the model
    onnx.checker.check_model(converted_model)


def test_opset_fp16_warning(temp_model_path, caplog):
    """Test that a warning is issued when using fp16 with opset < 13."""
    # Convert with fp16 and very low opset
    converted_model = convert_to_mixed_precision(
        onnx_path=temp_model_path, low_precision_type="fp16", opset=11
    )

    # Check that a warning was logged
    assert "limited FP16 support" in caplog.text, (
        "Expected warning about FP16 support with low opset"
    )
    assert "Recommended minimum opset is 13" in caplog.text

    # Model should still be created
    assert isinstance(converted_model, onnx.ModelProto)


def test_opset_bf16_warning(temp_model_path, caplog):
    """Test that a warning is issued when using bf16 with opset < 22."""
    # Convert with bf16 and low opset
    converted_model = convert_to_mixed_precision(
        onnx_path=temp_model_path, low_precision_type="bf16", opset=13
    )

    # Check that a warning was logged
    assert "limited BF16 support" in caplog.text, (
        "Expected warning about BF16 support with low opset"
    )
    assert "Recommended minimum opset is 22" in caplog.text

    # Model should still be created
    assert isinstance(converted_model, onnx.ModelProto)


def test_opset_downgrade_warning(temp_model_path, caplog):
    """Test that a warning is issued when specified opset is lower than original model's opset."""
    # temp_model_path fixture creates a model with opset 20
    # Convert with lower opset
    converted_model = convert_to_mixed_precision(
        onnx_path=temp_model_path, low_precision_type="fp16", opset=13
    )

    # Check that a warning was logged about downgrading
    assert "lower than the original model's opset" in caplog.text, (
        "Expected warning about downgrading opset"
    )

    # Model should still be created
    assert isinstance(converted_model, onnx.ModelProto)


def test_opset_cli_argument(temp_model_path, tmp_path):
    """Test that the --opset CLI argument is properly parsed and used."""
    # Test the CLI with opset argument
    output_path = tmp_path / "test_output.onnx"
    args = [
        "--onnx_path",
        temp_model_path,
        "--output_path",
        str(output_path),
        "--opset",
        "21",
        "--low_precision_type",
        "fp16",
    ]

    result_model = main(args)

    # Verify the output model has the correct opset
    output_opset = onnx_utils.get_opset_version(result_model)
    assert output_opset >= 21, f"Expected opset >= 21, got {output_opset}"

    # Verify the file was created
    assert output_path.exists()

    # Load and validate the saved model
    saved_model = onnx.load(str(output_path))
    onnx.checker.check_model(saved_model)


def test_opset_parser_argument():
    """Test that the parser correctly accepts the --opset argument."""
    parser = get_parser()

    # Test parsing with opset
    args = parser.parse_args(["--onnx_path", "test.onnx", "--opset", "19"])
    assert args.opset == 19

    # Test parsing without opset (should be None)
    args = parser.parse_args(["--onnx_path", "test.onnx"])
    assert args.opset is None


def test_calibrate_per_node_parser_argument():
    parser = get_parser()

    args = parser.parse_args(["--onnx_path", "test.onnx", "--calibrate_per_node"])
    assert args.calibrate_per_node

    args = parser.parse_args(["--onnx_path", "test.onnx"])
    assert not args.calibrate_per_node


@pytest.fixture
def weakly_typed_topk_model():
    # TopK k (5) exceeds the static axis size (3), so ONNX shape inference cannot resolve it.
    x = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 3])
    out = onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1, 5])
    weight = onnx.numpy_helper.from_array(np.ones((1, 3), dtype=np.float32), name="weight")
    k = onnx.numpy_helper.from_array(np.array([5], dtype=np.int64), name="k")
    nodes = [
        onnx.helper.make_node("Add", ["X", "weight"], ["a"], name="add"),
        onnx.helper.make_node("TopK", ["a", "k"], ["vals", "inds"], axis=1, name="topk"),
        onnx.helper.make_node("Cast", ["inds"], ["out"], to=onnx.TensorProto.FLOAT, name="cast"),
    ]
    graph = onnx.helper.make_graph(nodes, "weakly_typed_topk", [x], [out], [weight, k])
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model


def test_convert_to_f16_falls_back_on_unresolvable_op(weakly_typed_topk_model):
    """A weakly-typed graph ONNX shape inference cannot resolve must still convert.

    The TopK ``k`` (5) exceeds the static axis size (3), so ONNX shape inference raises
    in strict mode (the same failure class as NVBug 6058907). ``convert_to_f16`` -- the
    path used by INT8 + ``--high_precision_dtype fp16`` quantization -- runs infer_types
    in strict mode and must fall back to standalone type inference instead of crashing,
    typing the TopK's int64 indices output that feeds the downstream Cast.
    """
    converted_model = convert_to_f16(weakly_typed_topk_model, keep_io_types=True)

    onnx.checker.check_model(converted_model)
    assert any(n.op_type == "TopK" for n in converted_model.graph.node)


@pytest.fixture
def custom_op_model_path(tmp_path):
    """A model whose second node is in a non-standard domain, so custom ops are detected."""
    x = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [2])
    y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [2])
    nodes = [
        onnx.helper.make_node("Identity", ["X"], ["t"], name="identity"),
        onnx.helper.make_node("MyPlugin", ["t"], ["Y"], name="plugin", domain="custom.ops"),
    ]
    graph = onnx.helper.make_graph(nodes, "custom_op_graph", [x], [y])
    model = onnx.helper.make_model(
        graph,
        opset_imports=[
            onnx.helper.make_opsetid("", 19),
            onnx.helper.make_opsetid("custom.ops", 1),
        ],
    )
    path = tmp_path / "custom_op.onnx"
    onnx.save(model, path)
    return str(path)


def test_custom_ops_trt_does_not_leak_into_provider_lists(
    custom_op_model_path, temp_model_path, monkeypatch
):
    """Adding 'trt' for custom ops must not mutate the default providers or a caller's list."""
    # Reading custom layers needs a TensorRT network, which the `onnx` extra does not install.
    monkeypatch.setattr(graphsanitizer, "TRT_PYTHON_AVAILABLE", True)
    monkeypatch.setattr(
        graphsanitizer, "get_custom_layers", lambda *args, **kwargs: (["plugin"], {})
    )
    monkeypatch.setattr(
        graphsanitizer, "infer_types_shapes_tensorrt", lambda model, *args, **kwargs: model
    )

    seen_providers = []

    class RecordingReferenceRunner:
        def __init__(self, model, providers, trt_plugins):
            seen_providers.append(list(providers))

        def run(self, calibration_data, *, calibrate_per_node=False):
            return {}

    monkeypatch.setattr(convert, "ReferenceRunner", RecordingReferenceRunner)

    convert_to_mixed_precision(onnx_path=custom_op_model_path)
    convert_to_mixed_precision(onnx_path=temp_model_path)
    assert seen_providers == [["trt", "cpu"], ["cpu"]]

    mine = ["cpu"]
    convert_to_mixed_precision(onnx_path=custom_op_model_path, providers=mine)
    assert seen_providers[-1] == ["trt", "cpu"]
    assert mine == ["cpu"]
