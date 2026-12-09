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

import gc
import json
import os
import tempfile
import weakref
from collections import OrderedDict
from unittest.mock import Mock

import numpy as np
import onnx
import onnxruntime as ort
import polygraphy.backend.onnx as polygraphy_onnx
import polygraphy.backend.onnxrt as polygraphy_onnxrt
import pytest
from _test_utils.onnx.lib_test_models import build_if_outer_scope_model
from onnx import TensorProto, helper, numpy_helper
from polygraphy.comparator import Comparator

import modelopt.onnx.utils as onnx_utils
from modelopt.onnx.autocast.referencerunner import ReferenceRunner, TensorStats


def create_multi_io_model():
    # Create a model with 2 inputs and 2 outputs
    # y1 = x1 + x2
    # y2 = x1 * x2
    input1_shape = [1, 3]
    input2_shape = [1, 3]
    x1 = helper.make_tensor_value_info("X1", TensorProto.FLOAT, input1_shape)
    x2 = helper.make_tensor_value_info("X2", TensorProto.FLOAT, input2_shape)
    y1 = helper.make_tensor_value_info("X1", TensorProto.FLOAT, [1, 3])
    y2 = helper.make_tensor_value_info("X2", TensorProto.FLOAT, [1, 3])

    add_node = helper.make_node("Add", ["X1", "X2"], ["Y1"], name="add")
    mul_node = helper.make_node("Mul", ["X1", "X2"], ["Y2"], name="mul")

    graph = helper.make_graph([add_node, mul_node], "model_multi_io", [x1, x2], [y1, y2])
    model = helper.make_model(graph, producer_name="model_multi_io")
    model.opset_import[0].version = 20
    model.ir_version = 10
    onnx.checker.check_model(model)
    model = onnx_utils.infer_shapes(model)
    return model


@pytest.fixture
def simple_model():
    return create_multi_io_model()


@pytest.fixture
def reference_runner(simple_model):
    return ReferenceRunner(simple_model)


def test_init(simple_model):
    """Test initialization of ReferenceRunner."""
    runner = ReferenceRunner(simple_model)
    assert sorted(runner.input_names) == ["X1", "X2"]
    assert isinstance(runner.model, onnx.ModelProto)


def test_get_ort_runner_uses_file_when_modified_byte_size_fails(monkeypatch, reference_runner):
    modified_model = Mock()
    modified_model.ByteSize.side_effect = ValueError("model size unavailable")
    check_external_data = Mock(return_value=False)
    save_onnx = Mock()
    bytes_from_onnx = Mock(side_effect=AssertionError("Byte serialization should not be used"))
    session_from_onnx = Mock(return_value="session")
    onnxrt_runner = Mock(return_value="runner")

    monkeypatch.setattr(onnx_utils, "check_model_uses_external_data", check_external_data)
    monkeypatch.setattr(onnx_utils, "save_onnx", save_onnx)
    monkeypatch.setattr(polygraphy_onnx, "BytesFromOnnx", bytes_from_onnx)
    monkeypatch.setattr(polygraphy_onnxrt, "SessionFromOnnx", session_from_onnx)
    monkeypatch.setattr(polygraphy_onnxrt, "OnnxrtRunner", onnxrt_runner)

    runners, model_temp_dir = reference_runner._get_ort_runner(lambda: modified_model)

    assert model_temp_dir is not None
    with model_temp_dir as model_temp_path:
        save_onnx.assert_called_once()
        model_path = save_onnx.call_args.args[1]
        assert runners == ["runner"]
        assert os.path.dirname(model_path) == model_temp_path
        check_external_data.assert_called_once_with(modified_model)
        modified_model.ByteSize.assert_called_once_with()
        save_onnx.assert_called_once_with(modified_model, model_path, save_as_external_data=True)
        bytes_from_onnx.assert_not_called()
        session_from_onnx.assert_called_once_with(model_path, providers=reference_runner.providers)
        onnxrt_runner.assert_called_once_with("session")


def test_run_cleans_model_tempdir_when_input_loading_fails(monkeypatch, reference_runner):
    model_temp_dir = Mock()
    monkeypatch.setattr(
        reference_runner, "_get_ort_runner", Mock(return_value=([], model_temp_dir))
    )
    monkeypatch.setattr(
        reference_runner,
        "_load_inputs",
        Mock(side_effect=ValueError("input loading failed")),
    )

    with pytest.raises(ValueError, match="input loading failed"):
        reference_runner.run()

    model_temp_dir.cleanup.assert_called_once_with()


@pytest.mark.parametrize("calibrate_per_node", [False, True])
def test_run_with_random_inputs(reference_runner, calibrate_per_node):
    """Test running inference with random inputs."""
    results = reference_runner.run(calibrate_per_node=calibrate_per_node)
    assert isinstance(results, OrderedDict)
    assert "Y1" in results
    assert "Y2" in results
    assert results["Y1"].shape == (1, 3)
    assert results["Y2"].shape == (1, 3)


@pytest.mark.parametrize("calibrate_per_node", [False, True])
def test_run_with_random_inputs_gqa_attention_mask(calibrate_per_node):
    """Random inputs keep GroupQueryAttention's seqlens_k, derived from attention_mask, valid."""
    rng = np.random.default_rng(0)
    hidden, num_heads, head_size, max_positions = 16, 2, 16, 8

    def weight(name, *shape):
        return numpy_helper.from_array(rng.standard_normal(shape).astype(np.float32), name)

    kv_shape = ["batch_size", 1, "past_sequence_length", head_size]
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["embed", "input_ids"], ["x"], name="embed"),
            *(
                helper.make_node("MatMul", ["x", f"w_{p}"], [p], name=f"{p}_proj")
                for p in ("q", "k", "v")
            ),
            # seqlens_k and total_sequence_length as onnxruntime-genai builder LLM exports compute them.
            helper.make_node("ReduceSum", ["attention_mask", "one_1d"], ["mask_sum"], name="sum"),
            helper.make_node("Sub", ["mask_sum", "one_1d"], ["seqlens_i64"], name="sub"),
            helper.make_node("Cast", ["seqlens_i64"], ["seqlens_k"], name="cast_s", to=6),
            helper.make_node("Shape", ["attention_mask"], ["mask_shape"], name="shape"),
            helper.make_node("Gather", ["mask_shape", "one"], ["total_i64"], name="total"),
            helper.make_node("Cast", ["total_i64"], ["total_seq"], name="cast_t", to=6),
            helper.make_node(
                "GroupQueryAttention",
                ["q", "k", "v", "past_key", "past_value", "seqlens_k", "total_seq", "cos", "sin"],
                ["Y", "present_key", "present_value"],
                name="gqa",
                domain="com.microsoft",
                num_heads=num_heads,
                kv_num_heads=1,
                do_rotary=1,
            ),
        ],
        "gqa_llm",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "seq"]),
            helper.make_tensor_value_info(
                "attention_mask", TensorProto.INT64, ["batch_size", "total"]
            ),
            helper.make_tensor_value_info("past_key", TensorProto.FLOAT, kv_shape),
            helper.make_tensor_value_info("past_value", TensorProto.FLOAT, kv_shape),
        ],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, None)
            for name in ("Y", "present_key", "present_value")
        ],
        [
            weight("embed", 4, hidden),
            weight("w_q", hidden, num_heads * head_size),
            weight("w_k", hidden, head_size),
            weight("w_v", hidden, head_size),
            weight("cos", max_positions, head_size // 2),
            weight("sin", max_positions, head_size // 2),
            numpy_helper.from_array(np.array([1], np.int64), "one_1d"),
            numpy_helper.from_array(np.array(1, np.int64), "one"),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )

    results = ReferenceRunner(onnx_utils.infer_shapes(model)).run(
        calibrate_per_node=calibrate_per_node
    )
    assert np.isfinite(results["Y"].absmax if calibrate_per_node else results["Y"]).all()


@pytest.mark.parametrize("calibrate_per_node", [False, True])
def test_run_with_random_inputs_rotary_position_ids(calibrate_per_node):
    """Random inputs keep RotaryEmbedding's integer position_ids at a valid position."""
    seq, hidden, num_heads, max_positions = 4, 16, 2, 8
    half_head = hidden // num_heads // 2
    graph = helper.make_graph(
        [
            helper.make_node(
                "RotaryEmbedding",
                ["X", "position_ids", "cos", "sin"],
                ["Y"],
                name="rope",
                domain="com.microsoft",
                num_heads=num_heads,
            ),
            helper.make_node("Cast", ["position_ids"], ["positions"], name="cast", to=1),
        ],
        "rotary",
        [
            helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, seq, hidden]),
            helper.make_tensor_value_info("position_ids", TensorProto.INT64, [1, seq]),
        ],
        [
            helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, seq, hidden]),
            helper.make_tensor_value_info("positions", TensorProto.FLOAT, [1, seq]),
        ],
        [
            numpy_helper.from_array(np.ones((max_positions, half_head), np.float32), "cos"),
            numpy_helper.from_array(np.zeros((max_positions, half_head), np.float32), "sin"),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )

    results = ReferenceRunner(model).run(calibrate_per_node=calibrate_per_node)
    positions = results["positions"]
    assert (positions.absmax if calibrate_per_node else np.abs(positions).max()) == 0
    assert np.isfinite(results["Y"].absmax if calibrate_per_node else results["Y"]).all()


def test_run_with_json_inputs(reference_runner):
    """Test running inference with JSON inputs."""
    # Create test inputs
    inputs = {
        "X1": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        "X2": np.array([[4.0, 5.0, 6.0]], dtype=np.float32),
    }

    # Save inputs to temporary JSON file
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        from polygraphy.json import save_json

        input_path = f.name
        save_json([inputs], input_path, description="test input data")
    try:
        results = reference_runner.run(input_path)
        assert isinstance(results, OrderedDict)
        assert "Y1" in results
        assert "Y2" in results
        assert results["Y1"].shape == (1, 3)
        assert results["Y2"].shape == (1, 3)
    finally:
        os.remove(input_path)


def test_run_with_npz_inputs(reference_runner):
    """Test running inference with NPZ inputs."""
    # Create test inputs
    inputs = {
        "X1": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        "X2": np.array([[4.0, 5.0, 6.0]], dtype=np.float32),
    }

    # Save inputs to temporary NPZ file
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        np.savez(f, **inputs)
        input_path = f.name

    try:
        results = reference_runner.run(input_path)
        assert isinstance(results, OrderedDict)
        assert "Y1" in results
        assert "Y2" in results
        assert results["Y1"].shape == (1, 3)
        assert results["Y2"].shape == (1, 3)
    finally:
        os.remove(input_path)


def test_run_with_dict_inputs(reference_runner):
    """Test running inference with dict inputs."""
    inputs = {
        "X1": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        "X2": np.array([[4.0, 5.0, 6.0]], dtype=np.float32),
    }
    results = reference_runner.run(inputs)
    assert isinstance(results, OrderedDict)
    assert "Y1" in results
    assert "Y2" in results
    assert results["Y1"].shape == (1, 3)
    assert results["Y2"].shape == (1, 3)


class TestPerNodeReferenceRunner:
    """Tests for memory-bounded per-node reference execution."""

    def test_oversized_single_node_uses_file_backed_inference_and_execution(self, monkeypatch):
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 32])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 32])
        weight = numpy_helper.from_array(np.eye(32, dtype=np.float32), name="weight")
        node = helper.make_node("MatMul", ["X", "weight"], ["Y"], name="matmul")
        graph = helper.make_graph([node], "matmul", [x], [y], [weight])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=10)
        infer_shapes_path_calls = []
        original_infer_shapes_path = onnx.shape_inference.infer_shapes_path

        def record_infer_shapes_path(*args, **kwargs):
            infer_shapes_path_calls.append(args)
            return original_infer_shapes_path(*args, **kwargs)

        monkeypatch.setattr(onnx.shape_inference, "infer_shapes_path", record_infer_shapes_path)
        monkeypatch.setattr(onnx.checker, "MAXIMUM_PROTOBUF", 1)
        inputs = {"X": np.arange(32, dtype=np.float32).reshape(1, 32)}

        with tempfile.TemporaryDirectory() as temp_dir:
            monkeypatch.setattr(tempfile, "tempdir", temp_dir)
            results = ReferenceRunner(model).run(inputs, calibrate_per_node=True)

            assert os.listdir(temp_dir) == []

        assert len(infer_shapes_path_calls) == 1
        assert results["Y"].shape == (1, 32)
        assert results["Y"].min_val == 0.0
        assert results["Y"].max_val == 31.0

    def test_single_node_model_copies_initializers_without_repeated_field_extend(self, monkeypatch):
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])
        weight = numpy_helper.from_array(np.eye(2, dtype=np.float32), name="weight")
        node = helper.make_node("MatMul", ["X", "weight"], ["Y"], name="matmul")
        graph = helper.make_graph([node], "matmul", [x], [y], [weight])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=10)
        runner = ReferenceRunner(model)
        original_make_graph = onnx.helper.make_graph

        def reject_initializer_extend(*args, **kwargs):
            initializers = kwargs.get("initializer", args[4] if len(args) > 4 else None)
            assert not initializers, "make_graph would copy initializers with repeated-field extend"
            return original_make_graph(*args, **kwargs)

        monkeypatch.setattr(onnx.helper, "make_graph", reject_initializer_extend)

        single_node_model = runner._make_single_node_model(
            node,
            ["X", "weight"],
            {"X": x, "Y": y},
            {"weight": weight},
            {"X": np.ones((1, 2), dtype=np.float32)},
        )

        assert single_node_model.graph.initializer[0].name == "weight"

    def test_casts_inputs_to_model_dtype(self, reference_runner):
        inputs = {
            "X1": np.array([[1.0, -2.0, 3.0]], dtype=np.float64),
            "X2": np.array([[4.0, 5.0, -6.0]], dtype=np.float64),
        }

        expected = reference_runner.run(inputs)
        actual = reference_runner.run(inputs, calibrate_per_node=True)

        for name, expected_value in expected.items():
            np.testing.assert_allclose(actual[name].absmax, np.max(np.abs(expected_value)))
            np.testing.assert_allclose(actual[name].min_val, np.min(expected_value))
            np.testing.assert_allclose(actual[name].max_val, np.max(expected_value))

    def test_uses_runtime_shape_for_intermediate_inputs(self):
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])
        stale_intermediate = helper.make_tensor_value_info("intermediate", TensorProto.FLOAT, [])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])
        graph = helper.make_graph(
            [
                helper.make_node("Identity", ["X"], ["intermediate"], name="identity"),
                helper.make_node("Relu", ["intermediate"], ["Y"], name="relu"),
            ],
            "stale_intermediate_shape",
            [x],
            [y],
            value_info=[stale_intermediate],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=10)
        runner = ReferenceRunner(model)
        inputs = {"X": np.arange(6, dtype=np.float32).reshape(2, 3)}

        expected = runner.run(inputs)
        actual = runner.run(inputs, calibrate_per_node=True)

        assert actual["intermediate"].shape == expected["intermediate"].shape
        assert actual["Y"].shape == expected["Y"].shape
        np.testing.assert_allclose(actual["Y"].max_val, np.max(expected["Y"]))

    def test_recovers_stale_intermediate_dtype(self):
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [2, 3])
        stale_intermediate = helper.make_tensor_value_info(
            "cast_output", TensorProto.FLOAT16, [2, 3]
        )
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])
        graph = helper.make_graph(
            [
                helper.make_node("Cast", ["X"], ["cast_output"], name="cast", to=TensorProto.FLOAT),
                helper.make_node("Relu", ["cast_output"], ["Y"], name="relu"),
            ],
            "stale_output_dtype",
            [x],
            [y],
            value_info=[stale_intermediate],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=10)
        runner = ReferenceRunner(model)
        inputs = {"X": np.arange(6, dtype=np.float16).reshape(2, 3)}

        expected = runner.run(inputs)
        actual = runner.run(inputs, calibrate_per_node=True)

        assert actual["Y"].shape == expected["Y"].shape
        np.testing.assert_allclose(actual["Y"].max_val, np.max(expected["Y"]))

    def test_random_inputs_preserve_explicit_zero_dimensions(self):
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 1])
        x_empty = helper.make_tensor_value_info("X_empty", TensorProto.FLOAT, [2, 0])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 1])
        graph = helper.make_graph(
            [
                helper.make_node(
                    "Concat", ["X", "X_empty"], ["concat_output"], name="concat", axis=1
                ),
                helper.make_node("Relu", ["concat_output"], ["Y"], name="relu"),
            ],
            "empty_input",
            [x, x_empty],
            [y],
            value_info=[helper.make_tensor_value_info("concat_output", TensorProto.FLOAT, [2, 1])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=10)

        results = ReferenceRunner(model).run(calibrate_per_node=True)

        assert results["X_empty"].shape == (2, 0)
        assert results["Y"].shape == (2, 1)

    def test_seeded_stochastic_node_restarts_for_each_batch(self):
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])
        random_output = helper.make_tensor_value_info("random_output", TensorProto.FLOAT, [1])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1])
        graph = helper.make_graph(
            [
                helper.make_node(
                    "RandomUniform",
                    [],
                    ["random_output"],
                    name="random",
                    shape=[1],
                    seed=7.0,
                ),
                helper.make_node("Add", ["X", "random_output"], ["Y"], name="add"),
            ],
            "seeded_random",
            [x],
            [y],
            value_info=[random_output],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=10)

        with tempfile.TemporaryDirectory() as temp_dir:
            for batch_index in range(2):
                np.savez(
                    os.path.join(temp_dir, f"batch_{batch_index}.npz"),
                    X=np.zeros((1,), dtype=np.float32),
                )
            runner = ReferenceRunner(model)
            default = runner.run(temp_dir)
            per_node = runner.run(temp_dir, calibrate_per_node=True)

        assert per_node["random_output"].min_val == per_node["random_output"].max_val
        assert default["random_output"].min_val != default["random_output"].max_val
        assert per_node["Y"].min_val == per_node["Y"].max_val
        assert default["Y"].min_val != default["Y"].max_val

    def test_disables_cpu_memory_arena(self, monkeypatch, reference_runner):
        session_options = []
        original_session_options = ort.SessionOptions

        def record_session_options():
            options = original_session_options()
            session_options.append(options)
            return options

        monkeypatch.setattr(ort, "SessionOptions", record_session_options)

        reference_runner.run(calibrate_per_node=True)

        assert session_options
        assert all(not options.enable_cpu_mem_arena for options in session_options)

    def test_matches_all_outputs(self, reference_runner):
        inputs = {
            "X1": np.array([[1.0, -2.0, 3.0]], dtype=np.float32),
            "X2": np.array([[4.0, 5.0, -6.0]], dtype=np.float32),
        }
        expected = reference_runner.run(inputs)
        actual = reference_runner.run(inputs, calibrate_per_node=True)

        assert actual.keys() == expected.keys()
        for name, expected_value in expected.items():
            assert isinstance(actual[name], TensorStats)
            np.testing.assert_allclose(actual[name].absmax, np.max(np.abs(expected_value)))
            np.testing.assert_allclose(actual[name].min_val, np.min(expected_value))
            np.testing.assert_allclose(actual[name].max_val, np.max(expected_value))
            assert actual[name].shape == expected_value.shape

    def test_supports_control_flow_captures(self):
        runner = ReferenceRunner(build_if_outer_scope_model(input_shape=(1, 3)))
        inputs = {
            "condition": np.array(True),
            "X": np.array([[1.0, -2.0, 3.0]], dtype=np.float32),
        }
        expected = runner.run(inputs)
        actual = runner.run(inputs, calibrate_per_node=True)

        np.testing.assert_allclose(actual["Y"].absmax, np.max(np.abs(expected["Y"])))
        np.testing.assert_allclose(actual["Y"].min_val, np.min(expected["Y"]))
        np.testing.assert_allclose(actual["Y"].max_val, np.max(expected["Y"]))
        assert actual["Y"].shape == expected["Y"].shape

    def test_preserves_local_functions(self):
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3])
        function = helper.make_function(
            "local",
            "Double",
            ["function_input"],
            ["function_output"],
            [
                helper.make_node(
                    "Add",
                    ["function_input", "function_input"],
                    ["function_output"],
                )
            ],
            opset_imports=[helper.make_opsetid("", 20)],
        )
        graph = helper.make_graph(
            [helper.make_node("Double", ["X"], ["Y"], domain="local", name="double")],
            "local_function_model",
            [x],
            [y],
        )
        model = helper.make_model(
            graph,
            functions=[function],
            opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid("local", 1)],
            ir_version=10,
        )
        runner = ReferenceRunner(model)

        results = runner.run(
            {"X": np.array([[1.0, -2.0, 3.0]], dtype=np.float32)},
            calibrate_per_node=True,
        )

        assert results["Y"].absmax == 6.0
        assert results["Y"].min_val == -4.0
        assert results["Y"].max_val == 6.0

    def test_multi_batch_preserves_first_runtime_shape(self):
        x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 3])
        y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 3])
        graph = helper.make_graph(
            [helper.make_node("Identity", ["X"], ["Y"], name="identity")],
            "dynamic_identity",
            [x],
            [y],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=10)
        runner = ReferenceRunner(model)

        with tempfile.TemporaryDirectory() as temp_dir:
            np.savez(
                os.path.join(temp_dir, "batch_001.npz"),
                X=np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
            )
            np.savez(
                os.path.join(temp_dir, "batch_002.npz"),
                X=np.array([[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float32),
            )

            results = runner.run(temp_dir, calibrate_per_node=True)

        assert results["Y"].shape == (1, 3)
        assert results["Y"].absmax == 9.0


def test_invalid_input_format(reference_runner):
    """Test error handling for invalid input format."""
    with pytest.raises(ValueError, match=r"Supported input types:.*"):
        reference_runner.run("invalid.txt")


def test_mismatched_input_names(reference_runner):
    """Test error handling for mismatched input names."""
    inputs = {
        "wrong_name1": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        "wrong_name2": np.array([[4.0, 5.0, 6.0]], dtype=np.float32),
    }

    with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
        from polygraphy.json import save_json

        input_path = f.name
        save_json([inputs], input_path, description="test input data")

    try:
        with pytest.raises(ValueError, match="Input names from ONNX model do not match"):
            reference_runner.run(input_path)
    finally:
        os.remove(input_path)


def test_invalid_json(reference_runner):
    """Test error handling for non-Polygraphy JSON format."""
    inputs = {"X1": [[1.0, 2.0, 3.0]], "X2": [[4.0, 5.0, 6.0]]}

    with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
        json.dump(inputs, f)
        input_path = f.name
    try:
        with pytest.raises(ValueError, match=r"Invalid input file\."):
            reference_runner.run(input_path)
    finally:
        os.remove(input_path)


def test_invalid_npz_file(reference_runner):
    """Test error handling for invalid NPZ file."""
    # Create a single numpy array and save as NPZ (incorrect format)
    data = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        np.save(f, data)
        input_path = f.name
    try:
        with pytest.raises(ValueError, match=r"Invalid input file\."):
            reference_runner.run(input_path)
    finally:
        os.remove(input_path)


def test_compare_outputs(reference_runner):
    """Test running with different inputs and comparing outputs."""
    # First run with input set 1
    inputs1 = {
        "X1": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        "X2": np.array([[4.0, 5.0, 6.0]], dtype=np.float32),
    }

    with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
        from polygraphy.json import save_json

        input_path = f.name
        save_json([inputs1], input_path, description="test input data 1")

    try:
        outputs1 = reference_runner.run(input_path)
        # Expected: Y1 = X1 + X2, Y2 = X1 * X2
        expected_y1 = inputs1["X1"] + inputs1["X2"]  # [5.0, 7.0, 9.0]
        expected_y2 = inputs1["X1"] * inputs1["X2"]  # [4.0, 10.0, 18.0]
        np.testing.assert_allclose(outputs1["Y1"], expected_y1)
        np.testing.assert_allclose(outputs1["Y2"], expected_y2)
    finally:
        os.remove(input_path)

    # Second run with input set 2
    inputs2 = {
        "X1": np.array([[2.0, 3.0, 4.0]], dtype=np.float32),
        "X2": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
    }

    with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
        from polygraphy.json import save_json

        input_path = f.name
        save_json([inputs2], input_path, description="test input data 2")

    try:
        outputs2 = reference_runner.run(input_path)
        # Expected: Y1 = X1 + X2, Y2 = X1 * X2
        expected_y1 = inputs2["X1"] + inputs2["X2"]  # [3.0, 5.0, 7.0]
        expected_y2 = inputs2["X1"] * inputs2["X2"]  # [2.0, 6.0, 12.0]
        np.testing.assert_allclose(outputs2["Y1"], expected_y1)
        np.testing.assert_allclose(outputs2["Y2"], expected_y2)
    finally:
        os.remove(input_path)


def test_tensor_stats():
    """Test TensorStats dataclass functionality."""
    stats = TensorStats(absmax=10.5, min_val=-5.0, max_val=10.5, shape=(2, 3))

    assert stats.absmax == 10.5
    assert stats.min_val == -5.0
    assert stats.max_val == 10.5
    assert stats.shape == (2, 3)
    assert stats.size == 6
    assert abs(stats) == 10.5  # Test __abs__ method


@pytest.mark.parametrize("calibrate_per_node", [False, True])
def test_run_with_multi_batch_npz_directory(reference_runner, calibrate_per_node):
    """Test running inference with directory containing multiple NPZ files."""
    # Create temporary directory with multiple NPZ files
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create batch 1
        inputs1 = {
            "X1": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
            "X2": np.array([[4.0, 5.0, 6.0]], dtype=np.float32),
        }
        np.savez(os.path.join(temp_dir, "batch_001.npz"), **inputs1)

        # Create batch 2
        inputs2 = {
            "X1": np.array([[2.0, 3.0, 4.0]], dtype=np.float32),
            "X2": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        }
        np.savez(os.path.join(temp_dir, "batch_002.npz"), **inputs2)

        # Create batch 3
        inputs3 = {
            "X1": np.array([[5.0, 6.0, 7.0]], dtype=np.float32),
            "X2": np.array([[8.0, 9.0, 10.0]], dtype=np.float32),
        }
        np.savez(os.path.join(temp_dir, "batch_003.npz"), **inputs3)

        # Run with directory path
        results = reference_runner.run(temp_dir, calibrate_per_node=calibrate_per_node)

        # Should return TensorStats objects for multi-batch
        assert isinstance(results, OrderedDict)
        assert "Y1" in results
        assert "Y2" in results

        # Check that results are TensorStats objects
        assert isinstance(results["Y1"], TensorStats)
        assert isinstance(results["Y2"], TensorStats)

        # Verify aggregated statistics
        # Y1 = X1 + X2
        # Batch 1: [5.0, 7.0, 9.0]
        # Batch 2: [3.0, 5.0, 7.0]
        # Batch 3: [13.0, 15.0, 17.0]
        assert results["Y1"].absmax == 17.0
        assert results["Y1"].min_val == 3.0
        assert results["Y1"].max_val == 17.0
        assert results["Y1"].shape == (1, 3)

        # Y2 = X1 * X2
        # Batch 1: [4.0, 10.0, 18.0]
        # Batch 2: [2.0, 6.0, 12.0]
        # Batch 3: [40.0, 54.0, 70.0]
        assert results["Y2"].absmax == 70.0
        assert results["Y2"].min_val == 2.0
        assert results["Y2"].max_val == 70.0
        assert results["Y2"].shape == (1, 3)


def test_run_with_empty_npz_directory(reference_runner):
    """Test error handling for empty NPZ directory."""
    with (
        tempfile.TemporaryDirectory() as temp_dir,
        pytest.raises(ValueError, match="No NPZ files found in directory"),
    ):
        reference_runner.run(temp_dir)


def test_single_batch_backward_compatibility(reference_runner):
    """Test that single batch still returns raw numpy arrays (backward compatibility)."""
    inputs = {
        "X1": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        "X2": np.array([[4.0, 5.0, 6.0]], dtype=np.float32),
    }

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        np.savez(f, **inputs)
        input_path = f.name

    try:
        results = reference_runner.run(input_path)
        # Single batch should return raw numpy arrays, not TensorStats
        assert isinstance(results, OrderedDict)
        assert "Y1" in results
        assert "Y2" in results
        assert isinstance(results["Y1"], np.ndarray)
        assert isinstance(results["Y2"], np.ndarray)
        assert not isinstance(results["Y1"], TensorStats)
        assert not isinstance(results["Y2"], TensorStats)
    finally:
        os.remove(input_path)


def test_single_batch_with_string_output_is_not_reduced(reference_runner, monkeypatch):
    """A single batch of non-numeric data must not require numeric reduction.

    Regression test: streaming now folds every batch into the running
    statistics immediately, even when there turns out to be only one, so a
    STRING-typed output reached np.abs on a STRING array and raised TypeError
    before the raw-array return path -- something the old, non-streaming
    aggregation never hit, since it checked the batch count before doing any
    numeric reduction at all.

    Comparator.run is patched to a single STRING-output batch instead of
    running the model end to end: a real run reaches polygraphy's tensorrt
    importer to format output metadata, which reads trt.float32 unguarded, so
    the test would otherwise depend on the environment's tensorrt module
    having that attribute (#2553 CI review).
    """
    out = np.array([["1", "2", "3"]])
    monkeypatch.setattr(
        Comparator, "run", staticmethod(lambda *a, **k: iter([[("onnxrt", [{"Y": out}])]]))
    )
    runner = reference_runner
    inputs = {
        "X1": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        "X2": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
    }

    results = runner.run(inputs)

    assert isinstance(results, OrderedDict)
    assert results["Y"] is out
    assert not isinstance(results["Y"], TensorStats)


def test_multi_batch_aggregation_statistics(reference_runner):
    """Test that multi-batch aggregation correctly computes statistics across batches."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create batches with different value ranges
        # Batch 1: small values
        inputs1 = {
            "X1": np.array([[-1.0, 0.0, 1.0]], dtype=np.float32),
            "X2": np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        }
        np.savez(os.path.join(temp_dir, "batch_001.npz"), **inputs1)

        # Batch 2: large values
        inputs2 = {
            "X1": np.array([[-10.0, 0.0, 10.0]], dtype=np.float32),
            "X2": np.array([[5.0, 6.0, 7.0]], dtype=np.float32),
        }
        np.savez(os.path.join(temp_dir, "batch_002.npz"), **inputs2)

        # Batch 3: mixed values
        inputs3 = {
            "X1": np.array([[5.0, -5.0, 0.0]], dtype=np.float32),
            "X2": np.array([[2.0, 3.0, 4.0]], dtype=np.float32),
        }
        np.savez(os.path.join(temp_dir, "batch_003.npz"), **inputs3)

        results = reference_runner.run(temp_dir)

        # Y1 = X1 + X2
        # Batch 1: [0.0, 2.0, 4.0] -> absmax=4.0, min=0.0, max=4.0
        # Batch 2: [-5.0, 6.0, 17.0] -> absmax=17.0, min=-5.0, max=17.0
        # Batch 3: [7.0, -2.0, 4.0] -> absmax=7.0, min=-2.0, max=7.0
        # Aggregated: absmax=17.0, min=-5.0, max=17.0
        assert results["Y1"].absmax == 17.0
        assert results["Y1"].min_val == -5.0
        assert results["Y1"].max_val == 17.0

        # Y2 = X1 * X2
        # Batch 1: [-1.0, 0.0, 3.0] -> absmax=3.0, min=-1.0, max=3.0
        # Batch 2: [-50.0, 0.0, 70.0] -> absmax=70.0, min=-50.0, max=70.0
        # Batch 3: [10.0, -15.0, 0.0] -> absmax=15.0, min=-15.0, max=10.0
        # Aggregated: absmax=70.0, min=-50.0, max=70.0
        assert results["Y2"].absmax == 70.0
        assert results["Y2"].min_val == -50.0
        assert results["Y2"].max_val == 70.0


def test_multi_batch_does_not_accumulate_batches(reference_runner, monkeypatch):
    """Batches are folded as they stream in, so peak memory is independent of batch count."""
    batch_refs, array_refs = [], []
    concurrent, array_concurrent = [], []

    def spy(method):
        def wrapped(self, *args):
            batch_data = args[-1]
            # Track an output activation alongside the mapping: marking every tensor as an
            # output is what makes a batch big, and the arrays could outlive the mapping
            # that carried them. batch_data holds the input feed first, so index by name.
            batch_refs.append(weakref.ref(batch_data))
            array_refs.append(weakref.ref(batch_data["Y1"]))
            gc.collect()
            concurrent.append(sum(ref() is not None for ref in batch_refs))
            array_concurrent.append(sum(ref() is not None for ref in array_refs))
            return method(self, *args)

        return wrapped

    # Spy only on _fold_tensor_stats: it now runs once per batch, including the
    # first, so wrapping _init_tensor_stats too would double-count the first
    # batch's mapping and array (it is reachable from both spies at once) and
    # inflate every concurrency count that follows.
    monkeypatch.setattr(
        ReferenceRunner, "_fold_tensor_stats", spy(ReferenceRunner._fold_tensor_stats)
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        for i in range(5):
            np.savez(
                os.path.join(temp_dir, f"batch_{i:03d}.npz"),
                X1=np.full((1, 3), i, dtype=np.float32),
                X2=np.full((1, 3), i + 1, dtype=np.float32),
            )
        results = reference_runner.run(temp_dir)

    assert len(concurrent) == 5, "every batch should reach the aggregator"
    assert max(concurrent) == 1, f"batches were retained instead of streamed: {concurrent}"
    assert max(array_concurrent) == 1, (
        f"batch activations were retained instead of streamed: {array_concurrent}"
    )
    # The streaming machinery is only worth testing if it still produces the right
    # numbers: X1=0..4, X2=1..5, Y1=X1+X2, Y2=X1*X2.
    assert results["X1"].absmax == 4.0
    assert results["X1"].min_val == 0.0
    assert results["X1"].max_val == 4.0
    assert results["X2"].absmax == 5.0
    assert results["X2"].min_val == 1.0
    assert results["X2"].max_val == 5.0
    assert results["Y1"].absmax == 9.0
    assert results["Y1"].min_val == 1.0
    assert results["Y1"].max_val == 9.0
    assert results["Y2"].absmax == 20.0
    assert results["Y2"].min_val == 0.0
    assert results["Y2"].max_val == 20.0


def test_multi_batch_nan_first_batch_does_not_poison_stats(reference_runner):
    """A NaN in the first batch must not lock a tensor's running stats at NaN.

    Seeding directly from the first batch (instead of sentinels folded through
    _fold_tensor_stats) breaks this: max(nan, 10.0) is nan because Python's max
    never replaces its first argument with a comparand that loses a NaN
    comparison, so a later finite batch could never clear the contamination.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        # Batch 1: Y1 = X1 + X2 contains a NaN.
        np.savez(
            os.path.join(temp_dir, "batch_001.npz"),
            X1=np.array([[np.nan, 0.0, 0.0]], dtype=np.float32),
            X2=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        )
        # Batch 2: all finite, with a clear absmax/min/max to assert on.
        np.savez(
            os.path.join(temp_dir, "batch_002.npz"),
            X1=np.array([[10.0, -3.0, 0.0]], dtype=np.float32),
            X2=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        )

        results = reference_runner.run(temp_dir)

        assert not np.isnan(results["Y1"].absmax)
        assert results["Y1"].absmax == 10.0
        assert results["Y1"].min_val == -3.0
        assert results["Y1"].max_val == 10.0
