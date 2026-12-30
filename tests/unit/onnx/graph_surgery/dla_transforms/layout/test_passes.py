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

"""Check variadic axis passes and coordinated native/public layout boundaries."""

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from onnxscript import ir

from modelopt.onnx.graph_surgery.dla_transforms.context import DlaGraph
from modelopt.onnx.graph_surgery.dla_transforms.layout.passes import (
    LayoutBoundaryCommit,
    SplitAxisLayout,
)


@pytest.mark.parametrize("output_count", [2, 4])
@pytest.mark.parametrize(
    ("shape", "axis", "mapped_axis"),
    [((2, 3), 1, 3), ((1, 1, 3, 2, 3), 2, 1), ((2, 3, 1, 1, 4), -4, -3)],
)
def test_split_axis_layout(output_count, shape, axis, mapped_axis):
    """Split remaps positive/negative axes through promotion and first-singleton collapse."""
    names = [f"y{i}" for i in range(output_count)]
    output_shape = list(shape)
    shape = list(shape)
    shape[axis] *= output_count
    source = helper.make_model(
        helper.make_graph(
            [helper.make_node("Split", ["x", "sizes"], names, axis=axis)],
            "split_layout",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
            [
                helper.make_tensor_value_info(name, TensorProto.FLOAT, output_shape)
                for name in names
            ],
            [numpy_helper.from_array(np.full(output_count, 3, np.int64), "sizes")],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    context = DlaGraph(ir.serde.deserialize_model(source))
    context.begin_layout()
    transform = SplitAxisLayout(context)
    assert context.apply_pass(transform).modified
    assert transform.transformed_nodes == 1
    assert not context.apply_pass(transform).modified
    context.apply_pass(LayoutBoundaryCommit(context))
    transformed = ir.serde.serialize_model(context.model)
    context.end_layout()
    onnx.checker.check_model(transformed, full_check=True)
    split = next(node for node in transformed.graph.node if node.op_type == "Split")
    assert len(split.output) == output_count
    assert next(attr.i for attr in split.attribute if attr.name == "axis") == mapped_axis
    feeds = {"x": np.arange(np.prod(shape), dtype=np.float32).reshape(shape)}
    for expected, actual in zip(
        ReferenceEvaluator(source).run(None, feeds),
        ReferenceEvaluator(transformed).run(None, feeds),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("op", "shapes", "attrs"),
    [
        ("Add", [(3, 3, 1, 4, 5), (1, 3, 1, 4, 5)], {}),
        ("Add", [(3, 3, 1, 4, 5), (3, 1, 4, 5)], {}),
        ("Where", [(1, 3, 1, 4, 5), (3, 3, 1, 4, 5), (3, 1, 1, 1, 5)], {}),
        ("Concat", [(2, 3, 1, 4, 5), (1, 3, 1, 4, 5)], {"axis": 0}),
        ("MatMul", [(3, 3, 1, 4, 5), (1, 3, 1, 5, 6)], {}),
        ("MatMul", [(3, 1, 1, 4, 5), (1, 3, 1, 5, 6)], {}),
        ("MatMul", [(2, 3, 1, 4, 5), (5, 6)], {}),
    ],
)
def test_five_dimensional_operands_follow_output_collapse(op, shapes, attrs):
    """Each operand drops its output's collapsed axis, not its own first singleton."""
    names = [f"x{i}" for i in range(len(shapes))]
    types = [
        TensorProto.BOOL if op == "Where" and i == 0 else TensorProto.FLOAT
        for i in range(len(shapes))
    ]
    source = onnx.shape_inference.infer_shapes(
        helper.make_model(
            helper.make_graph(
                [helper.make_node(op, names, ["y"], **attrs)],
                "aligned_layout",
                [
                    helper.make_tensor_value_info(name, dtype, shape)
                    for name, dtype, shape in zip(names, types, shapes)
                ],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
            ),
            opset_imports=[helper.make_opsetid("", 21)],
            ir_version=10,
        ),
        strict_mode=True,
    )
    context = DlaGraph(ir.serde.deserialize_model(source))
    context.begin_layout()
    context.apply_pass(LayoutBoundaryCommit(context))
    transformed = ir.serde.serialize_model(context.model)
    context.end_layout()

    onnx.checker.check_model(transformed, full_check=True)
    rng = np.random.default_rng(0)
    feeds = {
        name: rng.random(shape) > 0.5
        if dtype == TensorProto.BOOL
        else rng.random(shape, np.float32)
        for name, dtype, shape in zip(names, types, shapes)
    }
    expected = ReferenceEvaluator(source).run(None, feeds)[0]
    actual = ReferenceEvaluator(transformed).run(None, feeds)[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_five_dimensional_matmul_requires_unit_batch_axis():
    """Collapsing M would merge a batch axis into the matrix rows, so it stays unsupported."""
    shapes = [(2, 2, 2, 1, 4), (1, 1, 1, 4, 3)]
    source = onnx.shape_inference.infer_shapes(
        helper.make_model(
            helper.make_graph(
                [helper.make_node("MatMul", ["a", "b"], ["y"])],
                "matrix_collapse",
                [
                    helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
                    for name, shape in zip("ab", shapes)
                ],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
            ),
            opset_imports=[helper.make_opsetid("", 21)],
            ir_version=10,
        ),
        strict_mode=True,
    )
    context = DlaGraph(ir.serde.deserialize_model(source))
    context.begin_layout()
    with pytest.raises(NotImplementedError, match="unit batch axis"):
        context.apply_pass(LayoutBoundaryCommit(context))
    context.end_layout()


def test_split_restores_output_used_as_native_control():
    """An unchanged Split's control-only half is squeezed back from [1,1,1,2] to [2]."""
    source = onnx.shape_inference.infer_shapes(
        helper.make_model(
            helper.make_graph(
                [
                    helper.make_node("Split", ["x"], ["first", "dims"], axis=-1, num_outputs=2),
                    helper.make_node("ConstantOfShape", ["dims"], ["y"]),
                ],
                "split_control",
                [helper.make_tensor_value_info("x", TensorProto.INT64, [4])],
                [
                    helper.make_tensor_value_info("first", TensorProto.INT64, [2]),
                    helper.make_tensor_value_info("y", TensorProto.FLOAT, None),
                ],
            ),
            opset_imports=[helper.make_opsetid("", 21)],
            ir_version=10,
        ),
        strict_mode=True,
    )
    context = DlaGraph(ir.serde.deserialize_model(source))
    context.begin_layout()
    context.apply_pass(SplitAxisLayout(context))
    context.apply_pass(LayoutBoundaryCommit(context))
    transformed = ir.serde.serialize_model(context.model)
    context.end_layout()

    onnx.checker.check_model(transformed, full_check=True)
    producer = {output: node for node in transformed.graph.node for output in node.output}
    fill = next(node for node in transformed.graph.node if node.op_type == "ConstantOfShape")
    assert producer[fill.input[0]].op_type == "Squeeze"
    feeds = {"x": np.array([5, 6, 2, 3], np.int64)}
    for expected, actual in zip(
        ReferenceEvaluator(source).run(None, feeds),
        ReferenceEvaluator(transformed).run(None, feeds),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)


def _relu(shape):
    return [helper.make_node("Relu", ["x"], ["y"])], shape, shape, []


def _empty_slice_sum():
    """An empty intermediate whose public input and output are both nonempty."""
    nodes = [
        helper.make_node("Slice", ["x", "zero", "zero", "one"], ["empty"]),
        helper.make_node("ReduceSum", ["empty", "one"], ["y"]),
    ]
    controls = [
        numpy_helper.from_array(np.array([0], np.int64), "zero"),
        numpy_helper.from_array(np.array([1], np.int64), "one"),
    ]
    return nodes, (1, 3, 4, 5), (1, 1, 4, 5), controls


@pytest.mark.parametrize(
    "graph",
    [_relu((1, 0, 1, 4, 5)), _relu((3, 1, 0, 4, 5)), _relu((0, 1, 3)), _empty_slice_sum()],
)
def test_zero_sized_data_is_rejected(graph):
    """Zero-sized data, including intermediates, stops at planning; empty controls do not."""
    nodes, input_shape, output_shape, controls = graph
    source = helper.make_model(
        helper.make_graph(
            nodes,
            "zero_layout",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
            controls,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    model = ir.serde.deserialize_model(onnx.shape_inference.infer_shapes(source, strict_mode=True))
    with pytest.raises(NotImplementedError, match="zero-sized"):
        DlaGraph(model).begin_layout()


@pytest.mark.parametrize(
    "tail",
    [
        [helper.make_node("Cast", ["a"], ["y"], to=TensorProto.FLOAT)],
        [helper.make_node("Relu", ["a"], ["y"])],
        [helper.make_node("Sub", ["a", "b"], ["y"])],
    ],
)
def test_scalar_data_is_planned_through_its_producers(tail):
    """A rank-0 data tail still plans its reductions and their inputs as 4D."""
    source = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("ReduceMax", ["x"], ["a"], keepdims=0),
                helper.make_node("ReduceMin", ["x"], ["b"], keepdims=0),
                *tail,
            ],
            "scalar_tail",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    context = DlaGraph(
        ir.serde.deserialize_model(onnx.shape_inference.infer_shapes(source, strict_mode=True))
    )
    context.begin_layout()
    expected = {"x": (1, 1, 2, 3), "a": (1, 1, 1, 1), "y": (1, 1, 1, 1)}
    if tail[0].op_type == "Sub":
        expected["b"] = (1, 1, 1, 1)
    assert context.planned_shapes == expected
