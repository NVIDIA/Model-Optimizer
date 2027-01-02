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

"""Tests for the attention-aware FP8 ONNX graph rewrites in ``FP8QuantExporter``."""

import ml_dtypes
import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest
from onnx import TensorProto, helper, numpy_helper, shape_inference
from onnx.reference import ReferenceEvaluator

from modelopt.onnx.export.fp8_exporter import FP8QuantExporter


def _var(name):
    return gs.Variable(name, dtype=np.float32)


def _qdq(src):
    """Build ``QuantizeLinear → DequantizeLinear`` and return [Q, DQ], dq_out."""
    scale = gs.Constant("scale", np.array(0.1, dtype=np.float32))
    q_out, dq_out = _var("q_out"), _var("dq_out")
    return [
        gs.Node(op="QuantizeLinear", inputs=[src, scale], outputs=[q_out]),
        gs.Node(op="DequantizeLinear", inputs=[q_out, scale], outputs=[dq_out]),
    ], dq_out


def _graph(nodes, inputs, outputs):
    return gs.Graph(nodes=nodes, inputs=inputs, outputs=outputs, opset=19)


def test_move_mul_before_qdq_rewrites_dq_mul_matmul_pattern():
    """``DQ → Mul(const) → MatMul`` collapses to ``Mul → Q → DQ → MatMul``."""
    x, k, y, mul_out = _var("x"), _var("k"), _var("y"), _var("mul_out")
    qdq_nodes, dq_out = _qdq(x)
    mul = gs.Node(
        op="Mul",
        inputs=[dq_out, gs.Constant("c", np.array(0.5, dtype=np.float32))],
        outputs=[mul_out],
    )
    mm = gs.Node(op="MatMul", inputs=[mul_out, k], outputs=[y])
    graph = _graph([*qdq_nodes, mul, mm], [x, k], [y])

    assert FP8QuantExporter._move_mul_before_qdq(graph) == 1
    q = next(n for n in graph.nodes if n.op == "QuantizeLinear")
    assert q.inputs[0].inputs[0].op == "Mul"


def test_move_transpose_before_qdq_rewrites_dq_transpose_matmul_pattern():
    """``DQ → Transpose → MatMul`` collapses to ``Transpose → Q → DQ → MatMul``."""
    k_in, q_in, scores, t_out = _var("k_in"), _var("q_in"), _var("scores"), _var("t_out")
    qdq_nodes, dq_out = _qdq(k_in)
    t = gs.Node(op="Transpose", inputs=[dq_out], outputs=[t_out], attrs={"perm": [0, 2, 1]})
    mm = gs.Node(op="MatMul", inputs=[q_in, t_out], outputs=[scores])
    graph = _graph([*qdq_nodes, t, mm], [k_in, q_in], [scores])

    assert FP8QuantExporter._move_transpose_before_qdq(graph) == 1
    q = next(n for n in graph.nodes if n.op == "QuantizeLinear")
    assert q.inputs[0].inputs[0].op == "Transpose"


@pytest.mark.parametrize(
    ("raw_dtype", "expected_dtype"),
    [
        (np.float32, np.float32),
        (None, None),
        (TensorProto.UNDEFINED, None),
        (TensorProto.BFLOAT16, ml_dtypes.bfloat16),
        (np.int64(TensorProto.BFLOAT16), ml_dtypes.bfloat16),
    ],
)
def test_insert_qdq_after_softmax_adds_fixed_scale_q_dq(raw_dtype, expected_dtype):
    """Check the fixed scale and the dtype seen by MatMul.

    Args:
        raw_dtype: GraphSurgeon dtype of the Softmax input and output.
        expected_dtype: Dequantized dtype, or None for an untyped output.

    Returns:
        None.

    Raises:
        AssertionError: If the rewrite changes the scale or output type.
    """
    scores, v, y, sm_out = _var("scores"), _var("v"), _var("y"), _var("sm_out")
    scores.dtype = sm_out.dtype = v.dtype = y.dtype = raw_dtype
    sm = gs.Node(op="Softmax", inputs=[scores], outputs=[sm_out], attrs={"axis": -1})
    mm = gs.Node(op="MatMul", inputs=[sm_out, v], outputs=[y])
    graph = _graph([sm, mm], [scores, v], [y])

    assert FP8QuantExporter._insert_qdq_after_softmax(graph) == 1
    q = next(n for n in graph.nodes if n.op == "QuantizeLinear")
    dq = mm.inputs[0].inputs[0]
    assert mm.inputs[0].dtype == expected_dtype
    scale = np.array(1.0 / 448.0, dtype=expected_dtype or np.float32)
    for node in (q, dq):
        np.testing.assert_array_equal(node.inputs[1].values, scale, strict=True)


@pytest.mark.parametrize("dtype", [TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16])
@pytest.mark.parametrize("metadata", ["inferred", "undefined", "omitted"])
def test_fp8_softmax_export(dtype, metadata):
    """Check Softmax probabilities through a real ONNX export.

    Args:
        dtype: ONNX element type of the attention graph.
        metadata: How the graph describes the Softmax output.

    Returns:
        None.

    Raises:
        AssertionError: If export changes the dtype or misquantizes probabilities.
    """
    np_dtype = helper.tensor_dtype_to_np_dtype(dtype)
    # An identity value matrix exposes the dequantized probabilities directly.
    v = numpy_helper.from_array(np.eye(2, dtype=np_dtype), "v")
    graph = helper.make_graph(
        [
            helper.make_node("Softmax", ["scores"], ["probs"], name="attn", axis=-1),
            helper.make_node("MatMul", ["probs", "v"], ["y"]),
        ],
        "attention",
        [helper.make_tensor_value_info("scores", dtype, [2, 2])],
        [helper.make_tensor_value_info("y", dtype, [2, 2])],
        [v],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    if metadata == "inferred":
        model = shape_inference.infer_shapes(model)
    elif metadata == "undefined":
        model.graph.value_info.append(
            helper.make_tensor_value_info("probs", TensorProto.UNDEFINED, [2, 2])
        )
    exported = FP8QuantExporter.process_model(model)
    onnx.checker.check_model(exported, full_check=True)
    initializers = {i.name: i.data_type for i in exported.graph.initializer}
    assert initializers["attn/softmax_q_scale"] == initializers["attn/softmax_dq_scale"] == dtype
    types = {info.name: info.type.tensor_type.elem_type for info in exported.graph.value_info}
    assert types["attn/dq_output"] == dtype

    feeds = {"scores": np.array([[0, 128], [0, 1]], dtype=np_dtype)}
    expected = ReferenceEvaluator(model).run(None, feeds)[0]
    actual = ReferenceEvaluator(exported).run(None, feeds)[0]
    assert np.isfinite(actual).all()
    assert actual[0, 1] == 1.0
    np.testing.assert_allclose(actual.astype(np.float32), expected.astype(np.float32), rtol=0.06)


@pytest.mark.parametrize("dtype", [TensorProto.FLOAT16, TensorProto.BFLOAT16])
@pytest.mark.parametrize("metadata", ["undefined", "omitted"])
def test_fp8_softmax_export_without_score_dtype(dtype, metadata):
    """Check Q/DQ types when the attention scores have no value_info.

    Args:
        dtype: Element type of the attention inputs and output.
        metadata: How the graph describes the Softmax output.

    Returns:
        None.

    Raises:
        AssertionError: If the exported Q/DQ scales have the wrong type.
    """
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["q", "kt"], ["s"]),
            helper.make_node("Softmax", ["s"], ["p"], name="attn", axis=-1),
            helper.make_node("MatMul", ["p", "v"], ["y"]),
        ],
        "attention",
        [helper.make_tensor_value_info(name, dtype, [2, 2]) for name in ("q", "kt", "v")],
        [helper.make_tensor_value_info("y", dtype, [2, 2])],
    )
    if metadata == "undefined":
        graph.value_info.append(helper.make_tensor_value_info("p", TensorProto.UNDEFINED, [2, 2]))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    exported = FP8QuantExporter.process_model(model)
    onnx.checker.check_model(exported, full_check=True)
    initializers = {i.name: i.data_type for i in exported.graph.initializer}
    assert initializers["attn/softmax_q_scale"] == initializers["attn/softmax_dq_scale"] == dtype


@pytest.mark.parametrize(
    "rewrite", ["_move_mul_before_qdq", "_move_transpose_before_qdq", "_insert_qdq_after_softmax"]
)
def test_rewrites_skip_when_non_matmul_consumer_exists(rewrite):
    """Every MHA rewrite must skip when the candidate tensor fans out to a non-MatMul branch."""
    x, k, y_mm, y_side, shared = _var("x"), _var("k"), _var("y_mm"), _var("y_side"), _var("shared")

    if rewrite == "_move_mul_before_qdq":
        qdq_nodes, dq_out = _qdq(x)
        producer = gs.Node(
            op="Mul",
            inputs=[dq_out, gs.Constant("c", np.array(0.5, dtype=np.float32))],
            outputs=[shared],
        )
        prelude = [*qdq_nodes, producer]
    elif rewrite == "_move_transpose_before_qdq":
        qdq_nodes, dq_out = _qdq(x)
        producer = gs.Node(
            op="Transpose", inputs=[dq_out], outputs=[shared], attrs={"perm": [1, 0]}
        )
        prelude = [*qdq_nodes, producer]
    else:
        prelude = [gs.Node(op="Softmax", inputs=[x], outputs=[shared], attrs={"axis": -1})]

    graph = _graph(
        [
            *prelude,
            gs.Node(op="MatMul", inputs=[shared, k], outputs=[y_mm]),
            gs.Node(op="Relu", inputs=[shared], outputs=[y_side]),
        ],
        [x, k],
        [y_mm, y_side],
    )
    assert getattr(FP8QuantExporter, rewrite)(graph) == 0
