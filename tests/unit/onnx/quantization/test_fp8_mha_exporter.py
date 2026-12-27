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


def test_insert_qdq_after_softmax_adds_fixed_scale_q_dq():
    """Softmax → MatMul picks up ``Q → DQ`` with the fixed ``1/448`` scale."""
    scores, v, y, sm_out = _var("scores"), _var("v"), _var("y"), _var("sm_out")
    sm = gs.Node(op="Softmax", inputs=[scores], outputs=[sm_out], attrs={"axis": -1})
    mm = gs.Node(op="MatMul", inputs=[sm_out, v], outputs=[y])
    graph = _graph([sm, mm], [scores, v], [y])

    assert FP8QuantExporter._insert_qdq_after_softmax(graph) == 1
    q = next(n for n in graph.nodes if n.op == "QuantizeLinear")
    assert np.isclose(float(q.inputs[1].values), 1.0 / 448.0)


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


def _build_kv_cache_model(seq_len: int, export_key_cache: bool) -> onnx.ModelProto:
    shape = [1, 2, seq_len, 4]
    scale = numpy_helper.from_array(np.array(0.01, np.float32), "k_scale")
    zero = TensorProto(name="zero", data_type=TensorProto.FLOAT8E4M3FN, raw_data=b"\0")
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name in ("query", "key")
    ]
    outputs = [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 2, seq_len, seq_len])]
    dq_out_name = "present_key" if export_key_cache else "kdq"
    if export_key_cache:
        outputs.append(helper.make_tensor_value_info("present_key", TensorProto.FLOAT, shape))
    nodes = [
        helper.make_node("QuantizeLinear", ["key", "k_scale", "zero"], ["kq"], name="q"),
        helper.make_node("DequantizeLinear", ["kq", "k_scale", "zero"], [dq_out_name], name="dq"),
        helper.make_node("Transpose", [dq_out_name], ["kt"], name="transpose", perm=[0, 1, 3, 2]),
        helper.make_node("MatMul", ["query", "kt"], ["scores"], name="attention"),
    ]
    graph = helper.make_graph(nodes, "cache", inputs, outputs, [scale, zero])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    return model


@pytest.mark.parametrize("seq_len", [4, 3])
def test_fp8_exporter_preserves_graph_output_key_cache(seq_len):
    """Exported key-cache outputs must keep their layout and values after FP8 rewriting."""
    shape = [1, 2, seq_len, 4]
    model = _build_kv_cache_model(seq_len, export_key_cache=True)
    feeds = {
        "query": np.ones(shape, np.float32),
        "key": np.arange(np.prod(shape), dtype=np.float32).reshape(shape) * 0.1,
    }
    onnx.checker.check_model(model, full_check=True)
    before_scores, before_key = ReferenceEvaluator(model).run(None, feeds)

    after = FP8QuantExporter.process_model(model)
    onnx.checker.check_model(after, full_check=True)
    after_scores, after_key = ReferenceEvaluator(after).run(None, feeds)
    np.testing.assert_array_equal(after_scores, before_scores)
    np.testing.assert_array_equal(after_key, before_key)

    q_node = next(n for n in after.graph.node if n.op_type == "QuantizeLinear")
    assert q_node.input[0] == "key"


def test_fp8_exporter_moves_internal_non_square_transpose_preserves_shapes():
    """Moving an internal non-square Transpose updates Q/DQ value_info shapes consistently."""
    shape = [1, 2, 3, 4]
    model = shape_inference.infer_shapes(_build_kv_cache_model(seq_len=3, export_key_cache=False))
    feeds = {
        "query": np.ones(shape, np.float32),
        "key": np.arange(np.prod(shape), dtype=np.float32).reshape(shape) * 0.1,
    }
    onnx.checker.check_model(model, full_check=True)
    (before_scores,) = ReferenceEvaluator(model).run(None, feeds)

    after = FP8QuantExporter.process_model(model)
    onnx.checker.check_model(after, full_check=True)
    (after_scores,) = ReferenceEvaluator(after).run(None, feeds)
    np.testing.assert_array_equal(after_scores, before_scores)

    q_node = next(n for n in after.graph.node if n.op_type == "QuantizeLinear")
    transpose_node = next(n for n in after.graph.node if n.op_type == "Transpose")
    assert transpose_node.output[0] == q_node.input[0]


@pytest.mark.parametrize(
    ("rewrite", "with_transpose", "exposed_name", "exposure"),
    [
        ("_move_transpose_before_qdq", True, "q_out", "graph_output"),
        ("_move_transpose_before_qdq", True, "dq_out", "graph_output"),
        ("_move_transpose_before_qdq", True, "t_out", "graph_output"),
        ("_move_transpose_before_qdq", True, "q_out", "sibling_consumer"),
        ("_move_transpose_before_qdq", True, "dq_out", "sibling_consumer"),
        ("_move_mul_before_qdq", False, "q_out", "graph_output"),
        ("_move_mul_before_qdq", False, "dq_out", "graph_output"),
        ("_move_mul_before_qdq", False, "mul_out", "graph_output"),
        ("_move_mul_before_qdq", False, "q_out", "sibling_consumer"),
        ("_move_mul_before_qdq", False, "dq_out", "sibling_consumer"),
        ("_move_mul_before_qdq", True, "dq_out", "graph_output"),
        ("_move_mul_before_qdq", True, "t_out", "graph_output"),
        ("_move_mul_before_qdq", True, "dq_out", "sibling_consumer"),
        ("_move_mul_before_qdq", True, "t_out", "sibling_consumer"),
    ],
)
def test_move_before_qdq_skips_graph_output_or_fanout_tensors(
    rewrite, with_transpose, exposed_name, exposure
):
    """Q/DQ rewrites must skip when any rewritten or removed tensor escapes the chain."""
    x, q_in, scores = _var("x"), _var("q_in"), _var("scores")
    qdq_nodes, dq_out = _qdq(x)
    q_out = qdq_nodes[0].outputs[0]
    tensors = {"q_out": q_out, "dq_out": dq_out}
    nodes = [*qdq_nodes]
    tail = dq_out

    if with_transpose:
        t_out = _var("t_out")
        nodes.append(
            gs.Node(op="Transpose", inputs=[tail], outputs=[t_out], attrs={"perm": [1, 0]})
        )
        tensors["t_out"] = t_out
        tail = t_out

    if rewrite == "_move_mul_before_qdq":
        mul_out = _var("mul_out")
        nodes.append(
            gs.Node(
                op="Mul",
                inputs=[tail, gs.Constant("c", np.array(0.5, dtype=np.float32))],
                outputs=[mul_out],
            )
        )
        tensors["mul_out"] = mul_out
        tail = mul_out

    nodes.append(gs.Node(op="MatMul", inputs=[q_in, tail], outputs=[scores]))
    outputs = [scores]
    exposed = tensors[exposed_name]
    if exposure == "graph_output":
        outputs.append(exposed)
    else:
        side = _var("side")
        nodes.append(gs.Node(op="Identity", inputs=[exposed], outputs=[side]))
        outputs.append(side)

    graph = _graph(nodes, [x, q_in], outputs)
    assert getattr(FP8QuantExporter, rewrite)(graph) == 0
