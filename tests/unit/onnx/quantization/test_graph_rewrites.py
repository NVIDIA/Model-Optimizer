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

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from modelopt.onnx.quantization.graph_rewrites import (
    cast_custom_ops,
    convert_fp16_io,
    insert_fp8_mha_casts,
    remove_output_initializers,
    remove_redundant_cast_nodes,
)


def _model_with_initializer_outputs(names):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])
    initializers = [helper.make_tensor(name, TensorProto.FLOAT, [2], [1.0, 2.0]) for name in names]
    outputs = [y] + [helper.make_tensor_value_info(name, TensorProto.FLOAT, [2]) for name in names]
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])], "g", [x], outputs, initializer=initializers
    )
    return helper.make_model(graph)


@pytest.mark.parametrize("num_initializer_outputs", [1, 2, 3])
def test_remove_output_initializers_removes_adjacent_outputs(num_initializer_outputs):
    names = [f"const_{i}" for i in range(num_initializer_outputs)]
    model = _model_with_initializer_outputs(names)
    graph = gs.import_onnx(model)

    remove_output_initializers(graph, model.graph.initializer)

    assert [tensor.name for tensor in graph.outputs] == ["y"]
    # A Constant left in the outputs has a read-only dtype, so this raised AttributeError.
    convert_fp16_io(graph)


@pytest.mark.parametrize(
    ("src_dtype", "expected_dtype"),
    [
        (TensorProto.FLOAT, TensorProto.FLOAT16),
        (TensorProto.DOUBLE, TensorProto.FLOAT16),
        (TensorProto.BFLOAT16, TensorProto.FLOAT16),
        (TensorProto.FLOAT16, TensorProto.FLOAT16),
        (TensorProto.INT64, TensorProto.INT64),
        (TensorProto.BOOL, TensorProto.BOOL),
    ],
)
def test_convert_fp16_io_respects_convertible_dtypes(src_dtype, expected_dtype):
    inp = gs.Variable(name="x", dtype=src_dtype, shape=[2])
    out = gs.Variable(name="y", dtype=src_dtype, shape=[2])
    graph = gs.Graph(
        nodes=[gs.Node(op="Identity", inputs=[inp], outputs=[out])],
        inputs=[inp],
        outputs=[out],
    )

    convert_fp16_io(graph)

    assert graph.inputs[0].dtype == expected_dtype
    assert graph.outputs[0].dtype == expected_dtype


def test_cast_custom_ops_inserts_fp16_input_and_fp32_output_casts():
    def _vi(name, dtype=TensorProto.FLOAT):
        return helper.make_tensor_value_info(name, dtype, [1, 4])

    graph = helper.make_graph(
        [
            helper.make_node("CustomOp", ["x_f32", "x_i64", "x_skip"], ["y_a", "y_i64"], name="c0"),
            helper.make_node("CustomOp", ["x_f32", "x_i64", "x_skip"], ["y_b"], name="c1"),
            helper.make_node("Relu", ["x_skip"], ["y_relu"], name="relu_0"),
        ],
        "custom_ops",
        [_vi("x_f32"), _vi("x_i64", TensorProto.INT64), _vi("x_skip")],
        [_vi("y_a"), _vi("y_b"), _vi("y_i64", TensorProto.INT64), _vi("y_relu")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    casted = cast_custom_ops(model, {"CustomOp": {"inp": [0, 1], "out": [0, 1]}})

    assert casted.ir_version == 10
    cast_nodes = [n for n in casted.graph.node if n.op_type == "Cast"]
    # Two custom ops share x_f32 (2 FP16 input casts) and produce y_a/y_b (2 FP32 output casts).
    # INT64 tensors (idx 1) and unrequested float input (idx 2) must not be cast.
    assert len(cast_nodes) == 4
    assert len({n.name for n in cast_nodes}) == 4

    to_by_out = {n.output[0]: next(a.i for a in n.attribute if a.name == "to") for n in cast_nodes}
    for cnode in (n for n in casted.graph.node if n.op_type == "CustomOp"):
        assert to_by_out[cnode.input[0]] == TensorProto.FLOAT16
        assert cnode.input[1] == "x_i64"
        assert cnode.input[2] == "x_skip"
    assert to_by_out["y_a"] == TensorProto.FLOAT and to_by_out["y_b"] == TensorProto.FLOAT
    assert "y_i64" not in to_by_out
    assert next(n for n in casted.graph.node if n.op_type == "Relu").input == ["x_skip"]


def _make_fp8_mha_model(*, with_fp8_qdq: bool) -> onnx.ModelProto:
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1, 2, 4, 4])
        for name in ("q", "k", "v")
    ]
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 2, 4, 4])
    inits = [
        numpy_helper.from_array(np.array(1.0, dtype=np.float16), name="scale"),
        helper.make_tensor("zp", TensorProto.FLOAT8E4M3FN, [], [0]),
        numpy_helper.from_array(np.array(0.5, dtype=np.float16), name="mul_c"),
    ]
    if with_fp8_qdq:
        nodes = [
            helper.make_node("QuantizeLinear", ["q", "scale", "zp"], ["q_q"], name="q_q"),
            helper.make_node("DequantizeLinear", ["q_q", "scale", "zp"], ["q_dq"], name="q_dq"),
            helper.make_node("MatMul", ["q_dq", "k"], ["bmm1_out"], name="bmm1"),
            helper.make_node("Mul", ["bmm1_out", "mul_c"], ["scaled"], name="scale_mul"),
            helper.make_node("Softmax", ["scaled"], ["sm_out"], name="softmax", axis=-1),
            helper.make_node("QuantizeLinear", ["sm_out", "scale", "zp"], ["sm_q"], name="sm_q"),
            helper.make_node("DequantizeLinear", ["sm_q", "scale", "zp"], ["sm_dq"], name="sm_dq"),
            helper.make_node("MatMul", ["sm_dq", "v"], ["bmm2_out"], name="bmm2"),
            helper.make_node("QuantizeLinear", ["bmm2_out", "scale", "zp"], ["o_q"], name="out_q"),
            helper.make_node("DequantizeLinear", ["o_q", "scale", "zp"], ["out"], name="out_dq"),
        ]
    else:
        nodes = [
            helper.make_node("MatMul", ["q", "k"], ["bmm1_out"], name="bmm1"),
            helper.make_node("Softmax", ["bmm1_out"], ["sm_out"], name="softmax", axis=-1),
            helper.make_node("Relu", ["sm_out"], ["out"], name="relu"),
        ]
    return helper.make_model(
        helper.make_graph(nodes, "mha", inputs, [out], inits),
        opset_imports=[helper.make_opsetid("", 21)],
    )


def test_insert_fp8_mha_casts_wraps_matching_bmm_and_skips_non_matching():
    matched = insert_fp8_mha_casts(_make_fp8_mha_model(with_fp8_qdq=True))
    casts = [n for n in matched.graph.node if n.op_type == "Cast"]
    assert len(casts) == 6
    producer_by_out = {n.output[0]: n for n in matched.graph.node}
    consumer_by_in = {n.input[0]: n for n in matched.graph.node if n.op_type == "Cast"}
    for bmm_name in ("bmm1", "bmm2"):
        bmm = next(n for n in matched.graph.node if n.name == bmm_name)
        for inp_name in bmm.input:
            cast_in = producer_by_out[inp_name]
            assert cast_in.op_type == "Cast"
            assert next(a.i for a in cast_in.attribute if a.name == "to") == TensorProto.FLOAT
        cast_out = consumer_by_in[bmm.output[0]]
        assert next(a.i for a in cast_out.attribute if a.name == "to") == TensorProto.FLOAT16

    unmatched = insert_fp8_mha_casts(_make_fp8_mha_model(with_fp8_qdq=False))
    assert not any(n.op_type == "Cast" for n in unmatched.graph.node)


def test_remove_redundant_cast_nodes_folds_and_preserves_required_casts():
    x_f16 = helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [2])
    x_f32 = helper.make_tensor_value_info("x_f32", TensorProto.FLOAT, [2])
    x_unknown = helper.make_tensor_value_info("x_unknown", TensorProto.FLOAT16, [2])
    y_main = helper.make_tensor_value_info("y_main", TensorProto.FLOAT16, [2])
    y_graph_cast = helper.make_tensor_value_info("y_graph_cast", TensorProto.FLOAT16, [2])
    y_unknown = helper.make_tensor_value_info("y_unknown", TensorProto.FLOAT16, [2])

    bias_f32 = numpy_helper.from_array(np.array([1.5, -2.5], dtype=np.float32), name="bias")
    nodes = [
        helper.make_node(
            "Cast", ["x_f16"], ["id_cast_out"], name="id_cast", to=TensorProto.FLOAT16
        ),
        helper.make_node("Cast", ["bias"], ["bias_f16"], name="init_cast", to=TensorProto.FLOAT16),
        helper.make_node(
            "Cast", ["x_f32"], ["dyn_cast_out"], name="dyn_cast", to=TensorProto.FLOAT16
        ),
        helper.make_node("Add", ["id_cast_out", "bias_f16"], ["sum1"], name="add1"),
        helper.make_node("Add", ["sum1", "dyn_cast_out"], ["y_main"], name="add2"),
        helper.make_node(
            "Cast", ["x_f16"], ["y_graph_cast"], name="out_cast", to=TensorProto.FLOAT16
        ),
        # Route through Identity so graph-output preservation does not mask the unknown-type check.
        helper.make_node(
            "Cast", ["x_unknown"], ["cast_out"], name="unknown_cast", to=TensorProto.FLOAT16
        ),
        helper.make_node("Identity", ["cast_out"], ["y_unknown"], name="unknown_identity"),
    ]
    graph = helper.make_graph(
        nodes,
        "redundant_casts",
        [x_f16, x_f32, x_unknown],
        [y_main, y_graph_cast, y_unknown],
        initializer=[bias_f32],
        value_info=[
            helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [2]),
            helper.make_tensor_value_info("x_f32", TensorProto.FLOAT, [2]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10

    feeds = {
        "x_f16": np.array([2.0, 4.0], dtype=np.float16),
        "x_f32": np.array([0.5, -1.0], dtype=np.float32),
        "x_unknown": np.array([3.0, 5.0], dtype=np.float16),
    }
    before = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, feeds)

    remove_redundant_cast_nodes(model.graph)

    remaining_casts = {n.name for n in model.graph.node if n.op_type == "Cast"}
    assert remaining_casts == {"dyn_cast", "out_cast", "unknown_cast"}
    bias_init = next(i for i in model.graph.initializer if i.name == "bias")
    assert bias_init.data_type == TensorProto.FLOAT16
    np.testing.assert_array_equal(
        numpy_helper.to_array(bias_init), np.array([1.5, -2.5], dtype=np.float16)
    )
    add1 = next(n for n in model.graph.node if n.name == "add1")
    assert list(add1.input) == ["x_f16", "bias"]

    after = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, feeds
    )
    for out_before, out_after in zip(before, after):
        np.testing.assert_array_equal(out_before, out_after)


def test_remove_redundant_cast_nodes_preserves_shared_initializers():
    x_f32 = helper.make_tensor_value_info("x_f32", TensorProto.FLOAT, [2])
    x_f16 = helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [2])
    x_i64 = helper.make_tensor_value_info("x_i64", TensorProto.INT64, [2])
    outputs = [
        helper.make_tensor_value_info("y_f32", TensorProto.FLOAT, [2]),
        helper.make_tensor_value_info("y_f16", TensorProto.FLOAT16, [2]),
        helper.make_tensor_value_info("y_multi_f16", TensorProto.FLOAT16, [2]),
        helper.make_tensor_value_info("y_multi_i64", TensorProto.INT64, [2]),
        helper.make_tensor_value_info("y_chain_f32", TensorProto.FLOAT, [2]),
        helper.make_tensor_value_info("y_chain_f16", TensorProto.FLOAT16, [2]),
        helper.make_tensor_value_info("y_shared_chain_direct", TensorProto.FLOAT, [2]),
        helper.make_tensor_value_info("y_shared_chain_cast", TensorProto.FLOAT, [2]),
    ]
    inits = [
        numpy_helper.from_array(np.array([1.5, -2.5], dtype=np.float32), name="shared_w"),
        numpy_helper.from_array(np.array([3.0, -4.0], dtype=np.float32), name="multi_cast_w"),
        numpy_helper.from_array(np.array([0.25, 0.75], dtype=np.float32), name="chain_w"),
        numpy_helper.from_array(np.array([1.0001, -2.5], dtype=np.float32), name="shared_chain_w"),
    ]
    nodes = [
        # Shared between a direct FP32 consumer and a Cast-to-FP16 consumer.
        helper.make_node("Add", ["x_f32", "shared_w"], ["y_f32"], name="add_f32"),
        helper.make_node(
            "Cast", ["shared_w"], ["shared_w_f16"], name="cast_shared", to=TensorProto.FLOAT16
        ),
        helper.make_node("Add", ["x_f16", "shared_w_f16"], ["y_f16"], name="add_f16"),
        # Shared between two Casts targeting different dtypes.
        helper.make_node(
            "Cast", ["multi_cast_w"], ["mc_f16"], name="cast_mc_f16", to=TensorProto.FLOAT16
        ),
        helper.make_node(
            "Cast", ["multi_cast_w"], ["mc_i64"], name="cast_mc_i64", to=TensorProto.INT64
        ),
        helper.make_node("Add", ["x_f16", "mc_f16"], ["y_multi_f16"], name="add_mc_f16"),
        helper.make_node("Add", ["x_i64", "mc_i64"], ["y_multi_i64"], name="add_mc_i64"),
        # Identity Cast followed by fan-out into an FP32 consumer and a Cast-to-FP16 consumer.
        helper.make_node(
            "Cast", ["chain_w"], ["chain_w_id"], name="cast_chain_id", to=TensorProto.FLOAT
        ),
        helper.make_node("Add", ["x_f32", "chain_w_id"], ["y_chain_f32"], name="add_chain_f32"),
        helper.make_node(
            "Cast", ["chain_w_id"], ["chain_w_f16"], name="cast_chain_f16", to=TensorProto.FLOAT16
        ),
        helper.make_node("Add", ["x_f16", "chain_w_f16"], ["y_chain_f16"], name="add_chain_f16"),
        # Shared initializer cloned into a chained FP32 -> FP16 -> FP32 Cast sequence.
        helper.make_node(
            "Add", ["x_f32", "shared_chain_w"], ["y_shared_chain_direct"], name="add_sc_direct"
        ),
        helper.make_node(
            "Cast", ["shared_chain_w"], ["sc_f16"], name="cast_sc_f16", to=TensorProto.FLOAT16
        ),
        helper.make_node(
            "Cast", ["sc_f16"], ["sc_back_f32"], name="cast_sc_f32", to=TensorProto.FLOAT
        ),
        helper.make_node(
            "Add", ["x_f32", "sc_back_f32"], ["y_shared_chain_cast"], name="add_sc_cast"
        ),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "shared_inits", [x_f32, x_f16, x_i64], outputs, initializer=inits),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 10
    feeds = {
        "x_f32": np.array([1.0, 2.0], dtype=np.float32),
        "x_f16": np.array([1.0, 2.0], dtype=np.float16),
        "x_i64": np.array([10, 20], dtype=np.int64),
    }
    before = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, feeds)

    remove_redundant_cast_nodes(model.graph)

    onnx.checker.check_model(model)
    assert not any(n.op_type == "Cast" for n in model.graph.node)
    after = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, feeds
    )
    for out_before, out_after in zip(before, after):
        np.testing.assert_array_equal(out_before, out_after)


def test_remove_redundant_cast_nodes_chained_init_cast_with_value_info():
    x_f32 = helper.make_tensor_value_info("x_f32", TensorProto.FLOAT, [2])
    y_f32 = helper.make_tensor_value_info("y_f32", TensorProto.FLOAT, [2])
    # 1.0001 rounds differently in FP16, so FP32 -> FP16 -> FP32 must preserve that rounding.
    w = numpy_helper.from_array(np.array([1.0001, -2.5], dtype=np.float32), name="w_vi")
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["w_vi"], ["w_f16"], name="cast1", to=TensorProto.FLOAT16),
            helper.make_node("Cast", ["w_f16"], ["w_back_f32"], name="cast2", to=TensorProto.FLOAT),
            helper.make_node("Add", ["x_f32", "w_back_f32"], ["y_f32"], name="add_f32"),
        ],
        "chained_init_cast",
        [x_f32],
        [y_f32],
        initializer=[w],
        value_info=[
            helper.make_tensor_value_info("w_vi", TensorProto.FLOAT, [2]),
            helper.make_tensor_value_info("w_f16", TensorProto.FLOAT16, [2]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    feeds = {"x_f32": np.array([1.0, 2.0], dtype=np.float32)}
    before = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, feeds)

    remove_redundant_cast_nodes(model.graph)

    onnx.checker.check_model(model)
    assert not any(n.op_type == "Cast" for n in model.graph.node)
    after = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, feeds
    )
    np.testing.assert_array_equal(before[0], after[0])


def test_remove_redundant_cast_nodes_preserves_subgraph_and_overridable_inputs():
    cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
    x_f16 = helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [2])
    overridable_w_in = helper.make_tensor_value_info("overridable_w", TensorProto.FLOAT, [2])
    outputs = [
        helper.make_tensor_value_info("y_f16", TensorProto.FLOAT16, [2]),
        helper.make_tensor_value_info("y_if", TensorProto.FLOAT, [2]),
        helper.make_tensor_value_info("y_sub_cast", TensorProto.FLOAT16, [2]),
        helper.make_tensor_value_info("y_override", TensorProto.FLOAT16, [2]),
    ]
    inits = [
        numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), name="w_sub"),
        numpy_helper.from_array(np.array([3.0, 4.0], dtype=np.float32), name="overridable_w"),
    ]
    then_g = helper.make_graph(
        [helper.make_node("Identity", ["w_sub"], ["then_out"])],
        "then_branch",
        [],
        [helper.make_tensor_value_info("then_out", TensorProto.FLOAT, [2])],
    )
    else_g = helper.make_graph(
        [helper.make_node("Identity", ["w_sub"], ["else_out"])],
        "else_branch",
        [],
        [helper.make_tensor_value_info("else_out", TensorProto.FLOAT, [2])],
    )
    then_cast_g = helper.make_graph(
        [helper.make_node("Identity", ["x_id_sub"], ["tc_out"])],
        "then_cast",
        [],
        [helper.make_tensor_value_info("tc_out", TensorProto.FLOAT16, [2])],
    )
    else_cast_g = helper.make_graph(
        [helper.make_node("Identity", ["x_id_sub"], ["ec_out"])],
        "else_cast",
        [],
        [helper.make_tensor_value_info("ec_out", TensorProto.FLOAT16, [2])],
    )
    nodes = [
        helper.make_node(
            "Cast", ["w_sub"], ["w_sub_f16"], name="cast_sub_init", to=TensorProto.FLOAT16
        ),
        helper.make_node("Add", ["x_f16", "w_sub_f16"], ["y_f16"], name="add_f16"),
        helper.make_node(
            "If", ["cond"], ["y_if"], name="if_init", then_branch=then_g, else_branch=else_g
        ),
        helper.make_node(
            "Cast", ["x_f16"], ["x_id_sub"], name="cast_for_sub", to=TensorProto.FLOAT16
        ),
        helper.make_node(
            "If",
            ["cond"],
            ["y_sub_cast"],
            name="if_cast",
            then_branch=then_cast_g,
            else_branch=else_cast_g,
        ),
        helper.make_node(
            "Cast",
            ["overridable_w"],
            ["overridable_f16"],
            name="cast_override",
            to=TensorProto.FLOAT16,
        ),
        helper.make_node("Add", ["x_f16", "overridable_f16"], ["y_override"], name="add_override"),
    ]
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "subgraph_and_overridable",
            [cond, x_f16, overridable_w_in],
            outputs,
            initializer=inits,
            value_info=[helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [2])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 10
    feeds = {
        "cond": np.array(True),
        "x_f16": np.array([1.0, 2.0], dtype=np.float16),
        "overridable_w": np.array([10.0, 20.0], dtype=np.float32),
    }
    before = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, feeds)

    remove_redundant_cast_nodes(model.graph)

    onnx.checker.check_model(model)
    remaining_casts = {n.name for n in model.graph.node if n.op_type == "Cast"}
    assert remaining_casts == {"cast_for_sub", "cast_override"}
    after = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, feeds
    )
    for out_before, out_after in zip(before, after):
        np.testing.assert_array_equal(out_before, out_after)
