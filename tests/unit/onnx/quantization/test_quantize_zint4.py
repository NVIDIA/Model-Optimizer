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

import os
import tempfile as _tempfile
from collections.abc import Sequence

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import onnxruntime as ort
import pytest
from _test_utils.onnx.lib_test_models import find_init

import modelopt.onnx.quantization as moq
import modelopt.onnx.quantization.int4 as int4
import modelopt.onnx.trt_utils as trt_utils
from modelopt.onnx.quantization import qdq_utils
from modelopt.onnx.quantization.int4 import (
    get_weight_scale,
    get_x_w_mean_for_subgraph,
    run_awq_scale_search_per_node,
)
from modelopt.onnx.quantization.int4 import quantize as quantize_int4
from modelopt.onnx.utils import save_onnx

# TODO: Rename this script to *_int4.py
#       For that, we need to investigate failure in 'pytest tests/unit/onnx'.
#       test_quantize_int8.py::test_int8[bf16] fails if this script runs after the int4 test, but not before.


def _matmul_model(
    w: np.ndarray, in_shape: Sequence[int], out_shape: Sequence[int], tmp_path, opset=21
):
    # Assumes
    w = gs.Constant("w", w)
    x = gs.Variable("x", dtype=np.float32, shape=in_shape)
    y = gs.Variable("y", dtype=np.float32, shape=out_shape)
    mm = gs.Node("MatMul", "mm", inputs=[x, w], outputs=[y])
    g = gs.Graph([mm], inputs=[x, w], outputs=[y], opset=opset)

    onnx_model = gs.export_onnx(g)
    onnx_path = os.path.join(tmp_path, "model.onnx")
    save_onnx(onnx_model, onnx_path)

    return onnx_path


def _gather_model(rows, cols, tmp_path, opset=21):
    data_const = np.arange(rows * cols, dtype=np.float16).reshape(rows, cols)
    data_node = gs.Constant("data", values=data_const)

    indices_var = gs.Variable("indices", dtype=np.int64, shape=())

    gather_out = gs.Variable("output", dtype=np.float16, shape=(cols,))
    gather_node = gs.Node(
        op="Gather", inputs=[data_node, indices_var], outputs=[gather_out], attrs={"axis": 0}
    )

    graph = gs.Graph(nodes=[gather_node], inputs=[indices_var], outputs=[gather_out], opset=opset)

    onnx_model = gs.export_onnx(graph)
    onnx_path = os.path.join(tmp_path, "gather_base_model.onnx")
    save_onnx(onnx_model, onnx_path)

    return onnx_path


def _upgrade_opset_after_quantize(model: onnx.ModelProto) -> onnx.ModelProto:
    # Mirror examples/windows/onnx_ptq/genai_llm/quantize.py, which quantizes first and
    # only then raises the default-domain opset to 21 for INT4 Q/DQ.
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx") and opset.version < 21:
            opset.version = 21
    return model


def test_int4_rtn(tmp_path):
    # Test scale factor computation.
    # Use moq.quantize once to check that path doesnt have any bugs
    onnx_path = _matmul_model(
        w=np.asarray([[0.5, 1.5], [0.875, 1.75]]),
        in_shape=(1, 2),
        out_shape=(1, 2),
        tmp_path=tmp_path,
        opset=20,
    )
    output_path = os.path.join(tmp_path, "model_int4.onnx")
    moq.quantize(onnx_path, "int4", calibration_method="rtn", output_path=output_path, block_size=8)
    onnx_model = onnx.load(output_path)
    assert onnx_model.opset_import[0].version >= 21

    node_names = [node.name for node in onnx_model.graph.node]
    assert "w_QuantizeLinear" in node_names
    assert "w_DequantizeLinear" in node_names

    s = find_init(onnx_model, "w_scale")
    assert np.array_equal(s, np.asarray([[0.125, 0.25]]))

    # Test multiple blocks.
    onnx_path = _matmul_model(
        w=np.asarray(
            [
                # Block 0.
                [0.5],
                [-0.5],
                [0.75],
                [-0.75],
                [0.875],
                [-0.875],
                [0.5],
                [-0.5],
                # Block 1.
                [0.25],
                [-0.25],
                [0.4375],
                [-0.4375],
                [0.0],
                [0.0],
                [0.25],
                [-0.25],
            ]
        ),
        in_shape=(1, 16),
        out_shape=(1, 1),
        tmp_path=tmp_path,
    )
    onnx_model = quantize_int4(onnx_path, "rtn", block_size=8)

    s = find_init(onnx_model, "w_scale")
    assert np.array_equal(s, np.asarray([[0.125], [0.0625]]))

    # Test shape compatibility
    onnx_path = _matmul_model(
        w=np.random.rand(288, 16), in_shape=(96, 288), out_shape=(96, 16), tmp_path=tmp_path
    )
    onnx_model = quantize_int4(onnx_path, "rtn", block_size=8)  # Ensure it passes.

    onnx_path = _matmul_model(
        w=np.random.rand(577, 3), in_shape=(8, 557), out_shape=(8, 3), tmp_path=tmp_path
    )
    onnx_model = quantize_int4(onnx_path, "rtn", block_size=8)  # Ensure it passes.


def test_int4_rtn_simplified_layer_norm(tmp_path, monkeypatch):
    """quantize() accepts ONNX Runtime's default-domain SimplifiedLayerNormalization."""
    # TensorRT plugin discovery parses the model before validation; keep this a CPU-only run.
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)
    rng = np.random.default_rng(0)
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node(
                "SimplifiedLayerNormalization", ["x", "scale"], ["normalized"], name="norm"
            ),
            onnx.helper.make_node("MatMul", ["normalized", "w"], ["y"], name="mm"),
        ],
        "simplified_layer_norm_matmul",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 16])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 8])],
        [
            onnx.numpy_helper.from_array(np.ones(16, dtype=np.float32), "scale"),
            onnx.numpy_helper.from_array(rng.random((16, 8), dtype=np.float32), "w"),
        ],
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 21)], ir_version=10
    )
    onnx_path = os.path.join(tmp_path, "simplified_layer_norm.onnx")
    save_onnx(model, onnx_path)
    output_path = os.path.join(tmp_path, "simplified_layer_norm.int4.onnx")

    moq.quantize(
        onnx_path,
        "int4",
        calibration_method="rtn",
        calibration_eps=["cpu"],
        output_path=output_path,
        block_size=8,
    )

    quantized = onnx.load(output_path)
    onnx.checker.check_model(quantized)
    ops = {(node.domain, node.op_type) for node in quantized.graph.node}
    assert ("", "SimplifiedLayerNormalization") in ops
    assert ("", "DequantizeLinear") in ops


@pytest.mark.parametrize(("block_size", "layers_8bit"), [(8, None), (-1, None), (8, "mm")])
@pytest.mark.parametrize("opset", [20, 21])
def test_shape_rtn(tmp_path, block_size, layers_8bit, opset):
    # Test shape compatibility
    rng = np.random.default_rng(0)
    onnx_dataloader = [{"x": rng.random((96, 288), dtype=np.float32)}]
    onnx_path = _matmul_model(
        w=rng.random((288, 16), dtype=np.float32),
        in_shape=(96, 288),
        out_shape=(96, 16),
        tmp_path=tmp_path,
        opset=opset,
    )
    outputs = []
    for method in ["rtn", "rtn_dq"]:
        model = quantize_int4(
            onnx_path,
            method,
            onnx_dataloader,
            block_size=block_size,
            layers_8bit=layers_8bit,
            use_external_data_format=False,
        )
        model = _upgrade_opset_after_quantize(model)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        outputs.append(session.run(None, onnx_dataloader[0])[0])
    np.testing.assert_allclose(outputs[0], outputs[1], rtol=1e-5, atol=1e-5)


def test_shape_awq(tmp_path):
    # Test shape compatibility
    onnx_dataloader = [{"x": np.random.rand(96, 288).astype(np.float32)}]
    onnx_path = _matmul_model(
        w=np.random.rand(288, 16).astype(np.float32),
        in_shape=(96, 288),
        out_shape=(96, 16),
        tmp_path=tmp_path,
    )
    quantize_int4(
        onnx_path,
        "awq_clip",
        onnx_dataloader,
        block_size=8,
        use_external_data_format=False,
    )  # Ensure it passes.
    quantize_int4(
        onnx_path,
        "awq_lite",
        onnx_dataloader,
        block_size=8,
        use_external_data_format=False,
    )  # Ensure it passes.


@pytest.mark.parametrize("calibration_method", ["awq_clip", "awq_lite"])
@pytest.mark.parametrize("layers_8bit", [None, "gemm"])
@pytest.mark.parametrize("use_column_major", [False, True])
def test_awq_gemm_trans_b(tmp_path, calibration_method, layers_8bit, use_column_major):
    # torch.onnx.export writes nn.Linear on a 2-D input as Gemm(transB=1), whose weight is [N, K].
    # Its DQ node must block (or, at 8 bit, index its per-channel scale) along that layout's axes.
    # The weight is square with rows of very different ranges, so an 8-bit per-channel scale
    # applied along the wrong axis still loads but gives wrong outputs.
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((32, 32)) * np.logspace(-1, 1, 32)[:, None]).astype(np.float32)
    x = rng.standard_normal((16, 32)).astype(np.float32)
    gx = gs.Variable("x", dtype=np.float32, shape=x.shape)
    gy = gs.Variable("y", dtype=np.float32, shape=(16, 32))
    gemm = gs.Node(
        "Gemm", "gemm", inputs=[gx, gs.Constant("w", w)], outputs=[gy], attrs={"transB": 1}
    )
    onnx_path = os.path.join(tmp_path, "gemm.onnx")
    save_onnx(gs.export_onnx(gs.Graph([gemm], inputs=[gx], outputs=[gy], opset=21)), onnx_path)

    model = quantize_int4(
        onnx_path,
        calibration_method,
        [{"x": x}],
        block_size=8,
        enable_mixed_quant=layers_8bit is not None,
        layers_8bit=layers_8bit,
        use_external_data_format=False,
        use_column_major=use_column_major,
    )
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    y = session.run(None, {"x": x})[0].astype(np.float32)
    ref = x @ w.T
    assert np.abs(y - ref).max() / np.abs(ref).max() < 0.1


@pytest.mark.parametrize("layers_8bit", [None, "gemm"])
@pytest.mark.parametrize("use_column_major", [False, True])
def test_awq_lite_gemm_trans_b_zero_point(tmp_path, layers_8bit, use_column_major):
    # Asymmetric AWQ Lite: the zero points must keep the scales' layout through the transB
    # transpose, the column-major transpose and the per-channel flattening.
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((32, 32)) * np.logspace(-1, 1, 32)[:, None]).astype(np.float32)
    x = rng.standard_normal((16, 32)).astype(np.float32)
    gx = gs.Variable("x", dtype=np.float32, shape=x.shape)
    gy = gs.Variable("y", dtype=np.float32, shape=(16, 32))
    gemm = gs.Node(
        "Gemm", "gemm", inputs=[gx, gs.Constant("w", w)], outputs=[gy], attrs={"transB": 1}
    )
    onnx_path = os.path.join(tmp_path, "gemm.onnx")
    save_onnx(gs.export_onnx(gs.Graph([gemm], inputs=[gx], outputs=[gy], opset=21)), onnx_path)

    model = quantize_int4(
        onnx_path,
        "awq_lite",
        [{"x": x}],
        block_size=8,
        use_zero_point=True,
        enable_mixed_quant=layers_8bit is not None,
        layers_8bit=layers_8bit,
        use_external_data_format=False,
        use_column_major=use_column_major,
    )
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    y = session.run(None, {"x": x})[0].astype(np.float32)
    ref = x @ w.T
    assert np.abs(y - ref).max() / np.abs(ref).max() < 0.1


@pytest.mark.parametrize(
    ("calibration_method", "use_zero_point"),
    [("awq_lite", True), ("awq_lite", False), ("awq_clip", False), ("rtn_dq", False)],
)
@pytest.mark.parametrize("layers_8bit", [None, "gemm"])
def test_column_major_gemm_no_trans_b(tmp_path, calibration_method, use_zero_point, layers_8bit):
    # Gemm(transB=0) keeps its weight as [K, N], so the column-major transpose stores it as
    # [N, K] and an 8-bit per-channel scale (one per N) belongs on axis 0. The weight is square
    # with columns of very different ranges, so the wrong axis still loads but gives wrong
    # outputs. A Relu feeds the Gemm so AWQ Lite's pre-quant scale has a node to attach to.
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((32, 32)) * np.logspace(-1, 1, 32)[None, :]).astype(np.float32)
    x = np.abs(rng.standard_normal((16, 32))).astype(np.float32)
    gx = gs.Variable("x", dtype=np.float32, shape=x.shape)
    gh = gs.Variable("h", dtype=np.float32, shape=x.shape)
    gy = gs.Variable("y", dtype=np.float32, shape=(16, 32))
    relu = gs.Node("Relu", "relu", inputs=[gx], outputs=[gh])
    gemm = gs.Node(
        "Gemm", "gemm", inputs=[gh, gs.Constant("w", w)], outputs=[gy], attrs={"transB": 0}
    )
    onnx_path = os.path.join(tmp_path, "gemm.onnx")
    graph = gs.Graph([relu, gemm], inputs=[gx], outputs=[gy], opset=21)
    save_onnx(gs.export_onnx(graph), onnx_path)

    model = quantize_int4(
        onnx_path,
        calibration_method,
        [{"x": x}],
        block_size=8,
        use_zero_point=use_zero_point,
        enable_mixed_quant=layers_8bit is not None,
        layers_8bit=layers_8bit,
        use_external_data_format=False,
        use_column_major=True,
    )
    # Check the exported graph as written. On the Windows CI runners (AVX2, no VNNI), ORT's graph
    # optimizations insert a QuantizeLinear for the int8 DequantizeLinear -> Transpose without a
    # zero point, and that inserted node fails ORT's own type check (int8 vs uint8).
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    y = session.run(None, {"x": x})[0].astype(np.float32)
    ref = x @ w
    assert np.abs(y - ref).max() / np.abs(ref).max() < 0.1


@pytest.mark.parametrize("use_zero_point", [False, True])
@pytest.mark.parametrize("op", ["Gemm", "MatMul"])
def test_column_major_awq_lite_graph_input_pre_quant_scale(tmp_path, op, use_zero_point):
    # When a graph input feeds the MatMul/Gemm directly, AWQ Lite's inverse pre-quant scale (a
    # Mul on the activation) is matched on the DQ -> MatMul edge, so it has to go in before the
    # column-major Transpose. Input channels with very different ranges give a nontrivial scale.
    rng = np.random.default_rng(0)
    w = rng.standard_normal((32, 48)).astype(np.float32)  # [K, N]
    x = (rng.standard_normal((16, 32)) * np.logspace(-1, 1, 32)[None, :]).astype(np.float32)
    gx = gs.Variable("x", dtype=np.float32, shape=x.shape)
    gy = gs.Variable("y", dtype=np.float32, shape=(16, 48))
    attrs = {"transB": 0} if op == "Gemm" else {}
    node = gs.Node(op, "mm", inputs=[gx, gs.Constant("w", w)], outputs=[gy], attrs=attrs)
    onnx_path = os.path.join(tmp_path, "mm.onnx")
    save_onnx(gs.export_onnx(gs.Graph([node], inputs=[gx], outputs=[gy], opset=21)), onnx_path)

    outputs = {}
    for use_column_major in (False, True):
        model = quantize_int4(
            onnx_path,
            "awq_lite",
            [{"x": x}],
            block_size=8,
            use_zero_point=use_zero_point,
            use_external_data_format=False,
            use_column_major=use_column_major,
        )
        assert any(n.op_type == "Mul" for n in model.graph.node), "expected a pre-quant scale"
        session = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        outputs[use_column_major] = session.run(None, {"x": x})[0].astype(np.float32)

    ref = x @ w
    assert np.abs(outputs[False] - ref).max() / np.abs(ref).max() < 0.1
    np.testing.assert_allclose(outputs[True], outputs[False], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("calibration_method", ["awq_clip", "rtn_dq"])
@pytest.mark.parametrize("op", ["Gemm", "MatMul"])
def test_column_major_shared_weight(tmp_path, calibration_method, op):
    # Two nodes reading one weight share its DQ node; in column-major mode each of them needs
    # its transB flipped (Gemm) or the Transpose back (MatMul), not just the first one.
    rng = np.random.default_rng(0)
    w = rng.standard_normal((48, 32)).astype(np.float32)  # [N, K]
    x = rng.standard_normal((16, 32)).astype(np.float32)
    gx = gs.Variable("x", dtype=np.float32, shape=x.shape)
    weight = gs.Constant("w", w if op == "Gemm" else np.ascontiguousarray(w.T))
    attrs = {"transB": 1} if op == "Gemm" else {}
    outputs = [gs.Variable(f"y{i}", dtype=np.float32, shape=(16, 48)) for i in range(2)]
    nodes = [
        gs.Node(op, f"node{i}", inputs=[gx, weight], outputs=[outputs[i]], attrs=dict(attrs))
        for i in range(2)
    ]
    onnx_path = os.path.join(tmp_path, "shared.onnx")
    save_onnx(gs.export_onnx(gs.Graph(nodes, inputs=[gx], outputs=outputs, opset=21)), onnx_path)

    model = quantize_int4(
        onnx_path,
        calibration_method,
        [{"x": x}],
        block_size=8,
        use_external_data_format=False,
        use_column_major=True,
    )
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    ref = x @ w.T
    for y in session.run(None, {"x": x}):
        assert np.abs(y - ref).max() / np.abs(ref).max() < 0.1


@pytest.mark.parametrize("use_column_major", [False, True])
@pytest.mark.parametrize("same_input", [True, False])
@pytest.mark.parametrize("op", ["Gemm", "MatMul"])
def test_awq_lite_shared_weight(tmp_path, op, same_input, use_column_major):
    # A weight read by two nodes is quantized as W * scale, so both nodes need their input
    # divided by the scale. With one input this used to crash ("node not in the graph"), and
    # with two inputs the first node silently lost its pre-quant scale.
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((48, 32)) * np.logspace(-1, 1, 48)[:, None]).astype(np.float32)
    x1 = (rng.standard_normal((16, 32)) * np.logspace(-1, 1, 32)).astype(np.float32)
    x2 = rng.standard_normal((16, 32)).astype(np.float32)
    g1 = gs.Variable("x1", dtype=np.float32, shape=x1.shape)
    g2 = gs.Variable("x2", dtype=np.float32, shape=x2.shape)
    inputs = [g1, g1] if same_input else [g1, g2]
    weight = gs.Constant("w", w if op == "Gemm" else np.ascontiguousarray(w.T))
    attrs = {"transB": 1} if op == "Gemm" else {}
    outputs = [gs.Variable(f"y{i}", dtype=np.float32, shape=(16, 48)) for i in range(2)]
    nodes = [
        gs.Node(op, f"node{i}", inputs=[inputs[i], weight], outputs=[outputs[i]], attrs=dict(attrs))
        for i in range(2)
    ]
    graph_inputs = [g1] if same_input else [g1, g2]
    onnx_path = os.path.join(tmp_path, "shared.onnx")
    save_onnx(
        gs.export_onnx(gs.Graph(nodes, inputs=graph_inputs, outputs=outputs, opset=21)), onnx_path
    )
    feed = {"x1": x1} if same_input else {"x1": x1, "x2": x2}

    model = quantize_int4(
        onnx_path,
        "awq_lite",
        [feed],
        block_size=8,
        use_external_data_format=False,
        use_column_major=use_column_major,
    )
    onnx.checker.check_model(model)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    refs = [x1 @ w.T, (x1 if same_input else x2) @ w.T]
    for y, ref in zip(session.run(None, feed), refs):
        assert np.abs(y - ref).max() / np.abs(ref).max() < 0.1


def test_pre_quant_scale_names_stay_unique_for_shared_weight():
    # The extra Mul for a second activation must not reuse a name already in the graph.
    x1 = gs.Variable("x1", dtype=np.float32, shape=(4, 8))
    x2 = gs.Variable("x2", dtype=np.float32, shape=(4, 8))
    w_dq_out = gs.Variable(qdq_utils._dq_out_name("w"), dtype=np.float32, shape=(8, 8))
    dq = gs.Node(
        "DequantizeLinear",
        "dq",
        inputs=[
            gs.Constant("wq", np.eye(8, dtype=np.int8)),
            gs.Constant("ws", np.array(1, np.float32)),
        ],
        outputs=[w_dq_out],
    )
    taken = gs.Variable(qdq_utils._pqs_out_name("w_x2"), dtype=np.float32, shape=(4, 8))
    ident = gs.Node("Identity", qdq_utils._pqs_name("w_x2"), inputs=[x2], outputs=[taken])
    outs = [gs.Variable(f"y{i}", dtype=np.float32, shape=(4, 8)) for i in range(3)]
    nodes = [
        dq,
        ident,
        gs.Node("MatMul", "mm0", inputs=[x1, w_dq_out], outputs=[outs[0]]),
        gs.Node("MatMul", "mm1", inputs=[x2, w_dq_out], outputs=[outs[1]]),
        gs.Node("Relu", "relu", inputs=[taken], outputs=[outs[2]]),
    ]
    graph = gs.Graph(nodes, inputs=[x1, x2], outputs=outs, opset=21)

    qdq_utils.insert_pre_quant_scale_nodes(
        graph, {"w": "x1"}, {"w": np.full((1, 8), 2.0, np.float32)}
    )

    model = gs.export_onnx(graph)
    onnx.checker.check_model(model, full_check=True)
    names = [node.name for node in model.graph.node]
    assert len(names) == len(set(names))
    x1v = np.ones((4, 8), np.float32)
    x2v = np.full((4, 8), 3.0, np.float32)
    y0, y1, y2 = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {"x1": x1v, "x2": x2v})
    np.testing.assert_allclose(y0, x1v / 2)
    np.testing.assert_allclose(y1, x2v / 2)
    np.testing.assert_allclose(y2, x2v)


def test_pre_quant_scale_on_shared_weight_trans_a_gemm():
    # A Gemm with transA=1 that shares the weight reads its activation as [K, M], so its
    # inverse scale must go on axis 0.
    k, m, n = 8, 4, 6
    x1 = gs.Variable("x1", dtype=np.float32, shape=(m, k))
    x2 = gs.Variable("x2", dtype=np.float32, shape=(k, m))
    w = np.random.default_rng(0).integers(-8, 8, (k, n)).astype(np.int8)
    w_dq_out = gs.Variable(qdq_utils._dq_out_name("w"), dtype=np.float32, shape=(k, n))
    dq = gs.Node(
        "DequantizeLinear",
        "dq",
        inputs=[gs.Constant("wq", w), gs.Constant("ws", np.array(1, np.float32))],
        outputs=[w_dq_out],
    )
    outs = [gs.Variable(f"y{i}", dtype=np.float32, shape=(m, n)) for i in range(2)]
    nodes = [
        dq,
        gs.Node("MatMul", "mm", inputs=[x1, w_dq_out], outputs=[outs[0]]),
        gs.Node("Gemm", "gemm", inputs=[x2, w_dq_out], outputs=[outs[1]], attrs={"transA": 1}),
    ]
    graph = gs.Graph(nodes, inputs=[x1, x2], outputs=outs, opset=21)
    scale = np.arange(1, k + 1, dtype=np.float32).reshape(1, k)

    qdq_utils.insert_pre_quant_scale_nodes(graph, {"w": "x1"}, {"w": scale})

    model = gs.export_onnx(graph)
    onnx.checker.check_model(model, full_check=True)
    rng = np.random.default_rng(1)
    x1v = rng.standard_normal((m, k)).astype(np.float32)
    x2v = rng.standard_normal((k, m)).astype(np.float32)
    y0, y1 = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {"x1": x1v, "x2": x2v})
    wf = w.astype(np.float32)
    np.testing.assert_allclose(y0, (x1v / scale) @ wf, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y1, (x2v.T / scale) @ wf, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("calibration_method", ["awq_lite", "awq_full"])
@pytest.mark.parametrize(
    ("reuse_activations", "random_activation"),
    [(None, False), (False, False), (True, False), (None, True), (False, True), (True, True)],
)
def test_awq_reuses_adjacent_activations(
    tmp_path, monkeypatch, calibration_method, reuse_activations, random_activation
):
    """Opt in to reuse while preserving independent stochastic captures by default."""
    rng = np.random.default_rng(37)
    weights = [
        onnx.numpy_helper.from_array(rng.normal(size=(16, 16)).astype(np.float32), name)
        for name in ("wa", "wb", "wc", "wd")
    ]
    nodes = [
        onnx.helper.make_node("MatMul", ["x", "wa"], ["a"], name="a"),
        onnx.helper.make_node("MatMul", ["x", "wb"], ["b"], name="b"),
        onnx.helper.make_node("Relu", ["a"], ["hidden"], name="hidden"),
        onnx.helper.make_node("MatMul", ["hidden", "wc"], ["c"], name="c"),
        onnx.helper.make_node("MatMul", ["x", "wd"], ["d"], name="d"),
        onnx.helper.make_node("Add", ["b", "c"], ["sum"], name="sum"),
        onnx.helper.make_node("Add", ["sum", "d"], ["y"], name="y"),
    ]
    activation_name = "sample" if random_activation else "x"
    if random_activation:
        for node in nodes:
            if node.input[0] == "x":
                node.input[0] = activation_name
        nodes[:0] = [
            onnx.helper.make_node("RandomNormalLike", ["x"], ["noise"], seed=1.0),
            onnx.helper.make_node("Add", ["x", "noise"], [activation_name]),
        ]
    graph = onnx.helper.make_graph(
        nodes,
        "shared_activations",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [4, 16])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [4, 16])],
        weights,
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 21)])
    model.ir_version = 10
    path = str(tmp_path / "shared.onnx")
    onnx.save(model, path)
    inputs = [{"x": rng.normal(size=(4, 16)).astype(np.float32)} for _ in range(2)]
    kwargs = {
        "calibration_method": calibration_method,
        "calibration_data_reader": inputs,
        "calibration_eps": ["cpu"],
        "block_size": 8,
        "use_external_data_format": False,
    }
    reference = None
    if not (random_activation and reuse_activations):
        reference = quantize_int4(
            path,
            awqlite_reuse_activations=False,
            enable_fast_path_using_high_sysram=not random_activation,
            **kwargs,
        )
    session_calls = []
    captured_samples = []
    weight_samples = []
    create_session = moq.int4.create_inference_session
    awq_init = moq.int4.AWQLiteHelper.__init__

    def capture_weight_samples(self, x, *args, **kwargs):
        weight_samples.append(x.get() if moq.int4.has_cupy else x.copy())
        awq_init(self, x, *args, **kwargs)

    def counted_session(*args, **kwargs):
        session = create_session(*args, **kwargs)
        run = session.run

        def counted_run(names, feed):
            session_calls.append(tuple(names))
            outputs = run(names, feed)
            if random_activation and names == [activation_name]:
                captured_samples.append(outputs[0].copy())
            return outputs

        session.run = counted_run
        return session

    monkeypatch.setattr(moq.int4, "create_inference_session", counted_session)
    if random_activation:
        monkeypatch.setattr(moq.int4.AWQLiteHelper, "__init__", capture_weight_samples)
    if reuse_activations is not None:
        kwargs["awqlite_reuse_activations"] = reuse_activations
    actual = quantize_int4(path, **kwargs)
    if reference is not None:
        assert actual.SerializeToString() == reference.SerializeToString()
    first_group_calls = 2 if reuse_activations else 4
    assert session_calls == (
        [(activation_name,)] * first_group_calls + [("hidden",)] * 2 + [(activation_name,)] * 2
    )
    if random_activation:
        assert not np.array_equal(captured_samples[0], captured_samples[2])
        assert len(weight_samples) == 4
        if reuse_activations:
            np.testing.assert_array_equal(weight_samples[0], weight_samples[1])
        else:
            assert not np.array_equal(weight_samples[0], weight_samples[1])
        assert not np.array_equal(weight_samples[0], weight_samples[3])


@pytest.mark.parametrize("calibration_method", ["rtn", "rtn_dq"])
@pytest.mark.parametrize("opset", [20, 21])
def test_int4_gather(tmp_path, calibration_method, opset):
    gather_rows = 8
    gather_cols = 16
    gather_block_size = 8

    m = _gather_model(gather_rows, gather_cols, tmp_path=tmp_path, opset=opset)

    m1 = quantize_int4(
        m,
        calibration_method=calibration_method,
        gather_block_size=gather_block_size,
        gather_quantize_axis=1,
    )
    m2 = quantize_int4(
        m,
        calibration_method=calibration_method,
        gather_block_size=gather_block_size,
        gather_quantize_axis=0,
    )

    def is_gather_quantized(model):
        g = gs.import_onnx(model)
        for node in g.nodes:
            if node.op != "Gather":
                continue
            for inp in node.inputs:
                if inp.name != "indices":
                    # print(f"inp={inp}, p={inp.inputs[0].op}")
                    assert inp.inputs[0].op == "DequantizeLinear", (
                        f"Input '{inp.name}' of node '{node.name}' is not quantized but should be!"
                    )
        return True

    assert is_gather_quantized(m1), "Failure in rtn_dq quantization of Gather node, quant-axis: 1"
    assert is_gather_quantized(m2), "Failure in rtn_dq quantization of Gather node, quant-axis: 0"

    def is_quant_scale_with_right_shape(model, quant_axis, block_size):
        assert quant_axis in [0, 1], "Incorrect quant-axis"  # used for 0/1 indexing below
        orig_shape = [gather_rows, gather_cols]
        graph = gs.import_onnx(model)
        found_scale = False
        for node in graph.nodes:
            if node.op == "DequantizeLinear":
                for inp in node.inputs:
                    if inp.name == "data_scale":
                        found_scale = True
                        c1 = (orig_shape[quant_axis] // block_size) == inp.shape[quant_axis]
                        c2 = orig_shape[1 - quant_axis] == inp.shape[1 - quant_axis]
                        assert c1 and c2, "Incorrect scale shape in DQ node for Gather"
        assert found_scale, "Gather DQ scale not found"
        return True

    assert is_quant_scale_with_right_shape(m1, 1, gather_block_size), (
        "DQ Scale Error in rtn_dq quantization, axis 1"
    )
    assert is_quant_scale_with_right_shape(m2, 0, gather_block_size), (
        "DQ Scale Error in rtn_dq quantization, axis 0"
    )

    data = np.arange(gather_rows * gather_cols, dtype=np.float32).reshape(gather_rows, gather_cols)
    # Symmetric INT4 RTN: the error is at most half a step, amax / 7 / 2, plus fp16 rounding.
    atol = np.abs(data).max() / 7 / 2 + 0.1
    for model in [m1, m2]:
        model = _upgrade_opset_after_quantize(model)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        output = session.run(None, {"indices": np.asarray(3, dtype=np.int64)})[0]
        assert output.shape == (gather_cols,)
        np.testing.assert_allclose(output.astype(np.float32), data[3], rtol=0, atol=atol)


@pytest.mark.parametrize("calibration_method", ["awq_lite", "awq_clip"])
@pytest.mark.parametrize("use_external_data_format", [True, False])
def test_awq_no_temp_file_leak(tmp_path, monkeypatch, calibration_method, use_external_data_format):
    """Test that tmp*.onnx and tmp*.onnx_data are written to the
    system temp directory must be removed even when quantization fails mid-run.

    Simulates the real-world failure window (OOM, bad EP, driver error) by injecting
    a RuntimeError at ORT session creation — which happens after the augmented ONNX
    has already been written to disk but before the original cleanup code was reached.

    Thread-safe: tracks the exact paths created by mkstemp during this test rather
    than glob-snapshotting the temp directory, so parallel test runs cannot interfere.
    """
    onnx_path = _matmul_model(
        w=np.random.rand(288, 16).astype(np.float32),
        in_shape=(96, 288),
        out_shape=(96, 16),
        tmp_path=tmp_path,
    )

    # Intercept mkstemp to record the exact augmented-model temp path(s) created.
    created_paths = []
    real_mkstemp = _tempfile.mkstemp

    def _tracking_mkstemp(*args, **kwargs):
        fd, path = real_mkstemp(*args, **kwargs)
        created_paths.append(path)
        return fd, path

    monkeypatch.setattr("modelopt.onnx.quantization.int4.tempfile.mkstemp", _tracking_mkstemp)

    def _raise_session_error(*args, **kwargs):
        raise RuntimeError("injected ORT session failure")

    monkeypatch.setattr(
        "modelopt.onnx.quantization.int4.create_inference_session",
        _raise_session_error,
    )

    with pytest.raises(RuntimeError, match="injected ORT session failure"):
        quantize_int4(
            onnx_path,
            calibration_method=calibration_method,
            use_external_data_format=use_external_data_format,
            block_size=8,
        )

    assert created_paths, "Expected mkstemp to be called but it was not"
    for augmented_path in created_paths:
        assert not os.path.exists(augmented_path), f"Leaked: {augmented_path}"
        if use_external_data_format:
            assert not os.path.exists(augmented_path + "_data"), f"Leaked: {augmented_path}_data"


def _reference_block_normalization(
    weight: np.ndarray, block_size: int, damping: float
) -> np.ndarray:
    """Normalize consecutive axis-0 blocks and average the input-channel axis."""
    scale = np.zeros_like(weight)
    for start in range(0, weight.shape[0], block_size):
        block = weight[start : start + block_size]
        amax = np.abs(block).max(axis=0, keepdims=True)
        scale[start : start + block_size] = np.abs(block) / (amax + damping)
    return scale.mean(1)


@pytest.mark.parametrize(
    ("ci", "co"),
    [
        (16, 3),  # ci divisible by block_size
        (10, 3),  # ci not divisible by block_size, needs padding
        (4, 3),  # ci == block_size: the per-channel route mixed-precision INT8 layers take
    ],
)
def test_get_weight_scale_matches_reference(ci, co):
    rng = np.random.RandomState(0)
    weight = rng.randn(ci, co)
    block_size = 4

    scale = get_weight_scale(weight.copy(), block_size)

    assert scale.shape == (ci,)
    np.testing.assert_allclose(
        scale,
        _reference_block_normalization(weight, block_size, np.finfo(weight.dtype).tiny),
    )


def test_awq_scale_search_per_node_supports_rank3_batched_matmul(tmp_path):
    """Per-node AWQ-Lite supports its previously accepted rank-3 MatMul weight."""
    rng = np.random.RandomState(2)
    x = rng.randn(4, 4).astype(np.float32)
    weight = rng.randn(4, 4, 4).astype(np.float32)
    block_size = 2
    input_info = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [4, 4])
    act_info = onnx.helper.make_tensor_value_info("act", onnx.TensorProto.FLOAT, [4, 4])
    output_info = onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [4, 4, 4])
    weight_initializer = onnx.numpy_helper.from_array(weight, name="w")
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node("Identity", ["x"], ["act"]),
            onnx.helper.make_node("MatMul", ["act", "w"], ["y"]),
        ],
        "rank3_matmul",
        [input_info],
        [output_info, act_info],
        [weight_initializer],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 21)])
    augmented_onnx_path = str(tmp_path / "rank3_matmul.onnx")
    save_onnx(model, augmented_onnx_path)
    session = ort.InferenceSession(augmented_onnx_path, providers=["CPUExecutionProvider"])
    act_tensor = gs.Variable("act", dtype=np.float32, shape=(4, 4))

    awq_lite, clip_alphas = run_awq_scale_search_per_node(
        [(act_tensor, weight_initializer, False, 0, "")],
        augmented_onnx_path,
        block_size,
        False,
        session,
        [None],
        [{"x": x}],
        "",
        False,
        False,
        [],
        {},
        [],
    )

    weight_scale = awq_lite[0].weight_scale
    if int4.has_cupy:
        weight_scale = int4.np.asnumpy(weight_scale)
    np.testing.assert_allclose(
        weight_scale,
        _reference_block_normalization(weight, block_size, np.finfo(weight.dtype).tiny),
        rtol=1e-6,
    )
    assert awq_lite[0].best_scale.shape == (4, 4)
    assert clip_alphas == {}


@pytest.mark.parametrize(
    ("ci", "co_parts"),
    [
        (16, [3, 2]),  # ci divisible by block_size
        (10, [3, 2]),  # ci not divisible by block_size, needs padding
    ],
)
def test_get_x_w_mean_for_subgraph_matches_reference(ci, co_parts):
    """get_x_w_mean_for_subgraph must block rows the same way get_weight_scale does.

    Regression test: it reshaped the concatenated weight straight into
    (block_size, -1), which interleaves rows from different blocks instead of
    keeping each block's `block_size` consecutive rows together, and never
    padded a `ci` that doesn't divide evenly into `block_size`.
    """
    rng = np.random.RandomState(1)
    block_size = 4
    weight_parts = [rng.randn(ci, co) for co in co_parts]
    wa_pack = [(None, onnx.numpy_helper.from_array(w), False, 0, "") for w in weight_parts]
    x = rng.randn(5, ci)

    # get_x_w_mean_for_subgraph uses int4.py's own module-level `np`, which is cupy
    # when CUDA is available: pass x through the same name so it is a cupy array in
    # that case, like production callers already do, and convert the outputs back
    # for comparison with plain numpy.
    x_m, w_m = get_x_w_mean_for_subgraph(
        wa_pack, list(range(len(wa_pack))), "unused_path", int4.np.asarray(x), block_size
    )
    if int4.has_cupy:
        x_m = int4.np.asnumpy(x_m)
        w_m = int4.np.asnumpy(w_m)

    concatenated = np.concatenate(weight_parts, axis=1)
    expected_x_m = (np.abs(x).sum(axis=0) / x.shape[0]).reshape(-1)
    np.testing.assert_allclose(x_m, expected_x_m, rtol=1e-6)
    assert w_m.shape == (ci,)
    np.testing.assert_allclose(
        w_m,
        _reference_block_normalization(concatenated, block_size, 1e-6),
        rtol=1e-5,
    )


def test_column_major_transpose_skips_other_dq_nodes():
    # Only the weights this export stored transposed get a Transpose. Other DQ nodes already in
    # the graph, here two unnamed ones, keep feeding their own MatMul unchanged, and the new
    # Transpose output does not reuse an existing tensor name.
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 8)).astype(np.float32)
    w = rng.integers(-7, 8, (8, 8)).astype(np.int8)
    gx = gs.Variable("x", dtype=np.float32, shape=x.shape)
    nodes, outputs, refs = [], [], []
    for i, k in enumerate([1, 2]):
        dq_out = gs.Variable(f"dq{i}", dtype=np.float32, shape=(8, 8))
        nodes.append(
            gs.Node(
                "DequantizeLinear",
                "",
                inputs=[
                    gs.Constant(f"q{i}", np.eye(8, dtype=np.int8)),
                    gs.Constant(f"s{i}", np.array(k, dtype=np.float32)),
                ],
                outputs=[dq_out],
            )
        )
        # The first output takes the name the new Transpose would default to.
        y_name = f"{qdq_utils._dq_out_name('w')}_transposed_back" if i == 0 else f"y{i}"
        outputs.append(gs.Variable(y_name, dtype=np.float32, shape=(4, 8)))
        nodes.append(gs.Node("MatMul", f"mm{i}", inputs=[gx, dq_out], outputs=[outputs[-1]]))
        refs.append(x * k)
    # A weight quantized by this export and stored transposed (column-major).
    w_dq_out = gs.Variable(qdq_utils._dq_out_name("w"), dtype=np.float32, shape=(8, 8))
    nodes.append(
        gs.Node(
            "DequantizeLinear",
            "",
            inputs=[gs.Constant("wq", w.T.copy()), gs.Constant("ws", np.array(1, np.float32))],
            outputs=[w_dq_out],
        )
    )
    outputs.append(gs.Variable("yw", dtype=np.float32, shape=(4, 8)))
    nodes.append(gs.Node("MatMul", "mmw", inputs=[gx, w_dq_out], outputs=[outputs[-1]]))
    refs.append(x @ w.astype(np.float32))
    graph = gs.Graph(nodes, inputs=[gx], outputs=outputs, opset=21)

    qdq_utils.insert_transpose_nodes_for_column_major(graph, ["w"])

    assert sum(node.op == "Transpose" for node in graph.nodes) == 1
    model = gs.export_onnx(graph)
    model.ir_version = 10
    options = ort.SessionOptions()
    # Keep ORT from fusing DQ + MatMul into an integer MatMul that quantizes x.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        model.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    for y, ref in zip(session.run(None, {"x": x}), refs):
        np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-5)


def test_column_major_transpose_name_avoids_subgraph_names():
    # A name defined inside an If branch may not be redefined in the enclosing graph (ONNX SSA),
    # so the new Transpose output must not reuse one.
    taken = f"{qdq_utils._dq_out_name('w')}_transposed_back"
    x = gs.Variable("x", dtype=np.float32, shape=(4, 8))
    cond = gs.Variable("cond", dtype=np.bool_, shape=())
    w_dq_out = gs.Variable(qdq_utils._dq_out_name("w"), dtype=np.float32, shape=(8, 8))
    dq = gs.Node(
        "DequantizeLinear",
        "",
        inputs=[
            gs.Constant("wq", np.eye(8, dtype=np.int8)),
            gs.Constant("ws", np.array(1, np.float32)),
        ],
        outputs=[w_dq_out],
    )
    mm_out = gs.Variable("mm_out", dtype=np.float32, shape=(4, 8))
    mm = gs.Node("MatMul", "mm", inputs=[x, w_dq_out], outputs=[mm_out])

    def branch(name):
        local = gs.Variable(taken, dtype=np.float32, shape=(4, 8))
        out = gs.Variable(f"{name}_out", dtype=np.float32, shape=(4, 8))
        nodes = [
            gs.Node("Identity", f"{name}_id", inputs=[mm_out], outputs=[local]),
            gs.Node("Identity", f"{name}_out_id", inputs=[local], outputs=[out]),
        ]
        return gs.Graph(nodes, inputs=[], outputs=[out], name=name)

    y = gs.Variable("y", dtype=np.float32, shape=(4, 8))
    if_node = gs.Node(
        "If",
        "if",
        inputs=[cond],
        outputs=[y],
        attrs={"then_branch": branch("then"), "else_branch": branch("else")},
    )
    graph = gs.Graph([dq, mm, if_node], inputs=[x, cond], outputs=[y], opset=21)

    qdq_utils.insert_transpose_nodes_for_column_major(graph, ["w"])

    transposes = [node for node in graph.nodes if node.op == "Transpose"]
    assert len(transposes) == 1
    assert transposes[0].outputs[0].name != taken
    model = gs.export_onnx(graph)
    model.ir_version = 10
    onnx.checker.check_model(model, full_check=True)
