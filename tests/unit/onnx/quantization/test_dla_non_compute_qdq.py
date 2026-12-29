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

"""``--target_dla`` must not quantize tensors that feed no INT8 compute.

Covers ``remove_dla_non_compute_qdq`` directly on hand-built Q/DQ graphs, including the cases the
pass must keep, and end to end through ``quantize(target_dla=True)``.
"""

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest

import modelopt.onnx.quantization as moq
from modelopt.onnx.quantization.qdq_graph import remove_dla_non_compute_qdq


def _qdq(graph, tensor, name):
    """Return ``DQ(Q(tensor))``."""
    scale = gs.Constant(f"{name}_scale", np.array(0.1, dtype=np.float32))
    zero_point = gs.Constant(f"{name}_zp", np.array(0, dtype=np.int8))
    quantized = graph.layer(
        op="QuantizeLinear",
        name=f"{name}_q",
        inputs=[tensor, scale, zero_point],
        outputs=[f"{name}_q_out"],
    )[0]
    return graph.layer(
        op="DequantizeLinear",
        name=f"{name}_dq",
        inputs=[quantized, scale, zero_point],
        outputs=[f"{name}_dq_out"],
    )[0]


def _is_quantized(tensor):
    return bool(tensor.inputs) and tensor.inputs[0].op == "DequantizeLinear"


def _const(name, shape, value=0.5):
    return gs.Constant(name, np.full(shape, value, dtype=np.float32))


def _conv(graph, name, tensor, channels=2):
    """Conv whose activation and weight are both quantized, as ``target_dla`` produces."""
    weight = _qdq(graph, _const(f"{name}_w", [channels, channels, 1, 1]), f"{name}_w")
    return graph.layer(
        op="Conv", name=name, inputs=[_qdq(graph, tensor, f"{name}_in"), weight], outputs=[name]
    )[0]


def _node(graph, name):
    return next(node for node in graph.nodes if node.name == name)


def _graph(shape=(1, 2, 4, 4)):
    data = gs.Variable("x", dtype=np.float32, shape=list(shape))
    return gs.Graph(inputs=[data], opset=19), data


def test_input_preprocessing_chain_is_unquantized():
    """Cast -> Sub(mean) -> Mul(scale) -> Pad before the first Conv carries no INT8 compute."""
    graph, data = _graph()
    cast = graph.layer(op="Cast", name="cast", inputs=[data], outputs=["cast"], attrs={"to": 1})[0]
    sub = graph.layer(
        op="Sub",
        name="sub",
        inputs=[_qdq(graph, cast, "cast"), _qdq(graph, _const("mean", [1, 2, 1, 1]), "mean")],
        outputs=["sub"],
    )[0]
    mul = graph.layer(
        op="Mul",
        name="mul",
        inputs=[_qdq(graph, sub, "sub"), _qdq(graph, _const("std", [1, 2, 1, 1]), "std")],
        outputs=["mul"],
    )[0]
    pads = gs.Constant("pads", np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64))
    pad = graph.layer(
        op="Pad", name="pad", inputs=[_qdq(graph, mul, "mul"), pads], outputs=["pad"]
    )[0]
    graph.outputs = [_conv(graph, "conv", pad)]
    for output in graph.outputs:
        output.dtype = np.float32

    # Cast->Sub, mean, Sub->Mul, std, Mul->Pad.
    assert remove_dla_non_compute_qdq(graph) == 5

    assert not any(
        _is_quantized(tensor)
        for name in ("sub", "mul", "pad")
        for tensor in _node(graph, name).inputs
    )
    # The Q/DQ that feeds the Conv, and the Conv weight, are INT8 compute operands.
    assert all(_is_quantized(tensor) for tensor in _node(graph, "conv").inputs)


def test_elementwise_with_constant_after_conv_is_kept():
    """``Conv -> Add(positional constant)`` is compute, not input preprocessing."""
    graph, data = _graph()
    conv = _conv(graph, "conv", data)
    add = graph.layer(
        op="Add",
        name="add",
        inputs=[_qdq(graph, conv, "conv_out"), _qdq(graph, _const("pos", [1, 2, 4, 4]), "pos")],
        outputs=["add"],
    )[0]
    graph.outputs = [_conv(graph, "tail", add)]

    assert remove_dla_non_compute_qdq(graph) == 0
    assert all(_is_quantized(tensor) for tensor in _node(graph, "add").inputs)


@pytest.mark.parametrize("pad_output_quantized", [True, False])
def test_pad_data_input(pad_output_quantized):
    """Pad data input is unquantized only when the Pad output is quantized right after it.

    Otherwise the Pad output feeds a graph output directly, with no quantized consumer.
    """
    graph, data = _graph()
    relu = graph.layer(
        op="Relu", name="relu", inputs=[_conv(graph, "first", data)], outputs=["relu"]
    )[0]
    pads = gs.Constant("pads", np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64))
    pad = graph.layer(
        op="Pad", name="pad", inputs=[_qdq(graph, relu, "relu"), pads], outputs=["pad"]
    )[0]
    graph.outputs = [_conv(graph, "last", pad) if pad_output_quantized else pad]

    removed = remove_dla_non_compute_qdq(graph)

    assert removed == int(pad_output_quantized)
    assert _is_quantized(_node(graph, "pad").inputs[0]) is not pad_output_quantized


def test_layout_tail_after_conv_is_unquantized():
    """Conv -> Reshape -> Transpose -> Reshape -> output (DepthToSpace) needs no Q/DQ."""
    graph, data = _graph()
    tensor = _conv(graph, "conv", data)
    shapes = {"r1": [1, 2, 1, 1, 4, 4], "r2": [1, 2, 4, 4]}
    tensor = graph.layer(
        op="Reshape",
        name="r1",
        inputs=[
            _qdq(graph, tensor, "conv_out"),
            gs.Constant("s1", np.array(shapes["r1"], dtype=np.int64)),
        ],
        outputs=["r1"],
    )[0]
    tensor = graph.layer(
        op="Transpose",
        name="t",
        inputs=[_qdq(graph, tensor, "r1")],
        outputs=["t"],
        attrs={"perm": [0, 1, 4, 2, 5, 3]},
    )[0]
    tensor = graph.layer(
        op="Reshape",
        name="r2",
        inputs=[
            _qdq(graph, tensor, "t"),
            gs.Constant("s2", np.array(shapes["r2"], dtype=np.int64)),
        ],
        outputs=["r2"],
    )[0]
    graph.outputs = [tensor]

    assert remove_dla_non_compute_qdq(graph) == 3

    assert not any(_is_quantized(_node(graph, name).inputs[0]) for name in ("r1", "t", "r2"))
    # The Conv's own operands are INT8 compute and stay quantized.
    assert all(_is_quantized(tensor) for tensor in _node(graph, "conv").inputs)


def test_layout_tail_after_softmax_is_kept():
    """A layout chain that starts after a non-compute op (SSD scores) keeps its Q/DQ."""
    graph, data = _graph()
    softmax = graph.layer(op="Softmax", name="softmax", inputs=[data], outputs=["softmax"])[0]
    reshape = graph.layer(
        op="Reshape",
        name="reshape",
        inputs=[
            _qdq(graph, softmax, "softmax"),
            gs.Constant("shape", np.array([1, 2, 16], dtype=np.int64)),
        ],
        outputs=["reshape"],
    )[0]
    graph.outputs = [reshape]

    assert remove_dla_non_compute_qdq(graph) == 0
    assert _is_quantized(_node(graph, "reshape").inputs[0])


def test_layout_chain_feeding_compute_is_kept():
    """A layout chain that ends in a Conv, not at the graph outputs, is not a tail."""
    graph, data = _graph()
    tensor = _conv(graph, "first", data)
    transpose = graph.layer(
        op="Transpose",
        name="t",
        inputs=[_qdq(graph, tensor, "first_out")],
        outputs=["t"],
        attrs={"perm": [0, 1, 3, 2]},
    )[0]
    graph.outputs = [_conv(graph, "last", transpose)]

    assert remove_dla_non_compute_qdq(graph) == 0
    assert _is_quantized(_node(graph, "t").inputs[0])


def test_shared_qdq_is_bypassed_only_on_the_tail_edge():
    """A Q/DQ that feeds a tail Reshape and an Add is bypassed for the Reshape only."""
    graph, data = _graph()
    conv = _conv(graph, "conv", data)
    shared = _qdq(graph, conv, "conv_out")
    reshape = graph.layer(
        op="Reshape",
        name="reshape",
        inputs=[shared, gs.Constant("shape", np.array([1, 2, 16], dtype=np.int64))],
        outputs=["reshape"],
    )[0]
    add = graph.layer(
        op="Add", name="add", inputs=[shared, _qdq(graph, data, "skip")], outputs=["add"]
    )[0]
    graph.outputs = [reshape, add]

    assert remove_dla_non_compute_qdq(graph) == 1
    assert _node(graph, "reshape").inputs[0] is conv
    assert _is_quantized(_node(graph, "add").inputs[0])


def test_graph_without_matches_is_unchanged():
    graph, data = _graph()
    graph.outputs = [_conv(graph, "last", _conv(graph, "first", data))]
    before = sorted(node.name for node in graph.nodes)

    assert remove_dla_non_compute_qdq(graph) == 0
    assert sorted(node.name for node in graph.nodes) == before


def _quantize_dla(tmp_path, graph, output_shape):
    """Export ``graph``, quantize it with ``target_dla`` and return the quantized graph."""
    for output in graph.outputs:
        output.dtype = np.float32
        output.shape = list(output_shape)
    source, output = tmp_path / "source.onnx", tmp_path / "quantized.onnx"
    model = gs.export_onnx(graph)
    model.ir_version = 10
    onnx.save(model, source)
    data = np.linspace(-1, 1, 32, dtype=np.float32).reshape(1, 2, 4, 4)
    moq.quantize(
        str(source),
        output_path=str(output),
        quantize_mode="int8",
        high_precision_dtype="fp16",
        calibration_data={"x": data},
        calibration_eps=["cpu"],
        target_dla=True,
    )
    quantized = onnx.load(output)
    onnx.checker.check_model(quantized, full_check=True)
    return gs.import_onnx(quantized)


def test_target_dla_super_resolution_tail(tmp_path):
    """DepthToSpace after the last Conv gets no Q/DQ; the Conv keeps its INT8 operands."""
    graph, data = _graph()
    weight = _const("w", [8, 2, 1, 1])
    conv = graph.layer(op="Conv", name="conv", inputs=[data, weight], outputs=["conv"])[0]
    reshape = graph.layer(
        op="Reshape",
        name="r1",
        inputs=[conv, gs.Constant("s1", np.array([1, 2, 2, 2, 4, 4], dtype=np.int64))],
        outputs=["r1"],
    )[0]
    transpose = graph.layer(
        op="Transpose",
        name="t",
        inputs=[reshape],
        outputs=["t"],
        attrs={"perm": [0, 1, 4, 2, 5, 3]},
    )[0]
    graph.outputs = [
        graph.layer(
            op="Reshape",
            name="r2",
            inputs=[transpose, gs.Constant("s2", np.array([1, 2, 8, 8], dtype=np.int64))],
            outputs=["r2"],
        )[0]
    ]

    quantized = _quantize_dla(tmp_path, graph, (1, 2, 8, 8))

    nodes = {node.name: node for node in quantized.nodes}
    assert _is_quantized(nodes["conv"].inputs[0])
    for name in ("r1", "t", "r2"):
        assert not _is_quantized(nodes[name].inputs[0]), f"{name} input is quantized"


def test_target_dla_preprocessing_before_conv(tmp_path):
    """(x - mean) * scale, Pad, then Conv: only the Conv input is quantized."""
    graph, data = _graph()
    sub = graph.layer(
        op="Sub", name="sub", inputs=[data, _const("mean", [1, 2, 1, 1], 0.1)], outputs=["sub"]
    )[0]
    mul = graph.layer(
        op="Mul", name="mul", inputs=[sub, _const("std", [1, 2, 1, 1], 2.0)], outputs=["mul"]
    )[0]
    pad = graph.layer(
        op="Pad",
        name="pad",
        inputs=[mul, gs.Constant("pads", np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64))],
        outputs=["pad"],
    )[0]
    weight = _const("w", [2, 2, 3, 3])
    graph.outputs = [graph.layer(op="Conv", name="conv", inputs=[pad, weight], outputs=["conv"])[0]]

    quantized = _quantize_dla(tmp_path, graph, (1, 2, 4, 4))

    nodes = {node.name: node for node in quantized.nodes}
    assert _is_quantized(nodes["conv"].inputs[0])
    for name in ("sub", "mul", "pad"):
        assert not any(_is_quantized(tensor) for tensor in nodes[name].inputs), name
