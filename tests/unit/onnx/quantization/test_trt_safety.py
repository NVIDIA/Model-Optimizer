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

"""Graph changes made by ``trt_runtime="safety"``."""

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import onnxruntime as ort
import pytest

import modelopt.onnx.quantization as moq
from modelopt.onnx.quantization.graph_rewrites import rewrite_strided_convs

RNG = np.random.default_rng(0)


def _const(name, shape):
    return gs.Constant(name, RNG.standard_normal(shape).astype(np.float32))


def _export(graph, path=None):
    model = gs.export_onnx(graph)
    model.ir_version = 10
    if path is not None:
        onnx.save(model, path)
    return model


def _run(model, feed):
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(None, feed)[0]


@pytest.mark.parametrize(
    ("kernel", "pads", "rewritable"),
    [(16, [0, 0, 0, 0], True), (17, [0, 0, 0, 0], False), (16, [1, 1, 1, 1], False)],
)
def test_rewrite_strided_convs(kernel, pads, rewritable):
    """A non-overlapping stride-16 Conv becomes an exact MatMul; any other stride-16 Conv raises."""
    x = gs.Variable("x", np.float32, [2, 3, 32, 48])
    graph = gs.Graph(inputs=[x], opset=17)
    y = graph.layer(
        op="Conv",
        inputs=[x, _const("w", [8, 3, kernel, kernel]), _const("b", [8])],
        outputs=["conv"],
        attrs={"strides": [16, 16], "pads": pads},
        name="patch_embed",
    )[0]
    graph.outputs = [graph.layer(op="Relu", inputs=[y], outputs=["y"])[0]]
    graph.outputs[0].dtype = np.float32
    model = _export(graph)

    if not rewritable:
        with pytest.raises(ValueError, match="patch_embed"):
            rewrite_strided_convs(model, max_stride=8)
        return
    rewritten, count = rewrite_strided_convs(model, max_stride=8)
    assert count == 1
    assert "Conv" not in {n.op_type for n in rewritten.graph.node}
    # The MatMul keeps the Conv's name, so node exclusion patterns still match it.
    assert "patch_embed" in {n.name for n in rewritten.graph.node if n.op_type == "MatMul"}
    feed = {"x": RNG.standard_normal([2, 3, 32, 48]).astype(np.float32)}
    np.testing.assert_allclose(_run(rewritten, feed), _run(model, feed), rtol=1e-5, atol=1e-5)


def _transformer_blocks(num_blocks=2, dim=16):
    """Post-norm residual blocks x = LayerNorm(x + fc(x)) on the graph input, then a head MatMul.

    The stream starts at a graph input, which has no producer, and reaches the first residual Add
    through a Reshape. The first block's output is also a graph output, which ORT quantization
    renames.
    """
    x = gs.Variable("input", np.float32, [1, 8, dim])
    graph = gs.Graph(inputs=[x], opset=17)
    hidden = []
    for i in range(num_blocks):
        h = graph.layer(
            op="MatMul", inputs=[x, _const(f"fc{i}_w", [dim, dim])], outputs=[f"fc{i}"]
        )[0]
        h = graph.layer(op="Add", inputs=[h, _const(f"fc{i}_b", [dim])], outputs=[f"fc{i}_bias"])[0]
        skip = x
        if i == 0:
            shape = gs.Constant("skip_shape", np.array([1, 8, dim], np.int64))
            skip = graph.layer(op="Reshape", inputs=[x, shape], outputs=["skip"])[0]
        h = graph.layer(op="Add", inputs=[skip, h], outputs=[f"resid{i}"], name=f"resid{i}")[0]
        scale = gs.Constant(f"ln{i}_scale", np.ones(dim, np.float32))
        x = graph.layer(op="LayerNormalization", inputs=[h, scale], outputs=[f"ln{i}"])[0]
        hidden.append(x)
    out = graph.layer(op="MatMul", inputs=[x, _const("head_w", [dim, 4])], outputs=["logits"])[0]
    out.dtype = hidden[0].dtype = np.float32
    graph.outputs = [out, hidden[0]]
    return graph


@pytest.mark.parametrize("trt_runtime", ["general", "safety"])
def test_safety_keeps_residual_stream_unquantized(tmp_path, trt_runtime):
    """Safety: residual-Add skip inputs read the residual stream without Q/DQ; GEMMs keep INT8."""
    source, output = tmp_path / "source.onnx", tmp_path / "quantized.onnx"
    _export(_transformer_blocks(), source)
    moq.quantize(
        str(source),
        output_path=str(output),
        quantize_mode="int8",
        calibration_data={"input": RNG.standard_normal([4, 8, 16]).astype(np.float32)},
        calibration_eps=["cpu"],
        trt_runtime=trt_runtime,
    )
    graph = gs.import_onnx(onnx.load(output))

    def reads_dq(node, idx=0):
        return any(p.op == "DequantizeLinear" for p in node.inputs[idx].inputs)

    reshape = next(n for n in graph.nodes if n.op == "Reshape")
    resid1 = next(n for n in graph.nodes if n.name == "resid1")
    stream_reads = [reads_dq(reshape), reads_dq(resid1)]
    # Safety: the residual stream is read unquantized, both through the Reshape of the graph input
    # (resid0's skip) and from the renamed graph output (resid1's skip). General quantizes both.
    assert stream_reads == ([False, False] if trt_runtime == "safety" else [True, True])
    # Block GEMMs keep their INT8 activations either way (the output head is never quantized).
    fcs = [n for n in graph.nodes if n.op == "MatMul" and n.outputs[0].name.startswith("fc")]
    assert len(fcs) == 2
    assert all(reads_dq(n) for n in fcs)
