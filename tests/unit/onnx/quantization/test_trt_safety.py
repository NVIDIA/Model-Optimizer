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
    ("kernel", "pads", "bias", "rewritable"),
    [
        (16, [0, 0, 0, 0], True, True),
        (16, [0, 0, 0, 0], False, True),
        (17, [0, 0, 0, 0], True, False),
        (16, [1, 1, 1, 1], True, False),
    ],
)
def test_rewrite_strided_convs(kernel, pads, bias, rewritable):
    """A non-overlapping stride-16 Conv becomes an exact MatMul; any other stride-16 Conv raises."""
    x = gs.Variable("x", np.float32, [2, 3, 32, 48])
    graph = gs.Graph(inputs=[x], opset=17)
    # ONNX marks an omitted optional input with an empty name.
    b = _const("b", [8]) if bias else gs.Variable.empty()
    y = graph.layer(
        op="Conv",
        inputs=[x, _const("w", [8, 3, kernel, kernel]), b],
        outputs=["conv"],
        attrs={"strides": [16, 16], "pads": pads},
        name="patch_embed",
    )[0]
    y = graph.layer(op="Relu", inputs=[y], outputs=["relu"])[0]
    # An existing initializer with the name the rewrite would give the MatMul weight.
    offset = gs.Constant("w_matmul", np.full([1], 0.5, np.float32))
    graph.outputs = [graph.layer(op="Add", inputs=[y, offset], outputs=["y"])[0]]
    graph.outputs[0].dtype = np.float32
    model = _export(graph)

    if not rewritable:
        with pytest.raises(ValueError, match="patch_embed"):
            rewrite_strided_convs(model, max_stride=8)
        return
    rewritten, names = rewrite_strided_convs(model, max_stride=8)
    assert names == ["patch_embed"]
    assert "Conv" not in {n.op_type for n in rewritten.graph.node}
    # The MatMul keeps the Conv's name, so node exclusion patterns still match it.
    assert "patch_embed" in {n.name for n in rewritten.graph.node if n.op_type == "MatMul"}
    feed = {"x": RNG.standard_normal([2, 3, 32, 48]).astype(np.float32)}
    np.testing.assert_allclose(_run(rewritten, feed), _run(model, feed), rtol=1e-5, atol=1e-5)


def _transformer_blocks(num_blocks=2, dim=16):
    """Post-norm residual blocks x = LayerNorm(x + fc(x)) on the graph input, then a head MatMul.

    The stream starts at a graph input, which has no producer, and reaches the first residual Add
    through Identity and a Reshape whose runtime shape, Shape(x), the branch shares. The first
    block's output is also a graph output, which ORT quantization renames.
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
            shape = graph.layer(op="Shape", inputs=[x], outputs=["x_shape"])[0]
            skip = graph.layer(op="Identity", inputs=[x], outputs=["x_copy"])[0]
            skip = graph.layer(op="Reshape", inputs=[skip, shape], outputs=["skip"])[0]
            h = graph.layer(op="Reshape", inputs=[h, shape], outputs=["fc0_reshaped"])[0]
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
        direct_io_types=True,
        high_precision_dtype="fp32",
    )
    # Graph inputs that a non-Q node reads stay float, so ORT can load the model.
    ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    graph = gs.import_onnx(onnx.load(output))

    def reads_dq(node, idx=0):
        return any(p.op == "DequantizeLinear" for p in node.inputs[idx].inputs)

    def skip_path_reads_dq(node):
        tensor = node.inputs[0]
        while tensor.inputs:
            if tensor.inputs[0].op == "DequantizeLinear":
                return True
            tensor = tensor.inputs[0].inputs[0]
        return False

    # Quantization renames tensors but keeps node names.
    resid0, resid1 = (next(n for n in graph.nodes if n.name == f"resid{i}") for i in (0, 1))
    stream_reads = [skip_path_reads_dq(resid0), reads_dq(resid1)]
    # Safety: the residual stream is read unquantized, both on the path from the graph input
    # (resid0's skip) and from the renamed graph output (resid1's skip). General quantizes both.
    assert stream_reads == ([False, False] if trt_runtime == "safety" else [True, True])
    # Block GEMMs keep their INT8 activations either way (the output head is never quantized).
    fcs = [n for n in graph.nodes if n.op == "MatMul" and n.outputs[0].name.startswith("fc")]
    assert len(fcs) == 2
    assert all(reads_dq(n) for n in fcs)


def _patch_conv_model(path):
    x = gs.Variable("x", np.float32, [1, 3, 128, 128])
    graph = gs.Graph(inputs=[x], opset=17)
    y = graph.layer(
        op="Conv",
        inputs=[x, _const("w", [64, 3, 16, 16])],
        outputs=["patches"],
        attrs={"strides": [16, 16]},
        name="patch_embed",
    )[0]
    y = graph.layer(
        op="Conv", inputs=[y, _const("w1", [64, 64, 1, 1])], outputs=["y"], name="proj"
    )[0]
    y.dtype = np.float32
    graph.outputs = [y]
    _export(graph, path)


_CALIBRATION = {"x": RNG.standard_normal([2, 3, 128, 128]).astype(np.float32)}


@pytest.mark.parametrize("op_types_to_exclude", [None, ["Conv"]])
def test_safety_quantize_patch_conv(tmp_path, op_types_to_exclude):
    """The rewritten patch embedding is staged without touching other files and follows Conv exclusion."""
    source = tmp_path / "model.onnx"
    _patch_conv_model(source)
    unrelated = tmp_path / "model_safety.onnx"  # e.g. a saved baseline at the old staging name
    unrelated.write_bytes(b"keep me")

    moq.quantize(
        str(source),
        quantize_mode="int8",
        calibration_data=_CALIBRATION,
        calibration_eps=["cpu"],
        op_types_to_exclude=op_types_to_exclude,
        trt_runtime="safety",
    )
    assert unrelated.read_bytes() == b"keep me"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "model.onnx", "model.quant.onnx", "model_safety.onnx"
    ]  # fmt: skip
    quantized = gs.import_onnx(onnx.load(tmp_path / "model.quant.onnx"))
    patch = next(n for n in quantized.nodes if n.name == "patch_embed")
    assert patch.op == "MatMul"
    reads_dq = patch.inputs[0].inputs[0].op == "DequantizeLinear"
    assert reads_dq == (op_types_to_exclude is None)


def test_safety_refusal_leaves_output_dir_unchanged(tmp_path):
    """A calibration cache of the source model cannot cover the rewritten MatMul: refuse cleanly."""
    source, cache = tmp_path / "model.onnx", tmp_path / "calib.cache"
    _patch_conv_model(source)
    cache.write_text("{}")
    with pytest.raises(ValueError, match="calibration_cache_path"):
        moq.quantize(
            str(source),
            quantize_mode="int8",
            calibration_data=_CALIBRATION,
            calibration_cache_path=str(cache),
            calibration_eps=["cpu"],
            trt_runtime="safety",
        )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["calib.cache", "model.onnx"]
