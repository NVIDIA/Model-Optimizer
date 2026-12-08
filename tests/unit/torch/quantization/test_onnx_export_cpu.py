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

"""Unit tests for ONNX export for CPU quantization."""

import copy
import inspect
import io
import weakref

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from _test_utils.torch.misc import set_seed
from _test_utils.torch.quantization.models import SimpleLinear
from _test_utils.torch.quantization.onnx_export import TEST_MODELS, onnx_export_tester
from onnx import TensorProto, helper, numpy_helper

import modelopt.onnx.export.nvfp4_exporter as nvfp4_mod
import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.tensor_quant as tensor_quant
from modelopt.onnx import utils
from modelopt.onnx.export import NVFP4QuantExporter
from modelopt.onnx.export.nvfp4_exporter import (
    _encode_nvfp4_block_scale,
    _materialize_weight_initializer,
)
from modelopt.onnx.quantization.qdq_utils import fp4qdq_to_2dq
from modelopt.torch._deploy.utils import OnnxBytes, get_onnx_bytes_and_metadata
from modelopt.torch.quantization.nn.functional import normalized_hadamard_transform
from modelopt.torch.quantization.qtensor import NVFP4QTensor
from modelopt.torch.quantization.utils import export_torch_mode, is_quantized_linear


def _export_to_onnx(model, sample_input, **kwargs):
    buffer = io.BytesIO()
    if "enable_onnx_checker" in inspect.signature(torch.onnx.export).parameters:
        kwargs["enable_onnx_checker"] = False
    torch.onnx.export(model, sample_input, buffer, dynamo=False, **kwargs)
    buffer.seek(0)
    return onnx.load_model_from_string(buffer.read())


@pytest.mark.parametrize("model_cls", TEST_MODELS)
@pytest.mark.parametrize(
    ("num_bits", "per_channel_quantization", "constant_folding"),
    [
        (8, True, True),
        (8, False, True),
        (8, True, False),
        (8, False, False),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_onnx_export_cpu(model_cls, num_bits, per_channel_quantization, constant_folding, dtype):
    # TODO: ORT output correctness tests sometimes fails due to random seed.
    # It needs to be investigated closer (lower priority). Lets set a seed for now.
    set_seed(90)
    onnx_export_tester(
        model_cls(), "cpu", num_bits, per_channel_quantization, constant_folding, dtype
    )


def test_fp8_conv_export_preserves_custom_qdq_and_kernel_shape():
    model = torch.nn.Conv2d(3, 4, 3, bias=False).eval()
    sample_input = torch.randn(1, 3, 8, 8)
    model = mtq.quantize(
        model,
        mtq.FP8_DEFAULT_CFG,
        forward_loop=lambda quantized_model: quantized_model(sample_input),
    )

    exported_model = _export_to_onnx(model, sample_input, opset_version=20)
    producers = {output: node for node in exported_model.graph.node for output in node.output}
    conv = next(node for node in exported_model.graph.node if node.op_type == "Conv")

    for conv_input in conv.input[:2]:
        dequantize = producers[conv_input]
        quantize = producers[dequantize.input[0]]
        assert dequantize.op_type == "TRT_FP8DequantizeLinear"
        assert quantize.op_type == "TRT_FP8QuantizeLinear"

    value_info = {value.name: value for value in exported_model.graph.value_info}
    weight_dequantize = producers[conv.input[1]]
    weight_quantize = producers[weight_dequantize.input[0]]
    for value_name in (*weight_quantize.output, *weight_dequantize.output):
        shape = [
            dimension.dim_value for dimension in value_info[value_name].type.tensor_type.shape.dim
        ]
        assert shape == [4, 3, 3, 3]

    kernel_shape = next(
        attribute for attribute in conv.attribute if attribute.name == "kernel_shape"
    )
    assert list(kernel_shape.ints) == [3, 3]
    onnx.checker.check_model(exported_model)


def test_nvfp4_exported_onnx_is_topologically_sorted(monkeypatch):
    def forward_loop(model):
        model(sample_input)

    def cpu_dynamic_block_quantize(inputs, *args):
        return inputs

    monkeypatch.setattr(tensor_quant, "dynamic_block_quantize_op", cpu_dynamic_block_quantize)

    model = SimpleLinear().eval()
    sample_input = model.get_input()
    model = mtq.quantize(model, mtq.NVFP4_DEFAULT_CFG, forward_loop=forward_loop)

    for module in model.modules():
        assert not isinstance(module, torch.nn.Linear) or is_quantized_linear(module)
        if isinstance(module, torch.nn.Linear):
            module.input_quantizer.disable()
            module.weight_quantizer._onnx_quantizer_type = "static"

    exported_model = _export_to_onnx(
        model,
        sample_input,
        input_names=["input"],
        output_names=["output"],
        export_params=True,
        opset_version=21,
    )
    assert any(node.op_type == "TRT_FP4QDQ" for node in exported_model.graph.node)

    converted_model = NVFP4QuantExporter.process_model(exported_model)
    assert not any(node.op_type == "TRT_FP4QDQ" for node in converted_model.graph.node)
    onnx.checker.check_model(converted_model)


@pytest.mark.parametrize(
    ("convert", "deprecated"),
    [
        pytest.param(NVFP4QuantExporter.process_model, False, id="exporter"),
        pytest.param(fp4qdq_to_2dq, True, id="deprecated-shim"),
    ],
)
@pytest.mark.parametrize(
    "scale_case",
    ["fp8-rounding", "fp32-tensor-arithmetic", "fp32-block-arithmetic", "e2m1-boundary"],
)
def test_nvfp4_packed_weights_match_eager(scale_case, convert, deprecated):
    block_size = 16
    if scale_case == "fp8-rounding":
        weight = np.zeros((4, block_size), dtype=np.float16)
        weight[0, 0] = 6.0
        weight[1, :2] = [0.231689453125, 0.0297393798828125]
        expected_scale = np.array([[448.0], [18.0], [1.0], [1.0]], dtype=np.float32)
    elif scale_case == "fp32-tensor-arithmetic":
        weight = np.zeros((2, block_size), dtype=np.float16)
        weight[0, 0] = 3.296875
        weight[1, 0] = 2.099609375
        weight[1, -2:] = [-1.501953125, 0.6181640625]
        expected_scale = np.array([[448.0], [288.0]], dtype=np.float32)
    elif scale_case == "fp32-block-arithmetic":
        weight = np.zeros((2, block_size), dtype=np.float16)
        weight[:, 0] = [2.24609375, 2.515625]
        expected_scale = np.array([[384.0], [448.0]], dtype=np.float32)
    else:
        # weight[1, 10] / scale is exactly -1.75, where division and the reciprocal pick different codes.
        weight = np.zeros((2, block_size), dtype=np.float16)
        weight[0, 0] = 0.34375
        weight[1, 0] = 0.057861328125
        weight[1, 10] = -0.01611328125
        expected_scale = np.array([[448.0], [72.0]], dtype=np.float32)

    weight_dq = helper.make_tensor_value_info("weight_dq", TensorProto.FLOAT, list(weight.shape))
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "TRT_FP4QDQ",
                    ["weight"],
                    ["weight_dq"],
                    name="weight_qdq",
                    block_size=block_size,
                ),
                helper.make_node(
                    "MatMul",
                    ["activation", "weight_dq"],
                    ["output"],
                    name="matmul",
                ),
            ],
            "nvfp4_packed_weights",
            [
                helper.make_tensor_value_info(
                    "activation", TensorProto.FLOAT16, [1, weight.shape[0]]
                )
            ],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT16, [1, weight.shape[1]])],
            [numpy_helper.from_array(weight, "weight")],
            value_info=[weight_dq],
        ),
        opset_imports=[helper.make_opsetid("", 23)],
    )

    if deprecated:
        with pytest.warns(DeprecationWarning):
            converted = convert(model)
    else:
        converted = convert(model)
    eager_qtensor, eager_scale, _ = NVFP4QTensor.quantize(
        torch.from_numpy(weight.astype(np.float32)), block_size
    )

    np.testing.assert_array_equal(eager_scale.float().cpu().numpy(), expected_scale)

    fp8_scale = next(
        initializer
        for initializer in converted.graph.initializer
        if initializer.name == "weight_f8_scale"
    )
    np.testing.assert_array_equal(
        np.frombuffer(fp8_scale.raw_data, dtype=np.uint8),
        eager_scale.view(torch.uint8).cpu().numpy().reshape(-1),
    )

    fp4_weight = next(
        initializer
        for initializer in converted.graph.initializer
        if initializer.name == "weight_f4"
    )
    np.testing.assert_array_equal(
        np.frombuffer(fp4_weight.raw_data, dtype=np.uint8),
        eager_qtensor._quantized_data.cpu().numpy().reshape(-1),
    )


@pytest.mark.parametrize("scale", [np.nan, np.inf, -1.0])
def test_nvfp4_rejects_invalid_block_scale(scale):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        _encode_nvfp4_block_scale(np.array([scale], dtype=np.float32))


def test_nvfp4_shared_activation_reuses_cast():
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 32])
    outputs = [
        helper.make_tensor_value_info("output0", TensorProto.FLOAT, [4, 64]),
        helper.make_tensor_value_info("output1", TensorProto.FLOAT, [4, 64]),
    ]
    nodes = []
    initializers = []
    value_info = []

    for index in range(2):
        weight_name = f"linear{index}.weight"
        fp4qdq_output = f"fp4qdq_output{index}"
        initializers.append(
            numpy_helper.from_array(
                np.linspace(-1.0, 1.0, num=32 * 64, dtype=np.float32).reshape(32, 64),
                weight_name,
            )
        )
        value_info.append(helper.make_tensor_value_info(fp4qdq_output, TensorProto.FLOAT, [32, 64]))
        nodes.extend(
            [
                helper.make_node(
                    "TRT_FP4QDQ",
                    inputs=[weight_name],
                    outputs=[fp4qdq_output],
                    name=f"weight{index}_fp4qdq",
                    block_size=16,
                ),
                helper.make_node(
                    "MatMul",
                    inputs=["input", fp4qdq_output],
                    outputs=[f"output{index}"],
                    name=f"matmul{index}",
                ),
            ]
        )

    model = helper.make_model(
        helper.make_graph(
            nodes,
            "shared_activation_nvfp4",
            [input_tensor],
            outputs,
            initializers,
            value_info=value_info,
        )
    )

    converted_model = NVFP4QuantExporter.process_model(model)
    activation_casts = [
        node
        for node in converted_model.graph.node
        if node.op_type == "Cast" and node.input == ["input"]
    ]
    assert len(activation_casts) == 1
    assert activation_casts[0].output == ["input_f16"]
    assert all(
        node.input[0] == "input_f16"
        for node in converted_model.graph.node
        if node.op_type == "MatMul"
    )
    onnx.checker.check_model(converted_model)


def test_topologically_sort_graph_nodes_accounts_for_subgraph_captures():
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])
    cond_tensor = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])
    then_output = helper.make_tensor_value_info("then_output", TensorProto.FLOAT, [1])
    else_output = helper.make_tensor_value_info("else_output", TensorProto.FLOAT, [1])

    then_graph = helper.make_graph(
        [helper.make_node("Identity", ["captured"], ["then_output"], name="then_use_captured")],
        "then_branch",
        [],
        [then_output],
    )
    else_graph = helper.make_graph(
        [helper.make_node("Identity", ["captured"], ["else_output"], name="else_use_captured")],
        "else_branch",
        [],
        [else_output],
    )
    if_node = helper.make_node(
        "If",
        ["cond"],
        ["output"],
        name="if_uses_captured",
        then_branch=then_graph,
        else_branch=else_graph,
    )
    producer = helper.make_node("Identity", ["input"], ["captured"], name="producer")
    model = helper.make_model(
        helper.make_graph(
            [if_node, producer],
            "outer_scope_capture",
            [input_tensor, cond_tensor],
            [output_tensor],
        )
    )

    utils.topologically_sort_graph_nodes(model.graph)

    assert [node.name for node in model.graph.node] == ["producer", "if_uses_captured"]
    onnx.checker.check_model(model)


def _sylvester_hadamard(n: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return h * (n**-0.5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rotate_fp32", [False, True])
@pytest.mark.parametrize(
    ("shape", "block_size"),
    [
        ((16,), None),
        ((3, 64), None),
        ((2, 4, 48), None),
        ((1, 2, 3, 96), 16),
    ],
)
def test_normalized_hadamard_transform_export_matches_sylvester(
    dtype, rotate_fp32, shape, block_size
):
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=dtype)
    dim = shape[-1]
    resolved_bs = block_size or (dim if (dim & (dim - 1)) == 0 else (dim & -dim))
    h = _sylvester_hadamard(resolved_bs)
    expected = (x.float().reshape(-1, dim // resolved_bs, resolved_bs) @ h).reshape(shape).to(dtype)

    with export_torch_mode():
        actual = normalized_hadamard_transform(x, rotate_fp32=rotate_fp32, block_size=block_size)

    assert actual.dtype == dtype
    assert actual.shape == shape
    atol = 1e-5 if dtype == torch.float32 else (1e-2 if dtype == torch.bfloat16 else 2e-3)
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def test_normalized_hadamard_transform_onnx_runtime_preserves_input_flow_and_dynamic_axes():
    class _RotateModule(torch.nn.Module):
        def forward(self, x):
            return normalized_hadamard_transform(x, rotate_fp32=True, block_size=16)

    model = _RotateModule().eval()
    sample_input = torch.randn(2, 48)
    exported = _export_to_onnx(
        model,
        sample_input,
        input_names=["x"],
        output_names=["y"],
        dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
        do_constant_folding=True,
        opset_version=20,
    )
    onnx.checker.check_model(exported)

    sess = ort.InferenceSession(exported.SerializeToString(), providers=["CPUExecutionProvider"])
    for test_x in (torch.randn(1, 48), torch.randn(5, 48)):
        (ort_out,) = sess.run(None, {"x": test_x.numpy()})
        with export_torch_mode():
            ref = model(test_x)
        torch.testing.assert_close(torch.from_numpy(ort_out), ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("do_constant_folding", [True, False])
@pytest.mark.parametrize("rotate_mode", ["rotate", "rotate_back"])
def test_nvfp4_rotate_torchscript_export_end_to_end(monkeypatch, do_constant_folding, rotate_mode):
    def cpu_dynamic_block_quantize(inputs, *args):
        return inputs

    monkeypatch.setattr(tensor_quant, "dynamic_block_quantize_op", cpu_dynamic_block_quantize)

    torch.manual_seed(42)
    model = torch.nn.Sequential(
        torch.nn.Linear(48, 32, bias=False),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 16, bias=True),
    ).eval()
    sample_input = torch.randn(2, 48)

    cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    for entry in cfg["quant_cfg"]:
        if entry["quantizer_name"] in {"*input_quantizer", "*weight_quantizer"}:
            entry["cfg"]["rotate"] = {
                "enable": True,
                "mode": rotate_mode,
                "rotate_fp32": True,
                "block_size": 16,
            }

    with export_torch_mode():
        model = mtq.quantize(model, cfg, forward_loop=lambda m: m(sample_input))

    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.input_quantizer._onnx_quantizer_type = "dynamic"
            module.weight_quantizer._onnx_quantizer_type = "static"

    exported_model = _export_to_onnx(
        model,
        sample_input,
        input_names=["input"],
        output_names=["output"],
        do_constant_folding=do_constant_folding,
        export_params=True,
        opset_version=20,
    )
    assert any(node.op_type == "TRT_FP4QDQ" for node in exported_model.graph.node)
    assert any(node.op_type == "TRT_FP4DynamicQuantize" for node in exported_model.graph.node)

    # Confirm runtime input reaches the first TRT_FP4DynamicQuantize (not constant-baked).
    dq_inputs = {
        node.input[0]
        for node in exported_model.graph.node
        if node.op_type == "TRT_FP4DynamicQuantize"
    }
    producers = {out: n for n in exported_model.graph.node for out in n.output}
    visited = set()
    stack = list(dq_inputs)
    reaches_graph_input = False
    while stack:
        cur = stack.pop()
        if cur == "input":
            reaches_graph_input = True
            break
        if cur in visited or cur not in producers:
            continue
        visited.add(cur)
        stack.extend(producers[cur].input)
    assert reaches_graph_input

    converted_model = NVFP4QuantExporter.process_model(exported_model)
    assert not any(node.op_type == "TRT_FP4QDQ" for node in converted_model.graph.node)
    onnx.checker.check_model(converted_model)


@pytest.mark.parametrize("weight_dtype", [np.float32, np.float16, "bfloat16"])
def test_nvfp4_exporter_resolves_constant_node_weights(weight_dtype):
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((16, 32)).astype(np.float32)
    if weight_dtype == "bfloat16":
        w_t = torch.from_numpy(raw).bfloat16()
        const_proto = onnx.helper.make_tensor(
            "const_weight",
            TensorProto.BFLOAT16,
            [16, 32],
            w_t.view(torch.uint16).numpy().tobytes(),
            raw=True,
        )
        expected_w = w_t.float().numpy()
        input_proto_dtype = TensorProto.BFLOAT16
    else:
        arr = raw.astype(weight_dtype)
        const_proto = numpy_helper.from_array(arr, "const_weight")
        expected_w = arr.astype(np.float32)
        input_proto_dtype = TensorProto.FLOAT16 if weight_dtype == np.float16 else TensorProto.FLOAT

    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Constant", [], ["const_weight"], value=const_proto),
                helper.make_node("TRT_FP4QDQ", ["const_weight"], ["w_dq"], block_size=16),
                helper.make_node("MatMul", ["input", "w_dq"], ["output"]),
            ],
            "const_weight_nvfp4",
            [helper.make_tensor_value_info("input", input_proto_dtype, [2, 16])],
            [helper.make_tensor_value_info("output", input_proto_dtype, [2, 32])],
            value_info=[helper.make_tensor_value_info("w_dq", input_proto_dtype, [16, 32])],
        ),
        opset_imports=[helper.make_opsetid("", 23)],
    )

    converted = NVFP4QuantExporter.process_model(model)
    assert not any(node.op_type == "TRT_FP4QDQ" for node in converted.graph.node)
    assert not any(node.op_type == "Constant" for node in converted.graph.node)
    eager_q, _, _ = NVFP4QTensor.quantize(torch.from_numpy(expected_w), 16)
    fp4_init = next(i for i in converted.graph.initializer if i.name == "const_weight_f4")
    np.testing.assert_array_equal(
        np.frombuffer(fp4_init.raw_data, dtype=np.uint8),
        eager_q._quantized_data.cpu().numpy().reshape(-1),
    )
    onnx.checker.check_model(converted)


def test_nvfp4_exporter_folds_constant_subgraph_and_promotes_large_constants(tmp_path):
    rng = np.random.default_rng(11)
    w0 = rng.standard_normal((16, 32)).astype(np.float32)
    w1 = rng.standard_normal((16, 32)).astype(np.float32)
    rot_h = _sylvester_hadamard(32).numpy()  # 32x32x4 = 4 KB (< 64 KB)
    large_const_arr = rng.standard_normal((32, 1024)).astype(np.float32)  # 128 KB (>= 64 KB)
    small_const_arr = rng.standard_normal((4, 32)).astype(np.float32)  # 512 B (< 64 KB)

    # Layer 0 uses MatMul(w0, shared_h) -> TRT_FP4QDQ -> MatMul
    # Layer 1 uses MatMul(w1, shared_h) -> TRT_FP4QDQ -> MatMul (plus extra large/small Constant)
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Constant",
                    [],
                    ["shared_h"],
                    value=numpy_helper.from_array(rot_h, "shared_h"),
                ),
                helper.make_node("MatMul", ["w0", "shared_h"], ["w0_rot"]),
                helper.make_node("TRT_FP4QDQ", ["w0_rot"], ["w0_dq"], block_size=16),
                helper.make_node("MatMul", ["input", "w0_dq"], ["h0"]),
                helper.make_node("Cast", ["h0"], ["h0_f32"], to=TensorProto.FLOAT),
                helper.make_node("MatMul", ["w1", "shared_h"], ["w1_rot"]),
                helper.make_node("TRT_FP4QDQ", ["w1_rot"], ["w1_dq"], block_size=16),
                helper.make_node("MatMul", ["input", "w1_dq"], ["h1"]),
                helper.make_node("Cast", ["h1"], ["h1_f32"], to=TensorProto.FLOAT),
                helper.make_node(
                    "Constant",
                    [],
                    ["large_const"],
                    value=numpy_helper.from_array(large_const_arr, "large_const"),
                ),
                helper.make_node(
                    "Constant",
                    [],
                    ["small_const"],
                    value=numpy_helper.from_array(small_const_arr, "small_const"),
                ),
                helper.make_node("MatMul", ["h0_f32", "large_const"], ["h2"]),
                helper.make_node("Add", ["h1_f32", "small_const"], ["h3"]),
            ],
            "subgraph_and_large_const",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 16])],
            [
                helper.make_tensor_value_info("h2", TensorProto.FLOAT, [4, 1024]),
                helper.make_tensor_value_info("h3", TensorProto.FLOAT, [4, 32]),
            ],
            [
                numpy_helper.from_array(w0, "w0"),
                numpy_helper.from_array(w1, "w1"),
            ],
            value_info=[
                helper.make_tensor_value_info("w0_dq", TensorProto.FLOAT, [16, 32]),
                helper.make_tensor_value_info("w1_dq", TensorProto.FLOAT, [16, 32]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 23)],
    )

    converted = NVFP4QuantExporter.process_model(model)
    init_names = {init.name for init in converted.graph.initializer}
    # Large inline constant (>= 64 KB) is promoted to initializer; small constant stays inline.
    assert "large_const" in init_names
    assert "small_const" not in init_names
    # Dead upstream raw weights and shared_h are pruned cleanly.
    assert "w0" not in init_names
    assert "w1" not in init_names
    assert not any(
        node.op_type == "Constant" and node.output == ["large_const"]
        for node in converted.graph.node
    )
    assert any(
        node.op_type == "Constant" and node.output == ["small_const"]
        for node in converted.graph.node
    )

    # Verify external data serialization succeeds cleanly with convert_attribute=False.
    out_path = tmp_path / "externalized.onnx"
    onnx.save_model(
        converted,
        str(out_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="externalized.onnx_data",
        size_threshold=1024,
        convert_attribute=False,
    )
    reloaded = onnx.load(str(out_path), load_external_data=False)
    large_init = next(init for init in reloaded.graph.initializer if init.name == "large_const")
    assert large_init.data_location == TensorProto.EXTERNAL
    onnx.checker.check_model(str(out_path), full_check=True)


def test_torchscript_fp16_export_preserves_fp32_hadamard_butterfly(tmp_path, monkeypatch):
    monkeypatch.setattr(tensor_quant, "dynamic_block_quantize_op", lambda inputs, *args: inputs)

    set_seed(0)
    model = torch.nn.Linear(32, 16, bias=True).eval()
    calib_input = torch.randn(2, 32)
    cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    for entry in cfg["quant_cfg"]:
        if entry["quantizer_name"] in {"*input_quantizer", "*weight_quantizer"}:
            entry["cfg"]["rotate"] = {"enable": True, "rotate_fp32": True, "block_size": 16}

    model = mtq.quantize(model, cfg, forward_loop=lambda m: m(calib_input))
    onnx_bytes, _ = get_onnx_bytes_and_metadata(
        model,
        (calib_input,),
        dynamo_export=False,
        onnx_opset=20,
        weights_dtype="fp16",
    )

    package = OnnxBytes.from_bytes(onnx_bytes)
    package.write_to_disk(str(tmp_path))
    exported = onnx.load(tmp_path / f"{package.model_name}.onnx", load_external_data=True)
    dq_node = next(n for n in exported.graph.node if n.op_type == "TRT_FP4DynamicQuantize")

    # TorchScript emits Slice pairs (or Split) feeding Add/Sub -> Concat; all stages must stay FP32.
    branch_nodes = [n for n in exported.graph.node if n.op_type in {"Split", "Slice"}]
    assert branch_nodes
    branch_outputs = {out for n in branch_nodes for out in n.output}
    branch_consumers = [
        n for n in exported.graph.node if any(inp in branch_outputs for inp in n.input)
    ]
    assert {n.op_type for n in branch_consumers} == {"Add", "Sub"}
    value_types = {
        vi.name: vi.type.tensor_type.elem_type
        for vi in (*exported.graph.value_info, *exported.graph.input, *exported.graph.output)
    }
    for out_name in branch_outputs:
        if out_name in value_types:
            assert value_types[out_name] == TensorProto.FLOAT

    # Extract the activation butterfly subgraph feeding TRT_FP4DynamicQuantize and run ORT on a
    # block of 8000s (intermediate sum 128000 overflows FP16, but FP32 normalizes to finite 32000).
    producers = {out: n for n in exported.graph.node for out in n.output if out}
    needed_outputs: set[str] = set()
    stack = [dq_node.input[0]]
    while stack:
        cur = stack.pop()
        if cur in needed_outputs or cur not in producers:
            continue
        needed_outputs.add(cur)
        stack.extend(inp for inp in producers[cur].input if inp)

    prefix_nodes = [
        copy.deepcopy(n)
        for n in exported.graph.node
        if any(out in needed_outputs for out in n.output)
    ]
    used_init_names = {inp for n in prefix_nodes for inp in n.input}
    prefix_inits = [
        copy.deepcopy(init) for init in exported.graph.initializer if init.name in used_init_names
    ]
    prefix_model = helper.make_model(
        helper.make_graph(
            prefix_nodes,
            "butterfly_prefix",
            [copy.deepcopy(exported.graph.input[0])],
            [
                helper.make_tensor_value_info(
                    dq_node.input[0],
                    value_types.get(dq_node.input[0], TensorProto.FLOAT16),
                    [2, 32],
                )
            ],
            prefix_inits,
        ),
        opset_imports=[
            copy.deepcopy(op) for op in exported.opset_import if op.domain in {"", "ai.onnx"}
        ],
    )
    prefix_model.ir_version = exported.ir_version
    sess = ort.InferenceSession(
        prefix_model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    x_high = np.full((2, 32), 8000.0, dtype=np.float16)
    (rot_out,) = sess.run(None, {exported.graph.input[0].name: x_high})
    assert np.isfinite(rot_out).all()
    expected = np.zeros((2, 32), dtype=np.float32)
    expected[:, 0] = 32000.0
    expected[:, 16] = 32000.0
    np.testing.assert_allclose(rot_out.astype(np.float32), expected, rtol=0, atol=0)


def test_nvfp4_exporter_split_num_outputs_and_edge_cases():
    rng = np.random.default_rng(19)
    # 1. Split with num_outputs=3 on [2, 46] -> ONNX chunk sizes [16, 16, 14]; middle chunk is 16.
    packed_src = rng.standard_normal((2, 46)).astype(np.float32)
    split_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Split", ["src"], ["c0", "c1", "c2"], axis=-1, num_outputs=3),
                helper.make_node("TRT_FP4QDQ", ["c1"], ["w_dq"], block_size=16),
                helper.make_node("Transpose", ["w_dq"], ["w_t"], perm=[1, 0]),
                helper.make_node("Identity", ["w_t"], ["w_t_id"]),
                helper.make_node("Gemm", ["input", "w_t_id", "bias"], ["output"]),
            ],
            "split_num_outputs_and_gemm_bias",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 16])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT16, [4, 2])],
            [
                numpy_helper.from_array(packed_src, "src"),
                numpy_helper.from_array(np.zeros((2,), dtype=np.float32), "bias"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 23)],
    )
    converted_split = NVFP4QuantExporter.process_model(split_model)
    gemm_node = next(n for n in converted_split.graph.node if n.op_type == "Gemm")
    assert all(inp.endswith("_f16") for inp in gemm_node.input)
    onnx.checker.check_model(converted_split, full_check=True)

    # 2. Overridable graph input with initializer default must NOT be folded through Identity.
    overridable_w = numpy_helper.from_array(rng.standard_normal((4, 16)).astype(np.float32), "W")
    overridable_graph = helper.make_graph(
        [
            helper.make_node("Identity", ["W"], ["W_id"]),
            helper.make_node("TRT_FP4QDQ", ["W_id"], ["W_dq"], block_size=16),
        ],
        "overridable_input",
        [helper.make_tensor_value_info("W", TensorProto.FLOAT, [4, 16])],
        [helper.make_tensor_value_info("W_dq", TensorProto.FLOAT, [4, 16])],
        [overridable_w],
    )
    assert not _materialize_weight_initializer(overridable_graph, "W_id")

    # 3. Constant feeding both graph.output and TRT_FP4QDQ, tested via compute_scales directly
    # without pre_process, and another Constant feeding both TRT_FP4QDQ and unquantized MatMul.
    w_pinned = rng.standard_normal((16, 16)).astype(np.float32)
    w_shared = rng.standard_normal((16, 16)).astype(np.float32)
    shared_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Constant",
                    [],
                    ["W_pinned"],
                    value=numpy_helper.from_array(w_pinned, "W_pinned"),
                ),
                helper.make_node("TRT_FP4QDQ", ["W_pinned"], ["W_pinned_dq"], block_size=16),
                helper.make_node("MatMul", ["input", "W_pinned_dq"], ["y_pinned"]),
                helper.make_node(
                    "Constant",
                    [],
                    ["W_shared"],
                    value=numpy_helper.from_array(w_shared, "W_shared"),
                ),
                helper.make_node("TRT_FP4QDQ", ["W_shared"], ["W_shared_dq"], block_size=16),
                helper.make_node("MatMul", ["input", "W_shared_dq"], ["y_quant"]),
                helper.make_node("MatMul", ["input", "W_shared"], ["y_unquant"]),
            ],
            "pinned_and_shared_constants",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 16])],
            [
                helper.make_tensor_value_info("W_pinned", TensorProto.FLOAT, [16, 16]),
                helper.make_tensor_value_info("y_pinned", TensorProto.FLOAT16, [2, 16]),
                helper.make_tensor_value_info("y_quant", TensorProto.FLOAT16, [2, 16]),
                helper.make_tensor_value_info("y_unquant", TensorProto.FLOAT, [2, 16]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 23)],
    )
    # Run compute_scales -> compress_weights -> post_process directly without pre_process.
    shared_model = NVFP4QuantExporter.compute_scales(shared_model)
    shared_model = NVFP4QuantExporter.compress_weights(shared_model)
    shared_model = NVFP4QuantExporter.post_process(shared_model)
    final_inits = {init.name for init in shared_model.graph.initializer}
    assert "W_pinned" not in final_inits
    assert "W_shared" in final_inits
    onnx.checker.check_model(shared_model, full_check=True)

    # 4. Pathological Expand exceeding CPU folding memory budget returns False cleanly.
    bomb_graph = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["scalar"],
                value=numpy_helper.from_array(np.array([1.0], dtype=np.float32), "scalar"),
            ),
            helper.make_node(
                "Constant",
                [],
                ["huge_shape"],
                value=numpy_helper.from_array(
                    np.array([65536, 65536], dtype=np.int64), "huge_shape"
                ),
            ),
            helper.make_node("Expand", ["scalar", "huge_shape"], ["huge_weight"]),
            helper.make_node("TRT_FP4QDQ", ["huge_weight"], ["huge_dq"], block_size=16),
        ],
        "expand_bomb",
        [],
        [helper.make_tensor_value_info("huge_dq", TensorProto.FLOAT, [65536, 65536])],
    )
    assert not _materialize_weight_initializer(bomb_graph, "huge_weight")
    assert len(bomb_graph.initializer) == 0

    # 5. Pre-allocation budget check rejects oversized broadcast Add without invoking Tensor.__add__.
    def _forbid_add(*_args, **_kwargs):
        raise AssertionError("Oversized broadcast Add should be rejected before tensor allocation")

    bcast_graph = helper.make_graph(
        [
            helper.make_node("Add", ["col_vec", "row_vec"], ["bcast_out"]),
            helper.make_node("TRT_FP4QDQ", ["bcast_out"], ["bcast_dq"], block_size=16),
        ],
        "bcast_add_budget",
        [],
        [helper.make_tensor_value_info("bcast_dq", TensorProto.FLOAT, [64, 64])],
        [
            numpy_helper.from_array(np.ones((64, 1), dtype=np.float32), "col_vec"),  # 256 B
            numpy_helper.from_array(np.ones((1, 64), dtype=np.float32), "row_vec"),  # 256 B
        ],
    )
    orig_add = torch.Tensor.__add__
    try:
        torch.Tensor.__add__ = _forbid_add  # type: ignore[method-assign]
        # Inputs are 256 B each (<= 1024 B), but broadcast Add output is 64*64*4 = 16384 B (> 1024 B).
        assert not _materialize_weight_initializer(
            bcast_graph, "bcast_out", max_tensor_bytes=1024, max_total_bytes=4096
        )
    finally:
        torch.Tensor.__add__ = orig_add  # type: ignore[method-assign]

    # 6. Split view detachment prevents retained chunks from keeping oversized parent storage alive.
    big_src = np.ones((4, 64), dtype=np.float32)  # 1024 B
    split_budget_graph = helper.make_graph(
        [
            helper.make_node(
                "Split", ["big_src"], ["s0", "s1", "s2", "s3"], axis=-1, num_outputs=4
            ),
            helper.make_node("Add", ["s0", "small_add"], ["s_sum"]),
            helper.make_node("TRT_FP4QDQ", ["s_sum"], ["s_dq"], block_size=16),
        ],
        "split_view_budget",
        [],
        [helper.make_tensor_value_info("s_dq", TensorProto.FLOAT, [4, 16])],
        [
            numpy_helper.from_array(big_src, "big_src"),  # 1024 B, freed after Split
            numpy_helper.from_array(np.ones((4, 16), dtype=np.float32), "small_add"),  # 256 B
        ],
    )
    add_chunk_storage_bytes: list[int] = []
    parent_alive_at_add: list[bool] = []
    parent_and_view_refs: list[weakref.ref[torch.Tensor]] = []
    orig_eval = nvfp4_mod._evaluate_constant_node

    def _spy_eval(node, inputs, **kwargs):
        if node.op_type == "Split" and inputs[0] is not None:
            parent_and_view_refs.append(weakref.ref(inputs[0]))
            res = orig_eval(node, inputs, **kwargs)
            parent_and_view_refs.extend(weakref.ref(t) for t in res)
            return res
        if node.op_type == "Add" and inputs[0] is not None:
            parent_alive_at_add.append(any(ref() is not None for ref in parent_and_view_refs))
            add_chunk_storage_bytes.append(inputs[0].untyped_storage().nbytes())
        return orig_eval(node, inputs, **kwargs)

    try:
        nvfp4_mod._evaluate_constant_node = _spy_eval
        assert _materialize_weight_initializer(
            split_budget_graph, "s_sum", max_tensor_bytes=1024, max_total_bytes=1400
        )
    finally:
        nvfp4_mod._evaluate_constant_node = orig_eval
    assert parent_alive_at_add == [False]
    assert add_chunk_storage_bytes == [256]

    # 7. Two TRT_FP4QDQ markers consuming the same unpinned Constant pack with distinct identities,
    # pre-existing derived names are avoided, and custom-domain Constant/Add nodes are untouched.
    w_dual = rng.standard_normal((16, 16)).astype(np.float32)
    large_custom = rng.standard_normal((128, 256)).astype(np.float32)  # 128 KB custom Constant
    dual_marker_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Constant",
                    [],
                    ["W_dual"],
                    value=numpy_helper.from_array(w_dual, "W_dual"),
                ),
                helper.make_node("TRT_FP4QDQ", ["W_dual"], ["W_dual_dq0"], block_size=16),
                helper.make_node("TRT_FP4QDQ", ["W_dual"], ["W_dual_dq1"], block_size=16),
                helper.make_node("MatMul", ["input", "W_dual_dq0"], ["y0"]),
                helper.make_node("MatMul", ["input", "W_dual_dq1"], ["y1"]),
                helper.make_node(
                    "Constant",
                    [],
                    ["W_dual_fp4_init_f32_scale"],
                    value=numpy_helper.from_array(
                        np.array([1.0], dtype=np.float32), "W_dual_fp4_init_f32_scale"
                    ),
                ),
                helper.make_node(
                    "Constant",
                    [],
                    ["custom_large"],
                    domain="com.custom",
                    value=numpy_helper.from_array(large_custom, "custom_large"),
                ),
            ],
            "dual_markers_and_custom_domain",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 16])],
            [
                helper.make_tensor_value_info("y0", TensorProto.FLOAT16, [2, 16]),
                helper.make_tensor_value_info("y1", TensorProto.FLOAT16, [2, 16]),
                helper.make_tensor_value_info("custom_large", TensorProto.FLOAT, [128, 256]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 23), helper.make_opsetid("com.custom", 1)],
    )
    converted_dual = NVFP4QuantExporter.process_model(dual_marker_model)
    dual_init_names = {init.name for init in converted_dual.graph.initializer}
    assert "custom_large" not in dual_init_names
    assert (
        len([init for init in converted_dual.graph.initializer if init.name.endswith("_f4")]) == 2
    )
    onnx.checker.check_model(converted_dual)

    custom_add_graph = helper.make_graph(
        [
            helper.make_node("Add", ["a", "b"], ["custom_w"], domain="com.custom"),
            helper.make_node("TRT_FP4QDQ", ["custom_w"], ["custom_dq"], block_size=16),
        ],
        "custom_domain_add",
        [],
        [helper.make_tensor_value_info("custom_dq", TensorProto.FLOAT, [4, 16])],
        [
            numpy_helper.from_array(np.ones((4, 16), dtype=np.float32), "a"),
            numpy_helper.from_array(np.ones((4, 16), dtype=np.float32), "b"),
        ],
    )
    assert not _materialize_weight_initializer(custom_add_graph, "custom_w")

    # 8. Direct overridable graph.input on TRT_FP4QDQ is rejected, negative-step Slice clamps
    # start to [0, dim-1], batched MatMul copy budget is enforced, FP16 graph.output on TRT_FP4QDQ
    # emits an output Cast, and change_casts_to_fp16 skips casts captured by nested subgraphs.
    direct_overridable = helper.make_model(
        helper.make_graph(
            [helper.make_node("TRT_FP4QDQ", ["W_override"], ["W_out"], block_size=16)],
            "direct_overridable",
            [helper.make_tensor_value_info("W_override", TensorProto.FLOAT, [2, 16])],
            [helper.make_tensor_value_info("W_out", TensorProto.FLOAT, [2, 16])],
            [numpy_helper.from_array(np.ones((2, 16), dtype=np.float32), "W_override")],
        ),
        opset_imports=[helper.make_opsetid("", 23)],
    )
    with pytest.raises(ValueError, match="overridable graph input"):
        NVFP4QuantExporter.process_model(direct_overridable)

    neg_slice_src = np.vstack(
        [np.ones((1, 16), dtype=np.float32), np.full((1, 16), 2.0, dtype=np.float32)]
    )
    neg_slice_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Slice",
                    ["slice_src", "starts", "ends", "axes", "steps"],
                    ["row0"],
                ),
                helper.make_node("Concat", ["row0", "extra_row"], ["w_cat"], axis=0),
                helper.make_node("TRT_FP4QDQ", ["w_cat"], ["w_fp16_out"], block_size=16),
            ],
            "neg_slice_and_fp16_graph_output",
            [],
            [helper.make_tensor_value_info("w_fp16_out", TensorProto.FLOAT16, [2, 16])],
            [
                numpy_helper.from_array(neg_slice_src, "slice_src"),
                numpy_helper.from_array(np.array([-3], dtype=np.int64), "starts"),
                numpy_helper.from_array(np.array([-3], dtype=np.int64), "ends"),
                numpy_helper.from_array(np.array([0], dtype=np.int64), "axes"),
                numpy_helper.from_array(np.array([-1], dtype=np.int64), "steps"),
                numpy_helper.from_array(np.ones((1, 16), dtype=np.float32), "extra_row"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 23)],
    )
    converted_neg_slice = NVFP4QuantExporter.process_model(neg_slice_model)
    onnx.checker.check_model(converted_neg_slice, full_check=True)

    batched_mm_graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["mm_a", "mm_b"], ["mm_out"]),
            helper.make_node("TRT_FP4QDQ", ["mm_out"], ["mm_dq"], block_size=16),
        ],
        "batched_mm_budget",
        [],
        [helper.make_tensor_value_info("mm_dq", TensorProto.FLOAT, [16, 16, 1, 1])],
        [
            numpy_helper.from_array(np.ones((16, 1, 1, 64), dtype=np.float32), "mm_a"),  # 4 KB
            numpy_helper.from_array(np.ones((1, 16, 64, 1), dtype=np.float32), "mm_b"),  # 4 KB
        ],
    )
    # Output is only 16*16*4 = 1 KB, while expanded 4D copies are 2 * 16*16*64*4 = 128 KB (> 32 KB).
    assert not _materialize_weight_initializer(
        batched_mm_graph, "mm_out", max_tensor_bytes=32768, max_total_bytes=32768
    )

    then_branch = helper.make_graph(
        [helper.make_node("Add", ["cast_out", "branch_fp32"], ["then_out"], name="branch_add")],
        "then_branch",
        [],
        [helper.make_tensor_value_info("then_out", TensorProto.FLOAT, [2])],
        [numpy_helper.from_array(np.ones((2,), dtype=np.float32), "branch_fp32")],
    )
    else_branch = helper.make_graph(
        [helper.make_node("Identity", ["else_fp32"], ["else_out"])],
        "else_branch",
        [],
        [helper.make_tensor_value_info("else_out", TensorProto.FLOAT, [2])],
        [numpy_helper.from_array(np.ones((2,), dtype=np.float32), "else_fp32")],
    )
    if_cast_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Cast", ["x_f16"], ["cast_out"], name="c0", to=TensorProto.FLOAT),
                helper.make_node("Add", ["cast_out", "cast_out"], ["top_sum"], name="top_add"),
                helper.make_node(
                    "If",
                    ["cond"],
                    ["if_out"],
                    name="if0",
                    then_branch=then_branch,
                    else_branch=else_branch,
                ),
            ],
            "if_capture_cast",
            [
                helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [2]),
                helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            ],
            [
                helper.make_tensor_value_info("top_sum", TensorProto.FLOAT, [2]),
                helper.make_tensor_value_info("if_out", TensorProto.FLOAT, [2]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )
    utils.change_casts_to_fp16(if_cast_model, ["Add"], skip_node_names={"branch_add"})
    cast_node = next(n for n in if_cast_model.graph.node if n.name == "c0")
    assert utils.get_cast_to_type(cast_node) == TensorProto.FLOAT

    # 9. FP16 MatMul converted-output peak budget, nested-subgraph FP4 name reservation,
    # unique Cast output allocation on colliding names, and change_casts_to_fp16 sibling/output guards.
    fp16_mm_node = helper.make_node("MatMul", ["a_f16", "b_f16"], ["mm_f16_out"])
    with pytest.raises(ValueError, match="MatMul temporary allocation exceeds memory budget"):
        nvfp4_mod._evaluate_constant_node(
            fp16_mm_node,
            [
                torch.ones((1, 32, 1), dtype=torch.float16),
                torch.ones((1, 1, 32), dtype=torch.float16),
            ],
            remaining_budget_bytes=4608,
        )

    # Contiguous equal-batch FP16 [2, 3, 1, 16] x [2, 3, 16, 1] needs 792 B (fits 900 B), whereas
    # batch-transposed left operand requires an extra 384 B flattening copy (1176 B > 900 B).
    contig_res = nvfp4_mod._evaluate_constant_node(
        fp16_mm_node,
        [
            torch.ones((2, 3, 1, 16), dtype=torch.float16),
            torch.ones((2, 3, 16, 1), dtype=torch.float16),
        ],
        remaining_budget_bytes=900,
    )
    assert contig_res[0].shape == (2, 3, 1, 1)
    with pytest.raises(ValueError, match="MatMul temporary allocation exceeds memory budget"):
        nvfp4_mod._evaluate_constant_node(
            fp16_mm_node,
            [
                torch.ones((3, 2, 1, 16), dtype=torch.float16).permute(1, 0, 2, 3),
                torch.ones((2, 3, 16, 1), dtype=torch.float16),
            ],
            remaining_budget_bytes=900,
        )

    # Non-GEMM-strided FLOAT slices (stride (512, 32, 2)) pass batch-stride checks and hit matrix-stride copy checks.
    strided_f32_a = torch.ones((2, 16, 16, 2), dtype=torch.float32)[..., 0]
    strided_f32_b = torch.ones((2, 16, 16, 2), dtype=torch.float32)[..., 0]
    with pytest.raises(ValueError, match="MatMul temporary allocation exceeds memory budget"):
        nvfp4_mod._evaluate_constant_node(
            fp16_mm_node,
            [strided_f32_a, strided_f32_b],
            remaining_budget_bytes=2500,
        )

    nested_then = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["W_f4"],
                value=numpy_helper.from_array(np.ones((2,), dtype=np.float32), "W_f4"),
            )
        ],
        "nested_then",
        [],
        [helper.make_tensor_value_info("W_f4", TensorProto.FLOAT, [2])],
    )
    nested_else = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["else_val"],
                value=numpy_helper.from_array(np.zeros((2,), dtype=np.float32), "else_val"),
            )
        ],
        "nested_else",
        [],
        [helper.make_tensor_value_info("else_val", TensorProto.FLOAT, [2])],
    )
    collision_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Constant",
                    [],
                    ["input_f16"],
                    value=numpy_helper.from_array(np.ones((1,), dtype=np.float16), "input_f16"),
                ),
                helper.make_node(
                    "Constant",
                    [],
                    ["bias_f16"],
                    value=numpy_helper.from_array(np.ones((1,), dtype=np.float16), "bias_f16"),
                ),
                helper.make_node("TRT_FP4QDQ", ["W"], ["W_dq"], block_size=16),
                helper.make_node("Transpose", ["W_dq"], ["W_t"], perm=[1, 0]),
                helper.make_node("Gemm", ["input", "W_t", "bias"], ["gemm_out"]),
                helper.make_node(
                    "If",
                    ["cond"],
                    ["branch_out"],
                    then_branch=nested_then,
                    else_branch=nested_else,
                ),
            ],
            "nested_collision_and_bias_cast",
            [
                helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 16]),
                helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            ],
            [
                helper.make_tensor_value_info("gemm_out", TensorProto.FLOAT16, [2, 4]),
                helper.make_tensor_value_info("branch_out", TensorProto.FLOAT, [2]),
                helper.make_tensor_value_info("input_f16", TensorProto.FLOAT16, [1]),
                helper.make_tensor_value_info("bias_f16", TensorProto.FLOAT16, [1]),
            ],
            [
                numpy_helper.from_array(rng.standard_normal((4, 16)).astype(np.float32), "W"),
                numpy_helper.from_array(np.zeros((4,), dtype=np.float32), "bias"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 23)],
    )
    converted_collision = NVFP4QuantExporter.process_model(collision_model)
    collision_inits = {init.name for init in converted_collision.graph.initializer}
    assert "W_f4" not in collision_inits
    assert "W" not in collision_inits
    assert any(name.endswith("_f4") for name in collision_inits)
    collision_gemm = next(n for n in converted_collision.graph.node if n.op_type == "Gemm")
    assert collision_gemm.input[0] == "input_f16_1"
    assert collision_gemm.input[2] == "bias_f16_1"
    onnx.checker.check_model(converted_collision, full_check=True)

    sibling_if_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Cast", ["x_f16"], ["cast_out"], name="c_left", to=TensorProto.FLOAT
                ),
                helper.make_node(
                    "Cast", ["y_f16"], ["right_out"], name="c_right", to=TensorProto.FLOAT
                ),
                helper.make_node(
                    "Add", ["cast_out", "right_out"], ["sum_internal"], name="pair_add"
                ),
                helper.make_node(
                    "Cast", ["sum_internal"], ["sum_f16"], name="c_sum_f16", to=TensorProto.FLOAT16
                ),
                helper.make_node(
                    "If",
                    ["cond"],
                    ["if_out"],
                    name="if_pair",
                    then_branch=then_branch,
                    else_branch=else_branch,
                ),
            ],
            "sibling_add_cast_guard",
            [
                helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [2]),
                helper.make_tensor_value_info("y_f16", TensorProto.FLOAT16, [2]),
                helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            ],
            [
                helper.make_tensor_value_info("sum_f16", TensorProto.FLOAT16, [2]),
                helper.make_tensor_value_info("if_out", TensorProto.FLOAT, [2]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )
    onnx.checker.check_model(sibling_if_model, full_check=True)
    utils.change_casts_to_fp16(sibling_if_model, ["Add"], skip_node_names={"branch_add"})
    assert all(
        utils.get_cast_to_type(n) == TensorProto.FLOAT
        for n in sibling_if_model.graph.node
        if n.name in {"c_left", "c_right"}
    )
    onnx.checker.check_model(sibling_if_model, full_check=True)

    shadow_then = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["a_f32"],
                value=numpy_helper.from_array(np.ones((2,), dtype=np.float32), "a_f32"),
            )
        ],
        "shadow_then",
        [],
        [helper.make_tensor_value_info("a_f32", TensorProto.FLOAT, [2])],
        value_info=[helper.make_tensor_value_info("a_f32", TensorProto.FLOAT, [2])],
    )
    both_free_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "If",
                    ["cond"],
                    ["shadow_out"],
                    name="if_shadow",
                    then_branch=shadow_then,
                    else_branch=else_branch,
                ),
                helper.make_node("Cast", ["x_f16"], ["a_f32"], name="ca", to=TensorProto.FLOAT),
                helper.make_node("Cast", ["y_f16"], ["b_f32"], name="cb", to=TensorProto.FLOAT),
                helper.make_node("Add", ["a_f32", "b_f32"], ["sum_internal"], name="free_add"),
                helper.make_node(
                    "Cast", ["sum_internal"], ["sum_f16"], name="cout", to=TensorProto.FLOAT16
                ),
            ],
            "both_free_add_casts",
            [
                helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [2]),
                helper.make_tensor_value_info("y_f16", TensorProto.FLOAT16, [2]),
                helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            ],
            [
                helper.make_tensor_value_info("sum_f16", TensorProto.FLOAT16, [2]),
                helper.make_tensor_value_info("shadow_out", TensorProto.FLOAT, [2]),
            ],
            value_info=[
                helper.make_tensor_value_info("a_f32", TensorProto.FLOAT, [2]),
                helper.make_tensor_value_info("b_f32", TensorProto.FLOAT, [2]),
                helper.make_tensor_value_info("sum_internal", TensorProto.FLOAT, [2]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )
    onnx.checker.check_model(both_free_model, full_check=True)
    utils.change_casts_to_fp16(both_free_model, ["Add"])
    assert all(
        utils.get_cast_to_type(n) == TensorProto.FLOAT16
        for n in both_free_model.graph.node
        if n.name in {"ca", "cb"}
    )
    if_shadow_node = next(n for n in both_free_model.graph.node if n.name == "if_shadow")
    then_attr = next(a for a in if_shadow_node.attribute if a.name == "then_branch")
    shadow_vi = then_attr.g.value_info[0]
    assert shadow_vi.type.tensor_type.elem_type == TensorProto.FLOAT
    onnx.checker.check_model(both_free_model, full_check=True)

    sqrt_public_out_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Cast", ["x_f32"], ["mid_f16"], name="c_to_f16", to=TensorProto.FLOAT16
                ),
                helper.make_node(
                    "Cast", ["mid_f16"], ["mid_f32"], name="c_to_f32", to=TensorProto.FLOAT
                ),
                helper.make_node("Sqrt", ["mid_f32"], ["sqrt_pub_f32"], name="sqrt_pub"),
            ],
            "sqrt_public_fp32_output_guard",
            [helper.make_tensor_value_info("x_f32", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("sqrt_pub_f32", TensorProto.FLOAT, [2])],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )
    onnx.checker.check_model(sqrt_public_out_model, full_check=True)
    utils.change_casts_to_fp16(sqrt_public_out_model, ["Sqrt"])
    c_to_f32 = next(n for n in sqrt_public_out_model.graph.node if n.name == "c_to_f32")
    assert utils.get_cast_to_type(c_to_f32) == TensorProto.FLOAT
    onnx.checker.check_model(sqrt_public_out_model, full_check=True)

    public_cast_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Cast", ["x_f16"], ["pub_f32"], name="cpub", to=TensorProto.FLOAT),
                helper.make_node("Sqrt", ["pub_f32"], ["sqrt_out"], name="s0"),
            ],
            "public_cast_output_guard",
            [helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [2])],
            [
                helper.make_tensor_value_info("pub_f32", TensorProto.FLOAT, [2]),
                helper.make_tensor_value_info("sqrt_out", TensorProto.FLOAT, [2]),
            ],
            value_info=[helper.make_tensor_value_info("pub_f32", TensorProto.FLOAT, [2])],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )
    utils.change_casts_to_fp16(public_cast_model, ["Sqrt"])
    pub_cast = next(n for n in public_cast_model.graph.node if n.name == "cpub")
    assert utils.get_cast_to_type(pub_cast) == TensorProto.FLOAT
    assert public_cast_model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    onnx.checker.check_model(public_cast_model, full_check=True)

    untyped_sibling_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Sqrt", ["x_f16"], ["sqrt_f16"], name="s_f16"),
                helper.make_node(
                    "Cast", ["sqrt_f16"], ["left_f32"], name="c_sqrt_f32", to=TensorProto.FLOAT
                ),
                helper.make_node(
                    "Reshape", ["z_f32", "keep_shape"], ["right_f32"], name="reshape_f32"
                ),
                helper.make_node("Add", ["left_f32", "right_f32"], ["add_f32"], name="add_untyped"),
                helper.make_node(
                    "Cast", ["add_f32"], ["out_f16"], name="c_add_f16", to=TensorProto.FLOAT16
                ),
            ],
            "untyped_sibling_add_guard",
            [
                helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [2]),
                helper.make_tensor_value_info("z_f32", TensorProto.FLOAT, [2]),
            ],
            [helper.make_tensor_value_info("out_f16", TensorProto.FLOAT16, [2])],
            [numpy_helper.from_array(np.array([2], dtype=np.int64), "keep_shape")],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )
    onnx.checker.check_model(untyped_sibling_model, full_check=True)
    utils.change_casts_to_fp16(untyped_sibling_model, ["Add"])
    c_sqrt_f32 = next(n for n in untyped_sibling_model.graph.node if n.name == "c_sqrt_f32")
    assert utils.get_cast_to_type(c_sqrt_f32) == TensorProto.FLOAT
    onnx.checker.check_model(untyped_sibling_model, full_check=True)

    custom_const_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Identity", ["x_f16"], ["x_id_f16"]),
                helper.make_node(
                    "Cast", ["x_id_f16"], ["left_c_f32"], name="c_custom_left", to=TensorProto.FLOAT
                ),
                helper.make_node(
                    "Constant",
                    [],
                    ["custom_const_out"],
                    domain="com.custom",
                    value=numpy_helper.from_array(np.ones((2,), dtype=np.float16), "v_f16"),
                ),
                helper.make_node("Identity", ["custom_const_out"], ["right_custom_id"]),
                helper.make_node("Add", ["left_c_f32", "right_custom_id"], ["add_custom"]),
                helper.make_node(
                    "Cast", ["add_custom"], ["custom_out_f16"], to=TensorProto.FLOAT16
                ),
            ],
            "custom_domain_constant_guard",
            [helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [2])],
            [helper.make_tensor_value_info("custom_out_f16", TensorProto.FLOAT16, [2])],
        ),
        opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid("com.custom", 1)],
    )
    utils.change_casts_to_fp16(custom_const_model, ["Add"])
    c_custom_left = next(n for n in custom_const_model.graph.node if n.name == "c_custom_left")
    assert utils.get_cast_to_type(c_custom_left) == TensorProto.FLOAT

    dropout_mask_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Cast", ["x_f16"], ["d_in"], name="c_drop", to=TensorProto.FLOAT),
                helper.make_node("Dropout", ["d_in"], ["d_out", "d_mask"], name="drop0"),
                helper.make_node(
                    "Cast", ["d_out"], ["y_f16"], name="c_drop_out", to=TensorProto.FLOAT16
                ),
                helper.make_node(
                    "Cast", ["d_mask"], ["m_f16"], name="c_mask_out", to=TensorProto.FLOAT16
                ),
            ],
            "dropout_mask_guard",
            [helper.make_tensor_value_info("x_f16", TensorProto.FLOAT16, [2])],
            [
                helper.make_tensor_value_info("y_f16", TensorProto.FLOAT16, [2]),
                helper.make_tensor_value_info("m_f16", TensorProto.FLOAT16, [2]),
            ],
            value_info=[
                helper.make_tensor_value_info("d_out", TensorProto.FLOAT, [2]),
                helper.make_tensor_value_info("d_mask", TensorProto.BOOL, [2]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )
    onnx.checker.check_model(dropout_mask_model, full_check=True)
    utils.change_casts_to_fp16(dropout_mask_model, ["Dropout"])
    mask_vi = next(vi for vi in dropout_mask_model.graph.value_info if vi.name == "d_mask")
    assert mask_vi.type.tensor_type.elem_type == TensorProto.BOOL
    onnx.checker.check_model(dropout_mask_model, full_check=True)

    # Large Constant promotion skips hoisting when an earlier nested scope defines the same name.
    shadow_large_then = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["shared_large_name"],
                value=numpy_helper.from_array(np.ones((2,), dtype=np.float32), "shared_large_name"),
            )
        ],
        "shadow_large_then",
        [],
        [helper.make_tensor_value_info("shared_large_name", TensorProto.FLOAT, [2])],
    )
    large_shadow_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "If",
                    ["cond"],
                    ["if_res"],
                    then_branch=shadow_large_then,
                    else_branch=else_branch,
                ),
                helper.make_node(
                    "Constant",
                    [],
                    ["shared_large_name"],
                    value=numpy_helper.from_array(
                        np.ones((128, 256), dtype=np.float32), "shared_large_name"
                    ),
                ),
                helper.make_node("Identity", ["shared_large_name"], ["large_public_out"]),
            ],
            "large_constant_nested_shadow",
            [helper.make_tensor_value_info("cond", TensorProto.BOOL, [])],
            [
                helper.make_tensor_value_info("if_res", TensorProto.FLOAT, [2]),
                helper.make_tensor_value_info("large_public_out", TensorProto.FLOAT, [128, 256]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )
    assert nvfp4_mod._promote_large_constants_to_initializers(large_shadow_model.graph) == 0
    onnx.checker.check_model(large_shadow_model, full_check=True)
