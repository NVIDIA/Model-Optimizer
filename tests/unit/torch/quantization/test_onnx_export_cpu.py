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

import numpy as np
import onnxruntime as ort
import pytest
import torch

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from _test_utils.torch.misc import set_seed
from _test_utils.torch.quantization.models import SimpleLinear
from _test_utils.torch.quantization.onnx_export import TEST_MODELS, onnx_export_tester
from onnx import TensorProto, helper, numpy_helper

import modelopt.torch.quantization as mtq
import modelopt.torch.quantization.tensor_quant as tensor_quant
from modelopt.onnx import utils
from modelopt.onnx.export import NVFP4QuantExporter
from modelopt.onnx.export.nvfp4_exporter import _encode_nvfp4_block_scale
from modelopt.onnx.quantization.qdq_utils import fp4qdq_to_2dq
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
    large_const_arr = rng.standard_normal((256, 128)).astype(np.float32)  # 128 KB (>= 64 KB)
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
                helper.make_node("MatMul", ["w1", "shared_h"], ["w1_rot"]),
                helper.make_node("TRT_FP4QDQ", ["w1_rot"], ["w1_dq"], block_size=16),
                helper.make_node("MatMul", ["input", "w1_dq"], ["h1"]),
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
                helper.make_node("MatMul", ["h0", "large_const"], ["h2"]),
                helper.make_node("Add", ["h1", "small_const"], ["h3"]),
                helper.make_node("Add", ["h2", "h3"], ["output"]),
            ],
            "subgraph_and_large_const",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 16])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [4, 128])],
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
    onnx.checker.check_model(str(out_path))
