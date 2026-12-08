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

"""CPU contract tests for the supported Dynamo ONNX export path."""

import copy

import pytest
import torch
from _test_utils.torch.quantization.models import SimpleLinear
from torch import nn

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxscript")

# LeNet5's module imports the ONNX deploy utilities, so it must follow the skips.
from _test_utils.torch.deploy.lib_test_models import LeNet5
from onnx.reference import ReferenceEvaluator

import modelopt.torch.quantization as mtq
from modelopt.torch._deploy.utils import OnnxBytes, get_onnx_bytes_and_metadata
from modelopt.torch.quantization import tensor_quant
from modelopt.torch.quantization._dynamo_onnx import _get_dynamo_onnx_translation_table
from modelopt.torch.quantization.utils import export_torch_mode

_NVFP4_ARGS = (4, 2, 8, 4, "Float")
_MXFP8_ARGS = (8, 4, 9, 8, "Float")


class _StrictQuantOp(nn.Module):
    def __init__(self, quant_format, axis=0):
        super().__init__()
        self.quant_format = quant_format
        self.axis = axis

    def forward(self, x, amax):
        if self.quant_format.startswith("fp8"):
            return torch.ops.tensorrt.quantize_op.default(
                x,
                None if self.quant_format == "fp8_none" else amax,
                8,
                4,
                False,
                False,
                "Float",
            )
        if self.quant_format in {"int8", "uint8"}:
            return torch.ops.tensorrt.quantize_op.default(
                x, amax, 8, 0, self.quant_format == "uint8", False, "Float", None, self.axis
            )
        if self.quant_format == "int4":
            return torch.ops.tensorrt.quantize_op.default(
                x, amax, 4, 0, False, True, "Float", 16, -1
            )
        if self.quant_format.startswith("nvfp4"):
            return torch.ops.tensorrt.dynamic_block_quantize_op.default(
                x, 16, amax, *_NVFP4_ARGS, self.quant_format.removeprefix("nvfp4_")
            )
        return torch.ops.tensorrt.dynamic_block_quantize_op.overload(
            x, 32, None, *_MXFP8_ARGS, self.quant_format.removeprefix("mxfp8_")
        )


class _SharedLinears(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(16, 16, bias=False)
        self.second = nn.Linear(16, 16, bias=False)
        self.second.weight = self.first.weight

    def forward(self, inputs):
        return self.second(self.first(inputs))


class _ConvLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 128, 16, stride=16)
        self.linear = nn.Linear(512, 128)

    def forward(self, inputs):
        return self.linear(self.conv(inputs).flatten(1))


def _assert_valid_without_custom_ops(model):
    onnx.checker.check_model(model, full_check=True)
    assert not model.functions
    assert not any(
        node.domain == "tensorrt" or node.op_type in {"quantize_op", "dynamic_block_quantize_op"}
        for node in model.graph.node
    )
    return model


def _helper_export(model, inputs, opset, tmp_path, **kwargs):
    payload, _ = get_onnx_bytes_and_metadata(
        model,
        inputs,
        dynamo_export=True,
        onnx_opset=opset,
        **kwargs,
    )
    package = OnnxBytes.from_bytes(payload)
    package.write_to_disk(str(tmp_path))
    exported = _assert_valid_without_custom_ops(
        onnx.load(tmp_path / f"{package.model_name}.onnx", load_external_data=True)
    )
    imports = {item.domain: item.version for item in exported.opset_import}
    assert imports[""] == opset and imports.get("trt", 1) == 1
    return exported


def _raw_export(model, inputs, path, opset=23):
    torch.onnx.export(
        model,
        inputs,
        path,
        dynamo=True,
        opset_version=opset,
        custom_translation_table=_get_dynamo_onnx_translation_table(),
    )
    exported = onnx.load(path)
    return _assert_valid_without_custom_ops(exported)


def _auto_quantize(model, sample_input, formats, effective_bits):
    return mtq.auto_quantize(
        model,
        constraints={"effective_bits": effective_bits},
        quantization_formats=[copy.deepcopy(config) for config in formats],
        data_loader=[sample_input],
        forward_step=lambda candidate, batch: candidate(batch),
        loss_func=lambda output, _batch: output.float().square().mean(),
        num_calib_steps=1,
        num_score_steps=1,
    )[0]


def _linears(features):
    return nn.Sequential(*(nn.Linear(features, features, bias=False) for _ in range(2)))


def _quantize(model, inputs, config):
    return mtq.quantize(
        model, copy.deepcopy(config), forward_loop=lambda candidate: candidate(*inputs)
    )


@pytest.fixture
def block_quant_export_only(monkeypatch):
    real_op = tensor_quant.dynamic_block_quantize_op

    def cpu_stub(inputs, *args):
        return real_op(inputs, *args) if torch.compiler.is_exporting() else inputs

    monkeypatch.setattr(tensor_quant, "dynamic_block_quantize_op", cpu_stub)


@pytest.fixture
def fail_dynamo_capture(monkeypatch):
    monkeypatch.setattr(
        torch.onnx,
        "export",
        lambda *args, **kwargs: pytest.fail("capture must not run before preflight succeeds"),
    )


def _attribute(node, name):
    return onnx.helper.get_attribute_value(
        next(attr for attr in node.attribute if attr.name == name)
    )


def _ort_session(model):
    # The reference evaluator lacks opset-23 INT8 Q/DQ, and the Windows x64 extra pins
    # ONNX Runtime 1.22, which cannot load opset 23; the export checks still run there.
    ort = pytest.importorskip("onnxruntime", minversion="1.24")
    # Run the exported graph as written. On x86 CPUs, ORT's Q/DQ rewrites change its numerics:
    # AVX2 QGemm saturates u8*s8 pair sums at full-range INT8 values, and S8-to-U8 conversion
    # breaks the Q node that propagation copies past MaxPool.
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )


def _constant(model, name):
    initializer = next((item for item in model.graph.initializer if item.name == name), None)
    if initializer is not None:
        return onnx.numpy_helper.to_array(initializer)
    node = next(
        item for item in model.graph.node if item.op_type == "Constant" and name in item.output
    )
    return onnx.numpy_helper.to_array(_attribute(node, "value"))


def _assert_fp16_gemm_with_float_io(model):
    graph = onnx.shape_inference.infer_shapes(model).graph
    tensor_types = {
        value.name: value.type.tensor_type.elem_type
        for value in (*graph.input, *graph.value_info, *graph.output)
    }
    tensor_types.update(
        {initializer.name: initializer.data_type for initializer in graph.initializer}
    )
    gemms = [node for node in graph.node if node.op_type == "Gemm"]
    assert gemms and all(
        tensor_types[input_name] == onnx.TensorProto.FLOAT16
        for node in gemms
        for input_name in node.input
    )
    producers = {output: node for node in graph.node for output in node.output}
    output_cast = producers[graph.output[0].name]
    assert output_cast.op_type == "Cast" and output_cast.attribute[0].i == onnx.TensorProto.FLOAT
    assert producers[output_cast.input[0]].op_type == "Gemm"


_STRICT_CASES = [
    ("fp8_none", ("trt", "TRT_FP8QuantizeLinear")),
    ("fp8", ("trt", "TRT_FP8QuantizeLinear")),
    ("int8", ("", "QuantizeLinear")),
    ("uint8", ("", "QuantizeLinear")),
    ("int4", ("trt", "DequantizeLinear")),
    ("nvfp4_static", ("trt", "TRT_FP4QDQ")),
    ("mxfp8_static", ("trt", "TRT_MXFP8DequantizeLinear")),
    ("mxfp8_dynamic", ("trt", "TRT_MXFP8DynamicQuantize")),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize(("quant_format", "expected_node"), _STRICT_CASES)
def test_private_table_strict_formats(tmp_path, quant_format, expected_node, dtype):
    sample_input = torch.randn(4, 32, dtype=dtype)
    if quant_format in {"int8", "uint8"}:
        amax = torch.ones(4, 1)
    elif quant_format == "int4":
        amax = torch.ones(4, 2)
    else:
        amax = torch.tensor(1.0)
    exported_program = torch.export.export(
        _StrictQuantOp(quant_format), (sample_input, amax), strict=True
    )
    exported = _raw_export(exported_program, (), tmp_path / f"{quant_format}.onnx")
    assert expected_node in {(node.domain, node.op_type) for node in exported.graph.node}
    expected_dtype = onnx.TensorProto.FLOAT if dtype == torch.float32 else onnx.TensorProto.FLOAT16
    assert exported.graph.output[0].type.tensor_type.elem_type == expected_dtype
    tensor_types = {
        value.name: value.type.tensor_type.elem_type
        for value in (*exported.graph.input, *exported.graph.value_info, *exported.graph.output)
    }
    if quant_format in {"int8", "uint8"}:
        quantizer = next(node for node in exported.graph.node if node.op_type == "QuantizeLinear")
        assert _attribute(quantizer, "axis") == 0
        unsigned = quant_format == "uint8"
        assert tensor_types[quantizer.input[2]] == (
            onnx.TensorProto.UINT8 if unsigned else onnx.TensorProto.INT8
        )
        divisor = next(node for node in exported.graph.node if node.op_type == "Div").input[1]
        assert _constant(exported, divisor).item() == (255.0 if unsigned else 127.0)
    elif quant_format == "int4":
        dequantizer = next(
            node for node in exported.graph.node if node.op_type == "DequantizeLinear"
        )
        assert _attribute(dequantizer, "axis") == -1
        assert _attribute(dequantizer, "block_size") == 16
        assert tensor_types[dequantizer.output[0]] == onnx.TensorProto.FLOAT
        divisor = next(node for node in exported.graph.node if node.op_type == "Div").input[1]
        assert _constant(exported, divisor).item() == 7.0
    elif quant_format == "fp8":
        divisor = next(node for node in exported.graph.node if node.op_type == "Div").input[1]
        assert _constant(exported, divisor).item() == 448.0


@pytest.mark.parametrize("amax_shape", [(), (1,), (1, 1)])
@pytest.mark.parametrize("axis", [0, -1])
def test_private_table_int8_singleton_amax_is_per_tensor(tmp_path, amax_shape, axis):
    inputs = torch.randn(4, 32)
    exported_program = torch.export.export(
        _StrictQuantOp("int8", axis), (inputs, torch.ones(amax_shape)), strict=True
    )
    exported = _raw_export(exported_program, (), tmp_path / "int8_per_tensor.onnx")
    tensor_shapes = {
        value.name: value.type.tensor_type.shape
        for value in (*exported.graph.input, *exported.graph.value_info, *exported.graph.output)
    }
    for node in exported.graph.node:
        if node.op_type in {"QuantizeLinear", "DequantizeLinear"}:
            assert len(tensor_shapes[node.input[1]].dim) == 0
            assert len(tensor_shapes[node.input[2]].dim) == 0


def test_private_table_rejects_int4_without_amax(tmp_path):
    exported_program = torch.export.export(
        _StrictQuantOp("int4"), (torch.randn(4, 32), None), strict=True
    )
    with pytest.raises(torch.onnx.OnnxExporterError, match="INT4 ONNX export requires amax"):
        _raw_export(exported_program, (), tmp_path / "int4_without_amax.onnx")


def test_private_table_preserves_nvfp4_carrier_dtype(tmp_path):
    inputs = torch.randn(4, 32, dtype=torch.float16)
    exported_program = torch.export.export(
        _StrictQuantOp("nvfp4_dynamic"), (inputs, torch.tensor(1.0)), strict=True
    )

    exported = _raw_export(exported_program, (), tmp_path / "nvfp4_dtype.onnx", 23)

    assert exported.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
    assert {node.domain for node in exported.graph.node if node.op_type == "DequantizeLinear"} == {
        ""
    }


def test_helper_uses_same_lowering_after_strict_capture_retry(monkeypatch, tmp_path):
    original_export = torch.export.export
    attempts = []

    def fail_non_strict(*args, **kwargs):
        strict = kwargs.get("strict")
        attempts.append(strict)
        if strict is False:
            raise RuntimeError("force strict capture")
        return original_export(*args, **kwargs)

    monkeypatch.setattr(torch.export, "export", fail_non_strict)
    exported = _helper_export(
        _StrictQuantOp("int8"),
        (torch.randn(4, 32), torch.ones(4, 1)),
        23,
        tmp_path,
    )

    assert attempts[:2] == [False, True]
    assert {node.op_type for node in exported.graph.node} >= {
        "QuantizeLinear",
        "DequantizeLinear",
    }


def test_private_table_rejects_int8_axis_disagreement(tmp_path):
    inputs = torch.randn(2, 3, 4)
    amax = torch.ones(1, 3, 1)
    exported_program = torch.export.export(_StrictQuantOp("int8"), (inputs, amax), strict=True)

    with pytest.raises(torch.onnx.OnnxExporterError, match="axis 0 does not match amax axis 1"):
        _raw_export(exported_program, (), tmp_path / "int8_axis.onnx", 23)


def test_int8_fp16_bias_preserves_source_dtype(tmp_path):
    inputs = (torch.randn(2, 32, dtype=torch.float16),)
    model = _quantize(nn.Linear(32, 32, dtype=torch.float16).eval(), inputs, mtq.INT8_DEFAULT_CFG)
    exported = _helper_export(model, inputs, 23, tmp_path)
    assert exported.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
    initializers = {item.name: item for item in exported.graph.initializer}
    weight_q = next(
        node
        for node in exported.graph.node
        if node.domain == "" and node.op_type == "QuantizeLinear" and node.input[0] in initializers
    )
    assert _attribute(weight_q, "axis") == 0
    assert initializers[weight_q.input[2]].data_type == onnx.TensorProto.INT8
    (gemm,) = [node for node in exported.graph.node if node.op_type == "Gemm"]
    assert initializers[gemm.input[2]].data_type == onnx.TensorProto.FLOAT16


@pytest.mark.parametrize(
    ("dtype", "qdq_precision", "weights_dtype", "calibration", "after_calibration", "rejected"),
    [
        pytest.param(torch.float32, "Float", "fp32", 1.0, None, False, id="zero-weight-channel"),
        pytest.param(torch.float32, "Float", "fp32", 0.0, None, True, id="zero-activation"),
        pytest.param(
            torch.float32, "Float", "fp32", 1.0, "stale-weight", True, id="stale-weight-channel"
        ),
        # 8e-3 / 127 is just above the smallest normal FP16 scale; inference clips above it.
        pytest.param(torch.float16, "Half", "fp32", 8e-3, None, False, id="half-qdq"),
        # 4e-6 / 127 rounds up to the FP16 subnormal 2**-24, nearly doubling the clipping range.
        pytest.param(torch.float16, "Half", "fp32", 4e-6, None, True, id="half-qdq-subnormal"),
        # The same subnormal scale on the output quantizer, after input and weight pass.
        pytest.param(
            torch.float16,
            "Half",
            "fp32",
            1.0,
            "subnormal-output",
            True,
            id="half-qdq-subnormal-output",
        ),
        # Eager zeroes a runtime range at or below 2**-24, which preflight cannot check.
        pytest.param(
            torch.float32, "Float", "fp32", 1.0, "runtime-output", True, id="runtime-output"
        ),
        pytest.param(
            torch.float32,
            "Float",
            "fp32",
            1.0,
            "block-runtime-output",
            True,
            id="block-runtime-output",
        ),
        # FP16 weights must keep FP32 scales, so inputs above the range still clip at 1e-6.
        pytest.param(torch.float32, "Float", "fp16", 1e-6, None, False, id="fp16-weights"),
        pytest.param(torch.float16, "Float", "fp16", 1e-6, None, False, id="fp16-source-weights"),
    ],
)
def test_helper_int8_scale_underflow_matches_eager_or_rejects(
    request, tmp_path, dtype, qdq_precision, weights_dtype, calibration, after_calibration, rejected
):
    inputs = (torch.ones(2, 16, dtype=dtype),)
    model = nn.Linear(16, 16, bias=False, dtype=dtype).eval()
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.weight[0].zero_()
    model = _quantize(model, (torch.full_like(inputs[0], calibration),), mtq.INT8_DEFAULT_CFG)
    if after_calibration == "stale-weight":
        with torch.no_grad():
            model.weight[0].fill_(1.0)
    elif after_calibration == "subnormal-output":
        model.output_quantizer.enable()
        model.output_quantizer.amax = 4e-6
    elif after_calibration == "runtime-output":
        model.output_quantizer.set_from_attribute_config({"enable": True, "type": "dynamic"})
    elif after_calibration == "block-runtime-output":
        model.output_quantizer.set_from_attribute_config({"enable": True, "block_sizes": {-1: 16}})
    for quantizer in (model.input_quantizer, model.weight_quantizer, model.output_quantizer):
        quantizer.trt_high_precision_dtype = qdq_precision

    if rejected:
        # A zero or subnormal scale cannot reproduce eager on channels that carry nonzero values.
        request.getfixturevalue("fail_dynamo_capture")
        with pytest.raises(ValueError, match="underflow"):
            get_onnx_bytes_and_metadata(model, inputs, dynamo_export=True)
        return

    exported = _helper_export(model, inputs, 23, tmp_path, weights_dtype=weights_dtype)
    session = _ort_session(exported)
    graph_input = exported.graph.input[0]
    input_dtype = onnx.helper.tensor_dtype_to_np_dtype(graph_input.type.tensor_type.elem_type)
    actual = torch.from_numpy(
        session.run(None, {graph_input.name: inputs[0].numpy().astype(input_dtype)})[0]
    )
    torch.testing.assert_close(actual, model(*inputs).to(actual.dtype))


def test_helper_int8_pool_only_fp16_keeps_small_scale(tmp_path, monkeypatch):
    # FP16 cannot hold 1e-6 / 127; the Q/DQ scale must stay FP32 to keep eager's clipping range.
    monkeypatch.setenv("MODELOPT_SKIP_WEIGHT_QUANT_CHECK", "1")  # The model has no weights.
    calibration = (torch.full((1, 1, 2, 2), 1e-6),)
    model = _quantize(nn.Sequential(nn.MaxPool2d(2)).eval(), calibration, mtq.INT8_DEFAULT_CFG)
    ones = torch.ones(1, 1, 2, 2)
    exported = _helper_export(model, (ones,), 23, tmp_path, weights_dtype="fp16")
    graph_input = exported.graph.input[0]
    input_dtype = onnx.helper.tensor_dtype_to_np_dtype(graph_input.type.tensor_type.elem_type)
    (actual,) = _ort_session(exported).run(
        None, {graph_input.name: ones.numpy().astype(input_dtype)}
    )
    # The FP16 output holds 1e-6 to within one subnormal step.
    torch.testing.assert_close(torch.from_numpy(actual).float(), model(ones), rtol=0, atol=2**-24)


@pytest.mark.parametrize("pool_only", [False, True], ids=["all", "pool-only"])
@pytest.mark.parametrize("config", [mtq.INT8_DEFAULT_CFG, mtq.FP8_DEFAULT_CFG], ids=["int8", "fp8"])
def test_helper_exports_activation_only_pooling(tmp_path, config, pool_only):
    # Quantized pooling has an input quantizer but no weight quantizer.
    inputs = (LeNet5.gen_input(2),)
    model = _quantize(LeNet5().eval(), inputs, config)
    if pool_only:
        # Without a weighted module, the pooling quantizers alone must select the FP8 exporter.
        for module in model.modules():
            if hasattr(module, "weight_quantizer"):
                module.weight_quantizer.disable()
                module.input_quantizer.disable()

    exported = _helper_export(model, inputs, 23, tmp_path)
    if config is mtq.FP8_DEFAULT_CFG:
        return  # ONNX Runtime CPU cannot run TensorRT FP8 Q/DQ.
    (actual,) = _ort_session(exported).run(None, {exported.graph.input[0].name: inputs[0].numpy()})
    torch.testing.assert_close(torch.from_numpy(actual), model(*inputs))


@pytest.mark.parametrize(
    ("fmt", "inputs", "amax", "message"),
    [
        ("fp8", torch.randn(2, 4), torch.ones(2, 1), "scalar amax"),
        ("int8", torch.randn(2, 3, 4), torch.ones(2, 1, 4), "multi-axis"),
        ("nvfp4_dynamic", torch.randn(1, 2, 3, 32), torch.tensor(1.0), "rank 2 or 3"),
    ],
)
def test_private_table_rejects_shapes(tmp_path, fmt, inputs, amax, message):
    exported_program = torch.export.export(_StrictQuantOp(fmt), (inputs, amax), strict=True)
    with pytest.raises(torch.onnx.OnnxExporterError, match=message):
        _raw_export(exported_program, (), tmp_path / f"{fmt}.onnx")


@pytest.mark.parametrize("weights_dtype", ["fp32", "bf16"])
def test_helper_exports_biased_nvfp4_precision_contract(
    tmp_path, block_quant_export_only, weights_dtype
):
    inputs = (SimpleLinear.get_input(),)
    model = _quantize(SimpleLinear().eval(), inputs, mtq.NVFP4_DEFAULT_CFG)
    if weights_dtype == "bf16":
        calls = []
        handle = model.register_forward_pre_hook(lambda *_: calls.append(True))
        try:
            with pytest.raises(ValueError):
                _helper_export(model, inputs, 23, tmp_path, weights_dtype=weights_dtype)
        finally:
            handle.remove()
        assert not calls
        assert not list(tmp_path.iterdir())
        return

    exported = _helper_export(model, inputs, 23, tmp_path)

    _assert_fp16_gemm_with_float_io(exported)
    dynamic_q = next(
        node for node in exported.graph.node if node.op_type == "TRT_FP4DynamicQuantize"
    )
    assert (
        dynamic_q.domain,
        _attribute(dynamic_q, "axis"),
        _attribute(dynamic_q, "block_size"),
    ) == (
        "trt",
        -1,
        16,
    )
    assert {node.domain for node in exported.graph.node if node.op_type == "DequantizeLinear"} == {
        ""
    }


@pytest.mark.parametrize("out_features", [64, 65])
def test_helper_keeps_small_nvfp4_scales(tmp_path, block_quant_export_only, out_features):
    inputs = (torch.full((2, 64), 1e-5),)
    model = nn.Linear(64, out_features, bias=False).eval()
    with torch.no_grad():
        model.weight.uniform_(-1e-5, 1e-5)
    model = _quantize(model, inputs, mtq.NVFP4_DEFAULT_CFG)
    exported = _helper_export(model, inputs, 23, tmp_path)
    _assert_fp16_gemm_with_float_io(exported)
    initializers = {tensor.name: tensor for tensor in exported.graph.initializer}
    (weight_dq,) = [
        node
        for node in exported.graph.node
        if node.op_type == "DequantizeLinear"
        and node.input[0] in initializers
        and initializers[node.input[0]].data_type == onnx.TensorProto.FLOAT4E2M1
    ]
    # Both per-tensor scales, amax / 2688, are below FP16's smallest subnormal.
    (dynamic_quantize,) = [
        node for node in exported.graph.node if node.op_type == "TRT_FP4DynamicQuantize"
    ]
    activation_scale = initializers[dynamic_quantize.input[1]]
    assert activation_scale.data_type == onnx.TensorProto.FLOAT
    torch.testing.assert_close(
        torch.from_numpy(onnx.numpy_helper.to_array(activation_scale)).reshape(()) * 2688,
        model.input_quantizer._amax.float().reshape(()),
        atol=0,
        rtol=1e-5,
    )
    weight_graph = onnx.utils.Extractor(exported).extract_model([], [weight_dq.output[0]])
    (weight,) = ReferenceEvaluator(weight_graph).run(None, {})
    torch.testing.assert_close(
        torch.from_numpy(weight), model.weight, atol=model.weight.abs().max().item() / 4, rtol=0
    )


def test_helper_keeps_bf16_mxfp8_dequantize_types(tmp_path, block_quant_export_only):
    inputs = (torch.randn(2, 64, dtype=torch.bfloat16),)
    model = nn.Linear(64, 64, dtype=torch.bfloat16).eval()
    model = _quantize(model, inputs, mtq.MXFP8_DEFAULT_CFG)
    exported = _helper_export(model, inputs, 23, tmp_path)
    producers = {output: node for node in exported.graph.node for output in node.output}
    initializers = {tensor.name: tensor for tensor in exported.graph.initializer}
    (gemm,) = [node for node in exported.graph.node if node.op_type == "Gemm"]
    *operands, bias = gemm.input
    assert initializers[bias].data_type == onnx.TensorProto.BFLOAT16
    assert {producers[name].op_type for name in operands} == {"TRT_MXFP8DequantizeLinear"}
    assert {_attribute(producers[name], "output_dtype") for name in operands} == {
        onnx.TensorProto.BFLOAT16
    }


def test_helper_exports_mxfp8_at_opset23(tmp_path, block_quant_export_only):
    inputs = (torch.randn(2, 64),)
    model = _quantize(nn.Linear(64, 64).eval(), inputs, mtq.MXFP8_DEFAULT_CFG)
    exported = _helper_export(model, inputs, 23, tmp_path)
    assert any(node.op_type == "TRT_MXFP8DequantizeLinear" for node in exported.graph.node)
    assert {onnx.TensorProto.FLOAT8E4M3FN, onnx.TensorProto.UINT8} <= {
        item.data_type for item in exported.graph.initializer
    }
    dynamic_q = next(
        node for node in exported.graph.node if node.op_type == "TRT_MXFP8DynamicQuantize"
    )
    assert (_attribute(dynamic_q, "axis"), _attribute(dynamic_q, "block_size")) == (-1, 32)
    assert _attribute(dynamic_q, "output_dtype") == onnx.TensorProto.FLOAT8E4M3FN
    _assert_fp16_gemm_with_float_io(exported)


def test_mxfp8_fp8_conv_uses_matching_qdq_types(tmp_path, block_quant_export_only):
    config = copy.deepcopy(mtq.MXFP8_DEFAULT_CFG)
    config["quant_cfg"].extend(
        [
            {
                "parent_class": "nn.Conv2d",
                "quantizer_name": f"*{name}_quantizer",
                "cfg": {"num_bits": (4, 3), "axis": None},
            }
            for name in ("weight", "input")
        ]
    )
    config["algorithm"] = "max"
    inputs = (torch.randn(2, 3, 32, 32),)
    model = _quantize(_ConvLinear().eval(), inputs, config)
    exported = _helper_export(model, inputs, 23, tmp_path)
    tensor_types = {
        value.name: value.type.tensor_type.elem_type
        for value in (*exported.graph.input, *exported.graph.value_info, *exported.graph.output)
    }
    tensor_types.update(
        {initializer.name: initializer.data_type for initializer in exported.graph.initializer}
    )
    producers = {output: node for node in exported.graph.node for output in node.output}
    conv = next(node for node in exported.graph.node if node.op_type == "Conv")
    activation_cast = producers[conv.input[0]]
    assert activation_cast.op_type == "Cast"
    assert _attribute(activation_cast, "to") == onnx.TensorProto.FLOAT16
    activation_dq = producers[activation_cast.input[0]]
    activation_q = producers[activation_dq.input[0]]
    assert (activation_q.op_type, activation_dq.op_type) == (
        "QuantizeLinear",
        "DequantizeLinear",
    )
    assert tensor_types[activation_q.input[0]] == tensor_types[activation_q.input[1]]
    assert tensor_types[activation_q.input[0]] == onnx.TensorProto.FLOAT
    assert {value.type.tensor_type.elem_type for value in exported.graph.input} == {
        onnx.TensorProto.FLOAT
    }
    assert {value.type.tensor_type.elem_type for value in exported.graph.output} == {
        onnx.TensorProto.FLOAT
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize(
    ("weight", "calibration_value", "inference_value"),
    [(0.0, 1.0, 1.0), (1e-5, 1.0, 1.0), (1.0, 0.0, 2.0)],
    ids=["zero-weights", "small-weights", "zero-activation-calibration"],
)
@pytest.mark.parametrize("weights_dtype", ["fp32", "fp16"])
def test_helper_exports_small_calibrated_fp8_weights(
    tmp_path, dtype, weight, calibration_value, inference_value, weights_dtype
):
    inputs = (torch.full((2, 16), calibration_value, dtype=dtype),)
    model = nn.Linear(16, 16, bias=False, dtype=dtype).eval()
    with torch.no_grad():
        model.weight.fill_(weight)
    model = _quantize(model, inputs, mtq.FP8_DEFAULT_CFG)
    exported = _helper_export(model, inputs, 23, tmp_path, weights_dtype=weights_dtype)
    packed_weights = [
        onnx.numpy_helper.to_array(tensor).astype("float32")
        for tensor in exported.graph.initializer
        if tensor.data_type == onnx.TensorProto.FLOAT8E4M3FN
    ]
    assert packed_weights
    assert all(torch.isfinite(torch.from_numpy(weight)).all() for weight in packed_weights)
    initializers = {tensor.name: tensor for tensor in exported.graph.initializer}
    weight_dq = next(
        node
        for node in exported.graph.node
        if node.op_type == "DequantizeLinear"
        and node.input[0] in initializers
        and list(initializers[node.input[0]].dims) == [16, 16]
    )
    scale = initializers[weight_dq.input[1]]
    assert scale.data_type == onnx.TensorProto.FLOAT
    torch.testing.assert_close(
        torch.from_numpy(onnx.numpy_helper.to_array(scale).copy()).float().reshape(()),
        model.weight_quantizer._amax.float().reshape(()) / 448
        if weight
        else torch.tensor(1.0 / 448),
    )
    inference_inputs = (torch.full((2, 16), inference_value, dtype=dtype),)
    actual = ReferenceEvaluator(exported).run(
        None, {exported.graph.input[0].name: inference_inputs[0].numpy()}
    )[0]
    expected = model(*inference_inputs).to(torch.float16 if weights_dtype == "fp16" else dtype)
    if weight:
        assert torch.count_nonzero(expected) == expected.numel()
        assert torch.count_nonzero(torch.from_numpy(actual)) == expected.numel()
    torch.testing.assert_close(torch.from_numpy(actual), expected, rtol=1e-3, atol=1e-7)


class _LinearThenAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(16, 16, bias=False)
        self.k_quantizer = nn.Identity()
        self.v_quantizer = nn.Identity()

    def forward(self, queries, keys):
        keys = self.k_quantizer(keys)
        values = self.v_quantizer(self.linear(keys))
        # The quantized K is also returned, as a KV cache would be.
        return torch.softmax(queries @ keys.transpose(-1, -2), dim=-1) @ values, keys


def test_helper_keeps_quantized_attention_as_captured(tmp_path):
    # One FP8 Linear selects the FP8 packer, but attention keeps the Q/DQ eager runs: no softmax
    # quantization, and no K transpose moved ahead of a quantizer that the returned K shares.
    torch.manual_seed(0)
    inputs = (torch.randn(1, 3, 16), torch.randn(1, 5, 16))
    model = _quantize(_LinearThenAttention().eval(), inputs, mtq.FP8_DEFAULT_CFG)
    model.k_quantizer = copy.deepcopy(model.linear.input_quantizer)
    model.v_quantizer = copy.deepcopy(model.linear.input_quantizer)

    exported = _helper_export(model, inputs, 23, tmp_path)

    feeds = {
        item.name: value.numpy() for item, value in zip(exported.graph.input, inputs, strict=True)
    }
    for actual, expected in zip(
        ReferenceEvaluator(exported).run(None, feeds), model(*inputs), strict=True
    ):
        torch.testing.assert_close(torch.from_numpy(actual), expected, rtol=1e-3, atol=1e-5)


def test_helper_packs_distinct_fp8_weights_that_share_a_scale(tmp_path):
    torch.manual_seed(0)
    inputs = (torch.randn(2, 16),)
    model = _linears(16).eval()
    with torch.no_grad():
        for linear in model:
            linear.weight.uniform_(-1.0, 1.0)
            linear.weight[0, 0] = 2.0  # Equal ranges give the weights one deduplicated scale.
    model = _quantize(model, inputs, mtq.FP8_DEFAULT_CFG)

    exported = _helper_export(model, inputs, 23, tmp_path)

    packed = {
        tensor.name
        for tensor in exported.graph.initializer
        if tensor.data_type == onnx.TensorProto.FLOAT8E4M3FN and list(tensor.dims) == [16, 16]
    }
    weight_scales = {
        node.input[1]
        for node in exported.graph.node
        if node.op_type == "DequantizeLinear" and node.input[0] in packed
    }
    assert len(packed) == 2 and len(weight_scales) == 1
    actual = ReferenceEvaluator(exported).run(
        None, {exported.graph.input[0].name: inputs[0].numpy()}
    )[0]
    torch.testing.assert_close(torch.from_numpy(actual), model(*inputs), rtol=1e-3, atol=1e-3)


class _ScaledQuantizedMatMul(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(16, 16, bias=False)
        self.output_quantizer = nn.Identity()
        self.register_buffer("values", torch.ones(16, 16))

    def forward(self, inputs):
        return (self.output_quantizer(self.linear(inputs)) * 2.0) @ self.values


def test_helper_keeps_scalar_mul_after_fp8_qdq(tmp_path):
    inputs = (torch.ones(2, 16),)
    model = _ScaledQuantizedMatMul().eval()
    with torch.no_grad():
        model.linear.weight.copy_(torch.eye(16))
    model = _quantize(model, inputs, mtq.FP8_DEFAULT_CFG)
    # Calibrated at 1.0, so quantizing ``2 * outputs`` instead would clip it to 1.0.
    model.output_quantizer = copy.deepcopy(model.linear.input_quantizer)

    exported = _helper_export(model, inputs, 23, tmp_path)

    actual = ReferenceEvaluator(exported).run(
        None, {exported.graph.input[0].name: inputs[0].numpy()}
    )[0]
    torch.testing.assert_close(torch.from_numpy(actual), model(*inputs))


@pytest.mark.parametrize("opset", [23, 24])
def test_helper_exports_fp8_autoquant(tmp_path, opset):
    sample_input = torch.randn(2, 16)
    model = _auto_quantize(
        _linears(16).eval(),
        sample_input,
        [mtq.FP8_DEFAULT_CFG],
        effective_bits=8.0,
    )
    exported = _helper_export(model, (sample_input,), opset, tmp_path)
    quantizers = [node for node in exported.graph.node if node.op_type == "QuantizeLinear"]
    dequantizers = [node for node in exported.graph.node if node.op_type == "DequantizeLinear"]
    assert (len(quantizers), len(dequantizers)) == (2, 4)
    assert {node.domain for node in [*quantizers, *dequantizers]} == {""}
    fp8_weights = {
        item.name
        for item in exported.graph.initializer
        if item.data_type == onnx.TensorProto.FLOAT8E4M3FN and list(item.dims) == [16, 16]
    }
    assert len(fp8_weights) == 2


class _OptionalLinearSqrtToFloat(nn.Module):
    def __init__(self, dtype=torch.float16, out_features=64):
        super().__init__()
        self.linear = nn.Linear(256, out_features, bias=False, dtype=dtype)
        self.use_linear = True

    def forward(self, inputs):
        if self.use_linear:
            inputs = self.linear(inputs)
        return inputs.abs().sqrt().float()


# An odd output width packs two weight rows into one byte.
@pytest.mark.parametrize("out_features", [64, 65])
def test_helper_exports_fp16_int4_awq_at_opset23(tmp_path, out_features):
    inputs = (torch.randn(2, 256, dtype=torch.float16),)
    model = _quantize(
        _OptionalLinearSqrtToFloat(out_features=out_features).eval(), inputs, mtq.INT4_AWQ_CFG
    )

    exported = _helper_export(model, inputs, 23, tmp_path)
    # The cast from the FP16 Sqrt to the FP32 output must survive INT4 packing.
    output = exported.graph.output[0].name
    (cast,) = [node for node in exported.graph.node if output in node.output]
    assert (cast.op_type, _attribute(cast, "to")) == ("Cast", onnx.TensorProto.FLOAT)

    dq = next(
        node
        for node in exported.graph.node
        if node.domain == "" and node.op_type == "DequantizeLinear"
    )
    initializers = {initializer.name: initializer for initializer in exported.graph.initializer}
    weight, scale = initializers[dq.input[0]], initializers[dq.input[1]]
    assert (weight.data_type, list(weight.dims), list(scale.dims)) == (
        onnx.TensorProto.INT4,
        [out_features, 256],
        [out_features, 2],
    )
    assert (_attribute(dq, "axis"), _attribute(dq, "block_size")) == (1, 128)


@pytest.mark.parametrize(
    ("config", "dtype"),
    [
        (mtq.INT4_AWQ_CFG, torch.float16),
        (mtq.MXFP8_DEFAULT_CFG, torch.float32),
        (mtq.NVFP4_DEFAULT_CFG, torch.float32),
    ],
    ids=["int4", "mxfp8", "nvfp4"],
)
def test_helper_keeps_eager_types_when_capture_bypasses_quantized_linear(
    tmp_path, block_quant_export_only, config, dtype
):
    inputs = (torch.randn(2, 256, dtype=dtype),)
    model = _quantize(_OptionalLinearSqrtToFloat(dtype).eval(), inputs, config)
    model.use_linear = False

    # Dynamo specializes the Linear away, so neither the packers nor the block formats' FP16
    # conversion may change the Sqrt's types. The helper's full checker catches a packer rewrite.
    exported = _helper_export(model, inputs, 23, tmp_path)
    # FP16 would flush this input to zero. The reference evaluator runs each Cast as written, where
    # ONNX Runtime CPU folds an FP16 round trip.
    tiny = torch.full((2, 256), 1e-8, dtype=dtype)
    (actual,) = ReferenceEvaluator(exported).run(None, {exported.graph.input[0].name: tiny.numpy()})
    torch.testing.assert_close(torch.from_numpy(actual), model(tiny))


class _GeluLinearAndFloat64Sqrt(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(64, 64)

    def forward(self, inputs, float64_inputs):
        return nn.functional.gelu(self.linear(inputs)), float64_inputs.sqrt() + float64_inputs


def test_helper_keeps_mxfp8_graph_math(tmp_path, block_quant_export_only):
    inputs = (torch.randn(2, 64), torch.rand(2, 8, dtype=torch.float64))
    model = _quantize(_GeluLinearAndFloat64Sqrt().eval(), inputs, mtq.MXFP8_DEFAULT_CFG)
    # A legacy cast to FP16 after the Sqrt would meet the DOUBLE Add operand in the full checker.
    exported = _helper_export(model, inputs, 23, tmp_path)
    (gelu,) = [node for node in exported.graph.node if node.op_type == "Gelu"]
    assert _attribute(gelu, "approximate") in {None, b"none"}


@pytest.mark.parametrize("weights_dtype", ["fp32", "bf16"])
def test_helper_exports_fp8_nvfp4_autoquant(tmp_path, block_quant_export_only, weights_dtype):
    sample_input = torch.randn(2, 128)
    model = _auto_quantize(
        _linears(128).eval(),
        sample_input,
        [mtq.NVFP4_DEFAULT_CFG, mtq.FP8_DEFAULT_CFG],
        effective_bits=6.25,
    )
    if weights_dtype == "bf16":
        calls = []
        handle = model.register_forward_pre_hook(lambda *_: calls.append(True))
        try:
            with pytest.raises(ValueError):
                _helper_export(model, (sample_input,), 24, tmp_path, weights_dtype=weights_dtype)
        finally:
            handle.remove()
        assert not calls
        return
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, nn.Linear) and layer.weight_quantizer.num_bits == (4, 3):
                layer.weight.fill_(1e-5)
                layer.weight_quantizer._amax.fill_(1e-5)
    exported = _helper_export(model, (sample_input,), 24, tmp_path)

    initializers = {tensor.name: tensor for tensor in exported.graph.initializer}
    fp8_weight_dq = next(
        node
        for node in exported.graph.node
        if node.op_type == "DequantizeLinear"
        and node.input[0] in initializers
        and list(initializers[node.input[0]].dims) == [128, 128]
        and initializers[node.input[0]].data_type == onnx.TensorProto.FLOAT8E4M3FN
    )
    fp8_scale = initializers[fp8_weight_dq.input[1]]
    assert fp8_scale.data_type == onnx.TensorProto.FLOAT
    torch.testing.assert_close(
        torch.from_numpy(onnx.numpy_helper.to_array(fp8_scale).copy()).float().reshape(()),
        torch.tensor(1e-5 / 448),
        rtol=1e-6,
        atol=0,
    )
    initializer_dtypes = {initializer.data_type for initializer in exported.graph.initializer}
    assert {onnx.TensorProto.FLOAT4E2M1, onnx.TensorProto.FLOAT8E4M3FN} <= initializer_dtypes
    assert ("trt", "TRT_FP4DynamicQuantize") in {
        (node.domain, node.op_type) for node in exported.graph.node
    }
    assert ("", "QuantizeLinear") in {(node.domain, node.op_type) for node in exported.graph.node}


def test_helper_rejects_uncalibrated_quantizer_before_capture(fail_dynamo_capture):
    inputs = (torch.randn(2, 16),)
    model = _quantize(nn.Linear(16, 16).eval(), inputs, mtq.FP8_DEFAULT_CFG)
    del model.input_quantizer._amax
    with pytest.raises(ValueError, match="has not been calibrated"):
        get_onnx_bytes_and_metadata(model, inputs, dynamo_export=True)


@pytest.mark.parametrize("case", ["fp8_int4", "int8_conv_fp8", "int8_fp8_conv"])
def test_helper_rejects_unsupported_mixed_formats_before_capture(case, fail_dynamo_capture):
    if case == "fp8_int4":
        inputs = (torch.randn(2, 128),)
        model = nn.Sequential(
            _quantize(nn.Linear(128, 128).eval(), inputs, mtq.FP8_DEFAULT_CFG),
            _quantize(nn.Linear(128, 128).eval(), inputs, mtq.INT4_AWQ_CFG),
        )
        message = "mixed AutoQuant only for FP8 with NVFP4"
    else:
        # An otherwise INT8 model with an FP8 Linear, or with a second Conv in FP8.
        mixed_conv = case == "int8_fp8_conv"
        fp8_layer = "1" if mixed_conv else "linear"
        config = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
        config["quant_cfg"].extend(
            {
                "quantizer_name": f"{fp8_layer}.{name}_quantizer",
                "cfg": {"num_bits": (4, 3), "axis": None},
            }
            for name in ("weight", "input")
        )
        module = (
            nn.Sequential(nn.Conv2d(3, 4, 1), nn.Conv2d(4, 4, 1)) if mixed_conv else _ConvLinear()
        )
        inputs = (torch.randn(2, 3, 32, 32),)
        model = _quantize(module.eval(), inputs, config)
        message = "one Conv format per model"
    with pytest.raises(NotImplementedError, match=message):
        get_onnx_bytes_and_metadata(model, inputs, dynamo_export=True)


def test_helper_rejects_block_activation_rank_before_capture(
    fail_dynamo_capture, block_quant_export_only
):
    inputs = (torch.randn(1, 2, 3, 32),)
    model = _quantize(nn.Linear(32, 32).eval(), inputs, mtq.NVFP4_DEFAULT_CFG)
    with pytest.raises(NotImplementedError, match="supports rank 2 or 3 only"):
        get_onnx_bytes_and_metadata(model, inputs, dynamo_export=True)


def test_helper_rejects_shared_quantized_weights_before_capture(fail_dynamo_capture):
    inputs = (torch.randn(2, 16),)
    model = _quantize(_SharedLinears().eval(), inputs, mtq.FP8_DEFAULT_CFG)

    with pytest.raises(NotImplementedError, match="shared quantized weights"):
        get_onnx_bytes_and_metadata(model, inputs, dynamo_export=True)


@pytest.mark.parametrize("case", ["unsigned_int4", "narrow_int4", "narrow_int8", "w4a8"])
def test_helper_rejects_unsupported_quantizer_configs_before_capture(case, fail_dynamo_capture):
    inputs = (torch.randn(2, 128),)
    config = mtq.INT8_DEFAULT_CFG if case == "narrow_int8" else mtq.INT4_AWQ_CFG
    model = _quantize(nn.Linear(128, 128).eval(), inputs, config)

    if case == "unsigned_int4":
        model.weight_quantizer.unsigned = True
        message = "signed full-range INT4 only"
    elif case == "narrow_int4":
        model.weight_quantizer.narrow_range = True
        message = "signed full-range INT4 only"
    elif case == "narrow_int8":
        model.weight_quantizer.narrow_range = True
        message = "signed narrow-range INT8"
    else:
        quantizer = model.input_quantizer
        quantizer.enable()
        quantizer.num_bits = 8
        quantizer.block_sizes = None
        quantizer.unsigned = False
        quantizer.narrow_range = False
        quantizer._amax = torch.tensor(1.0)
        message = "quantizer combination"

    with pytest.raises(NotImplementedError, match=message):
        get_onnx_bytes_and_metadata(model, inputs, dynamo_export=True)


def test_helper_rejects_block_size_mismatch_before_capture(
    fail_dynamo_capture, block_quant_export_only
):
    calibration_inputs = (torch.randn(2, 32),)
    model = _quantize(nn.Linear(32, 32).eval(), calibration_inputs, mtq.NVFP4_DEFAULT_CFG)

    with pytest.raises(NotImplementedError, match="must divide the last dimension 30"):
        get_onnx_bytes_and_metadata(model, (torch.randn(2, 30),), dynamo_export=True)


@pytest.mark.parametrize("case", ["clipped_weight", "zero_activation", "zero_output"])
def test_helper_rejects_unmatched_nvfp4_amax_before_capture(
    case, fail_dynamo_capture, block_quant_export_only
):
    inputs = (torch.randn(2, 32),)
    if case == "clipped_weight":
        model = _quantize(nn.Linear(32, 32).eval(), inputs, mtq.NVFP4_DEFAULT_CFG)
        # Packing recomputes the weight scale from the weight, which would drop this clipping.
        model.weight_quantizer._amax.mul_(0.5)
        message = "NVFP4 amax that differs"
    elif case == "zero_output":
        config = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
        nvfp4 = next(
            entry["cfg"]
            for entry in config["quant_cfg"]
            if entry["quantizer_name"] == "*input_quantizer"
        )
        config["quant_cfg"].append({"quantizer_name": "*output_quantizer", "cfg": nvfp4})
        model = _quantize(nn.Linear(32, 32).eval(), inputs, config)
        # Input and weight ranges stay valid; only the output range is zero.
        model.output_quantizer._amax.zero_()
        message = "zero NVFP4 range"
    else:
        # Eager uses unit block scales for a zero range; the export would scale each block.
        calibration_inputs = (torch.zeros(2, 32),)
        model = _quantize(nn.Linear(32, 32).eval(), calibration_inputs, mtq.NVFP4_DEFAULT_CFG)
        message = "zero NVFP4 range"
    with pytest.raises(ValueError, match=message):
        get_onnx_bytes_and_metadata(model, inputs, dynamo_export=True)


def test_helper_rejects_block_quantized_conv_before_capture(fail_dynamo_capture):
    inputs = (torch.randn(1, 4, 2, 2),)
    model = _quantize(nn.Conv2d(4, 4, 1).eval(), inputs, mtq.FP8_DEFAULT_CFG)
    for quantizer in (model.input_quantizer, model.weight_quantizer):
        quantizer.num_bits = (2, 1)
        quantizer.block_sizes = {
            -1: 16,
            "type": "dynamic",
            "scale_bits": (4, 3),
        }

    with pytest.raises(NotImplementedError, match="block-quantized Conv"):
        get_onnx_bytes_and_metadata(model, inputs, dynamo_export=True)


def test_helper_rejects_unsupported_dynamo_opset():
    model, inputs = nn.Linear(128, 64, bias=False), (torch.randn(1, 128),)
    with pytest.raises(ValueError, match="opset 23 or newer"):
        get_onnx_bytes_and_metadata(model, inputs, dynamo_export=True, onnx_opset=22)


def test_helper_rejects_dynamic_axes():
    model, inputs = nn.Linear(128, 64, bias=False), (torch.randn(1, 128),)
    with pytest.raises(NotImplementedError, match="dynamic_axes"):
        get_onnx_bytes_and_metadata(
            model,
            inputs,
            dynamo_export=True,
            onnx_opset=23,
            dynamic_axes={"input": {0: "batch"}},
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_helper_exports_rotated_nvfp4_linear(tmp_path, block_quant_export_only, dtype):
    torch.manual_seed(0)
    inputs = (torch.randn(2, 48, dtype=dtype),)
    cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    for entry in cfg["quant_cfg"]:
        if entry["quantizer_name"] in {"*input_quantizer", "*weight_quantizer"}:
            entry["cfg"]["rotate"] = {"enable": True, "rotate_fp32": True, "block_size": 16}

    with export_torch_mode():
        model = _quantize(nn.Linear(48, 32, bias=True, dtype=dtype).eval(), inputs, cfg)

    exported = _helper_export(model, inputs, 23, tmp_path)
    assert not any(node.op_type == "TRT_FP4QDQ" for node in exported.graph.node)
    assert any(node.op_type == "TRT_FP4DynamicQuantize" for node in exported.graph.node)
    initializer_dtypes = {init.data_type for init in exported.graph.initializer}
    assert {onnx.TensorProto.FLOAT4E2M1, onnx.TensorProto.FLOAT8E4M3FN} <= initializer_dtypes

    # Verify butterfly Split outputs feed Add/Sub directly without FP16 round-trip casts.
    split_nodes = [node for node in exported.graph.node if node.op_type == "Split"]
    assert split_nodes
    split_outputs = {out for node in split_nodes for out in node.output}
    split_consumers = [
        node for node in exported.graph.node if any(inp in split_outputs for inp in node.input)
    ]
    assert {node.op_type for node in split_consumers} == {"Add", "Sub"}

    # Verify the rotated input tensor flows from graph input to TRT_FP4DynamicQuantize.
    input_name = exported.graph.input[0].name
    dq_inputs = {
        node.input[0] for node in exported.graph.node if node.op_type == "TRT_FP4DynamicQuantize"
    }
    producers = {out: node for node in exported.graph.node for out in node.output}
    visited = set()
    stack = list(dq_inputs)
    reaches_input = False
    while stack:
        cur = stack.pop()
        if cur == input_name:
            reaches_input = True
            break
        if cur in visited or cur not in producers:
            continue
        visited.add(cur)
        stack.extend(producers[cur].input)
    assert reaches_input


@pytest.mark.parametrize("weight_scale", [1.0, 1e-6])
def test_helper_rejects_clipped_rotated_nvfp4_amax(
    fail_dynamo_capture, block_quant_export_only, weight_scale
):
    from modelopt.torch.quantization.utils import is_torch_export_mode

    inputs = (torch.randn(2, 32),)
    cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    for entry in cfg["quant_cfg"]:
        if entry["quantizer_name"] == "*weight_quantizer":
            entry["cfg"]["rotate"] = True

    linear = nn.Linear(32, 32).eval()
    with torch.no_grad():
        linear.weight.mul_(weight_scale)
    model = _quantize(linear, inputs, cfg)
    model.weight_quantizer._amax.mul_(0.5)

    assert not is_torch_export_mode()
    with pytest.raises(ValueError, match="NVFP4 amax that differs"):
        get_onnx_bytes_and_metadata(model, inputs, dynamo_export=True)
    assert not is_torch_export_mode()


def test_helper_rejects_rotate_back_nvfp4_weight(fail_dynamo_capture, block_quant_export_only):
    inputs = (torch.randn(2, 32),)
    cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    for entry in cfg["quant_cfg"]:
        if entry["quantizer_name"] == "*weight_quantizer":
            entry["cfg"]["rotate"] = {"enable": True, "mode": "rotate_back"}

    model = _quantize(nn.Linear(32, 32).eval(), inputs, cfg)

    with pytest.raises(NotImplementedError, match="rotate_back"):
        get_onnx_bytes_and_metadata(model, inputs, dynamo_export=True)
