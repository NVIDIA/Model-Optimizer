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

import copy
import json
import tempfile
from contextlib import nullcontext

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn
from _test_utils.torch.deploy.lib_test_models import BaseDeployModel, get_deploy_models
from onnx.reference import ReferenceEvaluator

import modelopt.torch.quantization as mtq
from modelopt.onnx.utils import get_batch_size_from_bytes, validate_batch_size
from modelopt.torch._deploy.utils import (
    OnnxBytes,
    flatten_tree,
    generate_onnx_input,
    get_onnx_bytes_and_metadata,
)
from modelopt.torch._deploy.utils.torch_onnx import _to_expected_onnx_type, is_int4_quantized
from modelopt.torch.utils import standardize_model_args, unflatten_tree

deploy_benchmark_all = get_deploy_models()
deploy_benchmark_dynamo = get_deploy_models(dynamic_control_flow=False)

# `torch.onnx.export(dynamo=True)` is expensive (~1.5s/export), so the dynamo matrix is
# trimmed to representatives that cover each distinct input/output container shape plus
# the compile-failure path. Full structural and numeric-type coverage still runs in the
# (cheap) non-dynamo ``test_onnx_export_and_inputs`` below.
_DYNAMO_REPRESENTATIVE_MODELS = {
    "TensorModel",  # plain single tensor
    "ListMultiModel",  # list of tensors (arg flattening)
    "ListDictModel",  # mixed list + dict nesting
    "NestedModel",  # deeply nested inputs
    "DictMultiModel",  # dict inputs
    "ArgsKwargsModel1",  # args + kwargs (success)
    "ArgsKwargsModel2",  # args + kwargs (compile_fail path)
    "TwoOutModel",  # multiple outputs
    "NestedOutModel",  # nested outputs
}
deploy_benchmark_dynamo = {
    k: v for k, v in deploy_benchmark_dynamo.items() if k in _DYNAMO_REPRESENTATIVE_MODELS
}


# Weight-only FP8 leaves input quantizers disabled at their default INT8 width.
_FP8_WEIGHT_ONLY_CFG = {
    "quant_cfg": [
        {"quantizer_name": "*", "enable": False},
        {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": (4, 3), "axis": None}},
    ],
    "algorithm": "max",
}


class _FP8ModelWithBuffer(nn.Sequential):
    fp32_buffer: torch.Tensor

    def forward(self, inputs):
        return super().forward(inputs) + self.fp32_buffer


class _PythonScalarArgs(nn.Module):
    def forward(self, x, flag: bool = True, count: int = 2, scale: float = 1.5):
        return x * scale + count if flag else x / scale - count


class _LeadingPythonScalarArgs(nn.Module):
    def forward(self, flag: bool, x):
        return x + 1 if flag else x - 1


class _InterleavedPythonScalarArgs(nn.Module):
    def forward(self, flag: bool, x, count: int, y, scale: float):
        return x + y * scale + count if flag else x - y * scale - count


def _make_fp8_model(source_dtype, kind="fp8"):
    if kind == "format":
        model = nn.Sequential(*(nn.Linear(128, 128, bias=False) for _ in range(2)))
        sample_input = torch.ones(1, 128, dtype=source_dtype)
        config = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
        config["quant_cfg"].extend(
            [
                {
                    "quantizer_name": "1.weight_quantizer",
                    "cfg": {"num_bits": 4, "block_sizes": {-1: 128, "type": "static"}},
                },
                {"quantizer_name": "1.input_quantizer", "enable": False},
            ]
        )
    else:
        model = _FP8ModelWithBuffer(
            nn.Conv2d(1, 1, 1, bias=False),
            nn.Flatten(),
            nn.Linear(4, 4, bias=False),
        )
        sample_input = torch.ones(1, 1, 2, 2, dtype=source_dtype)
        config = mtq.FP8_DEFAULT_CFG
    model = model.eval().to(source_dtype)
    if kind != "format":
        model.register_buffer("fp32_buffer", torch.ones(4))
        if kind == "parameters":
            model.register_parameter("unused_fp32_parameter", nn.Parameter(torch.ones(1)))
    quantized_model = mtq.quantize(
        model,
        config,
        forward_loop=lambda quantized_model: quantized_model(sample_input),
    )
    if kind != "format":
        # Keep calibration nonzero while exercising Conv scale underflow during export.
        with torch.no_grad():
            quantized_model[0].weight.fill_(1e-38 if source_dtype == torch.bfloat16 else 1.0)
    return quantized_model, sample_input


def _export_fp8_model(source_dtype, weights_dtype):
    model, sample_input = _make_fp8_model(source_dtype)
    onnx_bytes, _ = get_onnx_bytes_and_metadata(
        model,
        (sample_input,),
        weights_dtype=weights_dtype,
        onnx_opset=23,
    )
    onnx_bytes_obj = OnnxBytes.from_bytes(onnx_bytes)
    return onnx.load_model_from_string(onnx_bytes_obj.get_onnx_model_file_bytes())


@pytest.mark.parametrize(
    "model", deploy_benchmark_dynamo.values(), ids=deploy_benchmark_dynamo.keys()
)
def test_onnx_dynamo_export(skip_on_windows, model: BaseDeployModel):
    # One numeric type is enough here — numeric-type coverage is in test_onnx_export_and_inputs.
    model.get.active = 0
    model.get.set_default_counter()
    args = model.get_args()
    with pytest.raises(AssertionError) if model.compile_fail else nullcontext():
        onnx_bytes, _ = get_onnx_bytes_and_metadata(model, args, dynamo_export=True)
        model_bytes = OnnxBytes.from_bytes(onnx_bytes).get_onnx_model_file_bytes()

    if not model.compile_fail:
        exported = onnx.load_model_from_string(model_bytes)
        assert next(item.version for item in exported.opset_import if item.domain == "") == 23


@pytest.mark.parametrize("dynamo_export", [False, True])
def test_export_runs_in_eval_mode_and_restores_modes(dynamo_export):
    # Dynamo captures the current mode, and the reference forward would update BatchNorm statistics.
    model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Dropout(0.5)).train()
    model[0].eval()
    x = torch.randn(8, 4)
    with torch.no_grad():
        expected = copy.deepcopy(model).eval()(x)

    payload, _ = get_onnx_bytes_and_metadata(
        model, (x,), dynamo_export=dynamo_export, onnx_opset=23 if dynamo_export else None
    )
    exported = onnx.load_model_from_string(
        OnnxBytes.from_bytes(payload).get_onnx_model_file_bytes()
    )
    (actual,) = ReferenceEvaluator(exported).run(None, {exported.graph.input[0].name: x.numpy()})
    torch.testing.assert_close(torch.from_numpy(actual), expected)
    assert [module.training for module in model.modules()] == [True, False, True, True]


@pytest.mark.parametrize(
    ("model", "args", "input_names"),
    [
        (_PythonScalarArgs(), (torch.ones(1), False, 3, 2.5), ["x"]),
        (_LeadingPythonScalarArgs(), (True, torch.ones(1)), ["x"]),
        (
            _InterleavedPythonScalarArgs(),
            (False, torch.ones(1), 3, torch.full((1,), 2.0), 2.5),
            ["x", "y"],
        ),
    ],
    ids=["trailing", "leading", "interleaved"],
)
def test_onnx_export_explicit_python_scalars(model, args, input_names):
    model.eval()
    payload, metadata = get_onnx_bytes_and_metadata(
        model,
        args,
        dynamo_export=True,
        onnx_opset=23,
    )
    exported = onnx.load_model_from_string(
        OnnxBytes.from_bytes(payload).get_onnx_model_file_bytes()
    )

    onnx.checker.check_model(exported)
    assert [value.name for value in exported.graph.input] == input_names
    assert metadata["input_none_names"] == []
    assert len(metadata["input_tree_spec"].names) == len(args)

    inference_args = tuple(
        value + 2 if isinstance(value, torch.Tensor) else value for value in args
    )
    inputs = generate_onnx_input(metadata, inference_args)
    assert list(inputs) == input_names
    # Older supported ORT builds reject Dynamo's opset 23.
    session = ReferenceEvaluator(exported)
    actual = session.run(None, {name: value.numpy() for name, value in inputs.items()})[0]
    torch.testing.assert_close(torch.from_numpy(actual), model(*inference_args))

    # The graph holds the export-time scalars, so a different one must not run silently.
    changed_args = list(inference_args)
    index = next(i for i, value in enumerate(args) if not isinstance(value, torch.Tensor))
    changed_args[index] = not args[index] if isinstance(args[index], bool) else args[index] + 1
    with pytest.raises(ValueError, match="exported as the constant"):
        generate_onnx_input(metadata, tuple(changed_args))


class _NestedPythonScalarArgs(nn.Module):
    def forward(self, x, options):
        return x * options["a"]["scale"] + options["b"]["scale"]


def test_ignore_nesting_checks_constants_by_full_name():
    # Both leaves end in "scale"; dropping the nesting must not compare one against the other.
    args = (torch.ones(1), {"options": {"a": {"scale": 2}, "b": {"scale": 3}}})
    _, metadata = get_onnx_bytes_and_metadata(
        _NestedPythonScalarArgs().eval(), args, dynamo_export=True, onnx_opset=23
    )
    assert list(generate_onnx_input(metadata, args, ignore_nesting=True)) == ["x"]


class _ScaleArg(nn.Module):
    def forward(self, x, scale=1.0):
        return x * scale.abs()  # Loading tensorizes the sample scalar, as legacy export does.


def test_load_only_keeps_graph_scalar_inputs_variable(tmp_path):
    # A loaded graph may take the scalar as an input; the loader's sample is not a capture.
    values = [onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, [1]) for n in "xs"]
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [onnx.helper.make_node("Mul", ["x", "s"], ["out"])],
            "load_only",
            values,
            [onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1])],
        ),
        opset_imports=[onnx.helper.make_opsetid("", 20)],
    )
    model.graph.input[1].name = model.graph.node[0].input[1] = "scale"
    model_path = tmp_path / "scale.onnx"
    onnx.save(model, model_path)

    _, metadata = get_onnx_bytes_and_metadata(
        _ScaleArg(), (torch.ones(1), 2.0), onnx_load_path=str(model_path), dynamo_export=True
    )
    inputs = generate_onnx_input(metadata, (torch.ones(1), 3.0))
    assert inputs["scale"].item() == 3.0


def test_legacy_export_default_opset_remains_20():
    payload, _ = get_onnx_bytes_and_metadata(nn.Identity(), (torch.ones(1),))
    exported = onnx.load_model_from_string(
        OnnxBytes.from_bytes(payload).get_onnx_model_file_bytes()
    )

    assert next(item.version for item in exported.opset_import if item.domain == "") == 20


@pytest.mark.parametrize("enabled_int4_layer", [None, 0, 1])
def test_is_int4_quantized_ignores_disabled_and_fp8_weights(enabled_int4_layer):
    # Only enabled INT4 weights count; the CLI's TensorRT guard relies on this for mixed recipes.
    model = nn.Sequential(*(nn.Linear(128, 128) for _ in range(3))).eval()
    inputs = torch.randn(1, 128)
    config = copy.deepcopy(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    config["quant_cfg"].append(
        {"quantizer_name": "2.weight_quantizer", "cfg": {"num_bits": (4, 3), "block_sizes": None}}
    )
    model = mtq.quantize(model, config, forward_loop=lambda candidate: candidate(inputs))
    for index in range(2):
        if index != enabled_int4_layer:
            model[index].weight_quantizer.disable()

    assert is_int4_quantized(model) == (enabled_int4_layer is not None)


def test_load_only_ignores_export_options(tmp_path):
    value = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1])
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [onnx.helper.make_node("Identity", ["x"], ["out"])],
            "load_only",
            [value],
            [onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1])],
        ),
        opset_imports=[onnx.helper.make_opsetid("", 20)],
    )
    model_path = tmp_path / "load_only.onnx"
    onnx.save(model, model_path)

    payload, _ = get_onnx_bytes_and_metadata(
        nn.Identity(),
        (torch.ones(1),),
        onnx_load_path=str(model_path),
        dynamo_export=True,
        onnx_opset=20,
        dynamic_axes={"x": {0: "batch"}},
    )

    loaded = onnx.load_model_from_string(OnnxBytes.from_bytes(payload).get_onnx_model_file_bytes())
    assert next(item.version for item in loaded.opset_import if item.domain == "") == 20


@pytest.mark.parametrize("model", deploy_benchmark_all.values(), ids=deploy_benchmark_all.keys())
def test_onnx_export_and_inputs(model: BaseDeployModel):
    # try it for all potential numeric types
    for active in range(model.get.num_choices):
        # retrieve args
        model.get.active = active
        model.get.set_default_counter()
        args = model.get_args()

        with pytest.raises(AssertionError) if model.compile_fail else nullcontext():
            onnx_bytes, metadata = get_onnx_bytes_and_metadata(model, args)
            onnx_bytes_obj = OnnxBytes.from_bytes(onnx_bytes)
            onnx_bytes = onnx_bytes_obj.onnx_model[f"{onnx_bytes_obj.model_name}.onnx"]

        if model.compile_fail:
            continue

        assert onnx_bytes != b""
        assert onnx.load_model_from_string(onnx_bytes)

        # check correct naming assignment of ops by running a onnx inference session
        ort_session = ort.InferenceSession(onnx_bytes)
        ort_inputs = [inp.name for inp in ort_session.get_inputs()]

        print(ort_session)

        # NOTE: for dict inputs the order is determined by the order of the keys!
        # So if we change the order of the keys in the input this check might fail
        assert ort_inputs == model.onnx_input_names()

        # check correct naming assignments of outputs
        ort_outputs = [out.name for out in ort_session.get_outputs()]
        assert ort_outputs == model.onnx_output_names()

        # check correct output structure
        assert json.dumps(metadata["output_tree_spec"].spec) == json.dumps(model.output_spec())

        if not model.check_input_option(active):
            continue

        # run inference in ORT session with hand-generated input
        model.get.set_default_counter()
        out_ort_flat = ort_session.run(None, {k: np.asarray(model.get()) for k in ort_inputs})

        # run inference with torch model and flatten them
        out_torch = model(*standardize_model_args(model, args))
        out_torch_flat, out_torch_tree_spec = flatten_tree(out_torch)

        # making sure we have pytorch output type as expected ...
        out_torch_flat = [_to_expected_onnx_type(x) for x in out_torch_flat]

        print(out_ort_flat, out_torch_flat)

        # compare flat ORT and torch results
        assert all(
            torch.allclose(ot, torch.from_numpy(oo).to(ot))
            for ot, oo in zip(out_torch_flat, out_ort_flat)
        )

        # run inference with properly generated onnx inputs and fill data structure
        inputs_generated = generate_onnx_input(metadata, args)

        if model.invalid_device_input:
            continue

        inputs_generated = {k: v.cpu().numpy() for k, v in inputs_generated.items()}
        out_ort2 = unflatten_tree(ort_session.run(None, inputs_generated), out_torch_tree_spec)

        # now flatten both and compare
        out_ort2_flat, _ = flatten_tree(out_ort2)
        print(out_torch_flat, out_ort2_flat)
        assert all(
            torch.allclose(ot, torch.from_numpy(oo).to(ot))
            for ot, oo in zip(out_torch_flat, out_ort2_flat)
        )


@pytest.mark.parametrize(
    ("source_dtype", "weights_dtype"),
    [(torch.float32, "fp32"), (torch.float32, "fp16"), (torch.float16, "fp16")],
    ids=["fp32", "fp32-to-fp16", "fp16-source"],
)
@pytest.mark.parametrize("excluded_conv", [False, True])
def test_dynamo_fp8_conv_preserves_calibration_and_exclusions(
    source_dtype, weights_dtype, excluded_conv
):
    inputs = torch.ones(1, 3, 2, 2, dtype=source_dtype)
    model = (
        nn.Sequential(
            nn.Conv2d(3, 4, 1, bias=False),
            *([nn.Conv2d(4, 4, 1, bias=False)] if excluded_conv else []),
        )
        .eval()
        .to(source_dtype)
    )
    with torch.no_grad():
        for conv in model:
            conv.weight.fill_(1.0)
    model = mtq.quantize(
        model, _FP8_WEIGHT_ONLY_CFG, forward_loop=lambda candidate: candidate(inputs)
    )
    model[0].weight_quantizer._amax.fill_(0.5)
    if excluded_conv:
        model[1].weight_quantizer.disable()
    expected = model(inputs)

    payload, metadata = get_onnx_bytes_and_metadata(
        model, (inputs,), dynamo_export=True, weights_dtype=weights_dtype
    )
    exported = onnx.load_model_from_string(
        OnnxBytes.from_bytes(payload).get_onnx_model_file_bytes()
    )
    onnx.checker.check_model(exported, full_check=True)
    initializers = {tensor.name: tensor for tensor in exported.graph.initializer}
    producers = {output: node for node in exported.graph.node for output in node.output}
    convs = [node for node in exported.graph.node if node.op_type == "Conv"]
    weight_dq = producers[convs[0].input[1]]
    if weights_dtype == "fp16":
        assert weight_dq.op_type == "Cast"
        assert (
            next(attr.i for attr in weight_dq.attribute if attr.name == "to")
            == onnx.TensorProto.FLOAT16
        )
        weight_dq = producers[weight_dq.input[0]]
    assert (weight_dq.domain, weight_dq.op_type) == ("", "DequantizeLinear")
    packed = initializers[weight_dq.input[0]]
    assert packed.data_type == onnx.TensorProto.FLOAT8E4M3FN
    assert np.isfinite(onnx.numpy_helper.to_array(packed).astype(np.float32)).all()
    scale = onnx.numpy_helper.to_array(initializers[weight_dq.input[1]])
    np.testing.assert_allclose(scale, 0.5 / 448, rtol=1e-3)
    if excluded_conv:
        excluded_weight = initializers[convs[1].input[1]]
        assert excluded_weight.data_type == (
            onnx.TensorProto.FLOAT16 if weights_dtype == "fp16" else onnx.TensorProto.FLOAT
        )
        np.testing.assert_array_equal(onnx.numpy_helper.to_array(excluded_weight), 1.0)

    generated = {
        name: tensor.numpy() for name, tensor in generate_onnx_input(metadata, (inputs,)).items()
    }
    actual = ReferenceEvaluator(exported).run(None, generated)[0]
    torch.testing.assert_close(
        torch.from_numpy(actual).to(expected), expected, rtol=1e-3, atol=1e-3
    )


class _UnusedConvBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.unused = nn.Conv2d(3, 4, 1, bias=False)
        self.live = nn.Conv2d(3, 4, 1, bias=False)

    def forward(self, inputs):
        return self.live(inputs)


def test_legacy_export_keeps_excluded_conv_beside_weight_only_fp8_conv():
    # Legacy packing quantizes every Conv weight, so weight-only FP8 must not select it. Disabling
    # FP8 inputs keeps their (4, 3) width, unlike ``_FP8_WEIGHT_ONLY_CFG``.
    inputs = torch.randn(1, 3, 2, 2)
    model = mtq.quantize(
        _UnusedConvBranch().eval(),
        mtq.FP8_DEFAULT_CFG,
        forward_loop=lambda candidate: candidate(inputs),
    )
    for quantizer in (
        model.unused.input_quantizer,
        model.live.input_quantizer,
        model.live.weight_quantizer,
    ):
        quantizer.disable()

    payload, _ = get_onnx_bytes_and_metadata(model, (inputs,))
    exported = onnx.load_model_from_string(
        OnnxBytes.from_bytes(payload).get_onnx_model_file_bytes()
    )
    initializers = {tensor.name: tensor for tensor in exported.graph.initializer}
    (conv,) = [node for node in exported.graph.node if node.op_type == "Conv"]
    weight = initializers.get(conv.input[1])
    assert weight is not None and weight.data_type == onnx.TensorProto.FLOAT


@pytest.mark.parametrize(
    ("source_dtype", "weights_dtype", "expected_onnx_dtype"),
    [
        (torch.bfloat16, "bf16", onnx.TensorProto.BFLOAT16),
        (torch.float32, "fp16", onnx.TensorProto.FLOAT16),
    ],
    ids=["bf16-weight-focused-buffer", "fp32-to-fp16"],
)
def test_fp8_export_with_supported_weights_dtype(source_dtype, weights_dtype, expected_onnx_dtype):
    exported_model = _export_fp8_model(source_dtype, weights_dtype)

    onnx.checker.check_model(exported_model, full_check=True)
    assert {"TRT_FP8QuantizeLinear", "TRT_FP8DequantizeLinear"}.isdisjoint(
        node.op_type for node in exported_model.graph.node
    )
    initializer_by_name = {
        initializer.name: initializer for initializer in exported_model.graph.initializer
    }
    fp8_weight_dq_nodes = [
        node
        for node in exported_model.graph.node
        if node.op_type == "DequantizeLinear"
        and node.input[0] in initializer_by_name
        and initializer_by_name[node.input[0]].data_type == onnx.TensorProto.FLOAT8E4M3FN
    ]
    assert len(fp8_weight_dq_nodes) == 2
    for node in fp8_weight_dq_nodes:
        assert initializer_by_name[node.input[1]].data_type == expected_onnx_dtype
        assert {0x7F, 0xFF}.isdisjoint(initializer_by_name[node.input[0]].raw_data)
    assert all(
        value.type.tensor_type.elem_type == expected_onnx_dtype
        for value in exported_model.graph.input
    )
    expected_output_dtype = (
        onnx.TensorProto.FLOAT if weights_dtype == "bf16" else expected_onnx_dtype
    )
    assert all(
        value.type.tensor_type.elem_type == expected_output_dtype
        for value in exported_model.graph.output
    )
    if weights_dtype == "bf16":
        fp32_buffer = next(
            initializer
            for initializer in exported_model.graph.initializer
            if initializer.name.endswith("fp32_buffer")
        )
        assert fp32_buffer.data_type == onnx.TensorProto.FLOAT
        assert any(
            node.op_type == "Add" and fp32_buffer.name in node.input
            for node in exported_model.graph.node
        )


@pytest.mark.parametrize(
    ("kind", "source_dtype", "weights_dtype", "error"),
    [
        ("fp8", torch.float32, "bf16", "torch.float32"),
        ("fp8", torch.bfloat16, "fp16", "torch.bfloat16"),
        ("parameters", torch.bfloat16, "bf16", "torch.bfloat16, torch.float32"),
        ("format", torch.bfloat16, "bf16", "torch.bfloat16"),
    ],
    ids=["fp32-to-bf16", "bf16-to-fp16", "mixed-parameters", "mixed-format"],
)
def test_fp8_export_rejects_unsupported_dtype_conversion(
    kind, source_dtype, weights_dtype, error, monkeypatch, tmp_path
):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    model, sample_input = _make_fp8_model(source_dtype, kind)
    with pytest.raises(
        ValueError,
        match=rf"Converting .* to {weights_dtype.upper()}.*source parameter dtypes: {error}",
    ):
        get_onnx_bytes_and_metadata(
            model,
            (sample_input,),
            weights_dtype=weights_dtype,
            onnx_opset=23,
        )
    assert not any(tmp_path.iterdir())


class SingleArgModel(nn.Module):
    def forward(self, x: torch.Tensor):
        return torch.add(x, x) - x


class DoubleArgModel(nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor):
        return torch.add(x, y) - x


@pytest.mark.parametrize(
    ("model", "n_args", "batch_size"),
    [
        (SingleArgModel(), 1, 1),
        (SingleArgModel(), 1, 2),
        (DoubleArgModel(), 2, 1),
        (DoubleArgModel(), 2, 2),
    ],
)
def test_get_and_validate_batch_size(model, n_args, batch_size):
    inputs = (torch.randn([batch_size, 3, 32, 32]),) * n_args
    onnx_bytes, _ = get_onnx_bytes_and_metadata(model, inputs)
    onnx_bytes_obj = OnnxBytes.from_bytes(onnx_bytes)
    onnx_bytes = onnx_bytes_obj.onnx_model[f"{onnx_bytes_obj.model_name}.onnx"]

    assert validate_batch_size(onnx_bytes, batch_size)
    assert validate_batch_size(onnx_bytes, 3) is False

    assert batch_size == get_batch_size_from_bytes(onnx_bytes)
