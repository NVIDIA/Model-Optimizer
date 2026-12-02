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

import tempfile
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from modelopt.onnx import trt_utils
from modelopt.onnx.quantization import ort_utils, quantize


@pytest.fixture
def unavailable_tensorrt(monkeypatch):
    # Exercise the real loader and inspector without requiring CUDA on the CPU CI runner.
    trt = Mock()
    trt.Builder.side_effect = TypeError("pybind11::init(): factory function returned nullptr")
    trt.get_plugin_registry.return_value.all_creators = []
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", True)
    monkeypatch.setattr(trt_utils, "trt", trt, raising=False)
    monkeypatch.setattr(trt_utils.platform, "system", lambda: "Linux")
    return trt


def _save_model(
    tmp_path,
    op_type="MatMul",
    domain="",
    opset=13,
    extra_opset_imports=(),
    nested=False,
    external=False,
):
    node = helper.make_node(op_type, ["x", "weight"], ["y"], domain=domain, name="operation")
    shape = ["batch", 4]
    output = helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)
    if nested:
        # The constant condition selects the standard branch. The other branch still needs inspection.
        then_branch = helper.make_graph(
            [helper.make_node("MatMul", ["x", "weight"], ["y"])], "standard_branch", [], [output]
        )
        else_branch = helper.make_graph([node], "alternate_branch", [], [output])
        node = helper.make_node(
            "If", ["condition"], ["y"], then_branch=then_branch, else_branch=else_branch
        )
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)]
    weight = numpy_helper.from_array(np.eye(4, dtype=np.float32), "weight")
    initializers = [weight]
    if nested:
        initializers.append(numpy_helper.from_array(np.array(True), "condition"))
    graph = helper.make_graph([node], "cpu_only", inputs, [output], initializer=initializers)
    if domain == "ai.onnx" and not nested:
        imports = [helper.make_opsetid("ai.onnx", opset)]
    else:
        imports = [helper.make_opsetid("", opset)]
        if domain:
            imports.append(helper.make_opsetid(domain, opset if domain == "ai.onnx" else 1))
    imports.extend(helper.make_opsetid(dom, ver) for dom, ver in extra_opset_imports)
    model = helper.make_model(graph, opset_imports=imports, ir_version=10)
    path = tmp_path / "model.onnx"
    onnx.save_model(
        model,
        path,
        save_as_external_data=external,
        all_tensors_to_one_file=True,
        location="weights.data",
        size_threshold=0,
    )
    return path


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("override_shapes", [None, "x:2x4"])
@pytest.mark.parametrize("builder_error", [TypeError, RuntimeError])
def test_load_onnx_model_without_cuda(
    tmp_path, unavailable_tensorrt, external, override_shapes, builder_error
):
    unavailable_tensorrt.Builder.side_effect = builder_error("CUDA initialization failed")
    path = _save_model(tmp_path, external=external)
    loaded, has_custom, custom_ops, _, uses_external = trt_utils.load_onnx_model(
        str(path), override_shapes=override_shapes, use_external_data_format=external
    )

    assert not has_custom and not custom_ops
    assert uses_external == external
    session = ort.InferenceSession(loaded.SerializeToString(), providers=["CPUExecutionProvider"])
    values = np.arange(8, dtype=np.float32).reshape(2, 4)
    np.testing.assert_array_equal(session.run(None, {"x": values})[0], values)
    if override_shapes:
        assert loaded.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 2


@pytest.mark.parametrize(
    ("op_type", "domain", "since_version", "opset", "extra_opsets"),
    [
        ("IdentityConv", "", 1, 13, ()),
        ("IdentityConv", "test.plugins", 1, 13, ()),
        # Caller-registered schema reusing a built-in ONNX op name between native versions 9 and 13.
        ("MatMul", "", 12, 12, ()),
        # Conflicting ai.onnx alias import must not mask a default-domain custom schema at opset 12.
        ("MatMul", "", 12, 12, (("ai.onnx", 13),)),
        # Caller-registered schema under the literal ai.onnx domain must be queried before normalizing.
        ("MatMul", "ai.onnx", 13, 13, ()),
    ],
)
@pytest.mark.parametrize("nested", [False, True], ids=["top-level", "inactive-if-branch"])
def test_load_onnx_model_rejects_registered_plugin(
    tmp_path, unavailable_tensorrt, op_type, domain, since_version, opset, extra_opsets, nested
):
    parameter = onnx.defs.OpSchema.FormalParameter
    schema = onnx.defs.OpSchema(
        op_type,
        domain,
        since_version,
        inputs=[parameter("X", "T"), parameter("W", "T")],
        outputs=[parameter("Y", "T")],
        type_constraints=[("T", ["tensor(float)"], "")],
    )
    onnx.defs.register_schema(schema)
    try:
        path = _save_model(
            tmp_path,
            op_type=op_type,
            domain=domain,
            opset=opset,
            extra_opset_imports=extra_opsets,
            nested=nested,
        )
        onnx.checker.check_model(str(path), check_custom_domain=True)
        with pytest.raises(trt_utils._TensorRTUnavailableError):
            trt_utils.load_onnx_model(str(path))
    finally:
        onnx.defs.deregister_schema(schema.name, schema.since_version, schema.domain)


def test_has_only_standard_onnx_ops_rejects_unregistered_ai_onnx_and_local_functions():
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"], domain="ai.onnx")],
        "unregistered_alias",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
        [numpy_helper.from_array(np.eye(4, dtype=np.float32), "w")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("ai.onnx", 13)], ir_version=10
    )
    assert not trt_utils._has_only_standard_onnx_ops(model)

    fn = helper.make_function(
        "local.fn",
        "IdentityFn",
        ["x"],
        ["y"],
        [helper.make_node("Identity", ["x"], ["y"])],
        opset_imports=[helper.make_opsetid("", 14)],
    )
    fn_model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "with_local_function",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
        ),
        opset_imports=[helper.make_opsetid("", 14), helper.make_opsetid("local.fn", 1)],
        functions=[fn],
        ir_version=10,
    )
    assert not trt_utils._has_only_standard_onnx_ops(fn_model)


def test_load_onnx_model_rejects_same_version_replaced_schema(tmp_path, unavailable_tensorrt):
    graph = helper.make_graph(
        [helper.make_node("Softmax", ["x"], ["y"], name="softmax")],
        "softmax_default_axis",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
    )
    path = tmp_path / "softmax.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10), path
    )

    # First verify native Softmax (with axis omitted) succeeds via the CPU fallback.
    loaded, has_custom, custom_ops, _, _ = trt_utils.load_onnx_model(str(path))
    assert not has_custom and not custom_ops
    session = ort.InferenceSession(loaded.SerializeToString(), providers=["CPUExecutionProvider"])
    values = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]], dtype=np.float32)
    actual = session.run(None, {"x": values})[0]
    expected = np.exp(values) / np.exp(values).sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)

    native = onnx.defs.get_schema("Softmax", 13, "")
    parameter = onnx.defs.OpSchema.FormalParameter
    axis_attr = onnx.defs.OpSchema.Attribute(
        "axis", helper.make_attribute("axis", 0), "Default axis changed from -1 to 0."
    )
    replacement = onnx.defs.OpSchema(
        "Softmax",
        "",
        13,
        inputs=[parameter("input", "T")],
        outputs=[parameter("output", "T")],
        type_constraints=[
            (tc.type_param_str, list(tc.allowed_type_strs), "") for tc in native.type_constraints
        ],
        attributes=[axis_attr],
    )
    onnx.defs.deregister_schema("Softmax", 13, "")
    onnx.defs.register_schema(replacement)
    try:
        onnx.checker.check_model(str(path))
        with pytest.raises(trt_utils._TensorRTUnavailableError):
            trt_utils.load_onnx_model(str(path))
    finally:
        onnx.defs.deregister_schema("Softmax", 13, "")
        onnx.defs.register_schema(native)


@pytest.mark.parametrize(
    ("op_type", "trt_plugins"),
    [
        ("IdentityConv", None),
        ("MatMul", []),
        ("MatMul", ["plugin.so"]),
    ],
)
def test_load_onnx_model_requires_tensorrt_for_plugins(
    tmp_path, unavailable_tensorrt, op_type, trt_plugins
):
    path = _save_model(tmp_path, op_type=op_type)
    with pytest.raises(trt_utils._TensorRTUnavailableError):
        trt_utils.load_onnx_model(str(path), trt_plugins=trt_plugins)


def test_load_onnx_model_preserves_parser_failure(tmp_path, unavailable_tensorrt):
    path = _save_model(tmp_path)
    unavailable_tensorrt.Builder.side_effect = None
    unavailable_tensorrt.OnnxParser.return_value.parse_from_file.return_value = False
    unavailable_tensorrt.OnnxParser.return_value.num_errors = 0
    with pytest.raises(Exception, match="Failed to parse ONNX file"):
        trt_utils.load_onnx_model(str(path))


def test_cpu_quantization_without_cuda(tmp_path, unavailable_tensorrt, monkeypatch):
    # Simulate an image where CUDA/TensorRT libraries exist on disk so _prepare_ep_list would
    # otherwise include GPU EPs unless quantize() narrows the mixed list to CPU after builder failure.
    monkeypatch.setattr(ort_utils, "_check_for_libcudnn", lambda: True)
    monkeypatch.setattr(ort_utils, "_check_for_tensorrt", lambda min_version=None: True)
    real_session = ort.InferenceSession
    seen_providers = []

    def tracking_session(*args, **kwargs):
        seen_providers.append(list(kwargs.get("providers") or []))
        return real_session(*args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", tracking_session)

    rng = np.random.default_rng(6975097)
    weights = rng.normal(size=(16, 16)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "weight"], ["y"], name="operation")],
        "cpu_quantization",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 16])],
        initializer=[numpy_helper.from_array(weights, "weight")],
    )
    path = tmp_path / "model.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10), path
    )
    output = tmp_path / "quantized.onnx"
    quantize(
        str(path),
        calibration_data=rng.normal(size=(128, 16)).astype(np.float32),
        calibration_method="max",
        calibration_eps=["cpu", "cuda:0", "trt"],
        input_shapes_profile=[
            {},
            {"trt_profile_min_shapes": "x:2x16"},
            {"trt_profile_min_shapes": "x:2x16"},
        ],
        nodes_to_quantize=["operation"],
        high_precision_dtype="fp32",
        output_path=str(output),
    )
    assert seen_providers and all(
        [ep[0] if isinstance(ep, tuple) else ep for ep in p] == ["CPUExecutionProvider"]
        for p in seen_providers
    )
    model = onnx.load(output)
    onnx.checker.check_model(model)
    assert {"QuantizeLinear", "DequantizeLinear"} <= {node.op_type for node in model.graph.node}
    session = real_session(str(output), providers=["CPUExecutionProvider"])
    values = rng.normal(size=(2, 16)).astype(np.float32)
    actual = session.run(None, {"x": values})[0]
    expected = values @ weights
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert np.isfinite(actual).all()
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.1


@pytest.mark.parametrize("calibration_eps", [["trt"], ["cuda:0"]])
def test_quantize_without_cpu_ep_propagates_builder_failure(
    tmp_path, unavailable_tensorrt, monkeypatch, calibration_eps
):
    path = _save_model(tmp_path, op_type="MatMul", opset=19)
    path_static = tmp_path / "static.onnx"
    model = onnx.load(path)
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 2
    onnx.save(model, path_static)

    def fail_if_session_created(*args, **kwargs):
        raise AssertionError(
            "ORT InferenceSession must not be created when CPU EP was not requested"
        )

    monkeypatch.setattr(ort, "InferenceSession", fail_if_session_created)
    output = tmp_path / "quantized.onnx"
    with pytest.raises(trt_utils._TensorRTUnavailableError):
        quantize(
            str(path_static),
            calibration_data=np.ones((2, 4), dtype=np.float32),
            calibration_method="max",
            calibration_eps=calibration_eps,
            output_path=str(output),
        )
    assert not output.exists()


@pytest.mark.parametrize(
    ("since_version", "high_precision_dtype"),
    [
        # Selected during _preprocess_onnx() opset 13 -> 19 upgrade before calibration.
        (19, "fp32"),
        # Selected during post-calibration BF16 AutoCast opset 19 -> 22 upgrade before export.
        (22, "bf16"),
    ],
)
def test_cpu_quantization_rejects_opset_upgraded_registered_schema(
    tmp_path, unavailable_tensorrt, monkeypatch, since_version, high_precision_dtype
):
    real_mkstemp = tempfile.mkstemp
    created_mkstemp_paths: list[Path] = []

    def tracking_mkstemp(*args, **kwargs):
        fd, p = real_mkstemp(*args, **kwargs)
        created_mkstemp_paths.append(Path(p))
        return fd, p

    monkeypatch.setattr(tempfile, "mkstemp", tracking_mkstemp)

    graph = helper.make_graph(
        [helper.make_node("Gemm", ["x", "weight"], ["y"], name="gemm")],
        "gemm_opset13",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 16])],
        initializer=[numpy_helper.from_array(np.eye(16, dtype=np.float32), "weight")],
    )
    path = tmp_path / "model.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10), path
    )

    native_gemm = onnx.defs.get_schema("Gemm", 13, "")
    parameter = onnx.defs.OpSchema.FormalParameter
    custom_gemm = onnx.defs.OpSchema(
        "Gemm",
        "",
        since_version,
        inputs=[
            parameter("A", "T"),
            parameter("B", "T"),
            parameter("C", "T", param_option=onnx.defs.OpSchema.FormalParameterOption.Optional),
        ],
        outputs=[parameter("Y", "T")],
        type_constraints=[
            (tc.type_param_str, list(tc.allowed_type_strs), "")
            for tc in native_gemm.type_constraints
        ],
        attributes=[
            onnx.defs.OpSchema.Attribute("alpha", helper.make_attribute("alpha", 2.0), "alpha"),
            onnx.defs.OpSchema.Attribute("beta", helper.make_attribute("beta", 1.0), "beta"),
            onnx.defs.OpSchema.Attribute("transA", helper.make_attribute("transA", 0), "transA"),
            onnx.defs.OpSchema.Attribute("transB", helper.make_attribute("transB", 0), "transB"),
        ],
    )
    onnx.defs.register_schema(custom_gemm)
    output = tmp_path / "quantized.onnx"
    try:
        # At source opset 13, Gemm still resolves to native Gemm v13.
        _, has_custom, custom_ops, _, _ = trt_utils.load_onnx_model(str(path))
        assert not has_custom and not custom_ops

        with pytest.raises(trt_utils._TensorRTUnavailableError):
            quantize(
                str(path),
                calibration_data=np.ones((4, 16), dtype=np.float32),
                calibration_method="max",
                calibration_eps=["trt", "cpu"],
                nodes_to_quantize=["gemm"],
                high_precision_dtype=high_precision_dtype,
                use_external_data_format=(since_version == 22),
                output_path=str(output),
            )
        assert not output.exists()
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
            ["model.onnx", "model.onnx_data"]
            if (tmp_path / "model.onnx_data").exists()
            else ["model.onnx"]
        )
        assert all(not p.exists() and not Path(f"{p}.data").exists() for p in created_mkstemp_paths)
    finally:
        onnx.defs.deregister_schema("Gemm", since_version, "")


def test_get_custom_layers_without_tensorrt_says_how_to_remediate(monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)

    with pytest.raises(ImportError, match="Install or repair"):
        trt_utils.get_custom_layers("model.onnx", [])
