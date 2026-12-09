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
    nested=False,
    external=False,
):
    node = helper.make_node(op_type, ["x", "weight"], ["y"], domain=domain, name="operation")
    shape = ["batch", 4]
    output = helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)
    if nested:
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
    imports = [helper.make_opsetid("", opset)]
    if domain and domain != "ai.onnx":
        imports.append(helper.make_opsetid(domain, 1))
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


def test_load_onnx_model_raises_without_cuda_by_default(tmp_path, unavailable_tensorrt):
    # Public load_onnx_model() retains its default error behavior when TensorRT cannot initialize.
    path = _save_model(tmp_path)
    with pytest.raises(trt_utils._TensorRTUnavailableError):
        trt_utils.load_onnx_model(str(path))


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("override_shapes", [None, "x:2x4"])
@pytest.mark.parametrize("builder_error", [TypeError, RuntimeError])
def test_internal_load_onnx_model_cpu_fallback(
    tmp_path, unavailable_tensorrt, external, override_shapes, builder_error
):
    unavailable_tensorrt.Builder.side_effect = builder_error("CUDA initialization failed")
    path = _save_model(tmp_path, external=external)
    loaded, has_custom, custom_ops, _, uses_external, trt_unavailable = trt_utils._load_onnx_model(
        str(path),
        override_shapes=override_shapes,
        use_external_data_format=external,
        allow_cpu_fallback=True,
    )

    assert trt_unavailable and not has_custom and not custom_ops
    assert uses_external == external
    session = ort.InferenceSession(loaded.SerializeToString(), providers=["CPUExecutionProvider"])
    values = np.arange(8, dtype=np.float32).reshape(2, 4)
    np.testing.assert_array_equal(session.run(None, {"x": values})[0], values)
    if override_shapes:
        assert loaded.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 2


def test_cpu_fallback_allows_simplified_layer_norm(tmp_path, unavailable_tensorrt):
    # ModelOpt registers default-domain SimplifiedLayerNormalization, which ORT runs on CPU.
    gamma = numpy_helper.from_array(np.ones((4,), dtype=np.float32), "gamma")
    graph = helper.make_graph(
        [
            helper.make_node(
                "SimplifiedLayerNormalization",
                ["x", "gamma"],
                ["y"],
                name="rmsnorm",
                axis=-1,
                epsilon=1e-5,
            )
        ],
        "rmsnorm_graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
        initializer=[gamma],
    )
    path = tmp_path / "rmsnorm.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), path
    )

    loaded, has_custom, custom_ops, _, _, trt_unavailable = trt_utils._load_onnx_model(
        str(path), allow_cpu_fallback=True
    )
    assert trt_unavailable and not has_custom and not custom_ops
    session = ort.InferenceSession(loaded.SerializeToString(), providers=["CPUExecutionProvider"])
    values = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0]], dtype=np.float32)
    out = session.run(None, {"x": values})[0]
    expected = values / np.sqrt(np.mean(values**2, axis=-1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("nested", [False, True], ids=["top-level", "inactive-if-branch"])
def test_cpu_fallback_rejects_custom_domain_ops(tmp_path, unavailable_tensorrt, nested):
    parameter = onnx.defs.OpSchema.FormalParameter
    schema = onnx.defs.OpSchema(
        "IdentityConv",
        "test.plugins",
        1,
        inputs=[parameter("X", "T"), parameter("W", "T")],
        outputs=[parameter("Y", "T")],
        type_constraints=[("T", ["tensor(float)"], "")],
    )
    onnx.defs.register_schema(schema)
    try:
        path = _save_model(
            tmp_path,
            op_type="IdentityConv",
            domain="test.plugins",
            nested=nested,
        )
        onnx.checker.check_model(str(path), check_custom_domain=True)
        with pytest.raises(trt_utils._TensorRTUnavailableError):
            trt_utils._load_onnx_model(str(path), allow_cpu_fallback=True)
    finally:
        onnx.defs.deregister_schema(schema.name, schema.since_version, schema.domain)


@pytest.mark.parametrize("trt_plugins", [[], ["plugin.so"]])
def test_cpu_fallback_requires_tensorrt_for_explicit_plugins(
    tmp_path, unavailable_tensorrt, trt_plugins
):
    path = _save_model(tmp_path)
    with pytest.raises(trt_utils._TensorRTUnavailableError):
        trt_utils._load_onnx_model(str(path), trt_plugins=trt_plugins, allow_cpu_fallback=True)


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
    gamma = np.ones((16,), dtype=np.float32)
    weights = rng.normal(size=(16, 16)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node(
                "SimplifiedLayerNormalization",
                ["x", "gamma"],
                ["norm"],
                name="rmsnorm",
                axis=-1,
                epsilon=1e-5,
            ),
            helper.make_node("MatMul", ["norm", "weight"], ["y"], name="operation"),
        ],
        "cpu_quantization",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 16])],
        initializer=[
            numpy_helper.from_array(gamma, "gamma"),
            numpy_helper.from_array(weights, "weight"),
        ],
    )
    path = tmp_path / "model.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), path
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
    normed = values / np.sqrt(np.mean(values**2, axis=-1, keepdims=True) + 1e-5)
    expected = normed @ weights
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


def test_get_custom_layers_without_tensorrt_says_how_to_remediate(monkeypatch):
    monkeypatch.setattr(trt_utils, "TRT_PYTHON_AVAILABLE", False)

    with pytest.raises(ImportError, match="Install or repair"):
        trt_utils.get_custom_layers("model.onnx", [])


def _two_plugin_model():
    graph = helper.make_graph(
        [
            helper.make_node("PluginA", ["x"], ["a"], name="plugin_a", domain="custom"),
            helper.make_node("PluginB", ["a"], ["y"], name="plugin_b", domain="custom"),
        ],
        "two_plugins",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("custom", 1)]
    )


@pytest.mark.parametrize(
    ("trt_plugins_precision", "expected"),
    [
        (
            ["PluginA:fp16", "PluginB:fp16"],
            {"fp16": {"PluginA": {"inp": [0], "out": [0]}, "PluginB": {"inp": [0], "out": [0]}}},
        ),
        (
            ["PluginA:[fp32]:[fp32]", "PluginB:[fp32]:[fp32]"],
            {"fp32": {"PluginA": {"inp": [0], "out": [0]}, "PluginB": {"inp": [0], "out": [0]}}},
        ),
        (
            ["PluginA:[fp32]:[fp16]"],
            {
                "fp32": {"PluginA": {"inp": [0], "out": []}},
                "fp16": {"PluginA": {"inp": [], "out": [0]}},
            },
        ),
    ],
)
def test_interpret_trt_plugins_precision_flag_keeps_every_cast(trt_plugins_precision, expected):
    custom_ops_to_cast, custom_ops_to_quantize = trt_utils.interpret_trt_plugins_precision_flag(
        _two_plugin_model(), trt_plugins_precision
    )

    assert custom_ops_to_cast == expected
    assert custom_ops_to_quantize == {}
