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

import copy
import logging
import re
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from _test_utils.onnx.quantization.autotune.models import _create_simple_conv_onnx_model
from onnx import TensorProto, helper, numpy_helper

import modelopt.onnx.quantization.autotune.export_utils as export_utils
import modelopt.onnx.quantization.precision_utils as precision_utils
from modelopt.onnx.quantization.autotune import QDQAutotuner, workflows
from modelopt.onnx.quantization.autotune.common import Config


@pytest.mark.parametrize(
    ("quantize_mode", "expected_events"),
    [
        ("int8", ["convert"]),
        ("fp8", ["import", "remove_outputs", "convert_io", "export", "convert", "upgrade", "mha"]),
    ],
)
@pytest.mark.parametrize("direct_io_types", [False, True])
def test_runtime_precision_conversion_preserves_mode_steps(
    monkeypatch, quantize_mode, expected_events, direct_io_types
):
    source = onnx.ModelProto()
    graph = object()
    io_model = onnx.ModelProto()
    converted = onnx.ModelProto()
    converted.opset_import.add(domain="", version=17)
    final = onnx.ModelProto()
    events = []

    monkeypatch.setattr(
        precision_utils.gs, "import_onnx", lambda model: events.append("import") or graph
    )
    monkeypatch.setattr(
        precision_utils,
        "remove_output_initializers",
        lambda graph, initializers: events.append("remove_outputs"),
    )
    monkeypatch.setattr(
        precision_utils, "convert_fp16_io", lambda graph: events.append("convert_io")
    )
    monkeypatch.setattr(
        precision_utils, "export_onnx", lambda graph: events.append("export") or io_model
    )

    def convert(model, **kwargs):
        events.append("convert")
        assert model is (io_model if quantize_mode == "fp8" else source)
        assert kwargs == {
            "keep_io_types": not direct_io_types,
            "op_block_list": ["Resize"],
            "tensor_block_dict": {"Custom": {"inputs": [0]}},
            "low_precision_type": "fp16",
            "trt_plugins": ["plugin.so"],
            "opset": 17,
        }
        return converted

    monkeypatch.setattr(precision_utils, "convert_to_f16", convert)
    monkeypatch.setattr(
        precision_utils,
        "_upgrade_opset_21",
        lambda model: events.append("upgrade") or converted,
    )
    monkeypatch.setattr(
        precision_utils,
        "insert_fp8_mha_casts",
        lambda model: events.append("mha") or final,
    )

    result = precision_utils._convert_to_runtime_precision(
        source,
        quantize_mode=quantize_mode,
        high_precision_dtype="fp16",
        direct_io_types=direct_io_types,
        op_types_to_exclude_fp16=["Resize"],
        custom_ops_to_cast_fp32={"Custom": {"inputs": [0]}},
        trt_extra_plugin_lib_paths=["plugin.so"],
        opset=17,
        mha_accumulation_dtype="fp32",
    )

    assert events == expected_events
    assert result is (final if quantize_mode == "fp8" else converted)


def test_export_transform_runs_between_int8_qdq_and_fp8(monkeypatch):
    source = onnx.ModelProto()
    source_bytes = source.SerializeToString()
    graph = type("Graph", (), {"toposort": lambda self: None})()
    int8_model, transformed, fp8_model = (onnx.ModelProto() for _ in range(3))
    events = []

    monkeypatch.setattr(export_utils.gs, "import_onnx", lambda model: graph)
    monkeypatch.setattr(
        export_utils, "export_onnx", lambda graph: events.append("export") or int8_model
    )
    monkeypatch.setattr(
        export_utils,
        "insert_qdq_at_tensors",
        lambda graph, points, config, **kwargs: events.append(
            f"insert_{config.default_quant_type}"
        ),
    )
    monkeypatch.setattr(
        export_utils,
        "remove_scalar_input_qdq",
        lambda graph: events.append("strip_scalar"),
    )
    monkeypatch.setattr(
        export_utils,
        "fix_zero_point_initializers",
        lambda model: events.append("fix_zero_point"),
    )
    monkeypatch.setattr(
        export_utils,
        "int8_to_fp8",
        lambda model: events.append("convert_fp8") or fp8_model,
    )

    def transform(model):
        assert model is int8_model
        events.append("transform")
        return transformed

    result = export_utils.export_qdq_onnx(
        source,
        {object()},
        Config(default_quant_type="fp8"),
        needs_fp8_conversion=True,
        model_transform=transform,
    )

    assert events == [
        "insert_int8",
        "strip_scalar",
        "export",
        "fix_zero_point",
        "transform",
        "convert_fp8",
    ]
    assert result is fp8_model
    assert source.SerializeToString() == source_bytes


def test_workflow_transforms_every_benchmark_export(monkeypatch, tmp_path):
    stale_scheme = SimpleNamespace(latency_ms=0.5, error=True, profile_timestamp="old")
    stale_pattern = SimpleNamespace(schemes=[stale_scheme])
    autotuner = Mock(
        regions=[SimpleNamespace(id=0, level=0)],
        baseline_latency_ms=None,
        current_profile_pattern_schemes=SimpleNamespace(schemes=[]),
    )
    autotuner.generate.return_value = 0
    autotuner.export_onnx.return_value = onnx.ModelProto().SerializeToString()

    def load_state(_):
        autotuner.baseline_latency_ms = 0.5
        autotuner.profiled_patterns = [stale_pattern]
        autotuner.config = Config(default_quant_type="int8")

    autotuner.load_state.side_effect = load_state
    monkeypatch.setattr(workflows, "QDQAutotuner", lambda model: autotuner)
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)

    def transform(model):
        return model

    state_path = tmp_path / "state.yaml"
    state_path.touch()
    workflows.region_pattern_autotuning_workflow(
        onnx.ModelProto(),
        output_dir=tmp_path,
        state_file=str(state_path),
        num_schemes_per_region=1,
        quant_type="fp8",
        model_transform=transform,
    )

    exports = autotuner.export_onnx.call_args_list
    assert [(call.kwargs["insert_qdq"], call.kwargs.get("best", False)) for call in exports] == [
        (False, False),
        (True, False),
        (True, True),
        (True, False),
    ]
    assert all(call.kwargs["model_transform"] is transform for call in exports)
    assert stale_scheme.latency_ms == float("inf")
    assert not stale_scheme.error
    assert stale_scheme.profile_timestamp is None
    autotuner.pattern_cache.add_pattern_schemes.assert_called_once_with(stale_pattern)
    assert autotuner.profiled_patterns == []
    assert autotuner.config.default_quant_type == "fp8"


def test_upgrade_opset_21_rewrites_qdq_domains_and_reducemean_axes():
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 1])
    scale = numpy_helper.from_array(np.array(0.5, dtype=np.float32), name="scale")
    zp = numpy_helper.from_array(np.array(0, dtype=np.int8), name="zp")

    nodes = [
        helper.make_node("QuantizeLinear", ["x", "scale", "zp"], ["x_q"], name="q", domain="trt"),
        helper.make_node(
            "DequantizeLinear", ["x_q", "scale", "zp"], ["x_dq"], name="dq", domain="trt"
        ),
        helper.make_node("ReduceMean", ["x_dq"], ["y"], name="rm", axes=[1], keepdims=1),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "opset13_graph", [x], [y], initializer=[scale, zp]),
        opset_imports=[helper.make_opsetid("", 13), helper.make_opsetid("trt", 1)],
    )
    model.ir_version = 10

    upgraded = precision_utils._upgrade_opset_21(model)

    opsets = {opset.domain: opset.version for opset in upgraded.opset_import}
    assert opsets[""] == 21
    assert opsets["trt"] == 1
    for op_type in ("QuantizeLinear", "DequantizeLinear"):
        node = next(n for n in upgraded.graph.node if n.op_type == op_type)
        assert node.domain == ""

    rm = next(n for n in upgraded.graph.node if n.op_type == "ReduceMean")
    assert all(attr.name != "axes" for attr in rm.attribute)
    assert len(rm.input) == 2
    axes_init = next(i for i in upgraded.graph.initializer if i.name == rm.input[1])
    np.testing.assert_array_equal(numpy_helper.to_array(axes_init), np.array([1], dtype=np.int64))

    onnx.checker.check_model(upgraded)
    upgraded.ir_version = 10
    inp = np.array([[1.0, 2.0, 3.0, 4.0], [-2.0, 0.0, 2.0, 4.0]], dtype=np.float32)
    out = ort.InferenceSession(
        upgraded.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {"x": inp})[0]
    np.testing.assert_allclose(out, np.array([[2.5], [1.0]], dtype=np.float32))


@pytest.mark.parametrize(
    ("concat_elimination", "expected"), [(True, True), (False, False), (None, True)]
)
def test_workflow_passes_concat_elimination_to_config(
    monkeypatch, tmp_path, concat_elimination, expected
):
    autotuner = Mock(regions=[], baseline_latency_ms=None)
    autotuner.export_onnx.return_value = onnx.ModelProto().SerializeToString()
    monkeypatch.setattr(workflows, "QDQAutotuner", lambda model: autotuner)
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)

    workflows.region_pattern_autotuning_workflow(
        onnx.ModelProto(), output_dir=tmp_path, concat_elimination=concat_elimination
    )

    config = autotuner.initialize.call_args.args[0]
    assert config.concat_elimination is expected


def test_workflow_passes_the_final_node_selection_to_config(monkeypatch, tmp_path):
    autotuner = Mock(regions=[], baseline_latency_ms=None)
    autotuner.export_onnx.return_value = onnx.ModelProto().SerializeToString()
    monkeypatch.setattr(workflows, "QDQAutotuner", lambda model: autotuner)
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)

    workflows.region_pattern_autotuning_workflow(
        onnx.ModelProto(),
        output_dir=tmp_path,
        final_nodes_to_quantize=[],
        final_nodes_to_exclude=["b", "a", "b"],
    )

    config = autotuner.initialize.call_args.args[0]
    assert config.final_nodes_to_quantize is None
    assert config.final_nodes_to_exclude == ["a", "b"]


_MEASURED = {"concat_elimination": False, "final_nodes_to_exclude": ["a", "b"]}


@pytest.mark.parametrize(
    ("saved_uniform", "requested", "transformed", "error"),
    [
        (False, {}, False, False),
        (False, {"concat_elimination": False, "final_nodes_to_exclude": ["b", "a"]}, False, False),
        (False, {"concat_elimination": True}, False, True),
        (False, {"final_nodes_to_exclude": ["a"]}, False, True),
        (False, {"final_nodes_to_exclude": []}, False, True),
        (False, {"final_nodes_to_quantize": ["a"]}, False, True),
        (False, {"concat_elimination": True, "final_nodes_to_exclude": ["a"]}, True, False),
        (True, {"concat_elimination": True, "final_nodes_to_exclude": ["a"]}, False, False),
    ],
    ids=[
        "not_requested",
        "same",
        "other_concat_elimination",
        "other_exclusions",
        "no_exclusions",
        "other_inclusions",
        "reprofiled",
        "uniform_scale",
    ],
)
def test_resume_rejects_scale_sharing_the_state_was_not_measured_with(
    monkeypatch, tmp_path, saved_uniform, requested, transformed, error
):
    """A resumed state keeps its scale sharing; asking for another one without re-profiling fails.

    Under the uniform scale the sharing does not change the measurements, so nothing fails.
    """
    autotuner = Mock(regions=[], baseline_latency_ms=None, profiled_patterns=[])
    autotuner.export_onnx.return_value = onnx.ModelProto().SerializeToString()
    measured = Config(use_varied_activation_scales=not saved_uniform, **_MEASURED)

    def load_state(_):
        autotuner.config = copy.deepcopy(measured)

    autotuner.load_state.side_effect = load_state
    monkeypatch.setattr(workflows, "QDQAutotuner", lambda model: autotuner)
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)
    state_path = tmp_path / "state.yaml"
    state_path.touch()

    def run():
        workflows.region_pattern_autotuning_workflow(
            onnx.ModelProto(),
            output_dir=tmp_path,
            state_file=str(state_path),
            model_transform=(lambda model: model) if transformed else None,
            **requested,
        )

    if error:
        with pytest.raises(ValueError, match=f"measured with {next(iter(requested))}="):
            run()
        autotuner.export_onnx.assert_not_called()
    elif transformed:
        run()
        assert autotuner.config.concat_elimination is True
        assert autotuner.config.final_nodes_to_exclude == ["a"]
    else:
        run()
        assert autotuner.config == measured


@pytest.mark.parametrize(("exclusions", "error"), [(["a", "b"], False), (["a"], True)])
def test_resume_compares_node_names_as_saved_through_the_api(
    monkeypatch, tmp_path, exclusions, error
):
    """A state file saved from a Config with unsorted or empty node lists resumes with them."""
    model = _create_simple_conv_onnx_model(batch_size=1, spatial_size=8)
    measured = QDQAutotuner(model)
    measured.initialize(Config(final_nodes_to_quantize=[], final_nodes_to_exclude=["b", "a", "b"]))
    measured.submit(1.0)
    state_path = tmp_path / "state.yaml"
    measured.save_state(str(state_path))
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)

    def run():
        return workflows.region_pattern_autotuning_workflow(
            model,
            output_dir=tmp_path,
            num_schemes_per_region=1,
            state_file=str(state_path),
            final_nodes_to_quantize=[],
            final_nodes_to_exclude=exclusions,
        )

    if error:
        message = "final_nodes_to_exclude=['a', 'b'] (requested ['a'])"
        with pytest.raises(ValueError, match=re.escape(message)):
            run()
    else:
        assert run().config.final_nodes_to_exclude == ["b", "a", "b"]


@pytest.mark.parametrize("transformed", [False, True])
def test_workflow_warns_only_when_resume_keeps_the_uniform_scale(
    monkeypatch, tmp_path, caplog, transformed
):
    """A restored uniform-scale config is kept by the standalone workflow, not by quantize()."""
    autotuner = Mock(regions=[], baseline_latency_ms=None, profiled_patterns=[])
    autotuner.export_onnx.return_value = onnx.ModelProto().SerializeToString()

    def load_state(_):
        autotuner.config = Config(use_varied_activation_scales=False)

    autotuner.load_state.side_effect = load_state
    monkeypatch.setattr(workflows, "QDQAutotuner", lambda model: autotuner)
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)
    state_path = tmp_path / "state.yaml"
    state_path.touch()
    caplog.set_level(logging.WARNING, logger="modelopt.onnx")

    workflows.region_pattern_autotuning_workflow(
        onnx.ModelProto(),
        output_dir=tmp_path,
        state_file=str(state_path),
        model_transform=(lambda model: model) if transformed else None,
    )

    assert autotuner.config.use_varied_activation_scales is transformed
    assert ("measured with the uniform activation scale" in caplog.text) is not transformed
