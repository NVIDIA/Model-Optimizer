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

import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import pytest
from _test_utils.onnx.quantization.autotune import models as _test_models
from onnx import TensorProto, helper, numpy_helper

import modelopt.onnx.quantization.autotune.__main__ as autotune_cli
import modelopt.onnx.quantization.autotune.workflows as workflows
from modelopt.onnx.quantization.autotune.autotuner import QDQAutotuner
from modelopt.onnx.quantization.autotune.common import Config


def _save_checkpoint(model, state_path: Path, quant_type: str, baseline_ms: float = 1.0) -> bytes:
    autotuner = QDQAutotuner(model)
    autotuner.initialize(Config(default_quant_type=quant_type))
    autotuner.submit(baseline_ms)
    autotuner.save_state(str(state_path))
    return state_path.read_bytes()


@pytest.mark.parametrize(
    ("saved_type", "requested_type", "mode"),
    [
        ("int8", "fp8", "explicit_dir"),
        ("fp8", "int8", "explicit_state"),
        ("fp8", None, "auto_discovered_default"),
    ],
)
def test_workflow_rejects_incompatible_quant_type(
    monkeypatch, tmp_path, saved_type, requested_type, mode
):
    """Conflicting explicit or auto-discovered checkpoints fail without mutating checkpoint files."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    state = tmp_path / "autotuner_state.yaml"
    before = _save_checkpoint(simple_conv_model, state, saved_type)
    source = tmp_path / "source.onnx"
    onnx.save(simple_conv_model, source)
    mkdtemp_calls = []
    real_mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr(
        tempfile, "mkdtemp", lambda *a, **kw: mkdtemp_calls.append(1) or real_mkdtemp(*a, **kw)
    )

    out_arg = None if mode == "explicit_state" else tmp_path
    state_arg = str(state) if mode == "explicit_state" else None
    expected_req = requested_type or "int8"

    with pytest.raises(ValueError, match=rf"{saved_type}.*{expected_req}"):
        workflows.region_pattern_autotuning_workflow(
            str(source),
            out_arg,
            state_file=state_arg,
            num_schemes_per_region=1,
            quant_type=requested_type,
        )

    assert state.read_bytes() == before
    assert not (tmp_path / "optimized_final.onnx").exists()
    assert not mkdtemp_calls


@pytest.mark.parametrize(
    ("extra_args", "expected_rc"),
    [
        ([], 0),
        (["--quant_type", "int8"], 1),
    ],
    ids=["omitted_inherits_fp8", "explicit_int8_rejected"],
)
def test_cli_and_workflow_inherit_saved_type_when_explicit_state_omits_quant_type(
    monkeypatch, tmp_path, extra_args, expected_rc
):
    """CLI explicit --state_file inherits omitted --quant_type and rejects conflicting --quant_type."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    model_path = tmp_path / "model.onnx"
    onnx.save(simple_conv_model, model_path)
    state_path = tmp_path / "fp8_state.yaml"
    before = _save_checkpoint(simple_conv_model, state_path, "fp8", baseline_ms=0.8)
    out_dir = tmp_path / "resume_out"

    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 0.7)
    monkeypatch.setattr(autotune_cli, "init_benchmark_instance", lambda **kwargs: object())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "modelopt.onnx.quantization.autotune",
            "--onnx_path",
            str(model_path),
            "--output_dir",
            str(out_dir),
            "--state_file",
            str(state_path),
            "--schemes_per_region",
            "1",
            *extra_args,
        ],
    )

    assert autotune_cli.run_autotune() == expected_rc
    if expected_rc == 0:
        assert (out_dir / "optimized_final.onnx").exists()
        resumed = QDQAutotuner(simple_conv_model)
        resumed.initialize(Config())
        resumed.load_state(str(state_path))
        assert resumed.config.default_quant_type == "fp8"
    else:
        assert state_path.read_bytes() == before
        assert not (out_dir / "optimized_final.onnx").exists()


@pytest.mark.parametrize(
    ("saved_type", "requested_type", "expected_type"),
    [("int8", "fp8", "fp8"), ("fp8", None, "fp8")],
)
def test_workflow_transformed_resume_remeasures_baseline_and_resolves_type(
    monkeypatch, tmp_path, saved_type, requested_type, expected_type
):
    """Transformed resumes replace baseline timing and honor explicit or inherited quant_type."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    state_path = tmp_path / "saved_state.yaml"
    _save_checkpoint(simple_conv_model, state_path, saved_type, baseline_ms=0.5)
    measured = iter([1.25, 1.10, 1.05])
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: next(measured))

    autotuner = workflows.region_pattern_autotuning_workflow(
        simple_conv_model,
        output_dir=tmp_path / "transformed_out",
        state_file=str(state_path),
        num_schemes_per_region=1,
        quant_type=requested_type,
        model_transform=lambda m: m,
    )

    assert autotuner.config.default_quant_type == expected_type
    assert autotuner.baseline_latency_ms == pytest.approx(1.25)


def _scale_and_zero_point(name, size=1):
    return [
        numpy_helper.from_array(np.full(size, 0.1, dtype=np.float32), f"{name}_scale"),
        numpy_helper.from_array(np.zeros(size, dtype=np.int8), f"{name}_zero_point"),
    ]


def _create_float_model():
    """Small float model: Conv -> Relu -> GlobalAveragePool -> Flatten -> MatMul."""
    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "W"], ["c"], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c"], ["r"]),
            helper.make_node("GlobalAveragePool", ["r"], ["p"]),
            helper.make_node("Flatten", ["p"], ["f"]),
            helper.make_node("MatMul", ["f", "W2"], ["y"]),
        ],
        "float",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16])],
        [
            numpy_helper.from_array(np.zeros((16, 8, 3, 3), dtype=np.float32), "W"),
            numpy_helper.from_array(np.zeros((16, 16), dtype=np.float32), "W2"),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _create_ort_qdq_baseline():
    """QDQ baseline in ONNX Runtime quantize_static style: Q/DQ outputs get new names."""

    def qdq(tensor):
        return [
            helper.make_node(
                "QuantizeLinear",
                [tensor, f"{tensor}_scale", f"{tensor}_zero_point"],
                [f"{tensor}_QuantizeLinear_Output"],
            ),
            helper.make_node(
                "DequantizeLinear",
                [f"{tensor}_QuantizeLinear_Output", f"{tensor}_scale", f"{tensor}_zero_point"],
                [f"{tensor}_DequantizeLinear_Output"],
            ),
        ]

    initializers = [
        numpy_helper.from_array(np.zeros((16, 8, 3, 3), dtype=np.int8), "W_quantized"),
        numpy_helper.from_array(np.zeros((16, 16), dtype=np.int8), "W2_quantized"),
        *_scale_and_zero_point("W", 16),
        *_scale_and_zero_point("W2", 16),
    ]
    for name in ["x", "c", "r", "p", "f"]:
        initializers += _scale_and_zero_point(name)

    graph = helper.make_graph(
        [
            helper.make_node(
                "DequantizeLinear",
                ["W_quantized", "W_scale", "W_zero_point"],
                ["W_DequantizeLinear_Output"],
            ),
            helper.make_node(
                "DequantizeLinear",
                ["W2_quantized", "W2_scale", "W2_zero_point"],
                ["W2_DequantizeLinear_Output"],
            ),
            *qdq("x"),
            helper.make_node(
                "Conv", ["x_DequantizeLinear_Output", "W_DequantizeLinear_Output"], ["c"]
            ),
            *qdq("c"),
            helper.make_node("Relu", ["c_DequantizeLinear_Output"], ["r"]),
            *qdq("r"),
            helper.make_node("GlobalAveragePool", ["r_DequantizeLinear_Output"], ["p"]),
            *qdq("p"),
            helper.make_node("Flatten", ["p_DequantizeLinear_Output"], ["f"]),
            *qdq("f"),
            helper.make_node(
                "MatMul", ["f_DequantizeLinear_Output", "W2_DequantizeLinear_Output"], ["y"]
            ),
        ],
        "qdq_baseline",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16])],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _create_float_named_qdq_baseline():
    """QDQ baseline whose DequantizeLinear inputs keep the float tensor names."""
    initializers = [
        numpy_helper.from_array(np.zeros((16, 8, 3, 3), dtype=np.float32), "W"),
        numpy_helper.from_array(np.zeros((16, 16), dtype=np.float32), "W2"),
        *_scale_and_zero_point("W", 16),
        *_scale_and_zero_point("c"),
        *_scale_and_zero_point("W2", 16),
    ]
    graph = helper.make_graph(
        [
            helper.make_node("DequantizeLinear", ["W", "W_scale", "W_zero_point"], ["W_dq"]),
            helper.make_node("Conv", ["x", "W_dq"], ["c"]),
            helper.make_node("DequantizeLinear", ["c", "c_scale", "c_zero_point"], ["c_dq"]),
            helper.make_node("Relu", ["c_dq"], ["r"]),
            helper.make_node("GlobalAveragePool", ["r"], ["p"]),
            helper.make_node("Flatten", ["p"], ["f"]),
            helper.make_node("DequantizeLinear", ["W2", "W2_scale", "W2_zero_point"], ["W2_dq"]),
            helper.make_node("MatMul", ["f", "W2_dq"], ["y"]),
        ],
        "qdq_baseline",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 16])],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _scheme_point_counts(autotuner):
    return [
        len(scheme.node_inputs) + len(scheme.child_region_inputs) + len(scheme.region_outputs)
        for pattern_schemes in autotuner.pattern_cache.pattern_schemes
        for scheme in pattern_schemes.schemes
    ]


def _resolved_tensor_names(autotuner):
    names = set()
    for pattern_schemes in autotuner.pattern_cache.pattern_schemes:
        for scheme in pattern_schemes.schemes:
            for region in autotuner.regions:
                resolved = pattern_schemes.pattern.matches(region, autotuner.graph, scheme)
                names.update(point.tensor_name for point in resolved)
    return names


def _run_workflow_with_baseline(monkeypatch, tmp_path, baseline_model):
    """Run the workflow with a mocked benchmark, capturing what the baseline import seeds."""
    baseline_path = tmp_path / "baseline_qdq.onnx"
    onnx.save(baseline_model, baseline_path)
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)

    imported = {}
    real_import = QDQAutotuner.import_insertion_points

    def spy(self, quantized_tensors):
        imported["names"] = set(quantized_tensors)
        real_import(self, quantized_tensors)
        imported["points"] = _scheme_point_counts(self)
        imported["resolved"] = _resolved_tensor_names(self)

    monkeypatch.setattr(QDQAutotuner, "import_insertion_points", spy)
    workflows.region_pattern_autotuning_workflow(
        _create_float_model(),
        output_dir=tmp_path / "out",
        qdq_baseline_model=str(baseline_path),
        num_schemes_per_region=1,
    )
    return imported


def test_workflow_qdq_baseline_import_maps_ort_quantized_names(monkeypatch, tmp_path):
    """An ONNX Runtime style QDQ baseline seeds the same points as its float-named sites."""
    imported = _run_workflow_with_baseline(monkeypatch, tmp_path, _create_ort_qdq_baseline())

    assert imported["points"] == [3]
    # Activation names are mapped back to the float tensors they quantize.
    assert {"x", "c", "r", "p", "f"} <= imported["names"]
    assert "c_QuantizeLinear_Output" not in imported["names"]
    # The weight sites resolve through the linear ops' paired inputs.
    assert {"W", "W2"} <= imported["resolved"]


def test_workflow_qdq_baseline_import_keeps_float_named_tensors(monkeypatch, tmp_path):
    """A baseline already using float tensor names imports exactly as before."""
    imported = _run_workflow_with_baseline(
        monkeypatch, tmp_path, _create_float_named_qdq_baseline()
    )

    assert imported["names"] == {"W", "c", "W2"}
    assert imported["points"] == [2]


def test_workflow_cleans_temporary_output_dir_when_omitted(monkeypatch, tmp_path):
    """Omitting output_dir allocates a temp workspace after validation and deletes it on exit."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    created_dirs = []
    real_mkdtemp = tempfile.mkdtemp

    def tracked_mkdtemp(*args, **kwargs):
        d = Path(real_mkdtemp(*args, **kwargs, dir=tmp_path))
        created_dirs.append(d)
        return str(d)

    monkeypatch.setattr(workflows.tempfile, "mkdtemp", tracked_mkdtemp)
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)

    autotuner = workflows.region_pattern_autotuning_workflow(
        simple_conv_model,
        output_dir=None,
        state_file=None,
        num_schemes_per_region=1,
        quant_type="int8",
    )

    assert autotuner.config.default_quant_type == "int8"
    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()
