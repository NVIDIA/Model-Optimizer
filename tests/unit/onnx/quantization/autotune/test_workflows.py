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
from modelopt.onnx.quantization.qdq_utils import qdq_to_dq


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


def _float_and_ort_style_qdq_models():
    """A Conv-Relu model and the QDQ model ONNX Runtime's quantize_static would make of it.

    ONNX Runtime names each QuantizeLinear output ``<tensor>_QuantizeLinear_Output`` and stores
    the weight as a quantized initializer ``<weight>_quantized`` with only a DequantizeLinear.
    """
    weight = np.zeros((4, 3, 3, 3), dtype=np.float32)
    scale = numpy_helper.from_array(np.array(0.1, dtype=np.float32), "scale")
    zero_point = numpy_helper.from_array(np.array(0, dtype=np.int8), "zero_point")
    io = (
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])],
    )
    float_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]),
                helper.make_node("Relu", ["c"], ["y"]),
            ],
            "float",
            *io,
            [numpy_helper.from_array(weight, "w")],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )

    def qdq(tensor):
        return [
            helper.make_node(
                "QuantizeLinear",
                [tensor, "scale", "zero_point"],
                [f"{tensor}_QuantizeLinear_Output"],
            ),
            helper.make_node(
                "DequantizeLinear",
                [f"{tensor}_QuantizeLinear_Output", "scale", "zero_point"],
                [f"{tensor}_DequantizeLinear_Output"],
            ),
        ]

    qdq_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "DequantizeLinear",
                    ["w_quantized", "scale", "zero_point"],
                    ["w_DequantizeLinear_Output"],
                ),
                *qdq("x"),
                helper.make_node(
                    "Conv",
                    ["x_DequantizeLinear_Output", "w_DequantizeLinear_Output"],
                    ["c"],
                    pads=[1, 1, 1, 1],
                ),
                *qdq("c"),
                helper.make_node("Relu", ["c_DequantizeLinear_Output"], ["y"]),
            ],
            "qdq",
            *io,
            [numpy_helper.from_array(weight.astype(np.int8), "w_quantized"), scale, zero_point],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    return float_model, qdq_model


def test_baseline_float_tensors_follow_quantize_linear_back_to_float_names():
    """Renamed Q outputs map to the float tensors they quantize; other DQ inputs keep their name."""
    _, qdq_model = _float_and_ort_style_qdq_models()

    assert workflows._baseline_float_tensors(qdq_model) == {"x", "c", "w_quantized"}


def _modelopt_dq_only_models():
    """A MatMul model and its ModelOpt DQ-only export, whose weight DQ keeps the float name."""
    io = (
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
    )
    weight = numpy_helper.from_array(np.ones((8, 4), dtype=np.float32), "w")
    float_model = helper.make_model(
        helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"])], "float", *io, [weight]),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    qdq_model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("QuantizeLinear", ["w", "scale", "zero_point"], ["w_q"]),
                helper.make_node("DequantizeLinear", ["w_q", "scale", "zero_point"], ["w_dq"]),
                helper.make_node("MatMul", ["x", "w_dq"], ["y"]),
            ],
            "qdq",
            *io,
            [
                weight,
                numpy_helper.from_array(np.array(0.1, dtype=np.float32), "scale"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "zero_point"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    return float_model, qdq_to_dq(qdq_model)


@pytest.mark.parametrize(
    "make_models",
    [_float_and_ort_style_qdq_models, _modelopt_dq_only_models],
    ids=["ort_qdq", "modelopt_dq_only"],
)
def test_workflow_seeds_insertion_points_from_qdq_baseline(make_models, monkeypatch, tmp_path):
    """ORT baselines with renamed Q/DQ outputs (#3739) and ModelOpt DQ-only exports both seed."""
    float_model, qdq_model = make_models()
    baseline_path = tmp_path / "baseline.onnx"
    onnx.save(qdq_model, str(baseline_path))
    imported = []
    real_import = QDQAutotuner.import_insertion_points

    def record_import(self, quantized_tensors):
        real_import(self, quantized_tensors)
        imported.extend(
            len(scheme.node_inputs) + len(scheme.child_region_inputs) + len(scheme.region_outputs)
            for pattern_schemes in self.pattern_cache.pattern_schemes
            for scheme in pattern_schemes.schemes
        )

    monkeypatch.setattr(QDQAutotuner, "import_insertion_points", record_import)
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)

    workflows.region_pattern_autotuning_workflow(
        float_model,
        output_dir=tmp_path / "out",
        num_schemes_per_region=1,
        qdq_baseline_model=str(baseline_path),
    )

    assert imported
    assert all(points > 0 for points in imported)
