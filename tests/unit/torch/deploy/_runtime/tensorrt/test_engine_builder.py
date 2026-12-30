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

import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from unittest import mock

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

# Patch mock tensorrt module
tensorrt = ModuleType("tensorrt")
tensorrt.Logger = mock.Mock()
tensorrt.tensorrt = mock.Mock()
tensorrt.__version__ = "10.10"
sys.modules["tensorrt"] = tensorrt

from modelopt.torch._deploy._runtime.tensorrt import engine_builder
from modelopt.torch._deploy._runtime.tensorrt.engine_builder import (
    _default_artifact_dir,
    build_engine,
    profile_engine,
)
from modelopt.torch._deploy.utils import OnnxBytes


@pytest.fixture
def setup_mocks(tmp_path):
    engine_bytes = b"engine_bytes"
    dummy_hash = "997930f2"
    expected_engine_bytes = b"\x99y0\xf2" + b"A" * 28 + b",engine_bytes"

    os.makedirs(tmp_path / "onnx", exist_ok=True)
    (tmp_path / "model.engine").write_bytes(engine_bytes)

    (tmp_path / f"{dummy_hash}-profile.json").write_text(
        json.dumps([{"count": 1}, {"name": "dummy_layer", "averageMs": 0.001}])
    )
    (tmp_path / f"{dummy_hash}-layerInfo.json").write_text(
        json.dumps({"Layers": [{"Name": "dummy_layer"}]})
    )

    mock_onnx = mock.Mock()
    mock_onnx.model_name = "model"

    with (
        mock.patch(
            "modelopt.torch._deploy._runtime.tensorrt.engine_builder._run_trtexec_with_logging"
        ) as mock_run,
        mock.patch(
            "modelopt.torch._deploy._runtime.tensorrt.engine_builder.TemporaryDirectory"
        ) as mock_tmp,
        mock.patch(
            "modelopt.torch._deploy._runtime.tensorrt.engine_builder.prepend_hash_to_bytes"
        ) as mock_hash,
    ):
        mock_run.return_value = (0, "success")
        mock_tmp.return_value.__enter__.return_value = str(tmp_path)
        mock_hash.return_value = expected_engine_bytes
        yield tmp_path, mock_run, mock_onnx, dummy_hash


def _assert_engine_saved(tmp_path, dummy_hash, engine_bytes, out):
    assert not (tmp_path / "model.engine").exists()
    assert (tmp_path / f"{dummy_hash}-model.engine").exists()
    assert engine_bytes is not None and engine_bytes.startswith(b"\x99y0\xf2")
    assert out == "success"


def test_build_engine(setup_mocks):
    tmp_path, mock_run, mock_onnx, dummy_hash = setup_mocks
    engine_bytes, out = build_engine(onnx_bytes=mock_onnx, verbose=True, output_dir=tmp_path)

    mock_run.assert_called_once()
    _assert_engine_saved(tmp_path, dummy_hash, engine_bytes, out)


def test_build_engine_dynamic_shapes(setup_mocks):
    tmp_path, mock_run, mock_onnx, dummy_hash = setup_mocks
    shapes = {
        "minShapes": {"input": [1, 3, 244, 244]},
        "optShapes": {"input": [16, 3, 244, 244]},
        "maxShapes": {"input": [32, 3, 244, 244]},
    }
    engine_bytes, out = build_engine(
        onnx_bytes=mock_onnx, dynamic_shapes=shapes, output_dir=tmp_path
    )

    mock_run.assert_called_once()
    _assert_engine_saved(tmp_path, dummy_hash, engine_bytes, out)


def test_build_engine_decomposable_attentions(setup_mocks):
    tmp_path, mock_run, mock_onnx, dummy_hash = setup_mocks
    engine_bytes, out = build_engine(
        onnx_bytes=mock_onnx,
        decomposable_attentions=True,
        output_dir=tmp_path,
    )

    command = mock_run.call_args.args[0]
    assert "--decomposableAttentions=*" in command
    _assert_engine_saved(tmp_path, dummy_hash, engine_bytes, out)


@pytest.mark.parametrize("enable_layerwise", [False, True])
@pytest.mark.parametrize("profiling_runs", [1, 2])
def test_profile_engine_variants(setup_mocks, enable_layerwise, profiling_runs):
    tmp_path, mock_run, _, dummy_hash = setup_mocks
    engine_bytes = b"\x99y0\xf2" + b"A" * 28 + b",engine_bytes"

    kwargs = {
        "engine_bytes": engine_bytes,
        "onnx_node_names": [],
        "output_dir": tmp_path,
        "profiling_runs": profiling_runs,
        "enable_layerwise_profiling": enable_layerwise,
    }

    profiled_data, out = profile_engine(**kwargs)
    mock_run.assert_called_once()

    if enable_layerwise:
        assert profiled_data == {"dummy_layer": 0.001}
        assert (tmp_path / f"{dummy_hash}-profile.json").exists()
        assert (tmp_path / f"{dummy_hash}-layerInfo.json").exists()
    else:
        assert profiled_data == {}

    assert out == "success"


def _write_engine_like_trtexec(cmd):
    for arg in cmd:
        if arg.startswith("--saveEngine="):
            Path(arg.split("=", 1)[1]).write_bytes(b"engine_bytes")
    return 0, "success"


def test_default_artifact_dir_is_private_and_reused_within_a_process(setup_mocks, monkeypatch):
    tmp_path, mock_run, mock_onnx, _ = setup_mocks
    shared_tmp = tmp_path / "shared_tmp"
    shared_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(shared_tmp))
    _default_artifact_dir.cache_clear()
    mock_run.side_effect = _write_engine_like_trtexec

    build_engine(onnx_bytes=mock_onnx)
    build_engine(onnx_bytes=mock_onnx)
    profile_engine(engine_bytes=b"\x99y0\xf2" + b"A" * 28 + b",engine_bytes")
    _default_artifact_dir.cache_clear()

    # A fixed shared path would let another local user pre-create it or plant symlinks in it. One
    # unpredictable private directory per process keeps the timing cache shared across calls.
    (artifact_dir,) = shared_tmp.iterdir()
    if sys.platform != "win32":  # POSIX file modes
        assert stat.S_IMODE(artifact_dir.stat().st_mode) == 0o700


def _make_matmul_onnx_bytes(
    tmp_path: Path,
    *,
    dtype: int = TensorProto.FLOAT,
    external: bool = False,
    custom_domain: str = "",
    op_type: str = "MatMul",
    in_subgraph: bool = False,
) -> tuple[Path, OnnxBytes, list[bytes]]:
    source = tmp_path / "src"
    source.mkdir(exist_ok=True)
    np_dtype = np.float16 if dtype == TensorProto.FLOAT16 else np.float32
    dim = 32  # 32x32 FP16/BF16 = 2048 bytes (> 1024-byte external-data threshold).
    weights = np.eye(dim, dtype=np_dtype)
    if in_subgraph:
        branch_node = helper.make_node(op_type, ["x", "w"], ["branch_y"], domain=custom_domain)
        branch = helper.make_graph(
            [branch_node],
            "branch",
            [],
            [helper.make_tensor_value_info("branch_y", dtype, [1, dim])],
        )
        nodes = [
            helper.make_node("If", ["cond"], ["y"], then_branch=branch, else_branch=branch),
        ]
        inputs = [
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
            helper.make_tensor_value_info("x", dtype, [1, dim]),
        ]
    else:
        node = (
            helper.make_node(op_type, ["x", "w"], ["y"], domain=custom_domain, name="p0")
            if op_type != "MatMul" or custom_domain
            else helper.make_node("MatMul", ["x", "w"], ["y"])  # unnamed node
        )
        nodes = [node]
        inputs = [helper.make_tensor_value_info("x", dtype, [1, dim])]
    graph = helper.make_graph(
        nodes,
        "matmul",
        inputs,
        [helper.make_tensor_value_info("y", dtype, [1, dim])],
        initializer=[numpy_helper.from_array(weights, "w")],
    )
    opsets = [helper.make_opsetid("", 21)]
    if custom_domain:
        opsets.append(helper.make_opsetid(custom_domain, 1))
    model = helper.make_model(graph, opset_imports=opsets, ir_version=10)
    path = source / "model.onnx"
    onnx.save_model(
        model,
        path,
        save_as_external_data=external,
        all_tensors_to_one_file=True,
        location="weights.data",
        size_threshold=0,
    )
    original_io = [v.SerializeToString() for v in (*graph.input, *graph.output)]
    return source, OnnxBytes(str(path)), original_io


@pytest.mark.parametrize(
    ("trtexec_path", "banner", "py_version", "expected_trt11"),
    [
        ("/usr/bin/trtexec", "TensorRT version: 10.10.0\n", "11.4", False),
        ("/usr/bin/trtexec", "[TensorRT v110400]\n", "10.10", True),
        ("/usr/bin/trtexec", "unrecognized banner\n", "11.4", True),
        ("/usr/bin/trtexec", "error", "10.10", False),
        (None, "", "11.4", True),
        (None, "", "10.10", False),
    ],
)
def test_is_trt11_probes_active_trtexec_without_stale_cache(
    monkeypatch, trtexec_path, banner, py_version, expected_trt11
):
    monkeypatch.setattr(tensorrt, "__version__", py_version)
    monkeypatch.setattr(engine_builder.shutil, "which", lambda _: trtexec_path)
    if banner == "error":
        monkeypatch.setattr(
            engine_builder.subprocess,
            "run",
            mock.Mock(side_effect=subprocess.SubprocessError("boom")),
        )
    else:
        monkeypatch.setattr(
            engine_builder.subprocess,
            "run",
            lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout=banner),
        )
    assert engine_builder._is_trt11() is expected_trt11


@pytest.mark.parametrize("trt_version", ["10.10", "11.4"])
@pytest.mark.parametrize("precision", ["fp16", "bf16"])
@pytest.mark.parametrize("external", [False, True])
def test_build_engine_precision_across_trt10_and_trt11(
    tmp_path, monkeypatch, trt_version, precision, external
):
    monkeypatch.setattr(tensorrt, "__version__", trt_version)
    monkeypatch.setattr(engine_builder.shutil, "which", lambda _: None)
    source, onnx_bytes, original_io = _make_matmul_onnx_bytes(tmp_path, external=external)
    original_files = {p.name: p.read_bytes() for p in source.iterdir()}
    observed = []

    def fake_trtexec(arguments):
        onnx_path = next(a.split("=", 1)[1] for a in arguments if a.startswith("--onnx="))
        header = onnx.load(onnx_path, load_external_data=False)
        assert all(
            onnx.external_data_helper.uses_external_data(t) == external
            for t in header.graph.initializer
        )
        compiled = onnx.load(onnx_path)
        onnx.checker.check_model(compiled)
        expected_w = TensorProto.FLOAT
        if trt_version.startswith("11"):
            expected_w = TensorProto.FLOAT16 if precision == "fp16" else TensorProto.BFLOAT16
            assert not set(arguments) & {"--fp16", "--bf16", "--fp8", "--int8", "--int4", "--best"}
        else:
            assert f"--{precision}" in arguments
        assert compiled.graph.initializer[0].data_type == expected_w
        assert [
            v.SerializeToString() for v in (*compiled.graph.input, *compiled.graph.output)
        ] == original_io
        observed.append(expected_w)
        return _write_engine_like_trtexec(arguments)

    monkeypatch.setattr(engine_builder, "_run_trtexec_with_logging", fake_trtexec)
    engine, _ = build_engine(onnx_bytes, trt_mode=precision, output_dir=tmp_path / "artifacts")
    assert engine is not None and observed
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original_files


def test_build_engine_trt11_skips_reconversion_for_already_fp16_graph(tmp_path, monkeypatch):
    monkeypatch.setattr(tensorrt, "__version__", "11.4")
    monkeypatch.setattr(engine_builder.shutil, "which", lambda _: None)
    _, onnx_bytes, _ = _make_matmul_onnx_bytes(tmp_path, dtype=TensorProto.FLOAT16)
    convert_spy = mock.Mock(side_effect=AssertionError("convert_to_f16 should not run"))
    monkeypatch.setattr(engine_builder, "convert_to_f16", convert_spy)
    monkeypatch.setattr(engine_builder, "_run_trtexec_with_logging", _write_engine_like_trtexec)

    engine, _ = build_engine(onnx_bytes, trt_mode="fp16", output_dir=tmp_path / "artifacts")
    assert engine is not None
    convert_spy.assert_not_called()


@pytest.mark.parametrize(
    ("precision", "calib_cache", "plugin_config", "custom_domain", "op_type", "in_subgraph"),
    [
        ("fp8", None, None, "", "MatMul", False),
        ("int8", None, None, "", "MatMul", False),
        ("int4", None, None, "", "MatMul", False),
        ("best", None, None, "", "MatMul", False),
        ("fp32", "legacy-cache", None, "", "MatMul", False),
        ("fp16", None, {"dynamicPlugins": ["plugin.so"]}, "", "MatMul", False),
        ("bf16", None, {"staticPlugins": ["plugin.so"]}, "", "MatMul", False),
        ("fp16", None, None, "custom.plugins", "CustomPlugin", False),
        ("bf16", None, None, "", "CustomSkipLayerNormPluginDynamic", False),
        ("fp16", None, None, "", "CustomSkipLayerNormPluginDynamic", True),
    ],
)
def test_build_engine_trt11_rejects_unsupported_modes_and_custom_plugins(
    tmp_path,
    monkeypatch,
    precision,
    calib_cache,
    plugin_config,
    custom_domain,
    op_type,
    in_subgraph,
):
    monkeypatch.setattr(tensorrt, "__version__", "11.4")
    monkeypatch.setattr(engine_builder.shutil, "which", lambda _: None)
    _, onnx_bytes, _ = _make_matmul_onnx_bytes(
        tmp_path, custom_domain=custom_domain, op_type=op_type, in_subgraph=in_subgraph
    )
    out_dir = tmp_path / "artifacts"

    with pytest.raises(ValueError, match="stronglyTyped"):
        build_engine(
            onnx_bytes,
            trt_mode=precision,
            calib_cache=calib_cache,
            plugin_config=plugin_config,
            output_dir=out_dir,
        )
    assert not out_dir.exists()


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
@pytest.mark.parametrize(
    "layout",
    [
        "passthrough",
        "initializer_output",
        "weight_output",
        "overridable_mixed",
        "unused_optional_input",
    ],
)
def test_build_engine_trt11_preserves_standard_source_bindings(
    tmp_path, monkeypatch, precision, layout
):
    monkeypatch.setattr(tensorrt, "__version__", "11.4")
    monkeypatch.setattr(engine_builder.shutil, "which", lambda _: None)
    dim = 4
    weights = np.eye(dim, dtype=np.float32) * 2.0
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "weight"], ["y"], name="mm")],
        f"std_{layout}",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, dim])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, dim])],
        initializer=[numpy_helper.from_array(weights, "weight")],
    )
    if layout == "passthrough":
        graph.output.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, dim]))
    elif layout == "initializer_output":
        graph.initializer.append(numpy_helper.from_array(weights, "constant"))
        graph.output.append(
            helper.make_tensor_value_info("constant", TensorProto.FLOAT, [dim, dim])
        )
    elif layout == "weight_output":
        graph.output.append(helper.make_tensor_value_info("weight", TensorProto.FLOAT, [dim, dim]))
    elif layout == "overridable_mixed":
        graph.input.append(helper.make_tensor_value_info("weight", TensorProto.FLOAT, [dim, dim]))
        graph.output.append(helper.make_tensor_value_info("weight", TensorProto.FLOAT, [dim, dim]))
        graph.node.append(helper.make_node("Celu", ["weight"], ["high"], name="celu"))
        graph.output.append(helper.make_tensor_value_info("high", TensorProto.FLOAT, [dim, dim]))
    elif layout == "unused_optional_input":
        graph.initializer.append(
            numpy_helper.from_array(np.ones((1, dim), dtype=np.float32), "opt")
        )
        graph.input.append(helper.make_tensor_value_info("opt", TensorProto.FLOAT, [1, dim]))

    original_io = [v.SerializeToString() for v in (*graph.input, *graph.output)]
    model_path = tmp_path / "model.onnx"
    onnx.save_model(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 22)], ir_version=10),
        model_path,
    )
    verified = []

    def check_converted(arguments):
        onnx_path = next(a.split("=", 1)[1] for a in arguments if a.startswith("--onnx="))
        converted = onnx.load(onnx_path)
        onnx.checker.check_model(converted)
        assert [
            v.SerializeToString() for v in (*converted.graph.input, *converted.graph.output)
        ] == original_io

        evaluator = ReferenceEvaluator(converted)
        x_val = np.array([[1.0, -2.0, 3.0, 4.0]], dtype=np.float32)
        if layout == "overridable_mixed":
            default_out = evaluator.run(None, {"x": x_val})
            np.testing.assert_allclose(default_out[0], x_val @ weights, atol=2e-2)
            np.testing.assert_array_equal(default_out[1], weights)
            override_w = np.eye(dim, dtype=np.float32) * -3.0
            override_out = evaluator.run(None, {"x": x_val, "weight": override_w})
            np.testing.assert_allclose(override_out[0], x_val @ override_w, atol=5e-2)
            np.testing.assert_array_equal(override_out[1], override_w)
            expected_celu = np.where(override_w >= 0, override_w, np.exp(override_w) - 1.0)
            np.testing.assert_allclose(override_out[2], expected_celu, atol=1e-5)
        elif layout == "unused_optional_input":
            # Omitting the unused optional input must succeed using its retained default initializer.
            assert "opt" in {init.name for init in converted.graph.initializer}
            out = evaluator.run(None, {"x": x_val})
            np.testing.assert_allclose(out[0], x_val @ weights, atol=2e-2)
        else:
            out = evaluator.run(None, {"x": x_val})
            np.testing.assert_allclose(out[0], x_val @ weights, atol=2e-2)
            expected_second = x_val if layout == "passthrough" else weights
            np.testing.assert_array_equal(out[1], expected_second)
        verified.append(layout)
        return _write_engine_like_trtexec(arguments)

    monkeypatch.setattr(engine_builder, "_run_trtexec_with_logging", check_converted)
    engine, _ = build_engine(
        OnnxBytes(str(model_path)), trt_mode=precision, output_dir=tmp_path / "artifacts"
    )
    assert engine is not None and verified == [layout]
