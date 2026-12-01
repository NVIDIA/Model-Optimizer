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

import onnx
import pytest
from _test_utils.onnx.quantization.autotune import models as _test_models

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


_POSIX_ONLY_SYMLINK = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows collapses '..' lexically before resolving directory symlinks",
)


@pytest.mark.parametrize(
    ("saved_type", "requested_type", "mode"),
    [
        ("int8", "fp8", "explicit_dir"),
        ("fp8", "int8", "explicit_state"),
        ("fp8", None, "auto_discovered_default"),
        ("int8", "fp8", "parent_relative_dir"),
        pytest.param("int8", "fp8", "symlink_parent_relative_dir", marks=_POSIX_ONLY_SYMLINK),
        pytest.param("int8", "fp8", "symlink_parent_relative_state", marks=_POSIX_ONLY_SYMLINK),
    ],
)
def test_workflow_rejects_incompatible_quant_type(
    monkeypatch, tmp_path, saved_type, requested_type, mode
):
    """Conflicting explicit or auto-discovered checkpoints fail without mutating files."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    if mode.startswith("symlink_parent_relative"):
        real_root = tmp_path / "real"
        real_subdir = real_root / "subdir"
        real_subdir.mkdir(parents=True)
        results_dir = real_root / "results"
        link = tmp_path / "link"
        link.symlink_to(real_subdir, target_is_directory=True)
        link_results = link / ".." / "results"
    elif mode == "parent_relative_dir":
        results_dir = tmp_path / "results"
    else:
        results_dir = tmp_path
    results_dir.mkdir(exist_ok=True)
    state = results_dir / "autotuner_state.yaml"
    before = _save_checkpoint(simple_conv_model, state, saved_type)
    source = tmp_path / "source.onnx"
    onnx.save(simple_conv_model, source)
    mkdtemp_calls = []
    real_mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr(
        tempfile, "mkdtemp", lambda *a, **kw: mkdtemp_calls.append(1) or real_mkdtemp(*a, **kw)
    )

    if mode == "parent_relative_dir":
        out_arg = tmp_path / "missing_hop" / ".." / "results"
        state_arg = None
    elif mode == "symlink_parent_relative_dir":
        out_arg = link_results
        state_arg = None
    elif mode == "symlink_parent_relative_state":
        out_arg = None
        state_arg = str(link_results / "autotuner_state.yaml")
    elif mode == "explicit_state":
        out_arg = None
        state_arg = str(state)
    else:
        out_arg = results_dir
        state_arg = None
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
    assert not (tmp_path / "missing_hop").exists()
    if mode.startswith("symlink_parent_relative"):
        assert not (tmp_path / "results").exists()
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


@_POSIX_ONLY_SYMLINK
def test_workflow_rechecks_checkpoint_made_reachable_by_dir_setup(monkeypatch, tmp_path):
    """A symlinked checkpoint becoming reachable after logs/ mkdir is still validated before writes."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    saved = results_dir / "saved.yaml"
    before = _save_checkpoint(simple_conv_model, saved, "int8")
    (results_dir / "autotuner_state.yaml").symlink_to("logs/../saved.yaml")
    assert not (results_dir / "autotuner_state.yaml").exists()

    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)
    with pytest.raises(ValueError, match=r"int8.*fp8"):
        workflows.region_pattern_autotuning_workflow(
            simple_conv_model,
            output_dir=results_dir,
            num_schemes_per_region=1,
            quant_type="fp8",
        )

    assert saved.read_bytes() == before
    assert not (results_dir / "optimized_final.onnx").exists()


@pytest.mark.parametrize("target", ["output_dir", "state_file"])
@pytest.mark.parametrize(
    "via_symlink",
    [False, pytest.param(True, marks=_POSIX_ONLY_SYMLINK)],
    ids=["literal", "symlink_target"],
)
def test_workflow_rejects_non_directory_parent_before_parent_traversal(
    monkeypatch, tmp_path, target, via_symlink
):
    """Traversing '..' across a regular file (directly or via symlink target) raises NotADirectoryError."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    blocker = tmp_path / "blocker.txt"
    blocker.write_text("not a directory", encoding="utf-8")
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    state = results_dir / "autotuner_state.yaml"
    before = _save_checkpoint(simple_conv_model, state, "int8")
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)

    if via_symlink:
        alias = tmp_path / "alias"
        alias.symlink_to(blocker / ".." / "results")
        bad_dir = alias
    else:
        bad_dir = blocker / ".." / "results"

    out_arg = bad_dir if target == "output_dir" else tmp_path / "clean_out"
    state_arg = str(bad_dir / "autotuner_state.yaml") if target == "state_file" else None
    with pytest.raises(NotADirectoryError):
        workflows.region_pattern_autotuning_workflow(
            simple_conv_model,
            output_dir=out_arg,
            state_file=state_arg,
            num_schemes_per_region=1,
            quant_type="int8",
        )

    assert state.read_bytes() == before
    assert not (results_dir / "optimized_final.onnx").exists()


@_POSIX_ONLY_SYMLINK
def test_resolve_dir_path_rejects_symlink_loop(tmp_path):
    """Cyclic symlinks fail cleanly with ELOOP instead of recursing unboundedly."""
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(OSError):
        workflows._resolve_dir_path(loop_a / "results")


def test_windows_native_symlink_parent_traversal_and_quantize_dir_alignment(monkeypatch, tmp_path):
    """Windows semantics collapse link/.. lexically, and calibrated PTQ shares that resolved output_dir."""
    import importlib
    from types import SimpleNamespace

    onnx_quantize = importlib.import_module("modelopt.onnx.quantization.quantize")

    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    real_root = tmp_path / "real"
    real_sub = real_root / "subdir"
    real_sub.mkdir(parents=True)
    native_results = tmp_path / "results"
    native_results.mkdir()
    state = native_results / "autotuner_state.yaml"
    before = _save_checkpoint(simple_conv_model, state, "int8")

    link = tmp_path / "link"
    try:
        link.symlink_to(real_sub, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlink creation is unavailable in this environment")

    # Exercise native Windows lexical '..' collapse both on real Windows and cross-platform CI.
    if sys.platform != "win32":
        monkeypatch.setattr(workflows, "_FOLLOW_SYMLINKS_BEFORE_PARENT", False)
    link_results = link / ".." / "results"
    assert workflows._resolve_dir_path(link_results) == native_results

    with pytest.raises(ValueError, match=r"int8.*fp8"):
        workflows.region_pattern_autotuning_workflow(
            simple_conv_model,
            output_dir=link_results,
            num_schemes_per_region=1,
            quant_type="fp8",
        )
    assert state.read_bytes() == before
    assert not (real_root / "results").exists()

    # Calibrated PTQ's _find_nodes_to_quantize_autotune must pass and retain the same resolved output_dir.
    seen_dirs: list[Path] = []
    fake_autotuner = SimpleNamespace(
        get_ort_quantization_config=lambda: ([], [], [], []),
        config=SimpleNamespace(performance_threshold=1.0),
    )
    monkeypatch.setattr(workflows, "init_benchmark_instance", lambda **kwargs: object())
    monkeypatch.setattr(
        workflows,
        "region_pattern_autotuning_workflow",
        lambda *a, **kw: seen_dirs.append(kw["output_dir"]) or fake_autotuner,
    )
    monkeypatch.setattr(onnx_quantize, "_convert_to_runtime_precision", lambda m, **kw: m)

    ctx = onnx_quantize._find_nodes_to_quantize_autotune(
        simple_conv_model,
        quantize_mode="int8",
        trt_plugins=None,
        output_dir=str(link_results),
    )
    assert seen_dirs == [native_results]
    assert ctx.output_dir == native_results


@pytest.mark.parametrize("interrupt", [False, True], ids=["success", "interrupt"])
def test_cli_logs_resolved_paths_on_success_and_interrupt(monkeypatch, tmp_path, interrupt):
    """CLI reports resolved output_dir and state_file paths rather than raw missing-hop strings."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    model_path = tmp_path / "model.onnx"
    onnx.save(simple_conv_model, model_path)
    raw_out = tmp_path / "missing_hop" / ".." / "results"
    raw_state = tmp_path / "missing_hop" / ".." / "results" / "custom_state.yaml"
    resolved_out = (tmp_path / "results").resolve(strict=False)
    resolved_state = resolved_out / "custom_state.yaml"

    logged: list[str] = []
    monkeypatch.setattr(autotune_cli.logger, "info", lambda msg, *a, **kw: logged.append(str(msg)))
    monkeypatch.setattr(autotune_cli, "init_benchmark_instance", lambda **kwargs: object())
    if interrupt:
        monkeypatch.setattr(
            autotune_cli,
            "region_pattern_autotuning_workflow",
            lambda **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
        )
    else:
        monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 0.7)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "modelopt.onnx.quantization.autotune",
            "--onnx_path",
            str(model_path),
            "--output_dir",
            str(raw_out),
            "--state_file",
            str(raw_state),
            "--schemes_per_region",
            "1",
        ],
    )

    rc = autotune_cli.run_autotune()
    assert rc == (130 if interrupt else 0)
    assert not (tmp_path / "missing_hop").exists()
    expected = str(resolved_state) if interrupt else str(resolved_out)
    assert any(expected in msg and "missing_hop" not in msg for msg in logged)
