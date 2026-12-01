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
    reason="POSIX resolves symlinks before '..' and does not require Windows symlink privileges",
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
    """Conflicting explicit or auto-discovered checkpoints fail without mutating checkpoint files."""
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
    assert not (results_dir / "optimized_final.onnx").exists()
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


@_POSIX_ONLY_SYMLINK
@pytest.mark.parametrize(
    "case",
    ["dangling_symlink_output", "unreachable_explicit_state", "regular_file_parent_output"],
)
def test_workflow_preserves_native_posix_broken_paths_without_redirecting(
    monkeypatch, tmp_path, case
):
    """Broken POSIX paths fail natively without redirecting writes into an unrelated checkpoint."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    state = results_dir / "autotuner_state.yaml"
    before = _save_checkpoint(simple_conv_model, state, "int8")
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)

    if case == "dangling_symlink_output":
        alias = tmp_path / "alias"
        alias.symlink_to(tmp_path / "missing" / ".." / "results")
        out_arg, state_arg = alias, None
    elif case == "unreachable_explicit_state":
        out_arg = tmp_path / "other_out"
        state_arg = str(tmp_path / "missing" / ".." / "results" / "autotuner_state.yaml")
    else:
        blocker = tmp_path / "blocker.txt"
        blocker.write_text("not a directory", encoding="utf-8")
        out_arg, state_arg = blocker / ".." / "results", None

    with pytest.raises(OSError):
        workflows.region_pattern_autotuning_workflow(
            simple_conv_model,
            output_dir=out_arg,
            state_file=state_arg,
            num_schemes_per_region=1,
            quant_type="int8",
        )

    assert state.read_bytes() == before
    assert not (results_dir / "optimized_final.onnx").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Exercises native Windows lexical '..' lookup")
@pytest.mark.parametrize("target", ["output_dir", "state_file"])
def test_windows_native_regular_file_parent_hop_validates_checkpoint(monkeypatch, tmp_path, target):
    """On Windows, blocker.txt\\..\\results resolves natively to results and validates its checkpoint."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    blocker = tmp_path / "blocker.txt"
    blocker.write_text("not a directory", encoding="utf-8")
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    state = results_dir / "autotuner_state.yaml"
    before = _save_checkpoint(simple_conv_model, state, "int8")
    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 1.0)

    hop_results = blocker / ".." / "results"
    out_arg = hop_results if target == "output_dir" else tmp_path / "other_out"
    state_arg = str(hop_results / "autotuner_state.yaml") if target == "state_file" else None

    with pytest.raises(ValueError, match=r"int8.*fp8"):
        workflows.region_pattern_autotuning_workflow(
            simple_conv_model,
            output_dir=out_arg,
            state_file=state_arg,
            num_schemes_per_region=1,
            quant_type="fp8",
        )

    assert state.read_bytes() == before
    assert not (results_dir / "optimized_final.onnx").exists()


@_POSIX_ONLY_SYMLINK
def test_workflow_loads_model_and_sidecar_pattern_cache_made_reachable_by_dir_setup(
    monkeypatch, tmp_path
):
    """Inputs and checkpoint sidecars referencing output_dir/logs/.. load after directory setup."""
    simple_conv_model = _test_models._create_simple_conv_onnx_model()
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    source = results_dir / "source.onnx"
    onnx.save(simple_conv_model, source)

    # Create an INT8 checkpoint with a populated sidecar pattern cache, then relocate the sidecar
    # behind a symlink through logs/.. (unreachable until logs_dir.mkdir() runs).
    seed = QDQAutotuner(simple_conv_model)
    seed.initialize(Config(default_quant_type="int8"))
    seed.submit(1.0)
    seed.set_profile_region(seed.regions[0], commit=False)
    seed.generate()
    seed.submit(0.8)
    seed.set_profile_region(None, commit=True)
    state_path = results_dir / "autotuner_state.yaml"
    seed.save_state(str(state_path))

    sidecar = results_dir / "autotuner_state_pattern_cache.yaml"
    assert sidecar.is_file()
    saved_cache = results_dir / "saved_cache.yaml"
    sidecar.rename(saved_cache)
    sidecar.symlink_to("logs/../saved_cache.yaml")
    assert not sidecar.exists()

    monkeypatch.setattr(workflows, "benchmark_onnx_model", lambda *args, **kwargs: 0.9)
    resumed = workflows.region_pattern_autotuning_workflow(
        str(results_dir / "logs" / ".." / "source.onnx"),
        output_dir=results_dir,
        num_schemes_per_region=1,
        quant_type="int8",
    )

    assert resumed.pattern_cache is not None
    assert resumed.pattern_cache.num_patterns >= 1
    assert (results_dir / "optimized_final.onnx").is_file()
