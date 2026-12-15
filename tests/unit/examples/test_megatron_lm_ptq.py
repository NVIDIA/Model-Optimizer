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


import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from modelopt.recipe.presets import resolve_ptq_config

_SCRIPT = Path(__file__).resolve().parents[3] / "examples" / "megatron_lm" / "quantize.py"
_SPEC = importlib.util.spec_from_file_location("native_megatron_ptq", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
ptq = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ptq)


def test_native_ptq_help_does_not_need_megatron(capsys):
    with pytest.raises(SystemExit) as error:
        ptq.get_args(["--help"])
    assert error.value.code == 0
    assert "--megatron_checkpoint" in capsys.readouterr().out


def test_native_ptq_recipe_controls_quantization():
    recipe = "general/ptq/fp8_default-kv_fp8"
    expected = resolve_ptq_config(recipe, None)
    assert expected["algorithm"] == "max"
    assert resolve_ptq_config(recipe, "INT8_DEFAULT_CFG", weight_only=True) == expected
    assert (
        resolve_ptq_config(None, "INT8_DEFAULT_CFG", weight_only=True)["quant_cfg"]
        != (resolve_ptq_config(None, "INT8_DEFAULT_CFG")["quant_cfg"])
    )


@pytest.mark.parametrize("use_hf", [False, True], ids=["native", "hf"])
def test_checkpoint_sources_use_native_ptq(tmp_path, monkeypatch, use_hf):
    monkeypatch.syspath_prepend(str(_SCRIPT.parent))
    hf_import = importlib.import_module("hf_import")
    source = tmp_path / "source"
    output = tmp_path / "output"
    tracker = source / "latest_checkpointed_iteration.txt"
    if use_hf:
        input_args = [
            "--hf_model_name_or_path",
            "synthetic/tiny-model",
            "--hf_import_path",
            str(source),
        ]
    else:
        input_args = ["--megatron_checkpoint", str(source)]
        source.mkdir()
        tracker.write_text("0")

    args = ptq.get_args(
        [
            *input_args,
            "--export_megatron_path",
            str(output),
            "--quant_cfg",
            "INT8_WEIGHT_ONLY_CFG",
        ]
    )

    def import_checkpoint(model_id, checkpoint, *, trust_remote_code):
        assert use_hf
        assert model_id == "synthetic/tiny-model"
        assert not trust_remote_code
        checkpoint.mkdir()
        tracker.write_text("0")
        return checkpoint

    def setup():
        assert tracker.read_text() == "0"

    def native_ptq(args):
        assert args.megatron_checkpoint == source
        assert args.quant_cfg == "INT8_WEIGHT_ONLY_CFG"
        args.export_megatron_path.mkdir()

    monkeypatch.setattr(hf_import, "import_hf_checkpoint", import_checkpoint)
    monkeypatch.setattr(ptq.dist, "setup", setup)
    monkeypatch.setattr(ptq.dist, "cleanup", lambda: None)
    monkeypatch.setattr(ptq, "main", native_ptq)

    ptq.run(args)

    assert output.is_dir()


def test_hf_import_and_export_paths_must_be_separate(tmp_path):
    with pytest.raises(SystemExit) as error:
        ptq.get_args(
            [
                "--hf_model_name_or_path",
                "synthetic/tiny-model",
                "--hf_import_path",
                str(tmp_path / "output" / "source"),
                "--export_megatron_path",
                str(tmp_path / "output"),
                "--quant_cfg",
                "INT8_WEIGHT_ONLY_CFG",
            ]
        )

    assert error.value.code == 2


def test_autoquant_checks_native_topology_before_build(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_SCRIPT.parent))
    args = ptq.get_args(
        [
            "--megatron_checkpoint",
            str(tmp_path / "source"),
            "--export_megatron_path",
            str(tmp_path / "output"),
            "--recipe",
            "general/auto_quantize/nvfp4_fp8_at_5p4bits",
            "--ep_size",
            "2",
        ]
    )
    config = SimpleNamespace(
        transformer=SimpleNamespace(
            pipeline_model_parallel_size=2,
            context_parallel_size=1,
            num_moe_experts=4,
            moe_grouped_gemm=True,
            moe_use_grouped_tensor=True,
        )
    )
    with pytest.raises(ValueError, match="PP=1 and CP=1"):
        ptq._configure_autoquant_model(config, args=args)
    config.transformer.pipeline_model_parallel_size = 1
    ptq._configure_autoquant_model(config, args=args)
    assert config.transformer.expert_model_parallel_size == 2
    assert not config.transformer.moe_grouped_gemm
    assert not config.transformer.moe_use_grouped_tensor


def test_hf_import_and_autoquant_scores_must_be_separate(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_SCRIPT.parent))
    with pytest.raises(SystemExit) as error:
        ptq.get_args(
            [
                "--hf_model_name_or_path",
                "synthetic/tiny-model",
                "--hf_import_path",
                str(tmp_path / "import"),
                "--export_megatron_path",
                str(tmp_path / "output"),
                "--recipe",
                "general/auto_quantize/nvfp4_fp8_at_5p4bits",
                "--auto_quantize_checkpoint",
                str(tmp_path / "import" / "scores"),
            ]
        )
    assert error.value.code == 2
