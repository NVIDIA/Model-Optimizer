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

import json
import traceback

import pytest
from _test_utils.deploy_config import (
    RESERVED_ENGINE_FIELDS,
    engine_tp_kwargs,
    load_deploy_cases,
    load_deploy_config,
    resolve_deploy_config,
)
from _test_utils.image_deploy_utils import _IMAGE_RESERVED_ENGINE_FIELDS


@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm"])
@pytest.mark.parametrize("scenario", ["defaults", "yaml", "cli", "conflicting_tp"])
def test_deploy_config_resolution(tmp_path, backend, scenario):
    context_key = {"vllm": "max_model_len", "sglang": "context_length", "trtllm": "max_seq_len"}[
        backend
    ]
    nullable_key = "quant_config" if backend == "trtllm" else "quantization"
    catalog = tmp_path / "cases"
    (catalog / "family").mkdir(parents=True)
    (catalog / "templates.yaml").write_text(
        f"{backend}:\n  smoke:\n    engine_kwargs: {{{context_key}: 1024}}\n"
        "    sampling_kwargs: {top_p: 0.9}\n",
        encoding="utf-8",
    )
    (catalog / "family" / "model.yaml").write_text(
        f"""test_deploy:
  - model_id: test/model
    tensor_parallel_size: 8
    mini_sm: 100
    backends:
      {backend}:
        template: smoke
        engine_kwargs:
          {context_key}: 4096
""",
        encoding="utf-8",
    )
    (catalog / "family" / "other.yaml").write_text(
        f"test_deploy:\n  - model_id: test/other\n    backends:\n      {backend}: {{}}\n",
        encoding="utf-8",
    )
    cases = load_deploy_cases(catalog)["test_deploy"]
    assert [case["model_id"] for case in cases] == ["test/model", "test/other"]
    assert cases[1]["backends"][backend] == {}
    case = cases[0]
    overrides = load_deploy_config()
    if scenario != "defaults":
        run = tmp_path / "run.yaml"
        tp_key = "tp_size" if backend == "sglang" else "tensor_parallel_size"
        conflicting_tp = f"      {tp_key}: 2\n" if scenario == "conflicting_tp" else ""
        run.write_text(
            f"""run:
  backend: {backend}
  tensor_parallel_size: 4
backends:
  {backend}:
    engine_kwargs:
      {context_key}: 2048
      {nullable_key}: null
{conflicting_tp}    sampling_kwargs:
      temperature: 0
""",
            encoding="utf-8",
        )
        if scenario == "conflicting_tp":
            with pytest.raises(ValueError, match="outside engine_kwargs"):
                load_deploy_config(run)
            return
        overrides = load_deploy_config(run)
    cli_tp = 2 if scenario == "cli" else None
    resolved = resolve_deploy_config(case, backend, overrides, tensor_parallel_size=cli_tp)
    expected_tp = {"defaults": 8, "yaml": 4, "cli": 2}[scenario]
    assert resolved["tensor_parallel_size"] == expected_tp
    assert engine_tp_kwargs(backend, resolved["tensor_parallel_size"]) == {
        "tp_size" if backend == "sglang" else "tensor_parallel_size": expected_tp
    }
    assert resolved["model_id"] == "test/model"
    assert resolved["mini_sm"] == 100
    expected_engine = {context_key: 4096}
    if scenario != "defaults":
        expected_engine = {context_key: 2048, nullable_key: None}
    assert resolved["engine_kwargs"] == expected_engine
    expected_sampling = (
        {"top_p": 0.9} if scenario == "defaults" else {"top_p": 0.9, "temperature": 0}
    )
    assert resolved["sampling_kwargs"] == expected_sampling
    assert case["tensor_parallel_size"] == 8


@pytest.mark.parametrize(
    ("templates_relpath", "templates_body", "backend_body", "expected"),
    [
        ("templates.yaml", "vllm:\n  smoke:\n    mini_sm: 100\n", "template: smoke", "mini_sm"),
        (
            "templates.yaml",
            "vllm:\n  smoke:\n    engine_kwargs: {}\n",
            "template: secret-template-value",
            "unknown template",
        ),
        (
            "qwen/templates.yaml",
            "vllm:\n  smoke:\n    engine_kwargs: {}\n",
            "template: smoke",
            "must live in",
        ),
        (
            "templates.yml",
            "vllm:\n  smoke:\n    engine_kwargs: {}\n",
            "template: smoke",
            "must live in",
        ),
    ],
)
def test_deploy_template_validation(
    tmp_path, templates_relpath, templates_body, backend_body, expected
):
    template_path = tmp_path / templates_relpath
    template_path.parent.mkdir(parents=True, exist_ok=True)
    template_path.write_text(templates_body, encoding="utf-8")
    (tmp_path / "model.yaml").write_text(
        f"test_deploy:\n  - model_id: test/model\n    backends:\n      vllm:\n        {backend_body}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=expected) as error:
        load_deploy_cases(tmp_path)
    if "secret-template-value" in backend_body:
        assert "secret-template-value" not in str(error.value)


@pytest.mark.parametrize(
    ("kv_override", "expected", "error_check"),
    [
        (
            {"free_gpu_memory_fraction": "secret-override-value"},
            None,
            (
                "test/model.trtllm.engine_kwargs.kv_cache_config",
                "['enable_block_reuse', 'mamba_state_config']",
            ),
        ),
        (
            {
                "enable_block_reuse": True,
                "free_gpu_memory_fraction": 0.8,
                "mamba_state_config": {"enable_branch_snapshot": "secret-override-value"},
            },
            None,
            (
                "test/model.trtllm.engine_kwargs.kv_cache_config.mamba_state_config",
                "['max_slots']",
            ),
        ),
        (
            {
                "enable_block_reuse": False,
                "free_gpu_memory_fraction": 0.9,
                "mamba_state_config": {"enable_branch_snapshot": False, "max_slots": 8},
            },
            {
                "enable_block_reuse": False,
                "free_gpu_memory_fraction": 0.9,
                "mamba_state_config": {"enable_branch_snapshot": False, "max_slots": 8},
            },
            None,
        ),
        (
            {
                "enable_block_reuse": True,
                "free_gpu_memory_fraction": 0.8,
                "host_cache_size": 0,
                "mamba_state_config": {
                    "enable_branch_snapshot": True,
                    "max_slots": 4,
                    "extra_flag": True,
                },
            },
            {
                "enable_block_reuse": True,
                "free_gpu_memory_fraction": 0.8,
                "host_cache_size": 0,
                "mamba_state_config": {
                    "enable_branch_snapshot": True,
                    "max_slots": 4,
                    "extra_flag": True,
                },
            },
            None,
        ),
        (None, None, None),
    ],
    ids=["missing-key", "missing-deep-key", "complete", "extra-keys", "non-mapping-null"],
)
def test_deploy_template_nested_override(tmp_path, kv_override, expected, error_check):
    (tmp_path / "templates.yaml").write_text(
        """trtllm:
  pytorch:
    engine_kwargs:
      backend: pytorch
      kv_cache_config:
        enable_block_reuse: true
        free_gpu_memory_fraction: 0.8
        mamba_state_config:
          enable_branch_snapshot: true
          max_slots: 4
""",
        encoding="utf-8",
    )
    (tmp_path / "model.yaml").write_text(
        "test_deploy:\n"
        "  - model_id: test/model\n"
        "    backends:\n"
        "      trtllm:\n"
        "        template: pytorch\n"
        "        engine_kwargs:\n"
        f"          kv_cache_config: {json.dumps(kv_override)}\n"
        "  - model_id: test/inline\n"
        "    backends:\n"
        "      trtllm:\n"
        "        engine_kwargs:\n"
        "          kv_cache_config: {dtype: fp8}\n",
        encoding="utf-8",
    )
    if error_check is not None:
        with pytest.raises(ValueError) as error:
            load_deploy_cases(tmp_path)
        message = str(error.value)
        for fragment in error_check:
            assert fragment in message
        assert "secret-override-value" not in message
        return
    case, inline = load_deploy_cases(tmp_path)["test_deploy"]
    assert inline["backends"]["trtllm"]["engine_kwargs"] == {"kv_cache_config": {"dtype": "fp8"}}
    assert case["backends"]["trtllm"]["engine_kwargs"] == {
        "backend": "pytorch",
        "kv_cache_config": expected,
    }
    run = tmp_path / "run.yaml"
    run.write_text(
        "backends:\n  trtllm:\n    engine_kwargs:\n      kv_cache_config: {dtype: fp8}\n",
        encoding="utf-8",
    )
    resolved = resolve_deploy_config(case, "trtllm", load_deploy_config(run))
    assert resolved["engine_kwargs"]["kv_cache_config"] == {"dtype": "fp8"}


def test_input_config_reports_missing_prompt_deterministically(tmp_path):
    (tmp_path / "model.yaml").write_text(
        "test_deploy:\n"
        "  - model_id: test/model\n"
        "    input_config:\n"
        "      image: 123\n"
        "    backends:\n"
        "      vllm: {}\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match=r"test/model\.input_config\.prompt must be a nonempty string"
    ):
        load_deploy_cases(tmp_path)


def test_parameter_maps_reports_errors_deterministically(tmp_path):
    (tmp_path / "model.yaml").write_text(
        "test_deploy:\n"
        "  - model_id: test/model\n"
        "    backends:\n"
        "      vllm:\n"
        "        sampling_kwargs:\n"
        "          temperature: .nan\n"
        "        engine_kwargs:\n"
        "          model: evil\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside engine_kwargs"):
        load_deploy_cases(tmp_path)


def test_image_reserved_engine_fields_superset():
    assert _IMAGE_RESERVED_ENGINE_FIELDS >= RESERVED_ENGINE_FIELDS


def test_image_case_rejects_unknown_pipeline_class(tmp_path):
    (tmp_path / "image.yaml").write_text(
        "test_image:\n"
        "  - model_id: test/image\n"
        "    task: image-generation\n"
        "    revision: '0123456789abcdef0123456789abcdef01234567'\n"
        "    pipeline_class: TotallyBogusPipeline\n"
        "    input_config:\n"
        "      prompt: A red teapot.\n"
        "    backends:\n"
        "      trtllm:\n"
        "        engine_version: 1.4.0rc3\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pipeline_class"):
        load_deploy_cases(tmp_path)


def test_video_case_rejects_unsupported_backend(tmp_path):
    (tmp_path / "video.yaml").write_text(
        "test_video:\n"
        "  - model_id: test/video\n"
        "    task: video-generation\n"
        "    revision: '0123456789abcdef0123456789abcdef01234567'\n"
        "    pipeline_class: MiniMaxH3ModularPipeline\n"
        "    input_config:\n"
        "      prompt: A spinning bowl.\n"
        "    backends:\n"
        "      sglang:\n"
        "        engine_version: 1.0.1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requires backend in"):
        load_deploy_cases(tmp_path)


@pytest.mark.parametrize(
    ("mapping", "expected_tp"),
    [
        ("{<<: {tensor_parallel_size: 2, tensor_parallel_size: 4}}", None),
        ("{<<: {tensor_parallel_size: 2}, <<: {tensor_parallel_size: 4}}", None),
        ("{<<: [{backend: vllm}, {tensor_parallel_size: 4}]}", 4),
        ("{<<: {tensor_parallel_size: 2}, tensor_parallel_size: 4}", 4),
    ],
)
def test_yaml_merge_keys(tmp_path, mapping, expected_tp):
    config = tmp_path / "run.yaml"
    config.write_text(f"run: {mapping}\n", encoding="utf-8")
    if expected_tp is None:
        with pytest.raises(ValueError, match="Duplicate YAML"):
            load_deploy_config(config)
    else:
        assert load_deploy_config(config)["run"]["tensor_parallel_size"] == expected_tp


@pytest.mark.parametrize("variant", ["invalid-integer", "malformed-scalar", "duplicate-key"])
def test_yaml_errors_report_location_not_values(tmp_path, variant):
    secret = "placeholder-private-authorization"
    bodies = {
        "malformed-scalar": f'run:\n  hf_token: "{secret}" {{unclosed\n',
        "invalid-integer": f"backends:\n  vllm:\n    engine_kwargs:\n      hf_token: !!int {secret}\n",
        "duplicate-key": f'run:\n  backend: vllm\n  hf_token: "{secret}"\n  hf_token: "{secret}"\n',
    }
    config = tmp_path / "run.yaml"
    config.write_text(bodies[variant], encoding="utf-8")
    with pytest.raises(ValueError) as error:
        load_deploy_config(config)
    message = str(error.value)
    assert secret not in message
    assert str(config) in message
    assert secret not in "".join(traceback.format_exception(error.value))
    assert "line" in message and "column" in message


@pytest.mark.parametrize(
    ("yaml_body", "match"),
    [
        (
            "test_llama:\n  - model_id: org/draft\n    draft_revision: "
            + "a" * 40
            + "\n    backends:\n      trtllm: {}\n",
            "draft_revision requires base_model",
        ),
        (
            (
                "test_llama:\n  - model_id: org/draft\n    base_model: org/base\n"
                "    draft_revision: main\n    backends:\n      trtllm: {}\n"
            ),
            "40-char HF revision",
        ),
    ],
    ids=["missing-base-model", "non-sha-revision"],
)
def test_draft_revision_validation(tmp_path, yaml_body, match):
    (tmp_path / "templates.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / "case.yaml").write_text(yaml_body, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_deploy_cases(tmp_path)
