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

import errno
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from _test_utils import deploy_utils
from _test_utils.deploy_config import load_deploy_config
from _test_utils.deploy_utils import ModelDeployer, _run_deploy_via_subprocess
from huggingface_hub import constants

_SPEC = importlib.util.spec_from_file_location(
    "hf_ptq_deploy", Path(__file__).resolve().parents[2] / "examples/hf_ptq/test_deploy.py"
)
deploy = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(deploy)


@pytest.mark.parametrize(
    ("env_var", "env_value", "hub_subpath"),
    [
        (None, None, None),
        ("HF_HUB_CACHE", "hub", "hub"),
        ("HUGGINGFACE_HUB_CACHE", "hub", "hub"),
        ("HF_HOME", "home", "home/hub"),
        ("TRANSFORMERS_CACHE", "legacy", "hub"),
        ("HF_TOKEN_PATH", "token", None),  # a credential path, not a cache location
    ],
    ids=[
        "owned",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HF_HOME",
        "TRANSFORMERS_CACHE",
        "HF_TOKEN_PATH",
    ],
)
def test_deployment_cache(monkeypatch, tmp_path, env_var, env_value, hub_subpath):
    monkeypatch.chdir(tmp_path)
    for key in (
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HF_HOME",
        "HF_TOKEN_PATH",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "TRANSFORMERS_CACHE",
        "PYTORCH_TRANSFORMERS_CACHE",
        "PYTORCH_PRETRAINED_BERT_CACHE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", "hub")
    if env_var:
        monkeypatch.setenv(env_var, env_value)
    case = {"model_id": "test/model", "backends": {"vllm": {}}}
    request = SimpleNamespace(
        config=SimpleNamespace(getoption=lambda name: None),
        node=SimpleNamespace(path=Path(__file__)),
        session=SimpleNamespace(items=[]),
        param=(case, "vllm"),
    )
    monkeypatch.setattr(deploy, "_deployment_settings", lambda config: ({}, load_deploy_config()))
    expected = (tmp_path / hub_subpath).resolve() if hub_subpath else None
    snapshot = (expected or tmp_path / "hub") / "models--test--model/snapshots/staged/config.json"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("{}", encoding="utf-8")
    cache_fixture = deploy._deployment_cache.__wrapped__(request)
    cache = next(cache_fixture)
    command_fixture = deploy.command.__wrapped__(request, cache, monkeypatch)
    command = next(command_fixture)
    assert command.model_id == "test/model"
    worker_cache = Path(os.environ["HF_HUB_CACHE"])
    assert worker_cache.is_absolute()
    if env_var:
        # Relative inherited paths are resolved before workers change to tests/.
        assert Path(os.environ[env_var]) == (tmp_path / env_value).resolve()
    if expected is not None:
        assert worker_cache == expected
        assert (worker_cache / snapshot.relative_to(expected)).read_text() == "{}"
    else:
        assert worker_cache != snapshot.parents[3]
        assert worker_cache.is_dir()
    command_fixture.close()
    cache_fixture.close()
    assert snapshot.read_text() == "{}"
    if expected is None:
        assert not worker_cache.exists()


@pytest.mark.parametrize("backend", ["trtllm", "sglang"])
def test_local_eagle_draft(monkeypatch, tmp_path, backend):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODELOPT_LOCAL_EAGLE_MODEL", "drafts")
    model_id = "nvidia/Kimi-K2.6-Eagle3"
    draft = tmp_path / "drafts" / model_id
    draft.mkdir(parents=True)
    kwargs = (
        {"speculative_config": {"decoding_type": "Eagle"}}
        if backend == "trtllm"
        else {"speculative_algorithm": "EAGLE3"}
    )
    command = ModelDeployer(
        backend=backend, model_id=model_id, base_model="test/target", engine_kwargs=kwargs
    )
    arguments = {}
    monkeypatch.setattr(command, "run", lambda: arguments.update(command._engine_arguments()))
    deploy.test_kimi(command)
    actual = (
        arguments["speculative_config"]["speculative_model_dir"]
        if backend == "trtllm"
        else arguments["speculative_draft_model_path"]
    )
    assert Path(actual) == draft.resolve()
    draft.rmdir()
    command.model_id = model_id
    with pytest.raises(pytest.skip.Exception):
        deploy.test_kimi(command)


@pytest.mark.parametrize(
    ("override_yaml", "expected_private"),
    [
        (None, False),
        ("backends:\n  trtllm:\n    engine_kwargs:\n      log_level: debug\n", True),
    ],
    ids=["public-recipe", "native-override"],
)
def test_image_command_sets_private_output(monkeypatch, tmp_path, override_yaml, expected_private):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    override_path = None
    if override_yaml is not None:
        override_path = tmp_path / "overrides.yaml"
        override_path.write_text(override_yaml, encoding="utf-8")
    case = {
        "model_id": "test/image",
        "task": "image-generation",
        "revision": "0" * 40,
        "pipeline_class": "QwenImagePipeline",
        "input_config": {"prompt": "a red teapot"},
        "backends": {
            "trtllm": {
                "engine_version": "1.4.0rc3",
                "sampling_kwargs": {"width": 64, "height": 64, "num_images_per_prompt": 1},
            }
        },
    }
    request = SimpleNamespace(
        config=SimpleNamespace(getoption=lambda name: None),
        node=SimpleNamespace(path=Path(__file__)),
        session=SimpleNamespace(items=[]),
        param=(case, "trtllm"),
    )
    monkeypatch.setattr(
        deploy, "_deployment_settings", lambda config: ({}, load_deploy_config(override_path))
    )
    fixture = deploy.command.__wrapped__(request, None, monkeypatch)
    command = next(fixture)
    try:
        assert command.private_output is expected_private
        assert "private_output" not in command.config
    finally:
        fixture.close()


@pytest.mark.parametrize(
    ("backend", "field", "value", "rejected"),
    [
        ("vllm", "pipeline_parallel_size", 2, True),
        ("vllm", "prefill_context_parallel_size", 2, True),
        ("vllm", "pipeline_parallel_size", 1, False),
        ("vllm", "nnodes", 2, True),
        ("vllm", "nnodes", 1, False),
        ("vllm", "node_rank", 1, True),
        ("vllm", "node_rank", 0, False),
        ("sglang", "dp_size", 2, True),
        ("sglang", "base_gpu_id", 1, True),  # shifts which devices the ranks use
        ("sglang", "gpu_id_step", 2, True),  # skips devices between ranks
        ("sglang", "base_gpu_id", 0, False),
        ("vllm", "distributed_executor_backend", "ray", True),  # cluster-owned actors
        ("vllm", "distributed_executor_backend", "external_launcher", True),
        ("vllm", "distributed_executor_backend", "mp", False),  # local children
        ("vllm", "distributed_executor_backend", None, False),  # explicit YAML null
        ("trtllm", "context_parallel_size", 4, True),
        ("trtllm", "device_ids", [1], True),
        ("trtllm", "device_ids", None, False),
        ("trtllm", "gpus_per_node", 8, False),
        ("sglang", "ep_size", 2, False),  # expert parallel shares the TP ranks
    ],
)
def test_text_deploy_topology_overrides(backend, field, value, rejected):
    kwargs = {"tensor_parallel_size": 2, "engine_kwargs": {field: value}}
    if rejected:
        with pytest.raises(ValueError, match="this harness cannot perform"):
            ModelDeployer(backend=backend, model_id="test/model", **kwargs)
    else:
        ModelDeployer(backend=backend, model_id="test/model", **kwargs)


def test_sglang_layernorm_sp_defaults_ep_size_to_tp():
    deployer = ModelDeployer(
        backend="sglang",
        model_id="test/model",
        tensor_parallel_size=4,
        engine_kwargs={"enable_layernorm_sp": True},
    )
    assert deployer._engine_arguments()["ep_size"] == 4


def test_vllm_uni_executor_requires_tp1():
    ModelDeployer(
        backend="vllm",
        model_id="test/model",
        tensor_parallel_size=1,
        engine_kwargs={"distributed_executor_backend": "uni"},
    )
    with pytest.raises(ValueError, match="uni executor"):
        ModelDeployer(
            backend="vllm",
            model_id="test/model",
            tensor_parallel_size=2,
            engine_kwargs={"distributed_executor_backend": "uni"},
        )


def test_config_unlink_error_does_not_mask_cleanup_error(monkeypatch):
    def _fail_capture(*_args, **_kwargs):
        raise deploy_utils.ProcessGroupCleanupError("workers survived")

    def _fail_unlink(_path):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(deploy_utils, "_run_capturing", _fail_capture)
    monkeypatch.setattr(deploy_utils.os, "unlink", _fail_unlink)
    with pytest.raises(deploy_utils.ProcessGroupCleanupError, match="workers survived"):
        _run_deploy_via_subprocess("vllm", model_id="test/model")


def test_tokenizer_source_honors_engine_overrides(tmp_path):
    deployer = ModelDeployer(
        backend="sglang",
        model_id="test/model",
        base_model="test/target",
        engine_kwargs={"tokenizer_path": "/staged/tokenizer"},
    )
    assert deployer._tokenizer_source() == "/staged/tokenizer"
    revised = ModelDeployer(
        backend="trtllm",
        model_id="test/model",
        engine_kwargs={
            "tokenizer": "other/tok",
            "revision": "model-rev",
            "tokenizer_revision": "tok-rev",
        },
    )
    assert revised._tokenizer_source() == "other/tok"
    assert revised._resolved_load_kwargs("other/tok", for_tokenizer=True) == {
        "trust_remote_code": False,
        "revision": "tok-rev",
    }
    assert revised._resolved_load_kwargs("test/model") == {
        "trust_remote_code": False,
        "revision": "model-rev",
    }
    # A separate tokenizer repo without tokenizer_revision does not inherit model revision.
    separate = ModelDeployer(
        backend="trtllm",
        model_id="test/model",
        engine_kwargs={"tokenizer": "other/tok", "revision": "model-rev"},
    )
    assert separate._resolved_load_kwargs("other/tok", for_tokenizer=True) == {
        "trust_remote_code": False,
    }
    # SGLang applies revision to tokenizer_path as well.
    sglang_separate = ModelDeployer(
        backend="sglang",
        model_id="test/model",
        engine_kwargs={"tokenizer_path": "other/tok", "revision": "rev1"},
    )
    assert sglang_separate._resolved_load_kwargs("other/tok", for_tokenizer=True) == {
        "trust_remote_code": False,
        "revision": "rev1",
    }
    # A local-path source cannot take a Hub revision.
    local = ModelDeployer(backend="vllm", model_id=str(tmp_path), engine_kwargs={"revision": "x"})
    assert "revision" not in local._resolved_load_kwargs(str(tmp_path), for_tokenizer=True)
    assert "revision" not in local._engine_arguments()
    hub_model = ModelDeployer(
        backend="vllm", model_id="test/model", engine_kwargs={"revision": "x"}
    )
    assert hub_model._resolved_load_kwargs("test/model", for_tokenizer=True) == {
        "trust_remote_code": False,
        "revision": "x",
    }
    assert hub_model._engine_arguments()["revision"] == "x"
    assert hub_model._tokenizer_source() == "test/model"


def test_sglang_reuses_engine_tokenizer_for_pinned_separate_tokenizer(monkeypatch):
    seen = {}

    class _EngineTokenizer:
        chat_template = "custom-template"

        def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=True):
            assert not tokenize and add_generation_prompt
            return f"rendered:{conversation[0]['content']}"

    class _FakeEngine:
        def __init__(self, **kwargs):
            seen["init"] = kwargs
            self.tokenizer_manager = SimpleNamespace(tokenizer=_EngineTokenizer())

        def generate(self, prompts, **_kwargs):
            seen["prompts"] = prompts
            return [{"text": "ok"} for _ in prompts]

        def shutdown(self):
            seen["shutdown"] = True

    fake_sglang = ModuleType("sglang")
    fake_sglang.Engine = _FakeEngine
    monkeypatch.setitem(sys.modules, "sglang", fake_sglang)
    fake_transformers = ModuleType("transformers")

    class _ForbiddenAutoTokenizer:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            raise AssertionError("Should reuse SGLang's loaded tokenizer")

    fake_transformers.AutoTokenizer = _ForbiddenAutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    deployer = ModelDeployer(
        backend="sglang",
        model_id="org/model",
        engine_kwargs={"tokenizer_path": "other/tok", "revision": "rev-pinned"},
    )
    deployer._deploy_sglang_impl()
    assert seen["init"]["model_path"] == "org/model"
    assert seen["init"]["tokenizer_path"] == "other/tok"
    assert seen["init"]["revision"] == "rev-pinned"
    assert all(p.startswith("rendered:") for p in seen["prompts"])
    assert seen["shutdown"] is True


@pytest.mark.parametrize("fail_step", ["dump", "mkstemp"])
def test_private_payload_write_failure_hides_secret_from_locals(monkeypatch, fail_step):
    secret = "sentinel-private-payload-secret"

    def _fail_io(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    if fail_step == "dump":
        monkeypatch.setattr(json, "dump", _fail_io)
    else:
        monkeypatch.setattr(deploy_utils.tempfile, "mkstemp", _fail_io)
    with pytest.raises(OSError, match="No space left on device") as excinfo:
        _run_deploy_via_subprocess(
            "vllm",
            model_id="test/model",
            engine_kwargs={"extra_headers": {"Authorization": secret}},
            private_output=True,
        )
    formatted = "".join(traceback.format_exception(excinfo.value))
    assert secret not in formatted
    tb = excinfo.value.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == deploy_utils.__file__:
            assert secret not in repr(tb.tb_frame.f_locals)
        tb = tb.tb_next


@pytest.mark.parametrize(
    ("backend", "engine_kwargs", "extract"),
    [
        (
            "vllm",
            {"speculative_config": {"method": "dflash"}},
            lambda k: k["speculative_config"]["model"],
        ),
        (
            "trtllm",
            {"speculative_config": {"decoding_type": "DFlash"}},
            lambda k: k["speculative_config"]["speculative_model"],
        ),
        (
            "sglang",
            {"speculative_algorithm": "DFLASH"},
            lambda k: k["speculative_draft_model_path"],
        ),
    ],
)
def test_draft_revision_resolves_pinned_snapshot_across_backends(
    monkeypatch, tmp_path, backend, engine_kwargs, extract
):
    snap = str(tmp_path / "pinned-draft")
    calls = []

    def _fake_snapshot_download(*, repo_id, revision):
        calls.append((repo_id, revision))
        return snap

    fake_hub = ModuleType("huggingface_hub")
    fake_hub.snapshot_download = _fake_snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    sha = "a" * 40
    deployer = ModelDeployer(
        backend=backend,
        model_id="org/draft",
        base_model="org/target",
        draft_revision=sha,
        engine_kwargs=engine_kwargs,
    )
    assert extract(deployer._engine_arguments()) == snap
    assert calls == [("org/draft", sha)]

    # Already-staged local draft paths bypass snapshot_download.
    staged = tmp_path / "local-draft"
    staged.mkdir()
    local_deployer = ModelDeployer(
        backend=backend,
        model_id=str(staged),
        base_model="org/target",
        draft_revision=sha,
        engine_kwargs=engine_kwargs,
    )
    assert extract(local_deployer._engine_arguments()) == str(staged)
    assert len(calls) == 1
