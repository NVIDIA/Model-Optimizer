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

import importlib.metadata
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from _test_utils import deploy_utils
from _test_utils.deploy_config import load_deploy_config
from _test_utils.deploy_utils import ModelDeployer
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
    case = {"model_id": "test/model", "base_model": "test/selected-base", "backends": {"vllm": {}}}
    node = SimpleNamespace(
        path=Path(__file__), callspec=SimpleNamespace(params={"command": (case, "vllm")})
    )
    request = SimpleNamespace(
        config=SimpleNamespace(getoption=lambda name: None),
        node=node,
        session=SimpleNamespace(items=[node]),
        param=(case, "vllm"),
    )
    monkeypatch.setattr(deploy, "_deployment_settings", lambda config: ({}, load_deploy_config()))
    expected = (tmp_path / hub_subpath).resolve() if hub_subpath else None
    repo_dir = (expected or tmp_path / "hub") / "models--test--model"
    snapshot = repo_dir / "snapshots/staged/config.json"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("{}", encoding="utf-8")
    staged_blob = repo_dir / "blobs/staged-blob"
    staged_blob.parent.mkdir(parents=True)
    staged_blob.write_text("old-weights", encoding="utf-8")
    main_ref = repo_dir / "refs/main"
    main_ref.parent.mkdir(parents=True)
    main_ref.write_text("staged", encoding="utf-8")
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
    # Selected repos (new repo or new revision inside an existing repo) are cleaned up;
    # unrelated repos written into a shared caller cache by another job are left untouched.
    selected_new = worker_cache / "models--test--selected-base/snapshots/new/config.json"
    selected_new.parent.mkdir(parents=True)
    selected_new.write_text("{}", encoding="utf-8")
    unselected_repo = worker_cache / "models--test--downloaded/snapshots/new/config.json"
    unselected_repo.parent.mkdir(parents=True)
    unselected_repo.write_text("{}", encoding="utf-8")
    new_rev = worker_cache / "models--test--model/snapshots/new/config.json"
    new_rev.parent.mkdir(parents=True)
    new_rev.write_text("{}", encoding="utf-8")
    new_blob = worker_cache / "models--test--model/blobs/new-blob"
    new_blob.parent.mkdir(parents=True, exist_ok=True)
    new_blob.write_text("new-weights", encoding="utf-8")
    worker_ref = worker_cache / "models--test--model/refs/main"
    worker_ref.parent.mkdir(parents=True, exist_ok=True)
    worker_ref.write_text("new", encoding="utf-8")
    command_fixture.close()
    cache_fixture.close()
    # Pre-existing snapshots, blobs, and refs in the cache are restored/preserved.
    assert snapshot.read_text() == "{}"
    assert staged_blob.read_text() == "old-weights"
    if env_var == "TRANSFORMERS_CACHE":
        assert selected_new.exists()
        assert unselected_repo.exists()
        assert new_rev.exists()
        assert new_blob.exists()
        assert main_ref.read_text() == "new"
    else:
        assert not selected_new.exists()
        assert not new_rev.exists()
        assert not new_blob.exists()
        assert main_ref.read_text() == "staged"
        if expected is not None:
            assert unselected_repo.exists()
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


def test_trtllm_reuses_engine_tokenizer(monkeypatch):
    seen = {}

    class _WrappedEngineTokenizer:
        def __init__(self, chat_template="custom-template"):
            self.tokenizer = SimpleNamespace(chat_template=chat_template)

        def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=True):
            assert self.tokenizer.chat_template is not None
            assert not tokenize and add_generation_prompt
            return f"rendered:{conversation[0]['content']}"

    def _install_fake_trtllm(engine_tokenizer):
        class _FakeLLM:
            def __init__(self, **kwargs):
                seen["init"] = kwargs
                self.tokenizer = engine_tokenizer

            def generate(self, prompts, _sampling_params):
                seen["prompts"] = prompts
                return [
                    SimpleNamespace(prompt=p, outputs=[SimpleNamespace(text="ok")]) for p in prompts
                ]

            def shutdown(self):
                seen["shutdown"] = True

        fake_trtllm = ModuleType("tensorrt_llm")
        fake_trtllm.LLM = _FakeLLM
        fake_trtllm.SamplingParams = lambda **kwargs: SimpleNamespace(**kwargs)
        fake_llmapi = ModuleType("tensorrt_llm.llmapi")
        fake_llmapi.CudaGraphConfig = lambda **kwargs: SimpleNamespace(**kwargs)
        fake_llmapi.EagleDecodingConfig = SimpleNamespace(model_fields={})
        fake_llmapi.KvCacheConfig = lambda **kwargs: SimpleNamespace(**kwargs)
        monkeypatch.setitem(sys.modules, "tensorrt_llm", fake_trtllm)
        monkeypatch.setitem(sys.modules, "tensorrt_llm.llmapi", fake_llmapi)

    fake_transformers = ModuleType("transformers")

    class _ForbiddenAutoTokenizer:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):
            raise AssertionError("Should reuse TensorRT-LLM's loaded tokenizer")

    fake_transformers.AutoTokenizer = _ForbiddenAutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    _install_fake_trtllm(_WrappedEngineTokenizer(chat_template="custom-template"))
    deployer = ModelDeployer(backend="trtllm", model_id="org/model")
    deployer._deploy_trtllm_impl()
    assert all(p.startswith("rendered:") for p in seen["prompts"])
    assert seen["shutdown"] is True

    seen.clear()
    _install_fake_trtllm(_WrappedEngineTokenizer(chat_template=None))
    deployer._deploy_trtllm_impl()
    assert all(not p.startswith("rendered:") for p in seen["prompts"])
    assert seen["shutdown"] is True

    fallback_calls = []

    class _FallbackTokenizer:
        chat_template = "fallback-template"

        @staticmethod
        def apply_chat_template(conversation, tokenize=False, add_generation_prompt=True):
            assert not tokenize and add_generation_prompt
            return f"fallback:{conversation[0]['content']}"

    class _RecordingAutoTokenizer:
        @staticmethod
        def from_pretrained(source, **kwargs):
            fallback_calls.append((source, kwargs))
            return _FallbackTokenizer()

    fake_transformers.AutoTokenizer = _RecordingAutoTokenizer
    seen.clear()
    _install_fake_trtllm(None)
    deployer._deploy_trtllm_impl()
    assert fallback_calls == [("org/model", {"trust_remote_code": False})]
    assert all(p.startswith("fallback:") for p in seen["prompts"])
    assert seen["shutdown"] is True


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


def _load_root_conftest(request):
    root_conftest = Path(__file__).resolve().parents[2] / "conftest.py"
    for plugin in request.config.pluginmanager.get_plugins():
        if getattr(plugin, "__file__", None) and Path(plugin.__file__).resolve() == root_conftest:
            return plugin
    spec = importlib.util.spec_from_file_location("modelopt_tests_conftest", root_conftest)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeItem:
    def __init__(self, path: Path, markers=()):
        self.path = path
        self.keywords = {mark.name: mark for mark in markers}
        self._markers = list(markers)

    def get_closest_marker(self, name: str):
        for mark in self._markers:
            if mark.name == name:
                return mark
        return None

    def add_marker(self, marker):
        self._markers.append(marker)
        self.keywords[marker.name] = marker


@pytest.mark.parametrize(
    ("env_timeout", "expected_deploy", "expected_sibling"),
    [(None, 14400, 300), ("7200", 7200, 7200), ("21600", 21600, 21600)],
    ids=["default", "override-shorter", "override-longer"],
)
def test_deploy_timeout_resolution(
    request, monkeypatch, env_timeout, expected_deploy, expected_sibling
):
    if env_timeout is None:
        monkeypatch.delenv("MODELOPT_QA_TEST_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("MODELOPT_QA_TEST_TIMEOUT", env_timeout)
    root_conftest = _load_root_conftest(request)
    deploy_path = Path(deploy.__file__).resolve()
    sibling_path = deploy_path.with_name("test_hf_ptq_args.py")
    deploy_item = _FakeItem(deploy_path, markers=[pytest.mark.release])
    sibling_item = _FakeItem(sibling_path)
    explicit_item = _FakeItem(deploy_path, markers=[pytest.mark.release, pytest.mark.timeout(900)])
    config = SimpleNamespace(getoption=lambda name: name == "--run-release")

    root_conftest.pytest_collection_modifyitems(config, [deploy_item, sibling_item, explicit_item])

    assert deploy_item.get_closest_marker("timeout").args == (expected_deploy,)
    assert sibling_item.get_closest_marker("timeout").args == (expected_sibling,)
    assert explicit_item.get_closest_marker("timeout").args == (900,)
    raw_marks = (
        deploy.pytestmark if isinstance(deploy.pytestmark, (list, tuple)) else [deploy.pytestmark]
    )
    assert {mark.name for mark in raw_marks} == {"release"}
    qwen_marks = getattr(deploy.test_qwen_image_nvfp4, "pytestmark", [])
    assert all(mark.name != "timeout" for mark in qwen_marks)


@pytest.mark.parametrize(
    ("installed_version", "should_skip"),
    [
        ("0.32.0", True),
        ("0.32.0+cu128", True),
        ("0.33.0", False),
        ("0.33.0rc1.dev2+g1234", False),
        ("0.35.0", False),
        (None, False),
        ("custom-nightly", False),
    ],
)
def test_nemotron_dory_engine_version_gate(monkeypatch, installed_version, should_skip):
    def _fake_version(package):
        if installed_version is None:
            raise importlib.metadata.PackageNotFoundError(package)
        return installed_version

    monkeypatch.setattr(importlib.metadata, "version", _fake_version)
    ran = []
    command = SimpleNamespace(
        model_id="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4",
        backend="vllm",
        run=lambda: ran.append("vllm"),
    )

    if should_skip:
        with pytest.raises(pytest.skip.Exception):
            deploy.test_nemotron_dory(command)
        assert not ran
    else:
        deploy.test_nemotron_dory(command)
        assert ran == ["vllm"]


@pytest.mark.parametrize(
    ("test_fn", "model_id", "backend", "installed_version", "should_skip"),
    [
        (deploy.test_deepseek, "nvidia/DeepSeek-V4-Flash-0731-NVFP4", "vllm", "0.27.1", True),
        (deploy.test_deepseek, "nvidia/DeepSeek-V4-Flash-0731-NVFP4", "vllm", "0.28.0", False),
        (deploy.test_deepseek, "nvidia/DeepSeek-V4-Flash-0731-NVFP4", "sglang", "0.5.19", False),
        (deploy.test_deepseek, "nvidia/DeepSeek-R1-0528-FP4", "vllm", "0.27.1", False),
        (
            deploy.test_deepseek_v41_flash,
            "nvidia/DeepSeek-V4.1-Flash-NVFP4",
            "vllm",
            "0.34.0",
            True,
        ),
        (
            deploy.test_deepseek_v41_flash,
            "nvidia/DeepSeek-V4.1-Flash-NVFP4",
            "vllm",
            "0.35.0",
            False,
        ),
        (
            deploy.test_deepseek_v41_flash,
            "nvidia/DeepSeek-V4.1-Flash-NVFP4",
            "vllm",
            "0.35.0rc1.dev4+g1234",
            False,
        ),
        (
            deploy.test_deepseek_v41_flash,
            "nvidia/DeepSeek-V4.1-Flash-NVFP4",
            "sglang",
            "0.5.23",
            True,
        ),
        (
            deploy.test_deepseek_v41_flash,
            "nvidia/DeepSeek-V4.1-Flash-NVFP4",
            "sglang",
            "1.0.0",
            False,
        ),
        (
            deploy.test_deepseek_v41_flash,
            "nvidia/DeepSeek-V4.1-Flash-NVFP4",
            "trtllm",
            "1.4.0rc0",
            True,
        ),
        (
            deploy.test_deepseek_v41_flash,
            "nvidia/DeepSeek-V4.1-Flash-NVFP4",
            "trtllm",
            "1.4.0rc1",
            False,
        ),
        (deploy.test_deepseek_v41_flash, "nvidia/DeepSeek-V4.1-Flash-NVFP4", "vllm", None, False),
        (
            deploy.test_deepseek_v41_flash,
            "nvidia/DeepSeek-V4.1-Flash-NVFP4",
            "vllm",
            "custom-nightly",
            False,
        ),
    ],
)
def test_deepseek_v4_engine_version_gates(
    monkeypatch, test_fn, model_id, backend, installed_version, should_skip
):
    def _fake_version(package):
        if installed_version is None:
            raise importlib.metadata.PackageNotFoundError(package)
        return installed_version

    monkeypatch.setattr(importlib.metadata, "version", _fake_version)
    ran = []
    command = SimpleNamespace(
        model_id=model_id,
        backend=backend,
        run=lambda: ran.append((model_id, backend)),
    )

    if should_skip:
        with pytest.raises(pytest.skip.Exception):
            test_fn(command)
        assert not ran
    else:
        test_fn(command)
        assert ran == [(model_id, backend)]


def test_deploy_subprocess_streams_python_output_before_exit(monkeypatch, tmp_path):
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    gate = tmp_path / "release"
    child_code = "\n".join(
        [
            "import pathlib, sys, time",
            "print('streamed-before-exit')",
            "gate = pathlib.Path(sys.argv[1])",
            "deadline = time.monotonic() + 5.0",
            "while not gate.exists() and time.monotonic() < deadline:",
            "    time.sleep(0.01)",
            "sys.exit(0 if gate.exists() else 2)",
        ]
    )
    real_run_capturing = deploy_utils._run_capturing

    def _run_python_child(_cmd, cwd, env):
        return real_run_capturing([sys.executable, "-c", child_code, str(gate)], cwd, env)

    stdout = sys.stdout
    state = {"written": False}

    class _StreamingStdout:
        def write(self, data):
            if "streamed-before-exit" in data:
                state["written"] = True
            return stdout.write(data)

        def flush(self):
            res = stdout.flush()
            if state["written"] and not gate.exists():
                gate.write_text("ok", encoding="utf-8")
            return res

    monkeypatch.setattr(deploy_utils, "_run_capturing", _run_python_child)
    monkeypatch.setattr(sys, "stdout", _StreamingStdout())

    deploy_utils._run_deploy_via_subprocess("vllm", model_id="org/model")
    assert gate.exists()


@pytest.mark.parametrize(
    ("backend", "installed_version", "should_skip"),
    [
        ("vllm", "0.29.0", True),
        ("sglang", "0.5.19", True),
        ("trtllm", "1.4.0rc1", True),
        ("trtllm", "1.4.0rc0.dev5", True),
        ("vllm", "0.30.0", False),
        ("vllm", "0.30.0rc1.dev4+g1234", False),
        ("sglang", "1.0.0", False),
        ("trtllm", "1.4.0rc2", False),
        ("trtllm", "1.4.0rc6", False),
        ("vllm", None, False),
        ("vllm", "custom-nightly", False),
    ],
)
def test_glm_5_3_flash_engine_version_gate(monkeypatch, backend, installed_version, should_skip):
    def _fake_version(package):
        if installed_version is None:
            raise importlib.metadata.PackageNotFoundError(package)
        return installed_version

    monkeypatch.setattr(importlib.metadata, "version", _fake_version)
    ran = []
    command = SimpleNamespace(
        model_id="nvidia/GLM-5.3-Flash-NVFP4",
        backend=backend,
        run=lambda: ran.append(backend),
    )

    if should_skip:
        with pytest.raises(pytest.skip.Exception):
            deploy.test_glm_5_3_flash(command)
        assert not ran
    else:
        deploy.test_glm_5_3_flash(command)
        assert ran == [backend]
