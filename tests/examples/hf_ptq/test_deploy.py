# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import os
import shutil
import tempfile
from functools import cache
from pathlib import Path

import pytest
import yaml
from _test_utils.deploy_config import load_deploy_cases, load_deploy_config, resolve_deploy_config
from _test_utils.deploy_utils import ModelDeployer, get_available_backends
from _test_utils.image_deploy_utils import ImageModelDeployer
from packaging.version import InvalidVersion, Version

pytestmark = pytest.mark.release

_BACKEND_PACKAGES = {"vllm": "vllm", "sglang": "sglang", "trtllm": "tensorrt_llm"}


def _skip_if_engine_older(command, min_versions: dict[str, str]) -> None:
    """Skip only known-incompatible installed releases; let supported and unrecognized builds run."""
    required = min_versions.get(command.backend)
    if not required:
        return
    try:
        raw = importlib.metadata.version(_BACKEND_PACKAGES[command.backend])
        installed = Version(raw)
    except (importlib.metadata.PackageNotFoundError, InvalidVersion, TypeError):
        return
    minimum = Version(required)
    same_or_newer_dev = (
        installed.is_devrelease
        and installed.epoch == minimum.epoch
        and installed.release == minimum.release
        and (minimum.pre is None or (installed.pre is not None and installed.pre >= minimum.pre))
    )
    if installed < minimum and not same_or_newer_dev:
        pytest.skip(f"{command.model_id} requires {command.backend}>={required}, found {raw}")


@cache
def _deployment_settings(config):
    groups = load_deploy_cases(Path(__file__).with_name("deploy_cases"))
    expected = {name for name in globals() if name.startswith("test_")}
    if unknown := groups.keys() - expected:
        raise ValueError(f"Unknown deployment test groups: {sorted(unknown)}")
    if missing := expected - groups.keys():
        raise ValueError(f"Missing deployment test groups: {sorted(missing)}")
    return groups, load_deploy_config(config.getoption("--deploy-config"))


def pytest_generate_tests(metafunc):
    if "command" not in metafunc.fixturenames:
        return
    try:
        groups, overrides = _deployment_settings(metafunc.config)
        tp = metafunc.config.getoption("--deploy-tp")
        if tp is not None and tp < 1:
            raise ValueError("--deploy-tp must be a positive integer")
        requested_backend = metafunc.config.getoption("--deploy-backend") or overrides["run"].get(
            "backend"
        )
        # Explicit selection must reach execution even if an engine import is broken.
        available = {requested_backend} if requested_backend else get_available_backends()
        commands = [
            pytest.param((case, backend), id=f"{case['model_id']}_{backend}")
            for case in groups[metafunc.function.__name__]
            for backend in case["backends"]
            if backend in available
        ]
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise pytest.UsageError(f"Invalid deployment configuration: {exc}") from exc
    if requested_backend and not commands:
        commands = [pytest.param(None, marks=pytest.mark.deploy_empty_group, id="no-backend-cases")]
    metafunc.parametrize("command", commands, indirect=True)


def _resolve_caller_hub_cache() -> Path | None:
    """Return the Hub cache directory selected by explicit caller env vars, if any."""
    if hub_cache := os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE"):
        return Path(hub_cache).expanduser().resolve()
    if hf_home := os.getenv("HF_HOME"):
        return Path(hf_home).expanduser().resolve() / "hub"
    return None


def _snapshot_cache_entries(
    hub: Path, repo_names
) -> dict[str, tuple[frozenset[str], dict[str, bytes]]]:
    """Record existing snapshots/blobs and ref contents for selected repos before the run."""
    existing: dict[str, tuple[frozenset[str], dict[str, bytes]]] = {}
    for name in repo_names:
        repo = hub / name
        if not repo.is_dir():
            continue
        names = set()
        for sub in ("snapshots", "blobs"):
            sub_dir = repo / sub
            if sub_dir.is_dir():
                names.update(f"{sub}/{child.name}" for child in sub_dir.iterdir())
        refs: dict[str, bytes] = {}
        refs_dir = repo / "refs"
        if refs_dir.is_dir():
            for child in refs_dir.rglob("*"):
                if child.is_file():
                    refs[child.relative_to(refs_dir).as_posix()] = child.read_bytes()
        existing[repo.name] = (frozenset(names), refs)
    return existing


def _cleanup_repo_cache(
    entry: Path, preexisting: dict[str, tuple[frozenset[str], dict[str, bytes]]]
) -> None:
    """Remove a newly downloaded repo cache or restore an existing repo to its pre-run state."""
    if entry.name not in preexisting:
        if entry.is_symlink():
            entry.unlink()
        elif entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
        return
    if not entry.is_dir():
        return
    kept, refs = preexisting[entry.name]
    for sub in ("snapshots", "blobs"):
        sub_dir = entry / sub
        if not sub_dir.is_dir():
            continue
        for child in sub_dir.iterdir():
            if f"{sub}/{child.name}" in kept:
                continue
            if child.is_symlink() or child.is_file():
                child.unlink(missing_ok=True)
            elif child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
    refs_dir = entry / "refs"
    if refs_dir.is_dir():
        for child in list(refs_dir.rglob("*")):
            if child.is_file() or child.is_symlink():
                rel = child.relative_to(refs_dir).as_posix()
                if rel not in refs:
                    child.unlink(missing_ok=True)
        for rel, content in refs.items():
            ref_path = refs_dir / rel
            ref_path.parent.mkdir(parents=True, exist_ok=True)
            if not ref_path.is_file() or ref_path.read_bytes() != content:
                ref_path.write_bytes(content)


@pytest.fixture(scope="module")
def _deployment_cache(request):
    # Legacy Transformers cache overrides take precedence over the Hub cache in some images.
    transformers_caches = (
        "TRANSFORMERS_CACHE",
        "PYTORCH_TRANSFORMERS_CACHE",
        "PYTORCH_PRETRAINED_BERT_CACHE",
    )
    offline = any(
        os.getenv(key, "").upper() in {"1", "ON", "YES", "TRUE"}
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )
    if (
        offline
        or hasattr(request.config, "workerinput")
        or any(os.getenv(key) for key in transformers_caches)
    ):
        yield None
        return

    last_consumer = {}
    for item in request.session.items:
        if item.path != request.node.path:
            continue
        parameter = item.callspec.params.get("command")
        if not isinstance(parameter, tuple):  # pytest placeholder for a group without a backend
            continue
        case, _ = parameter
        for repo_id in (case["model_id"], case.get("base_model")):
            if repo_id:
                last_consumer["models--" + repo_id.replace("/", "--")] = item

    caller_hub = _resolve_caller_hub_cache()
    if caller_hub is not None:
        caller_hub.mkdir(parents=True, exist_ok=True)
        # Preserve snapshots/blobs already staged in a caller-managed cache; remove only
        # revisions downloaded during this run once their last selected consumer finishes.
        yield caller_hub, last_consumer, _snapshot_cache_entries(caller_hub, last_consumer)
        return

    # Hub is optional during collection. Use its configured volume for large downloads.
    from huggingface_hub.constants import HF_HUB_CACHE

    hub = Path(HF_HUB_CACHE).expanduser().resolve()
    hub.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".modelopt-deploy-", dir=hub) as owned:
        yield Path(owned), last_consumer, {}


@pytest.fixture
def command(request, _deployment_cache, monkeypatch):
    """Apply run overrides only after pytest has selected this case."""
    case, backend = request.param
    _, overrides = _deployment_settings(request.config)
    params = resolve_deploy_config(
        case, backend, overrides, tensor_parallel_size=request.config.getoption("--deploy-tp")
    )
    deployer = (
        ImageModelDeployer
        if case.get("task") in {"image-generation", "video-generation"}
        else ModelDeployer
    )
    instance = deployer(**params)
    # Workers start from tests/: resolve every inherited path variable to absolute so
    # cache and credential locations (including the HF_TOKEN_PATH token override)
    # survive the cwd change.
    for key in (
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HF_HOME",
        "HF_TOKEN_PATH",
        "TRANSFORMERS_CACHE",
        "PYTORCH_TRANSFORMERS_CACHE",
        "PYTORCH_PRETRAINED_BERT_CACHE",
    ):
        if value := os.getenv(key):
            monkeypatch.setenv(key, str(Path(value).expanduser().resolve()))
    if _deployment_cache is None:
        # The Hub resolves HF_HUB_CACHE, then legacy HUGGINGFACE_HUB_CACHE and HF_HOME;
        # reuse its answer so workers and the parent agree on one absolute path.
        try:
            from huggingface_hub import constants
        except ImportError:
            constants = None
        hub_root = (
            os.getenv("HF_HUB_CACHE")
            or os.getenv("HUGGINGFACE_HUB_CACHE")
            or (os.path.join(os.getenv("HF_HOME", ""), "hub") if os.getenv("HF_HOME") else None)
            or getattr(constants, "HF_HUB_CACHE", None)
        )
        if hub_root:
            monkeypatch.setenv("HF_HUB_CACHE", str(Path(hub_root).expanduser().resolve()))
        yield instance
        return
    hub, last_consumer, preexisting = _deployment_cache
    # Every engine starts in a fresh process and reads this before importing the Hub.
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    try:
        yield instance
    finally:
        for name, consumer in list(last_consumer.items()):
            if consumer is request.node:
                del last_consumer[name]
                _cleanup_repo_cache(hub / name, preexisting)


def test_deepseek(command):
    if command.model_id == "nvidia/DeepSeek-V4-Flash-0731-NVFP4":
        _skip_if_engine_older(command, {"vllm": "0.28.0"})
    command.run()


def test_llama(command):
    command.run()


def test_qwen(command):
    command.run()


def test_qwen3_8_flash_next(command):
    command.run()


def test_qwen_image_nvfp4(command, tmp_path):
    command.run(tmp_path)


def test_gemma(command):
    command.run()


# test phi
def test_phi(command):
    command.run()


def test_kimi(command):
    if command.model_id == "nvidia/Kimi-K2.6-Eagle3" and command.backend in {"trtllm", "sglang"}:
        draft = _local_eagle_draft(command.model_id)
        if draft is not None:
            command.model_id = str(draft)
    command.run()


def test_glm(command):
    command.run()


def test_glm_5_3_flash(command):
    _skip_if_engine_older(command, {"vllm": "0.30.0", "sglang": "0.5.20", "trtllm": "1.4.0rc2"})
    command.run()


def test_minimax(command):
    command.run()


def test_llama_nemotron(command):
    command.run()


def test_medusa(command):
    command.run()


def _local_eagle_draft(model_id):
    local_root = os.getenv("MODELOPT_LOCAL_EAGLE_MODEL")
    if local_root:
        draft = (Path(local_root).expanduser() / model_id).resolve()
        if not draft.is_dir():
            pytest.skip(f"Local model not found: {draft}")
        return draft
    return None


def test_eagle(command):
    draft = _local_eagle_draft(command.model_id)
    if draft is None:
        pytest.skip("MODELOPT_LOCAL_EAGLE_MODEL is not set")
    command.model_id = str(draft)
    command.run()


def test_nvidia_nemotron_3_ultra_550b_a55b_nvfp4(command):
    command.run()


def test_wan2_2_t2v_a14b_diffusers_nvfp4(command):
    command.run()


def test_wan2_2_t2v_a14b_diffusers_fp8(command):
    command.run()


def test_diffusiongemma_26b_a4b_it_nvfp4(command):
    command.run()


def test_nemotron(command):
    command.run()


def test_nemotron_lilicorr(command):
    command.run()


def test_muse_spark_dflash2(command):
    command.run()


def test_step5_preview(command):
    command.run()


def test_nvidia_nemotron_3_ultra_550b_a55b_bf16(command):
    command.run()


def test_deepseek_v41_flash_1017(command):
    command.run()


def test_muse_glimmer(command):
    command.run()


def test_mistral(command):
    command.run()


def test_nemotron_dory(command):
    _skip_if_engine_older(command, {"vllm": "0.33.0"})
    command.run()


def test_deepseek_v41_flash(command):
    _skip_if_engine_older(command, {"vllm": "0.35.0", "sglang": "1.0.0", "trtllm": "1.4.0rc1"})
    command.run()


def test_qwen4(command):
    _skip_if_engine_older(command, {"vllm": "0.36.0rc1", "sglang": "1.0.1"})
    command.run()


def test_step3_7_flash(command):
    command.run()


def test_k_exaone(command):
    command.run()


def test_minimax_h3(command, tmp_path):
    _skip_if_engine_older(command, {"trtllm": "1.4.0rc7"})
    command.run(tmp_path)
