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

"""Tests for the policy-free vLLM capture worker bootstrap and RPC wrappers."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def worker(monkeypatch):
    """Keep the real worker bootstrap and RPC checks on both sides of model loading."""
    events = []

    class Worker:
        def load_model(self):
            events.append("load")
            if hasattr(self, "override_cache_dtype"):
                self.vllm_config.cache_config.cache_dtype = self.override_cache_dtype

    for name in ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu_worker"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setattr(sys.modules["vllm.v1.worker.gpu_worker"], "Worker", Worker, raising=False)
    target = "modelopt.torch.sparsity.attention_sparsity.plugins.vllm_mask_reuse_capture"
    monkeypatch.delitem(sys.modules, target, raising=False)
    plugins = importlib.import_module(target.rpartition(".")[0])
    monkeypatch.setattr(plugins, "vllm_mask_reuse_capture", None, raising=False)
    module = importlib.import_module(target)
    monkeypatch.setenv(module.CAPTURE_ENV, "1")
    monkeypatch.setenv(module.PLAN_ENV, "qwen3_stride2")
    monkeypatch.setenv(module.PROVIDER_ENV, "reference")
    monkeypatch.setenv("MASK_REUSE_CALIBRATION_SOURCE_ROOT", "/pinned")
    api = SimpleNamespace(
        __file__="/pinned/src/attention_backend/src/mask_reuse_vllm/reference/capture.py",
        configure_capture_runtime=lambda plan: events.append(plan),
        install_capture=lambda runner: events.append(runner),
        capture_status=lambda: {"available": True},
        begin_capture=lambda invocation: {"armed": invocation},
        drain_capture=lambda: {"records": []},
    )
    for name in ("mask_reuse_vllm.capture", "mask_reuse_vllm.reference.capture"):
        monkeypatch.setitem(sys.modules, name, api)
    instance = module.MaskReuseCaptureWorker()
    instance.model_runner = object()
    instance.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="bfloat16"))
    yield instance, api, events
    sys.modules.pop(target, None)


@pytest.mark.parametrize("provider", ["fa4", "reference"])
def test_bootstrap_and_capture_rpc(worker, monkeypatch, provider):
    instance, _, events = worker
    monkeypatch.setenv("MASK_REUSE_CALIBRATION_PROVIDER", provider)
    instance.load_model()
    expected = ["qwen3_stride2", "load"]
    if provider == "reference":
        expected.append(instance.model_runner)
    assert events == expected
    assert instance.mask_reuse_capture_status()["available"]
    invocation = {"capture_schema_version": 2}
    assert instance.mask_reuse_capture_begin(invocation) == {"armed": invocation}
    assert instance.mask_reuse_capture_drain() == {"records": []}


@pytest.mark.parametrize("missing", ["gate", "plan", "source", "install"])
def test_reject_before_loading_an_unverified_provider(worker, monkeypatch, missing):
    instance, api, events = worker
    if missing == "install":
        del api.install_capture
    elif missing == "source":
        api.__file__ = "/other/capture.py"
    else:
        monkeypatch.delenv(
            "MASK_REUSE_FA4_PLAN" if missing == "plan" else "MASK_REUSE_FA4_CALIBRATION_CAPTURE"
        )
    with pytest.raises(RuntimeError):
        instance.load_model()
    assert not events


@pytest.mark.parametrize(
    ("provider", "page", "api_page", "valid"),
    [
        ("fa4", 16, None, True),
        ("fa4", 4160, None, False),
        ("reference", 16, None, True),
        ("reference", 4160, None, False),
        ("reference", 4160, 4160, True),
        ("reference", 4160, 16, False),
        ("reference", True, True, False),
        ("reference", 2096, 2096, True),
        ("reference", 0, 0, False),
    ],
)
def test_actual_page_rpc_preserves_fa4_contract(
    worker, monkeypatch, provider, page, api_page, valid
):
    instance, api, _ = worker
    monkeypatch.setenv("MASK_REUSE_CALIBRATION_PROVIDER", provider)
    instance.vllm_config.cache_config.block_size = page
    if api_page is not None:
        api.runtime_geometry = lambda: {"kv_page_tokens": api_page}
    if valid:
        assert instance.mask_reuse_capture_runtime_geometry() == {"kv_page_tokens": page}
    else:
        with pytest.raises(RuntimeError):
            instance.mask_reuse_capture_runtime_geometry()


@pytest.mark.parametrize(
    ("cache_dtype", "after_load"), [("auto", False), ("fp8", False), ("fp8", True)]
)
def test_worker_rejects_unpinned_or_changed_cache_before_capture(worker, cache_dtype, after_load):
    instance, _, events = worker
    if after_load:
        instance.override_cache_dtype = cache_dtype
    else:
        instance.vllm_config.cache_config.cache_dtype = cache_dtype
    with pytest.raises(RuntimeError, match="requires explicit kv_cache_dtype"):
        instance.load_model()
    assert events == (["qwen3_stride2", "load"] if after_load else [])
