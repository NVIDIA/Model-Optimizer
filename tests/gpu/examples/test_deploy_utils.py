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

import os
import subprocess
import sys
from pathlib import Path

import pytest
from _test_utils.deploy_utils import _run_deploy_via_subprocess


@pytest.mark.parametrize("private", [True, False], ids=["private", "diagnostic"])
def test_text_deploy_private_output(monkeypatch, tmp_path, capsys, private):
    # A stand-in engine echoes an unknown credential field before failing in the real worker.
    secret = "placeholder-private-authorization"
    reached = tmp_path / "engine-received.txt"
    (tmp_path / "vllm.py").write_text(
        "import pathlib\n"
        "class SamplingParams: pass\n"
        "class LLM:\n"
        "    def __init__(self, **kwargs):\n"
        f"        pathlib.Path({str(reached)!r}).write_text(kwargs['extra_headers']['Authorization'])\n"
        "        print(kwargs, flush=True)\n"
        "        raise ValueError(str(kwargs))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.getenv("PYTHONPATH", ""))
    with pytest.raises(subprocess.CalledProcessError) as error:
        _run_deploy_via_subprocess(
            "vllm",
            model_id="test/model",
            engine_kwargs={"extra_headers": {"Authorization": secret}},
            private_output=private,
        )
    assert reached.read_text() == secret
    # Worker argv only carries the config path in either mode.
    assert secret not in repr(error.value.cmd)
    captured = capsys.readouterr().out
    if private:
        assert not error.value.output
        assert secret not in str(error.value)
        assert secret not in captured
        tb = error.value.__traceback__
        saw_launcher = False
        while tb is not None:
            if tb.tb_frame.f_code.co_name == "_run_deploy_via_subprocess":
                saw_launcher = True
                assert secret not in repr(tb.tb_frame.f_locals)
            tb = tb.tb_next
        assert saw_launcher
    else:
        # Public recipe values keep their diagnostic output on failure.
        assert secret in error.value.output
        assert secret in captured


def test_private_override_constructor_failure_hides_secret_under_showlocals(tmp_path):
    secret = "sentinel-private-auth-token"
    override_path = tmp_path / "override.yaml"
    override_path.write_text(
        "backends:\n"
        "  vllm:\n"
        "    engine_kwargs:\n"
        "      nnodes: 2\n"
        "      extra_headers:\n"
        f"        Authorization: {secret}\n",
        encoding="utf-8",
    )
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "conftest.py").write_text(
        "def pytest_addoption(parser):\n"
        "    parser.addoption('--deploy-tp', type=int, default=None)\n",
        encoding="utf-8",
    )
    deploy_file = Path(__file__).resolve().parents[2] / "examples/hf_ptq/test_deploy.py"
    probe_test = tmp_path / "test_probe.py"
    probe_test.write_text(
        "import importlib.util\n"
        "import pytest\n"
        "from _test_utils.deploy_config import load_deploy_config\n"
        f"spec = importlib.util.spec_from_file_location('hf_ptq_deploy', {str(deploy_file)!r})\n"
        "deploy = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(deploy)\n"
        "command = deploy.command\n"
        "@pytest.fixture(autouse=True)\n"
        "def _patch_settings(monkeypatch):\n"
        f"    overrides = load_deploy_config({str(override_path)!r})\n"
        "    monkeypatch.setattr(deploy, '_deployment_settings', lambda _c: ({}, overrides))\n"
        "@pytest.fixture\n"
        "def _deployment_cache():\n"
        "    return None\n"
        "CASE = {'model_id': 'test/model', 'backends': {'vllm': {}}}\n"
        "@pytest.mark.parametrize('command', [(CASE, 'vllm')], indirect=True)\n"
        "def test_case(command):\n"
        "    command.run()\n",
        encoding="utf-8",
    )
    tests_dir = str(Path(__file__).resolve().parents[2])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([tests_dir, os.environ.get("PYTHONPATH", "")]),
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(tmp_path / "pytest.ini"),
            "--showlocals",
            "--full-trace",
            "-s",
            str(probe_test),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = completed.stdout + completed.stderr
    assert completed.returncode != 0
    assert "this harness cannot perform" in combined
    assert secret not in combined


@pytest.mark.parametrize(
    "failure_mode", ["invalid-config-key", "invalid-cli-tp", "broken-backend-import"]
)
def test_private_override_collection_failure_hides_secret_under_showlocals(tmp_path, failure_mode):
    secret = "sentinel-collection-auth-token"
    override_path = tmp_path / "override.yaml"
    if failure_mode == "invalid-config-key":
        override_path.write_text(
            "run:\n"
            "  unsupported_option: 1\n"
            "backends:\n"
            "  vllm:\n"
            "    engine_kwargs:\n"
            "      extra_headers:\n"
            f"        Authorization: {secret}\n",
            encoding="utf-8",
        )
        extra_args = []
        expected_error = "Invalid deployment configuration"
    else:
        override_path.write_text(
            "backends:\n"
            "  vllm:\n"
            "    engine_kwargs:\n"
            "      extra_headers:\n"
            f"        Authorization: {secret}\n",
            encoding="utf-8",
        )
        extra_args = ["--deploy-tp", "0"] if failure_mode == "invalid-cli-tp" else []
        expected_error = (
            "Invalid deployment configuration"
            if failure_mode == "invalid-cli-tp"
            else "broken backend import"
        )
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "conftest.py").write_text(
        "def pytest_addoption(parser):\n"
        "    parser.addoption('--deploy-config', default=None)\n"
        "    parser.addoption('--deploy-backend', default=None)\n"
        "    parser.addoption('--deploy-tp', type=int, default=None)\n",
        encoding="utf-8",
    )
    deploy_file = Path(__file__).resolve().parents[2] / "examples/hf_ptq/test_deploy.py"
    probe_test = tmp_path / "test_collect_probe.py"
    broken_hook = (
        "deploy.get_available_backends = lambda: (_ for _ in ()).throw(RuntimeError('broken backend import'))\n"
        if failure_mode == "broken-backend-import"
        else ""
    )
    probe_test.write_text(
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('hf_ptq_deploy', {str(deploy_file)!r})\n"
        "deploy = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(deploy)\n"
        f"{broken_hook}"
        "pytest_generate_tests = deploy.pytest_generate_tests\n"
        "test_llama = deploy.test_llama\n",
        encoding="utf-8",
    )
    tests_dir = str(Path(__file__).resolve().parents[2])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([tests_dir, os.environ.get("PYTHONPATH", "")]),
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(tmp_path / "pytest.ini"),
            "--collect-only",
            "--showlocals",
            "--full-trace",
            "--deploy-config",
            str(override_path),
            *extra_args,
            str(probe_test),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = completed.stdout + completed.stderr
    assert completed.returncode != 0
    assert expected_error in combined
    assert secret not in combined


def test_private_mkstemp_failure_hides_secret_under_showlocals(tmp_path):
    secret = "sentinel-mkstemp-auth-token"
    override_path = tmp_path / "override.yaml"
    override_path.write_text(
        "backends:\n"
        "  vllm:\n"
        "    engine_kwargs:\n"
        "      extra_headers:\n"
        f"        Authorization: {secret}\n",
        encoding="utf-8",
    )
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "conftest.py").write_text(
        "def pytest_addoption(parser):\n"
        "    parser.addoption('--deploy-tp', type=int, default=None)\n",
        encoding="utf-8",
    )
    deploy_file = Path(__file__).resolve().parents[2] / "examples/hf_ptq/test_deploy.py"
    probe_test = tmp_path / "test_mkstemp_probe.py"
    probe_test.write_text(
        "import errno\n"
        "import importlib.util\n"
        "import pytest\n"
        "from _test_utils import deploy_utils\n"
        "from _test_utils.deploy_config import load_deploy_config\n"
        f"spec = importlib.util.spec_from_file_location('hf_ptq_deploy', {str(deploy_file)!r})\n"
        "deploy = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(deploy)\n"
        "command = deploy.command\n"
        "@pytest.fixture(autouse=True)\n"
        "def _patch_env(monkeypatch):\n"
        f"    overrides = load_deploy_config({str(override_path)!r})\n"
        "    monkeypatch.setattr(deploy, '_deployment_settings', lambda _c: ({}, overrides))\n"
        "    monkeypatch.setattr(deploy_utils.torch.cuda, 'is_available', lambda: True)\n"
        "    monkeypatch.setattr(deploy_utils.torch.cuda, 'device_count', lambda: 1)\n"
        "    monkeypatch.setattr(deploy_utils.torch.cuda, 'get_device_capability', lambda _i: (10, 0))\n"
        "    def _fail(*_a, **_k):\n"
        "        raise OSError(errno.ENOSPC, 'No space left on device')\n"
        "    monkeypatch.setattr(deploy_utils.tempfile, 'mkstemp', _fail)\n"
        "@pytest.fixture\n"
        "def _deployment_cache():\n"
        "    return None\n"
        "CASE = {'model_id': 'test/model', 'backends': {'vllm': {}}}\n"
        "@pytest.mark.parametrize('command', [(CASE, 'vllm')], indirect=True)\n"
        "def test_mkstemp_error(command):\n"
        "    command.run()\n",
        encoding="utf-8",
    )
    tests_dir = str(Path(__file__).resolve().parents[2])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([tests_dir, os.environ.get("PYTHONPATH", "")]),
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(tmp_path / "pytest.ini"),
            "--showlocals",
            "--full-trace",
            str(probe_test),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = completed.stdout + completed.stderr
    assert completed.returncode != 0
    assert "No space left on device" in combined
    assert secret not in combined
