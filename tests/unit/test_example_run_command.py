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
"""Tests for the example-command runner shared by the example tests."""

import io
import os
import signal
import subprocess
import time

import pytest
from _test_utils.examples import deployment_supervisor, run_command
from _test_utils.transient_errors import TransientError


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        ("HfHubHTTPError: 503 Server Error: Service Unavailable", True),
        ("DistNetworkError: port: 38789, name: EADDRINUSE, message: address already in use", True),
        ("AssertionError: the quantized model diverged", False),
    ],
)
def test_run_example_command_flags_only_transient_errors(monkeypatch, error, transient):
    def failing_step(cmd_parts, example_path):
        raise RuntimeError(error)  # a marker on a source line must not count: ConnectionError

    monkeypatch.setattr(run_command, "_in_process_runner", failing_step)
    with pytest.raises(RuntimeError) as excinfo:
        run_command.run_example_command(["torchrun", "step.py"], "hf_ptq")
    # TransientError is what the rerun marker in tests/conftest.py matches
    assert isinstance(excinfo.value, TransientError) == transient
    original = excinfo.value.__cause__ if transient else excinfo.value
    assert str(original) == error


@pytest.mark.parametrize("supervisor_hang", [False, True], ids=["empty-status", "supervisor-hang"])
def test_capture_output_preserves_timeout_context_on_cleanup_error(monkeypatch, supervisor_hang):
    monkeypatch.setattr(os, "waitid", lambda *_args: None, raising=False)

    class _StubProcess:
        args = ["deploy"]
        pid = 1
        returncode = 0

        def __init__(self):
            self.stdout = io.StringIO("")

        def poll(self):
            return None

        def wait(self, timeout=None):
            if supervisor_hang:
                raise subprocess.TimeoutExpired(self.args, timeout)
            return 0

        def kill(self):
            pass

    class _StubControl:
        def shutdown(self, _how):
            pass

        def makefile(self, _mode):
            return io.BytesIO(b"")

    with pytest.raises(run_command.ProcessGroupCleanupError) as excinfo:
        run_command._capture_output(
            _StubProcess(), "deploy", _StubControl(), True, 0.05, None, True
        )

    cause = excinfo.value.__cause__
    assert isinstance(cause, subprocess.TimeoutExpired)
    outer = cause.__context__ if supervisor_hang else cause
    assert isinstance(outer, subprocess.TimeoutExpired)
    assert outer.timeout == 0.05


def test_reap_workers_kills_adopted_child_that_rejoined_pgid(monkeypatch):
    """An adopted child back in the original process group must still receive SIGKILL."""
    state = {"alive": True, "reaped": False, "killed": []}
    sigkill = getattr(signal, "SIGKILL", 9)

    def _fake_waitpid(pid, _flags):
        if state["reaped"]:
            raise ChildProcessError
        if pid == -1 and not state["alive"]:
            state["reaped"] = True
            return (200, 9)
        return (0, 0)

    def _fake_kill(pid, sig):
        state["killed"].append((pid, sig))
        if pid == 200 and sig == sigkill:
            state["alive"] = False

    monkeypatch.setattr(os, "WNOHANG", 1, raising=False)
    monkeypatch.setattr(signal, "SIGKILL", sigkill, raising=False)
    monkeypatch.setattr(os, "waitpid", _fake_waitpid)
    monkeypatch.setattr(os, "getpgid", lambda _pid: 100, raising=False)
    monkeypatch.setattr(os, "kill", _fake_kill)
    monkeypatch.setattr(
        deployment_supervisor.Path,
        "read_text",
        lambda _self: "200" if state["alive"] else "",
    )

    escaped = deployment_supervisor._reap_workers(100, time.monotonic() + 0.1)
    assert escaped is False
    assert state["killed"] == [(200, sigkill)]
    assert state["reaped"] is True
