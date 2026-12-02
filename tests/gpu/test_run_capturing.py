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

import contextlib
import ctypes
import os
import signal
import sys
import time

import pytest
from _test_utils.examples import run_command

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux process groups")


def _reap_test_child(pid_file):
    if pid_file.exists():
        pid = int(pid_file.read_text())
        with contextlib.suppress(ChildProcessError):
            if os.waitpid(pid, os.WNOHANG) == (0, 0):
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)


def test_run_capturing_does_not_block_on_a_survivor_holding_the_pipe(monkeypatch, tmp_path):
    """A killed command whose descendant inherited the output pipe must not hang the caller."""
    # Adopt the orphaned grandchild so the liveness check can reap it; kill(0) alone would
    # still see a zombie in a container whose PID 1 does not reap.
    libc = ctypes.CDLL(None, use_errno=True)
    previous = ctypes.c_int()
    assert libc.prctl(37, ctypes.byref(previous), 0, 0, 0) == 0  # PR_GET_CHILD_SUBREAPER
    assert libc.prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
    monkeypatch.setattr(run_command, "_ORPHAN_PIPE_TIMEOUT_S", 1)
    pid_file = tmp_path / "survivor.pid"

    started = time.monotonic()
    try:
        with pytest.warns(UserWarning, match="descendants holding its output pipe"):
            returncode, output = run_command._run_capturing(
                [
                    "bash",
                    "-c",
                    "sleep 60 & echo $! > survivor.pid; echo out; sleep 0.3; kill -9 $$",
                ],
                tmp_path,
            )

        survivor = int(pid_file.read_text())
        assert returncode == -9
        assert "out" in output  # captured despite the survivor
        assert time.monotonic() - started < 10  # the patched grace period is 1s

        for _ in range(50):  # the group kill is asynchronous
            try:
                reaped, _ = os.waitpid(survivor, os.WNOHANG)
            except ChildProcessError:
                reaped = 0  # adopted by another reaper; probe it below instead
            if reaped == survivor:
                break
            try:
                os.kill(survivor, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            pytest.fail(f"survivor {survivor} outlived _run_capturing")
    finally:
        try:
            _reap_test_child(pid_file)
        finally:
            assert libc.prctl(36, previous.value, 0, 0, 0) == 0


@pytest.mark.parametrize("escaped", ["hold", "close"], ids=["holds-pipe", "closes-pipe"])
@pytest.mark.parametrize("timeout", [None, 0.5], ids=["normal-exit", "timeout"])
@pytest.mark.timeout(15)
def test_run_capturing_escaped_worker(monkeypatch, tmp_path, timeout, escaped):
    # The supervisor normally reaps the worker. Adopt it here if the supervisor fails first.
    libc = ctypes.CDLL(None, use_errno=True)
    previous = ctypes.c_int()
    assert libc.prctl(37, ctypes.byref(previous), 0, 0, 0) == 0  # PR_GET_CHILD_SUBREAPER
    assert libc.prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
    monkeypatch.setattr(run_command, "_KILLED_PIPE_TIMEOUT_S", 0.5)
    pid_file = tmp_path / "escaped.pid"
    script = """
import os
import pathlib
import sys
import time
pid = os.fork()
if pid == 0:
    os.setsid()
    if sys.argv[3] == "close":
        os.close(1)
        os.close(2)
    target = pathlib.Path(sys.argv[1])
    tmp = target.with_suffix(".tmp")
    tmp.write_text(str(os.getpid()))
    os.replace(tmp, target)
    time.sleep(60)
    os._exit(0)
while not pathlib.Path(sys.argv[1]).exists():
    time.sleep(0.01)
if sys.argv[2] == "timeout":
    time.sleep(60)
"""
    if timeout is not None:
        real_wait = run_command._wait_without_reaping

        def _wait_after_detach(process, wait_timeout, capture_failed):
            ready_deadline = time.monotonic() + 5.0
            while not pid_file.exists() and time.monotonic() < ready_deadline:
                if process.poll() is not None or capture_failed.is_set():
                    break
                time.sleep(0.01)
            return real_wait(process, wait_timeout, capture_failed)

        monkeypatch.setattr(run_command, "_wait_without_reaping", _wait_after_detach)
    try:
        with pytest.raises(run_command.DetachedWorkerError):
            run_command._run_capturing(
                [
                    sys.executable,
                    "-c",
                    script,
                    str(pid_file),
                    "timeout" if timeout else "exit",
                    "close" if escaped == "close" else "hold",
                ],
                tmp_path,
                cleanup_process_group=True,
                timeout=timeout,
            )
        # The supervisor reported the worker stopped; it must already be gone, not
        # merely still about to die when teardown's emergency reap runs.
        worker = int(pid_file.read_text())
        for _ in range(20):
            with contextlib.suppress(ChildProcessError):
                if os.waitpid(worker, os.WNOHANG)[0]:
                    break
            try:
                os.kill(worker, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            pytest.fail("escaped worker still alive after confirmed cleanup")
    finally:
        try:
            _reap_test_child(pid_file)
        finally:
            assert libc.prctl(36, previous.value, 0, 0, 0) == 0


def test_run_capturing_missing_executable(tmp_path):
    executable = str(tmp_path / "missing-command")
    with pytest.raises(FileNotFoundError) as error:
        run_command._run_capturing([executable], tmp_path, cleanup_process_group=True)
    assert error.value.filename == executable


@pytest.mark.timeout(15)
def test_run_capturing_supervisor_loss_aborts_and_enclosing_reaper_cleans_up(monkeypatch, tmp_path):
    """Killing the supervisor mid-run must raise ProcessGroupCleanupError; outer reaper cleans up."""
    libc = ctypes.CDLL(None, use_errno=True)
    previous = ctypes.c_int()
    assert libc.prctl(37, ctypes.byref(previous), 0, 0, 0) == 0  # PR_GET_CHILD_SUBREAPER
    assert libc.prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
    pid_file = tmp_path / "detached.pid"
    leader_file = tmp_path / "leader.pid"
    script = """
import os
import pathlib
import sys
import time
def _publish(path_str):
    target = pathlib.Path(path_str)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(str(os.getpid()))
    os.replace(tmp, target)
_publish(sys.argv[2])
pid = os.fork()
if pid == 0:
    os.setsid()
    _publish(sys.argv[1])
    time.sleep(60)
    os._exit(0)
time.sleep(60)
"""
    real_wait = run_command._wait_without_reaping

    def _kill_supervisor_after_detach(process, timeout, capture_failed):
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() and time.monotonic() < deadline:
            if process.poll() is not None or capture_failed.is_set():
                break
            time.sleep(0.01)
        os.kill(process.pid, signal.SIGKILL)
        return real_wait(process, timeout, capture_failed)

    monkeypatch.setattr(run_command, "_wait_without_reaping", _kill_supervisor_after_detach)
    try:
        with pytest.raises(run_command.ProcessGroupCleanupError):
            run_command._run_capturing(
                [sys.executable, "-c", script, str(pid_file), str(leader_file)],
                tmp_path,
                cleanup_process_group=True,
            )
        assert pid_file.exists()
    finally:
        try:
            for path in (leader_file, pid_file):
                _reap_test_child(path)
                if path.exists():
                    pid = int(path.read_text())
                    with pytest.raises(ProcessLookupError):
                        os.kill(pid, 0)
        finally:
            assert libc.prctl(36, previous.value, 0, 0, 0) == 0
