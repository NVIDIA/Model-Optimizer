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

"""``get_live_pool`` replaces a killed pool and reuses a live one; the fixtures stop the pools."""

import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from _test_utils.torch.distributed.utils import get_live_pool

_TESTS = Path(__file__).parents[3]
_UNIT_CONFTEST = _TESTS / "unit" / "conftest.py"

# The unit tests' pool fixtures, over a pool that starts no process and prints its start and stop.
_CONFTEST_OVER_A_PRINTING_POOL = f"""
import importlib.util

from _test_utils.torch.distributed import utils


class PrintingPool:
    broken = False

    def __init__(self, world_size, **kwargs):
        self.world_size = world_size
        print(f"start {{world_size}}")

    def shutdown(self):
        print(f"stop {{self.world_size}}")


utils.DistributedWorkerPool = PrintingPool
spec = importlib.util.spec_from_file_location("unit_conftest", {str(_UNIT_CONFTEST)!r})
unit_conftest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(unit_conftest)
globals().update({{name: value for name, value in vars(unit_conftest).items() if "cpu_" in name}})
"""


def test_a_killed_pool_is_replaced_and_a_live_one_is_reused():
    pools = {}
    made = []

    def make():
        made.append(SimpleNamespace(broken=False))
        return made[-1]

    first = get_live_pool(pools, 2, make)
    assert get_live_pool(pools, 2, make) is first
    first.broken = True
    second = get_live_pool(pools, 2, make)
    assert second is not first and len(made) == 2


@pytest.mark.skipif(platform.system() == "Windows", reason="the fixtures skip on Windows")
def test_four_ranks_stop_with_their_module_and_two_ranks_with_the_session(tmp_path):
    """Four idle ranks kept to the end of the session left the CI runner short of memory."""
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "conftest.py").write_text(_CONFTEST_OVER_A_PRINTING_POOL)
    (tmp_path / "test_a.py").write_text(
        "def test_a(cpu_dist_workers, cpu_dist_workers_x4):\n    print('ran a')\n"
    )
    (tmp_path / "test_b.py").write_text("def test_b(cpu_dist_workers):\n    print('ran b')\n")
    # Neither this run's options nor its coverage and xdist worker settings apply to the inner run.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "COV_CORE_"))}
    env["PYTHONPATH"] = os.pathsep.join([str(_TESTS), *filter(None, [env.get("PYTHONPATH")])])

    pytest_run = [sys.executable, "-m", "pytest", "-s", "-q", "-p", "no:cacheprovider"]

    run = subprocess.run(
        [*pytest_run, "test_a.py", "test_b.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )

    assert run.returncode == 0, run.stdout + run.stderr
    events = re.findall(r"start \d|stop \d|ran \w", run.stdout)
    assert events == ["start 2", "start 4", "ran a", "stop 4", "ran b", "stop 2"]
