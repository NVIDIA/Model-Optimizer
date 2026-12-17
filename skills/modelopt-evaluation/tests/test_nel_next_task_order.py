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
import os
import subprocess
import sys
from pathlib import Path

PATCH_DIR = Path(__file__).parents[1] / "scripts" / "nel_next_task_order"

# The parts of nemo_evaluator 0.5's eval loop the patch relies on, with its exact source lines: a
# seeded shuffle, truncation to max_problems, then a contiguous shard split.
EVAL_LOOP = """
import random
from nemo_evaluator.engine.sharding import get_shard_range

async def run_evaluation(env, solver, *, max_problems=None, problem_range=None, shard_info=None, shuffle_seed=None):
    perm = list(range(len(env._tasks)))
    random.Random(shuffle_seed).shuffle(perm)
    ds_size = len(perm[:max_problems] if max_problems else perm)
    shard_idx, total_shards = shard_info
    problem_range = get_shard_range(ds_size, shard_idx, total_shards)
    return perm[slice(*problem_range)]
"""
SHARDING = """
def get_shard_range(total, shard_idx, total_shards):
    per, rem = divmod(total, total_shards)
    start = shard_idx * per + min(shard_idx, rem)
    return start, start + per + (1 if shard_idx < rem else 0)
"""
DRIVER = """
import asyncio, json, sys
from pathlib import Path
from nemo_evaluator.engine.eval_loop import run_evaluation

class Env:
    _tasks = sorted(Path(sys.argv[1]).iterdir())

kw = json.loads(sys.argv[2])
print(json.dumps([asyncio.run(run_evaluation(Env(), None, shard_info=(s, 3), shuffle_seed=42, **kw))
                  for s in range(3)]))
"""


def _package(root, helper="get_shard_range"):
    engine = root / "nemo_evaluator" / "engine"
    engine.mkdir(parents=True)
    (engine.parent / "__init__.py").write_text("")
    (engine / "__init__.py").write_text("")
    (engine / "eval_loop.py").write_text(EVAL_LOOP.replace("get_shard_range", helper))
    (engine / "sharding.py").write_text(SHARDING.replace("get_shard_range", helper))


def _shards(tmp_path, order, pkg="pkg", **kwargs):
    env = {**os.environ, "PYTHONPATH": f"{PATCH_DIR}{os.pathsep}{tmp_path / pkg}"}
    env.pop("MODELOPT_NEL_TASK_ORDER", None)
    if order:
        env["MODELOPT_NEL_TASK_ORDER"] = order
    out = subprocess.run(
        [sys.executable, tmp_path / "driver.py", tmp_path / "tasks", json.dumps(kwargs)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return json.loads(out.stdout), out.stderr


def test_each_shard_keeps_its_tasks_and_runs_the_hardest_first(tmp_path):
    _package(tmp_path / "pkg")
    _package(
        tmp_path / "renamed", helper="shard_range"
    )  # a working evaluator the patch doesn't know
    (tmp_path / "driver.py").write_text(DRIVER)
    keys = []
    for i in range(20):
        difficulty, minutes = ["easy", "medium", "hard"][i % 3], (i * 7) % 11 * 10
        task = tmp_path / "tasks" / f"task-{i:02d}"
        task.mkdir(parents=True)
        task.joinpath("task.toml").write_text(
            f'[metadata]\ndifficulty = "{difficulty}"\nexpert_time_estimate_min = {minutes}\n'
        )
        keys.append((["easy", "medium", "hard"].index(difficulty), minutes))

    default, _ = _shards(tmp_path, None)
    ordered, log = _shards(tmp_path, "hardest_first")
    canary, _ = _shards(tmp_path, "hardest_first", max_problems=6)

    assert [sorted(s) for s in ordered] == [sorted(s) for s in default]  # same tasks per shard
    for shard in ordered:
        assert [keys[i] for i in shard] == sorted((keys[i] for i in shard), reverse=True)
    assert ordered != default
    assert "hardest first: 20 tasks in 3 shard(s)" in log
    assert canary == _shards(tmp_path, None, max_problems=6)[0]  # truncated runs keep nel's order
    unknown, log = _shards(tmp_path, "hardest_first", pkg="renamed")
    assert unknown == default  # an unrecognized evaluator still runs, in nel-next's order
    assert "nel-next order kept" in log
