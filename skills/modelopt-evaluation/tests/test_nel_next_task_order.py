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

import pytest

PATCH_DIR = Path(__file__).parents[1] / "scripts" / "nel_next_task_order"
LEVELS = ["easy", "medium", "hard"]

# A stand-in for the parts of nemo-evaluator's eval loop the patch relies on: a seeded shuffle,
# truncation to max_problems, then a contiguous shard split. The shuffle and get_shard_range lines
# are verbatim from NVIDIA-NeMo/Evaluator (Apache-2.0, NVIDIA) src/nemo_evaluator/engine/eval_loop.py
# at 4d081325170aababd0c8f27c58bed31a81ce82ac (lines 139 and 161), the revision scripts/nel-next.sh
# pins; the patch checks for them in the real loop.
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
# Drives the installed nemo-evaluator's real run_evaluation with a fake Harbor-style environment.
# The solver records each trial's (problem_idx, repeat) from the eval loop's _run_step frame, answers
# with the task name, and can kill the process mid-run, like a job at its time limit.
PROBE = """
import asyncio, inspect, json, os, sys
from pathlib import Path
from nemo_evaluator.engine.eval_loop import run_evaluation
from nemo_evaluator.environments.base import EvalEnvironment, SeedResult, VerifyResult
from nemo_evaluator.solvers.base import SolveResult

tasks, log_dir, stop_after = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
solved = []

class Env(EvalEnvironment):
    def __init__(self):
        super().__init__()
        self._tasks = sorted(tasks.iterdir())
    async def dataset_size(self):
        return len(self._tasks)
    async def seed(self, idx):
        return SeedResult(prompt=self._tasks[idx].name, expected_answer="")
    async def verify(self, response, expected, sandbox=None, **metadata):
        return VerifyResult(reward=1.0)

def trial():
    frame = inspect.currentframe()
    while frame.f_code.co_name != "_run_step":
        frame = frame.f_back
    return frame.f_locals["idx"], frame.f_locals["rep"]

class Solver:
    async def solve(self, task):
        if len(solved) == stop_after:
            os._exit(3)
        solved.append([*trial(), task.prompt])
        return SolveResult(response=task.prompt)

bundle = asyncio.run(run_evaluation(Env(), Solver(), n_repeats=2, shard_info=(1, 2), shuffle_seed=42,
                                    max_concurrent=1, step_log_dir=log_dir, resume=True))
records = sorted([r["model_response"], r["problem_idx"], r["repeat"]] for r in bundle["_results"])
print(json.dumps({"solved": solved, "records": records}))
"""


def _tasks(root, bad_minutes=False):
    """20 Harbor-style task dirs with task.toml metadata; returns each task's sort key."""
    keys = []
    for i in range(20):
        level, minutes = LEVELS[i % 3], (i * 7) % 11 * 10
        task = root / f"task-{i:02d}"
        task.mkdir(parents=True)
        shown = '"unknown"' if bad_minutes and i == 7 else minutes
        task.joinpath("task.toml").write_text(
            f'[metadata]\ndifficulty = "{level}"\nexpert_time_estimate_min = {shown}\n'
        )
        keys.append((LEVELS.index(level), minutes))
    return keys


def _package(root, helper="get_shard_range"):
    engine = root / "nemo_evaluator" / "engine"
    engine.mkdir(parents=True)
    (engine.parent / "__init__.py").write_text("")
    (engine / "__init__.py").write_text("")
    (engine / "eval_loop.py").write_text(EVAL_LOOP.replace("get_shard_range", helper))
    (engine / "sharding.py").write_text(SHARDING.replace("get_shard_range", helper))


def _run(args, order, pythonpath=(), check=True):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, [PATCH_DIR, *pythonpath]))}
    env.pop("MODELOPT_NEL_TASK_ORDER", None)
    if order:
        env["MODELOPT_NEL_TASK_ORDER"] = order
    out = subprocess.run(
        [sys.executable, *map(str, args)], capture_output=True, text=True, check=check, env=env
    )
    return out.stdout, out.stderr


def test_each_shard_keeps_its_tasks_and_runs_the_hardest_first(tmp_path):
    _package(tmp_path / "pkg")
    _package(
        tmp_path / "renamed", helper="shard_range"
    )  # a working evaluator the patch doesn't know
    (tmp_path / "driver.py").write_text(DRIVER)
    keys = _tasks(tmp_path / "tasks")
    _tasks(tmp_path / "bad", bad_minutes=True)

    def shards(order, pkg="pkg", tasks="tasks", **kwargs):
        args = [tmp_path / "driver.py", tmp_path / tasks, json.dumps(kwargs)]
        out, log = _run(args, order, [tmp_path / pkg])
        return json.loads(out), log

    default, _ = shards(None)
    ordered, log = shards("hardest_first")
    assert [sorted(s) for s in ordered] == [sorted(s) for s in default]  # same tasks per shard
    for shard in ordered:
        assert [keys[i] for i in shard] == sorted((keys[i] for i in shard), reverse=True)
    assert ordered != default
    assert "hardest first: 20 tasks in 3 shard(s)" in log
    # Truncated runs, unrecognized evaluators and unreadable metadata all keep nel-next's order.
    assert shards("hardest_first", max_problems=6)[0] == shards(None, max_problems=6)[0]
    unknown, log = shards("hardest_first", pkg="renamed")
    assert unknown == default
    assert "nel-next order kept" in log
    bad, log = shards("hardest_first", tasks="bad")
    assert bad == shards(None, tasks="bad")[0]
    assert "nel-next order kept" in log


def test_real_evaluator_keeps_trial_identity_and_resumes_a_partial_run(tmp_path):
    pytest.importorskip("nemo_evaluator.engine.eval_loop")  # opt-in: needs nemo-evaluator installed
    keys = _tasks(tmp_path / "tasks")
    names = sorted(p.name for p in (tmp_path / "tasks").iterdir())
    (tmp_path / "probe.py").write_text(PROBE)

    def probe(log_dir, order, stop_after=-1):
        args = [tmp_path / "probe.py", tmp_path / "tasks", tmp_path / log_dir, stop_after]
        out, _ = _run(args, order, check=stop_after < 0)
        return json.loads(out.splitlines()[-1]) if stop_after < 0 else None

    default = probe("default", None)
    hooked = probe("hooked", "hardest_first")
    assert hooked["records"] == default["records"]  # same (task, problem_idx, repeat) trials
    assert all(names[idx] == name for name, idx, _ in hooked["records"])
    assert all(names[idx] == name for idx, _, name in hooked["solved"])
    first = [keys[idx] for idx in dict.fromkeys(idx for idx, _, _ in hooked["solved"])]
    assert first == sorted(first, reverse=True)

    probe("partial", None, stop_after=5)  # a default-order run killed after 5 trials
    lines = (tmp_path / "partial" / "verified_log.jsonl").read_text().splitlines()
    done = {(r["problem_idx"], r["repeat"]) for r in map(json.loads, lines) if "problem_idx" in r}
    todo = {(idx, rep) for _, idx, rep in default["records"]} - done
    assert any((idx, 1 - rep) in todo for idx, rep in done)  # a task with one repeat left
    resumed = probe("partial", "hardest_first")  # resumed with the hook on
    ran = [(idx, rep) for idx, rep, _ in resumed["solved"]]
    assert sorted(ran) == sorted(todo)  # exactly the unfinished repeats, each once
    assert resumed["records"] == default["records"]
