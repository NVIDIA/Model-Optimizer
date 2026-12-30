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
"""Run each nel-next shard's hardest Harbor tasks first; the GPU-efficient mode turns it on.

Mounted into the eval container, found through ``PYTHONPATH`` and active when
``MODELOPT_NEL_TASK_ORDER=hardest_first``. nel-next shuffles tasks with
``shuffle_seed`` and splits the permutation into contiguous shards; this keeps that split, so each
shard runs the same tasks, and sorts each shard's slice by task.toml ``[metadata]`` difficulty,
then ``expert_time_estimate_min``, so long tasks start first. ``problem_idx`` and the trial set
are unchanged. Runs with ``max_problems`` (canaries), an explicit problem range, or no shuffle keep
nel-next's order.

nel-next has no task-order option and its eval image is built outside ModelOpt, so this hooks the
pinned evaluator at import time. It checks the evaluator's layout first and, on any mismatch or
error, keeps nel-next's order. Remove it once the evaluator ``scripts/nel-next.sh`` pins has a
task-order option.
"""

import contextvars
import importlib.machinery
import importlib.util
import inspect
import os
import random
import sys
import types

TARGET = "nemo_evaluator.engine.eval_loop"
DIFFICULTY = {"easy": 0, "medium": 1, "hard": 2}


def _say(msg):
    print(f"[modelopt task order] {msg}", file=sys.stderr, flush=True)


def _task_keys(env):
    """Sort key per dataset index from Harbor task.toml metadata, or None for other envs."""
    import tomllib  # Python 3.11+; imported here so containers on older Pythons start cleanly

    tasks = getattr(env, "_tasks", None)
    if not tasks or not all(hasattr(t, "joinpath") for t in tasks):
        return None
    keys = []
    for task_dir in tasks:
        toml = task_dir / "task.toml"
        meta = (
            tomllib.loads(toml.read_text(encoding="utf-8")).get("metadata", {})
            if toml.exists()
            else {}
        )
        minutes = meta.get("expert_time_estimate_min")
        keys.append(
            (DIFFICULTY.get(str(meta.get("difficulty", "")).lower(), -1), float(minutes or 0))
        )
    return keys


# What the hook relies on in run_evaluation: its keyword names, one seeded shuffle, then the split.
# The two source lines are verbatim from NVIDIA-NeMo/Evaluator (Apache-2.0, NVIDIA)
# src/nemo_evaluator/engine/eval_loop.py at 4d081325170aababd0c8f27c58bed31a81ce82ac (lines 139 and
# 161), the revision scripts/nel-next.sh pins; the 0.5.0.1 eval image has the same lines.
REQUIRED_PARAMS = {"shard_info", "shuffle_seed", "max_problems", "problem_range"}
REQUIRED_SOURCE = (
    "random.Random(shuffle_seed).shuffle(perm)",
    "get_shard_range(ds_size, shard_idx, total_shards)",
)


def _patch(eval_loop):
    """Install the ordering if the evaluator matches the layout it was written for; else keep it."""
    from nemo_evaluator.engine.sharding import get_shard_range

    run = getattr(eval_loop, "run_evaluation", None)
    if (
        run is None
        or getattr(eval_loop, "random", None) is not random
        or not set(inspect.signature(run).parameters) >= REQUIRED_PARAMS
        or not all(line in inspect.getsource(run) for line in REQUIRED_SOURCE)
    ):
        _say(f"{TARGET} layout not recognized; nel-next order kept")
        return
    plan: contextvars.ContextVar[list | None] = contextvars.ContextVar(
        "modelopt_task_order", default=None
    )

    class _Random(random.Random):
        def shuffle(self, x):
            super().shuffle(x)
            pending = plan.get()  # [keys, total_shards] for the run's one seeded shuffle
            if not pending or len(x) != len(pending[0]):
                return
            keys, total_shards = pending
            pending.clear()
            for shard in range(total_shards):
                start, end = get_shard_range(len(x), shard, total_shards)
                x[start:end] = sorted(x[start:end], key=keys.__getitem__, reverse=True)
            _say(f"hardest first: {len(x)} tasks in {total_shards} shard(s)")

    shim = types.ModuleType("random")
    shim.__dict__.update(random.__dict__)
    setattr(shim, "Random", _Random)
    eval_loop.random = shim  # only the eval loop's shuffle sees the reordering
    run_evaluation = eval_loop.run_evaluation

    async def ordered_run_evaluation(env, *args, **kwargs):
        # A truncated, ranged or unshuffled run has no seeded permutation to reorder.
        plain = any(kwargs.get(k) is not None for k in ("max_problems", "problem_range"))
        try:
            keys = None if plain or kwargs.get("shuffle_seed") is None else _task_keys(env)
        except Exception as e:  # unreadable task metadata: keep the default order
            _say(f"task metadata not read ({type(e).__name__}: {e}); nel-next order kept")
            keys = None
        shard_info = kwargs.get("shard_info")
        token = plan.set([keys, shard_info[1] if shard_info else 1] if keys else None)
        try:
            return await run_evaluation(env, *args, **kwargs)
        finally:
            plan.reset(token)

    eval_loop.run_evaluation = ordered_run_evaluation


class _PatchOnImport:
    """Meta-path finder that patches the eval loop right after it is first imported."""

    def find_spec(self, name, path, target=None):
        if name != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def patched_exec_module(module):
            exec_module(module)
            try:
                _patch(module)
            except Exception as e:  # never break a working evaluator
                _say(f"not applied ({type(e).__name__}: {e}); nel-next order kept")

        spec.loader.exec_module = patched_exec_module
        return spec


mode = os.environ.get("MODELOPT_NEL_TASK_ORDER", "")
if mode == "hardest_first":
    sys.meta_path.insert(0, _PatchOnImport())
elif mode:
    _say(f"unknown MODELOPT_NEL_TASK_ORDER={mode!r}; expected 'hardest_first'")

# Keep any sitecustomize this one shadows (e.g. the distribution's) working.
_here = os.path.dirname(os.path.abspath(__file__))
_other = importlib.machinery.PathFinder.find_spec(
    "sitecustomize", [p for p in sys.path if os.path.abspath(p or ".") != _here]
)
if _other is not None and _other.loader is not None:
    _other.loader.exec_module(importlib.util.module_from_spec(_other))
