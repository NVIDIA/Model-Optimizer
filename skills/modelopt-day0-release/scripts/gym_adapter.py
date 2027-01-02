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

"""NeMo Gym adapter of the verbosity gate: its result-directory harvest and its MLflow metric names.

Gym metrics in MLflow: ``<agent>/mean/output_tokens`` with sample count ``coverage/scored``. A re-export of saved
rollouts writes the count as ``health/metric_coverage/trials`` instead, so that key is the fallback.
On disk, each benchmark of a Gym job writes ``<benchmark>/artifacts/rollouts_aggregate_metrics.json``: a list with
one entry per agent, whose ``agent_metrics["mean/output_tokens"]`` is the same mean and whose
``repeat_level_metrics[].sample_count`` add up to the scored count.
Retiring a tool means deleting its adapter and its references.
"""

import glob as globmod
import json
import os
import re
import sys

from _metric_util import _matches_exclude, nonnegative, positive

# Run dirs the directory mode looks at when ``--glob`` is not given: any, since Gym names its job dirs
# ``gym-job-<time>-<id>`` and callers often keep them under their own run labels.
DEFAULT_GLOB = "*"
_AGGREGATE = "rollouts_aggregate_metrics.json"

_GYM_TOKENS = re.compile(r"^(?P<agent>[^/]+)/mean/output_tokens$")
_COUNT_KEYS = ("coverage/scored", "health/metric_coverage/trials")


def tokens_from_run(metrics, tags, load_artifact=None):
    """Gym's ``((avg_tokens, count), None)`` or ``(None, reason)``; ``None`` if the run is not Gym's."""
    gym = {m.group("agent"): k for k in metrics if (m := _GYM_TOKENS.match(k))}
    if len(gym) > 1:
        return None, f"several agents report output tokens: {sorted(gym)}"
    if not gym:
        return None
    key = next(iter(gym.values()))
    count_key = next((k for k in _COUNT_KEYS if k in metrics), _COUNT_KEYS[0])
    count = metrics.get(count_key)
    # A zero mean is a measured outcome (clean empty answers are scored), not missing telemetry
    if not nonnegative(metrics[key]) or not positive(count):
        return None, f"{key}={metrics[key]!r} {count_key}={count!r}"
    return (metrics[key], count), None


def _tokens_from_aggregate(entries):
    """``((avg_tokens, count), None)`` or ``(None, reason)`` from one ``rollouts_aggregate_metrics.json``."""
    if not isinstance(entries, list):
        return None, "not a list of agent entries"
    with_tokens = [
        e
        for e in entries
        if isinstance(e, dict) and "mean/output_tokens" in (e.get("agent_metrics") or {})
    ]
    if len(with_tokens) != 1:
        names = [(e.get("agent_ref") or {}).get("name") for e in with_tokens]
        return None, f"{len(with_tokens)} agents report output tokens: {names}"
    entry = with_tokens[0]
    tokens = entry["agent_metrics"]["mean/output_tokens"]
    counts = [r.get("sample_count") for r in entry.get("repeat_level_metrics") or []]
    count = sum(counts) if counts and all(positive(c) for c in counts) else None
    if not nonnegative(tokens) or not positive(count):
        return None, f"mean/output_tokens={tokens!r} scored={count!r}"
    return (tokens, count), None


def harvest(side, glob=DEFAULT_GLOB, exclude="", diagnostics=None):
    """Collect ``{task: [(avg_output_tokens, scored_count), ...]}`` from Gym job directories.

    The task key is the benchmark directory that holds ``artifacts/``, so the same benchmark run in several jobs
    gives several runs of one task. A file whose agents cannot be told apart is refused with a reason, never pooled.
    """
    out, unreadable, excluded, no_metric, excluded_tasks = {}, [], [], [], set()
    pattern = os.path.join(side, glob, "**", "artifacts", _AGGREGATE)
    matches = sorted(globmod.glob(pattern, recursive=True))
    for path in matches:
        run_dir = os.path.relpath(path, side).split(os.sep)[0]
        task = path.split(os.sep)[-3]
        if exclude and _matches_exclude(run_dir, exclude):
            excluded.append(run_dir)
            excluded_tasks.add(task)
            continue
        try:
            with open(path) as f:
                entries = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            unreadable.append(f"{path}: {e}")
            continue
        result, reason = _tokens_from_aggregate(entries)
        if result is None:
            no_metric.append(f"{task}: {reason} ({run_dir})")
        else:
            out.setdefault(task, []).append(result)
    if diagnostics is not None:
        if not matches:
            diagnostics["no_files_matched"] = pattern
        diagnostics["excluded_run_dirs"] = sorted(set(excluded))
        diagnostics["excluded_tasks"] = sorted(excluded_tasks)
        diagnostics["partially_excluded_tasks"] = sorted(excluded_tasks & set(out))
        diagnostics["unreadable_metrics"] = unreadable
        diagnostics["metrics_without_tokens"] = no_metric
        diagnostics["found_metrics_files"] = bool(matches)
    if unreadable:
        print(f"warning: skipped {len(unreadable)} unreadable metrics file(s)", file=sys.stderr)
        for u in unreadable:
            print(f"  {u}", file=sys.stderr)
    return out
