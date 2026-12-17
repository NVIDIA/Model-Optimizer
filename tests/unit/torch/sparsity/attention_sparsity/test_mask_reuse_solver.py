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

"""Proof status, bounded exact ordering, and budget contracts for mask-reuse solves."""

import multiprocessing
import time
from types import SimpleNamespace

import pulp
import pytest

from modelopt.torch.sparsity.attention_sparsity.calibration import (
    mask_reuse_solver as solver_module,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_solver import (
    MaskReuseSolverConfig,
    MaskReuseSolverError,
    _SolverSession,
)


def test_stale_mip_start_is_retried_without_fixing_the_wrong_risk():
    pytest.importorskip("highspy")
    problem = pulp.LpProblem()
    risk = pulp.LpVariable("risk", cat=pulp.LpBinary)
    problem += risk <= 1
    problem._mask_reuse_initial_values = {risk: 1.0}

    def return_stale_start_once():
        # Reproduce the HiGHS stale-buffer bug independently of the installed version.
        del problem._mask_reuse_observe_assignment
        native = problem.solverModel
        risk.varValue = 1.0
        problem.solverModel = SimpleNamespace(
            getLp=native.getLp,
            getInfo=native.getInfo,
            getSolution=lambda: SimpleNamespace(col_value=[1.0], value_valid=True),
        )

    problem._mask_reuse_observe_assignment = return_stale_start_once
    session = _SolverSession()
    assert session.minimize(problem, risk, "risk")
    assert session.records[0]["cold_retry"]
    assert risk.value() == 0


def test_discrete_work_target_uses_exact_integers():
    session = _SolverSession()
    session.require_work_target(2**60, 2**60, phase="extraction")
    with pytest.raises(MaskReuseSolverError, match="invalid discrete work target"):
        session.require_work_target(2**60, 2**60 + 1, phase="extraction")


def test_solve_that_ignores_its_time_limit_is_stopped(monkeypatch):
    highspy = pytest.importorskip("highspy")
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("without fork the solve runs in the calling process")
    problem = pulp.LpProblem("small")
    x = pulp.LpVariable("x", 0, 1, cat="Binary")
    problem += x >= 1
    native_run = highspy.Highs.run
    monkeypatch.setattr(solver_module, "_NATIVE_OVERRUN_GRACE_SECONDS", 0.2)
    # HiGHS 1.16 never returns from some presolves. This stand-in returns late, so a
    # missing watchdog fails the test instead of hanging it.
    monkeypatch.setattr(highspy.Highs, "run", lambda self: time.sleep(10))
    session = _SolverSession(MaskReuseSolverConfig(time_limit_seconds=0.3))
    started = time.monotonic()
    with pytest.raises(MaskReuseSolverError, match="ignored its time limit") as stopped:
        session.minimize(problem, x, "risk")
    assert time.monotonic() - started < 5
    # Unresolved like a timeout, so the caller keeps its policy and carries on.
    assert type(stopped.value) is MaskReuseSolverError
    assert session.records[-1]["native_time_limit_ignored"] is True
    assert not multiprocessing.active_children()
    monkeypatch.setattr(highspy.Highs, "run", native_run)
    session.started = time.monotonic()
    assert session.minimize(problem, x, "risk")
    # A budget longer than one poll() call can wait must not fail the solve.
    assert _SolverSession(MaskReuseSolverConfig(time_limit_seconds=1e9)).minimize(
        problem, x, "risk"
    )
    # With no process to spare the solve runs in the calling process, as before.
    monkeypatch.setattr(multiprocessing.context.ForkProcess, "start", _no_process)
    with pytest.warns(UserWarning, match="no process could be started"):
        assert _SolverSession().minimize(problem, x, "risk")


def _no_process(self):
    raise BlockingIOError("Resource temporarily unavailable")


@pytest.mark.parametrize("backend", ["highs"])
def test_proven_infeasible_and_expired_budget_are_distinct(backend):
    if backend == "highs" and not pulp.HiGHS().available():
        pytest.skip("optional highspy solver is not installed")
    problem = pulp.LpProblem("impossible")
    x = pulp.LpVariable("x", 0, 1, cat="Binary")
    problem += x >= 2
    assert (
        _SolverSession(MaskReuseSolverConfig(backend=backend)).minimize(problem, x, "risk") is False
    )
    session = _SolverSession(MaskReuseSolverConfig(time_limit_seconds=1.0))
    session.started -= 2.0
    with pytest.raises(MaskReuseSolverError, match="budget exhausted"):
        session.minimize(problem, x, "risk")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "invalid"},
        {"time_limit_seconds": 0},
        {"time_limit_seconds": float("nan")},
        {"risk_absolute_tolerance": -1},
    ],
)
def test_solver_configuration_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        MaskReuseSolverConfig(**kwargs)


@pytest.mark.parametrize("backend", ["highs"])
def test_generated_constraint_is_checked_for_the_cost_objective(backend):
    if backend == "highs" and not pulp.HiGHS().available():
        pytest.skip("optional highspy solver is not installed")
    problem = pulp.LpProblem("later_phase_separation")
    risk = pulp.LpVariable("risk", lowBound=0)
    head = pulp.LpVariable("head", 0, 1, cat="Binary")
    problem += head <= 1
    session = _SolverSession(MaskReuseSolverConfig(backend=backend))
    assert session.minimize(problem, risk, "risk")
    problem += risk <= 1e-7
    calls = []

    def separate():
        calls.append((risk.value(), head.value()))
        if head.value() - risk.value() > 1e-5:
            problem.addConstraint(head <= risk, "omitted_prompt_risk")
            return True
        return False

    problem._mask_reuse_separate_constraints = separate
    assert session.minimize(problem, -head, "cost")
    assert [head_value for _, head_value in calls] == [1, 0]
    assert head.value() == 0
    assert [row["phase"] for row in session.records] == [
        "risk",
        "cost",
        "cost",
    ]


@pytest.mark.parametrize("delay_stage", ["readback", "separation"])
def test_late_optimum_is_not_fixed_after_shared_budget_expiry(monkeypatch, delay_stage):
    pytest.importorskip("highspy")
    clock = [0.0]
    monkeypatch.setattr(solver_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    problem = pulp.LpProblem("late_optimum")
    x = pulp.LpVariable("x", 0, 1, cat="Binary")
    problem += x >= 1
    session = _SolverSession(MaskReuseSolverConfig(backend="highs", time_limit_seconds=10))
    if delay_stage == "readback":
        original_reader = solver_module._BatchHiGHS.findSolutionValues

        def reader(self, problem):
            result = original_reader(self, problem)
            clock[0] += 11
            return result

        monkeypatch.setattr(solver_module._BatchHiGHS, "findSolutionValues", reader)
    else:

        def separate():
            clock[0] += 11
            return False

        problem._mask_reuse_separate_constraints = separate
    with pytest.raises(MaskReuseSolverError, match="budget exhausted"):
        session.minimize(problem, x, "risk")
    assert "risk" not in problem.constraints
