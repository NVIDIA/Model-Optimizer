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

"""Share the risk and tile-cost passes between fixed and joint mask reuse searches."""

import math
from fractions import Fraction

import numpy as np

from .mask_reuse import _Selection
from .mask_reuse_reduction import _DIVE_SHARE, _EXACT_SHARE, _PRICE_ROUNDS, _PricedRelaxation
from .mask_reuse_solver import (
    NATIVE_FEASIBILITY_TOLERANCE,
    MaskReuseAllocationPause,
    MaskReuseSolverError,
    MaskReuseSolverFailure,
    _risk_scale,
)

__all__: list[str] = []


def _selected_binary_keys(variables):
    keys = []
    for key, variable in variables.items():
        value = variable.varValue
        if value is None or not math.isfinite(value) or min(abs(value), abs(value - 1)) > 1e-6:
            return None
        if value > 0.5:
            keys.append(key)
    return keys


class _RefitIncumbent:
    """Keep the best work-feasible assignment seen for one range and target."""

    def __init__(self, menus, anchors, target, eligible, required, heads, include_anchor):
        self.keys = tuple(menus)
        self.menus = tuple(menus.values())
        self.anchor_mass = tuple(sum(map(Fraction, values)) for values in anchors)
        self.anchor_max = max(map(max, anchors))
        self.target = target
        self.eligible = eligible
        self.required = required
        self.heads = heads
        self.include_anchor = include_anchor
        peak = max(
            (max(option.risk_by_prompt) for menu in self.menus for option in menu), default=0.0
        )
        self.risk_scale = _risk_scale(max(peak, self.anchor_max) if include_anchor else peak)
        self.best: _Selection | None = None
        self.rank = None
        self.ceiling = None
        self.maximum: _Selection | None = None

    def consider(self, assignment):
        skipped = sum(option.bmm1_skipped_tiles for option in assignment)
        if skipped < self.required:
            return
        retained = sum(option.choice.retained_tiles for option in assignment)
        donors = tuple(0 if o.choice.fallback else o.choice.donor_head + 1 for o in assignment)
        reuse = tuple(
            sum(Fraction(option.risk_by_prompt[i]) for option in assignment)
            for i in range(len(self.anchor_mass))
        )
        total = tuple(x + y for x, y in zip(self.anchor_mass, reuse))
        risk = max(total if self.include_anchor else reuse)
        if self.ceiling is not None and risk > self.ceiling:
            return
        rank = (risk, retained, donors) if self.ceiling is None else (retained, risk, donors)
        if self.rank is not None and rank >= self.rank:
            return
        self.rank = rank
        individual = max((max(option.risk_by_prompt) for option in assignment), default=0.0)
        self.best = _Selection(
            self.target,
            dict(zip(self.keys, (o.choice for o in assignment), strict=True)),
            (),
            bmm1_eligible_tiles=self.eligible,
            bmm1_skipped_tiles=skipped,
            target_bmm1_skip_ratio_met=True,
            risk_objective=risk,
            worst_prompt_reuse_dropped_mass=float(max(reuse) / self.heads),
            mean_prompt_reuse_dropped_mass=float(sum(reuse) / (len(reuse) * self.heads)),
            worst_individual_reuse_dropped_mass=individual,
            worst_prompt_total_dropped_mass=float(max(total) / self.heads),
            mean_prompt_total_dropped_mass=float(sum(total) / (len(total) * self.heads)),
            worst_individual_dropped_mass=max(self.anchor_max, individual),
        )

    def initialize(self):
        # Head choices are independent at fixed topology. This assignment attains
        # the largest possible integer work saving and witnesses feasibility.
        assignment = [
            min(
                menu,
                key=lambda o: (
                    -o.bmm1_skipped_tiles,
                    max(o.risk_by_prompt),
                    0 if o.choice.fallback else o.choice.donor_head + 1,
                ),
            )
            for menu in self.menus
        ]
        spare = sum(o.bmm1_skipped_tiles for o in assignment) - self.required
        if spare < 0:
            self.required += spare
            self.consider(assignment)
            self.maximum = self.best
            self.best = self.rank = None
            self.required -= spare
            return
        self.consider(assignment)
        for i in sorted(range(len(assignment)), key=lambda i: -max(assignment[i].risk_by_prompt)):
            old = assignment[i]
            affordable = (
                o for o in self.menus[i] if old.bmm1_skipped_tiles - o.bmm1_skipped_tiles <= spare
            )
            new = min(
                affordable,
                key=lambda o: (
                    max(o.risk_by_prompt),
                    sum(o.risk_by_prompt),
                    -o.bmm1_skipped_tiles,
                    not o.choice.fallback,
                    o.choice.donor_head,
                ),
            )
            spare -= old.bmm1_skipped_tiles - new.bmm1_skipped_tiles
            assignment[i] = new
        self.consider(assignment)


def _inclusive_limit(value):
    # Preserve every policy accepted at the limit by the native solver.
    return value + 4 * NATIVE_FEASIBILITY_TOLERANCE + 1e-12 * abs(value)


class _PolicySearch:
    """Minimize risk over all targets, then spend a single tolerance on tile cost.

    A key is one target for fixed refit or a tuple of targets for joint search.
    Feasible policies retain exact risk. Price and solver bounds use scaled units.
    """

    def __init__(self, session, heads, remaining, scale=1.0):
        self.session = session
        self.remaining = remaining
        self._relaxed = {}
        self.heads = heads
        self.scale = scale
        self.tolerance = Fraction(str(session.config.risk_absolute_tolerance)) * heads
        self.price_tolerance = max(0.01 * float(self.tolerance), 1e-9 * heads) * scale
        self.rows = {}
        self.feasible = {}
        self.priced = {}
        self._point = None

    def _best_risk(self):
        return min(s.risk_objective for s in self.feasible.values())

    def _limit(self, risk):
        return float(risk) * self.scale + NATIVE_FEASIBILITY_TOLERANCE

    def price(self, key, relaxation):
        stop = self._limit(self._best_risk() + self.tolerance) if self.feasible else None
        prices = relaxation.maximize(
            start=self._point,
            tolerance=self.price_tolerance,
            max_rounds=_PRICE_ROUNDS,
            stop_above=stop,
            remaining=self.remaining,
        )
        self._point = relaxation.point(prices)
        self.priced[key] = prices
        if not prices.stopped_above:
            self._relaxed[key] = relaxation
        return not prices.stopped_above

    def _cost_reduction(self, key, ceiling, current, dive, fixed, restrict):
        # First discard choices outside the risk ceiling, then price risk rows
        # against that ceiling to bound and prune the tile-cost problem.
        limit = _inclusive_limit(float(ceiling) * self.scale)
        relaxed = self._relaxed[key]
        keep = relaxed.reduce(self.priced[key], limit)
        costs = _PricedRelaxation(
            relaxed.tables, relaxed.edge_allowed, relaxed.donor_allowed, limit, keep
        )
        if not costs.connected():
            return keep, None
        prices = costs.maximize(tolerance=0.5, max_rounds=_PRICE_ROUNDS, remaining=self.remaining)
        near = prices.bound + max(
            2.0, 0.5 * float(self.tolerance) * self.scale * float(sum(map(np.sum, prices.weights)))
        )

        # The fixed-layout program counts reused tiles once. The relaxation
        # and joint program charge for anchors and count reused tiles twice.
        def objective(cost):
            return cost if fixed is None else (cost - fixed) / 2

        def cost():
            policy = current()
            if policy is None:
                return math.inf
            if fixed is None:
                return policy.combined_tile_cost
            return fixed + 2 * sum(c.retained_tiles for c in policy.choices.values())

        if cost() > near:
            inside = costs.reduce(prices, near)
            if restrict is not None and current() is not None:
                inside = restrict(inside, limit)
            dive(inside, objective(near))
        if current() is not None:
            keep = costs.reduce(prices, cost() + 0.5)
        return keep, objective(prices.bound)

    def solve_stage(
        self,
        key,
        phase,
        stages_left,
        solve,
        current,
        ceiling,
        *,
        fixed=None,
        restrict=None,
        most_work=None,
        **coordinates,
    ):
        """Record a single pass. Only the full solve and valid price bounds certify it."""
        session = self.session
        seconds = self.remaining() / stages_left
        prices = self.priced.get(key)
        bound = prices.bound if phase == "risk" and prices is not None else None
        met = proof = None
        receipt: dict = {"status": "budget_exhausted"}
        if fixed is None:
            receipt["finished"] = False

        def dive(keep, objective):
            # A restricted solve can improve the incumbent, never certify the optimum.
            part = session.stage(_DIVE_SHARE * seconds)
            try:
                solve(keep, part, objective)
            except (MaskReuseSolverFailure, MaskReuseAllocationPause):
                raise
            except MaskReuseSolverError:
                pass
            finally:
                session.record_stage(part, False, restricted=True, **coordinates)

        def risk():
            return float(current().risk_objective) * self.scale

        def reduction(value):
            keep = self._relaxed[key].reduce(prices, _inclusive_limit(value))
            return keep if restrict is None else restrict(keep, None)

        if seconds > 0:
            stage = session.stage(seconds)
            try:
                keep = None
                if phase == "maximum_work":
                    keep = most_work
                elif phase == "cost" and prices is not None:
                    keep, bound = self._cost_reduction(key, ceiling, current, dive, fixed, restrict)
                elif phase == "risk":
                    if most_work is not None and current() is None:
                        # In discovery the work target may be impossible. Only
                        # infeasibility of this probe settles the full problem.
                        probe = session.stage(seconds)
                        try:
                            met = solve(most_work, probe)
                        finally:
                            probed = session.record_stage(
                                probe, False, restricted=True, **coordinates
                            )
                        if met is False and current() is None:
                            proof = probed
                    if bound is not None and current() is not None:
                        limit = bound + float(self.tolerance) * self.scale
                        near = 0.5 * (bound + limit)
                        if near < risk():
                            dive(reduction(near), near)
                        if risk() <= limit:
                            # Already within tolerance. Reserve time for the cost pass.
                            stage = session.stage(_EXACT_SHARE * seconds)
                        keep = reduction(risk())
                if proof is None:
                    met = solve(keep, stage)
            except (MaskReuseSolverFailure, MaskReuseAllocationPause):
                raise
            except MaskReuseSolverError:
                met = None
            receipt = proof or session.record_stage(stage, met is True, **coordinates)
        if bound is not None:
            receipt["dual_bound"] = max(receipt.get("dual_bound", -math.inf), bound)
        self.rows[key][phase] = receipt
        return met

    def _risk_pass(self, keys, run):
        for i, key in enumerate(keys):
            # Each solve can improve the incumbent, which may rule out later targets.
            limit = self._limit(self._best_risk() + self.tolerance) if self.feasible else math.inf

            def pruned(k, limit=limit):
                return k in self.priced and self.priced[k].bound > limit

            if pruned(key):
                self.rows[key]["risk"] = {
                    "phase": "risk",
                    "status": "pruned_by_risk_bound",
                    "dual_bound": self.priced[key].bound,
                    "finished": False,
                }
            else:
                run(key, "risk", sum(not pruned(k) for k in keys[i + 1 :]) + 2)

    def select(self, run, *, refits=None):
        # Fixed-layout feasibility is known up front. Discovery resolves it as it goes.
        keys = list(self.feasible if refits is not None else self.rows)
        self._risk_pass(keys, run)
        if not self.feasible:
            return None
        best = self._best_risk()
        ceiling = best + self.tolerance
        bounds = {
            k: self.rows[k]["risk"].get("dual_bound")
            for k in keys
            if self.rows[k].get("feasible") is not False
        }
        lower = None
        if None not in bounds.values():
            lower = min(min(bounds.values()) / self.scale, float(best))

        def within(limit):
            cutoff = self._limit(limit)
            return [k for k, bound in bounds.items() if bound is None or bound <= cutoff]

        certificate = None
        if all(self.rows[k]["risk"].get("finished") for k in within(ceiling)):
            certificate = "optimum"
        elif lower is not None and best <= Fraction(lower) + self.tolerance:
            # With only a lower bound, measuring from the incumbent could spend
            # the tolerance twice.
            certificate = "lower_bound"
            ceiling = Fraction(lower) + self.tolerance
        eligible = within(ceiling)
        for i, key in enumerate(eligible):
            run(key, "cost", len(eligible) - i, ceiling)

        def cost(key, retained):
            if refits is None:
                return retained
            # The refit objective omits the anchors and counts each reused tile once.
            return 2 * retained + self.rows[key]["retained_anchor_tiles"]

        def rank(key):
            policy = self.feasible[key]
            if refits is None:
                return policy.combined_tile_cost, key
            return cost(key, sum(c.retained_tiles for c in policy.choices.values())), key

        winner = min((k for k, s in self.feasible.items() if s.risk_objective <= ceiling), key=rank)
        selected = self.feasible[winner]
        # Refit unscales its receipts per target. Its native tolerance still depends on that scale.
        scale = refits[winner].risk_scale if refits is not None else Fraction(self.scale)
        complete = (
            certificate is not None
            and lower is not None
            and selected.risk_objective
            <= Fraction(lower)
            + self.tolerance
            + Fraction(str(NATIVE_FEASIBILITY_TOLERANCE)) / scale
            and self.rows[winner].get("cost", {}).get("finished", False)
        )
        winning_rank = rank(winner)
        for key in eligible:
            bound = self.rows[key].get("cost", {}).get("dual_bound")
            if bound is None or (cost(key, math.ceil(bound - 1e-6)), key) < winning_rank:
                complete = False
                break
        self.rows[winner]["selection_outcome"] = {
            "status": "within_tolerance" if complete else "feasible",
            "risk_certificate": certificate,
            "risk_lower_bound": None if lower is None else lower / self.heads,
            "risk_upper_bound": float(best / self.heads),
            "risk_ceiling": float(ceiling / self.heads),
        }
        return selected
