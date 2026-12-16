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
"""Check the offline AL formula against a direct simulation of the verification rounds."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "examples/speculative_decoding/scripts/evaluate_external_draft.py"
)
_spec = importlib.util.spec_from_file_location("evaluate_external_draft", _SCRIPT)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
expected_rounds = _module.expected_rounds


def _rounds_by_dp(accept, draft_length):
    """Exact expected rounds by tracking the distribution of the current run of accepts."""
    n = len(accept)
    limit = n if draft_length is None else draft_length
    run = np.zeros(limit + 1)  # run[k] = P(k proposals accepted so far in this round)
    run[0] = 1.0
    rounds = 0.0
    for i in range(n):
        if i == n - 1:
            return rounds + 1.0
        new = np.zeros_like(run)
        # A full run means position i is the bonus token: the round ends there.
        rounds += run[limit]
        new[0] += run[limit]
        rounds += (run[:limit] * (1 - accept[i])).sum()
        new[0] += (run[:limit] * (1 - accept[i])).sum()
        new[1:] += run[:limit] * accept[i]
        run = new
    return rounds


@pytest.mark.parametrize("draft_length", [None, 1, 2, 3, 7])
def test_matches_simulation(draft_length):
    rng = np.random.default_rng(0)
    for n in [1, 2, 5, 40]:
        accept = rng.uniform(size=n)
        accept[rng.uniform(size=n) < 0.2] = 0.0  # exact zeros exercise the zero counter
        accept[rng.uniform(size=n) < 0.2] = 1.0
        assert expected_rounds(accept, draft_length) == pytest.approx(
            _rounds_by_dp(accept, draft_length)
        )


def test_hand_computed():
    ones, zeros = np.ones(10), np.zeros(10)
    assert expected_rounds(ones, None) == 1.0  # one round accepts everything
    assert expected_rounds(ones, 3) == 3.0  # rounds end at positions 3, 7 and 9
    assert expected_rounds(zeros, None) == 10.0  # every proposal rejected
    assert expected_rounds(zeros, 3) == 10.0
    assert expected_rounds(np.array([0.5, 0.5]), None) == pytest.approx(1.5)


def test_draft_lengths_reject_negative():
    parse = _module.parse_draft_length
    assert parse(" inf") is None
    assert parse(" 7") == 7
    with pytest.raises(SystemExit):  # expected_rounds would read past the window
        parse("-3")
