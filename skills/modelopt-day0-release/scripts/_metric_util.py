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

"""Helpers shared by the evaluation-tool adapters of the verbosity gate."""

import math


def _matches_exclude(run_dir, exclude):
    """True if ``run_dir`` contains ``exclude`` as a run of whole ``_``-delimited tokens.

    Substring matching would drop unrelated dirs by default (``eval_highctx`` contains
    ``_high``), but a single-token check would make any multi-token value such as
    ``high_effort`` match nothing at all -- and "matches nothing" fails *open* here.
    """
    want = [t for t in exclude.strip("_").split("_") if t]
    if not want:
        return False
    toks = run_dir.split("_")
    return any(toks[i : i + len(want)] == want for i in range(len(toks) - len(want) + 1))


def nonnegative(x):
    """True for a finite number at or above zero (NaN, infinity, None, strings and booleans are not)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


def positive(x):
    """True for a finite number above zero (NaN, infinity, None, strings and booleans are not)."""
    return nonnegative(x) and x > 0
