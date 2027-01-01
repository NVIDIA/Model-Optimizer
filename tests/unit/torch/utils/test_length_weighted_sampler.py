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

import numpy as np
import pytest

pytest.importorskip("transformers")
from modelopt.torch.utils.plugins.transformers_dataset import LengthWeightedRandomSampler


def test_draws_in_proportion_to_length():
    lengths = np.array([0, 1, 2, 3, 0, 10, 4])
    draws = 200_000
    counts = np.bincount(list(LengthWeightedRandomSampler(lengths, draws, seed=3)), minlength=7)
    p = lengths / lengths.sum()
    assert counts[lengths == 0].sum() == 0
    assert np.all(np.abs(counts - draws * p) <= 5 * np.sqrt(draws * p * (1 - p)))


def test_draw_ids_number_the_draws_across_epochs():
    """An epoch's draws depend only on the seed and the epoch; draw ids continue across epochs."""
    lengths = np.arange(1, 50)
    with_ids = LengthWeightedRandomSampler(lengths, seed=5, with_draw_ids=True)
    plain = LengthWeightedRandomSampler(lengths, seed=5)
    first = list(plain)
    for epoch in (0, 3):
        with_ids.set_epoch(epoch)
        plain.set_epoch(epoch)
        drawn = list(zip(plain, range(49 * epoch, 49 * epoch + 49)))
        assert list(with_ids) == list(with_ids) == drawn
    assert list(plain) != first
    assert list(LengthWeightedRandomSampler(lengths, seed=6)) != first
