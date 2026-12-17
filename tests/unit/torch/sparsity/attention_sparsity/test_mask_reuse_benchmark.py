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

"""Paired mask-reuse benchmark diagnostics."""

from hashlib import sha256

import pytest

from modelopt.torch.sparsity.attention_sparsity.calibration import summarize_mask_reuse_accuracy


def test_paired_accuracy_weights_tasks_equally_and_rejects_mismatched_prompts():
    baseline = [
        {
            "record_id": key,
            "dataset": key[0],
            "model": "model-revision",
            "arm": "dense",
            "prompt_hash": sha256(key.encode()).hexdigest(),
            "prompt_tokens": 256,
            "budget": 16,
            "finish_reason": "stop",
            "score": score,
        }
        for key, score in (("a1", 0), ("a2", 100), ("b1", 50))
    ]
    ids = [row["record_id"] for row in baseline]
    trial = [dict(row, arm="guarded") for row in reversed(baseline)]
    trial[0].update(score=0, finish_reason="length")
    trial[1].update(score=100)
    trial[2].update(score=100)
    result = summarize_mask_reuse_accuracy(baseline, trial, expected_ids=ids)
    assert result["macro_average"] == {"baseline": 50, "candidate": 50, "change": 0}
    assert result["change_interval_95"] == [-25, 25]
    assert result["tasks"]["b"]["change"] == -50
    assert result["tasks"]["b"]["candidate_at_limit"] == 1

    for broken in (
        trial[:-1],
        [*trial, trial[0]],
        [dict(trial[0], budget=32), *trial[1:]],
        [dict(trial[0], prompt_hash=trial[1]["prompt_hash"]), *trial[1:]],
    ):
        with pytest.raises(ValueError):
            summarize_mask_reuse_accuracy(baseline, broken, expected_ids=ids)
