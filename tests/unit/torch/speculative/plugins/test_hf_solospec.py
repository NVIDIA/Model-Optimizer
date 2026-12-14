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

"""CPU tests for the SoloSpec objective and the ``solospec`` mode on tiny models."""

import pytest

from modelopt.torch.speculative.config import SoloSpecConfig


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"solospec_objective": "el", "solospec_tv_pos_decay": 0.043}, "no TV mean to decay"),
        ({"solospec_draft_moe_topk": 1, "solospec_draft_moe_shared_topk": 2}, "not both"),
        ({"solospec_min_remaining": 1}, "greater than or equal to 2"),
        ({"solospec_block_len": 4, "solospec_min_remaining": 5}, "exceeds solospec_block_len 4"),
    ],
)
def test_config_refuses_settings_without_a_meaning(fields, match):
    with pytest.raises(ValueError, match=match):
        SoloSpecConfig(**fields)
