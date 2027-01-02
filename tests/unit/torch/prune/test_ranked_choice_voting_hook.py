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

import torch
from omegaconf import OmegaConf

from modelopt.torch.prune.importance_hooks import RankedChoiceVotingHook


def test_zero_vote_experts_are_eliminated_first():
    router = torch.nn.Identity()
    cfg = OmegaConf.create({"ffn": {"moe": {"num_experts_per_tok": 2}}})
    hook = RankedChoiceVotingHook(router, {"block_config": cfg})
    router.register_forward_hook(hook)
    a = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    b = [6.0, 4.0, 5.0, 3.0, 2.0, 1.0]
    router(torch.tensor([a] * 7 + [b] * 3).unsqueeze(0))

    ranks = hook.to_dict()["expert_ranks"]
    assert ranks.tolist() == [4, 5, 3, 0, 1, 2]
