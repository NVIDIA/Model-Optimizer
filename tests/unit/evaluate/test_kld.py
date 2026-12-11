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

import pytest
import torch

from modelopt.evaluate import kld


def test_conditional_kl_ignores_probability_moved_outside_the_top_k():
    log_p = torch.log_softmax(torch.tensor([[2.0, 1.0, 0.0]]), dim=-1)
    # Full-vocabulary log-probabilities, with most of the mass moved to a fourth token.
    log_q = torch.log_softmax(torch.tensor([[2.0, 1.0, 0.0, 5.0]]), dim=-1)[:, :3]

    assert kld.conditional_kl(log_p, log_q).item() == pytest.approx(0.0, abs=1e-6)
    assert kld.conditional_kl(log_p, log_q.flip(-1)).item() > 0.1
