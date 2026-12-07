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
from _test_utils.torch.distributed.utils import distributed_size_1
from _test_utils.torch.megatron.utils import initialize_for_megatron
from megatron.core.parallel_state import destroy_model_parallel


def test_a_failed_test_does_not_leave_megatron_groups_to_the_next():
    """What ``distributed_setup_size_1`` runs around each in-process test."""
    with pytest.raises(RuntimeError, match="test failed"), distributed_size_1():
        initialize_for_megatron()
        raise RuntimeError("test failed")

    with distributed_size_1():
        initialize_for_megatron()  # "data parallel group is already initialized" if left
        destroy_model_parallel()
