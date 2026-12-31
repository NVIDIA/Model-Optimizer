# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import contextlib
import os
import platform

import pytest

# Enforce no HuggingFace Hub network access for unit tests
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

with contextlib.suppress(ImportError):
    import huggingface_hub.constants as _hf_constants

    _hf_constants.HF_HUB_OFFLINE = True


def _pools_shut_down_at_teardown():
    pools = {}
    yield pools
    for pool in pools.values():
        pool.shutdown()


@pytest.fixture(scope="session")
def _cpu_pools():
    yield from _pools_shut_down_at_teardown()


@pytest.fixture(scope="module")
def _cpu_pools_x4():
    """The four-rank pool of one test module, shut down with it.

    An idle rank keeps what its jobs imported and built, about 0.6 GB after one job. Four of them
    kept to the end of the session, as the two ranks are, left the CI runner short of memory in
    the tests that ran later.
    """
    yield from _pools_shut_down_at_teardown()


def _cpu_pool(pools, world_size):
    if platform.system() == "Windows":
        pytest.skip("Multi-rank tests are not run on Windows")
    # Lazy: the onnx-only partial-install job has no torch.
    from _test_utils.torch.distributed.utils import (
        DistributedWorkerPool,
        get_live_pool,
        reseeding_worker_teardown,
    )

    # Replaced if an earlier test hung and killed it, so one hang fails one test.
    return get_live_pool(
        pools,
        world_size,
        lambda: DistributedWorkerPool(
            world_size=world_size, backend="gloo", teardown_fn=reseeding_worker_teardown
        ),
    )


@pytest.fixture
def cpu_dist_workers(_cpu_pools):
    """Two persistent gloo ranks shared by every multi-rank unit test.

    A fresh spawn per test re-imports torch and transformers in each child (~10-20s on CI), so the
    workers start once (a killed pool is rebuilt). Jobs must leave the process group intact and
    undo any global state they set. The workers reseed after each job, so every job starts from
    the seed a freshly spawned rank gets.
    """
    return _cpu_pool(_cpu_pools, 2)


@pytest.fixture
def cpu_dist_workers_x4(_cpu_pools_x4):
    """Four such ranks, for the tests that need two groups of replicas.

    They start on the first use in a test module and stop when the module ends.
    """
    return _cpu_pool(_cpu_pools_x4, 4)
