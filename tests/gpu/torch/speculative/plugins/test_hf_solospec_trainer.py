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

"""Tests of SoloSpecTrainer that spawn processes, which train on the CPU."""

import inspect
import json
from functools import partial

import numpy as np
import pytest
import torch
import transformers
from _test_utils.torch.distributed.utils import spawn_multiprocess_job
from _test_utils.torch.speculative.solospec_trainer import (
    THREADS,
    StopAfterUpdate,
    solospec_trainer,
    without_timings,
    write_workspace,
)
from packaging.version import Version

from modelopt.torch.speculative.plugins.solospec_draft import MIN_TRANSFORMERS_VERSION

pytestmark = pytest.mark.skipif(
    Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION),
    reason=f"SoloSpec needs transformers>={MIN_TRANSFORMERS_VERSION}",
)


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    return write_workspace(tmp_path_factory.mktemp("workspace"))


@pytest.fixture
def fixed_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(THREADS)
    yield
    torch.set_num_threads(before)


def _rows(log_history):
    return {row["step"]: without_timings(row) for row in log_history if "units" in row}


def _pytorch_mamba(set_attr=setattr):
    """Point NemotronH at its PyTorch Mamba functions, for training on the CPU: transformers binds
    them to the CUDA-only mamba-ssm and causal-conv1d kernels whenever those are installed."""
    from transformers.models.nemotron_h import modeling_nemotron_h as modeling

    for name, fn in list(vars(modeling).items()):
        reference = getattr(fn, "__wrapped__", None)
        if inspect.isfunction(fn) and getattr(reference, "__module__", None) == modeling.__name__:
            set_attr(modeling, name, reference)


def _train_on_two_processes(workspace, out, checkpoint, rank, size):
    """Updates 1 and 2 from scratch, then 3 and 4 from ``checkpoint``, on 2 processes x 2."""
    torch.set_num_threads(THREADS)
    _pytorch_mamba()
    ddp = {
        "gradient_accumulation_steps": 2,
        "save_strategy": "no",
        "ddp_backend": "gloo",
        "ddp_find_unused_parameters": False,
    }
    fresh = solospec_trainer(workspace, out / "fresh", **ddp)
    fresh.add_callback(StopAfterUpdate(2))
    fresh.train()
    resumed = solospec_trainer(workspace, out / "resumed", **ddp)
    resumed.train(resume_from_checkpoint=checkpoint)
    if rank == 0:
        for name, trainer in (("fresh", fresh), ("resumed", resumed)):
            (out / f"{name}.json").write_text(json.dumps(trainer.state.log_history))
    torch.distributed.destroy_process_group()


def test_two_processes_train_as_one(workspace, tmp_path, fixed_threads, monkeypatch):
    """2 processes x 2 accumulation steps train the updates of 1 process x 4, from scratch and from
    its checkpoint. The process count scales each process's gradient and returned loss."""
    _pytorch_mamba(monkeypatch.setattr)
    straight = solospec_trainer(workspace, tmp_path / "straight", gradient_accumulation_steps=4)
    straight.train()
    want = _rows(straight.state.log_history)
    checkpoint = str(tmp_path / "straight" / "checkpoint-2")
    # Without it, accelerate gives each CPU process its share of the cores, whatever THREADS says.
    monkeypatch.setenv("OMP_NUM_THREADS", str(THREADS))
    spawn_multiprocess_job(
        2, partial(_train_on_two_processes, workspace, tmp_path, checkpoint), backend="gloo"
    )
    fresh, resumed = (
        json.loads((tmp_path / f"{n}.json").read_text()) for n in ("fresh", "resumed")
    )
    for log_history, steps in ((fresh, (1, 2)), (resumed, (3, 4))):
        rows = _rows(log_history)
        for step in steps:
            assert rows[step] == pytest.approx(want[step], rel=1e-6), step
    # HF divides only a run's own summed loss by its updates, so a resumed run's is not their mean.
    losses = [row["loss"] for row in _rows(fresh).values()]
    assert fresh[-1]["train_loss"] == pytest.approx(np.mean(losses), rel=1e-6)
