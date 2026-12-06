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

"""Tests of SoloSpecTrainer that spawn processes, which train on the CPU, or need a GPU for its
CUDA graphs."""

import inspect
import json
from functools import partial

import numpy as np
import pytest
import torch
import transformers
from _test_utils.torch.distributed.utils import spawn_multiprocess_job
from _test_utils.torch.speculative.solospec import TINY_FAMILY_MODELS
from _test_utils.torch.speculative.solospec_trainer import (
    THREADS,
    StopAfterUpdate,
    solospec_config,
    solospec_data_args,
    solospec_trainer,
    training_args,
    without_timings,
    write_workspace,
)
from packaging.version import Version

import modelopt.torch.speculative as mtsp
from modelopt.torch.speculative.plugins.hf_solospec_trainer import (
    SoloSpecTrainer,
    make_solospec_data_module,
)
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


def _train(workspace, output_dir, graphs):
    """Each update's logged row, without timings or memory, of two updates of two micro-batches of
    two sequences."""
    model = TINY_FAMILY_MODELS["qwen3"](dtype=torch.bfloat16)
    config = solospec_config(
        solospec_block_len=6, solospec_windows_per_seq=4, solospec_cuda_graphs=graphs
    )
    mtsp.convert(model, [("solospec", config.model_dump())])
    torch.manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(std=0.1)
    args = training_args(
        output_dir,
        use_cpu=False,
        max_steps=2,
        per_device_train_batch_size=2,
        # SGD, as test_solospec_graphs.py trains: AdamW's first step would turn a rounding
        # difference into a full step. Its steps move the LoRA far enough that the second update
        # shows which weights the graphs read.
        optim="sgd",
        learning_rate=0.1,
        max_grad_norm=1.0,
        save_strategy="no",
    )
    # Short records within the tiny Qwen3's 64 positions.
    data_args = solospec_data_args(workspace, sample_size=16, max_completion_tokens=40)
    trainer = SoloSpecTrainer(
        model=model, args=args, **make_solospec_data_module(data_args, config, args)
    )
    trainer.train()
    if graphs:
        assert model._solospec_graphs.passes, "the graphs never replayed"
    return [without_timings(row) for row in trainer.state.log_history if "units" in row]


def _gap(rows, reference):
    """The largest relative difference of the logged values over the updates."""
    gap = 0.0
    for row, ref_row in zip(rows, reference, strict=True):
        assert row.keys() == ref_row.keys()
        for key, ref in ref_row.items():
            gap = max(gap, abs(row[key] - ref) / max(abs(ref), 1e-6))
    return gap


def test_graphs_replay_the_eager_updates(workspace, tmp_path, monkeypatch):
    """The trainer turns the graphs on for the corpus's longest record, on one GPU: two updates of
    two micro-batches agree with the eager ones to BF16's precision, as in test_solospec_graphs.py.
    """
    # HF would run one process on every visible GPU; SoloSpec trains one GPU per process.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    # The trainer's wiring of the graphs knows no family; test_solospec_graphs.py covers them.
    runs = {
        name: _train(workspace, tmp_path / name, graphs=name == "graphed")
        for name in ("eager", "eager_again", "graphed")
    }
    noise = _gap(runs["eager_again"], runs["eager"])
    assert _gap(runs["graphed"], runs["eager"]) <= max(2 * noise, 2e-2)
