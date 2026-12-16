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

"""Multi-update SoloSpecTrainer tests on a tiny NemotronH on CPU."""

import inspect
import json
import shutil
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import transformers
from _test_utils.torch.distributed.utils import spawn_multiprocess_job
from _test_utils.torch.speculative.solospec_trainer import (
    SEED,
    THREADS,
    StopAfterUpdate,
    converted_model,
    solospec_config,
    solospec_data_args,
    solospec_trainer,
    training_args,
    without_timings,
    write_workspace,
)
from packaging.version import Version

from modelopt.torch.speculative.plugins.hf_solospec import UNITS, metrics_row
from modelopt.torch.speculative.plugins.hf_solospec_trainer import (
    RUN_IDENTITY_NAME,
    make_solospec_data_module,
)
from modelopt.torch.speculative.plugins.solospec_draft import MIN_TRANSFORMERS_VERSION
from modelopt.torch.utils.plugins.transformers_dataset import LengthWeightedRandomSampler

pytestmark = pytest.mark.skipif(
    Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION),
    reason=f"SoloSpec needs transformers>={MIN_TRANSFORMERS_VERSION}",
)


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    before = torch.get_num_threads()
    torch.set_num_threads(THREADS)
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            _pytorch_mamba(monkeypatch.setattr)
            yield write_workspace(tmp_path_factory.mktemp("workspace"))
    finally:
        torch.set_num_threads(before)


def _rows(log_history):
    return {row["step"]: row for row in log_history if "units" in row}


def _pytorch_mamba(set_attr=setattr):
    """Point NemotronH at its PyTorch Mamba functions, for training on the CPU: transformers binds
    them to the CUDA-only mamba-ssm and causal-conv1d kernels whenever those are installed."""
    from transformers.models.nemotron_h import modeling_nemotron_h as modeling

    for name, fn in list(vars(modeling).items()):
        reference = getattr(fn, "__wrapped__", None)
        if inspect.isfunction(fn) and getattr(reference, "__module__", None) == modeling.__name__:
            set_attr(modeling, name, reference)


def _lora_params(model):
    return [p for n, p in model.named_parameters() if "lora_" in n]


@pytest.fixture(scope="module")
def straight_run(workspace, tmp_path_factory):
    """SoloSpecTrainer to step 4, with checkpoints at steps 2 and 4."""
    out = tmp_path_factory.mktemp("straight")
    trainer = solospec_trainer(workspace, out)
    trainer.train()
    return SimpleNamespace(
        rows=_rows(trainer.state.log_history), out=out, lora=_lora_params(trainer.model)
    )


def test_updates_follow_their_definition(workspace, straight_run, tmp_path):
    """An update backpropagates the unnormalized loss of the sampler's next draws, divides the summed
    gradient by their units, clips it and takes an AdamW step: every logged row and the final adapter
    equal this reference's, bit for bit."""
    args = training_args(tmp_path)
    config = solospec_config()
    model = converted_model(workspace, config).train()
    data_args = solospec_data_args(workspace)
    dataset = make_solospec_data_module(data_args, config, args)["train_dataset"]
    params = _lora_params(model)
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay)
    num_draws = args.max_steps * args.gradient_accumulation_steps
    draws = iter(LengthWeightedRandomSampler(dataset.anchor_positions, num_draws, SEED, True))
    for step in range(1, args.max_steps + 1):
        sums = 0
        for _ in range(args.gradient_accumulation_steps):
            item = dataset[next(draws)]
            out = model(input_ids=item["input_ids"][None], anchors=item["anchors"][None])
            out.loss.backward()
            sums = sums + out.metrics
        for param in params:
            param.grad.div_(sums[UNITS].item())
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item()
        # Above max_grad_norm, so the comparison covers clipping.
        assert grad_norm > args.max_grad_norm
        optimizer.step()
        optimizer.zero_grad()
        want = {**metrics_row(sums, config.solospec_passes), "grad_norm": grad_norm}
        want["learning_rate"] = args.learning_rate
        assert {k: straight_run.rows[step][k] for k in want} == want, step
    assert all(torch.equal(a, b) for a, b in zip(straight_run.lora, params, strict=True))


def test_rows_pool_the_log_window(workspace, straight_run, tmp_path):
    """With logging_steps 2, a row sums two updates' metrics over their units."""
    trainer = solospec_trainer(workspace, tmp_path, logging_steps=2, save_strategy="no")
    trainer.add_callback(StopAfterUpdate(2))
    trainer.train()
    row, pair = _rows(trainer.state.log_history)[2], [straight_run.rows[1], straight_run.rows[2]]
    units = sum(r["units"] for r in pair)
    assert row["units"] == units
    for key in ("loss", "tv", "ce", "commit"):
        pooled = sum(r[key] * r["units"] for r in pair) / units
        assert row[key] == pytest.approx(pooled, rel=1e-12), key


def test_batches_of_two_train_as_two_accumulation_steps(workspace, straight_run, tmp_path):
    """2 sequences per forward train the straight run's updates of 2 accumulation steps, here from
    its checkpoint: without pooled windows, the micro-batch is no part of the run identity."""
    trainer = solospec_trainer(
        workspace, tmp_path, per_device_train_batch_size=2, gradient_accumulation_steps=1
    )
    trainer.train(resume_from_checkpoint=str(straight_run.out / "checkpoint-2"))
    rows = _rows(trainer.state.log_history)
    for step in (3, 4):
        want = without_timings(straight_run.rows[step])
        assert without_timings(rows[step]) == pytest.approx(want, rel=1e-6), step


def test_resume_refuses_another_run(workspace, straight_run, tmp_path):
    """A resume with another corpus, cap or seed, objective field, micro-batch of pooled windows or
    update rule is refused, naming every key."""
    trainer = solospec_trainer(
        workspace,
        tmp_path,
        {"solospec_tv_weight": 1.0, "solospec_pool_windows": True},
        {"sample_size": 100, "max_completion_tokens": 48},
        seed=SEED + 1,
        gradient_accumulation_steps=4,
        learning_rate=5e-4,
        weight_decay=0.5,
        warmup_steps=1,
        max_steps=8,
        max_grad_norm=1.0,
    )
    keys = (
        "data.max_completion_tokens, data.records, data.seed, data.tokens_sha256, "
        "modes.solospec.solospec_pool_windows, modes.solospec.solospec_tv_weight, "
        "training.learning_rate, training.max_grad_norm, training.max_steps, "
        "training.per_device_train_batch_size, training.sequences_per_update, "
        "training.warmup_steps, training.weight_decay"
    )
    with pytest.raises(ValueError, match=rf"another {keys}\. "):
        trainer.train(resume_from_checkpoint=str(straight_run.out / "checkpoint-2"))


@pytest.mark.parametrize("changed_column", [None, "prompt_ids", "completion_ids"])
def test_resume_checks_corpus_tokens(workspace, straight_run, tmp_path, changed_column):
    records = (workspace / "corpus.jsonl").read_text().splitlines()
    if changed_column is not None:
        record = json.loads(records[0])
        tokens = record[changed_column]
        tokens[0] = 19 if tokens[0] != 19 else 20
        records[0] = json.dumps(record)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(records) + "\n")
    trainer = solospec_trainer(workspace, tmp_path / "out", data={"data_path": str(corpus)})
    checkpoint = str(straight_run.out / "checkpoint-2")
    if changed_column is None:
        trainer._load_from_checkpoint(checkpoint)
    else:
        with pytest.raises(ValueError, match=r"data\.tokens_sha256"):
            trainer._load_from_checkpoint(checkpoint)


def test_resume_takes_a_field_newer_than_the_checkpoint_at_its_default(
    workspace, straight_run, tmp_path
):
    """A checkpoint saved before a mode-config field existed trained as its default (0) does."""
    checkpoint = shutil.copytree(straight_run.out / "checkpoint-2", tmp_path / "checkpoint-2")
    identity = json.loads((checkpoint / RUN_IDENTITY_NAME).read_text())
    del identity["modes"]["solospec"]["solospec_anchor_weight"]
    (checkpoint / RUN_IDENTITY_NAME).write_text(json.dumps(identity))
    solospec_trainer(workspace, tmp_path / "zero")._load_from_checkpoint(str(checkpoint))
    trainer = solospec_trainer(workspace, tmp_path / "other", {"solospec_anchor_weight": 0.1})
    with pytest.raises(ValueError, match=r"another modes\.solospec\.solospec_anchor_weight\. "):
        trainer._load_from_checkpoint(str(checkpoint))


def test_resume_needs_the_whole_state(workspace, straight_run, tmp_path):
    """Without any one of these files, HF would resume without that state silently. A checkpoint
    holds the adapter, not a copy of the base model."""
    assert not list((straight_run.out / "checkpoint-2").glob("model*"))
    trainer = solospec_trainer(workspace, tmp_path / "out")
    for name in ("optimizer.pt", "scheduler.pt", RUN_IDENTITY_NAME):
        checkpoint = shutil.copytree(straight_run.out / "checkpoint-2", tmp_path / name)
        (checkpoint / name).unlink()
        with pytest.raises(FileNotFoundError, match=f"has no {name}"):
            trainer.train(resume_from_checkpoint=str(checkpoint))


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


def test_two_processes_train_as_one(workspace, tmp_path, monkeypatch):
    """2 processes x 2 accumulation steps train the updates of 1 process x 4, from scratch and from
    its checkpoint. The process count scales each process's gradient and returned loss."""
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
            assert without_timings(rows[step]) == pytest.approx(
                without_timings(want[step]), rel=1e-6
            ), step
    # HF divides only a run's own summed loss by its updates, so a resumed run's is not their mean.
    losses = [row["loss"] for row in _rows(fresh).values()]
    assert fresh[-1]["train_loss"] == pytest.approx(np.mean(losses), rel=1e-6)
