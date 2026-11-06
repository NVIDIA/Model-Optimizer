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

"""CPU tests for SoloSpecTrainer on a tiny NemotronH."""

import gc
import json
import shutil
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")
import transformers
from _test_utils.torch.speculative.solospec_trainer import (
    CAP,
    SEED,
    StopAfterUpdate,
    converted_model,
    solospec_config,
    solospec_data_args,
    solospec_trainer,
    training_args,
    without_timings,
    write_workspace,
)
from _test_utils.torch.transformers_models import get_tiny_tokenizer
from packaging.version import Version
from transformers import TrainerCallback

from modelopt.torch.speculative.config import SoloSpecConfig
from modelopt.torch.speculative.plugins.hf_solospec import UNITS, metrics_row
from modelopt.torch.speculative.plugins.hf_solospec_trainer import (
    RUN_IDENTITY_NAME,
    SoloSpecTrainer,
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
    return write_workspace(tmp_path_factory.mktemp("workspace"))


def _rows(trainer):
    return {row["step"]: row for row in trainer.state.log_history if "units" in row}


def _lora_params(model):
    return [p for n, p in model.named_parameters() if "lora_" in n]


@pytest.fixture(scope="module")
def straight_run(workspace, tmp_path_factory):
    """SoloSpecTrainer to step 4, with checkpoints at steps 2 and 4."""
    out = tmp_path_factory.mktemp("straight")
    trainer = solospec_trainer(workspace, out)
    trainer.train()
    return SimpleNamespace(rows=_rows(trainer), out=out, lora=_lora_params(trainer.model))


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
    row, pair = _rows(trainer)[2], [straight_run.rows[1], straight_run.rows[2]]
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
    rows = _rows(trainer)
    for step in (3, 4):
        want = without_timings(straight_run.rows[step])
        assert without_timings(rows[step]) == pytest.approx(want, rel=1e-6), step


def test_garbage_collector_is_frozen_while_training(workspace, tmp_path):
    """From the first update until training ends, also by an error: a full collection would pause
    the process."""
    # Python 3.12 keeps some objects frozen, and freezes them again in every full collection.
    gc.collect()
    before = gc.get_freeze_count()

    class _Probe(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            assert gc.get_freeze_count() > before
            raise RuntimeError("update 1 failed")

    trainer = solospec_trainer(workspace, tmp_path, gradient_accumulation_steps=1)
    trainer.add_callback(_Probe)
    with pytest.raises(RuntimeError, match="update 1"):
        trainer.train()
    assert gc.get_freeze_count() == 0


def test_resume_refuses_another_run(workspace, straight_run, tmp_path):
    """A resume with another corpus, cap or seed, objective field, micro-batch of pooled windows or
    update rule is refused, naming every key; the CUDA graph setting, run-only, may change."""
    trainer = solospec_trainer(
        workspace,
        tmp_path,
        {"solospec_tv_weight": 1.0, "solospec_pool_windows": True, "solospec_cuda_graphs": False},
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
        "data.lengths_sha1, data.max_completion_tokens, data.records, data.seed, "
        "modes.solospec.solospec_pool_windows, modes.solospec.solospec_tv_weight, "
        "training.learning_rate, training.max_grad_norm, training.max_steps, "
        "training.per_device_train_batch_size, training.sequences_per_update, "
        "training.warmup_steps, training.weight_decay"
    )
    with pytest.raises(ValueError, match=rf"another {keys}\. "):
        trainer.train(resume_from_checkpoint=str(straight_run.out / "checkpoint-2"))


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


def test_data_settings_reach_the_dataset_and_the_sampler(model_and_data, workspace, tmp_path):
    """The windows and the cut follow the objective; the cap, the sample size and data_seed the
    data and training sections. One epoch of draws spans the run, by anchor positions, with the
    dataset's seed. DDP broadcasts no buffers: none changes, and the draft-weight copies are large."""
    # Not the defaults, several of which are 8, so a swapped field shows.
    config = SoloSpecConfig(
        solospec_windows_per_seq=5,
        solospec_min_remaining=3,
        solospec_passes=2,
        solospec_block_len=7,
    )
    data_args = solospec_data_args(workspace, sample_size=10)
    args = training_args(tmp_path, data_seed=7)
    module = make_solospec_data_module(data_args, config, args)
    dataset = module["train_dataset"]
    assert (dataset.windows, dataset.min_remaining, dataset.reach) == (5, 3, 14)
    assert (dataset.max_completion_tokens, len(dataset), dataset.seed) == (CAP, 10, 7)
    trainer = SoloSpecTrainer(model=model_and_data[0], args=args, **module)
    sampler, positions = trainer._get_train_sampler(), dataset.anchor_positions
    assert (sampler.seed, len(sampler)) == (7, args.max_steps * args.gradient_accumulation_steps)
    assert np.array_equal(sampler.probabilities, positions / positions.sum())
    assert trainer.accelerator.ddp_handler.broadcast_buffers is False


def test_data_module_refuses_the_mask_id_in_completions(workspace, tmp_path, monkeypatch):
    """A completion token up to the cap is a target: the drafter cannot propose MASK (18). The scan
    goes by slices of records and names a record by its place in the corpus."""
    monkeypatch.setattr(
        "modelopt.torch.speculative.plugins.hf_solospec_trainer._MASK_SCAN_RECORDS", 2
    )
    corpus = tmp_path / "corpus.jsonl"
    completions = ([22, 23], [22, 23], [22, 18, 18])
    records = [{"prompt_ids": [20, 21], "completion_ids": c} for c in completions]
    corpus.write_text("".join(json.dumps(r) + "\n" for r in records))
    data_args = solospec_data_args(workspace, data_path=str(corpus), max_completion_tokens=2)
    with pytest.raises(ValueError, match=r"1 completion token is the MASK id 18 .*\(records 2\)"):
        make_solospec_data_module(data_args, solospec_config(), training_args(tmp_path))


def test_data_module_reads_the_chat_template_file(workspace, tmp_path):
    """data.chat_template is a template file, as for DFlash."""
    template = tmp_path / "template.jinja"
    template.write_text("{% for m in messages %}[{{ m['content'] }}]{% endfor %}")
    chat = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    (tmp_path / "chats.jsonl").write_text(json.dumps({"messages": chat}) + "\n")
    data_args = solospec_data_args(
        workspace, data_path=str(tmp_path / "chats.jsonl"), chat_template=str(template)
    )
    tokenizer = get_tiny_tokenizer()
    module = make_solospec_data_module(
        data_args, SoloSpecConfig(), training_args(tmp_path), tokenizer
    )
    assert tokenizer.decode(module["train_dataset"].records[0]["prompt_ids"]) == "[Hi]"


@pytest.fixture(scope="module")
def model_and_data(workspace, tmp_path_factory):
    args = training_args(tmp_path_factory.mktemp("setup"))
    config = solospec_config()
    model = converted_model(workspace, config)
    data_module = make_solospec_data_module(solospec_data_args(workspace), config, args)
    return model, data_module


@pytest.mark.parametrize(
    ("change", "env", "fix"),
    [
        ({"torch_compile": True}, {}, "torch_compile false"),
        ({"gradient_checkpointing": True}, {}, "gradient_checkpointing false"),
        ({"fsdp": True}, {}, "drop FSDP"),
        # A resume would train on the run's first draws again.
        ({"ignore_data_skip": True}, {}, "ignore_data_skip false"),
        # Workers out of order would make the draws a resume skips not the ones trained on.
        ({"dataloader_num_workers": 2, "dataloader_in_order": False}, {}, "dataloader_in_order"),
        # A retry would train smaller micro-batches than the update draws.
        ({"auto_find_batch_size": True}, {}, "auto_find_batch_size false"),
        # Each would give an update other sequences than the ones drawn for it.
        ({"accelerator_config": {"split_batches": True}}, {}, "dispatch_batches false"),
        ({"accelerator_config": {"dispatch_batches": True}}, {}, "dispatch_batches false"),
        # It steps inside backward, before the update's units are known.
        ({"optim": "adalomo"}, {}, "set training.optim"),
        ({"neftune_noise_alpha": 5.0}, {}, "unset training.neftune_noise_alpha"),
        # accelerate launch exports these from the user's accelerate config.
        ({}, {"ACCELERATE_MIXED_PRECISION": "bf16"}, "ACCELERATE_MIXED_PRECISION=no"),
        ({}, {"ACCELERATE_DYNAMO_BACKEND": "inductor"}, "ACCELERATE_DYNAMO_BACKEND=no"),
        ({}, {"ACCELERATE_USE_FSDP": "true"}, "ACCELERATE_USE_FSDP=false"),
        # TrainingArguments sets DeepSpeed up from any true value.
        ({}, {"ACCELERATE_USE_DEEPSPEED": "1"}, "ACCELERATE_USE_DEEPSPEED=false"),
    ],
)
def test_setup_guards(model_and_data, tmp_path, monkeypatch, change, env, fix):
    model, data_module = model_and_data
    # A stand-in for the DeepSpeed plugin the arguments build, which would need deepspeed.
    monkeypatch.setattr("accelerate.utils.DeepSpeedPlugin", MagicMock)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=fix):
        SoloSpecTrainer(model=model, args=training_args(tmp_path, **change), **data_module)
