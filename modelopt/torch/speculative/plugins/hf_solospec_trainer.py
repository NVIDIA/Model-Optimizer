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

"""HF Trainer for SoloSpec: its sampler, update, adapter-only checkpoints and logged rows.

An update sums the objective over its sequences, a micro-batch per process and accumulation step,
and divides the gradient once by the global number of (window, pass) units, which is only known
after the update's last forward.
"""

import gc
import json
import os
import time
from pathlib import Path

import pyarrow.compute as pc
import torch
from transformers import Trainer, TrainerCallback, TrainingArguments
from transformers.trainer import (
    DEFAULT_PROGRESS_CALLBACK,
    OPTIMIZER_NAME,
    SCHEDULER_NAME,
    TRAINING_ARGS_NAME,
)
from transformers.trainer_callback import PrinterCallback

import modelopt.torch.opt as mto

from ...utils import print_rank_0
from ...utils.plugins.transformers_dataset import LengthWeightedRandomSampler
from ..config import SoloSpecConfig
from ..solospec.data import SoloSpecDataset, collate_solospec, load_solospec_records
from .hf_solospec import LOSS_SUM, UNITS, metric_names, metrics_row
from .hf_training_args import SoloSpecDataArguments

__all__ = ["SoloSpecTrainer", "make_solospec_data_module"]

# Saved with every checkpoint: what a run resuming from it must share.
RUN_IDENTITY_NAME = "solospec_run.json"
# The update rule: on resume, HF takes the optimizer settings and base learning rate from the
# checkpoint, not the recipe, and rebuilds the schedule around them from the recipe.
_UPDATE_ARGS = (
    "learning_rate",
    "weight_decay",
    "adam_beta1",
    "adam_beta2",
    "adam_epsilon",
    "optim",
    "optim_args",
    "lr_scheduler_type",
    "lr_scheduler_kwargs",
    "warmup_steps",
    "max_steps",
    "max_grad_norm",
)
_MASK_SCAN_RECORDS = 4096


def make_solospec_data_module(
    data_args: SoloSpecDataArguments,
    config: SoloSpecConfig,
    args: TrainingArguments,
    tokenizer=None,
) -> dict:
    """The training dataset and its collator.

    ``config`` is the solospec mode config the model was converted with; ``tokenizer`` turns chat
    records into token ids, with the template file ``data.chat_template`` if set. The collator
    right-pads the sequences of a micro-batch, which one forward trains on.
    """
    if not data_args.data_path:
        raise ValueError(
            "SoloSpec needs data.data_path: a JSONL corpus of the verifier's own completions."
        )
    if args.max_steps <= 0:
        raise ValueError("SoloSpec needs training.max_steps: one epoch of draws spans the run.")
    chat_template = None
    if data_args.chat_template:
        chat_template = Path(data_args.chat_template).read_text()
    # The others then read the datasets cache that the main process built.
    with args.main_process_first(local=False, desc="SoloSpec corpus"):
        records = load_solospec_records(
            data_args.data_path, tokenizer, chat_template, data_args.sample_size
        )
    _refuse_mask_targets(
        records, config.solospec_mask_token_id, data_args.max_completion_tokens, data_args.data_path
    )
    dataset = SoloSpecDataset(
        records,
        windows=config.solospec_windows_per_seq,
        min_remaining=config.solospec_min_remaining,
        reach=config.solospec_passes * config.solospec_block_len,
        seed=args.seed if args.data_seed is None else args.data_seed,
        max_completion_tokens=data_args.max_completion_tokens,
    )
    unused = int((dataset.anchor_positions == 0).sum())
    if unused == len(dataset):
        raise ValueError(f"No record in {data_args.data_path} has a completion to train on.")
    print_rank_0(f"SoloSpec corpus: {len(dataset)} records, {unused} without an anchor position.")
    return {"train_dataset": dataset, "data_collator": collate_solospec}


def run_identity(dataset: SoloSpecDataset, modes: dict[str, dict], args: TrainingArguments) -> dict:
    """What a run resuming a checkpoint must share with the run that saved it, as JSON values.

    That is the corpus and its draws, the ModelOpt mode configs (``{mode name: config}``) and the
    update rule: the sequences per update (and per forward, if the solospec mode pools windows),
    the optimizer, the learning-rate schedule and the gradient clipping.
    """
    training = {name: getattr(args, name) for name in _UPDATE_ARGS}
    training["sequences_per_update"] = _sequences_per_update(args)
    # A pooled mean spans the windows of one forward, whose sequences the micro-batch sets.
    if modes.get("solospec", {}).get("solospec_pool_windows"):
        training["per_device_train_batch_size"] = args.per_device_train_batch_size
    identity = {"data": dataset.identity(), "modes": modes, "training": training}
    return json.loads(json.dumps(identity))


class SoloSpecTrainer(Trainer):
    """Trainer whose update is the gradient summed over its sequences, divided by their units.

    ``P`` processes with ``G`` accumulation steps and micro-batches of ``B`` train ``P * G * B``
    sequences per update, drawn in proportion to their anchor positions. Checkpoints hold the
    adapter, not the base model, and ``solospec_run.json``, which a resumed run must match.
    """

    def __init__(self, model, args: TrainingArguments, *, train_dataset: SoloSpecDataset, **kwargs):
        """Refuse a setup that would change the numerics or the sampling, then build the Trainer."""
        self.check_args(args)
        # DDP would broadcast the buffers before each update's first forward, though none changes in
        # training and the draft-weight copies among them are as large as the weights.
        if args.ddp_broadcast_buffers is None:
            args.ddp_broadcast_buffers = False
        super().__init__(model=model, args=args, train_dataset=train_dataset, **kwargs)
        # training_step normalizes; this keeps HF on its plain division by G.
        self.model_accepts_loss_kwargs = False
        solospec = self.accelerator.unwrap_model(self.model)
        self._passes = solospec.solospec_passes
        # Metric sums of this process's update and of all since the last log.
        self._step_sums = torch.zeros(
            len(metric_names(self._passes)), dtype=torch.float64, device=self.args.device
        )
        self._log_sums = torch.zeros_like(self._step_sums)
        self._log_steps = 0
        self._log_start: float | None = None  # set by the first micro-batch since the last log
        # HF's printer or progress bar would print every log again, rounded.
        self.remove_callback(PrinterCallback if args.disable_tqdm else DEFAULT_PROGRESS_CALLBACK)
        self.add_callback(_SoloSpecRowPrinter)
        self._gc_freezer = _FreezeGarbageCollector()
        self.add_callback(self._gc_freezer)
        if solospec.solospec_cuda_graphs and self.args.device.type == "cuda":
            solospec.use_cuda_graphs(train_dataset.max_length)

    @staticmethod
    def check_args(args: TrainingArguments) -> None:
        """Refuse training arguments that would change the numerics or the sampling.

        Building the Trainer checks them too; a launcher can check them before it loads the model.
        """
        _check_setup(args)

    def train(self, *args, **kwargs):
        """HF's training, after which the garbage collector is unfrozen, also if it raised."""
        try:
            return super().train(*args, **kwargs)
        finally:
            self._gc_freezer.unfreeze()

    def _get_train_sampler(self, train_dataset=None):
        """Records in proportion to their anchor positions, each draw with the id of its anchors.

        One epoch spans the run, so every update has its own draws on any process layout, and the
        draws never depend on set_epoch, which accelerate does not pass on in a resumed epoch.
        """
        dataset = self.train_dataset if train_dataset is None else train_dataset
        return LengthWeightedRandomSampler(
            dataset.anchor_positions,
            num_samples=self.args.max_steps * _sequences_per_update(self.args),
            seed=dataset.seed,
            with_draw_ids=True,
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """The batch's unnormalized loss; its metrics add up over the update."""
        outputs = model(**inputs)
        self._step_sums = self._step_sums + outputs.metrics
        return (outputs.loss, outputs) if return_outputs else outputs.loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        """HF's step; on the update's last micro-batch, rescale the summed gradient by the units."""
        if self._log_start is None:
            self._log_start = time.perf_counter()
        super().training_step(model, inputs, num_items_in_batch)
        if not self.accelerator.sync_gradients:
            return torch.zeros((), device=self.args.device)
        local, self._step_sums = self._step_sums, torch.zeros_like(self._step_sums)
        sums = self.accelerator.reduce(local, reduction="sum")
        units = max(sums[UNITS].item(), 1.0)
        num_processes = self.accelerator.num_processes
        scale = float(num_processes * self.current_gradient_accumulation_steps)
        for param in model.parameters():
            if param.grad is not None:
                # Undoes HF's 1/G and DDP's 1/P (exact for powers of two), then divides by the
                # global units.
                param.grad.mul_(scale).div_(units)
        self._log_sums = self._log_sums + sums
        self._log_steps += 1
        # Averaged over processes, the global loss per unit, which HF reads for train_loss and
        # its NaN filter; log() replaces HF's logged loss with the row's.
        return (local[LOSS_SUM] * num_processes / units).float()

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """Add the SoloSpec row of the updates since the last log to a training log."""
        if "loss" in logs and self._log_start is not None:
            logs.update(metrics_row(self._log_sums, self._passes))
            logs["sec"] = round((time.perf_counter() - self._log_start) / self._log_steps, 2)
            if self.args.device.type == "cuda":
                logs["mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
            self._log_sums = torch.zeros_like(self._log_sums)
            self._log_steps, self._log_start = 0, None
        super().log(logs, start_time)

    def _save(self, output_dir: str | None = None, state_dict=None) -> None:
        """Write the adapter, the run identity and the training arguments, not the base model."""
        output_dir = Path(output_dir or self.args.output_dir)
        self.accelerator.unwrap_model(self.model).save_adapter(output_dir)
        (output_dir / RUN_IDENTITY_NAME).write_text(json.dumps(self._run_identity(), indent=1))
        torch.save(self.args, output_dir / TRAINING_ARGS_NAME)

    def _load_from_checkpoint(self, resume_from_checkpoint: str, model=None) -> None:
        """Load the checkpoint's adapter in place, once it is known to belong to this run."""
        checkpoint = Path(resume_from_checkpoint)
        required = (OPTIMIZER_NAME, SCHEDULER_NAME, RUN_IDENTITY_NAME)
        missing = [name for name in required if not (checkpoint / name).is_file()]
        if missing:
            # HF would resume without the optimizer or schedule state silently.
            raise FileNotFoundError(
                f"Cannot resume from {checkpoint}: it has no {', '.join(missing)}."
            )
        saved = json.loads((checkpoint / RUN_IDENTITY_NAME).read_text())
        current = self._run_identity()
        _default_new_fields(saved, current)
        changed = _changed_keys(saved, current)
        if changed:
            raise ValueError(
                f"{checkpoint} was trained with another {', '.join(changed)}. Resume with the recipe "
                "it was trained with, or train into a new output_dir."
            )
        model = self.model if model is None else model
        self.accelerator.unwrap_model(model).load_adapter_weights(checkpoint)

    def _run_identity(self) -> dict:
        """This run's :func:`run_identity`."""
        state = mto.modelopt_state(self.accelerator.unwrap_model(self.model))
        modes = {
            name: {
                k: v for k, v in mode["config"].items() if k not in SoloSpecConfig.RUN_ONLY_FIELDS
            }
            for name, mode in state["modelopt_state_dict"]
        }
        return run_identity(self.train_dataset, modes, self.args)


class _FreezeGarbageCollector(TrainerCallback):
    """After the first update, move the objects alive then out of the garbage collector's reach.

    These are the model, the optimizer and any CUDA graphs. A full collection otherwise pauses a
    process every few dozen steps, at a random step on each process, and every process waits for
    the one that pauses. :meth:`SoloSpecTrainer.train` unfreezes them however training ends.
    """

    def __init__(self):
        self.frozen = False

    def on_step_end(self, args, state, control, **kwargs):
        """Freeze once, after the first update of this run (or of this resume)."""
        if not self.frozen:
            gc.collect()
            gc.freeze()
            self.frozen = True

    def unfreeze(self):
        """Give the frozen objects back to the collector, if :meth:`on_step_end` froze them.

        This also unfreezes objects frozen before, such as those Python 3.12 starts with: later
        collections only scan them again.
        """
        if self.frozen:
            gc.unfreeze()
            self.frozen = False


class _SoloSpecRowPrinter(TrainerCallback):
    """Print every log as one full-precision JSON line on the global main process.

    A training row starts with its step, which tells it apart from the run's other logs.
    """

    def on_log(self, args, state, control, logs=None, **kwargs):
        """Print the log."""
        if state.is_world_process_zero:
            row = {"step": state.global_step, **logs} if "loss" in logs else logs
            print(json.dumps(row), flush=True)


def _sequences_per_update(args: TrainingArguments) -> int:
    return args.world_size * args.gradient_accumulation_steps * args.per_device_train_batch_size


def _refuse_mask_targets(records, mask_id: int | None, cap: int | None, data_path: str) -> None:
    # Completion tokens up to the cap, the only ones read, are targets, which the drafter cannot
    # propose if they are MASK; prompt tokens are only read.
    if mask_id is None:
        return
    column = records.with_format("arrow")["completion_ids"]
    count, rows = 0, []
    # By slices of records: cutting completions to the cap copies them, on every process.
    for start in range(0, len(column), _MASK_SCAN_RECORDS):
        completions = column.slice(start, _MASK_SCAN_RECORDS)
        if cap is not None:
            completions = pc.list_slice(completions, 0, cap)
        is_mask = pc.equal(pc.list_flatten(completions), mask_id)
        found = pc.sum(is_mask).as_py()
        if found:
            count += found
            parents = pc.unique(pc.filter(pc.list_parent_indices(completions), is_mask))
            rows += [start + row for row in parents.to_pylist()]
    if count:
        tokens = "token is" if count == 1 else "tokens are"
        raise ValueError(
            f"{count} completion {tokens} the MASK id {mask_id} in {data_path} (records "
            f"{', '.join(map(str, rows[:5]))}{', ...' if len(rows) > 5 else ''}): the drafter "
            "never proposes MASK. Drop those records, or set solospec.solospec_mask_token_id to a "
            "token no completion holds."
        )


def _check_setup(args: TrainingArguments) -> None:
    if args.mixed_precision != "no":
        raise ValueError(
            f"SoloSpec trains without autocast, which would run its FP32 math in "
            f"{args.mixed_precision}: set training.bf16 and training.fp16 false and "
            "ACCELERATE_MIXED_PRECISION=no (MIXED_PRECISION=no for launch_train.sh)."
        )
    # Without torch_compile, accelerate takes the dynamo backend from the environment.
    if args.torch_compile or os.environ.get("ACCELERATE_DYNAMO_BACKEND", "no").lower() != "no":
        raise ValueError(
            "SoloSpec trains eagerly: torch.compile changes its kernels, and accelerate then turns "
            "on TF32 matmuls through the legacy flag. Set training.torch_compile false and "
            "ACCELERATE_DYNAMO_BACKEND=no (no dynamo backend in the accelerate config)."
        )
    if args.gradient_checkpointing:
        raise ValueError(
            "SoloSpec cannot recompute decoder layers: that drops the draft cache and runs them "
            "with the LoRA off. Set training.gradient_checkpointing false."
        )
    # accelerate launch exports both from the user's accelerate config. The Accelerator reads
    # ACCELERATE_USE_FSDP; TrainingArguments turns ACCELERATE_USE_DEEPSPEED into deepspeed_plugin.
    fsdp_by_env = os.environ.get("ACCELERATE_USE_FSDP", "false").lower() == "true"
    if (
        args.fsdp
        or fsdp_by_env
        or args.deepspeed_plugin is not None
        or args.parallelism_config is not None
        or args.n_gpu > 1
    ):
        raise ValueError(
            "SoloSpec trains with DDP, one GPU per process, as its objective reads whole weights: "
            "drop FSDP, DeepSpeed and parallelism configs, set ACCELERATE_USE_FSDP=false and "
            "ACCELERATE_USE_DEEPSPEED=false (no FSDP or DeepSpeed in the accelerate config) and "
            "launch one process per GPU."
        )
    if args.train_sampling_strategy != "random":
        raise ValueError(
            "SoloSpec draws records in proportion to their anchor positions, not by "
            f"{args.train_sampling_strategy!r}: leave training.train_sampling_strategy random."
        )
    if args.ignore_data_skip:
        raise ValueError(
            "One epoch of draws spans a SoloSpec run, so a resumed run must skip the draws it "
            "trained on: set training.ignore_data_skip false."
        )
    if args.dataloader_num_workers and not getattr(args, "dataloader_in_order", True):
        raise ValueError(
            "A resumed SoloSpec run skips the draws it trained on by their sampler order, which "
            "data workers keep only with training.dataloader_in_order true: set it, or set "
            "training.dataloader_num_workers 0."
        )
    if args.auto_find_batch_size:
        raise ValueError(
            "SoloSpec draws each update's sequences for the configured micro-batch, which "
            "auto_find_batch_size would shrink after running out of memory, keeping the failed "
            "attempt's metric sums: set training.auto_find_batch_size false."
        )
    if args.accelerator_config.split_batches or args.accelerator_config.dispatch_batches:
        raise ValueError(
            "SoloSpec draws and pads each process's micro-batches on that process, which "
            "split_batches would split across processes and dispatch_batches concatenate: set "
            "training.accelerator_config.split_batches and dispatch_batches false."
        )
    if args.optim in ("lomo", "adalomo"):
        raise ValueError(
            "SoloSpec divides an update's summed gradient by its units after the last backward, "
            "but LOMO and AdaLomo update the weights inside backward: set training.optim to "
            "another optimizer, such as adamw_torch."
        )
    if args.save_only_model:
        raise ValueError(
            "A SoloSpec checkpoint resumes only with its optimizer and schedule state: set "
            "training.save_only_model false."
        )
    if args.neftune_noise_alpha:
        raise ValueError(
            "SoloSpec trains the drafter on the verifier's distributions, which NEFTune's noise on "
            "the input embeddings would make random: unset training.neftune_noise_alpha."
        )


def _default_new_fields(saved: dict, current: dict) -> None:
    # A checkpoint saved before a mode-config field existed trained as its default does.
    for name, config in saved.get("modes", {}).items():
        new = current["modes"].get(name, {}).keys() - config.keys()
        if new:
            default = mto.ModeloptStateManager.get_config_class(name, {}).model_dump()
            config.update(json.loads(json.dumps({key: default[key] for key in new})))


def _changed_keys(saved: dict, current: dict, prefix: str = "") -> list[str]:
    changed = []
    for key in sorted(saved.keys() | current.keys()):
        old, new = saved.get(key), current.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            changed += _changed_keys(old, new, f"{prefix}{key}.")
        elif old != new:
            changed.append(f"{prefix}{key}")
    return changed
