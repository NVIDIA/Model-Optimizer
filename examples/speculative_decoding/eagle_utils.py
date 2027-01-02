# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import inspect
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import FrameType
import numpy as np
import torch
import transformers
from datasets import load_dataset
from scripts.ar_validate import validate_ar
from transformers import Trainer, TrainerCallback

import modelopt
from modelopt.torch.speculative.eagle.utils import (
    EagleOfflineDataCollator,
    OfflineSupervisedDataset,
)
from modelopt.torch.speculative.plugins.master_weight_adamw import MasterWeightAdamW
from modelopt.torch.speculative.utils import get_ttt_msk_func
from modelopt.torch.utils import print_rank_0
from modelopt.torch.utils.distributed import is_master
from modelopt.torch.utils.plugins.transformers_dataset import (
    LanguageDataCollator,
    ShardedDataset,
    VisionLanguageDataCollator,
)

try:
    import wandb

    wandb.log  # Verify wandb is functional (not a stub module).
except (ImportError, AttributeError):
    wandb = None

# Re-export for backward compatibility
__all__ = ["EagleOfflineDataCollator", "OfflineSupervisedDataset"]


def make_speculative_data_module(
    tokenizer: transformers.PreTrainedTokenizer,
    data_args,
    train_len=None,
    answer_only_loss=False,
    shift_labels=True,
    final_aux_is_base_hidden=False,
    aux_hidden_states_optional=False,
    seed: int = 42,
) -> dict:
    """Create data module for speculative decoding training.

    Args:
        shift_labels: If True, labels are shifted by 1 for autoregressive training (EAGLE3).
            If False, labels are unshifted for diffusion-style training (DFlash).
        final_aux_is_base_hidden: Streaming only. True when the draft's top aux layer is the
            base's final layer, so the last captured plane is both the final aux feature and
            the base (KD-target) hidden instead of an extra dedicated plane.
        aux_hidden_states_optional: accept dumps written with ``--no-aux-hidden-states``.
            Only modes that never read the aux planes may set this.
        seed: Seed for shuffling offline files before applying ``sample_size``.
    """

    # Validated once for every mode: each branch consumes sample_size differently
    # (row select, shard slice, dataset limit) but the contract is the same.
    # getattr: data_args is duck-typed across callers and some supply only the fields
    # their own mode reads, so a hoisted check must not demand one they never set.
    sample_size = getattr(data_args, "sample_size", -1)
    if sample_size == 0 or sample_size < -1:
        raise ValueError("sample_size must be -1 (use all samples) or a positive integer")
    # Load chat template from file if provided
    chat_template = None
    if getattr(data_args, "chat_template", None):
        template_path = data_args.chat_template
        with open(template_path) as f:
            chat_template = f.read()
        print_rank_0(f"Loaded chat template from {template_path}")

    mode = getattr(data_args, "mode", "online")
    eval_dataset = None
    if mode == "streaming":
        # ``train_len`` right-truncates during tokenization and is also the collator's
        # pad target; caller must ensure ``train_len <= vllm.max_model_len``.
        # The streaming dataset tokenizes via ``tokenizer.apply_chat_template`` (no
        # chat_template arg), so a custom template (e.g. one carrying {% generation %}
        # tags for answer_only_loss) must be installed on the tokenizer here — unlike
        # the online path, which threads ``chat_template`` straight into the collator.
        if chat_template is not None:
            tokenizer.chat_template = chat_template
            print_rank_0("Installed custom chat template on tokenizer for streaming.")
        print_rank_0(f"Streaming hidden states from {data_args.streaming_server_url}")
        from modelopt.torch.speculative.plugins.hf_streaming_dataset import (
            EagleVllmStreamingConfig,
            EagleVllmStreamingDataset,
        )

        # data_path may be a single jsonl, a glob string, or a directory of shards.
        # HF load_dataset's data_files takes a file/glob/list but NOT a bare directory,
        # so expand a directory into its sorted *.jsonl files (avoids physically
        # concatenating large multi-shard corpora and shell-glob fragility).
        _dp = data_args.data_path
        if Path(_dp).is_dir():
            _data_files = sorted(str(p) for p in Path(_dp).glob("*.jsonl"))
            if not _data_files:
                raise ValueError(f"No .jsonl files found in directory {_dp}")
            print_rank_0(f"Loading {len(_data_files)} jsonl shards from directory {_dp}")
        else:
            _data_files = _dp
        ds = load_dataset("json", data_files=_data_files, split="train")
        if data_args.sample_size > 0:
            ds = ds.select(range(data_args.sample_size))
        # Map-style dataset: each rank fetches its own DistributedSampler shard.
        # Fetch concurrency comes from the DataLoader's num_workers, not a config knob;
        # shuffling/order is the sampler's job (seeded by training_args.seed).
        # ``server_urls`` accepts a comma-separated string for multi-server fan-out.
        streaming_cfg = EagleVllmStreamingConfig(
            server_urls=data_args.streaming_server_url,
            model=data_args.streaming_model_name,
            max_seq_len=train_len,
            answer_only_loss=answer_only_loss,
            final_aux_is_base_hidden=final_aux_is_base_hidden,
        )
        train_dataset = EagleVllmStreamingDataset(
            entries=ds,
            tokenizer=tokenizer,
            config=streaming_cfg,
        )
        data_collator = EagleOfflineDataCollator(train_len=train_len)

    elif mode == "online":
        train_dataset = ShardedDataset("json", data_files=data_args.data_path)

        if not data_args.vlm_processor:
            data_collator = LanguageDataCollator(
                tokenizer=tokenizer,
                train_len=train_len,
                return_labels=True,
                answer_only_loss=answer_only_loss,
                shift_labels=shift_labels,
                chat_template=chat_template,
            )
        else:
            data_collator = VisionLanguageDataCollator(
                processor=data_args.vlm_processor,
                train_len=train_len,
                local_image_path=data_args.vlm_img_dir,
                return_labels=True,
                answer_only_loss=answer_only_loss,
                shift_labels=shift_labels,
                chat_template=chat_template,
            )

    elif mode == "sparse":
        # Sparse teacher policy: the dump stores the base's top-k deployment
        # distribution per response token instead of its hidden states, so no base
        # forward (and no base lm_head) is needed at train time. Only the TVD
        # objectives can consume it -- soft_ce wants full logits.
        # Imported here, like the streaming dataset above, so the other modes do not
        # pay for a module only this branch uses.
        from modelopt.torch.speculative.external.sparse_data import (
            SparsePolicyCollator,
            SparsePolicyDataset,
            discover_shards,
        )

        print_rank_0("Loading sparse teacher-policy data for external draft training...")
        assert not data_args.vlm_processor, "Sparse data is not supported for VLM."
        # Shared with the pre-build instructions: a hand-built cache is only reused if it
        # was keyed on the same shard list, so discovery lives in one place.
        files = discover_shards(data_args.sparse_data_path)
        if not files:
            raise ValueError(f"No .jsonl.gz or .jsonl files found in {data_args.sparse_data_path}")
        eval_fraction = data_args.sparse_eval_fraction
        train_dataset = SparsePolicyDataset(
            files,
            max_length=train_len,
            limit=data_args.sample_size if data_args.sample_size > 0 else None,
            source_weights=data_args.sparse_source_weights,
            cache_dir=data_args.sparse_cache_dir,
            eval_fraction=eval_fraction,
        )
        print_rank_0(
            f"Loaded {len(train_dataset)} records from {len(files)} shard(s), "
            f"teacher top-k={train_dataset.top_k}"
        )
        if eval_fraction:
            # Unweighted and unsampled: the eval loss should describe the corpus as dumped,
            # not the mixture the training side was steered towards.
            eval_dataset = SparsePolicyDataset(
                files,
                max_length=train_len,
                cache_dir=data_args.sparse_cache_dir,
                eval_fraction=eval_fraction,
                split="eval",
            )
            print_rank_0(f"Held out {len(eval_dataset)} records for evaluation")
        if data_args.sparse_source_weights:
            print_rank_0(f"[sparse] source weights applied: {data_args.sparse_source_weights}")
        data_collator = SparsePolicyCollator(train_len=train_len)

    else:
        print_rank_0("Loading pre-processed data for offline training...")
        assert not data_args.vlm_processor, "Offline data is not supported for VLM."

        offline_data_path = Path(data_args.offline_data_path)
        # All ranks and resumed runs must assign the same file to each dataset index.
        dumped_files = sorted(str(p) for p in offline_data_path.rglob("*.pt"))
        # Avoid source-prefix bias without changing the training RNG state.
        random.Random(seed).shuffle(dumped_files)
        if not dumped_files:
            raise ValueError(f"No .pt files found in {data_args.offline_data_path}")

        if sample_size > 0:
            dumped_files = dumped_files[:sample_size]
        train_dataset = OfflineSupervisedDataset(
            dumped_files,
            answer_only_loss=answer_only_loss,
            tokenizer=tokenizer,
            aux_hidden_states_optional=aux_hidden_states_optional,
            feature_key_mapping=data_args.offline_feature_key_mapping,
        )
        data_collator = EagleOfflineDataCollator(
            train_len=train_len,
            feature_keys=tuple(train_dataset.feature_key_mapping.values()),
        )

    module = {"train_dataset": train_dataset, "data_collator": data_collator}
    if eval_dataset is not None:
        module["eval_dataset"] = eval_dataset
    return module


class _StepThroughput(TrainerCallback):
    """Time and count the training steps between two logs.

    A step is the wait for its batches plus the span from ``on_step_begin`` to ``on_step_end``,
    so evaluation, checkpointing and AR validation between steps are left out.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.data_wait = self.compute = 0.0
        self.tokens = 0
        self.steps = 0
        self._start = None

    def add_batches(self, batches, data_wait: float):
        self.data_wait += data_wait
        for batch in batches:
            mask = batch.get("attention_mask")
            # A tensor sum stays on the device until the next log, so no step waits on it.
            self.tokens += batch["input_ids"].numel() if mask is None else mask.sum()

    def on_train_begin(self, args, state, control, **kwargs):
        self.reset()

    def on_step_begin(self, args, state, control, **kwargs):
        self._start = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        self.compute += time.perf_counter() - self._start
        self.steps += 1

    def pop(self, cp_size: int) -> dict[str, float]:
        """Per-step averages since the last call, for this rank."""
        if not self.steps:
            return {}
        total = self.data_wait + self.compute
        metrics = {
            "perf/step_time": total / self.steps,
            "perf/data_wait_time": self.data_wait / self.steps,
            "perf/compute_time": self.compute / self.steps,
            # Context-parallel ranks all load the same batch and split its tokens.
            "perf/tokens_per_second_per_gpu": int(self.tokens) / cp_size / total,
        }
        self.reset()
        return metrics


class EagleTrainerWithAccLog(Trainer):
    """Wrapper around Trainer that logs training accuracy, step time and throughput."""

    def __init__(
        self,
        *args,
        lora_lr_multiplier: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.lora_lr_multiplier = lora_lr_multiplier
        # compute_loss drops num_items_in_batch, so Trainer must average the mean loss.
        self.model_accepts_loss_kwargs = False
        # First, so that on_step_end work of other callbacks is not timed.
        self._throughput = _StepThroughput()
        self.callback_handler.callbacks.insert(0, self._throughput)

    def get_batch_samples(self, *args, **kwargs):
        """Time the wait for the next step's batches, including their move to the device."""
        start = time.perf_counter()
        batches, num_items_in_batch = super().get_batch_samples(*args, **kwargs)
        self._throughput.add_batches(batches, time.perf_counter() - start)
        return batches, num_items_in_batch

    def log(self, logs, *args, **kwargs):
        """Add step time and throughput to the training logs."""
        if "loss" in logs:
            logs.update(self._throughput.pop(getattr(self.args, "cp_size", None) or 1))
        super().log(logs, *args, **kwargs)

    def get_train_dataloader(self):
        """Apply ``dataloader_in_order``, which ``Trainer`` forwards only from transformers 5.15."""
        dataloader = super().get_train_dataloader()
        # accelerate's wrapper forwards attribute reads to the torch loader, not writes.
        loader = getattr(dataloader, "base_dataloader", dataloader)
        loader.in_order = getattr(self.args, "dataloader_in_order", True)
        return dataloader

    def create_optimizer(self, model=None):
        """Override to give LoRA parameters a higher learning rate.

        ``model`` mirrors the base signature. The delayed-creation branch -- FSDP1, FSDP-XLA
        and SageMaker MP -- calls this with the prepared model rather than ``self.model``,
        and an override without the parameter is a ``TypeError`` there.
        """
        model = self.model if model is None else model
        if self.optimizer is None and getattr(model, "dflash_fp32_master_weights", False):
            # Built here rather than left to HF: the flag asks for an fp32 master copy of the
            # draft, and that lives in the optimizer. `create_optimizer` below wraps its own
            # work in `if self.optimizer is None`, so setting it here skips that entirely --
            # including the decay/no-decay grouping, which is why this reproduces it.
            # `Trainer.create_optimizer` prefers an explicitly supplied class over
            # `args.optim`, and so must this: `optimizer_cls_and_kwargs` is the supported way
            # to pass one without subclassing, and `ModelOptHFTrainer` uses it. Reading
            # `args.optim` unconditionally would discard it silently.
            if self.optimizer_cls_and_kwargs is not None:
                cls, kwargs = self.optimizer_cls_and_kwargs
            else:
                cls, kwargs = self.get_optimizer_cls_and_kwargs(self.args, model)
            if not issubclass(cls, torch.optim.AdamW):
                raise ValueError(
                    f"dflash_fp32_master_weights needs an AdamW-family optimizer to hold the "
                    f"master weights, but training.optim resolved to {cls.__name__}. Either "
                    f"set training.optim to an adamw_torch variant, or set "
                    f"dflash_fp32_master_weights=false to train the draft without an fp32 "
                    f"master -- which costs acceptance length, but is the only option if the "
                    f"optimizer is the point (adamw_8bit and adafactor both land here)."
                )
            # `optim` defaults to adamw_torch_fused, and the fused kernel writes the update
            # straight into the parameter it was handed -- which for us is the bf16 model
            # weight, not the fp32 master, so the master would never advance. foreach is the
            # multi-tensor path and is equivalent here.
            if kwargs.pop("fused", False):
                kwargs.setdefault("foreach", True)
                print_rank_0(
                    "dflash_fp32_master_weights: using the foreach AdamW path instead of "
                    "the fused one, which cannot hold master weights."
                )
            decay = self.get_decay_parameter_names(model)
            named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            self.optimizer = MasterWeightAdamW(
                [
                    {
                        "params": [p for n, p in named if n in decay],
                        "weight_decay": self.args.weight_decay,
                    },
                    {"params": [p for n, p in named if n not in decay], "weight_decay": 0.0},
                ],
                **{k: v for k, v in kwargs.items() if k != "weight_decay"},
            )
        # Forwarded only when it was given: the parameter is not in every supported
        # transformers version, and the caller that passes one is that same version.
        if model is self.model:
            super().create_optimizer()
        else:
            super().create_optimizer(model)
        if self.lora_lr_multiplier != 1.0:
            lora_ids = {
                id(p) for n, p in model.named_parameters() if "lora_" in n and p.requires_grad
            }
            if lora_ids:
                new_groups = []
                for group in self.optimizer.param_groups:
                    lora = [p for p in group["params"] if id(p) in lora_ids]
                    others = [p for p in group["params"] if id(p) not in lora_ids]
                    if lora and others:
                        new_groups.append({**group, "params": others})
                        new_groups.append(
                            {**group, "params": lora, "lr": group["lr"] * self.lora_lr_multiplier}
                        )
                    elif lora:
                        new_groups.append({**group, "lr": group["lr"] * self.lora_lr_multiplier})
                    else:
                        new_groups.append(group)
                self.optimizer.param_groups = new_groups
        return self.optimizer

    def training_step(self, *args, **kwargs):
        """Average mean losses once and restore the shared accumulation count."""
        accumulation_steps = self.accelerator.gradient_accumulation_steps
        try:
            if not self.model_accepts_loss_kwargs and self.compute_loss_func is None:
                # Trainer already averages these losses before calling backward.
                self.accelerator.gradient_accumulation_steps = 1
            return super().training_step(*args, **kwargs)
        finally:
            self.accelerator.gradient_accumulation_steps = accumulation_steps

    def _prepare_context_parallel_inputs(self, model, inputs):
        """Let a DFlash draft shard its own context, without torch's ring attention.

        Ring attention covers causal self-attention only, and shards the token inputs that
        every DFlash rank needs whole.
        """
        if getattr(self.model, "context_parallel_enabled", False):
            self.model.shard_context(inputs["base_model_outputs"])
            return contextlib.nullcontext, inputs
        return super()._prepare_context_parallel_inputs(model, inputs)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Override compute_loss to save train accs and per-component losses in trainer state."""
        if not hasattr(self.state, "training_accs"):
            self.state.training_accs = []
        if not hasattr(self.state, "component_losses"):
            self.state.component_losses = {"eagle": [], "preservation": []}
        kwargs.pop("num_items_in_batch", None)
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
        # prediction_step asks for the outputs too, and its batches are not training ones:
        # recording them would fold eval accuracy into the logged train_acc.
        if not model.training:
            return (loss, outputs) if return_outputs else loss
        if hasattr(outputs, "train_acc") and any(outputs.train_acc):
            self.state.training_accs.append(outputs.train_acc)
        # Track per-component losses
        for key, attr in [
            ("eagle", "eagle_loss"),
            ("preservation", "preservation_loss"),
        ]:
            val = getattr(outputs, attr, None)
            if val is not None:
                self.state.component_losses[key].append(val.item())
        return loss


class LoRAWarmupCallback(TrainerCallback):
    """Manages LoRA warmup: freezes LoRA during warmup, unfreezes after."""

    def __init__(self, warmup_steps: int):
        self.warmup_steps = warmup_steps
        self._activated = False

    def on_step_begin(self, args, state, control, **kwargs):
        """Check if warmup is over and activate LoRA co-training."""
        if self._activated:
            return control
        if state.global_step >= self.warmup_steps:
            model = kwargs["model"]
            # Unwrap DDP/FSDP if needed
            raw_model = model.module if hasattr(model, "module") else model
            if hasattr(raw_model, "_lora_cotraining_active"):
                raw_model._lora_cotraining_active = True
                print_rank_0(
                    f"Step {state.global_step}: LoRA warmup complete, enabling co-training."
                )
            self._activated = True
        return control


class StopAtStepCallback(TrainerCallback):
    """Stop and save at ``stop_step``; ``max_steps`` still sets the learning-rate schedule."""

    def __init__(self, stop_step: int):
        self.stop_step = stop_step

    def on_train_begin(self, args, state, control, **kwargs):
        """Refuse a stop step outside (resumed step, max_steps]."""
        if not state.global_step < self.stop_step <= state.max_steps:
            raise ValueError(
                f"training.stop_step {self.stop_step} must lie after the step training starts "
                f"from ({state.global_step}) and at most at max_steps ({state.max_steps})."
            )
        return control

    def on_step_end(self, args, state, control, **kwargs):
        """End training at ``stop_step`` with a checkpoint, as at the end of the schedule."""
        if state.global_step >= self.stop_step:
            control.should_training_stop = True
            if args.save_strategy != "no":
                control.should_save = True
        return control


class DFlashFSDP2ShardedSDExportCallback(TrainerCallback):
    """Export the DFlash draft module after each checkpoint save, for FSDP2 sharded runs.

    Applicable range: this is needed only under FSDP2 ``SHARDED_STATE_DICT``, where the
    checkpoint holds distributed shards (``pytorch_model_fsdp_0/``) and no consolidated
    ``model.safetensors`` — so the post-training ``export_hf_checkpoint.py`` pass can't read
    it. It gathers just the small draft submodule and writes the deployable export.

    Gating is the caller's responsibility: ``main.py`` adds this callback only when the
    accelerator's FSDP state dict type is ``SHARDED_STATE_DICT`` (full-state-dict runs —
    DDP, single-device, FSDP2 FULL_STATE_DICT — use the launcher's post-run export instead).
    """

    def on_save(self, args, state, control, **kwargs):
        """Export DFlash draft module weights + config after checkpoint save."""
        import json
        import os

        from safetensors.torch import save_file

        model = kwargs["model"]
        if not hasattr(model, "dflash_module"):
            return control

        step = state.global_step
        export_dir = os.path.join(args.output_dir, f"exported-checkpoint-{step}")

        # All ranks participate in the state_dict gather (FSDP2 collective op). Only the
        # dflash_module submodule is gathered (~328 MB for MiniMax-M2.7), not the 229B base.
        try:
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                get_model_state_dict,
            )

            options = StateDictOptions(full_state_dict=True, cpu_offload=True)
            try:
                raw_sd = get_model_state_dict(
                    model, submodules={model.dflash_module}, options=options
                )
            except TypeError:
                # Older PyTorch without the submodules= parameter: this gathers the FULL
                # model (the entire base, e.g. ~229B for MiniMax-M2.7), defeating the
                # submodule-only design and risking OOM. Warn loudly — upgrade PyTorch.
                print_rank_0(
                    "WARNING: DFlash export: get_model_state_dict lacks submodules= on this "
                    "PyTorch — gathering the FULL base model (slow / may OOM). Upgrade PyTorch "
                    "for the submodule-only gather."
                )
                raw_sd = get_model_state_dict(model, options=options)
        except ImportError:
            # Non-distributed / single-GPU fallback
            raw_sd = model.state_dict()

        # Reuse the exporter's extraction (strips the dflash_module prefix, drops rotary
        # buffers) for the common full-model key layout. Some PyTorch versions return the
        # submodule gather with keys already stripped of the prefix — handle that directly.
        exporter = model.get_exporter()
        drafter_sd = exporter._extract_state_dict(raw_sd)
        if not drafter_sd:
            # Fallback for the already-stripped-key layout: a denylist heuristic rather than
            # the prefix-based extractor. Warn, since a key-naming change upstream could let
            # a malformed draft ship and only fail at vLLM load time.
            print_rank_0(
                "WARNING: DFlash export: prefix-based extraction found no dflash_module keys; "
                "falling back to a denylist heuristic on already-stripped keys. Verify the "
                "exported draft loads in vLLM."
            )
            drafter_sd = {
                k: v
                for k, v in raw_sd.items()
                if "rotary_emb" not in k
                and not any(p in k for p in ("model.", "lm_head.", "embed_tokens."))
            }
        del raw_sd
        # Coerce to CPU for save_file (the distributed gather uses cpu_offload, but the
        # single-GPU fallback may return CUDA tensors).
        drafter_sd = {k: (v.cpu() if v.device.type != "cpu" else v) for k, v in drafter_sd.items()}

        if not drafter_sd:
            print_rank_0(f"Warning: No dflash_module weights found at step {step}, skipping export")
            return control

        # Only rank 0 writes files
        if is_master():
            try:
                os.makedirs(export_dir, exist_ok=True)
                save_file(drafter_sd, os.path.join(export_dir, "model.safetensors"))

                config = exporter._export_config()
                with open(os.path.join(export_dir, "config.json"), "w") as f:
                    json.dump(config, f, indent=2)

                total_mb = sum(v.nbytes for v in drafter_sd.values()) / 1024 / 1024
                print_rank_0(
                    f"Exported DFlash draft ({len(drafter_sd)} tensors, {total_mb:.0f}MB) "
                    f"to {export_dir}"
                )
            except Exception as e:
                print_rank_0(f"Warning: DFlash export failed at step {step}: {e}")

        return control


class EagleTrainingPlot(TrainerCallback):
    """Callback that plot training acc and AR during training."""

    def __init__(self, ar_validate_steps: int = 1000, estimate_ar: bool = False):
        self.ar_validate_steps = ar_validate_steps
        if wandb is not None and wandb.run is not None and is_master():
            wandb.init()
        self.estimate_ar = estimate_ar

    def on_log(self, args, state, control, **kwargs):
        """Log training acc and estimate AR during log step."""
        if not hasattr(state, "training_accs") or len(state.training_accs) == 0:
            return control
        average_acc = np.mean(state.training_accs, axis=0)
        # Always print accuracy to console
        try:
            acc_str = ", ".join(f"{a:.4f}" for a in np.array(average_acc).flatten())
            print_rank_0(f"Step {state.global_step} Training Acc: [{acc_str}]")
        except Exception:
            print_rank_0(f"Step {state.global_step} Training Acc: {average_acc}")
        # Log accuracy to HF Trainer's logs dict (picked up by TensorBoard)
        logs = kwargs.get("logs")
        if logs is None:
            logs = {}
        acc_logs = {
            f"train_acc/parallel_{i}_step_{j}": float(step_acc)
            for i, draft_acc in enumerate(average_acc)
            for j, step_acc in enumerate(draft_acc)
        }
        logs.update(acc_logs)
        # Trainer.log() appends a *copy* of logs to state.log_history before invoking
        # callbacks, so mutating logs alone never reaches trainer_state.json -- which is
        # the only file check_regression.py reads. Without this, MIN_FINAL_ACC is
        # configured, printed to the console every log step, and silently never checked.
        if state.log_history:
            state.log_history[-1].update(acc_logs)
        if self.estimate_ar:
            # Calculate mean training AR since last log
            # NOTE: This is only an estimate of the real AR.
            est_ar = 1
            acc_cumprod = 1
            for step_acc in average_acc[0]:
                acc_cumprod *= step_acc
                est_ar += acc_cumprod
            # Parallel draft tokens only used after all eagle tokens
            for draft_acc in average_acc[1:]:
                acc_cumprod *= draft_acc[-1]
                est_ar += acc_cumprod
            print_rank_0(f"Step {state.global_step} Estimated Training AR: {est_ar:.4f}")
            logs["estimated_training_ar"] = est_ar

        # log to wandb
        if wandb is not None and wandb.run is not None and is_master():
            if logs:
                wandb.log({k: v for k, v in logs.items() if v is not None}, step=state.global_step)

            # Log per-component losses
            if hasattr(state, "component_losses"):
                for key, vals in state.component_losses.items():
                    if vals:
                        wandb.log({f"{key}_loss": np.mean(vals)}, step=state.global_step)

        # reset training_accs and component_losses
        state.training_accs = []
        if hasattr(state, "component_losses"):
            state.component_losses = {"eagle": [], "preservation": []}
        return control

    def on_step_end(self, args, state, control, **kwargs):
        """Run AR validation periodically, if available."""
        if self.ar_validate_steps <= 0:
            return control
        if state.global_step % self.ar_validate_steps == 0 and state.global_step > 0:
            print_rank_0("Running AR validation...")
            torch.cuda.empty_cache()
            try:
                ars = validate_ar(
                    model=kwargs["model"],
                    tokenizer=kwargs["processing_class"],
                    ds=load_dataset("HuggingFaceH4/mt_bench_prompts")["train"],
                    device=kwargs["model"].device,
                )
                print_rank_0(f"Step {state.global_step} AR: {sum(ars) / len(ars):.4f}")
                if wandb is not None and wandb.run is not None and is_master():
                    wandb.log({"validate_ar": sum(ars) / len(ars)}, step=state.global_step)
            except Exception:
                print_rank_0("AR validation not available.")
        return control


def get_patched_templated_ring_attn(orig_templated_attn: Callable):
    """
    Return patched version of
    torch.distributed.tensor.experimental._context_parallel._attention._templated_ring_attention
    to support TTT.
    """

    def _get_sharded_ttt_msk(i, rank, size, q_len, ttt_step, dtype):
        """Get chunk-interleaved TTT mask for current rank.
        e.g.:
        2 ranks, ttt_step=1;
        full_ttt_mask = [[0, 0, 0, 0,  x, 0, 0, 0],
                         [x, 0, 0, 0,  0, x, 0, 0],
                         [x, x, 0, 0,  0, 0, x, 0],
                         [x, x, x, 0,  0, 0, 0, x],

        rank 0, step0: [[0, 0,  x, 0],
                        [x, 0,  0, x]]

        rank 1, step0: [[0, 0,  x, 0],
                        [x, 0,  0, x]]

        rank 0, step1: [[0, 0,  0, 0],
                        [0, 0,  0, 0]]

        rank 1, step1: [[x, x,  0, 0],
                        [x, x,  0, 0]]

        """
        device = torch.cuda.current_device()
        q_indices = torch.arange(q_len * rank, q_len * (rank + 1), device=device)
        kv_indices = (
            torch.arange(q_len * size * (ttt_step + 1), device=device)
            .view(ttt_step + 1, size, q_len)[:, (rank - i) % size, :]
            .reshape(-1)
        )
        msk_func = get_ttt_msk_func(q_len * size, ttt_step)
        attn_mask = msk_func(
            None,
            None,
            q_indices.view(1, 1, -1, 1),
            kv_indices.view(1, 1, 1, -1),
        )
        attn_bias = torch.where(
            attn_mask,
            torch.zeros((), dtype=dtype, device=attn_mask.device),
            torch.full((), torch.finfo(dtype).min, dtype=dtype, device=attn_mask.device),
        )

        return attn_bias

    def patched_templated_attn(*args, **kwargs):
        """Patched version of _templated_ring_attention."""
        # Get original attention op
        # Sensitive to impl of _templated_ring_attention
        original_op = args[2]

        # This patch is only enabled for eagle model by context manager, not base model.
        patch_enbabled = modelopt.torch.speculative.plugins.hf_eagle.ENABLE_CP_TTT_PATCH

        if patch_enbabled and original_op != torch.ops.aten._scaled_dot_product_cudnn_attention:
            raise ValueError(f"CP TTT only supports cudnn attention now. Got: {original_op}")

        # Unset is_causal to use custom attn mask
        if patch_enbabled:
            kwargs["is_causal"] = False

        def patched_op(*args, **kwargs):
            # Inspect the parent frame to get current shard info
            # This is sensitive to torch _templated_ring_attention impl
            try:
                frame: FrameType = inspect.currentframe()
                f_back: FrameType = frame.f_back
                rank = f_back.f_locals["rank"]
                size = f_back.f_locals["size"]
                query = f_back.f_locals["query"]
                key = f_back.f_locals["key"]
                i = f_back.f_locals["i"]
                ttt_step = (key.shape[2] // query.shape[2]) - 1
            except Exception as e:
                raise RuntimeError(
                    f"Failed to capture loop variables in patched _templated_ring_attention: {e}"
                ) from e
            # Set attn mask to permuted TTT mask. Newer torch omits the attn_bias kwarg on the
            # forward call, so key off grad_out instead to tell forward from backward.
            if patch_enbabled and "grad_out" not in kwargs:
                kwargs["attn_bias"] = _get_sharded_ttt_msk(
                    i, rank, size, query.shape[2], ttt_step, query.dtype
                )
            # Perform shard attention
            return original_op(*args, **kwargs)

        return orig_templated_attn(args[0], args[1], patched_op, *args[3:], **kwargs)

    return patched_templated_attn


def patch_ring_attention_for_ttt():
    """Patch torch ring attention to support context parallelism for TTT."""
    # Torch Ring Attention only supports no mask or causal mask. We apply the following patches to enable TTT mask.

    from torch.distributed.tensor.experimental._context_parallel import _attention

    # 1. Disable load balance, which is designed for causal mask.
    # This affect how buffers are sharded. So need to be done permanently before accelerate/hf trainer init.
    _attention._cp_options.enable_load_balance = False

    # 2. Patch templated ring attention for TTT mask.
    original_templated_ring_attention = _attention._templated_ring_attention
    original_templated_ring_attention_backward = _attention._templated_ring_attention_backward
    _attention._templated_ring_attention = get_patched_templated_ring_attn(
        original_templated_ring_attention
    )
    _attention._templated_ring_attention_backward = get_patched_templated_ring_attn(
        original_templated_ring_attention_backward
    )

    # 3. Patch merger to skip the blank shard to avoid difference in output.
    original_sdpa_merger_step = _attention._SDPAMerger.step

    def patched_sdpa_merger_step(self, out: torch.Tensor, lse: torch.Tensor, partial: bool):
        if lse.sum() <= 0:
            return
        return original_sdpa_merger_step(self, out, lse, partial)

    _attention._SDPAMerger.step = patched_sdpa_merger_step
