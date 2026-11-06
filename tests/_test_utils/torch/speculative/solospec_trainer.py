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

"""SoloSpecTrainer runs on a tiny NemotronH, shared by the unit and GPU trainer tests."""

import json

import numpy as np
import torch
from _test_utils.torch.transformers_models import get_tiny_nemotron_h
from transformers import AutoModelForCausalLM, TrainerCallback, TrainingArguments

import modelopt.torch.speculative as mtsp
from modelopt.torch.speculative.config import SoloSpecConfig
from modelopt.torch.speculative.plugins.hf_solospec_trainer import (
    SoloSpecTrainer,
    make_solospec_data_module,
)
from modelopt.torch.speculative.plugins.hf_training_args import SoloSpecDataArguments

SEED, CAP = 20260827, 96
# Two sequences per update on one process, one per accumulation step.
TRAINING = {
    "max_steps": 4,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 2,
    "learning_rate": 1e-3,
    "lr_scheduler_type": "constant",
    "optim": "adamw_torch",
    "weight_decay": 0.01,
    # Below every step's gradient norm, so clipping runs.
    "max_grad_norm": 0.05,
    "seed": SEED,
    "logging_steps": 1,
    "save_strategy": "steps",
    "save_steps": 2,
    "remove_unused_columns": False,
    "report_to": "none",
    "disable_tqdm": True,
    "use_cpu": True,
}
# Runs compared across process counts use one CPU thread count: matmuls round differently with
# another count, and a near-tie in the carry's top-k turns that into another loss. One thread: in
# the NGC PyTorch image, MKL's threaded exp crashes when torch's own CPU threads call it.
THREADS = 1


def write_workspace(root):
    """A tiny FP32 NemotronH and 128 pre-tokenized records, some longer than CAP."""
    get_tiny_nemotron_h(
        dtype=torch.float32,
        num_hidden_layers=6,
        hybrid_override_pattern="ME*E*M",
        max_position_embeddings=256,
    ).save_pretrained(root / "model")
    rng = np.random.default_rng(0)
    records = [
        {
            # Token ids above the MASK id 18.
            "prompt_ids": rng.integers(19, 32, int(rng.integers(5, 20))).tolist(),
            "completion_ids": rng.integers(19, 32, int(rng.integers(40, 200))).tolist(),
        }
        for _ in range(128)
    ]
    (root / "corpus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return root


def solospec_config(**solospec):
    defaults = {"solospec_lora_rank": 4, "solospec_lora_alpha": 8, "solospec_mask_token_id": 18}
    return SoloSpecConfig(**{**defaults, **solospec})


def converted_model(workspace, config):
    model = AutoModelForCausalLM.from_pretrained(
        workspace / "model", dtype=torch.float32, attn_implementation="sdpa"
    )
    # Seeded right before the convert, as in main.py, so every run starts from the same LoRA.
    torch.manual_seed(SEED)
    mtsp.convert(model, [("solospec", config.model_dump())])
    return model


def solospec_data_args(workspace, **changes):
    return SoloSpecDataArguments(
        **{"data_path": str(workspace / "corpus.jsonl"), "max_completion_tokens": CAP, **changes}
    )


def training_args(output_dir, **changes):
    return TrainingArguments(output_dir=str(output_dir), **{**TRAINING, **changes})


def solospec_trainer(workspace, output_dir, solospec=None, data=None, **training):
    args = training_args(output_dir, **training)
    config = solospec_config(**(solospec or {}))
    model = converted_model(workspace, config)
    data_args = solospec_data_args(workspace, **(data or {}))
    return SoloSpecTrainer(
        model=model, args=args, **make_solospec_data_module(data_args, config, args)
    )


def without_timings(row):
    return {k: v for k, v in row.items() if not k.startswith(("sec", "mem_gib"))}


class StopAfterUpdate(TrainerCallback):
    """Stops training after update ``step``; max_steps, and so the schedule and the draws, stay."""

    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            control.should_training_stop = True
