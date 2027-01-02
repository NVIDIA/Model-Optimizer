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

import runpy
import sys
from functools import partial

import pytest
import torch
from _test_utils.examples.run_command import MODELOPT_ROOT, run_example_command
from _test_utils.torch.distributed.utils import spawn_multiprocess_job

from modelopt.torch.speculative.eagle.utils import EagleOfflineDataCollator
from modelopt.torch.speculative.plugins.hf_dflash import HFDFlashModel

DFLASH_YAML = str(
    MODELOPT_ROOT / "modelopt_recipes" / "general" / "speculative_decoding" / "dflash.yaml"
)


@pytest.mark.parametrize("pad_on_device", [False, True])
def test_offline_dflash_context_parallel(tiny_llama_path, tmp_path, num_gpus, pad_on_device):
    """Train an offline DFlash draft with the context split over two GPUs."""
    if num_gpus < 2:
        pytest.skip(f"cp_size=2 requires at least 2 GPUs, but only {num_gpus} found.")

    data_dir = tmp_path / "hidden_states"
    data_dir.mkdir()
    torch.manual_seed(0)
    lengths = (33, 63) if pad_on_device else (128,) * 8
    for i, length in enumerate(lengths):
        sample = {
            "input_ids": torch.randint(1, 32, (length,)),
            "hidden_states": torch.randn(length, 512),
            "aux_hidden_states": torch.randn(length, 512),  # one draft layer
        }
        torch.save(sample, data_dir / f"sample_{i}.pt")

    args = [
        "--config",
        DFLASH_YAML,
        f"model.model_name_or_path={tiny_llama_path}",
        f"data.offline_data_path={data_dir}",
        f"training.output_dir={tmp_path / 'ckpt'}",
        "training.num_train_epochs=1",
        "training.training_seq_len=128",
        "training.answer_only_loss=false",
        "training.cp_size=2",
        "training.tf32=false",  # the recipe's tf32 needs Ampere or newer
        "dflash.dflash_mask_token_id=0",
        "dflash.dflash_architecture_config.num_hidden_layers=1",
    ]
    if pad_on_device:
        args.extend(
            ["training.pad_features_on_device=true", "training.per_device_train_batch_size=2"]
        )
        spawn_multiprocess_job(2, partial(_check_feature_transfer, args), backend="nccl")
    else:
        run_example_command(["./launch_train.sh", *args], "speculative_decoding")


def _check_feature_transfer(args, rank, size):
    pad = EagleOfflineDataCollator.pad_features
    shard = HFDFlashModel.shard_context
    observed = {}

    def widths(features):
        base, aux = features["base_model_hidden_states"], features["aux_hidden_states"]
        assert base.is_cuda and aux.is_cuda
        return base.size(1), aux.size(1)

    def pad_features(self, batch):
        observed["transferred"] = widths(batch["base_model_outputs"])
        pad(self, batch)

    def shard_context(self, features):
        observed["before_sharding"] = widths(features)
        shard(self, features)

    example = MODELOPT_ROOT / "examples" / "speculative_decoding"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(example))
        patch.setattr(sys, "argv", ["main.py", *args])
        patch.setattr(EagleOfflineDataCollator, "pad_features", pad_features)
        patch.setattr(HFDFlashModel, "shard_context", shard_context)
        runpy.run_path(str(example / "main.py"), run_name="__main__")
    assert observed == {"transferred": (63, 63), "before_sharding": (128, 128)}
