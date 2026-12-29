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

import json
from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip("transformers")
pytest.importorskip("peft")
import transformers
from _test_utils.torch.speculative.solospec_trainer import (
    CAP,
    converted_model,
    solospec_config,
    solospec_data_args,
    training_args,
    write_workspace,
)
from _test_utils.torch.transformers_models import get_tiny_tokenizer
from packaging.version import Version

from modelopt.torch.speculative.config import SoloSpecConfig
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
    args = training_args(tmp_path, data_seed=7, train_sampling_strategy="sequential")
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
        # These step inside backward, before the update's units are known.
        ({"optim": "adalomo"}, {}, "set training.optim"),
        ({"optim": "galore_adamw_layerwise"}, {}, "set training.optim"),
        ({"optim": "galore_adamw_8bit_layerwise"}, {}, "set training.optim"),
        ({"optim": "galore_adafactor_layerwise"}, {}, "set training.optim"),
        ({"optim": "apollo_adamw_layerwise"}, {}, "set training.optim"),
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
