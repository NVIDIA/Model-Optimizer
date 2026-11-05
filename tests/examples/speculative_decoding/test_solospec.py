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

"""SoloSpec training through launch_train.sh and main.py, on a tiny NemotronH and Qwen3.5 on CPU.

They need requirements-solospec.txt: the example CI job installs only requirements.txt, whose
transformers is too old, so they skip there.
"""

import json
import os
from types import SimpleNamespace

import pytest
import torch
import transformers
from _test_utils.examples.run_command import run_example_command
from _test_utils.torch.speculative.solospec import get_tiny_solospec_qwen3_5
from _test_utils.torch.transformers_models import create_tiny_nemotron_h_dir, get_tiny_tokenizer
from packaging.version import Version
from peft import AutoPeftModelForCausalLM, get_peft_model_state_dict
from safetensors.torch import load_file

from modelopt.torch.speculative.plugins.solospec_draft import MIN_TRANSFORMERS_VERSION

pytestmark = pytest.mark.skipif(
    Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION),
    reason=f"SoloSpec needs transformers>={MIN_TRANSFORMERS_VERSION}",
)

RECIPE = "models/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/speculative_decoding/solospec"
QWEN3_5_RECIPE = "models/Qwen/Qwen3.8-27B/speculative_decoding/solospec"


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """A tiny FP32 NemotronH with the tiny tokenizer, and a corpus of one long chat."""
    root = tmp_path_factory.mktemp("solospec")
    model = create_tiny_nemotron_h_dir(
        root, with_tokenizer=True, dtype=torch.float32, max_position_embeddings=256
    )
    # A token per character, without "3", the MASK id 18.
    chat = [
        {"role": "user", "content": "Repeat ab."},
        {"role": "assistant", "content": "ab " * 700},
    ]
    corpus = root / "chats.jsonl"
    corpus.write_text(json.dumps({"messages": chat}) + "\n")
    return SimpleNamespace(root=root, model=model, corpus=corpus)


def _launch(workspace, output_dir, *overrides, dry_run=False, recipe=RECIPE):
    """Run launch_train.sh on the tiny model and return its output; ``overrides`` win."""
    env = {
        **os.environ,
        "MIXED_PRECISION": "no",
        # One process on the CPU on any host, with a fixed thread count.
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "4",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_CACHE": str(workspace.root / "datasets_cache"),
    }
    command = [
        "./launch_train.sh",
        "--config",
        recipe,
        *(["--dry_run"] if dry_run else []),
        f"model.model_name_or_path={workspace.model}",
        f"data.data_path={workspace.corpus}",
        "data.max_completion_tokens=32",
        f"training.output_dir={output_dir}",
        "training.use_cpu=true",
        "training.tf32=false",
        "solospec.solospec_lora_rank=4",
        "solospec.solospec_lora_alpha=8",
        "solospec.solospec_passes=1",
        "solospec.solospec_windows_per_seq=1",
        *overrides,
    ]
    return run_example_command(command, "speculative_decoding", env=env)


def _rows(output):
    """The training rows the run printed."""
    return [json.loads(line) for line in output.splitlines() if line.startswith('{"step"')]


def test_stop_step_then_resume(workspace, tmp_path):
    """stop_step ends a job with a checkpoint, and the next job in the directory resumes from it."""
    schedule = ["training.max_steps=2", "training.save_steps=1"]
    stopped = _launch(workspace, tmp_path, *schedule, "training.stop_step=1")
    assert [row["step"] for row in _rows(stopped)] == [1]

    resumed = _launch(workspace, tmp_path, *schedule)
    # Only update 2 trains, from checkpoint-1.
    assert [row["step"] for row in _rows(resumed)] == [2]


def test_a_qwen3_5_checkpoint_trains_as_its_text_only_lm(workspace, tmp_path):
    """A vision-language Qwen3.5 checkpoint trains as its text-only causal LM: stock PEFT loads the
    adapter key for key onto the base it names, and training.seed draws it."""
    checkpoint = tmp_path / "qwen3_5"
    get_tiny_solospec_qwen3_5().save_pretrained(checkpoint)
    get_tiny_tokenizer().save_pretrained(checkpoint)
    for seed in (1, 2):
        _launch(
            workspace,
            tmp_path / f"seed{seed}",
            f"model.model_name_or_path={checkpoint}",
            # The recipe's MASK id is outside the tiny vocabulary.
            "solospec.solospec_mask_token_id=18",
            f"training.seed={seed}",
            dry_run=True,
            recipe=QWEN3_5_RECIPE,
        )
    run = tmp_path / "seed1"
    config = json.loads((run / "adapter_config.json").read_text())
    assert (config["r"], config["lora_alpha"]) == (4, 8)
    adapter = load_file(run / "adapter_model.safetensors")
    # training.seed, not main.py's import-time seed, draws the initial adapter.
    other = load_file(tmp_path / "seed2" / "adapter_model.safetensors")
    assert not any(torch.equal(adapter[k], other[k]) for k in adapter if ".lora_A." in k)
    loaded = get_peft_model_state_dict(AutoPeftModelForCausalLM.from_pretrained(run))
    assert loaded.keys() == adapter.keys()
    assert all(torch.equal(loaded[key], adapter[key]) for key in adapter)
