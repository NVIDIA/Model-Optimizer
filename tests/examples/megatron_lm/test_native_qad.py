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

"""Exercise a native PTQ warm start and QAD training resume on one GPU."""

import json
import math
import re
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
from _test_utils.examples.run_command import extend_cmd_parts, run_example_command
from _test_utils.torch.transformers_models import create_tiny_qwen3_dir


def _checkpoint_tensors(iteration: Path) -> dict[str, torch.Tensor]:
    reader = dcp.FileSystemReader(iteration)
    metadata = reader.read_metadata().state_dict_metadata
    tensors = {
        name: torch.empty(info.size, dtype=info.properties.dtype)
        for name, info in metadata.items()
        if not name.startswith("optimizer")
        and name.endswith((".linear_fc1.weight", "weight_quantizer._amax"))
    }
    dcp.load(tensors, storage_reader=reader)
    return tensors


def _assert_finite_kd_loss(output: str):
    losses = re.findall(r"logits distillation loss:\s*([^\s|]+)", output)
    assert losses and all(math.isfinite(float(loss)) for loss in losses)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native Megatron training requires CUDA")
@pytest.mark.timeout(480)
def test_native_online_qad_resume(tmp_path):
    """Keep student quantizers and continue updates at the saved training iteration."""
    from megatron.post_training.checkpointing import has_modelopt_state
    from megatron.training.config import CheckpointConfig
    from megatron.training.utils.checkpoint_utils import read_train_state

    hf_model = create_tiny_qwen3_dir(tmp_path / "hf", with_tokenizer=True)
    teacher = tmp_path / "teacher"
    ptq = tmp_path / "ptq"
    calibration = tmp_path / "calibration.jsonl"
    calibration.write_text(
        "\n".join(
            json.dumps({"text": "The quick brown fox jumps over the lazy dog. " * 4})
            for _ in range(4)
        ),
        encoding="utf-8",
    )
    torchrun = ["torchrun", "--standalone", "--nproc-per-node=1"]

    ptq_cmd = extend_cmd_parts(
        [*torchrun, "quantize.py"],
        hf_model_name_or_path=hf_model,
        hf_import_path=teacher,
        export_megatron_path=ptq,
        quant_cfg="fp8",
        calib_dataset_name=calibration,
        calib_num_samples=4,
        calib_batch_size=1,
        seq_length=16,
    )
    run_example_command(ptq_cmd, "megatron_lm")
    assert has_modelopt_state(str(ptq), checkpoint=CheckpointConfig())

    output = tmp_path / "qad"
    checkpoint_dir = output / "checkpoints"
    qad_cmd = extend_cmd_parts(
        [*torchrun, "distill.py", "--use_mock_data"],
        student_megatron_path=ptq,
        teacher_megatron_path=teacher,
        output_dir=output,
        seq_length=16,
        mbs=1,
        gbs=1,
        train_iters=2,
        lr=0.01,
        min_lr=0.01,
        lr_warmup_iters=0,
        save_interval=1,
        exit_interval=1,
        log_interval=1,
    )
    _assert_finite_kd_loss(run_example_command(qad_cmd, "megatron_lm"))
    state = read_train_state(str(checkpoint_dir / "latest_train_state.pt"))
    assert (state.iteration, state.consumed_train_samples) == (1, 1)
    assert has_modelopt_state(str(checkpoint_dir), checkpoint=CheckpointConfig())

    resume_cmd = [*torchrun, "distill.py", "--resume", "--output_dir", str(output)]
    _assert_finite_kd_loss(run_example_command(resume_cmd, "megatron_lm"))
    state = read_train_state(str(checkpoint_dir / "latest_train_state.pt"))
    assert (state.iteration, state.consumed_train_samples) == (2, 2)
    assert has_modelopt_state(str(checkpoint_dir), checkpoint=CheckpointConfig())

    before = _checkpoint_tensors(checkpoint_dir / "iter_0000001")
    after = _checkpoint_tensors(checkpoint_dir / "iter_0000002")
    assert before.keys() == after.keys()
    weights = [name for name in before if name.endswith(".linear_fc1.weight")]
    scales = [name for name in before if name.endswith("weight_quantizer._amax")]
    assert weights and scales
    assert all(torch.isfinite(value).all() for value in after.values())
    assert any(not torch.equal(before[name], after[name]) for name in weights)
    for name in scales:
        torch.testing.assert_close(before[name], after[name], atol=0, rtol=0)
