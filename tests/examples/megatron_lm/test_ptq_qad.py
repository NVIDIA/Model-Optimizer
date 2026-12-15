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
"""End-to-end test for Quantization Aware Distillation (QAD): quantize + distill + export."""

"""Run ModelOpt's native Megatron-LM product commands on a synthetic checkpoint."""

import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
from _test_utils.examples.run_command import extend_cmd_parts, run_example_command
from _test_utils.torch.transformers_models import create_tiny_qwen3_dir
from megatron.core.datasets.indexed_dataset import IndexedDatasetBuilder
from megatron.core.dist_checkpointing import load_common_state_dict
from torch.distributed.checkpoint import FileSystemReader

SEQ_LENGTH = 32

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Native Megatron-LM PTQ and QAD require CUDA"
)


def _run(script, **kwargs):
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=1",
        script,
    ]
    return run_example_command(extend_cmd_parts(cmd, **kwargs), example_path="megatron_lm")


def _iteration_dir(root):
    iteration = (root / "latest_checkpointed_iteration.txt").read_text().strip()
    return root / ("release" if iteration == "release" else f"iter_{int(iteration):07d}")


def _mode_names(iteration):
    state = load_common_state_dict(str(iteration / "modelopt_state"))
    return {mode for mode, _ in state["modelopt_state_dict"]}


def _tensor_metadata(iteration):
    return FileSystemReader(str(iteration)).read_metadata().state_dict_metadata


def _quantizer_scales(iteration):
    return {
        key
        for key in _tensor_metadata(iteration)
        if "_quantizer." in key and key.endswith("._amax")
    }


def _read_weights(iteration, names):
    reader = FileSystemReader(str(iteration))
    metadata = reader.read_metadata().state_dict_metadata
    weights = {
        key: torch.empty(metadata[key].size, dtype=metadata[key].properties.dtype) for key in names
    }
    dcp.load(weights, storage_reader=reader)
    return weights


def _assert_update(student, output, steps):
    before = _iteration_dir(student)
    after = _iteration_dir(output)
    assert after.name == f"iter_{steps:07d}"
    assert "auto_quantize" in _mode_names(after)
    assert _quantizer_scales(before) == _quantizer_scales(after)
    weight_names = {
        key for key in _tensor_metadata(before) if key.endswith(".mlp.linear_fc1.weight")
    }
    assert weight_names, "Expected a trainable decoder weight in the AutoQuant checkpoint"
    original, updated = (_read_weights(path, weight_names) for path in (before, after))
    assert all(torch.isfinite(weight).all() for weight in updated.values())
    assert any(not torch.equal(original[key], updated[key]) for key in weight_names), (
        "QAD saved the checkpoint without updating any tested weight"
    )


def _make_autoquant_checkpoint(tmp_path):
    hf_path = create_tiny_qwen3_dir(
        tmp_path,
        with_tokenizer=True,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
    )
    calibration = tmp_path / "calibration.jsonl"
    calibration.write_text(
        "\n".join(
            json.dumps({"text": phrase * 16})
            for phrase in ("red green blue ", "black white green ", "blue red white ", "red blue ")
        )
        + "\n"
    )
    teacher = tmp_path / "teacher"
    fixed = tmp_path / "fixed"
    student = tmp_path / "student"
    calib = {
        "calib_dataset_name": calibration,
        "calib_num_samples": 4,
        "calib_batch_size": 1,
        "seq_length": SEQ_LENGTH,
    }

    # The HF entry point saves its native import for the second run and QAD teacher.
    _run(
        "quantize.py",
        hf_model_name_or_path=hf_path,
        hf_import_path=teacher,
        export_megatron_path=fixed,
        quant_cfg="fp8",
        **calib,
    )
    teacher_iter = _iteration_dir(teacher)
    assert (teacher_iter / "run_config.yaml").is_file()
    assert not _quantizer_scales(teacher_iter)
    fixed_iter = _iteration_dir(fixed)
    assert "quantize" in _mode_names(fixed_iter)
    assert _quantizer_scales(fixed_iter)

    _run(
        "quantize.py",
        megatron_checkpoint=teacher,
        export_megatron_path=student,
        recipe="general/auto_quantize/nvfp4_fp8_at_5p4bits",
        **calib,
    )
    student_iter = _iteration_dir(student)
    assert "auto_quantize" in _mode_names(student_iter)
    assert _quantizer_scales(student_iter)
    return student, teacher


def _make_dataset(prefix):
    # QAD splits this indexed prefix 99/1. The final 10 documents use distinct tokens.
    builder = IndexedDatasetBuilder(f"{prefix}.bin")
    rng = torch.Generator().manual_seed(257)
    for document in range(1000):
        first_token = 32 if document < 990 else 48
        tokens = torch.randint(first_token, first_token + 8, (SEQ_LENGTH + 1,), generator=rng)
        builder.add_document(tokens, [tokens.numel()])
    builder.finalize(f"{prefix}.idx")


def _run_qad(student, teacher, output, dataset, steps):
    log = _run(
        "distill.py",
        student_megatron_path=student,
        teacher_megatron_path=teacher,
        output_dir=output,
        data_paths=dataset,
        seed=1234,
        seq_length=SEQ_LENGTH,
        mbs=1,
        gbs=1,
        lr=0.001,
        lr_warmup_iters=0,
        train_iters=steps,
        eval_interval=steps,
        eval_iters=2,
        save_interval=steps,
        log_interval=1,
    )
    _assert_update(student, output / "checkpoints", steps)
    return log


def _loss_at_step(log, step):
    values = {
        float(value)
        for value in re.findall(
            rf"validation loss at iteration {step}\s*\|[^\n]*?\blm loss value:\s*([^\s|]+)",
            log,
        )
    }
    assert len(values) == 1, f"Expected one held-out LM loss at iteration {step}, got {values}"
    (loss,) = values
    assert math.isfinite(loss) and loss > 0
    return loss


@pytest.mark.timeout(900)
def test_cli_ptq_autoquant_and_qad(tmp_path):
    student, teacher = _make_autoquant_checkpoint(tmp_path)
    dataset = tmp_path / "synthetic_data"
    _make_dataset(dataset)
    log = _run_qad(student, teacher, tmp_path / "qad", dataset, steps=1)
    _loss_at_step(log, step=1)

    # A downstream restore test can consume the synthetic PTQ input independently of the PTQ CLI.
    if evidence_dir := os.getenv("NATIVE_QAD_EVIDENCE_DIR"):
        fixture = Path(evidence_dir) / "autoquant-fixture"
        fixture.mkdir(parents=True, exist_ok=True)
        for path in (student, teacher):
            shutil.copytree(path, fixture / path.name)


@pytest.mark.nightly
@pytest.mark.timeout(1800)
def test_qad_held_out_lm_loss(tmp_path, record_property):
    student, teacher = _make_autoquant_checkpoint(tmp_path)
    dataset = tmp_path / "synthetic_data"
    _make_dataset(dataset)

    steps = 100
    losses = []
    for run in range(2):
        log = _run_qad(student, teacher, tmp_path / f"qad-{run}", dataset, steps)
        losses.append(_loss_at_step(log, steps))
    record_property("held_out_lm_losses", losses)

    if evidence_dir := os.getenv("NATIVE_QAD_EVIDENCE_DIR"):
        evidence = Path(evidence_dir)
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / "held-out-lm-loss.json").write_text(
            json.dumps({"steps": steps, "held_out_lm_losses": losses}, indent=2) + "\n"
        )
