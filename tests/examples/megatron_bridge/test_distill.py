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
"""Tests for distill.py and export_distilled_megatron_to_hf.py scripts."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from _test_utils.doc_tests.cli import readme_command
from _test_utils.examples.run_command import extend_cmd_parts, run_example_command
from _test_utils.torch.distributed.utils import spawn_multiprocess_job
from _test_utils.torch.puzzletron.utils import create_and_save_small_hf_model
from _test_utils.torch.transformers_models import (
    create_tiny_qwen3_5_vl_dir,
    create_tiny_qwen3_dir,
    create_tiny_qwen3_moe_dir,
    get_tiny_tokenizer,
)
from megatron.core.datasets.gpt_dataset import GPTDataset
from transformers import AutoModelForImageTextToText

import modelopt.torch.utils.plugins.mbridge as mbridge
from modelopt.torch.puzzletron.anymodel import convert_model
from modelopt.torch.utils.plugins.megatron_preprocess_data import megatron_preprocess_data

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples" / "megatron_bridge"))

import distill
from distill import HAS_DIRECT_HF_SFT, _add_document_boundaries, _document_eod_id, _hf_source
from export_distilled_megatron_to_hf import _get_checkpoint_export_paths


@pytest.mark.timeout(360)  # distill + inline HF export + export of every iteration
def test_distill_llm_hf_export(tmp_path, num_gpus, fake_hub_checkpoint):
    """Distill with an inline HF export, then re-export every saved iteration standalone.

    Distillation runs with --document_boundaries, so each EOD-separated document of a window trains
    as its own THD segment. Both exports read the student from the copy ``ensure_local_checkpoint``
    resolved (see ``fake_hub_checkpoint``). distill.py keeps the local path on its command line,
    since get_args() loads the tokenizer from it; the standalone export is passed the Hub ID.
    """
    # head_dim=8: TE's unfused attention, the only backend for head_dim 2, rejects THD input.
    teacher_hf_path = create_tiny_qwen3_dir(
        tmp_path, with_tokenizer=True, head_dim=8, max_position_embeddings=2048
    )
    student_export_arg = fake_hub_checkpoint.serve(
        teacher_hf_path, "distill.py", "export_distilled_megatron_to_hf.py", nproc=num_gpus
    )
    train_iters = 2
    distill_output_dir = tmp_path / "distill_output"
    distilled_hf_path = tmp_path / "distilled_hf"
    all_exports = tmp_path / "all_exports"
    distill_cmd_parts = readme_command(
        Path(__file__).resolve().parents[3] / "examples/megatron_bridge/README.md",
        "bridge-distill",
        "distill.py",
        overrides={
            "nproc_per_node": num_gpus,
            "tp_size": num_gpus,
            "pp_size": 1,
            "teacher_hf_path": teacher_hf_path,
            "student_hf_path": teacher_hf_path,
            "output_dir": distill_output_dir,
            # Preserve this test's THD/document-boundary coverage.
            "seq_length": 2048,
            "mbs": 1,
            "gbs": 4,
            "train_iters": train_iters,
            "lr_warmup_iters": 1,
            "eval_interval": 1,
            "eval_iters": 1,
            "log_interval": 1,
            "checkpoint_keep_last": -1,
            "hf_export_path": distilled_hf_path,
        },
    )
    distill_cmd_parts.append("--document_boundaries")
    run_example_command(distill_cmd_parts, example_path="megatron_bridge")

    checkpoint_root = distill_output_dir / "checkpoints"
    assert (checkpoint_root / f"iter_{train_iters:07d}").exists()
    assert (distilled_hf_path / "config.json").exists()
    if fake_hub_checkpoint.active:
        assert (distilled_hf_path / fake_hub_checkpoint.marker).exists()

    # export_distilled_megatron_to_hf.py converts any saved iteration, not just the final one.
    all_export_cmd_parts = readme_command(
        Path(__file__).resolve().parents[3] / "examples/megatron_bridge/README.md",
        "bridge-distill-export",
        "export_distilled_megatron_to_hf.py",
        overrides={
            "nproc_per_node": 1,
            "student_hf_path": student_export_arg,
            "megatron_path": checkpoint_root,
            "hf_export_path": all_exports,
        },
    )
    run_example_command(all_export_cmd_parts, example_path="megatron_bridge")

    for it in range(1, train_iters + 1):
        assert (all_exports / f"iter_{it:07d}/config.json").exists()
        if fake_hub_checkpoint.active:
            assert (all_exports / f"iter_{it:07d}" / fake_hub_checkpoint.marker).exists()


@pytest.mark.parametrize("append_eod", [True, False])
def test_document_eod_id(tmp_path, append_eod):
    """Document boundaries use the EOS --append_eod wrote, and fail on data without it."""
    tokenizer = get_tiny_tokenizer()
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    jsonl = tmp_path / "docs.jsonl"
    jsonl.write_text("".join(json.dumps({"text": f"document number {i}"}) + "\n" for i in range(4)))
    (prefix,) = megatron_preprocess_data(
        jsonl_paths=jsonl,
        output_dir=tmp_path / "data",
        tokenizer_name_or_path=str(tmp_path / "tokenizer"),
        append_eod=append_eod,
    )
    args = argparse.Namespace(
        student_hf_path=str(tmp_path / "tokenizer"),
        trust_remote_code=False,
        data_paths=["1.0", prefix],
    )
    if append_eod:
        assert _document_eod_id(args) == tokenizer.eos_token_id
    else:
        with pytest.raises(ValueError, match="--append_eod"):
            _document_eod_id(args)


@pytest.mark.parametrize(
    ("tokens", "cu_seqlens"),
    [
        ([1, 2, 9, 3, 4, 5, 9, 6], [0, 3, 7, 8]),  # EOD mid-window
        ([1, 2, 3, 9, 4, 5, 6, 9], [0, 4, 8]),  # EOD as the last token
        ([9, 1, 2, 3, 4, 5, 6, 7], [0, 1, 8]),  # EOD as the first token
        ([1, 2, 3, 4, 5, 6, 7, 8], [0, 8]),  # no EOD
    ],
)
def test_document_boundaries_cu_seqlens(monkeypatch, tokens, cu_seqlens):
    """Each EOD ends a THD segment; the window's end closes the last one."""
    monkeypatch.setattr(
        GPTDataset, "__getitem__", lambda self, idx: {"tokens": torch.tensor(tokens)}
    )
    _add_document_boundaries()  # monkeypatch restores the original __getitem__ on teardown
    dataset = SimpleNamespace(config=SimpleNamespace(tokenizer=SimpleNamespace(eod=9)))
    sample = GPTDataset.__getitem__(dataset, 0)
    expected = torch.tensor(cu_seqlens, dtype=torch.int32)
    assert torch.equal(sample["cu_seqlens_q"], expected)
    assert sample["max_seqlen_q"] == (expected[1:] - expected[:-1]).max()


def test_distill_uneven_pipeline_per_stage_recompute(tmp_path, num_gpus):
    """An uneven student/teacher layer split with a different recompute depth on each stage."""
    if num_gpus < 2:
        pytest.skip("needs 2 GPUs for pipeline parallelism")
    teacher_hf_path = create_tiny_qwen3_dir(tmp_path, with_tokenizer=True, num_hidden_layers=3)
    distill_output_dir = tmp_path / "distill_output"
    distill_cmd_parts = extend_cmd_parts(
        ["torchrun", f"--nproc_per_node={num_gpus}", "distill.py", "--use_mock_data"],
        student_hf_path=teacher_hf_path,
        teacher_hf_path=teacher_hf_path,
        output_dir=distill_output_dir,
        pp_size=2,
        num_layers_in_first_pipeline_stage=2,
        num_layers_in_last_pipeline_stage=1,
        recompute_granularity="full",
        recompute_method="block",
        seq_length=16,
        mbs=1,
        gbs=4,
        train_iters=2,
        lr_warmup_iters=1,
        eval_interval=2,
        eval_iters=1,
        log_interval=1,
    )
    distill_cmd_parts += ["--recompute_num_layers_per_stage", "2", "0"]
    run_example_command(distill_cmd_parts, example_path="megatron_bridge", setup_free_port=True)
    assert (distill_output_dir / "checkpoints" / "iter_0000002").exists()


def test_distill_llm_sft(tmp_path, num_gpus):
    """--sft distills from prompt-completion jsonl instead of pre-tokenized --data_paths."""
    teacher_hf_path = create_tiny_qwen3_dir(tmp_path, with_tokenizer=True)
    train_iters = 2
    gbs = 4
    dataset_root = tmp_path / "sft_data"
    dataset_root.mkdir()
    # More records than train_iters * gbs so the sampler does not run dry.
    records = [{"input": f"Q: what follows {i}?\nA:", "output": f" {i + 1}"} for i in range(64)]
    for split in ("training", "validation"):
        (dataset_root / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in records) + "\n"
        )

    distill_output_dir = tmp_path / "distill_output"
    distill_cmd_parts = extend_cmd_parts(
        ["torchrun", f"--nproc_per_node={num_gpus}", "distill.py", "--sft"],
        student_hf_path=teacher_hf_path,
        teacher_hf_path=teacher_hf_path,
        sft_dataset_root=dataset_root,
        output_dir=distill_output_dir,
        tp_size=num_gpus,
        pp_size=1,
        seq_length=64,
        mbs=1,
        gbs=gbs,
        train_iters=train_iters,
        lr_warmup_iters=1,
        eval_interval=train_iters,
        eval_iters=1,
        log_interval=1,
    )
    run_example_command(distill_cmd_parts, example_path="megatron_bridge")

    assert (distill_output_dir / f"checkpoints/iter_{train_iters:07d}").exists()


@pytest.mark.skipif(not HAS_DIRECT_HF_SFT, reason="Megatron-Bridge lacks DirectHFSFTDatasetConfig")
@pytest.mark.parametrize("packed", [False, True])
def test_distill_llm_sft_hf_chat(tmp_path, num_gpus, packed):
    """--sft_hf_dataset distills on chat jsonl rendered by the model's chat template.

    ``packed`` runs an MoE student with conversations packed per micro-batch and the aux loss off.
    """
    create_dir = create_tiny_qwen3_moe_dir if packed else create_tiny_qwen3_dir
    # The default head_dim=2 leaves only TE's unfused attention, which the 2-GPU sm_120 runner
    # rejects for packed (THD) input; head_dim=8 also qualifies the flash and cuDNN backends.
    teacher_hf_path = create_dir(
        tmp_path, with_tokenizer=True, **({"head_dim": 8} if packed else {})
    )
    train_iters = 2
    gbs = 4
    # More records than train_iters * gbs so the sampler does not run dry; every 4th is multi-turn.
    records = []
    for i in range(64):
        messages = [
            {"role": "user", "content": f"what follows {i}?"},
            {"role": "assistant", "content": f"{i + 1}"},
        ]
        if i % 4 == 0:
            messages += [
                {"role": "user", "content": "and then?"},
                {"role": "assistant", "content": f"{i + 2}"},
            ]
        records.append({"messages": messages})
    data_files = {}
    for split in ("train", "validation"):
        data_files[split] = tmp_path / f"chat_{split}.jsonl"
        data_files[split].write_text("\n".join(json.dumps(r) for r in records) + "\n")

    distill_output_dir = tmp_path / "distill_output"
    packing = {"moe_aux_loss_coeff": 0} if packed else {}
    distill_cmd_parts = extend_cmd_parts(
        ["torchrun", f"--nproc_per_node={num_gpus}", "distill.py", "--sft"]
        + (["--sft_in_batch_packing"] if packed else []),
        student_hf_path=teacher_hf_path,
        teacher_hf_path=teacher_hf_path,
        sft_hf_dataset=data_files["train"],
        sft_hf_validation=data_files["validation"],
        output_dir=distill_output_dir,
        tp_size=num_gpus,
        pp_size=1,
        seq_length=64,
        mbs=2 if packed else 1,
        **packing,
        gbs=gbs,
        train_iters=train_iters,
        lr_warmup_iters=1,
        eval_interval=train_iters,
        eval_iters=1,
        log_interval=1,
    )
    run_example_command(distill_cmd_parts, example_path="megatron_bridge")

    assert (distill_output_dir / f"checkpoints/iter_{train_iters:07d}").exists()


@pytest.mark.skipif(not HAS_DIRECT_HF_SFT, reason="Megatron-Bridge lacks DirectHFSFTDatasetConfig")
@pytest.mark.parametrize(
    ("spec", "path_or_dataset", "split", "load_kwargs"),
    [
        ("data/foo.jsonl", "json", "train", {"data_files": "data/foo.jsonl"}),
        ("data/foo.json", "json", "train", {"data_files": "data/foo.json"}),
        ("org/ds", "org/ds", "train", None),
        ("org/ds:test", "org/ds", "test", None),
        # Only the first ':' separates the split, so slice syntax survives.
        ("org/ds:train[:1000]", "org/ds", "train[:1000]", None),
    ],
)
def test_hf_source_spec(spec, path_or_dataset, split, load_kwargs):
    source = _hf_source(spec)
    assert (source.path_or_dataset, source.split, source.load_kwargs) == (
        path_or_dataset,
        split,
        load_kwargs,
    )


def test_distill_validate_only(tmp_path, num_gpus):
    teacher_hf_path = create_tiny_qwen3_dir(tmp_path, with_tokenizer=True)
    train_iters = 2
    output_dir = tmp_path / "distill_output"
    hf_export_path = tmp_path / "distilled_hf"
    distill_cmd_parts = extend_cmd_parts(
        [
            "torchrun",
            f"--nproc_per_node={num_gpus}",
            "distill.py",
            "--use_mock_data",
            "--validate_only",
        ],
        student_hf_path=teacher_hf_path,
        teacher_hf_path=teacher_hf_path,
        output_dir=output_dir,
        tp_size=num_gpus,
        pp_size=1,
        seq_length=16,
        mbs=1,
        gbs=4,
        train_iters=train_iters,
        lr_warmup_iters=1,
        eval_interval=train_iters,
        eval_iters=1,
        log_interval=1,
        hf_export_path=hf_export_path,
    )
    output = run_example_command(distill_cmd_parts, example_path="megatron_bridge")

    assert "skipping training ..." in output
    assert "iteration 0 on validation set" in output
    assert not (output_dir / f"checkpoints/iter_{train_iters:07d}").exists()
    assert not (hf_export_path / "config.json").exists()


# NOTE: Qwen3.5-VL-MoE covered by test_qad.py
@pytest.mark.timeout(420)  # sometimes times out in CI env with default 300s timeout
@pytest.mark.parametrize("pp_size", [1, 2])
def test_distill_vlm(tmp_path, num_gpus, fake_hub_checkpoint, pp_size):
    # Self-distillation of a tiny VLM: only the language model is distilled; the vision tower and the
    # vision->language projector must be left byte-for-byte untouched.
    # pp_size=2: the mRoPE text model needs position ids on the second pipeline stage too.
    if num_gpus < pp_size:
        pytest.skip(f"needs {pp_size} GPUs for pipeline parallelism")
    tp_size = num_gpus // pp_size
    vlm_hf_path, teacher_model = create_tiny_qwen3_5_vl_dir(
        tmp_path,
        with_tokenizer=True,
        return_model=True,
        num_hidden_layers=2,
        intermediate_size=128,
    )

    # The language model spans ``model.language_model.*`` plus the (possibly untied) output head
    # ``lm_head`` -- both are distilled and may change. Everything else (vision tower + projector)
    # must stay byte-for-byte identical.
    def _is_language_model(name: str) -> bool:
        return name.startswith(("model.language_model.", "lm_head"))

    teacher_non_lm = {
        name: param.detach().clone()
        for name, param in teacher_model.named_parameters()
        if not _is_language_model(name)
    }
    assert teacher_non_lm, (
        "Expected non-language-model params (vision tower / projector) in the VLM."
    )

    train_iters = 2
    distill_output_dir = tmp_path / "distill_output"
    distilled_hf_path = tmp_path / "distilled_hf"
    distill_cmd_parts = extend_cmd_parts(
        ["torchrun", f"--nproc_per_node={num_gpus}", "distill.py", "--use_mock_data"],
        student_hf_path=vlm_hf_path,
        teacher_hf_path=vlm_hf_path,
        output_dir=distill_output_dir,
        tp_size=tp_size,
        pp_size=pp_size,
        seq_length=16,
        mbs=1,
        gbs=4,
        train_iters=train_iters,
        lr_warmup_iters=1,
        eval_interval=train_iters,
        eval_iters=1,
        log_interval=1,
    )
    run_example_command(distill_cmd_parts, example_path="megatron_bridge")

    megatron_ckpt = distill_output_dir / f"checkpoints/iter_{train_iters:07d}"
    assert megatron_ckpt.exists()

    # Separately convert the distilled Megatron checkpoint to HF with the standalone export script,
    # passing the student as a Hub ID (see ``fake_hub_checkpoint``).
    student_export_arg = fake_hub_checkpoint.serve(
        vlm_hf_path, "export_distilled_megatron_to_hf.py", nproc=num_gpus
    )
    export_cmd_parts = extend_cmd_parts(
        ["torchrun", f"--nproc_per_node={num_gpus}", "export_distilled_megatron_to_hf.py"],
        student_hf_path=student_export_arg,
        megatron_path=megatron_ckpt,
        hf_export_path=distilled_hf_path,
        tp_size=tp_size,
        pp_size=pp_size,
    )
    run_example_command(export_cmd_parts, example_path="megatron_bridge")

    assert (distilled_hf_path / "config.json").exists()
    if fake_hub_checkpoint.active:
        assert (distilled_hf_path / fake_hub_checkpoint.marker).exists()

    # from_pretrained (default strict load) verifies the saved weights match the (unchanged) config.
    distilled_model = AutoModelForImageTextToText.from_pretrained(distilled_hf_path)
    assert hasattr(distilled_model.config, "vision_config")
    distilled_params = dict(distilled_model.named_parameters())
    # Everything outside the language model is identical to the teacher (vision tower untouched).
    for name, teacher_param in teacher_non_lm.items():
        assert name in distilled_params, (
            f"Missing non-language-model param after distillation: {name}"
        )
        assert torch.equal(distilled_params[name].float(), teacher_param.float()), (
            f"Non-language-model param changed during LM-only distillation: {name}"
        )


def test_distill_puzzletron_anymodel(tmp_path: Path, num_gpus):
    """Integration test for distill.py with Puzzletron AnyModel (heterogeneous) checkpoints.

    Creates Qwen3 models, converts the student to Puzzletron AnyModel format
    (heterogeneous layer architectures), runs mbridge distillation, and exports
    the distilled checkpoint to HuggingFace format via --hf_export_path.
    """
    student_hf_dir, student_anymodel_dir, teacher_hf_dir = (
        _prepare_puzzletron_anymodel_student_and_teacher(tmp_path)
    )

    train_iters = 2
    output_dir = tmp_path / "distill_output"
    hf_export_path = tmp_path / "distilled_anymodel_hf"
    cmd_parts = extend_cmd_parts(
        ["torchrun", f"--nproc_per_node={num_gpus}", "distill.py", "--use_mock_data"],
        student_hf_path=student_anymodel_dir,
        teacher_hf_path=teacher_hf_dir,
        output_dir=output_dir,
        tp_size=num_gpus,
        pp_size=1,
        seq_length=16,
        mbs=1,
        gbs=4,
        train_iters=train_iters,
        lr_warmup_iters=1,
        eval_interval=train_iters,
        eval_iters=1,
        log_interval=1,
        hf_export_path=hf_export_path,
        student_hf_model=student_hf_dir,
    )
    run_example_command(cmd_parts, example_path="megatron_bridge")

    run_config_path = output_dir / "checkpoints" / f"iter_{train_iters:07d}" / "run_config.yaml"
    assert run_config_path.exists(), f"Expected run_config.yaml at: {run_config_path}"

    assert (hf_export_path / "config.json").exists(), (
        f"Expected HF export at: {hf_export_path}/config.json"
    )


def _prepare_puzzletron_anymodel_student_and_teacher(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create Qwen3 models and convert student to Puzzletron AnyModel format."""
    student_hf_dir = tmp_path / "student_hf"
    teacher_hf_dir = tmp_path / "teacher_hf"

    tokenizer = get_tiny_tokenizer()

    create_and_save_small_hf_model(
        output_path=str(student_hf_dir), tokenizer=tokenizer, hf_model_name="Qwen/Qwen3-0.6B"
    )

    create_and_save_small_hf_model(
        output_path=str(teacher_hf_dir), tokenizer=tokenizer, hf_model_name="Qwen/Qwen3-0.6B"
    )

    student_anymodel_dir = tmp_path / "student_anymodel"
    convert_model(
        input_dir=str(student_hf_dir), output_dir=str(student_anymodel_dir), converter="qwen3"
    )

    return student_hf_dir, student_anymodel_dir, teacher_hf_dir


def test_checkpoint_export_paths_for_selected_iterations(tmp_path: Path):
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint_root.mkdir()
    (checkpoint_root / "iter_0000001").mkdir()
    (checkpoint_root / "iter_0000002").mkdir()
    hf_export_root = tmp_path / "hf_validation"

    args = argparse.Namespace(
        megatron_path=str(checkpoint_root),
        hf_export_path=str(hf_export_root),
        export_iterations=["2", "1", "2"],
    )

    assert _get_checkpoint_export_paths(args) == [
        (checkpoint_root / "iter_0000001", hf_export_root / "iter_0000001"),
        (checkpoint_root / "iter_0000002", hf_export_root / "iter_0000002"),
    ]


def test_checkpoint_export_paths_for_all_iterations(tmp_path: Path):
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint_root.mkdir()
    (checkpoint_root / "iter_0000002").mkdir()
    (checkpoint_root / "not_an_iteration").mkdir()
    (checkpoint_root / "iter_0000001").mkdir()
    hf_export_root = tmp_path / "hf_validation"

    args = argparse.Namespace(
        megatron_path=str(checkpoint_root),
        hf_export_path=str(hf_export_root),
        export_iterations=["all"],
    )

    assert _get_checkpoint_export_paths(args) == [
        (checkpoint_root / "iter_0000001", hf_export_root / "iter_0000001"),
        (checkpoint_root / "iter_0000002", hf_export_root / "iter_0000002"),
    ]


def _check_student_state_agreed(ckpt, rank, size):
    args = SimpleNamespace(
        student_hf_path="hf", student_megatron_path=str(ckpt), document_boundaries=False
    )
    built = AssertionError("built a provider")
    tracker_of = mbridge.get_checkpoint_tracker_filename
    # Probes that disagree, then a tracker rank 0 alone can't parse (as each rank reads it itself).
    for patched, match in [
        (
            patch.object(mbridge, "_modelopt_modes_at", lambda _: ["quantize"] if rank else []),
            "disagree",
        ),
        (
            patch.object(
                mbridge,
                "get_checkpoint_tracker_filename",
                lambda path: str(ckpt / "garbled.txt") if rank == 0 else tracker_of(path),
            ),
            "no checkpoint iteration",
        ),
    ]:
        with (
            patched,
            patch.object(distill, "ensure_local_checkpoint", lambda path: (None, path)),
            patch.object(distill, "use_moe_grouped_gemm", side_effect=built),
            patch.object(distill.AutoBridge, "from_hf_pretrained", side_effect=built),
            pytest.raises((ValueError, RuntimeError), match=match),
        ):
            distill.main(args)


def _resumes(checkpoint_dir, load):
    """Whether Megatron-Bridge's resume gate enters a resume from ``load``."""
    from megatron.bridge.training.config import CheckpointConfig
    from megatron.bridge.training.setup import _should_load_checkpoint

    cfg = SimpleNamespace(
        checkpoint=CheckpointConfig(save=str(checkpoint_dir), load=load),
        peft=None,
        _checkpoint_load_required=False,
    )
    return _should_load_checkpoint(cfg, SimpleNamespace(checkpointing_context={}))


_FC1 = "decoder.layers.0.mlp.linear_fc1"


def _pin_key():
    from modelopt.torch.quantization.ggml.common import PINNED_PAYLOAD_PREFIX

    return f"{_FC1}.weight_quantizer.{PINNED_PAYLOAD_PREFIX}x"


def _save_checkpoint(path, rank, pinned, modes=None):
    """A real checkpoint saving one tensor (a GGML pin if ``pinned``), with a sidecar of ``modes``."""
    from megatron.core import dist_checkpointing
    from megatron.core.dist_checkpointing import ShardedTensor

    path.mkdir(parents=True, exist_ok=True)
    key = _pin_key() if pinned else f"{_FC1}.weight"
    tensor = ShardedTensor.from_rank_offsets(key, torch.zeros(4), replica_id=rank)
    dist_checkpointing.save({"tensor": tensor}, str(path))
    if modes is not None:
        (path / "modelopt_state").mkdir(exist_ok=True)
        sidecar = {"modelopt_state_dict": [(mode, {}) for mode in modes], "modelopt_version": "0"}
        dist_checkpointing.save(sidecar, str(path / "modelopt_state"))


def _set_tracker(checkpoints, rank, tracker):
    torch.distributed.barrier()
    if rank == 0:
        tracker_file = checkpoints / "latest_checkpointed_iteration.txt"
        if tracker:
            tracker_file.write_text(tracker)
        else:
            tracker_file.unlink()
    torch.distributed.barrier()


def _check_quantized_student_resume(root, rank, size):
    checkpoints = root / "checkpoints"
    assert distill._resume_from(str(checkpoints), True, True) is None
    # A pinned checkpoint (with its tracker) that appears after the decision: Megatron-Bridge still
    # doesn't resume, as it would from the directory itself.
    _save_checkpoint(checkpoints / "release", rank, pinned=True)
    _set_tracker(checkpoints, rank, "release")
    assert not _resumes(checkpoints, None)
    assert _resumes(checkpoints, str(checkpoints))
    # Once agreed, a release one is rejected on every rank for a student with GGML pins, before
    # any layout read; an unquantized one keeps Megatron-Bridge's own resume.
    with pytest.raises(ValueError, match=r"GGML pins from the release checkpoint"):
        distill._resume_from(str(checkpoints), True, True)
    assert distill._resume_from(str(checkpoints), False, False) == str(checkpoints)
    # An iter_* one resumes as is: also once its tracker goes.
    _save_checkpoint(checkpoints / "iter_0000002", rank, pinned=True)
    _set_tracker(checkpoints, rank, "2")
    load = distill._resume_from(str(checkpoints), True, True)
    assert load == str(checkpoints / "iter_0000002")
    _set_tracker(checkpoints, rank, None)
    assert _resumes(checkpoints, load)


def _check_student_release_resume(root, rank, size):
    # Students with ModelOpt state, through the real probe and resume decision, each with a run to
    # resume from a release of its own kind: sparsity-only, quantized without GGML pins (e.g.
    # INT8), and with them. Only the last can't resume a release (natively otherwise).
    for name, modes, quantized, pinned in [
        ("sparse", ["sparse_magnitude"], False, False),
        ("int8", ["quantize", "max_calibrate"], True, False),
        ("ggml", ["quantize", "max_calibrate"], True, True),
    ]:
        _save_checkpoint(root / name / "student", rank, pinned, modes)
        checkpoints = root / name / "checkpoints"
        _save_checkpoint(checkpoints / "release", rank, pinned)
        _set_tracker(checkpoints, rank, "release")
        args = SimpleNamespace(student_megatron_path=str(root / name / "student"))
        probe = distill._student_checkpoint(args)
        assert probe == (str(root / name / "student"), True, quantized, pinned)
        if pinned:
            with pytest.raises(ValueError, match=r"GGML pins from the release checkpoint"):
                distill._resume_from(str(checkpoints), *probe[2:])
        else:
            assert distill._resume_from(str(checkpoints), *probe[2:]) == str(checkpoints)
            assert _resumes(checkpoints, str(checkpoints))


def _check_student_and_resume_pins_match(root, rank, size):
    # A quantized student restarted with an initializer whose GGML pins the run's checkpoint
    # doesn't match (e.g. a pin-free INT8 one, with a GGML QAD checkpoint left in --output_dir):
    # every rank raises before Megatron-Bridge loads anything.
    for student_pinned in (False, True):
        name = f"student_pinned_{student_pinned}"
        _save_checkpoint(root / name / "student", rank, student_pinned, ["quantize"])
        checkpoints = root / name / "checkpoints"
        _save_checkpoint(checkpoints / "iter_0000001", rank, not student_pinned)
        _set_tracker(checkpoints, rank, "1")
        args = SimpleNamespace(student_megatron_path=str(root / name / "student"))
        probe = distill._student_checkpoint(args)
        assert probe[2:] == (True, student_pinned)
        with pytest.raises(ValueError, match="aren't from the same QAD run"):
            distill._resume_from(str(checkpoints), *probe[2:])


def _check_pin_free_student_resume(root, rank, size):
    from megatron.bridge.training.checkpointing import (
        _DIRECT_ITERATION_DIR_SENTINEL,
        _resolve_checkpoint_iteration,
    )

    checkpoints = root / "checkpoints"
    release = str(checkpoints / "release")
    # A quantized student without GGML pins (e.g. INT8): with none agreed, none resumes.
    assert distill._resume_from(str(checkpoints), True, False) is None
    # An agreed iter_* is resumed as is, also once the tracker moves on to one with GGML pins.
    _save_checkpoint(checkpoints / "iter_0000001", rank, pinned=False)
    _set_tracker(checkpoints, rank, "1")
    load = distill._resume_from(str(checkpoints), True, False)
    assert load == str(checkpoints / "iter_0000001")
    _save_checkpoint(checkpoints / "iter_0000002", rank, pinned=True)
    _set_tracker(checkpoints, rank, "2")
    assert _resumes(checkpoints, load)
    assert _resolve_checkpoint_iteration(load, None) == (_DIRECT_ITERATION_DIR_SENTINEL, False)
    # An agreed release is resumed through the root (as a release), which the restore hook checks
    # still selects it right before: once the tracker moves on, every rank raises.
    _save_checkpoint(checkpoints / "release", rank, pinned=False)
    _set_tracker(checkpoints, rank, "release")
    assert distill._resume_from(str(checkpoints), True, False) == str(checkpoints)
    distill._check_resume_selects(str(checkpoints), release)
    _set_tracker(checkpoints, rank, "2")
    with pytest.raises(RuntimeError, match=r"now selects .*iter_0000002"):
        distill._check_resume_selects(str(checkpoints), release)


def test_pin_free_quantized_student_resumes_the_agreed_checkpoint(tmp_path):
    """A quantized student without GGML pins resumes the agreed iter_* as is, or a release as one."""
    spawn_multiprocess_job(2, partial(_check_pin_free_student_resume, tmp_path))


def test_student_release_resume_needs_no_ggml_pins(tmp_path):
    """A student without GGML pins resumes a release as Megatron-Bridge does; one with them can't."""
    spawn_multiprocess_job(2, partial(_check_student_release_resume, tmp_path))


def test_student_and_resume_checkpoint_pins_must_match(tmp_path):
    """A quantized student resumes only a checkpoint with GGML pins exactly if its own has them."""
    spawn_multiprocess_job(2, partial(_check_student_and_resume_pins_match, tmp_path))


def test_quantized_student_resumes_only_the_agreed_checkpoint(tmp_path):
    """QAD resumes the iter_* checkpoint the ranks agreed on, or none; a release one is rejected."""
    spawn_multiprocess_job(2, partial(_check_quantized_student_resume, tmp_path))


def test_student_modelopt_state_is_agreed_on_every_rank(tmp_path):
    """Ranks whose student checkpoint selection or probe disagrees raise before building a provider."""
    (tmp_path / "iter_0000001").mkdir()
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("1")
    (tmp_path / "garbled.txt").write_text("iter_1")
    spawn_multiprocess_job(2, partial(_check_student_state_agreed, tmp_path))
