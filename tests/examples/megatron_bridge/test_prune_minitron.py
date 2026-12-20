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
"""Tests for prune_minitron.py and distill.py scripts."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from _test_utils.doc_tests.cli import readme_command
from _test_utils.examples.megatron_example_runner import _load_example_module
from _test_utils.examples.run_command import extend_cmd_parts, run_example_command
from _test_utils.torch.transformers_models import (
    create_tiny_deepseek_v3_dir,
    create_tiny_gemma3vl_dir,
    create_tiny_nemotron_h_dir,
    create_tiny_qwen3_5_moe_vl_dir,
    create_tiny_qwen3_dir,
)
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText


@pytest.mark.parametrize(
    ("create_teacher", "expected_pruned_config", "readme_snippet"),
    [
        # Dense Qwen3 LM.
        pytest.param(
            lambda tmp_path, num_gpus: create_tiny_qwen3_dir(
                tmp_path, with_tokenizer=True, return_model=True, num_hidden_layers=num_gpus
            ),
            {},
            "bridge-prune-params",
            id="qwen3",
        ),
        pytest.param(
            lambda tmp_path, num_gpus: create_tiny_qwen3_dir(
                tmp_path,
                with_tokenizer=True,
                return_model=True,
                num_hidden_layers=num_gpus,
                intermediate_size=128,
            ),
            {"intermediate_size": 64},
            "bridge-prune-manual",
            id="readme-manual",
        ),
        # NemotronH (nemotron-3-nano): Mamba + attention + MoE hybrid.
        # MTP heads are enabled so the run covers dropping them during calibration.
        pytest.param(
            lambda tmp_path, num_gpus: create_tiny_nemotron_h_dir(
                tmp_path,
                with_tokenizer=True,
                return_model=True,
                num_nextn_predict_layers=1,
                mtp_hybrid_override_pattern="*E",
                # FlashAttention-4 (used by TE on sm_120) cannot compile the default head_dim=8
                head_dim=64,
            ),
            {"n_shared_experts": 1},
            None,
            id="nemotron_h",
        ),
        # DeepSeek-V3: MLA (Q-LoRA) + MoE sizing the shared expert as
        # n_shared_experts * moe_intermediate_size, so it covers candidate_filter end-to-end:
        # without the filter the search picks a shared size that is not a multiple of the routed
        # one and the reload below fails on the resulting shape mismatch.
        pytest.param(
            # n_group=1 so num_moe_experts stays divisible by it after expert pruning.
            lambda tmp_path, num_gpus: create_tiny_deepseek_v3_dir(
                tmp_path,
                with_tokenizer=True,
                return_model=True,
                num_hidden_layers=num_gpus,
                n_group=1,
                topk_group=1,
            ),
            {"n_shared_experts": 1},
            None,
            id="deepseek_v3",
        ),
    ],
)
def test_prune_minitron(
    tmp_path, num_gpus, create_teacher, expected_pruned_config, readme_snippet, fake_hub_checkpoint
):
    """The teacher is passed as a Hub ID (see ``fake_hub_checkpoint``): it is pruned from its local
    copy, and the HF output carries that copy's non-model files."""
    teacher_hf_path, teacher_model = create_teacher(tmp_path, num_gpus)
    teacher_arg = fake_hub_checkpoint.serve(teacher_hf_path, "prune_minitron.py", nproc=num_gpus)
    teacher_params = sum(p.numel() for p in teacher_model.parameters())
    prune_target_params = int(teacher_params * 0.8)

    pruned_path = tmp_path / "pruned"
    options = {
        "hf_model_name_or_path": teacher_arg,
        "output_hf_path": pruned_path,
        "pp_size": num_gpus,
        "calib_dataset_name": "cnn_dailymail",
        "calib_num_samples": 8,
        "seq_length": 16,
    }
    if readme_snippet == "bridge-prune-manual":
        options["prune_export_config"] = json.dumps({"ffn_hidden_size": 64})
    else:
        options.update(
            prune_target_params=prune_target_params,
            prune_score_func="mmlu_1pct_bs32",
            score_lower_bound=0.0,  # exercise the score gate without coupling to model accuracy
            ss_channel_divisor=4,
            top_k=1,
        )
    if readme_snippet is not None:
        prune_command_parts = readme_command(
            Path(__file__).resolve().parents[3] / "examples/megatron_bridge/README.md",
            readme_snippet,
            "prune_minitron.py",
            overrides={"nproc_per_node": num_gpus, **options},
        )
    else:
        prune_command_parts = extend_cmd_parts(
            ["torchrun", f"--nproc_per_node={num_gpus}", "prune_minitron.py"],
            **options,
            hparams_to_skip="num_attention_heads",
        )
    run_example_command(prune_command_parts, example_path="megatron_bridge")

    assert (pruned_path / "config.json").exists()
    if fake_hub_checkpoint.active:
        assert (pruned_path / fake_hub_checkpoint.marker).exists()
    pruned_model = AutoModelForCausalLM.from_pretrained(pruned_path)
    if readme_snippet != "bridge-prune-manual":
        assert sum(p.numel() for p in pruned_model.parameters()) <= prune_target_params
    for field, expected in expected_pruned_config.items():
        assert getattr(pruned_model.config, field) == expected


@pytest.mark.parametrize(
    "create_teacher",
    [
        # gemma3vl: sliding/full attention dense LM with a multimodal projector.
        pytest.param(
            lambda tmp_path, num_gpus: create_tiny_gemma3vl_dir(
                tmp_path,
                with_processor=True,
                return_model=True,
                num_hidden_layers=4 * num_gpus,
                intermediate_size=128,
                max_position_embeddings=1024,
            ),
            id="gemma3vl",
        ),
        # qwen3.5-VL MoE: hybrid GatedDeltaNet + gated-attention MoE LM (prunes depth + MoE dims).
        pytest.param(
            lambda tmp_path, num_gpus: create_tiny_qwen3_5_moe_vl_dir(
                tmp_path,
                with_processor=True,
                return_model=True,
                num_hidden_layers=4 * num_gpus,
                max_position_embeddings=1024,
            ),
            id="qwen3_5_moe_vl",
        ),
    ],
)
@pytest.mark.timeout(360)  # slow on 2-gpu nightly runs
def test_prune_minitron_vlm(tmp_path, num_gpus, create_teacher):
    # >= 4 layers per PP stage so depth is prunable and stays balanced; max_position_embeddings
    # >= image tokens + text so the image-text calibration sequence is not truncated.
    teacher_hf_path, teacher_model = create_teacher(tmp_path, num_gpus)
    language_model_params = sum(p.numel() for p in teacher_model.model.language_model.parameters())
    prune_target_params = int(language_model_params * 0.7)

    pruned_model_path = tmp_path / "pruned"
    prune_command_parts = extend_cmd_parts(
        ["torchrun", f"--nproc_per_node={num_gpus}", "prune_minitron.py"],
        hf_model_name_or_path=teacher_hf_path,
        output_hf_path=pruned_model_path,
        pp_size=num_gpus,
        calib_dataset_name="scienceqa",  # image-text calibration runs the full VLM forward
        calib_num_samples=8,
        seq_length=1024,
        prune_target_params=prune_target_params,
        prune_score_func="mmlu_1pct_bs32",
        score_lower_bound=0.0,  # exercise the score-gate path without coupling to the model's acc
        ss_channel_divisor=4,
        # Allow depth pruning (the primary param lever once hidden_size is fixed for VLMs).
        max_depth_pruning=0.6,
        hparams_to_skip="num_attention_heads",
        top_k=1,
    )
    run_example_command(prune_command_parts, example_path="megatron_bridge")
    assert (pruned_model_path / "config.json").exists()

    # from_pretrained (default strict load) verifies the saved weights match the pruned config.
    pruned_model = AutoModelForImageTextToText.from_pretrained(pruned_model_path)
    pruned_lm_params = sum(p.numel() for p in pruned_model.model.language_model.parameters())
    # Language model is pruned to the param target.
    assert pruned_lm_params <= prune_target_params
    # Everything outside the language model (vision tower, projector, lm_head) is byte-identical
    assert hasattr(pruned_model.config, "vision_config")
    teacher_non_lm = {
        n: p for n, p in teacher_model.named_parameters() if "language_model." not in n
    }
    pruned_non_lm = {n: p for n, p in pruned_model.named_parameters() if "language_model." not in n}
    assert pruned_non_lm.keys() == teacher_non_lm.keys()
    for name, expected in teacher_non_lm.items():
        torch.testing.assert_close(
            pruned_non_lm[name].detach().cpu(), expected.detach().cpu(), rtol=0, atol=0
        )


def test_grouped_hybrid_hf_layers():
    """Qwen3.5's hybrid positions are pruned and written to HF in (mixer, MLP) groups."""
    script = _load_example_module("prune_minitron.py", "megatron_bridge")
    assert script._layer_group_size("GE*E|GE*E/*E", num_hidden_layers=4) == 2  # Qwen3.5
    assert script._layer_group_size("*E*E", num_hidden_layers=2) == 2  # Qwen3.5 without GDN left
    assert script._layer_group_size("M-M*E", num_hidden_layers=5) == 1  # Nemotron-H
    assert script._layer_group_size(None, num_hidden_layers=4) == 1  # GPT
    assert script._layer_group_size("GEE*EE", num_hidden_layers=2) == 1  # only pairs are grouped
    # Depth pruning that drops every GatedDeltaNet pair of GE*E leaves one full-attention HF layer
    text_cfg = SimpleNamespace(
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"]
    )
    pruned = SimpleNamespace(config=SimpleNamespace(num_layers=2), hybrid_layer_pattern="*E|/")
    script._set_hf_num_layers(text_cfg, pruned, layer_group_size=2)
    assert text_cfg.num_hidden_layers == 1
    assert text_cfg.layer_types == ["full_attention"]
