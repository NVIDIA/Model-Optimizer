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

import json
import shutil

import pytest
import torch
import yaml
from _test_utils.examples.megatron_example_runner import reset_megatron_global_state
from _test_utils.examples.run_command import extend_cmd_parts, run_example_command
from _test_utils.torch.transformers_models import get_tiny_qwen3_5_vl_offline, get_tiny_tokenizer
from megatron.bridge.training.post_training.checkpointing import has_modelopt_state

from modelopt.recipe import load_recipe
from modelopt.torch.utils.plugins.mbridge import (
    get_language_model,
    load_mbridge_model_from_hf,
    load_modelopt_megatron_checkpoint,
)


@pytest.fixture(scope="module")
def state_hf_model(tmp_path_factory):
    """Build a small local model with K128 state rows."""
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    # The container ships no vLLM, and state QAD does not accept the kernels of older releases.
    pytest.importorskip("vllm", minversion="0.30.0", exc_type=ModuleNotFoundError)
    hf_model = tmp_path_factory.mktemp("gdn_hf")
    tokenizer = get_tiny_tokenizer()
    tokenizer.save_pretrained(hf_model)
    get_tiny_qwen3_5_vl_offline(
        vocab_size=256,
        num_hidden_layers=2,
        layer_types=["linear_attention"] * 2,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        max_position_embeddings=128,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    ).save_pretrained(hf_model)
    return hf_model


def _distill_command(hf_model, recipe, tmp_path, *data_args):
    """Write the recipe and build a one-step run of the public QAD CLI."""
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(
        "# modelopt-schema: modelopt.recipe.config.ModelOptPTQRecipe\n" + yaml.safe_dump(recipe)
    )
    return extend_cmd_parts(
        [
            "torchrun",
            "--nproc_per_node=1",
            "distill.py",
            "--no_async_save",
            "--teacher_serving_arithmetic",
            "--recompute_gdn",
            *data_args,
        ],
        student_hf_path=hf_model,
        teacher_hf_path=hf_model,
        linear_attention_recipe=recipe_path,
        output_dir=tmp_path / "qad",
        seq_length=64,
        mbs=1,
        gbs=1,
        train_iters=1,
        lr=1e-3,
        min_lr=1e-3,
        lr_warmup_iters=0,
        logit_kl_top_k=8,
        eval_iters=0,
        eval_interval=1,
        save_interval=1,
        log_interval=1,
    )


def test_state_qad_refuses_a_student_it_cannot_export(state_hf_model, tmp_path):
    """Quantized weights next to FP4 states must fail before training, not at export."""
    recipe = load_recipe("general/ptq/gdn_state_e2m1_k128_rne_norm").model_dump(
        exclude={"metadata": {"recipe_type"}}
    )
    recipe["quantize"]["quant_cfg"].append(
        {"quantizer_name": "*mlp*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}}
    )
    command = _distill_command(
        state_hf_model, recipe, tmp_path, "--use_mock_data", "--prefill_tokens", "8"
    )
    with pytest.raises(ValueError, match=r"cannot preserve .*mlp.*weight_quantizer"):
        run_example_command(command, example_path="megatron_bridge")


@pytest.mark.timeout(720)  # Cold kernel compilation on both stages can exceed the 300s default.
def test_state_qad_pipeline_parallel(state_hf_model, tmp_path, need_2_gpus):
    """The first stage starts a microbatch before the backward of the previous one."""
    recipe = load_recipe("general/ptq/gdn_state_e2m1_k128_rne_norm").model_dump(
        exclude={"metadata": {"recipe_type"}}
    )
    command = _distill_command(
        state_hf_model, recipe, tmp_path, "--use_mock_data", "--prefill_tokens", "8"
    )
    command[command.index("--nproc_per_node=1")] = "--nproc_per_node=2"
    # Without recomputation, the pending backward reads the states that its forward saved.
    command.remove("--recompute_gdn")
    command[command.index("--gbs") + 1] = "2"
    run_example_command([*command, "--pp_size", "2"], example_path="megatron_bridge")
    checkpoint = tmp_path / "qad/checkpoints"
    assert (checkpoint / "latest_checkpointed_iteration.txt").read_text().strip() == "1"
    assert has_modelopt_state(str(checkpoint / "iter_0000001"))


@pytest.mark.timeout(720)  # Single-GPU CI skips the pipeline test, so this can start cold.
@pytest.mark.parametrize("prompt_data", [False, True], ids=["sn-fixed", "zbsr-sft"])
def test_standard_distill_linear_attention_resume(state_hf_model, tmp_path, prompt_data):
    """Train and restore the per-token FP4 state policy with the public QAD CLI."""
    hf_model = state_hf_model
    rounding = "zbsr" if prompt_data else "rne_norm"
    recipe_name = f"gdn_state_e2m1_k128_{rounding}"
    recipe = load_recipe(f"general/ptq/{recipe_name}").model_dump(
        exclude={"metadata": {"recipe_type"}}
    )
    data_args = ["--use_mock_data", "--prefill_tokens", "8"]
    if prompt_data:
        (tmp_path / "training.jsonl").write_text(
            json.dumps({"input": "a b c d ", "output": "e f g h"}) + "\n"
        )
        data_args = [
            "--sft",
            "--sft_dataset_root",
            str(tmp_path),
            "--decode_tokens",
            "4",
            "--decode_window_position",
            "random",
        ]
    command = _distill_command(hf_model, recipe, tmp_path, *data_args)
    run_example_command(command, example_path="megatron_bridge")
    checkpoint = tmp_path / "qad/checkpoints"
    assert has_modelopt_state(str(checkpoint))
    assert (checkpoint / "latest_checkpointed_iteration.txt").read_text().strip() == "1"
    command[command.index("--train_iters") + 1] = "2"
    run_example_command(command, example_path="megatron_bridge")
    assert (checkpoint / "latest_checkpointed_iteration.txt").read_text().strip() == "2"
    if not prompt_data:
        # An interrupted first save can leave state metadata without a committed tracker.
        init_dir = tmp_path / "initialized/checkpoints"
        shutil.copytree(checkpoint / "iter_0000002", init_dir / "iter_0000002")
        assert has_modelopt_state(str(init_dir))
        initialized = command.copy()
        initialized[initialized.index("--output_dir") + 1] = str(tmp_path / "initialized")
        initialized[initialized.index("--train_iters") + 1] = "1"
        initialized.extend(
            [
                "--student_megatron_path",
                str(checkpoint / "iter_0000002"),
                "--train_linear_attention_only",
            ]
        )
        run_example_command(initialized, example_path="megatron_bridge")
        assert has_modelopt_state(str(init_dir / "iter_0000001"))
    reset_megatron_global_state()
    try:
        _, _, models, student, _ = load_mbridge_model_from_hf(
            hf_model_name_or_path=str(hf_model),
            provider_overrides={"gradient_accumulation_fusion": False},
            init_model_parallel=True,
            load_weights=True,
        )
        # The hybrid decoder keeps the mixer and the MLP of a block in separate layers.
        mixer, mlp = get_language_model(student)[0].decoder.layers[:2]
        before_mlp = mlp.mlp.linear_fc2.weight.detach().clone()
        load_modelopt_megatron_checkpoint(models, str(checkpoint / "iter_0000002"))
        attention = mixer.self_attention
        assert attention.linear_attention_config.precision == "vllm"
        assert attention.gdn_state_quantizer.is_enabled
        assert attention.gdn_state_quantizer.block_sizes == {-1: 128}
        assert attention.linear_attention_config.rounding == rounding
        assert torch.isfinite(attention.out_proj.weight).all()
        # The standard QAD default trains the whole student, including its MLP.
        mlp_weight = mlp.mlp.linear_fc2.weight
        assert not torch.equal(mlp_weight, before_mlp)
        if not prompt_data:
            # The new run must have started from the requested student and kept its MLP frozen.
            trained_mlp = mlp_weight.detach().clone()
            load_modelopt_megatron_checkpoint(
                models, str(init_dir / "iter_0000001"), restore_modelopt_state=False
            )
            assert torch.equal(mlp.mlp.linear_fc2.weight, trained_mlp)
    finally:
        reset_megatron_global_state()
