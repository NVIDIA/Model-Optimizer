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

import argparse
import json

import pytest
import torch
import yaml
from _test_utils.examples.megatron_example_runner import (
    _load_example_module,
    reset_megatron_global_state,
)
from _test_utils.examples.run_command import extend_cmd_parts, run_example_command
from _test_utils.torch.transformers_models import get_tiny_tokenizer
from megatron.bridge.training.post_training.checkpointing import has_modelopt_state
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from modelopt.recipe import load_recipe
from modelopt.torch.utils.plugins.mbridge import (
    load_mbridge_model_from_hf,
    load_modelopt_megatron_checkpoint,
)


def test_state_qad_requires_forward_step_before_checkpoint_access(monkeypatch):
    script = _load_example_module("distill.py", "megatron_bridge")
    args = argparse.Namespace(
        linear_attention_recipe="general/ptq/gdn_state_e2m1_k128_rne_norm", student_hf_path="unused"
    )

    def checkpoint(path):
        raise AssertionError("tried to load the checkpoint")

    monkeypatch.setattr(script, "distill", lambda config: None)
    monkeypatch.setattr(script, "ensure_local_checkpoint", checkpoint)
    with pytest.raises(ValueError, match="forward_step_func"):
        script.main(args)

    monkeypatch.setattr(script, "distill", lambda config, forward_step_func=None: None)
    with pytest.raises(AssertionError, match="tried to load"):
        script.main(args)

    # Ordinary QAD can still use the single-argument Bridge API.
    monkeypatch.setattr(script, "distill", lambda config: None)
    args.linear_attention_recipe = None
    with pytest.raises(AssertionError, match="tried to load"):
        script.main(args)


@pytest.fixture(scope="module")
def state_hf_model(tmp_path_factory):
    """Build a small local model with K128 state rows."""
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    pytest.importorskip("vllm", exc_type=ModuleNotFoundError)
    hf_model = tmp_path_factory.mktemp("gdn_hf")
    tokenizer = get_tiny_tokenizer()
    tokenizer.save_pretrained(hf_model)
    config = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        layer_types=["linear_attention"],
        max_position_embeddings=128,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    Qwen3_5ForCausalLM(config).to(torch.bfloat16).save_pretrained(hf_model)
    return hf_model


@pytest.mark.parametrize("prompt_data", [False, True], ids=["sn-fixed", "zbsr-sft"])
def test_standard_distill_linear_attention_resume(state_hf_model, tmp_path, prompt_data):
    """Train and restore the per-token FP4 state policy with the public QAD CLI."""
    hf_model = state_hf_model
    rounding = "zbsr" if prompt_data else "rne_norm"
    recipe_name = f"gdn_state_e2m1_k128_{rounding}"
    recipe = load_recipe(f"general/ptq/{recipe_name}").model_dump(
        exclude={"metadata": {"recipe_type"}}
    )
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(
        "# modelopt-schema: modelopt.recipe.config.ModelOptPTQRecipe\n" + yaml.safe_dump(recipe)
    )
    output = tmp_path / "qad"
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
    command = extend_cmd_parts(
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
        output_dir=output,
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
    run_example_command(command, example_path="megatron_bridge")
    checkpoint = output / "checkpoints"
    assert has_modelopt_state(str(checkpoint))
    assert (checkpoint / "latest_checkpointed_iteration.txt").read_text().strip() == "1"
    command[command.index("--train_iters") + 1] = "2"
    run_example_command(command, example_path="megatron_bridge")
    assert (checkpoint / "latest_checkpointed_iteration.txt").read_text().strip() == "2"
    if not prompt_data:
        # The usual PTQ -> QAD entry initializes a new run from a ModelOpt checkpoint.
        initialized = command.copy()
        initialized[initialized.index("--output_dir") + 1] = str(tmp_path / "initialized")
        initialized[initialized.index("--train_iters") + 1] = "1"
        initialized.extend(["--student_megatron_path", str(checkpoint / "iter_0000002")])
        run_example_command(initialized, example_path="megatron_bridge")
        assert has_modelopt_state(str(tmp_path / "initialized/checkpoints"))
    reset_megatron_global_state()
    try:
        _, _, models, student, _ = load_mbridge_model_from_hf(
            hf_model_name_or_path=str(hf_model),
            provider_overrides={"gradient_accumulation_fusion": False},
            init_model_parallel=True,
            load_weights=True,
        )
        before_mlp = student.decoder.layers[0].mlp.linear_fc2.weight.detach().clone()
        load_modelopt_megatron_checkpoint(models, str(checkpoint / "iter_0000002"))
        attention = student.decoder.layers[0].self_attention
        assert attention.linear_attention_config.precision == "vllm"
        assert attention.gdn_state_quantizer.is_enabled
        assert attention.gdn_state_quantizer.block_sizes == {-1: 128}
        assert attention.linear_attention_config.rounding == rounding
        assert torch.isfinite(attention.out_proj.weight).all()
        # The standard QAD default trains the whole student, including its MLP.
        assert not torch.equal(student.decoder.layers[0].mlp.linear_fc2.weight, before_mlp)
    finally:
        reset_megatron_global_state()
