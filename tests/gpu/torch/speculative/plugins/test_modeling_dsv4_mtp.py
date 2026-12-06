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

"""DSV4 sparse attention through the shared multi-round MTP training loop."""

import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import torch
import torch.distributed.fsdp as fsdp
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.nn.attention.flex_attention import BlockMask

pytest.importorskip("transformers.models.deepseek_v4.modeling_deepseek_v4")
from _test_utils.examples.run_command import run_example_command
from _test_utils.torch.distributed.utils import get_free_port
from _test_utils.torch.speculative.mtp import write_dsv4_mtp_checkpoint
from _test_utils.torch.transformers_models import get_tiny_tokenizer
from transformers import TrainerCallback
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4PreTrainedModel

from modelopt.torch.speculative.config import MTPConfig
from modelopt.torch.speculative.mtp import create_native_mtp_boost_model
from modelopt.torch.speculative.plugins.modeling_dsv4_mtp import DeepSeekV4MTPModule
from modelopt.torch.speculative.plugins.modeling_fakebase import FakeBaseConfig, FakeBaseModel
from modelopt.torch.speculative.plugins.modeling_mtp import create_mtp_model


def _make_model(mix, dtype):
    torch.manual_seed(7)
    config = DeepseekV4Config(
        num_hidden_layers=1,
        hidden_size=128,
        vocab_size=16,
        moe_intermediate_size=64,
        n_routed_experts=2,
        n_shared_experts=1,
        num_experts_per_tok=1,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=32,
        o_groups=2,
        o_lora_rank=16,
        hc_mult=2,
        hc_sinkhorn_iters=3,
        sliding_window=128,
        max_position_embeddings=1024,
        layer_types=["sliding_attention"],
        mlp_layer_types=["moe"],
    )
    initializer = DeepseekV4PreTrainedModel(config)
    config._attn_implementation = "flex_attention"
    config._experts_implementation = "eager"
    mtp = DeepSeekV4MTPModule(config)
    mtp.apply(initializer._init_weights)
    base = FakeBaseModel(
        FakeBaseConfig(num_hidden_layers=1, hidden_size=128, vocab_size=16, dtype=torch.float32)
    )
    model = create_mtp_model(mtp, base, MTPConfig(mtp_ttt_steps=3, mtp_mix_hidden_states=mix))
    return model.to(device="cuda", dtype=dtype).train()


# A cold cache compiles a different FlexAttention kernel for each KV length.
@pytest.mark.timeout(300)
@pytest.mark.parametrize("mix", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_flex_matches_eager_training(mix, dtype):
    flex = _make_model(mix, dtype)
    eager = deepcopy(flex)
    eager.eagle_module.config._attn_implementation = "eager"

    # An unaligned length exercises partial tiles; without HSM the KV cache spans rounds.
    length = 257
    mask = torch.ones(2, length, device="cuda", dtype=torch.long)
    mask[1, -3:] = 0
    inputs = {
        "input_ids": torch.arange(length, device="cuda").expand(2, -1) % 16,
        "attention_mask": mask,
        "loss_mask": mask,
        "base_model_outputs": {
            "draft_hidden_states": torch.randn(2, length, 2, 128, device="cuda", dtype=dtype),
            "base_model_hidden_states": torch.randn(2, length, 128, device="cuda", dtype=dtype),
        },
    }
    changed_suffix = deepcopy(inputs)
    changed_suffix["input_ids"][:, -2:] = (inputs["input_ids"][:, -2:] + 1) % 16
    changed_suffix["base_model_outputs"]["draft_hidden_states"][:, -2:] += 1
    losses = []

    def record_round(module, args, kwargs, output):
        if module is flex.eagle_module:
            assert isinstance(kwargs["attention_mask"], BlockMask)
        rounds.append(output[0].detach().clone())

    for model in (flex, eager):
        rounds = []
        handle = model.eagle_module.register_forward_hook(record_round, with_kwargs=True)
        torch.manual_seed(17)
        output = model(**inputs)
        expected_rounds = rounds[:]
        output.loss.backward()
        losses.append(output.loss)
        rounds.clear()
        torch.manual_seed(17)
        model(**changed_suffix)
        handle.remove()
        for depth, (actual, expected) in enumerate(zip(rounds, expected_rounds)):
            torch.testing.assert_close(actual[:, depth:-3], expected[:, depth:-3], rtol=0, atol=0)
    torch.testing.assert_close(
        losses[0], losses[1], rtol=1e-2 if dtype == torch.bfloat16 else 1e-5, atol=1e-6
    )
    for name, param in flex.eagle_module.named_parameters():
        if not param.requires_grad:
            continue
        reference = eager.eagle_module.get_parameter(name).grad
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        if dtype == torch.float32:
            torch.testing.assert_close(param.grad, reference, rtol=1e-3, atol=1e-6)
    assert flex.eagle_module.decoder.self_attn.sinks.grad.abs().sum() > 0


def _fsdp_preserves_controls(rank, size, path):
    model = create_native_mtp_boost_model(path, mtp_use_torch_compile=False).cuda().train()
    mtp = model.eagle_module
    mtp.config._attn_implementation = "eager"
    bias = torch.tensor([0.1000, 0.1001], device="cuda")
    with torch.no_grad():
        mtp.decoder.mlp.gate.weight.zero_()
        mtp.decoder.mlp.gate.e_score_correction_bias.copy_(bias)
    policy = fsdp.MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    implementation = fsdp.fully_shard
    with mtp.fsdp2_context():
        with pytest.raises(ValueError, match="DeepSeekV4MTPModule"):
            fsdp.fully_shard(mtp.decoder, mp_policy=policy)
        fsdp.fully_shard(model, mp_policy=policy)
    assert fsdp.fully_shard is implementation

    controls = [mtp.decoder.attn_hc, mtp.decoder.ffn_hc, mtp.hc_head, mtp.decoder.self_attn]

    def check_precision(module, _inputs):
        assert fsdp.fully_shard.state(module)._mp_policy.reduce_dtype == torch.float32
        assert all(p.dtype == torch.float32 for p in module.parameters(recurse=False))
        if module is mtp.decoder.mlp.gate:
            torch.testing.assert_close(module.e_score_correction_bias, bias, rtol=0, atol=0)

    def check_routing(module, _inputs, output):
        assert (output[2] == 1).all()

    for module in controls:
        module.register_forward_pre_hook(check_precision)
    mtp.decoder.mlp.gate.register_forward_pre_hook(check_precision)
    mtp.decoder.mlp.gate.register_forward_hook(check_routing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss = model(
        input_ids=torch.arange(8, device="cuda").unsqueeze(0),
        attention_mask=torch.ones(1, 8, device="cuda", dtype=torch.long),
        loss_mask=torch.ones(1, 8, device="cuda", dtype=torch.long),
        base_model_outputs={
            "draft_hidden_states": torch.randn(1, 8, 2, 128, device="cuda", dtype=torch.bfloat16),
            "base_model_hidden_states": torch.randn(1, 8, 128, device="cuda", dtype=torch.bfloat16),
        },
    ).loss
    loss.backward()
    for module in controls:
        for parameter in module.parameters(recurse=False):
            assert parameter.grad is not None and parameter.grad.dtype == torch.float32
            assert torch.isfinite(parameter.grad.to_local()).all()
    optimizer.step()
    torch.testing.assert_close(
        mtp.decoder.mlp.gate.e_score_correction_bias.full_tensor(), bias, rtol=0, atol=0
    )


def test_fsdp_preserves_fp32_controls_and_expert_selection(dist_workers, tmp_path):
    write_dsv4_mtp_checkpoint(tmp_path)
    dist_workers.run(_fsdp_preserves_controls, tmp_path)


class _VerifyLauncherState(TrainerCallback):
    def on_train_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        assert model.eagle_mix_hidden_states
        # All ranks gather, including the rank that constructed only meta parameters.
        weights = get_model_state_dict(
            model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
        )
        steps = {int(value["step"].item()) for value in optimizer.state.values()}
        assert steps == ({state.global_step} if state.global_step else set())
        rank = torch.distributed.get_rank()
        if args.resume_from_checkpoint:
            moments = optimizer.state[model.eagle_module.e_proj.weight]
            restored = {key: moments[key].full_tensor().cpu() for key in ("exp_avg", "exp_avg_sq")}
            if rank == 0:
                saved = torch.load(
                    Path(args.resume_from_checkpoint) / "optimizer.bin",
                    map_location="cpu",
                    weights_only=True,
                )
                for key, value in restored.items():
                    torch.testing.assert_close(
                        value, saved["state"]["eagle_module.e_proj.weight"][key], rtol=0, atol=0
                    )
        if rank == 0:
            expected = load_file(Path(args.output_dir).parent / "initial.safetensors")
            if args.resume_from_checkpoint:
                expected.update(load_file(Path(args.resume_from_checkpoint) / "model.safetensors"))
            trainable = {
                name for name, parameter in model.named_parameters() if parameter.requires_grad
            }
            for key, value in expected.items():
                # Accelerate promotes trainable parameters to FP32 master weights.
                if key in trainable:
                    value = value.float()
                torch.testing.assert_close(weights[key], value, rtol=0, atol=0)
            bias = weights["eagle_module.decoder.mlp.gate.e_score_correction_bias"]
            assert bias.dtype == torch.float32
            torch.testing.assert_close(bias, torch.tensor([0.1000, 0.1001]), rtol=0, atol=0)
        (Path(args.output_dir) / f"restored-{state.global_step}-rank{rank}.json").write_text(
            json.dumps({"step": state.global_step, "optimizer_steps": sorted(steps)})
        )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.timeout(300)
def test_native_mtp_launcher_save_resume(tmp_path):
    """The real recipe/Trainer path broadcasts, trains, saves and restores on two ranks."""
    root = Path(__file__).resolve().parents[5]
    native = tmp_path / "native"
    native.mkdir()
    tokenizer = get_tiny_tokenizer()
    write_dsv4_mtp_checkpoint(native, vocab_size=len(tokenizer))
    tokenizer.save_pretrained(native)
    model = create_native_mtp_boost_model(native, mtp_use_torch_compile=False)
    initial = {key: value.detach().clone() for key, value in model.state_dict().items()}
    save_file(initial, tmp_path / "initial.safetensors")
    del model
    offline = tmp_path / "offline"
    offline.mkdir()
    generator = torch.Generator().manual_seed(71)
    seq_len = 257  # HSM rounds recompute activations during backward above 256 tokens.
    for index in range(8):
        torch.save(
            {
                "input_ids": torch.randint(0, len(tokenizer), (seq_len,), generator=generator),
                "loss_mask": torch.ones(seq_len, dtype=torch.long),
                "target_mtp_hidden_states": torch.randn(
                    seq_len, 2, 128, generator=generator
                ).bfloat16(),
                "target_lm_head_hidden_states": torch.randn(
                    seq_len, 128, generator=generator
                ).bfloat16(),
            },
            offline / f"{index}.pt",
        )
    output = tmp_path / "trained"
    launch_config = tmp_path / "accelerate.json"
    launch_config.write_text(json.dumps({"distributed_type": "MULTI_GPU", "gpu_ids": "all"}))
    command = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--config_file",
        str(launch_config),
        "--multi_gpu",
        "--num_processes=2",
        "--num_machines=1",
        "--mixed_precision=bf16",
        "--dynamo_backend=no",
        "--main_process_port",
        str(get_free_port()),
        str(Path(__file__).resolve()),
        "--config",
        "models/deepseek-ai/DeepSeek-V4-Pro/speculative_decoding/mtp_boost",
        f"model.model_name_or_path={native}",
        f"data.offline_data_path={offline}",
        f"training.output_dir={output}",
        "training.save_steps=2",
        f"training.training_seq_len={seq_len}",
        "training.dataloader_num_workers=0",
        "training.warmup_steps=0",
        "training.learning_rate=0.001",
        "training.lr_scheduler_type=constant",
        "training.report_to=[]",
        "mtp.mtp_ttt_steps=3",
        "mtp.mtp_use_torch_compile=false",
    ]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(root), str(root / "tests"), os.environ.get("PYTHONPATH", "")]
        ),
    }
    # Ignore the parent's launcher/config flags; this test requests exactly two workers.
    for key in (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "ACCELERATE_USE_FSDP",
        "ACCELERATE_USE_PARALLELISM_CONFIG",
    ):
        env.pop(key, None)
    # Torchrun expands the rank in each worker's output path, so a second writer is observable.
    dry_output = tmp_path / "dry-run-${local_rank}"
    run_example_command(
        [*command, "--dry_run", f"training.output_dir={dry_output}"],
        "speculative_decoding",
        env=env,
    )
    assert (tmp_path / "dry-run-0" / "model.safetensors").is_file()
    assert not (tmp_path / "dry-run-1").exists()
    for total_steps in (2, 4):
        overrides = [f"training.max_steps={total_steps}"]
        if total_steps == 4:
            overrides.append(f"training.resume_from_checkpoint={output / 'checkpoint-2'}")
        log = run_example_command(command + overrides, "speculative_decoding", env=env)
        (tmp_path / f"launcher-{total_steps}.log").write_text(log)
        state = json.loads(
            (output / f"checkpoint-{total_steps}" / "trainer_state.json").read_text()
        )
        assert state["global_step"] == total_steps
        for rank in (0, 1):
            restored = json.loads(
                (output / f"restored-{total_steps - 2}-rank{rank}.json").read_text()
            )
            assert restored == {
                "step": total_steps - 2,
                "optimizer_steps": [2] if total_steps == 4 else [],
            }
    first = load_file(output / "checkpoint-2" / "model.safetensors")
    final = load_file(output / "checkpoint-4" / "model.safetensors")
    key = "eagle_module.e_proj.weight"
    assert not torch.equal(initial[key], first[key])
    assert not torch.equal(first[key], final[key])
    assert all(torch.isfinite(value).all() for value in final.values())
    bias_key = "eagle_module.decoder.mlp.gate.e_score_correction_bias"
    torch.testing.assert_close(final[bias_key], initial[bias_key], rtol=0, atol=0)


if __name__ == "__main__":
    # The example's sibling imports need its directory; pytest collection needs no example deps.
    sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "examples/speculative_decoding"))
    import main as training_main

    class _ObservedTrainer(training_main.EagleTrainerWithAccLog):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(_VerifyLauncherState())

    training_main.EagleTrainerWithAccLog = _ObservedTrainer
    training_main.train()
