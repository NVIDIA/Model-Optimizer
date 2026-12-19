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

import fnmatch
import json
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
import yaml
from _test_utils.examples.run_command import extend_cmd_parts, run_example_command
from _test_utils.torch.export.unified_checkpoint import (
    assert_exported_checkpoint_matches,
    assert_per_expert_experts_complete,
)
from _test_utils.torch.megatron.modelopt_state import (
    assert_has_modelopt_state,
    assert_no_quantizers_matching,
)
from _test_utils.torch.transformers_models import (
    create_tiny_qwen3_5_moe_vl_dir,
    create_tiny_qwen3_dir,
)
from torch.distributed.checkpoint import (
    DefaultLoadPlanner,
    DefaultSavePlanner,
    FileSystemReader,
    FileSystemWriter,
)
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import TensorQuantizer


def _load_checkpoint_tensors(
    checkpoint_path: Path, *, include_optimizer: bool = False
) -> dict[str, torch.Tensor]:
    """Read model tensors and optionally optimizer tensors from a distributed checkpoint."""
    reader = FileSystemReader(str(checkpoint_path))
    metadata = reader.read_metadata().state_dict_metadata
    tensors = {
        name: torch.empty(meta.size, dtype=meta.properties.dtype)
        for name, meta in metadata.items()
        if hasattr(meta, "size") and (include_optimizer or not name.startswith("optimizer"))
    }
    dcp.load(tensors, storage_reader=reader)
    return tensors


def _seed_frozen_fp32_weights(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    """Give the last norm and its output projection matching FP32 storage."""
    reader = FileSystemReader(str(checkpoint_path))
    state = {
        name: torch.empty(meta.size, dtype=meta.properties.dtype)
        if isinstance(meta, TensorStorageMetadata)
        else None
        for name, meta in reader.read_metadata().state_dict_metadata.items()
    }
    dcp.load(
        state,
        storage_reader=reader,
        planner=DefaultLoadPlanner(flatten_state_dict=False, flatten_sharded_tensors=False),
    )
    # Keep the norm and projection at the same dtype for the logits matmul.
    reference = {}
    for name in ("decoder.final_layernorm.weight", "output_layer.weight"):
        tensor = state[name]
        assert isinstance(tensor, torch.Tensor) and tensor.dtype == torch.bfloat16
        fp32 = tensor.float()
        fp32.reshape(-1)[0] = 1 + 2**-14
        state[name] = fp32
        reference[name] = fp32
    # Rewrite the tensor payload of this tiny fixture. The common and ModelOpt state
    # files stay in the iteration directory for the real restore.
    dcp.save(
        state,
        storage_writer=FileSystemWriter(checkpoint_path, overwrite=True),
        planner=DefaultSavePlanner(flatten_state_dict=False),
    )
    return reference


@pytest.mark.timeout(720)  # Multiple steps in one test hence takes longer than the default timeout
@pytest.mark.parametrize(
    ("create_student", "lora_rank", "full_rank"),
    [
        (lambda tmp_path: create_tiny_qwen3_dir(tmp_path, with_tokenizer=True), 0, False),
        (
            lambda tmp_path: create_tiny_qwen3_dir(
                tmp_path, with_tokenizer=True, tie_word_embeddings=False
            ),
            0,
            True,
        ),
        (
            lambda tmp_path: create_tiny_qwen3_dir(
                tmp_path,
                with_tokenizer=True,
                hidden_size=128,
                intermediate_size=256,
            ),
            4,
            False,
        ),
        pytest.param(
            lambda tmp_path: create_tiny_qwen3_5_moe_vl_dir(
                tmp_path,
                with_processor=True,
                # Cover both Qwen3.5 decoder kinds at the same layer count
                num_hidden_layers=2,
                layer_types=["linear_attention", "full_attention"],
            ),
            0,
            False,
        ),
    ],
    ids=["qwen3", "qwen3_full_rank", "qwen3_lora_nvfp4", "qwen3_5_moe_vl"],
)
def test_qad(tmp_path: Path, num_gpus, create_student, lora_rank, full_rank):
    """Quantize a tiny model, run QAD from the quantized student, and export the result.

    Covers what only QAD exercises: that the ModelOpt state survives distillation. Per-architecture
    export is covered more cheaply by test_quantize_export.py. Keep plain LLM training alongside
    selective full-rank and LoRA training, plus a VLM.
    """
    hf_model_path = create_student(tmp_path)
    is_vlm = "vision_config" in (hf_model_path / "config.json").read_text()
    trainable_patterns = ["*.mlp.linear_fc1.weight", "*.mlp.linear_fc2.weight"]
    # mrope rotary embeddings CP-shard themselves, so the VLM exercises the path where the batch's
    # position ids must stay full-length. The LLM case stays on tensor parallelism.
    cp_size = num_gpus if is_vlm else 1
    tp_size = 1 if cp_size > 1 else num_gpus
    quantized_megatron_path = tmp_path / "quantized_megatron"
    distill_output_dir = tmp_path / "qad_output"
    train_iters = 3
    early_exit_iter = 2
    calib_dataset = "cnn_dailymail"
    if lora_rank or full_rank:
        # Keep selective-training coverage independent of dataset downloads on the GPU node.
        calib_path = tmp_path / "calibration.jsonl"
        calib_path.write_text(
            "\n".join(
                json.dumps(
                    {"text": f"Sample {i}: " + "The quick brown fox jumps over the lazy dog. " * 4}
                )
                for i in range(8)
            ),
            encoding="utf-8",
        )
        calib_dataset = str(calib_path)

    # Step 1: PTQ the model and save its quantizers and optional adapters.
    quantize_cmd = extend_cmd_parts(
        # QAD below must load this checkpoint at the same TP, so size the PTQ run to tp_size.
        ["torchrun", f"--nproc_per_node={tp_size}", "quantize.py", "--skip_generate"]
        + (["--output_qdq_weight"] if full_rank else []),
        hf_model_name_or_path=hf_model_path,
        recipe=None
        if is_vlm
        else "general/ptq/nvfp4_default-kv_fp8"
        if lora_rank
        else "general/ptq/fp8_default-kv_fp8",
        # The VLM quantizes no KV cache, so Megatron-Bridge writes its export below.
        quant_cfg="fp8" if is_vlm else None,
        lora_rank=lora_rank,
        tp_size=tp_size,
        pp_size=1,
        calib_dataset_name=calib_dataset,  # text dataset -> (for VLMs) text-only LM calibration
        calib_num_samples=8,
        calib_batch_size=2,
        seq_length=16,
        export_megatron_path=quantized_megatron_path,
    )
    run_example_command(quantize_cmd, example_path="megatron_bridge", setup_free_port=True)
    assert_has_modelopt_state(quantized_megatron_path)
    # Megatron names these differently from HF, so the recipe's patterns must have aliases.
    assert_no_quantizers_matching(quantized_megatron_path, "conv1d", "mlp.router", "output_layer")

    if full_rank:
        initial_checkpoint = max(quantized_megatron_path.glob("iter_*"))
        frozen_fp32 = _seed_frozen_fp32_weights(initial_checkpoint)

    # Step 2: QAD -- load the quantized student from the Megatron checkpoint (restoring the ModelOpt
    # quantizers) and distill from the (unquantized) HF teacher. The distilled checkpoint must keep the
    # ModelOpt state so the quantizers survive distillation.
    # The LoRA case trains only adapters, so its base weights would not exercise the cache's gradient.
    distill_cmd = extend_cmd_parts(
        ["torchrun", f"--nproc_per_node={num_gpus}", "distill.py", "--use_mock_data"]
        + ([] if lora_rank else ["--fake_quant_weight_cache"])
        + (
            ["--preserve_checkpoint_dtype", "--trainable_params", *trainable_patterns]
            if full_rank
            else []
        ),
        student_hf_path=hf_model_path,
        student_megatron_path=quantized_megatron_path,
        teacher_hf_path=hf_model_path,
        output_dir=distill_output_dir,
        tp_size=tp_size,
        pp_size=1,
        cp_size=cp_size,
        seq_length=16,
        mbs=1,
        gbs=4,
        logit_kl_top_k=8,
        train_iters=train_iters,
        lr_warmup_iters=2,
        eval_interval=early_exit_iter,
        eval_iters=1,
        save_interval=1,
        log_interval=1,
        exit_interval=early_exit_iter,
        exit_duration_in_mins=10,
        recompute_granularity="full" if lora_rank or full_rank else None,
        recompute_method="uniform" if lora_rank or full_rank else None,
        recompute_num_layers=1 if lora_rank or full_rank else None,
    )
    run_example_command(distill_cmd, example_path="megatron_bridge", setup_free_port=True)
    distilled_megatron_path = distill_output_dir / "checkpoints"
    tracker = distilled_megatron_path / "latest_checkpointed_iteration.txt"
    assert tracker.read_text(encoding="utf-8").strip() == str(early_exit_iter)
    assert (distilled_megatron_path / "iter_0000001").is_dir()
    assert_has_modelopt_state(distilled_megatron_path)

    if full_rank:
        initial = _load_checkpoint_tensors(initial_checkpoint)
        trained = _load_checkpoint_tensors(distilled_megatron_path / f"iter_{early_exit_iter:07d}")
        parameters = {name for name in initial if name.endswith((".weight", ".bias"))}
        selected = {
            name
            for name in parameters
            if any(fnmatch.fnmatchcase(name, p) for p in trainable_patterns)
        }
        frozen = parameters - selected
        assert selected and any(".self_attention." in name for name in frozen)
        assert frozen_fp32.keys() <= frozen
        for name, expected in frozen_fp32.items():
            assert trained[name].dtype == torch.float32
            assert torch.equal(trained[name].view(torch.uint8), expected.view(torch.uint8)), name
        # Warmup starts at zero LR: the first saved weights expose initialization before updates.
        initialized = _load_checkpoint_tensors(distilled_megatron_path / "iter_0000001")
        for name in selected:
            quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=(4, 3), axis=None))
            quantizer.amax = initial[name.removesuffix("weight") + "weight_quantizer._amax"]
            # QDQ was already written by PTQ. A zero-LR QAD step must retain those weights.
            torch.testing.assert_close(initial[name], quantizer(initial[name]), rtol=0, atol=0)
            torch.testing.assert_close(initialized[name], initial[name], rtol=0, atol=0, msg=name)
        for name in frozen:
            assert torch.equal(initial[name].view(torch.uint8), trained[name].view(torch.uint8)), (
                name
            )

    if not lora_rank and not is_vlm:
        # The weight cache reuses fake-quantized weights within a step; training must not change.
        uncached_dir = tmp_path / "qad_uncached"
        uncached_cmd = [arg for arg in distill_cmd if arg != "--fake_quant_weight_cache"]
        uncached_cmd[uncached_cmd.index("--output_dir") + 1] = str(uncached_dir)
        run_example_command(uncached_cmd, example_path="megatron_bridge", setup_free_port=True)
        cached, uncached = (
            _load_checkpoint_tensors(path / f"iter_{early_exit_iter:07d}")
            for path in (distilled_megatron_path, uncached_dir / "checkpoints")
        )
        assert cached and cached.keys() == uncached.keys()
        for name, value in cached.items():
            torch.testing.assert_close(value, uncached[name], rtol=0, atol=0, msg=name)

    if lora_rank or full_rank:
        # Reuse the output directory to exercise native optimizer and selected-weight restoration.
        run_example_command(distill_cmd, example_path="megatron_bridge", setup_free_port=True)
        assert tracker.read_text(encoding="utf-8").strip() == str(train_iters)
        # Compare against the same seed, data, schedule, and PTQ checkpoint without a restart.
        reference_dir = tmp_path / "qad_uninterrupted"
        reference_cmd = distill_cmd.copy()
        reference_cmd[reference_cmd.index("--output_dir") + 1] = str(reference_dir)
        reference_cmd[reference_cmd.index("--exit_interval") + 1] = str(train_iters)
        run_example_command(reference_cmd, example_path="megatron_bridge", setup_free_port=True)
        reference_checkpoint = reference_dir / "checkpoints"
        assert (
            reference_checkpoint / "latest_checkpointed_iteration.txt"
        ).read_text().strip() == str(train_iters)
        states = []
        for checkpoint_path in (distilled_megatron_path, reference_checkpoint):
            tensors = _load_checkpoint_tensors(
                checkpoint_path / f"iter_{train_iters:07d}", include_optimizer=full_rank
            )
            if lora_rank:
                tensors = {n: v for n, v in tensors.items() if n.endswith(("lora_A", "lora_B"))}
                assert tensors, "Trained checkpoint lost the LoRA factors"
                assert any(
                    v.count_nonzero() > 0 for n, v in tensors.items() if n.endswith("lora_B")
                )
            else:
                assert any(n.startswith("optimizer") and "exp_avg" in n for n in tensors)
                for name in frozen:
                    assert torch.equal(
                        initial[name].view(torch.uint8), tensors[name].view(torch.uint8)
                    ), name
            states.append(tensors)
        resumed, uninterrupted = states
        assert resumed.keys() == uninterrupted.keys()
        for name, value in resumed.items():
            torch.testing.assert_close(value, uninterrupted[name], rtol=0, atol=0)

    # Step 3: export the distilled quantized checkpoint to a unified HF checkpoint. config.json gets
    # a quantization_config only for a quantized model, which confirms the quantizers survived QAD.
    hf_export_path = tmp_path / "qad_hf"
    export_cmd = extend_cmd_parts(
        [
            "torchrun",
            f"--nproc_per_node={num_gpus}",
            "export_quantized_megatron_to_hf.py",
        ],
        hf_model_name_or_path=hf_model_path,
        megatron_path=distilled_megatron_path,
        export_unified_hf_path=hf_export_path,
        pp_size=num_gpus,
    )
    run_example_command(export_cmd, example_path="megatron_bridge", setup_free_port=True)
    quant_config = json.loads((hf_export_path / "config.json").read_text())["quantization_config"]
    if is_vlm:
        # A VLM's language-model-only QAD checkpoint holds no vision tower: Megatron-Bridge still
        # writes the export (ModelOpt's exporter would add hf_quant_config.json), with the HF tower.
        assert not (hf_export_path / "hf_quant_config.json").exists()
    if lora_rank:
        assert not (hf_export_path / "adapter_config.json").exists()
        index = json.loads((hf_export_path / "model.safetensors.index.json").read_text())
        assert not any("lora_" in key for key in index["weight_map"])
        assert quant_config["quant_algo"] == "NVFP4"
    # A quantized export writes routed experts one per expert while the BF16 reference packs
    # them, so both sides of that expansion differ from the reference.
    text_config = json.loads((hf_model_path / "config.json").read_text())
    is_moe = bool(text_config.get("text_config", text_config).get("num_experts"))
    # QAD trains the student, so language-model weights drift from the reference; the vision
    # tower is never trained and must still come through byte for byte.
    assert_exported_checkpoint_matches(
        hf_export_path,
        hf_model_path,
        check_values=False,
        allow_missing=("mlp.experts.gate_up_proj", "mlp.experts.down_proj") if is_moe else (),
        allow_unexpected=("mlp.experts.",) if is_moe else (),
        bit_exact_prefixes=("model.visual.",) if is_vlm else (),
    )
    if is_moe:
        # allow_unexpected waives the expert names wholesale; this re-tightens it.
        assert_per_expert_experts_complete(hf_export_path)

    # Step 4: export for vLLM fake-quant evaluation (test_quantize_export.py covers the rest).
    # Only QAD saves a VLM's language model alone; the export must still carry the vision tower.
    # Full-rank checkpoints retain activation-gradient wrappers through merge_quant_lora;
    # cover both unified export above and fold_weight in the fake-quant exporter here.
    if is_vlm or full_rank:
        fakequant_path = tmp_path / "qad_vllm_fakequant"
        fakequant_cmd = extend_cmd_parts(
            [
                "torchrun",
                f"--nproc_per_node={num_gpus}",
                "export_quantized_megatron_to_hf.py",
                "--vllm_fakequant_export",
            ],
            hf_model_name_or_path=hf_model_path,
            megatron_path=distilled_megatron_path,
            export_unified_hf_path=fakequant_path,
            tp_size=num_gpus,
        )
        run_example_command(fakequant_cmd, example_path="megatron_bridge", setup_free_port=True)
        assert_exported_checkpoint_matches(
            fakequant_path,
            hf_model_path,
            check_values=False,
            bit_exact_prefixes=("model.visual.",) if is_vlm else (),
        )
        recipe = yaml.safe_load((fakequant_path / "quant_recipe.yaml").read_text())
        state = torch.load(fakequant_path / "quantizer_state.pth", weights_only=True)
        if not is_vlm:  # the VLM quantizes no KV cache
            assert any(name.endswith("k_bmm_quantizer") for name in recipe["quantizers"])
        assert {key.rpartition(".")[0] for key in state} <= recipe["quantizers"].keys()
