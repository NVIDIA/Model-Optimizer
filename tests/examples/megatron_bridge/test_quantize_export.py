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
"""Tests for quantize.py and export_quantized_megatron_to_hf.py scripts."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from _test_utils.doc_tests.cli import readme_command
from _test_utils.examples.run_command import extend_cmd_parts, run_example_command
from _test_utils.torch.export.unified_checkpoint import (
    assert_exported_checkpoint_matches,
    assert_fp8_kv_cache_exported,
    load_safetensors_dir,
)
from _test_utils.torch.megatron.modelopt_state import assert_has_modelopt_state
from _test_utils.torch.transformers_models import (
    create_tiny_nemotron_h_dir,
    create_tiny_qwen3_dir,
    create_tiny_qwen3_moe_dir,
    create_tiny_qwen3vl_dir,
)
from megatron.core import dist_checkpointing

from modelopt.recipe import load_recipe

# Per-architecture export *mappings* are covered in-process by
# tests/gpu_megatron/torch/export/test_unified_export_megatron.py; these cases cover the script
# wiring (CLI, recipe, checkpoint hand-off) that only running quantize.py + the exporter exercises.
# Use a vLLM-friendly head_dim (64): the default tiny config (head_dim=2) is unsupported.
_DENSE_KWARGS = {
    "hidden_size": 128,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "intermediate_size": 256,
    "max_position_embeddings": 512,
}


def _command(script, num_gpus, options, *, snippet=None):
    if snippet is not None:
        return readme_command(
            Path(__file__).resolve().parents[3] / "examples/megatron_bridge/README.md",
            snippet,
            script,
            overrides={"nproc_per_node": num_gpus, **options},
        )
    return extend_cmd_parts(["torchrun", f"--nproc_per_node={num_gpus}", script], **options)


def test_calibrated_state_recipe_rejected_before_model_load(tmp_path):
    recipe = {
        "metadata": {"recipe_type": "ptq"},
        "quantize": load_recipe("general/ptq/gdn_state_e2m1_k128_rne_norm").quantize.model_dump(),
    }
    recipe["quantize"]["algorithm"] = "max"
    recipe["quantize"]["quant_cfg"].append(
        {"quantizer_name": "*input_quantizer", "cfg": {"num_bits": [4, 3], "axis": None}}
    )
    recipe_path = tmp_path / "calibrated_state.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))
    cmd = extend_cmd_parts(
        ["torchrun", "--nproc_per_node=1", "quantize.py"],
        hf_model_name_or_path=tmp_path / "no_model",
        export_megatron_path=tmp_path / "output",
        recipe=recipe_path,
    )
    with pytest.raises(ValueError, match="calibration loop inside linear_attention_training_phase"):
        run_example_command(cmd, example_path="megatron_bridge")


@pytest.mark.parametrize(
    (
        "create_model",
        "model_kwargs",
        "quantization_args",
        "use_readme",
        "quantize_parallelism",
        "export_parallelism",
        "fakequant_export_parallelism",
    ),
    [
        # The former README smoke reuses this test's checkpoint/export assertions.
        pytest.param(
            create_tiny_qwen3_dir,
            dict(_DENSE_KWARGS, head_dim=64),
            {},
            True,
            "tp_size",
            "pp_size",
            None,
            id="readme",
        ),
        # MoE: routed experts used to be dropped silently from the export. Calibrates with context
        # parallelism.
        (
            create_tiny_qwen3_moe_dir,
            _DENSE_KWARGS,
            {"recipe": "general/ptq/nvfp4_default-kv_fp8"},
            False,
            "cp_size",
            "pp_size",
            # Per-expert HF names, each EP rank owning some of them.
            "ep_size",
        ),
        # Dense VLM: only the language model is quantized, vision is copied through. Keeps the
        # FP8 script-to-checkpoint coverage. The full-VLM checkpoint exports through Megatron-Bridge,
        # which must still save the vision tower it restored.
        (
            create_tiny_qwen3vl_dir,
            {},
            {"quant_cfg": "fp8"},
            False,
            "tp_size",
            "pp_size",
            "tp_size",
        ),
        # Mamba hybrid + MoE with grouped-GEMM experts: exported with its experts sharded
        # across ranks (EP), resharded from the TP-quantized checkpoint. The grouped experts
        # (weight0, weight1, ...) export through Megatron-Bridge.
        (
            create_tiny_nemotron_h_dir,
            # head_dim=64: FlashAttention-4 (used by TE on sm_120) cannot compile the default head_dim=8
            {"head_dim": 64},
            {"quant_cfg": "nvfp4"},
            False,
            "tp_size",
            "ep_size",
            "pp_size",
        ),
    ],
    ids=["readme", "qwen3_moe", "qwen3vl", "nemotron_h"],
)
@pytest.mark.timeout(420)  # quantize + 2 exports in one test; 1-gpu CI exceeds the default 300s
def test_quantize_and_export(
    tmp_path: Path,
    num_gpus,
    create_model,
    model_kwargs,
    quantization_args,
    use_readme,
    quantize_parallelism,
    export_parallelism,
    fakequant_export_parallelism,
    fake_hub_checkpoint,
):
    """Quantize a tiny model and export it to a unified HF checkpoint.

    The model is passed as a Hub ID (see ``fake_hub_checkpoint``): both steps load and export from
    its local copy, and the Megatron checkpoint records the Hub ID as its tokenizer.
    """
    hf_model_path = create_model(tmp_path, with_tokenizer=True, **model_kwargs)
    model_arg = fake_hub_checkpoint.serve(
        hf_model_path, "quantize.py", "export_quantized_megatron_to_hf.py", nproc=num_gpus
    )
    megatron_path = tmp_path / "quantized_megatron"
    hf_export_path = tmp_path / "quantized_hf"

    # Step 1: quantize and save a Megatron checkpoint
    quantize_args = dict(
        hf_model_name_or_path=model_arg,
        **quantization_args,
        **{quantize_parallelism: num_gpus},
        calib_dataset_name="cnn_dailymail",
        calib_num_samples=4,
        calib_batch_size=2,
        seq_length=16,
        export_megatron_path=megatron_path,
    )
    quantize_cmd = _command(
        "quantize.py",
        num_gpus,
        quantize_args,
        snippet="bridge-quantize" if use_readme else None,
    )
    quantize_cmd.append("--skip_generate")
    run_example_command(quantize_cmd, example_path="megatron_bridge", setup_free_port=True)
    assert (megatron_path / "latest_checkpointed_iteration.txt").exists()
    assert_has_modelopt_state(megatron_path)
    for state_dir in megatron_path.rglob("modelopt_state"):
        state = dist_checkpointing.load_common_state_dict(state_dir)
        quantize_state = next(s for mode, s in state["modelopt_state_dict"] if mode == "quantize")
        assert "moe_router_weight_after_fc2" not in quantize_state["config"]
        if create_model in (create_tiny_qwen3_moe_dir, create_tiny_nemotron_h_dir):
            assert quantize_state["metadata"]["moe_router_weight_after_fc2"] is True
        else:
            assert "moe_router_weight_after_fc2" not in quantize_state["metadata"]
    if fake_hub_checkpoint.active:
        assert (
            fake_hub_checkpoint.saved_tokenizer_model(megatron_path)
            == fake_hub_checkpoint.hub_model_id
        )

    # Step 2: export to HF
    export_args = dict(
        hf_model_name_or_path=model_arg,
        megatron_path=megatron_path,
        export_unified_hf_path=hf_export_path,
        **{export_parallelism: num_gpus},
    )
    export_cmd = _command(
        "export_quantized_megatron_to_hf.py",
        num_gpus,
        export_args,
        snippet="bridge-export" if use_readme else None,
    )
    run_example_command(export_cmd, example_path="megatron_bridge", setup_free_port=True)
    # Either exporter writes the quantization config inline (Megatron-Bridge's writes no
    # hf_quant_config.json).
    assert "quantization_config" in json.loads((hf_export_path / "config.json").read_text())
    is_vlm = "vision_config" in (hf_model_path / "config.json").read_text()
    # Megatron-Bridge must have written it, not ModelOpt's exporter as fallback.
    assert not (hf_export_path / "hf_quant_config.json").exists()
    if "kv" in quantization_args.get("recipe", ""):
        assert_fp8_kv_cache_exported(hf_export_path)
    if quantization_args.get("quant_cfg") == "nvfp4":
        # Routed experts (grouped in Megatron) come out NVFP4-packed, not unquantized.
        exported = load_safetensors_dir(hf_export_path)
        experts = [k for k in exported if ".experts." in k and k.endswith(".weight")]
        assert experts, "no routed expert weights exported"
        for name in experts:
            assert exported[name].dtype == torch.uint8, name
            assert {f"{name}_scale", f"{name}_scale_2"} <= exported.keys(), name
    # Vision tower and projector (model.visual.*) come through bit-exact.
    assert_exported_checkpoint_matches(
        hf_export_path, hf_model_path, bit_exact_prefixes=("model.visual.",) if is_vlm else ()
    )
    if fake_hub_checkpoint.active:
        assert (hf_export_path / fake_hub_checkpoint.marker).exists()

    # The exported unified checkpoint should be loadable and runnable by vLLM. The deployment check below
    # is disabled because it takes too long in CI (likely because of first run)
    #
    # import vllm
    # llm = vllm.LLM(
    #     model=str(hf_export_path),
    #     tensor_parallel_size=1,
    #     enforce_eager=True,
    #     gpu_memory_utilization=0.4,
    #     max_model_len=128,
    #     dtype="bfloat16",
    # )
    # outputs = llm.generate(["Hello!"], vllm.SamplingParams(max_tokens=4))
    # assert outputs and outputs[0].outputs and outputs[0].outputs[0].text

    if fakequant_export_parallelism is None:
        # This case ends at the unified export; the other cases also check fake-quant sidecars.
        return

    # Step 3: export folded weights + quantizer sidecars through Megatron-Bridge for vLLM fake quant
    fakequant_path = tmp_path / "vllm_fakequant"
    fakequant_cmd = extend_cmd_parts(
        [
            "torchrun",
            f"--nproc_per_node={num_gpus}",
            "export_quantized_megatron_to_hf.py",
            "--vllm_fakequant_export",
        ],
        hf_model_name_or_path=model_arg,
        megatron_path=megatron_path,
        export_unified_hf_path=fakequant_path,
        **{fakequant_export_parallelism: num_gpus},
    )
    run_example_command(fakequant_cmd, example_path="megatron_bridge", setup_free_port=True)
    assert_exported_checkpoint_matches(
        fakequant_path,
        hf_model_path,
        check_values=False,
        bit_exact_prefixes=("model.visual.",) if is_vlm else (),
    )
    assert not any("quantizer" in name for name in load_safetensors_dir(fakequant_path))
    recipe = yaml.safe_load((fakequant_path / "quant_recipe.yaml").read_text())
    quantizers = recipe["quantizers"]
    state = torch.load(fakequant_path / "quantizer_state.pth", weights_only=True)
    if "kv" in quantization_args.get("recipe", ""):
        assert any(name.endswith("k_bmm_quantizer") for name in quantizers)
    assert {key.rpartition(".")[0] for key in state} <= quantizers.keys()


@pytest.mark.timeout(420)
def test_bridge_export_matches_modelopt_exporter(tmp_path: Path, num_gpus):
    """The CLI's Megatron-Bridge export at TP=num_gpus matches ModelOpt's exporter bit for bit."""
    hf_model_path, model = create_tiny_qwen3_dir(
        tmp_path, with_tokenizer=True, return_model=True, **dict(_DENSE_KWARGS, head_dim=64)
    )
    # K and V ranges apart and above the FP8 KV-cache scales' clamp to 1, so the scales differ.
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.k_norm.weight.mul_(1000)
            layer.self_attn.v_proj.weight.mul_(10000)
    model.save_pretrained(hf_model_path)
    megatron_path = tmp_path / "quantized_megatron"
    quantize_cmd = _command(
        "quantize.py",
        num_gpus,
        {
            "hf_model_name_or_path": hf_model_path,
            "recipe": "general/ptq/nvfp4_default-kv_fp8",
            "tp_size": num_gpus,
            "calib_dataset_name": "cnn_dailymail",
            "calib_num_samples": 4,
            "calib_batch_size": 2,
            "seq_length": 16,
            "export_megatron_path": megatron_path,
        },
    )
    quantize_cmd.append("--skip_generate")
    run_example_command(quantize_cmd, example_path="megatron_bridge", setup_free_port=True)

    exports = {}
    for name, options, flags in [
        ("bridge", {"tp_size": num_gpus}, []),
        ("modelopt", {"pp_size": num_gpus}, ["--modelopt_megatron_exporter"]),
    ]:
        exports[name] = tmp_path / f"hf_{name}"
        export_cmd = _command(
            "export_quantized_megatron_to_hf.py",
            num_gpus,
            {
                "hf_model_name_or_path": hf_model_path,
                "megatron_path": megatron_path,
                "export_unified_hf_path": exports[name],
                **options,
            },
        )
        export_cmd.extend(flags)
        run_example_command(export_cmd, example_path="megatron_bridge", setup_free_port=True)
    # Only ModelOpt's exporter writes the sidecar: its absence shows the export reached Megatron-Bridge.
    assert not (exports["bridge"] / "hf_quant_config.json").exists()
    assert (exports["modelopt"] / "hf_quant_config.json").exists()

    bridge, modelopt = (load_safetensors_dir(exports[name]) for name in ("bridge", "modelopt"))
    assert bridge.keys() == modelopt.keys()
    packed = [name for name in bridge if name.endswith(".weight_scale")]
    assert packed, "no NVFP4-packed weights exported"
    for name in packed:
        weight = name.removesuffix("_scale")
        assert bridge[weight].dtype == torch.uint8
        assert {f"{weight}_scale_2", name.replace("weight_scale", "input_scale")} <= bridge.keys()
    # The KV-cache scales, unclamped and K apart from V, checked bit for bit below.
    k_scales = [name for name in bridge if name.endswith(".k_scale")]
    assert len(k_scales) == _DENSE_KWARGS["num_hidden_layers"]
    for name in k_scales:
        k_scale, v_scale = bridge[name], bridge[name.replace(".k_scale", ".v_scale")]
        assert 1 < k_scale < v_scale, name
    for name, tensor in bridge.items():
        expected = modelopt[name]
        if name.endswith(("k_scale", "v_scale")):  # Megatron-Bridge writes scalars, ModelOpt [1]
            expected = expected.reshape(())
        assert tensor.dtype == expected.dtype and tensor.shape == expected.shape, name
        bits = (lambda t: t.view(torch.uint8)) if tensor.element_size() == 1 else (lambda t: t)
        assert torch.equal(bits(tensor), bits(expected)), name
    configs = [
        json.loads((exports[name] / "config.json").read_text())["quantization_config"]
        for name in ("bridge", "modelopt")
    ]
    assert configs[0]["quant_algo"] == configs[1]["quant_algo"] == "NVFP4"
    assert configs[0]["kv_cache_scheme"] == configs[1]["kv_cache_scheme"]
