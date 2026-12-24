#!/usr/bin/env python3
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

"""Thin adapter to NeMo RL's native quantization-aware on-policy distillation."""

import argparse
import hashlib
import os
import runpy
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def prompt_only_processor(datum_dict, task_data_spec, tokenizer, max_seq_length, idx):
    """Render all prompt turns without introducing a reference assistant target."""
    messages = datum_dict["messages"]
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("Prepared prompts must end with a user turn")
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    tokens = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    if max_seq_length is not None and len(tokens) >= max_seq_length:
        raise ValueError("Prompt exceeds data.max_input_seq_length; prepare shorter data")
    # As in the native math processor, the rendered conversation is one prompt
    # chunk. Native distillation trains only newly generated assistant tokens.
    return {
        "message_log": [{"role": "user", "content": rendered, "token_ids": tokens}],
        "length": len(tokens),
        "extra_env_info": {"ground_truth": ""},
        "loss_multiplier": 1.0,
        "idx": idx,
        "task_name": datum_dict["task_name"],
    }


def check_learning_path(cfg):
    policy, teacher = cfg["policy"], cfg["teacher"]
    generation = policy["generation"]
    for role in (policy, teacher):
        if role.get("logprob_chunk_size") and not role["megatron_cfg"].get("defer_fp32_logits"):
            raise ValueError("Chunked log-probabilities require defer_fp32_logits for both roles")
    if not policy["quant_cfg"]:
        raise ValueError("The student must use the embedded ModelOpt recipe")
    if not policy.get("pretrained_checkpoint") or policy["quant_calib_size"] != 0:
        raise ValueError("Prepare a PTQ student checkpoint first; training must skip calibration")
    if generation.get("real_quant"):
        from nemo_rl.modelopt.utils import validate_real_quant_policy_config

        validate_real_quant_policy_config(policy)
    elif generation.get("quant_cfg") != policy["quant_cfg"]:
        raise ValueError("Student training and QDQ rollout quantization must match")
    if teacher.get("quant_cfg") or teacher["precision"] != "bfloat16":
        raise ValueError("This example requires a frozen, unquantized BF16 teacher")
    if generation["backend"] != "vllm":
        raise ValueError("This example requires the native vLLM rollout backend")
    if (
        generation["vllm_cfg"]["enforce_eager"] is not False
        or generation.get("vllm_kwargs", {}).get("enforce_eager", False) is not False
    ):
        raise ValueError("Rollout CUDA graphs must remain enabled; eager is not a fallback")
    compilation = generation.get("vllm_kwargs", {}).get("compilation_config", {})
    if (
        compilation.get("backend") != "inductor"
        or compilation.get("mode") != "VLLM_COMPILE"
        or compilation.get("cudagraph_mode") != "FULL_AND_PIECEWISE"
    ):
        raise ValueError("Keep Inductor/VLLM_COMPILE and FULL_AND_PIECEWISE CUDA graphs")
    if not policy["megatron_cfg"]["enabled"]:
        raise ValueError("The native ModelOpt Megatron policy worker is required")
    if cfg["data"]["default"]["processor"] != "qaopd_prompt_only":
        raise ValueError("Use the prompt-only processor to preserve conversation history")
    if not cfg["checkpointing"]["enabled"] or not cfg["checkpointing"]["save_optimizer"]:
        raise ValueError("Keep native checkpointing and optimizer state enabled")
    expected_batch = (
        cfg["distillation"]["num_prompts_per_step"]
        * cfg["distillation"]["num_generations_per_prompt"]
    )
    if policy["train_global_batch_size"] != expected_batch:
        raise ValueError("Global batch must equal prompts/step times responses/prompt")


def config_path(directory, name, contents):
    """Name a generated configuration by its content for reproducible resume."""
    return directory / f"{name}-{hashlib.sha256(contents.encode()).hexdigest()}.yaml"


def write_config(directory, name, contents):
    """Keep generated native inputs immutable and reusable across native resume."""
    path = config_path(directory, name, contents)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(contents)
        try:
            # A hard link publishes the complete file without replacing a concurrent writer.
            os.link(staged, path)
        except FileExistsError:
            if path.read_text() != contents:
                raise ValueError(f"Generated configuration changed: {path}") from None
    return path


def prepare_ptq(cfg, ptq, quant_config):
    """Calibrate with ModelOpt and save trainable weights using Megatron Bridge."""
    # PTQ runs in the optional Megatron worker environment under torchrun.
    import torch
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
    from transformers import set_seed

    import modelopt.torch.quantization as mtq
    from modelopt.torch.utils import distributed as dist
    from modelopt.torch.utils.plugins.mbridge import get_language_model, load_mbridge_model_from_hf
    from modelopt.torch.utils.plugins.megatron_calibration import (
        get_megatron_calibration_forward_loop,
    )

    dist.setup()
    try:
        bridge, _, model, unwrapped_model, tokenizer = load_mbridge_model_from_hf(
            hf_model_name_or_path=cfg["policy"]["model_name"],
            trust_remote_code=cfg["policy"]["tokenizer"].get("trust_remote_code", False),
            provider_overrides={**ptq["model_overrides"], "pipeline_dtype": torch.bfloat16},
            moe_grouped_gemm=None,
        )
        seed = cfg["distillation"]["seed"]
        set_seed(seed)
        model_parallel_cuda_manual_seed(seed)
        language_model, _ = get_language_model(unwrapped_model)
        calibrate = get_megatron_calibration_forward_loop(
            tokenizer,
            dataset_name=ptq["calibration_data"],
            num_samples=ptq["num_samples"],
            batch_size=ptq["batch_size"],
            seq_length=ptq["sequence_length"],
            apply_chat_template=False,
            pack=True,
        )
        # Text calibration bypasses the VLM's media processing. Quantization and
        # checkpointing still use the full model, including protected BF16 modules.
        with torch.no_grad():
            mtq.quantize(unwrapped_model, quant_config, lambda _: calibrate(language_model))
        bridge.save_megatron_model(
            model,
            ptq["checkpoint_dir"],
            hf_tokenizer_path=cfg["policy"]["model_name"],
        )
    except BaseException:
        dist.abort()
    finally:
        dist.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nemo-rl-home", type=Path, default=os.environ.get("NEMO_RL_HOME"))
    parser.add_argument("--config", type=Path, required=True, help="Model recipe YAML path")
    parser.add_argument(
        "--prepare-ptq",
        action="store_true",
        help="Generate the native PTQ student checkpoint under torchrun before training",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the native configuration on CPU without starting training",
    )
    args, overrides = parser.parse_known_args()
    if args.nemo_rl_home is None:
        parser.error("Set NEMO_RL_HOME to the NeMo RL source checkout")
    source = args.nemo_rl_home.resolve()
    config = args.config.resolve()
    os.environ["NEMO_RL_HOME"] = str(source)
    for key, default in (
        ("QAOPD_DATA_DIR", HERE / "data"),
        ("QAOPD_OUTPUT_DIR", HERE / "output"),
        ("QAOPD_MODEL", HERE / "models/student"),
        ("QAOPD_PTQ_CHECKPOINT", HERE / "models/student-ptq"),
    ):
        os.environ[key] = str(Path(os.environ.get(key, default)).resolve())
    sys.path.insert(0, str(source))
    # Defer runtime imports so --help works without the optional NeMo RL stack.
    from nemo_rl.utils.config import (
        load_config,
        parse_hydra_overrides,
        register_omegaconf_resolvers,
    )
    from nemo_rl.utils.outdated_config_checks import check_outdated_config
    from omegaconf import OmegaConf, open_dict

    register_omegaconf_resolvers()
    cfg = parse_hydra_overrides(load_config(config), overrides)
    ptq = OmegaConf.to_container(cfg.ptq, resolve=True)
    for key in ("num_samples", "batch_size", "sequence_length"):
        if not isinstance(ptq[key], int) or isinstance(ptq[key], bool) or ptq[key] < 1:
            parser.error(f"ptq.{key} must be a positive integer")
    if cfg.policy.generation.real_quant and any(
        rule.quantizer_name.endswith("_bmm_quantizer") and rule.get("enable", True)
        for rule in cfg.quantization_recipe.quantize.quant_cfg
    ):
        parser.error("Native real export cannot carry attention BMM quantizers; keep them disabled")
    if cfg.policy.quant_cfg != "embedded" or cfg.policy.generation.quant_cfg is not None:
        parser.error("Edit quantization_recipe; the entrypoint supplies native quant_cfg paths")
    # Native workers require a recipe path; derive it from the embedded YAML.
    recipe = OmegaConf.to_yaml(cfg.quantization_recipe, resolve=True)
    if args.prepare_ptq:
        # ModelOpt's optional Megatron dependencies live in the PTQ worker environment.
        from modelopt.recipe import load_recipe

        with tempfile.TemporaryDirectory() as temporary:
            recipe_file = Path(temporary) / "quantization.yaml"
            recipe_file.write_text(recipe)
            quant_config = load_recipe(recipe_file).quantize.model_dump()
    with open_dict(cfg):
        del cfg.quantization_recipe
        del cfg.ptq
    generated = Path(os.environ["QAOPD_OUTPUT_DIR"]) / "config"
    quant_path = config_path(generated, "quantization", recipe)
    cfg.policy.quant_cfg = str(quant_path)
    if not cfg.policy.generation.real_quant:
        cfg.policy.generation.quant_cfg = str(quant_path)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    check_outdated_config(resolved)
    check_learning_path(resolved)
    # The native training schema imports optional Ray/Megatron dependencies.
    from nemo_rl.algorithms.distillation import MasterConfig

    MasterConfig.model_validate(resolved)
    if args.validate_only:
        print("PASS: native MasterConfig; no Ray or GPU execution")
        return
    if args.prepare_ptq:
        if not Path(ptq["calibration_data"]).is_file():
            parser.error("Prepare ptq.calibration_data first")
        if Path(ptq["checkpoint_dir"]).exists():
            parser.error("PTQ output already exists; choose a new QAOPD_PTQ_CHECKPOINT directory")
        if not Path(resolved["policy"]["model_name"]).is_dir():
            parser.error("Stage the BF16 student model before PTQ")
        prepare_ptq(resolved, ptq, quant_config)
        return
    checkpoint = Path(resolved["policy"]["pretrained_checkpoint"]["path"])
    if (
        not (checkpoint / "run_config.yaml").is_file()
        or not (checkpoint / "modelopt_state").is_dir()
    ):
        parser.error("Prepare the native PTQ checkpoint first with --prepare-ptq")
    data_path = Path(resolved["data"]["train"]["data_path"])
    if not data_path.is_file():
        parser.error(f"Prepare data first: missing {data_path}")
    for role in ("policy", "teacher"):
        if not Path(resolved[role]["model_name"]).is_dir():
            parser.error(f"Stage the {role} model snapshot at {resolved[role]['model_name']}")
    write_config(generated, "quantization", recipe)
    # The registry is available only in the optional NeMo RL runtime.
    from nemo_rl.data.processors import register_processor

    register_processor("qaopd_prompt_only", prompt_only_processor)
    os.chdir(source)
    entry = source / "examples/run_distillation.py"
    native_config = write_config(generated, "native", OmegaConf.to_yaml(resolved, resolve=True))
    sys.argv = [str(entry), "--config", str(native_config)]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
