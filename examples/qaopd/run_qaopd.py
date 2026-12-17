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
    try:
        with path.open("x") as stream:
            stream.write(contents)
    except FileExistsError:
        if path.read_text() != contents:
            raise ValueError(f"Generated configuration changed: {path}") from None
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nemo-rl-home", type=Path, default=os.environ.get("NEMO_RL_HOME"))
    parser.add_argument("--config", type=Path, required=True, help="Model recipe YAML path")
    parser.add_argument(
        "--text-only-calibration",
        action="store_true",
        help="Opt in to ModelOpt's no-media mask for text-only calibration",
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
    if args.text_only_calibration:
        with open_dict(cfg.policy.megatron_cfg):
            cfg.policy.megatron_cfg.quant_calib_text_only = True
    if cfg.policy.generation.real_quant and any(
        rule.quantizer_name.endswith("_bmm_quantizer") and rule.get("enable", True)
        for rule in cfg.quantization_recipe.quantize.quant_cfg
    ):
        parser.error("Native real export cannot carry attention BMM quantizers; keep them disabled")
    if cfg.policy.quant_cfg != "embedded" or cfg.policy.generation.quant_cfg is not None:
        parser.error("Edit quantization_recipe; the entrypoint supplies native quant_cfg paths")
    # Native workers require a recipe path; derive it from the embedded YAML.
    recipe = OmegaConf.to_yaml(cfg.quantization_recipe, resolve=True)
    with open_dict(cfg):
        del cfg.quantization_recipe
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
    if resolved["policy"]["megatron_cfg"].get("quant_calib_text_only"):
        from nemo_rl.models.policy import MegatronConfig

        if "quant_calib_text_only" not in MegatronConfig.__annotations__:
            parser.error(
                "NeMo RL lacks policy.megatron_cfg.quant_calib_text_only; use the companion native "
                "source fix described in the model recipe README"
            )
    if args.validate_only:
        print("PASS: native MasterConfig.model_validate; no Ray or GPU training")
        return
    for path in (resolved["data"]["train"]["data_path"], resolved["policy"]["quant_calib_data"]):
        if not Path(path).is_file():
            parser.error(f"Prepare data first: missing {path}")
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
