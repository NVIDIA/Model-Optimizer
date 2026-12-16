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

"""Run online QAD on native Megatron-LM torch_dist checkpoints."""

import argparse
import math
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import torch
from megatron.core import dist_checkpointing
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig
from megatron.post_training.checkpointing import has_modelopt_state
from megatron.training.api import pretrain
from megatron.training.checkpointing import checkpoint_exists, get_load_checkpoint_path
from megatron.training.config import (
    CheckpointConfig,
    DataConfig,
    LoggerConfig,
    PretrainConfigContainer,
    RNGConfig,
    SchedulerConfig,
    TokenizerConfig,
    TrainingConfig,
    ValidationConfig,
)
from megatron.training.config.instantiate_utils import instantiate
from megatron.training.forward_steps.llm_step import distillation_forward_step
from megatron.training.models.distillation import DistillationConfig
from megatron.training.models.gpt import GPTModelConfig
from megatron.training.models.hybrid import HybridModelConfig
from megatron.training.models.transforms import ModelTransformConfig
from megatron.training.utils.checkpoint_utils import (
    get_checkpoint_run_config_filename,
    read_run_config,
)
from megatron.training.vocab_utils import model_vocab_size
from transformers import AutoTokenizer

_FORWARD_STEP = "megatron.training.forward_steps.llm_step:distillation_forward_step"


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse options for a fresh PTQ warm start or a QAD training resume."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--student_megatron_path", help="Native torch_dist PTQ checkpoint root")
    source.add_argument(
        "--resume", action="store_true", help="Resume QAD from the output directory"
    )
    parser.add_argument(
        "--teacher_megatron_path", help="Native torch_dist floating-point teacher root"
    )
    parser.add_argument(
        "--output_dir", type=Path, required=True, help="Training and checkpoint directory"
    )
    data = parser.add_mutually_exclusive_group()
    data.add_argument(
        "--data_paths", nargs="+", help="Native indexed dataset paths or weighted blend"
    )
    data.add_argument(
        "--use_mock_data", action="store_true", default=None, help="Use synthetic data"
    )
    parser.add_argument(
        "--tokenizer_model", help="Hugging Face tokenizer if unavailable in checkpoint"
    )
    parser.add_argument("--trust_remote_code", action="store_true", default=None)
    parser.add_argument("--data_path_to_cache")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seq_length", type=int)
    parser.add_argument("--mbs", type=int)
    parser.add_argument("--gbs", type=int)
    parser.add_argument("--train_iters", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--min_lr", type=float)
    parser.add_argument("--lr_warmup_iters", type=int)
    parser.add_argument("--save_interval", type=int)
    parser.add_argument(
        "--exit_interval", type=int, help="Save and exit at a multiple of this step"
    )
    parser.add_argument("--log_interval", type=int)
    parser.add_argument("--eval_interval", type=int)
    parser.add_argument("--eval_iters", type=int)
    parser.add_argument("--kd_loss_alpha", type=float)
    parser.add_argument("--logit_kl_top_k", type=int)
    parser.add_argument("--logit_kl_top_p", type=float)
    parser.add_argument("--logit_kl_top_p_min_k", type=int)

    args = parser.parse_args(argv)
    for name in ("save_interval", "exit_interval", "log_interval", "eval_interval"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name} must be positive")
    if args.resume:
        resume_fields = {"output_dir", "resume", "exit_interval"}
        overrides = [
            key
            for key, value in vars(args).items()
            if key not in resume_fields and value is not None
        ]
        if overrides:
            parser.error(
                "--resume reuses the saved run settings. Remove "
                + ", ".join(f"--{key}" for key in overrides)
            )
    else:
        if not args.teacher_megatron_path or args.train_iters is None:
            parser.error("a PTQ warm start requires --teacher_megatron_path and --train_iters")
        if not (args.data_paths or args.use_mock_data):
            parser.error("a PTQ warm start requires --data_paths or --use_mock_data")
    return args


def _checkpoint_iteration(root: str, policy: CheckpointConfig) -> Path:
    if not checkpoint_exists(root):
        raise FileNotFoundError(f"No Megatron checkpoint tracker found in {root}")
    iteration = Path(get_load_checkpoint_path(root, policy))
    if not dist_checkpointing.check_is_distributed_checkpoint(str(iteration)):
        raise ValueError(f"Expected a Megatron torch_dist checkpoint at {iteration}")
    return iteration


def _load_checkpoint_config(iteration: Path) -> dict:
    return read_run_config(get_checkpoint_run_config_filename(str(iteration)))


def _checkpoint_tokenizer(iteration: Path, metadata: dict) -> TokenizerConfig:
    tokenizer = instantiate(metadata["tokenizer"]) if "tokenizer" in metadata else TokenizerConfig()
    if (
        tokenizer.tokenizer_type == "HuggingFaceTokenizer"
        and (iteration / "tokenizer" / "tokenizer_config.json").is_file()
    ):
        tokenizer.tokenizer_model = str(iteration / "tokenizer")
    return tokenizer


def _text_model(iteration: Path, metadata: dict) -> GPTModelConfig | HybridModelConfig:
    model_config = metadata["model"]
    if model_config["_target_"].startswith("megatron.bridge."):
        # Embedded AutoBridge configs have model-specific checkpoint deserializers.
        from megatron.bridge.conversion.checkpoint import load_model_config

        model, _ = load_model_config(iteration)
    else:
        model = instantiate(model_config)
    if (
        not isinstance(model, (GPTModelConfig, HybridModelConfig))
        or getattr(model, "vision_config", None) is not None
    ):
        raise ValueError("Online QAD requires a native GPT or Hybrid text model")
    if model.vocab_size is None:
        raise ValueError(f"The model vocabulary size is missing from {iteration}")
    return model


def _vocab_width(model: GPTModelConfig | HybridModelConfig) -> int:
    return model_vocab_size(
        model.vocab_size,
        should_pad_vocab=model.should_pad_vocab,
        make_vocab_size_divisible_by=model.make_vocab_size_divisible_by,
        tensor_model_parallel_size=model.transformer.tensor_model_parallel_size,
    )


def _configure_models(student, teacher, seq_length: int) -> None:
    student_transformer = student.transformer
    teacher_transformer = teacher.transformer
    if not 0 < seq_length <= min(student.seq_length, teacher.seq_length):
        raise ValueError("--seq_length must fit within both checkpoint model configurations")
    # The training hooks restore quantizers before the teacher is attached and before weights load.
    if student.transformations is None:
        student.transformations = ModelTransformConfig(
            default_te_spec=student_transformer.transformer_impl == "transformer_engine",
            moe_grouped_gemm=student_transformer.moe_grouped_gemm,
        )
    if student.transformations.real_quant_cfg != "None":
        raise ValueError("Online QAD requires a trainable fake-quantized student")
    student_transformer.gradient_accumulation_fusion = False
    for model in (student, teacher):
        transformer = model.transformer
        transformer.bf16 = True
        transformer.fp16 = False
        transformer.params_dtype = torch.bfloat16
        transformer.pipeline_dtype = torch.bfloat16
        transformer.cross_entropy_loss_fusion = False
        transformer.cross_entropy_fusion_impl = "native"
    # The teacher runs on the student's groups, even when imported with another layout.
    teacher_transformer.tensor_model_parallel_size = student_transformer.tensor_model_parallel_size
    teacher_transformer.context_parallel_size = student_transformer.context_parallel_size
    teacher_transformer.sequence_parallel = student_transformer.sequence_parallel
    if (
        teacher_transformer.pipeline_model_parallel_size
        != student_transformer.pipeline_model_parallel_size
    ):
        teacher_transformer.pipeline_model_parallel_size = (
            student_transformer.pipeline_model_parallel_size
        )
        teacher_transformer.num_layers_in_first_pipeline_stage = None
        teacher_transformer.num_layers_in_last_pipeline_stage = None
        teacher_transformer.pipeline_model_parallel_layout = None
    teacher_transformer.virtual_pipeline_model_parallel_size = None
    if teacher_transformer.num_moe_experts is not None:
        teacher_transformer.expert_model_parallel_size = (
            student_transformer.expert_model_parallel_size
        )
        teacher_transformer.expert_tensor_parallel_size = (
            student_transformer.expert_tensor_parallel_size
        )
    if student.vocab_size != teacher.vocab_size or _vocab_width(student) != _vocab_width(teacher):
        raise ValueError(
            "The student and teacher must have the same vocabulary size and logits width"
        )


def _warm_start(args: argparse.Namespace, checkpoint_dir: str) -> PretrainConfigContainer:
    if Path(checkpoint_dir).is_dir() and any(Path(checkpoint_dir).iterdir()):
        raise ValueError(
            "The output already contains checkpoint files. Use --resume or a new output directory."
        )
    student_path = str(Path(args.student_megatron_path).expanduser().resolve())
    teacher_path = str(Path(args.teacher_megatron_path).expanduser().resolve())
    policy = CheckpointConfig(
        save=checkpoint_dir,
        pretrained_checkpoint=student_path,
        save_interval=args.save_interval or 100,
        exit_on_missing_checkpoint=True,
    )
    student_dir = _checkpoint_iteration(student_path, policy)
    teacher_dir = _checkpoint_iteration(teacher_path, policy)
    if not has_modelopt_state(student_path, checkpoint=policy):
        raise ValueError("The PTQ student checkpoint does not contain restorable ModelOpt state")
    if has_modelopt_state(teacher_path, checkpoint=policy):
        raise ValueError(
            "The teacher must be a floating-point checkpoint without ModelOpt transforms"
        )

    student_metadata = _load_checkpoint_config(student_dir)
    teacher_metadata = _load_checkpoint_config(teacher_dir)
    student = _text_model(student_dir, student_metadata)
    teacher = _text_model(teacher_dir, teacher_metadata)
    seq_length = (
        args.seq_length
        if args.seq_length is not None
        else min(student.seq_length, teacher.seq_length, 4096)
    )
    _configure_models(student, teacher, seq_length)
    tokenizer = _checkpoint_tokenizer(student_dir, student_metadata)
    if args.tokenizer_model:
        tokenizer = TokenizerConfig(
            tokenizer_type="HuggingFaceTokenizer", tokenizer_model=args.tokenizer_model
        )
    elif tokenizer.tokenizer_type is None:
        if not args.use_mock_data:
            raise ValueError("The student checkpoint needs tokenizer metadata or --tokenizer_model")
        tokenizer = TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=student.vocab_size)
    tokenizer.trust_remote_code = bool(args.trust_remote_code)

    teacher_tokenizer = _checkpoint_tokenizer(teacher_dir, teacher_metadata)
    if (
        tokenizer.tokenizer_type == teacher_tokenizer.tokenizer_type == "HuggingFaceTokenizer"
        and tokenizer.tokenizer_model
        and teacher_tokenizer.tokenizer_model
    ):
        student_vocab, teacher_vocab = (
            AutoTokenizer.from_pretrained(
                config.tokenizer_model, trust_remote_code=tokenizer.trust_remote_code
            ).get_vocab()
            for config in (tokenizer, teacher_tokenizer)
        )
        if student_vocab != teacher_vocab:
            raise ValueError("The student and teacher must have the same token-to-ID mapping")

    lr = 1e-4 if args.lr is None else args.lr
    min_lr = lr / 10 if args.min_lr is None else args.min_lr
    if not (0 <= min_lr <= lr and math.isfinite(lr) and lr > 0):
        raise ValueError(
            "Learning rates must satisfy 0 <= --min_lr <= --lr, with a finite positive --lr"
        )
    seed = 1234 if args.seed is None else args.seed
    use_per_token_loss = student.transformer.context_parallel_size > 1
    student.transformer.calculate_per_token_loss = use_per_token_loss
    loss = {
        name: value
        for name, value in (
            ("kd_loss_alpha", args.kd_loss_alpha),
            ("logit_kl_topk", args.logit_kl_top_k),
            ("logit_kl_top_p", args.logit_kl_top_p),
            ("logit_kl_top_p_min_k", args.logit_kl_top_p_min_k),
        )
        if value is not None
    }
    return PretrainConfigContainer(
        model=student,
        checkpoint=policy,
        distillation=DistillationConfig(
            teacher_model=teacher, teacher_load=teacher_path, loss=loss
        ),
        train=TrainingConfig(
            train_iters=args.train_iters,
            micro_batch_size=args.mbs if args.mbs is not None else 1,
            global_batch_size=args.gbs if args.gbs is not None else 768,
            exit_interval=args.exit_interval,
        ),
        data=DataConfig(
            dataset=GPTDatasetConfig(
                random_seed=seed,
                sequence_length=seq_length,
                blend=get_blend_from_list(args.data_paths),
                path_to_cache=args.data_path_to_cache,
                split="99,1,0",
                reset_position_ids=False,
                reset_attention_mask=False,
                eod_mask_loss=False,
            )
        ),
        tokenizer=tokenizer,
        rng=RNGConfig(seed=seed),
        optimizer=OptimizerConfig(
            optimizer="adam", lr=lr, min_lr=min_lr, bf16=True, use_distributed_optimizer=True
        ),
        scheduler=SchedulerConfig(
            lr_decay_style="cosine",
            lr_decay_iters=args.train_iters,
            lr_warmup_iters=args.lr_warmup_iters if args.lr_warmup_iters is not None else 0,
        ),
        ddp=DistributedDataParallelConfig(grad_reduce_in_fp32=True, check_for_nan_in_grad=True),
        logger=LoggerConfig(log_interval=args.log_interval or 10, enable_one_logger=False),
        validation=ValidationConfig(
            eval_interval=args.eval_interval or 100,
            eval_iters=args.eval_iters if args.eval_iters is not None else 0,
        ),
        forward_step=_FORWARD_STEP,
    )


def _resume(args: argparse.Namespace, checkpoint_dir: str) -> PretrainConfigContainer:
    iteration = _checkpoint_iteration(checkpoint_dir, CheckpointConfig())
    saved = _load_checkpoint_config(iteration)
    # A PTQ checkpoint can carry quantizers but has no training state to resume.
    if saved.get("forward_step") != _FORWARD_STEP or not saved.get("distillation"):
        raise ValueError("The output does not contain an online QAD training checkpoint")
    model_configs = (saved["model"], saved["distillation"]["teacher_model"])
    if any(model["_target_"].startswith("megatron.bridge.") for model in model_configs):
        # The embedded package registers its config targets when imported.
        import_module("megatron.bridge")
    config = PretrainConfigContainer.from_dict(saved)
    config.checkpoint = replace(
        config.checkpoint,
        load=checkpoint_dir,
        save=checkpoint_dir,
        pretrained_checkpoint=None,
        finetune=False,
        load_optim=True,
        load_rng=True,
        exit_on_missing_checkpoint=True,
    )
    if not has_modelopt_state(checkpoint_dir, checkpoint=config.checkpoint):
        raise ValueError("The QAD checkpoint does not contain restorable student ModelOpt state")
    config.tokenizer = _checkpoint_tokenizer(iteration, saved)
    config.train.exit_interval = args.exit_interval
    return config


def main(args: argparse.Namespace) -> None:
    """Build the native run configuration and enter Megatron-LM training."""
    checkpoint_dir = str(args.output_dir.resolve() / "checkpoints")
    config = _resume(args, checkpoint_dir) if args.resume else _warm_start(args, checkpoint_dir)
    # Config-only training finalizes the student. Converted teachers also have deferred settings.
    config.distillation.teacher_model.finalize()
    pretrain(config, distillation_forward_step)


if __name__ == "__main__":
    main(get_args())
