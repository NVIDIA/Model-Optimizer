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
"""Distillation script for Megatron-Bridge.

Loads student and teacher models directly from HuggingFace checkpoints (local or remote) and saves the distilled model
to `<output_dir>/checkpoints` in megatron distributed checkpoint or HuggingFace format.

See `README.md` in this directory for example usage and data preparation instructions.
"""

import argparse
import contextlib
import inspect
import os
from pathlib import Path

import torch
from export_distilled_megatron_to_hf import export_llm_to_hf, save_vlm_to_hf
from megatron.bridge import AutoBridge
from megatron.bridge.models.distillation_provider import convert_to_distillation_provider
from megatron.bridge.recipes.utils.optimizer_utils import (
    distributed_fused_adam_with_cosine_annealing,
)
from megatron.bridge.training import gpt_step
from megatron.bridge.training.callbacks import Callback
from megatron.bridge.training.config import (
    CheckpointConfig,
    ConfigContainer,
    FinetuningDatasetConfig,
    GPTDatasetConfig,
    LoggerConfig,
    MockGPTDatasetConfig,
    RNGConfig,
    TokenizerConfig,
    TrainingConfig,
    ValidationConfig,
)
from megatron.bridge.training.distill import distill
from megatron.bridge.training.post_training.checkpointing import has_modelopt_state
from megatron.bridge.training.post_training.distillation import ModelOptDistillConfig
from megatron.bridge.utils.vocab_utils import calculate_padded_vocab_size
from trainable_params import configure_trainable_parameters

try:
    from megatron.bridge.data.builders import DirectHFSFTDatasetConfig
    from megatron.bridge.data.sft_processing import ChatSFTPreprocessingConfig
    from megatron.bridge.data.sources import HFDatasetSourceConfig

    HAS_DIRECT_HF_SFT = True
except ImportError:
    HAS_DIRECT_HF_SFT = False
from megatron.core import parallel_state
from megatron.core.datasets.gpt_dataset import GPTDataset
from megatron.core.datasets.indexed_dataset import IndexedDataset
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.utils import unwrap_model
from mlflow_utils import (
    NON_PARAMS,
    add_mlflow_args,
    checkpoint_marker,
    checkpoint_name,
    distill_run,
    logger_kwargs,
    record_checkpoint_provenance,
    resolve_mlflow_args,
)
from transformers import AutoTokenizer

import modelopt.torch.distill as mtd
import modelopt.torch.quantization as mtq
import modelopt.torch.utils.distributed as dist
from modelopt.recipe import ModelOptPTQRecipe, load_recipe
from modelopt.torch.export import ensure_local_checkpoint
from modelopt.torch.opt.conversion import ModeloptStateManager
from modelopt.torch.utils import print_args, print_rank_0, warn_rank_0
from modelopt.torch.utils.mlflow import Tool, masked_args
from modelopt.torch.utils.plugins.mbridge import (
    is_vlm_config,
    load_modelopt_megatron_checkpoint,
    resolve_megatron_moe_layout,
    set_moe_expert_layout,
    use_moe_grouped_gemm,
)

with contextlib.suppress(ModuleNotFoundError):
    import modelopt.torch.puzzletron.plugins.mbridge  # noqa: F401


DISTILL = Tool(
    name="megatron_bridge_distill",
    tracks=(
        "Track this run on an MLflow server, uploading the command and the run log, and "
        "writing .experiment.json into <output_dir>/checkpoints. Megatron-Bridge logs the "
        "training metrics and the resolved config into the same run."
    ),
    variant_help="the student Megatron checkpoint's directory name, or bf16 without one",
    variant=lambda args: (
        checkpoint_name(args.student_megatron_path) if args.student_megatron_path else "bf16"
    ),
    model=lambda args: args.student_hf_path,
    # None for --validate_only: the run writes no checkpoint to tag or point at.
    checkpoint=lambda args: (
        None if args.validate_only else str(Path(args.output_dir) / "checkpoints")
    ),
    source=lambda args: args.student_megatron_path or args.student_hf_path,
    # Megatron-Bridge saves it, so record_checkpoint_provenance settles the pointer: only it
    # can tell a checkpoint this run saved from the one it resumed from.
    settles_pointer=False,
    non_params=NON_PARAMS,
)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _hf_source(spec: str) -> "HFDatasetSourceConfig":
    """``<file>.json[l]`` -> local chat jsonl; otherwise ``<hub_id>[:<split>]`` (split defaults to train)."""
    if spec.endswith((".json", ".jsonl")):
        return HFDatasetSourceConfig(
            path_or_dataset="json", split="train", load_kwargs={"data_files": spec}
        )
    dataset, _, split = spec.partition(":")
    return HFDatasetSourceConfig(path_or_dataset=dataset, split=split or "train")


def get_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Distillation for Megatron-Bridge.")
    # Model arguments (HF teacher, HF or Megatron student)
    parser.add_argument(
        "--student_hf_path",
        type=str,
        required=True,
        help="HuggingFace model name or path for the student (e.g. Qwen/Qwen3-0.6B)",
    )
    parser.add_argument(
        "--teacher_hf_path",
        type=str,
        required=True,
        help="HuggingFace model name or path for the teacher (e.g. Qwen/Qwen3-8B)",
    )
    parser.add_argument("--trust_remote_code", action="store_true", help="Trust remote code")
    parser.add_argument(
        "--no_moe_grouped_gemm",
        action="store_true",
        help=(
            "Force SequentialMLP for MoE experts instead of the fused TEGroupedMLP (grouped GEMM). "
            "A quantized student must match the expert layout saved in its checkpoint."
        ),
    )
    parser.add_argument(
        "--student_megatron_path",
        type=str,
        default=None,
        help=(
            "Path to a Megatron checkpoint to initialize the student weights from, instead of the HuggingFace "
            "weights of --student_hf_path (which is still required to build the student model structure). "
            "If the checkpoint carries ModelOpt state (i.e. it is quantized), the quantizers are "
            "restored automatically, turning distillation into Quantization Aware Distillation (QAD)."
        ),
    )
    parser.add_argument(
        "--trainable_params",
        "--trainable_parameter_patterns",
        nargs="+",
        default=None,
        help="Train only distilled student parameters matching these shell-style patterns. "
        "For VLMs, names are relative to language_model; vision/projector settings are untouched. "
        "Requires --student_megatron_path with ModelOpt state, including on native resume, "
        "an adapter-free, uncompressed checkpoint, and a match for every pattern "
        "on every local model chunk.",
    )
    parser.add_argument(
        "--linear_attention_recipe",
        type=str,
        help="ModelOpt FP4 state recipe for GDN or KDA. Supply the same recipe on resume.",
    )
    parser.add_argument(
        "--prefill_tokens",
        type=_nonnegative_int,
        help="Fixed linear-attention prefix; omit with prompt-completion SFT to use context lengths.",
    )
    parser.add_argument(
        "--train_linear_attention_only",
        action="store_true",
        help="Train only GDN/KDA parameters instead of all student weights.",
    )
    parser.add_argument(
        "--teacher_serving_arithmetic",
        action="store_true",
        help="Use the student's recurrence backend for the teacher, with all quantizers disabled.",
    )
    parser.add_argument("--recompute_gdn", action="store_true", help="Recompute GDN activations.")
    parser.add_argument(
        "--decode_tokens",
        type=_positive_int,
        help="Limit the recurrent window to this many response tokens per SFT row.",
    )
    parser.add_argument(
        "--decode_window_position",
        choices=("end", "random"),
        default="end",
        help="Use the response suffix or a reproducible random window within the response.",
    )
    # Parallelism arguments
    parser.add_argument("--tp_size", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--pp_size", type=int, default=1, help="Pipeline parallel size")
    parser.add_argument("--cp_size", type=int, default=1, help="Context parallel size")
    parser.add_argument("--ep_size", type=int, default=1, help="Expert parallel size")
    parser.add_argument(
        "--num_layers_in_first_pipeline_stage",
        type=_positive_int,
        default=None,
        help="Number of decoder layers on the first pipeline stage (default: even split).",
    )
    parser.add_argument(
        "--num_layers_in_last_pipeline_stage",
        type=_positive_int,
        default=None,
        help="Number of decoder layers on the last pipeline stage (default: even split).",
    )
    parser.add_argument(
        "--dsa_kernel_backend",
        choices=["none", "tilelang", "cudnn"],
        default=None,
        help=(
            "Fused kernels for DeepSeek sparse attention (e.g. GLM-5.x). The unfused fallback "
            "builds dense [seq, seq] scores per head, which does not fit at long sequence lengths."
        ),
    )

    # Dataset arguments
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed for data shuffling and RNG state",
    )
    parser.add_argument(
        "--data_paths",
        nargs="+",
        help="List of tokenized data paths to load from (weight1 path1 weight2 path2 ...)",
    )
    parser.add_argument(
        "--document_boundaries",
        action="store_true",
        help="Pre-tokenized data only: attend within each EOD-separated document of a sequence (THD "
        "segments) instead of across the whole packed window. Needs --mbs 1 and --cp_size 1.",
    )
    parser.add_argument(
        "--data_path_to_cache", type=str, default=None, help="Path to cache the dataset indices"
    )
    parser.add_argument(
        "--use_mock_data", action="store_true", help="Use mock data instead of --data_paths"
    )
    parser.add_argument(
        "--sft",
        action="store_true",
        help="Distill on SFT data with the loss masked to the responses, instead of pre-tokenized "
        "--data_paths: prompt-completion jsonl from --sft_dataset_root, or chat data from "
        "--sft_hf_dataset.",
    )
    parser.add_argument(
        "--sft_dataset_root",
        type=str,
        default=None,
        help="Directory holding training.jsonl (and validation.jsonl when --eval_iters > 0) of "
        '{"input": <prompt>, "output": <response>} records (used with --sft). See the README for '
        "how the fields are tokenized and truncated.",
    )
    parser.add_argument(
        "--sft_hf_dataset",
        type=str,
        default=None,
        help="Chat dataset to distill on (used with --sft): a local chat '<file>.jsonl', or "
        "'<hub_id>[:<split>]' (split defaults to train). Only .json/.jsonl are read as local "
        "files; anything else is taken as a Hub id. Each conversation is rendered by the "
        "model's own chat template. Alternative to --sft_dataset_root, which expects "
        '{"input", "output"} records already preprocessed into a dataset root.',
    )
    parser.add_argument(
        "--sft_hf_validation",
        type=str,
        default=None,
        help="Validation data for --sft_hf_dataset, in the same format (required when "
        "--eval_iters > 0), e.g. '<hub_id>:test' or '<hub_id>:train[:1000]'.",
    )
    parser.add_argument(
        "--sft_loss_mode",
        type=str,
        default="assistant",
        choices=["assistant", "last_turn", "full"],
        help="Which tokens --sft_hf_dataset trains on: every assistant turn, only the final one, "
        "or the whole conversation. Multi-turn records train all of their responses under "
        "'assistant'.",
    )
    parser.add_argument(
        "--sft_in_batch_packing",
        action="store_true",
        help="Pack each micro-batch's --sft_hf_dataset conversations into one THD sequence (attention "
        "restarts per conversation) instead of padding every conversation to --seq_length. --mbs "
        "then sets the conversations per pack.",
    )
    # Training & Eval arguments
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Folder for logging and checkpoint saving"
    )
    parser.add_argument(
        "--seq_length",
        type=int,
        default=4096,
        help="Number of tokens per input sample. Use 8192 if your dataset has longer sequences.",
    )
    parser.add_argument("--mbs", type=int, default=1, help="Micro-batch Size")
    parser.add_argument("--gbs", type=int, default=768, help="Global Batch Size")
    parser.add_argument(
        "--train_iters", type=int, required=True, help="Number of training iterations"
    )
    parser.add_argument(
        "--kd_loss_alpha",
        type=float,
        default=1.0,
        help="KD loss weight alpha in (1 - alpha) * lm_loss + alpha * kd_loss. 1.0 skips the LM loss entirely.",
    )
    parser.add_argument(
        "--freeze_mtp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Freeze the student's MTP-specific parameters and disable its MTP loss "
        "(--no-freeze_mtp keeps them training). Unset, they are frozen only when "
        "--kd_loss_alpha is 1.0 and the student is quantized except for its MTP head.",
    )
    parser.add_argument(
        "--skip_frozen_mtp",
        action="store_true",
        help="Skip the frozen MTP head (see --freeze_mtp) in the student's and teacher's training "
        "forwards: its layers and its extra output-layer pass. Evaluation still runs it, and its "
        "weights are saved unchanged. Supports GPTModel-based models (e.g. Qwen3.5 / Qwen3.6) "
        "with --pp_size 1.",
    )
    parser.add_argument(
        "--moe_aux_loss_coeff",
        type=float,
        default=None,
        help="Override the MoE load-balancing loss weight (e.g. 0 to drop it). It is computed over every "
        "token, so with --sft padding it also sends gradient into the padded positions.",
    )
    parser.add_argument(
        "--fake_quant_weight_cache",
        action="store_true",
        help="QAD: fake-quantize each student weight once per training step and reuse it for every "
        "micro-batch and activation recomputation. Can speed up training at the cost of slightly "
        "more GPU memory (one extra bf16 copy of the student's quantized weights per GPU).",
    )
    parser.add_argument(
        "--no_async_save",
        action="store_true",
        help="Save checkpoints synchronously. Async saving spawns a worker that needs its own "
        "CUDA context, which fails when the training process already fills the GPU.",
    )
    parser.add_argument(
        "--logit_kl_chunk_size",
        type=_positive_int,
        default=None,
        help="Sequence positions per full-vocabulary KL chunk. Each chunk processes up to "
        "chunk size * micro-batch size token rows.",
    )
    parser.add_argument(
        "--logit_kl_top_k",
        type=int,
        default=None,
        help="Restrict the logit KL loss to the teacher's top-k vocabulary entries plus a residual "
        "bucket for the remaining probability mass (distributions are still normalized over the full vocab).",
    )
    parser.add_argument(
        "--logit_kl_top_p",
        type=float,
        default=None,
        help="Nucleus threshold in (0, 1] applied on top of --logit_kl_top_k: only the smallest prefix "
        "of the sorted top-k whose cumulative teacher probability reaches this value is distilled.",
    )
    parser.add_argument(
        "--logit_kl_top_p_min_k",
        type=int,
        default=1,
        help="Minimum number of top-k entries kept per token when --logit_kl_top_p is active.",
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate")
    parser.add_argument("--min_lr", type=float, default=1e-5, help="Minimum learning rate")
    parser.add_argument("--lr_warmup_iters", type=int, default=50, help="Number of LR warmup steps")
    parser.add_argument(
        "--recompute_granularity",
        type=str,
        default=None,
        choices=["selective", "full"],
        help="Activation recomputation: omit (off), 'selective' (attn only), 'full' (whole layers)",
    )
    parser.add_argument(
        "--recompute_method",
        type=str,
        default=None,
        choices=["uniform", "block"],
        help="Activation recomputation method (only used when --recompute_granularity=full)",
    )
    parser.add_argument(
        "--recompute_num_layers",
        type=int,
        default=None,
        help="Number of layers per recomputation chunk (only used when --recompute_granularity=full)",
    )
    parser.add_argument(
        "--recompute_num_layers_per_stage",
        type=_nonnegative_int,
        nargs="+",
        default=None,
        help="Number of student layers to recompute on each pipeline stage, one value per stage, in "
        "place of --recompute_num_layers (requires --recompute_granularity full "
        "--recompute_method block).",
    )
    parser.add_argument(
        "--recompute_modules",
        type=str,
        nargs="+",
        default=None,
        help="Modules to recompute with --recompute_granularity=selective. Defaults to ['core_attn']. "
        "Allowed: core_attn, mlp, moe, moe_act, layernorm, mla_up_proj, shared_experts.",
    )
    parser.add_argument(
        "--eval_interval", type=_positive_int, default=100, help="Validate every <N> steps"
    )
    parser.add_argument(
        "--eval_iters",
        type=_nonnegative_int,
        default=32,
        help="Number of batches per validation stage; set to 0 to disable validation",
    )
    parser.add_argument(
        "--save_interval",
        type=_positive_int,
        default=None,
        help="Checkpoint every <N> steps; defaults to --eval_interval",
    )
    parser.add_argument(
        "--exit_interval",
        type=_positive_int,
        default=None,
        help="Save a checkpoint and exit when the iteration is divisible by this value",
    )
    parser.add_argument(
        "--exit_duration_in_mins",
        type=_positive_int,
        default=None,
        help="Save a checkpoint and exit after this many minutes",
    )
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help="Skip training and run validation at iteration 0.",
    )
    parser.add_argument(
        "--checkpoint_keep_last",
        type=int,
        default=5,
        help=(
            "Keep only the most recent <N> Megatron checkpoints. Set to -1 to disable "
            "checkpoint rotation and keep all validation checkpoints, for example for Hugging Face "
            "export and downstream evaluation."
        ),
    )
    # Logging arguments
    parser.add_argument("--log_interval", type=int, default=10, help="Write to log every <N> steps")
    parser.add_argument(
        "--wandb_project", type=str, help="Wandb project name (required to enable Wandb logging)"
    )
    parser.add_argument("--wandb_entity", type=str, help="Wandb entity name (optional)")
    parser.add_argument("--wandb_exp_name", type=str, help="Wandb experiment name (optional)")
    # Export arguments
    parser.add_argument(
        "--hf_export_path",
        type=str,
        default=None,
        help=(
            "Path where to save the HuggingFace export. "
            "If provided, exports last iteration checkpoint to HF format after distillation."
        ),
    )
    parser.add_argument(
        "--student_hf_model",
        type=str,
        required=False,
        default=None,
        help="Reference HF model with a homogeneous architecture, used as the export template for a "
        "heterogeneous (Puzzletron/NAS) student's weights. Defaults to --student_hf_path, which is "
        "correct for homogeneous students; unused for VLMs.",
    )
    add_mlflow_args(parser, DISTILL, log_checkpoints=True)

    args = parser.parse_args()
    resolve_mlflow_args(args, parser, DISTILL)

    # Sanity checks
    if not args.sft and not args.use_mock_data and not args.data_paths:
        raise ValueError("Must provide either --data_paths or set --use_mock_data.")

    if args.student_hf_model is None:
        args.student_hf_model = args.student_hf_path
    if args.checkpoint_keep_last < -1:
        raise ValueError("--checkpoint_keep_last must be >= -1.")
    if args.trainable_params and args.train_linear_attention_only:
        raise ValueError("Choose either --trainable_params or --train_linear_attention_only.")
    if args.validate_only and args.eval_iters == 0:
        raise ValueError("--validate_only requires --eval_iters > 0.")
    if args.pp_size == 1 and (
        args.num_layers_in_first_pipeline_stage or args.num_layers_in_last_pipeline_stage
    ):
        raise ValueError("--num_layers_in_first/last_pipeline_stage require --pp_size > 1.")
    if args.skip_frozen_mtp and args.pp_size > 1:
        raise ValueError("--skip_frozen_mtp needs --pp_size 1.")
    if args.recompute_num_layers_per_stage is not None:
        if args.recompute_granularity != "full" or args.recompute_method != "block":
            raise ValueError(
                "--recompute_num_layers_per_stage requires --recompute_granularity full "
                "--recompute_method block."
            )
        if args.recompute_num_layers is not None:
            raise ValueError(
                "--recompute_num_layers_per_stage replaces --recompute_num_layers; pass only one."
            )
        if len(args.recompute_num_layers_per_stage) != args.pp_size:
            raise ValueError(
                f"--recompute_num_layers_per_stage needs {args.pp_size} values (one per pipeline "
                f"stage), got {args.recompute_num_layers_per_stage}."
            )
        # Megatron requires a value when building the config; the pre-wrap hook sets each stage's.
        args.recompute_num_layers = 1

    if args.sft and not (args.sft_dataset_root or args.sft_hf_dataset):
        raise ValueError(
            "--sft requires --sft_dataset_root (a directory with training.jsonl, plus "
            "validation.jsonl when --eval_iters > 0) or --sft_hf_dataset."
        )
    if args.sft_dataset_root and args.sft_hf_dataset:
        raise ValueError("--sft_dataset_root and --sft_hf_dataset are mutually exclusive.")
    if args.sft_hf_dataset:
        if not args.sft:
            raise ValueError("--sft_hf_dataset requires --sft.")
        if not HAS_DIRECT_HF_SFT:
            raise ValueError(
                "--sft_hf_dataset needs a newer Megatron-Bridge (DirectHFSFTDatasetConfig)."
            )
        if args.eval_iters > 0 and not args.sft_hf_validation:
            raise ValueError("--sft_hf_dataset with --eval_iters > 0 needs --sft_hf_validation.")
    elif args.sft_hf_validation or args.sft_loss_mode != "assistant" or args.sft_in_batch_packing:
        raise ValueError(
            "--sft_hf_validation / --sft_loss_mode / --sft_in_batch_packing require --sft_hf_dataset."
        )
    if args.document_boundaries and (args.sft or args.mbs != 1 or args.cp_size != 1):
        # Each window carries its own number of documents, so windows cannot be stacked.
        raise ValueError("--document_boundaries needs pre-tokenized data, --mbs 1 and --cp_size 1.")
    if args.sft and (args.data_paths or args.use_mock_data):
        raise ValueError(
            "--sft is mutually exclusive with --data_paths / --use_mock_data: the SFT branch wins "
            "the dataset selection, so those inputs would be silently ignored."
        )
    if args.sft_dataset_root and not args.sft:
        raise ValueError("--sft_dataset_root requires --sft; without it the SFT path is not used.")
    if args.sft and args.sft_dataset_root:
        # Fail on a mistyped root here rather than after both checkpoints have loaded onto GPUs.
        required = ["training.jsonl"] + (["validation.jsonl"] if args.eval_iters > 0 else [])
        absent = [f for f in required if not os.path.isfile(os.path.join(args.sft_dataset_root, f))]
        if absent:
            raise ValueError(f"--sft_dataset_root {args.sft_dataset_root} is missing: {absent}.")
        # Decided once here so it reaches print_args and costs a single tokenizer load.
        args.sft_add_bos = _tokenizer_prepends_bos(args)

    if args.linear_attention_recipe:
        recipe = load_recipe(args.linear_attention_recipe)
        if not isinstance(recipe, ModelOptPTQRecipe) or not recipe.quantize.linear_attention:
            raise ValueError("--linear_attention_recipe must contain a linear-attention policy.")
        if args.hf_export_path:
            raise ValueError(
                "Export FP4 states with export_quantized_megatron_to_hf.py "
                "--vllm_fakequant_export to preserve the state policy."
            )
        if args.decode_tokens is not None and (not args.sft or args.prefill_tokens is not None):
            raise ValueError("--decode_tokens needs SFT with data-derived prompt lengths.")
        if args.decode_window_position == "random" and args.decode_tokens is None:
            raise ValueError("Random windows require --decode_tokens.")
        if args.cp_size != 1 or (args.sft and args.pp_size != 1):
            raise ValueError("Linear-attention QAD needs CP=1; data-derived phases also need PP=1.")
        if args.sft_hf_dataset or args.document_boundaries:
            raise ValueError(
                "Linear-attention QAD needs prompt-completion SFT or a fixed token split; "
                "chat/document packing lacks per-segment phase lengths."
            )
        if args.prefill_tokens is None and not args.sft:
            raise ValueError("Token-only linear-attention QAD requires --prefill_tokens.")
        if args.prefill_tokens is not None and args.prefill_tokens >= args.seq_length:
            raise ValueError("--prefill_tokens must leave at least one suffix label.")
    elif (
        args.prefill_tokens is not None
        or args.train_linear_attention_only
        or args.teacher_serving_arithmetic
        or args.recompute_gdn
        or args.decode_tokens is not None
        or args.decode_window_position != "end"
    ):
        raise ValueError("Linear-attention options require --linear_attention_recipe.")

    _check_shared_vocabulary(args)

    return args


def _check_shared_vocabulary(args) -> None:
    """Raise unless teacher and student use the same tokenizer."""
    _tok = {"trust_remote_code": args.trust_remote_code}
    student_vocab = AutoTokenizer.from_pretrained(args.student_hf_path, **_tok).get_vocab()
    teacher_vocab = AutoTokenizer.from_pretrained(args.teacher_hf_path, **_tok).get_vocab()
    if student_vocab != teacher_vocab:
        raise ValueError(
            "Distillation scores the teacher on the student's token ids, so teacher and student "
            "must use the same tokenizer."
        )


def _tokenizer_prepends_bos(args) -> bool:
    """True when the student tokenizer prepends a BOS at inference.

    Probes an encode: fast tokenizers prepend via a post-processor that exposes no attribute.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        args.student_hf_path, trust_remote_code=args.trust_remote_code
    )
    if not getattr(tokenizer, "bos_token", None):
        return False
    return tokenizer("x").input_ids[:1] == [tokenizer.bos_token_id]


def _document_eod_id(args) -> int:
    """The token ending each document: the student tokenizer's EOS, which ``--append_eod`` appends.

    Fails if a data file's first document does not end with it, e.g. chat-template data, which has
    no EOD between conversations, rather than silently attending across documents.
    """
    eod = AutoTokenizer.from_pretrained(
        args.student_hf_path, trust_remote_code=args.trust_remote_code
    ).eos_token_id
    if eod is None:
        raise ValueError("--document_boundaries needs a student tokenizer with an EOS token.")
    for prefix in get_blend_from_list(args.data_paths)[0] if args.data_paths else []:
        # Bound to a name: a document is a view of the dataset's memory map, closed with it.
        dataset = IndexedDataset(prefix)
        if dataset[0][-1] != eod:
            raise ValueError(
                f"--document_boundaries: the first document of {prefix} does not end with the "
                f"student tokenizer's EOS ({eod}). Tokenize text data with --append_eod."
            )
    return eod


def _add_document_boundaries() -> None:
    """Give each EOD-separated document of a pre-tokenized window its own THD segment."""
    getitem = GPTDataset.__getitem__

    def getitem_with_boundaries(self, idx):
        sample = getitem(self, idx)
        tokens = sample["tokens"]
        n = tokens.numel()
        ends = (tokens == self.config.tokenizer.eod).nonzero(as_tuple=True)[0] + 1
        # On the tokens' (CPU) device: CUDA tensors from a dataloader worker are shared over IPC.
        bounds = [tokens.new_zeros(1), ends[ends < n], tokens.new_tensor([n])]
        cu_seqlens = torch.cat(bounds).to(torch.int32)
        sample["cu_seqlens_q"] = cu_seqlens
        sample["max_seqlen_q"] = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
        return sample

    GPTDataset.__getitem__ = getitem_with_boundaries


def _load_batch_on_every_pp_stage() -> None:
    """Give every pipeline stage the first stage's ``tokens`` and ``position_ids``.

    Megatron-Bridge's ``get_batch`` loads ``position_ids`` only on the first stage (and MTP
    stages), but models that use mRoPE need them on every stage, so later stages
    otherwise fail on ``position_ids=None``. Later stages also load these two fields, but not the
    full batch.
    """
    if not hasattr(gpt_step, "_middle_pp_stage_needs_batch") or (
        "include_full_batch_fields"
        not in inspect.signature(gpt_step.get_batch_from_iterator).parameters
    ):
        raise ValueError(
            "Pipeline-parallel distillation of an mRoPE model needs a newer Megatron-Bridge, "
            "such as the one in nvcr.io/nvidia/nemo:26.10."
        )
    get_batch_from_iterator = gpt_step.get_batch_from_iterator

    def _get_batch_from_iterator(*args, **kwargs):
        kwargs["is_first_pp_stage"] = True
        kwargs["include_full_batch_fields"] = False
        return get_batch_from_iterator(*args, **kwargs)

    # TODO: remove once Megatron-Bridge's gpt_step loads position_ids on every PP stage for mRoPE.
    gpt_step._middle_pp_stage_needs_batch = lambda cfg: True
    gpt_step.get_batch_from_iterator = _get_batch_from_iterator


class FakeQuantWeightCache(Callback):
    """Fake-quantize each student weight once per training step instead of once per micro-batch."""

    def __init__(self):
        self._scope = contextlib.ExitStack()

    def on_train_start(self, context):
        # An in-process restart after a failed step comes back here with that step's scope open.
        self._scope.close()
        num_cached = mtq.utils.enable_weight_cache(context.model)
        print_rank_0(
            f"Caching the fake-quantized weights of {num_cached} weight quantizers per step"
        )

    def on_train_step_start(self, context):
        self._scope.enter_context(mtq.utils.weight_cache_scope(context.model))

    def on_train_step_end(self, context):
        # Before evaluation and the next step's forward, which see the optimizer's updated weights.
        self._scope.close()


def main(args: argparse.Namespace, owns_the_run: bool = True):
    """Build the student and teacher providers, then run Megatron-Bridge distillation."""
    if (
        args.linear_attention_recipe
        and "forward_step_func" not in inspect.signature(distill).parameters
    ):
        raise ValueError(
            "--linear_attention_recipe requires a Megatron-Bridge build whose distill() "
            "accepts forward_step_func. See the Megatron Bridge README."
        )
    # --student_hf_path stays as given. The student is built and exported from the local copy of
    # the whole checkpoint in student_local_checkpoint_path, since the HF export reads the source's
    # files from local disk only; student_hub_model_id is the Hub ID, or None for a local path.
    args.student_hub_model_id, args.student_local_checkpoint_path = ensure_local_checkpoint(
        args.student_hf_path
    )
    # NullTokenizer's EOD defaults to vocab_size - 1, which pre-tokenized data never contains.
    eod_id = _document_eod_id(args) if args.document_boundaries else None
    student_path = args.student_megatron_path
    checkpoint_layout = None
    if student_path:
        student_path, checkpoint_layout = resolve_megatron_moe_layout(student_path)
    student_has_modelopt_state = student_path is not None and has_modelopt_state(student_path)
    if args.fake_quant_weight_cache and not student_has_modelopt_state:
        raise ValueError("--fake_quant_weight_cache needs a quantized --student_megatron_path.")
    if args.fake_quant_weight_cache and "callbacks" not in inspect.signature(distill).parameters:
        raise ValueError("--fake_quant_weight_cache needs a newer Megatron-Bridge; see the README.")
    moe_grouped_gemm = use_moe_grouped_gemm(
        args.student_local_checkpoint_path,
        trust_remote_code=args.trust_remote_code,
        force_sequential=args.no_moe_grouped_gemm,
        checkpoint_layout=checkpoint_layout,
        quantized=student_has_modelopt_state,
    )
    checkpoint_dir = os.path.join(args.output_dir, "checkpoints")
    tensorboard_dir = os.path.join(args.output_dir, "tb_logs")

    # Build student and teacher model providers
    # A response-only loss mask and context parallel both need per-token loss reduction,
    # which must not then be pre-averaged in the DDP collective below.
    per_token_loss = args.sft or args.cp_size > 1 or bool(args.linear_attention_recipe)

    def _build_model_provider(hf_path, load_weights=True, moe_grouped_gemm=True):
        bridge = AutoBridge.from_hf_pretrained(hf_path, trust_remote_code=args.trust_remote_code)
        provider = bridge.to_megatron_provider(load_weights=load_weights)

        # Override parallelism / training settings
        provider.tensor_model_parallel_size = args.tp_size
        provider.sequence_parallel = args.tp_size > 1
        provider.pipeline_model_parallel_size = args.pp_size
        provider.pipeline_dtype = torch.bfloat16
        provider.num_layers_in_first_pipeline_stage = args.num_layers_in_first_pipeline_stage
        provider.num_layers_in_last_pipeline_stage = args.num_layers_in_last_pipeline_stage
        provider.context_parallel_size = args.cp_size
        provider.expert_model_parallel_size = args.ep_size
        provider.expert_tensor_parallel_size = 1  # Expert tensor parallelism is not supported
        provider.seq_length = args.seq_length
        if args.dsa_kernel_backend is not None:
            provider.dsa_kernel_backend = args.dsa_kernel_backend
        set_moe_expert_layout(provider, moe_grouped_gemm)
        if args.moe_aux_loss_coeff is not None:
            provider.moe_aux_loss_coeff = args.moe_aux_loss_coeff
        if per_token_loss:
            provider.calculate_per_token_loss = True
        if args.recompute_granularity is not None:
            provider.recompute_granularity = args.recompute_granularity
            provider.recompute_method = args.recompute_method
            provider.recompute_num_layers = args.recompute_num_layers
            if args.recompute_modules is not None:
                provider.recompute_modules = args.recompute_modules
        return provider

    # The student structure is always built from --student_hf_path. When --student_megatron_path is
    # given, the HF weights are skipped (they are overwritten by the Megatron checkpoint, loaded into
    # the built student inside the patched provide() below).
    student_provider = _build_model_provider(
        args.student_local_checkpoint_path,
        load_weights=args.student_megatron_path is None,
        moe_grouped_gemm=moe_grouped_gemm,
    )
    if student_has_modelopt_state or args.linear_attention_recipe:
        # Gradient accumulation fusion is not supported with ModelOpt quantized models. Disable it
        # before the model is built so the student's linear layers are constructed accordingly.
        student_provider.gradient_accumulation_fusion = False
    # The teacher only runs forward, is loaded from HF, and is hidden from the checkpoint
    # (``expose_minimal_state_dict``), so it keeps the faster grouped GEMM regardless.
    teacher_provider = _build_model_provider(
        args.teacher_hf_path, moe_grouped_gemm=not args.no_moe_grouped_gemm
    )
    if args.linear_attention_recipe:
        # The frozen teacher has no gradients to fuse. Match the linear-attention runtime,
        # which does not require the optional fused-weight-gradient extension.
        teacher_provider.gradient_accumulation_fusion = False

    # The KD losses compare logits elementwise over the vocab dim, so both output layers must have
    # the same padded width. A shared tokenizer does not imply it: the HF configs can disagree.
    padded = {
        name: calculate_padded_vocab_size(
            p.vocab_size, p.make_vocab_size_divisible_by, p.tensor_model_parallel_size
        )
        for name, p in (("student", student_provider), ("teacher", teacher_provider))
    }
    if padded["student"] != padded["teacher"]:
        raise ValueError(
            "Distillation needs student and teacher logits of equal width, but their padded vocab "
            f"sizes differ ({padded['student']} vs {padded['teacher']})."
        )

    kd_config = ModelOptDistillConfig(
        kd_loss_alpha=args.kd_loss_alpha,
        logit_kl_chunk_size=args.logit_kl_chunk_size,
        logit_kl_topk=args.logit_kl_top_k,
        logit_kl_top_p=args.logit_kl_top_p,
        logit_kl_top_p_min_k=args.logit_kl_top_p_min_k,
        freeze_mtp=args.freeze_mtp,
        skip_frozen_mtp=args.skip_frozen_mtp,
    )

    # HF VLM configs expose ``vision_config``; Megatron-Bridge nests the text model under
    # ``language_model`` (used as ``distill_submodule`` below).
    is_vlm = is_vlm_config(
        args.student_local_checkpoint_path, trust_remote_code=args.trust_remote_code
    )

    if is_vlm:
        warn_rank_0(
            "VLM detected: distilling model.language_model only (vision tower / projector untouched). "
            "To export megatron non-quantized checkpoint, use export_distilled_megatron_to_hf.py"
        )
    if args.pp_size > 1 and getattr(student_provider, "position_embedding_type", None) == "mrope":
        _load_batch_on_every_pp_stage()
    distill_provider = convert_to_distillation_provider(
        student_provider,
        teacher_provider,
        kd_config,
        distill_submodule="language_model" if is_vlm else None,
    )

    if args.trainable_params:
        # Run after initial student restoration; native training resume happens later.
        def _select_trainable_student_hook(model_chunks):
            """Select parameters in the distilled student before the teacher is attached."""
            for chunk in model_chunks:
                student = unwrap_model(chunk)
                if is_vlm:
                    student = student.language_model
                configure_trainable_parameters(student, args.trainable_params)
            return model_chunks

        distill_provider.register_pre_wrap_hook(_select_trainable_student_hook, prepend=True)

    if student_path:
        # QAD: restore the quantized student weights + ModelOpt state before the KD conversion (a no-op
        # once converted). Prepend so this runs before the provider's KD-conversion pre-wrap hook.
        if student_has_modelopt_state:
            print_rank_0(
                f"Detected ModelOpt state in {student_path}; "
                "restoring quantizers for Quantization Aware Distillation (QAD)."
            )

        def _restore_student_hook(model_chunks):
            print_rank_0(f"Loading student weights from Megatron checkpoint {student_path}")
            student = unwrap_model(model_chunks[0])
            loaded = load_modelopt_megatron_checkpoint([student], student_path)
            if is_vlm and student_has_modelopt_state and loaded[0] is student:
                # PTQ stores the state on the VLM root (it quantizes and saves the whole VLM), but
                # only ``language_model`` is distilled and checkpointed here, so move it there to
                # keep the quantizers across the QAD checkpoint's save / restore. Resuming from a
                # language-model-only checkpoint already restores it there.
                ModeloptStateManager.transfer_state_dict(student, student.language_model)
            return model_chunks

    if args.document_boundaries:
        _add_document_boundaries()

    if args.recompute_num_layers_per_stage is not None:
        # Set this pipeline stage's student recompute depth before the model is wrapped.
        def _per_stage_recompute_hook(model_chunks):
            num_layers = args.recompute_num_layers_per_stage[
                parallel_state.get_pipeline_model_parallel_rank()
            ]
            # Runs after the KD conversion, which leaves only the distilled language model for VLMs.
            config = unwrap_model(model_chunks[0]).decoder.config
            config.recompute_granularity = "full" if num_layers > 0 else None
            config.recompute_num_layers = num_layers
            return model_chunks

        distill_provider.register_pre_wrap_hook(_per_stage_recompute_hook)

    # Build optimizer and scheduler
    optimizer_config, scheduler_config = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=args.lr_warmup_iters,
        max_lr=args.lr,
        min_lr=args.min_lr,
        adam_beta2=0.95,
    )

    # Build dataset config
    dataset_kwargs = {
        "seq_length": args.seq_length,
        "path_to_cache": args.data_path_to_cache,
        "random_seed": args.seed,
        "reset_attention_mask": False,
        "reset_position_ids": args.document_boundaries,
        "eod_mask_loss": False,
        "num_dataset_builder_threads": 1,
        "data_sharding": True,
        "dataloader_type": "single",
        "skip_getting_attention_mask_from_dataset": True,
    }
    if args.sft and args.sft_hf_dataset:
        # Chat rows rendered by the model's own chat template, with the loss covering every
        # assistant turn, so multi-round records train all of their responses rather than the last.
        dataset_config = DirectHFSFTDatasetConfig(
            seq_length=args.seq_length,
            source=_hf_source(args.sft_hf_dataset),
            validation_source=(
                _hf_source(args.sft_hf_validation) if args.sft_hf_validation else None
            ),
            preprocessing=ChatSFTPreprocessingConfig(loss_mode=args.sft_loss_mode),
            # "batch" collates a rank's whole global batch at once and then splits it into
            # micro-batches, which a packed THD batch cannot be; packing collates per micro-batch.
            dataloader_type="single" if args.sft_in_batch_packing else "batch",
            do_validation=args.eval_iters > 0,
            do_test=False,
            enable_in_batch_packing=args.sft_in_batch_packing,
            # Each packed conversation must split evenly across the 2 * CP context-parallel chunks.
            in_batch_packing_pad_to_multiple_of=2 * args.cp_size if args.cp_size > 1 else 1,
        )
    elif args.sft:
        # SFT-masked distillation via Bridge's FinetuningDatasetConfig -> NeMo-style GPTSFTDataset,
        # reading {"input", "output"} jsonl. Fields are tokenized as written except that each is
        # ``.strip(" ")``-ed; see --sft_dataset_root help.
        dataset_config = FinetuningDatasetConfig(
            seq_length=args.seq_length,
            dataset_root=args.sft_dataset_root,
            seed=args.seed,
            dataloader_type="batch",
            # Honour --eval_iters 0 so a training-only dataset_root does not have to carry a
            # dummy validation.jsonl just to satisfy the builder.
            do_validation=args.eval_iters > 0,
            do_test=False,
            dataset_kwargs={
                "prompt_template": "{input}{output}",
                "label_key": "output",
                "truncation_field": "input",
                # Drop the oldest context. The default "right" would cut the prompt/answer
                # boundary and then "output" itself, the only span the loss is computed on.
                "truncation_method": "left",
                "answer_only_loss": True,
                # Prepended after truncation, so it survives a record that had to be cut.
                "add_bos": args.sft_add_bos,
                "add_eos": True,
            },
        )
    elif args.use_mock_data:
        dataset_config = MockGPTDatasetConfig(**dataset_kwargs)
    else:
        # Convert flat CLI list (e.g. ["1.0", "/path/data"]) to Megatron blend format
        blend = get_blend_from_list(args.data_paths)
        dataset_config = GPTDatasetConfig(blend=blend, split="99,1,0", **dataset_kwargs)

    # Assemble ConfigContainer and run distillation
    config = ConfigContainer(
        model=distill_provider,
        train=TrainingConfig(
            train_iters=args.train_iters,
            global_batch_size=args.gbs,
            micro_batch_size=args.mbs,
            exit_interval=args.exit_interval,
            exit_duration_in_mins=args.exit_duration_in_mins,
            manual_gc=True,
            manual_gc_interval=100,
        ),
        validation=ValidationConfig(
            eval_iters=args.eval_iters,
            eval_interval=args.eval_interval,
            skip_train=args.validate_only,
        ),
        optimizer=optimizer_config,
        scheduler=scheduler_config,
        ddp=DistributedDataParallelConfig(
            check_for_nan_in_grad=True,
            grad_reduce_in_fp32=True,
            overlap_grad_reduce=True,
            overlap_param_gather=True,
            average_in_collective=not per_token_loss,
            use_distributed_optimizer=True,
        ),
        dataset=dataset_config,
        logger=LoggerConfig(
            log_interval=args.log_interval,
            tensorboard_dir=tensorboard_dir,
            log_timers_to_tensorboard=True,
            # Weights & Biases logging
            wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity,  # optional
            wandb_exp_name=args.wandb_exp_name,
            # MLflow logging, which Megatron-Bridge drives from inside the training loop so
            # the metrics and the resolved config are recorded too.
            **logger_kwargs(args, DISTILL),
        ),
        tokenizer=(
            # SFT reads raw text, so it needs the model's real tokenizer; the pretraining path
            # consumes pre-tokenized data and keeps NullTokenizer.
            TokenizerConfig(
                tokenizer_type="HuggingFaceTokenizer",
                tokenizer_model=args.student_hf_path,
                hf_tokenizer_kwargs={
                    "trust_remote_code": args.trust_remote_code,
                    # Default True would make text_to_ids inject a BOS at the answer boundary,
                    # since "{input}" and "{output}" are tokenized separately. Consumed by Bridge
                    # in training/tokenizers/config.py.
                    "include_special_tokens": False,
                },
            )
            if args.sft
            else TokenizerConfig(
                tokenizer_type="NullTokenizer",
                vocab_size=distill_provider.vocab_size,
                null_tokenizer_eod_id=eod_id,
            )
        ),
        checkpoint=CheckpointConfig(
            save_interval=(
                args.save_interval if args.save_interval is not None else args.eval_interval
            ),
            save=checkpoint_dir,
            load=checkpoint_dir,  # Resume from this directory (if exists)
            most_recent_k=args.checkpoint_keep_last,  # Keeps most recent checkpoints (-1 keeps all)
            ckpt_format="torch_dist",
            async_save=not args.no_async_save,
            fully_parallel_save=True,
        ),
        rng=RNGConfig(seed=args.seed),
        mixed_precision="bf16_mixed",
    )

    print_rank_0("\nStarting distillation...")
    # Before training: a resumed run starts with the previous run's checkpoint in place, so
    # only a move in this marker shows that this run saved one of its own.
    saved_before = checkpoint_marker(args, DISTILL)
    # Only a newer Megatron-Bridge's distill() takes callbacks, so pass them only when needed.
    distill_kwargs = {"callbacks": [FakeQuantWeightCache()]} if args.fake_quant_weight_cache else {}
    try:
        with contextlib.ExitStack() as training:
            step_args = ()
            if args.linear_attention_recipe:
                # Older Core builds used for ordinary QAD may not provide GDN/KDA.
                from linear_attention import linear_attention_training

                if is_vlm:
                    raise ValueError(
                        "Linear-attention QAD currently requires a text-only checkpoint."
                    )
                forward_step = training.enter_context(
                    linear_attention_training(
                        config,
                        load_recipe(args.linear_attention_recipe).quantize,
                        args.prefill_tokens,
                        teacher_provider,
                        train_all_weights=not args.train_linear_attention_only,
                        teacher_serving_arithmetic=args.teacher_serving_arithmetic,
                        recompute_gdn=args.recompute_gdn,
                        decode_tokens=args.decode_tokens,
                        decode_window_position=args.decode_window_position,
                    )
                )
                step_args = (forward_step,)
            # Restore before linear-attention setup, and before the KD conversion hook.
            # A resumed run restores its own policy and weights through Bridge instead.
            if student_path and not (
                args.linear_attention_recipe and has_modelopt_state(checkpoint_dir)
            ):
                distill_provider.register_pre_wrap_hook(_restore_student_hook, prepend=True)
            distill(config, *step_args, **distill_kwargs)
    finally:
        # In a finally: when --exit_interval or --exit_duration_in_mins fires -- which is how
        # a Slurm run usually ends -- Megatron-Bridge calls sys.exit() from inside train(),
        # so nothing after distill() runs. The checkpoint is already saved by then.
        record_checkpoint_provenance(args, DISTILL, saved_before=saved_before, is_main=owns_the_run)
    if args.validate_only:
        print_rank_0("\nValidation-only run done! Skipped training and checkpoint export.\n")
        return

    print_rank_0(
        f"\nDistillation done! Saved checkpoint to {checkpoint_dir}"
        " in megatron distributed checkpoint format.\n"
    )

    if args.hf_export_path and is_vlm:
        # Only the language model was distilled; export it back into the full VLM.
        print_rank_0(f"Exporting distilled VLM to HF format to {args.hf_export_path}")
        # ``distill`` tore down the model-parallel groups on exit, so rebuild them.
        distill_provider.initialize_model_parallel(seed=args.seed)
        full_student = distill_provider.full_model
        # Strip the distillation wrapper -> plain trained language model (in place; reassign to be safe).
        full_student.language_model = mtd.export(full_student.language_model)
        save_vlm_to_hf(
            full_student,
            args.hf_export_path,
            args.student_local_checkpoint_path,
            trust_remote_code=args.trust_remote_code,
        )
        print_rank_0(f"Saved distilled VLM to {args.hf_export_path} in HF format")
    elif args.hf_export_path:
        print_rank_0(f"Exporting final distilled ckpt to HF format to {args.hf_export_path}")
        # Save rank before destroying process group (dist.rank() won't work after destruction)
        is_rank_0 = dist.rank() == 0

        # Destroy process group on all ranks -- export_ckpt will create its own temporary one.
        # This prevents cleanup from hanging (cleanup tries to barrier, but rank 0 would be gone).
        dist.cleanup()

        if is_rank_0:
            export_llm_to_hf(
                megatron_path=f"{checkpoint_dir}/iter_{args.train_iters:07d}",
                hf_export_path=args.hf_export_path,
                student_hf_path=args.student_local_checkpoint_path,
                template_hf=args.student_hf_model,
                trust_remote_code=args.trust_remote_code,
            )


if __name__ == "__main__":
    args = get_args()
    dist.setup()
    try:
        print_args(masked_args(args))
        # Entered inside the try: opening the run is fatal by design, and the peers of a rank
        # that exits without dist.abort() stay blocked on the first collective.
        with distill_run(args, DISTILL) as owns_the_run:
            main(args, owns_the_run)
    except BaseException:
        dist.abort()  # peers may be stuck in a collective this rank will never reach
    finally:
        dist.cleanup()
