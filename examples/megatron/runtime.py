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

"""Load and save builder-backed torch_dist checkpoints with Megatron-LM."""

from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
from megatron.core import dist_checkpointing, parallel_state, tensor_parallel
from megatron.core.transformer.multi_token_prediction import get_mtp_ranks
from megatron.training.checkpointing import (
    get_checkpoint_name,
    get_load_checkpoint_path,
    load_checkpoint,
    save_checkpoint,
)
from megatron.training.config import (
    CheckpointConfig,
    InferenceConfigContainer,
    InferenceSetupConfig,
    TokenizerConfig,
)
from megatron.training.config.instantiate_utils import instantiate
from megatron.training.global_vars import set_run_config
from megatron.training.models.base import ModelConfig
from megatron.training.utils.checkpoint_utils import (
    get_checkpoint_run_config_filename,
    read_run_config,
)
from megatron.training.vocab_utils import model_vocab_size
from transformers import AutoTokenizer

from modelopt.torch.utils import distributed as dist

__all__ = ["load_native_model", "save_native_model"]


def _checkpoint_source(path: Path) -> tuple[Path, CheckpointConfig]:
    """Resolve the directory that the native loader will read."""
    path = path.resolve()
    checkpoint = CheckpointConfig(
        load=str(path),
        ckpt_format="torch_dist",
        finetune=True,
        load_optim=False,
        load_rng=False,
        save_optim=False,
        save_rng=False,
        exit_on_missing_checkpoint=True,
    )
    if dist_checkpointing.check_is_distributed_checkpoint(str(path)):
        checkpoint.load = str(path.parent)
        if path.name.startswith("iter_") and path.name[5:].isdigit():
            checkpoint.ckpt_step = int(path.name[5:])
        if Path(get_load_checkpoint_path(checkpoint.load, checkpoint)) != path:
            raise ValueError(f"Pass a tracked torch_dist checkpoint root or iteration: {path}")
    else:
        path = Path(get_load_checkpoint_path(checkpoint.load, checkpoint))
        if not dist_checkpointing.check_is_distributed_checkpoint(str(path)):
            raise ValueError(f"Expected a Megatron torch_dist checkpoint, got {checkpoint.load}")
    return path, checkpoint


def _load_model_config(directory: Path, metadata: dict) -> ModelConfig:
    model_dict = metadata.get("model") or {}
    target = model_dict.get("_target_", "")
    if not target or not model_dict.get("_builder_"):
        raise ValueError(f"{directory} must contain a serialized builder-backed ModelConfig.")

    if target.startswith("megatron.bridge."):
        # Converted checkpoints use the embedded Bridge's model-specific deserializers.
        from megatron.bridge.conversion.checkpoint import load_model_config

        model, _ = load_model_config(directory)
    else:
        model = instantiate(model_dict)
    if not isinstance(model, ModelConfig):
        raise TypeError(f"Expected a builder-backed ModelConfig in {directory}.")
    return model


def _embedding_ranks(pipeline_ranks: list[int], *, model_config: ModelConfig) -> list[int]:
    ranks = {pipeline_ranks[0], *get_mtp_ranks(pipeline_ranks, model_config.transformer)}
    if model_config.share_embeddings_and_output_weights:
        ranks.add(pipeline_ranks[-1])
    return sorted(ranks)


def _build_model(config: ModelConfig, *, device: torch.device):
    transformer = config.transformer
    groups = parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=transformer.tensor_model_parallel_size,
        pipeline_model_parallel_size=transformer.pipeline_model_parallel_size,
        pipeline_model_parallel_comm_backend=transformer.pipeline_model_parallel_comm_backend,
        context_parallel_size=transformer.context_parallel_size,
        hierarchical_context_parallel_sizes=transformer.hierarchical_context_parallel_sizes,
        expert_model_parallel_size=transformer.expert_model_parallel_size,
        expert_tensor_parallel_size=transformer.expert_tensor_parallel_size,
        get_embedding_ranks=partial(_embedding_ranks, model_config=config),
    )
    if device.type == "cuda":
        tensor_parallel.model_parallel_cuda_manual_seed(1234)

    original_initialization = transformer.perform_initialization
    original_cpu_initialization = transformer.use_cpu_initialization
    try:
        transformer.perform_initialization = False
        transformer.use_cpu_initialization = device.type == "cpu"
        builder = config.get_builder_cls()(config)
        (model,) = builder.build_distributed_models(
            pg_collection=groups,
            wrap_with_ddp=False,
            mixed_precision_wrapper=None,
            device=device,
        )
    finally:
        transformer.perform_initialization = original_initialization
        transformer.use_cpu_initialization = original_cpu_initialization
    return model


def load_native_model(
    source: Path,
    destination: Path,
    *,
    tokenizer_model: str | None,
    trust_remote_code: bool,
    configure_model: Callable[[ModelConfig], None] | None = None,
):
    """Load one language-model chunk per rank and its calibration tokenizer."""
    directory, checkpoint = _checkpoint_source(source)
    if directory.name.startswith("iter_") and directory.name[5:].isdigit():
        checkpoint.ckpt_step = int(directory.name[5:])
    checkpoint.save = str(destination.resolve())
    if Path(checkpoint.save).exists():
        raise FileExistsError(f"Choose a fresh output directory: {checkpoint.save}")
    metadata = read_run_config(get_checkpoint_run_config_filename(str(directory)))
    config = _load_model_config(directory, metadata)
    if config.restore_modelopt_state or (directory / "modelopt_state").exists():
        raise ValueError("Fixed PTQ requires an unquantized input checkpoint.")
    transformer = config.transformer
    if transformer.virtual_pipeline_model_parallel_size is not None:
        raise ValueError("ModelOpt torch_dist save requires one model chunk per rank.")
    if transformer.gtp_weight_remat_size > 1 or transformer.expert_gtp_weight_remat_size > 1:
        raise ValueError("Fixed PTQ does not support GTP weight-rematerialization groups.")
    if configure_model is not None:
        configure_model(config)
    if hasattr(config, "trust_remote_code"):
        config.trust_remote_code = trust_remote_code

    tokenizer_metadata = metadata.get("tokenizer") or {}
    local_tokenizer = directory / "tokenizer"
    if not tokenizer_model and (local_tokenizer / "tokenizer_config.json").is_file():
        tokenizer_model = str(local_tokenizer)
    if not tokenizer_model and tokenizer_metadata.get("tokenizer_type") == "HuggingFaceTokenizer":
        tokenizer_model = tokenizer_metadata.get("tokenizer_model")
    if not tokenizer_model:
        raise ValueError("Supply a Hugging Face tokenizer with --tokenizer_model.")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_model,
        trust_remote_code=trust_remote_code,
        use_fast=not tokenizer_metadata.get("tokenizer_hf_no_use_fast", False),
    )
    padded_vocab_size = model_vocab_size(
        config.vocab_size,
        should_pad_vocab=config.should_pad_vocab,
        make_vocab_size_divisible_by=config.make_vocab_size_divisible_by,
        tensor_model_parallel_size=transformer.tensor_model_parallel_size,
    )
    if len(tokenizer) > padded_vocab_size:
        raise ValueError("Tokenizer vocabulary exceeds the checkpoint's embedding vocabulary.")

    run_config = InferenceConfigContainer(
        model=config,
        checkpoint=checkpoint,
        inference=InferenceSetupConfig(),
        tokenizer=TokenizerConfig(
            tokenizer_type="HuggingFaceTokenizer",
            tokenizer_model=tokenizer_model,
            padded_vocab_size=padded_vocab_size,
            trust_remote_code=trust_remote_code,
        ),
    )
    run_config.finalize()
    set_run_config(run_config)
    initialize_on = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = _build_model(config, device=initialize_on)
    load_checkpoint([model], None, None)
    model.eval()
    return model, run_config, tokenizer, directory


def save_native_model(model, run_config: InferenceConfigContainer, tokenizer) -> None:
    """Write tokenizer assets and a fresh native training checkpoint."""
    destination = Path(run_config.checkpoint.save)
    iteration_directory = Path(get_checkpoint_name(str(destination), 0, return_base_dir=True))

    def save_assets() -> None:
        destination.mkdir(parents=True, exist_ok=False)
        tokenizer.save_pretrained(iteration_directory / "tokenizer")

    # Publish the tokenizer before the native writer publishes its checkpoint tracker.
    dist.broadcast_from("prepare native PTQ output", save_assets)
    run_config.tokenizer.tokenizer_model = str(iteration_directory / "tokenizer")
    save_checkpoint(0, [model], None, None, 0)
