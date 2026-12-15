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

"""End-to-end fixed PTQ and training checkpoint restore using synthetic data."""

import importlib
import json
from pathlib import Path

import datasets.config
import torch
from megatron.core import dist_checkpointing, parallel_state, tensor_parallel
from megatron.core.post_training.modelopt.checkpointing import restore_sharded_modelopt_state
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.checkpointing import load_checkpoint, save_checkpoint
from megatron.training.config import (
    CheckpointConfig,
    InferenceConfigContainer,
    InferenceSetupConfig,
)
from megatron.training.global_vars import destroy_global_vars, set_run_config
from megatron.training.models.base import ModelConfig
from megatron.training.models.gpt import GPTModelConfig
from megatron.training.utils.checkpoint_utils import (
    get_checkpoint_run_config_filename,
    read_run_config,
)
from transformers import AutoTokenizer

from modelopt.torch.quantization.nn import TensorQuantizer

_EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "megatron_lm"


def _build_model(config):
    groups = parallel_state.initialize_model_parallel()
    tensor_parallel.model_parallel_cuda_manual_seed(1234)
    return config.get_builder_cls()(config).build_distributed_models(
        pg_collection=groups, wrap_with_ddp=False, mixed_precision_wrapper=None
    )


def test_fixed_ptq_round_trip(tmp_path, monkeypatch, distributed_setup_size_1, tiny_tokenizer_path):
    monkeypatch.setattr(datasets.config, "HF_DATASETS_OFFLINE", True)
    monkeypatch.syspath_prepend(str(_EXAMPLE))
    quantize = importlib.import_module("quantize")

    tokenizer = AutoTokenizer.from_pretrained(tiny_tokenizer_path)
    source = tmp_path / "source"
    destination = tmp_path / "ptq"
    calibration_data = tmp_path / "calibration.jsonl"
    calibration_data.write_text(
        json.dumps({"text": "A short document for calibration. " * 32}) + "\n"
    )

    model_config = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            ffn_hidden_size=64,
            transformer_impl="transformer_engine",
            normalization="RMSNorm",
            gradient_accumulation_fusion=False,
        ),
        vocab_size=len(tokenizer),
        should_pad_vocab=True,
        seq_length=32,
        share_embeddings_and_output_weights=True,
    )
    source_config = InferenceConfigContainer(
        model=model_config,
        inference=InferenceSetupConfig(),
        checkpoint=CheckpointConfig(
            save=str(source), save_optim=False, save_rng=False, save_tokenizer_assets=False
        ),
    )
    try:
        set_run_config(source_config)
        source_config.finalize()
        save_checkpoint(1, _build_model(model_config), None, None, 0)
        parallel_state.destroy_model_parallel()
        destroy_global_vars()

        quantize.main(
            quantize.get_args(
                [
                    "--megatron_checkpoint",
                    str(source),
                    "--export_megatron_path",
                    str(destination),
                    "--tokenizer_model",
                    str(tiny_tokenizer_path),
                    "--quant_cfg",
                    "INT8_DEFAULT_CFG",
                    "--calib_dataset_name",
                    str(calibration_data),
                    "--calib_num_samples",
                    "1",
                    "--seq_length",
                    "16",
                ]
            )
        )
        parallel_state.destroy_model_parallel()
        destroy_global_vars()

        assert (destination / "latest_checkpointed_iteration.txt").read_text().strip() == "0"
        iteration = destination / "iter_0000000"
        assert dist_checkpointing.check_is_distributed_checkpoint(str(iteration / "modelopt_state"))
        assert (iteration / "tokenizer" / "tokenizer_config.json").is_file()

        metadata = read_run_config(get_checkpoint_run_config_filename(str(iteration)))
        restored_config = ModelConfig.from_dict(metadata["model"])
        restored = InferenceConfigContainer(
            model=restored_config,
            inference=InferenceSetupConfig(),
            checkpoint=CheckpointConfig(
                load=str(destination), finetune=True, load_optim=False, load_rng=False
            ),
        )
        set_run_config(restored)
        restored.finalize()
        model_chunks = _build_model(restored_config)
        restore_sharded_modelopt_state(model_chunks, iteration)
        load_checkpoint(model_chunks, None, None)
        (model,) = model_chunks

        assert any(
            isinstance(module, TensorQuantizer) and module.is_enabled and module.amax is not None
            for name, module in model.named_modules()
            if name.endswith("input_quantizer")
        )
        tokens = tokenizer("A short document.", return_tensors="pt").input_ids.cuda()
        positions = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
        model.train()
        loss = model(tokens, positions, None, labels=tokens).mean()
        loss.backward()
        assert torch.isfinite(loss)
        assert model.decoder.layers[0].self_attention.linear_qkv.weight.grad is not None
    finally:
        parallel_state.destroy_model_parallel()
        destroy_global_vars()
