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

"""Pydantic schemas for HF-trainer-based speculative-decoding experiments.

These are the typed section models used inside speculative-decoding recipes
(:class:`modelopt.recipe.config.ModelOptEagleRecipe` /
:class:`modelopt.recipe.config.ModelOptDFlashRecipe`). They mirror the HF dataclasses used
by :mod:`examples/speculative_decoding/main.py` so that recipe YAMLs are Pydantic-validated
at load time.

The module is pure Pydantic schema with no runtime dependencies on ``transformers``,
``torch``, or ``accelerate`` — distributed-environment resolution (``WORLD_SIZE`` lookup,
``ParallelismConfig`` construction) is the caller's responsibility, see
``init_distributed_env`` in ``examples/speculative_decoding/main.py``.
"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = ["DataArguments", "ModelArguments", "SoloSpecDataArguments", "TrainingArguments"]


class ModelArguments(BaseModel):
    """Arguments for loading the base HF model."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_name_or_path: str | None = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    use_fake_base_for_offline: bool = False
    trust_remote_code: bool = False
    # Optional config field overrides applied to the loaded model config (and its
    # text_config) before instantiation. Needed for checkpoints whose config doesn't
    # round-trip cleanly through transformers (e.g. Cosmos3's Qwen3-VL text tower,
    # where intermediate_size/num_key_value_heads don't propagate from text_config).
    config_overrides: dict | None = None


class DataArguments(BaseModel):
    """Arguments for the training dataset."""

    model_config = ConfigDict(extra="forbid")

    # Derived in ``_check_mode_requirements`` from the data-source fields; accepted as input
    # only for backward compatibility (existing ``mode:`` keys / overrides), then overwritten.
    mode: Literal["online", "offline", "streaming", "sparse"] | None = None
    data_path: str | None = None
    offline_data_path: str | None = None
    # Dump-key -> model feature-name mapping; defaults to the EAGLE schema.
    offline_feature_key_mapping: dict[str, str] | None = None
    # Dumped top-k teacher deployment policy (external draft mode); see sparse_data.py.
    sparse_data_path: str | None = None
    # Oversample sources by their ``source`` field, e.g. {"cnn": 5.0}. Weight by tokens,
    # not rows: response lengths differ by an order of magnitude across sources.
    sparse_source_weights: dict[str, float] | None = None
    # Where to build the memmapped cache. Defaults to a .sparse_cache beside the shards,
    # which fails when the dump lives on a read-only mount -- the normal case for a shared
    # corpus -- and leaves concurrent runs over the same shards fighting over one cache.
    sparse_cache_dir: str | None = None
    # Share of the sparse-policy records held out as the trainer's eval set. 0 disables it.
    sparse_eval_fraction: float = 0.0
    lazy_preprocess: bool = True
    draft_vocab_cache: str | None = None
    chat_template: str | None = None
    vlm_img_dir: str | None = None
    vlm_processor: str | None = None
    sample_size: int = -1
    streaming_server_url: str | None = None
    streaming_model_name: str | None = None
    # Set for a draft whose top aux layer already is the base's last layer (e.g. the released
    # Nemotron-3.5 DSpark draft: aux ids [1,5,19,29,41,51], zero-based, on a 52-layer base).
    # vLLM captures each layer once, so there is no distinct extra plane for the base hidden
    # and the final plane must serve both roles.
    final_aux_is_base_hidden: bool = False

    @field_validator("offline_feature_key_mapping")
    @classmethod
    def _check_feature_targets(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        reserved = {"input_ids", "attention_mask", "loss_mask", "labels", "base_hidden_prenorm"}
        if value and len(set(value.values())) != len(value):
            raise ValueError("offline_feature_key_mapping must have unique destinations")
        if value and (conflicts := reserved.intersection(value.values())):
            raise ValueError(
                f"offline_feature_key_mapping cannot overwrite batch fields: {sorted(conflicts)}"
            )
        return value

    @field_validator("sample_size")
    @classmethod
    def _check_sample_size(cls, v: int) -> int:
        if v == 0 or v < -1:
            raise ValueError("sample_size must be -1 (use all samples) or a positive integer")
        return v

    @model_validator(mode="after")
    def _check_mode_requirements(self) -> Self:
        # Always recompute from the data-source fields, never trust an incoming ``mode``: a
        # value stored by an earlier validation can go stale across a recipe dump/reload +
        # override round-trip and silently select the wrong training path.
        has_offline = self.offline_data_path is not None
        has_streaming = self.streaming_server_url is not None
        has_sparse = self.sparse_data_path is not None
        if sum([has_offline, has_streaming, has_sparse]) > 1:
            raise ValueError(
                "ambiguous: set only one of data.offline_data_path / "
                "data.streaming_server_url / data.sparse_data_path"
            )
        self.mode = (
            "sparse"
            if has_sparse
            else "offline"
            if has_offline
            else "streaming"
            if has_streaming
            else "online"
        )
        if not 0.0 <= self.sparse_eval_fraction < 1.0:
            raise ValueError("data.sparse_eval_fraction must be in [0, 1)")
        if self.sparse_eval_fraction and self.mode != "sparse":
            raise ValueError("data.sparse_eval_fraction needs data.sparse_data_path")
        if self.mode == "streaming" and not self.streaming_model_name:
            raise ValueError(
                "data.mode='streaming' requires data.streaming_server_url and "
                "data.streaming_model_name"
            )
        return self


class SoloSpecDataArguments(DataArguments):
    """Arguments for SoloSpec's corpus of the verifier's own completions."""

    # Completion tokens a record trains on at most; None trains on whole completions.
    max_completion_tokens: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _reject_unused_fields(self) -> Self:
        used = ("data_path", "mode", "chat_template", "sample_size")
        unused = [
            name
            for name, field in DataArguments.model_fields.items()
            if name not in used and getattr(self, name) != field.default
        ]
        if unused:
            raise ValueError(
                f"SoloSpec does not use data.{', data.'.join(unused)}: it trains with the base "
                "model in the loop, on JSONL chat or pre-tokenized records."
            )
        return self


class TrainingArguments(BaseModel):
    """Speculative-decoding extensions on top of ``transformers.TrainingArguments``.

    HF trainer fields (``learning_rate``, ``num_train_epochs``, ...) flow through as extras
    via ``extra='allow'`` — they're re-validated later when the dict is passed to
    ``HfTrainingArguments(**recipe.training.model_dump())`` in main.py.
    """

    model_config = ConfigDict(extra="allow")

    training_seq_len: int = 2048
    estimate_ar: bool = False
    ar_validate_steps: int = 1000
    answer_only_loss: bool = False
    cp_size: int = 1
    dp_shard_size: int | None = None
    # Off: take batches as workers finish them so one slow fetch does not stall every DDP rank;
    # CP and full_determinism force it on. Mirrors HF's field (transformers>=5.15) so older
    # versions accept it.
    dataloader_in_order: bool = False
    # Stop (and save) at this step, 0 for never; max_steps stays the learning-rate schedule length.
    stop_step: int = 0
