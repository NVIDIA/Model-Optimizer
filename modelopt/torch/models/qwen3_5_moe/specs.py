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

"""Qwen3.5-MoE specs (HF model type ``qwen3_5_moe``)."""

from ..specs import ModelSpec, MoESpec, SoloSpecSpec, register

__all__: list[str] = []

# Every projection of the attention and Gated DeltaNet layers, as the authors' Qwen3.6-35B-A3B
# adapter; the experts and the vision tower stay frozen. Validated, like Qwen3.5, on transformers'
# torch reference of the gated delta rule. Shared with ``qwen3_5_moe_text``.
_QWEN3_5_MOE_SOLOSPEC_SPEC = SoloSpecSpec(
    lora_target_modules=r".*\.(self_attn\.[qkvo]_proj|linear_attn\.(in_proj_(qkv|z|b|a)|out_proj))$",
    recurrent_mixer="linear_attn",
)

# No ExportSpec.grouped_expert_export here, which preserves pre-refactor behavior: the
# legacy get_experts_list keyed off ``type(root_model).__name__.lower()``, and
# "qwen3_5moeforcausallm" matched none of its qwen substrings (the "_5" breaks
# "qwen3moeforcausallm"), so Qwen3.5-MoE raised NotImplementedError there. The layout
# looks identical to qwen3_moe, so enabling it is likely correct -- but that is a
# behavior change and belongs in its own PR with validation.
register(
    ModelSpec(
        model_type="qwen3_5_moe",
        min_transformers_version="5.5",
        moe_spec=MoESpec(
            block_names=("Qwen3_5MoeSparseMoeBlock",),
            expert_linear_names=("gate_proj", "down_proj", "up_proj"),
            gate_up_pair=("gate_proj", "up_proj"),
        ),
        solospec_spec=_QWEN3_5_MOE_SOLOSPEC_SPEC,
    )
)
