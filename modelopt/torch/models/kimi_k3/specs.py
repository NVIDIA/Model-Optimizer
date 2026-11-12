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

"""Kimi-K3's spec: a remote-code VLM on kimi_linear, whose packed MXFP4 experts decompress as they load."""

from ..specs import EPSpec, ModelSpec, register
from .ep import BASE_MODEL_EP_PLAN, MODEL_TYPE, make_buildable, prepare, prepare_refusal

__all__: list[str] = []

register(
    ModelSpec(
        model_type=MODEL_TYPE,
        modeling_source="remote_code",
        # vLLM builds these unquantized (vllm/models/kimi_k3/nvidia); the two latent MoE projections
        # only up to the model card's image, as main quantizes them since vllm-project/vllm#57430.
        serving_unquantized=(
            "*.block_sparse_moe.routed_expert_down_proj",
            "*.block_sparse_moe.routed_expert_up_proj",
            "*.self_attention_res_proj",
            "*.mlp_res_proj",
            "*.output_attn_res_proj",
            "*.self_attn.[qkv]_conv1d",
        ),
        ep_spec=EPSpec(
            prepare=prepare,
            prepare_refusal=prepare_refusal,
            prepared_ep_plan=BASE_MODEL_EP_PLAN,
            plan_config_attr="text_config",
            make_buildable=make_buildable,
            decompressed_formats=("compressed-tensors",),
            # prepare's patches to the checkpoint's remote code were validated on this release.
            requires_transformers="5.13",
        ),
    )
)
