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

"""Nemotron-H specs (HF model type ``nemotron_h``)."""

from ..specs import EPSpec, ExportSpec, ModelSpec, MoESpec, PTQSpec, SoloSpecSpec, register

__all__: list[str] = []

# Ungated experts, so ``up_proj``/``down_proj`` rather than a gate/up pair. The gate emits logits and
# the MoE block runs its own group-limited top-k, so the plan has no router entry and the experts
# receive global expert ids -- which the expert-parallel all-to-all experts forward routes on. The
# loader gives the container that forward, as it does DeepSeek-V3's, whose plan is the same case.
BASE_MODEL_EP_PLAN = {
    "layers.*.mixer.experts.up_proj": "grouped_gemm",
    "layers.*.mixer.experts.down_proj": "grouped_gemm",
    "layers.*.mixer.experts": "moe_tp_experts",
}

# The hybrid SSM/Mamba modeling code does not work with accelerate's big model inference when several
# GPUs are used, in the checkpoint's own code and in transformers' port from v5.3.
GENERATION_UNSUPPORTED = (
    "its hybrid SSM modeling code does not work with accelerate's big model inference "
    "on several GPUs"
)

register(
    ModelSpec(
        model_type="nemotron_h",
        min_transformers_version="5.5",
        ptq_spec=PTQSpec(generation_unsupported=GENERATION_UNSUPPORTED),
        export_spec=ExportSpec(grouped_expert_export=True, remote_config_rejects_native=True),
        ep_spec=EPSpec(base_model_ep_plan=BASE_MODEL_EP_PLAN),
        moe_spec=MoESpec(
            # NemotronHMOE experts (NemotronHMLP) use up_proj and down_proj only (no gate).
            block_names=("NemotronHMOE",),
            expert_linear_names=("up_proj", "down_proj"),
        ),
        solospec_spec=SoloSpecSpec(
            # PEFT refuses a LoRA on a Mamba out_proj because HF's fused training kernel reads
            # out_proj.weight directly and would skip it; draft mode always runs with a cache, which
            # never takes that kernel.
            lora_target_modules=r".*\.mixer\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj)$",
            recurrent_mixer="mixer",
            config_defaults=(("solospec_serving_dt_limit", True),),
        ),
    )
)
