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

"""Qwen3.5 specs (HF model type ``qwen3_5``)."""

from ..specs import ModelSpec, SoloSpecSpec, register

__all__: list[str] = []

# Gated DeltaNet and attention layers; the checkpoints are vision-language wrappers, whose vision
# tower the target names leave out. Validated with transformers' torch reference of the gated delta
# rule, not flash-linear-attention's kernels (see the SoloSpec doc).
# Shared with ``qwen3_5_text``, the type of the language model loaded alone.
_QWEN3_5_SOLOSPEC_SPEC = SoloSpecSpec(
    lora_target_modules=r".*\.(self_attn\.o_proj|linear_attn\.out_proj)$",
    recurrent_mixer="linear_attn",
)

register(
    ModelSpec(
        model_type="qwen3_5",
        min_transformers_version="5.5",
        solospec_spec=_QWEN3_5_SOLOSPEC_SPEC,
    )
)
