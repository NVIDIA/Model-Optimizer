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

"""Qwen3.5-MoE text-only specs (HF model type ``qwen3_5_moe_text``).

``AutoModelForCausalLM`` loads a Qwen3.5-MoE checkpoint's language model alone, whose root
``model_type`` is ``qwen3_5_moe_text``; the vision-language model's is ``qwen3_5_moe``. What
SoloSpec knows is the same for both, so it is imported from ``qwen3_5_moe`` rather than restated.
The MoE layout stays with ``qwen3_5_moe`` alone, which keeps quantization and export unchanged.
"""

from ..qwen3_5_moe.specs import _QWEN3_5_MOE_SOLOSPEC_SPEC
from ..specs import ModelSpec, register

__all__: list[str] = []

register(
    ModelSpec(
        model_type="qwen3_5_moe_text",
        min_transformers_version="5.5",
        solospec_spec=_QWEN3_5_MOE_SOLOSPEC_SPEC,
    )
)
