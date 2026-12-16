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

"""DeepSeek-V3.2 specs (HF model type ``deepseek_v32``)."""

from ..deepseek.specs import GENERATION_UNSUPPORTED
from ..specs import ExportSpec, ModelSpec, PTQSpec, register

__all__: list[str] = []

# No MoE section, so those lookups find none, as they did before this type had a spec.
register(
    ModelSpec(
        model_type="deepseek_v32",
        min_transformers_version="5.11",
        ptq_spec=PTQSpec(generation_unsupported=GENERATION_UNSUPPORTED),
        # vLLM's DeepSeek-V3.2 attention (shared with GLM-5) is the MLA layer itself.
        export_spec=ExportSpec(kv_scales_on_attention=True),
    )
)
