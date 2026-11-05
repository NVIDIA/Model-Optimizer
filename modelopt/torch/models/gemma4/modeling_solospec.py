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

"""Gemma-4 specifics of SoloSpec: the draft pass's expert routing."""

from modelopt.torch.speculative.plugins.solospec_families import register_modeling, route_topk

# Registers on import; exports nothing.
__all__: list[str] = []


def draft_topk(model, k: int):
    """Route each token of a draft forward to its top k experts.

    Gemma-4's routers read ``top_k_experts`` from their text config on every call, renormalize the
    kept probabilities and apply the per-expert scales to them.
    """
    # Imported on use, so that importing SoloSpec does not load every family's modeling code.
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRouter

    configs = {id(m.config): m.config for m in model.modules() if isinstance(m, Gemma4TextRouter)}
    return route_topk(configs.values(), "top_k_experts", k, "Gemma-4")


for _model_type in ("gemma4", "gemma4_text"):
    register_modeling(_model_type, draft_topk=draft_topk)
