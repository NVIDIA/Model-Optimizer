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

"""Qwen3.5 specifics of SoloSpec: a warning on Gated DeltaNet kernels it is not validated with."""

import importlib.util

from modelopt.torch.speculative.plugins.solospec_families import register_modeling
from modelopt.torch.utils import warn_rank_0

# Registers on import; exports nothing.
__all__: list[str] = []


def warn_on_gated_deltanet_kernels(_model):
    """Warn if transformers runs the gated delta rule with kernels not validated for SoloSpec.

    transformers takes flash-linear-attention's kernels whenever ``fla.ops.gated_delta_rule``
    imports; this warns rather than refuses, as containers ship them.
    """
    try:
        fla_kernels = importlib.util.find_spec("fla.ops.gated_delta_rule") is not None
    except ImportError:  # find_spec imports fla.ops first, which fails without fla-core
        fla_kernels = False
    if fla_kernels:
        warn_rank_0(
            "SoloSpec is validated with transformers' torch reference of the gated delta rule, "
            "not with flash-linear-attention's kernels, which transformers runs when fla-core is "
            "installed: uninstall fla-core and flash-linear-attention to train as validated."
        )


for _model_type in ("qwen3_5", "qwen3_5_text"):
    register_modeling(_model_type, match_serving_numerics=warn_on_gated_deltanet_kernels)
