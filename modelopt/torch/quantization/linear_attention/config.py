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

"""Saved execution policy for GDN/KDA state QAT."""

from typing import Literal

from pydantic import Field, model_validator

from modelopt.torch.opt.config import ModeloptBaseConfig, ModeloptField

__all__ = ["LinearAttentionConfig", "LinearAttentionPolicyEntry"]


class LinearAttentionConfig(ModeloptBaseConfig):
    """Execution policy for FP4 states. Omit it for existing FLA and FP8 layers."""

    backend: Literal["fla", "serving"] = ModeloptField(default="fla")
    precision: Literal["vllm"] = ModeloptField(default="vllm")
    state_format: Literal["e2m1_k128_fp32_rne_norm", "e2m1_k128_fp32_zbsr"] | None = ModeloptField(
        default=None
    )

    @model_validator(mode="before")
    @classmethod
    def _upgrade_study_policy(cls, values):
        # The first normalized-state checkpoints saved a format name and an unused V tile.
        if isinstance(values, dict) and "experimental_state_format" in values:
            values = values.copy()
            previous = values.pop("experimental_state_format")
            if "state_format" in values and values["state_format"] != previous:
                raise ValueError("Conflicting FP4 state formats")
            values["state_format"] = previous
            values.pop("state_block_v", None)
            # Legacy state-only runs also stored unused prefill and replay defaults.
            if values.pop("replay_window", 1) != 1:
                raise ValueError("FP4 state checkpoints require per-token writes")
            if values.pop("solve", {}).get("method", "exact") != "exact":
                raise ValueError("Cannot restore a custom prefill solver as an FP4 state policy")
        return values

    @model_validator(mode="after")
    def _validate_state_format(self):
        if (self.backend == "serving") != (self.state_format is not None):
            raise ValueError("FP4 state quantization requires backend='serving' and a state_format")
        return self

    @property
    def rounding(self):
        """Return the selected state rounding, or None for a layer without FP4."""
        return self.state_format.removeprefix("e2m1_k128_fp32_") if self.state_format else None


class LinearAttentionPolicyEntry(ModeloptBaseConfig):
    """Assign a complete policy to supported modules matching ``module_name``.

    Rules apply in order: the last match wins, without merging fields.
    Unmatched rules are ignored locally, as with quant_cfg, so a shared recipe
    can be applied independently to pipeline stages and virtual-pipeline chunks.
    """

    module_name: str = Field(...)
    cfg: LinearAttentionConfig = ModeloptField(default=LinearAttentionConfig())
