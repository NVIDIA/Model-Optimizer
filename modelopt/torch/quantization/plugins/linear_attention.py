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

"""Common training phase and quantizer handles for linear attention."""

from ..config import QuantizerAttributeConfig
from ..linear_attention.config import LinearAttentionConfig
from ..linear_attention.utils import validate_fp4_state
from ..nn import QuantModule, TensorQuantizer

__all__ = []


class _LinearAttentionQuantMixin(QuantModule):
    linear_attention_quantizer_names: tuple[str, ...] = ()

    def _setup(self):
        for name in self.linear_attention_quantizer_names:
            self._register_temp_attribute(
                name, TensorQuantizer(QuantizerAttributeConfig(enable=False))
            )
        self._register_temp_attribute("linear_attention_config", LinearAttentionConfig())
        self._register_temp_attribute("_linear_attention_prefill_lengths", None)
        self._register_temp_attribute("_linear_attention_sequence_lengths", None)
        self._register_temp_attribute("_linear_attention_cu_seqlens", None)

    @property
    def _linear_attn_state(self):
        return getattr(self, self.linear_attention_quantizer_names[0])

    @property
    def linear_attention_is_enabled(self):
        """Retain an unquantized serving baseline only inside an explicit phase."""
        return any(
            getattr(self, name).is_enabled for name in self.linear_attention_quantizer_names
        ) or (
            self.linear_attention_config.backend == "serving"
            and self._linear_attention_prefill_lengths is not None
        )

    def validate_linear_attention(self):
        """Validate quantizer contracts shared by GDN and KDA."""
        if self._linear_attn_state.is_enabled:
            if self.linear_attention_config.rounding is None:
                raise ValueError("A K128 state handle requires an explicit FP4 rounding policy")
            validate_fp4_state(self._linear_attn_state)
        if any(
            getattr(self, name).is_enabled for name in self.linear_attention_quantizer_names[1:]
        ):
            raise ValueError("FP4 state quantization cannot be combined with GDN W quantization")

    def _validate_linear_attention_config(self):
        """Check framework settings at conversion/forward, without restricting offline restore."""

    def validate_linear_attention_execution(self):
        """Check framework execution restrictions at forward, not conversion or restore."""

    def modelopt_post_restore(self, prefix=""):
        """Validate the restored numerical policy and quantizers."""
        super().modelopt_post_restore(prefix)
        self.validate_linear_attention()
