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

"""Shared module policy and checkpoint support for linear-attention QAT."""

import fnmatch

from modelopt.torch.opt.conversion import ApplyModeError
from modelopt.torch.utils import get_unwrapped_name

from ..config import QuantizerAttributeConfig
from ..linear_attention.config import LinearAttentionConfig
from ..linear_attention.utils import validate_fp4_state
from ..nn import QuantModule, TensorQuantizer

__all__ = []


def _linear_attention_modules(model):
    return {
        get_unwrapped_name(name, model): module
        for name, module in model.named_modules()
        if isinstance(module, _LinearAttentionQuantMixin)
    }


def _apply_linear_attention_policy(model, config):
    """Apply rules locally, like quant_cfg; a PP/VPP chunk may have no matches."""
    modules = _linear_attention_modules(model)
    # getattr also handles pickled configs that predate the policy field.
    for entry in getattr(config, "linear_attention", []):
        matches = [name for name in modules if fnmatch.fnmatch(name, entry.module_name)]
        for name in matches:
            modules[name].linear_attention_config = entry.cfg.model_copy(deep=True)


def _validate_linear_attention(model):
    """Validate configured modules after both policy and quantizers are assigned."""
    modules = _linear_attention_modules(model).values()
    for module in modules:
        module.validate_linear_attention()
        module._validate_linear_attention_config()


def validate_state_recipe(model, config):
    """Check every local state against the expected recipe after restore or before export."""
    from ..model_quant import _targets_linear_attention_quantizer

    rules = config.linear_attention
    if len(rules) != 1 or rules[0].module_name != "*" or not rules[0].cfg.rounding:
        raise ValueError("Expected a uniform FP4 state recipe")
    layers = _linear_attention_modules(model)
    if not layers:
        raise ValueError("FP4 state requires a supported GDN or KDA layer")
    states = set()
    for name, layer in layers.items():
        state = layer._linear_attn_state
        handle = layer.linear_attention_quantizer_names[0]
        path = f"{name}.{handle}" if name else handle
        if (
            layer.linear_attention_config != rules[0].cfg
            or not _targets_linear_attention_quantizer(path, layer, config)
            or not state.is_enabled
            or not state._if_quant
        ):
            raise ValueError(f"Missing or mismatched FP4 state quantizer on {name}")
        layer.validate_linear_attention()
        states.add(state)
    return states


def _linear_attention_state(model, config):
    modules = _linear_attention_modules(model)
    # A saved mapping must cover every local module, even an explicit default policy.
    if not getattr(config, "linear_attention", []) and not any(
        m.linear_attention_config.rounding for m in modules.values()
    ):
        return None
    return {name: module.linear_attention_config.model_dump() for name, module in modules.items()}


def _restore_linear_attention_policy(model, saved_policies):
    """Restore saved policies; modelopt_post_restore validates the completed state."""
    if saved_policies is None:
        return
    modules = _linear_attention_modules(model)
    if saved_policies.keys() != modules.keys():
        raise ApplyModeError("Saved linear_attention policies do not match the restored modules")
    for name, policy in saved_policies.items():
        modules[name].linear_attention_config = LinearAttentionConfig(**policy)


def _restore_legacy_linear_attention_quantizers(model, quantizer_state):
    """Keep newly introduced, disabled handles loadable from older checkpoints."""
    for name, module in _linear_attention_modules(model).items():
        for handle in module.linear_attention_quantizer_names:
            key = f"{name}.{handle}" if name else handle
            quantizer = getattr(module, handle)
            if key not in quantizer_state and not quantizer.is_enabled:
                quantizer_state[key] = quantizer.get_modelopt_state()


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
