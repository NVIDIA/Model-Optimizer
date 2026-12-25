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

"""Expert parallelism for Kimi-K3 (``kimi_k3``), by patching the checkpoint's own remote code.

transformers ships no model that builds Kimi-K3 (its ``kimi_linear``, 5.17+, is the text-only Kimi
Linear, without K3's latent experts or ``situ``), so ``prepare`` fuses the remote MoE block's experts
behind transformers' experts interface. Needs transformers 5.13+, and fla-core for the KDA layers.
"""

import torch
import torch.nn as nn

from modelopt.torch.utils import print_rank_0

from .. import _onfly_decompress
from .._remote_code import keep_patched, stage_full_remote_closure
from ._remote_fixes import (
    _find_module_defining,
    _install_output_recorder_shim,
    _patch_attn_res_projections,
    _patch_kda_a_log,
    _patch_kda_beta_sigmoid,
    _patch_kimi_cache_get_mask_sizes,
    _shim_create_causal_mask,
    _shim_tie_weights_kwargs,
)

# The model type the spec registers.
MODEL_TYPE = "kimi_k3"
# Its kimi_linear backbone's model type, which the fused-expert converters register under.
BACKBONE_MODEL_TYPE = "kimi_linear"

# The EP plan, relative to the language model. No router entry: KimiMoEGate picks global expert ids
# over the replicated router weight.
BASE_MODEL_EP_PLAN = {
    "layers.*.block_sparse_moe.experts.gate_up_proj": "grouped_gemm",
    "layers.*.block_sparse_moe.experts.down_proj": "grouped_gemm",
    "layers.*.block_sparse_moe.experts": "moe_tp_experts",
}


def _find_remote_module(package: str):
    """The loaded module in ``package`` that defines ``KimiSparseMoeBlock``, or ``None``."""
    return _find_module_defining("KimiSparseMoeBlock", package)


def _build_fused_experts_class(kmod):
    """Fused ``[E, out, in]`` experts behind transformers' experts interface, with the remote gate."""
    from transformers.integrations.moe import use_experts_implementation

    SituAndMul = kmod.SituAndMul  # noqa: N806 (a class, keeping its own name)
    _get_situ = kmod._get_situ_activation_params

    class KimiK3Experts(nn.Module):
        def __init__(self, config, hidden_dim):
            super().__init__()
            self.num_experts = config.num_experts
            # The latent width under latent MoE, else the hidden one.
            self.hidden_dim = hidden_dim
            self.intermediate_dim = config.moe_intermediate_size
            self.gate_up_proj = nn.Parameter(
                torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
            )
            self.down_proj = nn.Parameter(
                torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
            )
            # What the experts forwards read (use_experts_implementation sets them too).
            self.has_gate = True
            self.has_bias = False
            self.is_transposed = False
            if getattr(config, "hidden_act", None) == "situ":
                beta, linear_beta = _get_situ(config)
                self._situ = SituAndMul(beta=beta, linear_beta=linear_beta)
            else:
                self._situ = None

        def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
            # SituAndMul takes the whole [gate; up] row, which is gate_up_proj's [w1; w3].
            if self._situ is not None:
                return self._situ(gate_up)
            gate, up = gate_up.chunk(2, dim=-1)
            return nn.functional.silu(gate) * up

    # No forward of its own: grouped_mm, batched_mm or torch_a2a runs it, and "eager" raises.
    use_experts_implementation(KimiK3Experts, is_transposed=False, has_bias=False, has_gate=True)
    return KimiK3Experts


def _patch_kimi_moe_block(kmod) -> None:
    """Swap ``KimiSparseMoeBlock``'s per-expert experts for the fused module. Idempotent."""
    Block = kmod.KimiSparseMoeBlock  # noqa: N806 (a class, keeping its own name)
    if getattr(Block, "_kimi_k3_ep_patched", False):
        return
    FusedExperts = _build_fused_experts_class(kmod)  # noqa: N806 (a class, keeping its own name)

    _orig_init = Block.__init__
    _orig_forward = Block.forward

    def _init(self, config, *args, **kwargs):
        _orig_init(self, config, *args, **kwargs)
        # Kimi-K3's config has no use_latent_moe field: the block decides it, so read it off that.
        del self.experts
        width = config.routed_expert_hidden_size if self.use_latent_moe else config.hidden_size
        self.experts = FusedExperts(config, width)

    def _forward(self, hidden_states):
        if isinstance(self.experts, nn.ModuleList):
            # Built before the patch: keep its own forward.
            return _orig_forward(self, hidden_states)
        identity = hidden_states
        orig_shape = hidden_states.shape
        topk_idx, topk_weight = self.gate(hidden_states)
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        if self.use_latent_moe:
            hidden_states = self.routed_expert_down_proj(hidden_states)
        y = self.experts(hidden_states, topk_idx, topk_weight)
        if self.use_latent_moe:
            if self.latent_moe_use_norm:
                y = self.routed_expert_norm(y)
            y = self.routed_expert_up_proj(y)
        y = y.reshape(orig_shape)
        if self.config.num_shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y

    Block.__init__ = _init
    Block.forward = _forward
    Block._kimi_k3_ep_patched = True
    print_rank_0("[kimi_k3] patched KimiSparseMoeBlock: fused experts + ExpertsInterface forward")


def _patch_remote_module(module) -> bool:
    """Patch Kimi-K3's remote classes and advertise their dynamically installed experts."""
    from transformers import PreTrainedModel

    changed = False
    block = getattr(module, "KimiSparseMoeBlock", None)
    if block is not None and block.__module__ == module.__name__:
        changed = not getattr(block, "_kimi_k3_ep_patched", False)
        _patch_kimi_moe_block(module)
        _patch_kda_a_log(module)
        _patch_kda_beta_sigmoid(module)
        _patch_attn_res_projections(module)
        _shim_create_causal_mask(module)
        _patch_kimi_cache_get_mask_sizes(module)
    vlm = getattr(module, "KimiK3ForConditionalGeneration", None)
    if vlm is not None and vlm.__module__ == module.__name__:
        tie_weights = vlm.__dict__.get("tie_weights")
        changed |= tie_weights is not None and not getattr(
            tie_weights, "_kimi_k3_kwargs_shim", False
        )
        _shim_tie_weights_kwargs(module.__name__.rpartition(".")[0])
    # Transformers 5.13 checks the remote source for the experts decorator. The fused experts
    # install it at runtime, so override the capability check on the patched remote classes.
    for cls in vars(module).values():
        if (
            isinstance(cls, type)
            and cls.__module__ == module.__name__
            and issubclass(cls, PreTrainedModel)
        ):
            cls._can_set_experts_implementation = classmethod(lambda _cls: True)  # type: ignore[attr-defined]
    return changed


def _make_importable() -> None:
    """Make Kimi-K3's code import: transformers moved ``OutputRecorder`` and stages only some imports."""
    _install_output_recorder_shim()
    stage_full_remote_closure()


def make_buildable(
    hf_config, *, ckpt_path: str | None = None, trust_remote_code: bool = False, **_
) -> None:
    """What Kimi-K3's code needs to import and build here. Idempotent.

    It changes nothing the model computes, so the plan decision runs it before ``prepare``.
    """
    if ckpt_path is None or not trust_remote_code:
        return
    package = _force_load_remote_modeling(hf_config, ckpt_path, trust_remote_code).__module__
    _shim_tie_weights_kwargs(package.rpartition(".")[0])


def _force_load_remote_modeling(hf_config, ckpt_path: str, trust_remote_code: bool) -> type:
    """Import the class the ``auto_map`` names, so its module can be patched before a build."""
    class_ref = _model_class_ref(hf_config)
    if not class_ref:
        raise RuntimeError(_NO_MODEL_CLASS)
    _make_importable()
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    return get_class_from_dynamic_module(class_ref, ckpt_path, trust_remote_code=trust_remote_code)


_NO_MODEL_CLASS = (
    "kimi_k3: config.auto_map has no AutoModel/AutoModelForCausalLM entry to force-load the remote "
    "modeling"
)


def _model_class_ref(hf_config) -> str | None:
    """The model class the checkpoint's config declares in its ``auto_map``, or ``None``."""
    auto_map = getattr(hf_config, "auto_map", None) or {}
    return auto_map.get("AutoModelForCausalLM") or auto_map.get("AutoModel")


def _checkpoint_quantized(ckpt_path: str) -> bool:
    """Whether the checkpoint's ``config.json`` has a ``quantization_config``.

    A config prepared and loaded before has lost its own.
    """
    from transformers import PretrainedConfig

    # Not at module scope: the model registry imports this module, and moe imports the registry.
    from modelopt.torch.utils.moe import _SUB_CONFIG_ATTRS

    stored, _ = PretrainedConfig.get_config_dict(ckpt_path)
    return any(
        isinstance(level, dict) and level.get("quantization_config") is not None
        for level in (stored, *(stored.get(attr) for attr in _SUB_CONFIG_ATTRS))
    )


def _register_kimi_k3_conversions() -> None:
    """Fuse the checkpoint's ``w1``/``w3``/``w2`` into ``gate_up_proj``/``down_proj``. Idempotent.

    transformers builds no conversions for remote code unless they are registered.
    """
    # Without these the experts would load missing, so an ImportError must stop the load.
    from transformers.conversion_mapping import register_checkpoint_conversion_mapping
    from transformers.core_model_loading import Concatenate, MergeModulelist, WeightConverter

    def _mapping():
        return [
            WeightConverter(
                source_patterns=[
                    "block_sparse_moe.experts.*.w1.weight",
                    "block_sparse_moe.experts.*.w3.weight",
                ],
                target_patterns="block_sparse_moe.experts.gate_up_proj",
                operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
            ),
            WeightConverter(
                source_patterns="block_sparse_moe.experts.*.w2.weight",
                target_patterns="block_sparse_moe.experts.down_proj",
                operations=[MergeModulelist(dim=0)],
            ),
        ]

    # By model type only: the VLM nests two kimi_linear modules, and class names too would fuse the
    # same keys twice.
    register_checkpoint_conversion_mapping(BACKBONE_MODEL_TYPE, _mapping(), overwrite=True)
    print_rank_0(
        "[kimi_k3] registered per-expert w1/w3/w2 -> gate_up_proj/down_proj fusion for kimi_linear "
        "(custom-code conversion; tf>=5.13 skips these otherwise)"
    )


# What prepare refuses before it reads anything.
_NO_CHECKPOINT = "kimi_k3: sharded loading needs the checkpoint's path to patch its modeling code."
_UNTRUSTED = (
    "kimi_k3: sharded loading imports the checkpoint's own modeling code; "
    "load it with trust_remote_code=True."
)


def _quantized(hf_config, ckpt_path: str) -> bool:
    """Whether the experts need the decompressor, by the config or the checkpoint's own."""
    found = _onfly_decompress._find_quantization_config(hf_config) is not None
    return found or _checkpoint_quantized(ckpt_path)


def prepare_refusal(
    hf_config, *, ckpt_path: str | None = None, trust_remote_code: bool = False, **_
) -> str | None:
    """Why :func:`prepare` would refuse this checkpoint, or ``None``, without changing anything."""
    if ckpt_path is None:
        return _NO_CHECKPOINT
    if not trust_remote_code:
        return _UNTRUSTED
    if _model_class_ref(hf_config) is None:
        return _NO_MODEL_CLASS
    if not _quantized(hf_config, ckpt_path):
        return None
    return _onfly_decompress.decompression_refusal(hf_config)


def prepare_sharded(
    hf_config,
    *,
    ckpt_path: str | None = None,
    trust_remote_code: bool = False,
    **_,
):
    """Patch Kimi-K3's remote code and register conversions for its fused experts."""
    from modelopt.torch.utils.moe import require_transformers

    if ckpt_path is None:
        raise ValueError(_NO_CHECKPOINT)
    if not trust_remote_code:
        # get_class_from_dynamic_module runs the checkpoint's code without checking trust.
        raise ValueError(_UNTRUSTED)
    if _model_class_ref(hf_config) is None:
        raise RuntimeError(_NO_MODEL_CLASS)
    require_transformers("5.13", "Kimi-K3 sharded loading")
    if _quantized(hf_config, ckpt_path) and not _onfly_decompress.is_marked(hf_config):
        raise ValueError("kimi_k3: a quantized checkpoint needs its compressed-tensors config.")
    text_cfg = getattr(hf_config, "text_config", None) or hf_config
    if getattr(text_cfg, "_experts_implementation", None) == "eager":
        raise ValueError(
            "kimi_k3: fused experts cannot run with experts_implementation='eager'. "
            "Use 'grouped_mm' for whole-model FSDP2."
        )

    # This checkpoint's revision of the code; every patch is idempotent.
    package = _force_load_remote_modeling(hf_config, ckpt_path, trust_remote_code).__module__
    package = package.rpartition(".")[0]
    kmod = _find_remote_module(package)
    if kmod is None:
        raise RuntimeError(
            "kimi_k3: could not locate the loaded remote module defining KimiSparseMoeBlock to patch"
        )
    _patch_kimi_moe_block(kmod)
    # Kept on every copy of this code transformers loads: another path, or files that changed.
    vlm_module = _find_module_defining("KimiK3ForConditionalGeneration", package)
    for module in {kmod, vlm_module} - {None}:
        _patch_remote_module(module)
        keep_patched(f".{module.__name__.rpartition('.')[2]}", _patch_remote_module)

    _register_kimi_k3_conversions()
    text_cfg._experts_implementation = "grouped_mm"
    return hf_config


def prepare_ep(hf_config, **_):
    """Select all-to-all only when the load places the fused experts expert-parallel."""
    from modelopt.torch.utils.moe import register_torch_a2a

    text_cfg = getattr(hf_config, "text_config", None) or hf_config
    if not getattr(text_cfg, "base_model_ep_plan", None):
        text_cfg.base_model_ep_plan = dict(BASE_MODEL_EP_PLAN)
    register_torch_a2a()
    text_cfg._experts_implementation = "torch_a2a"
    return hf_config
