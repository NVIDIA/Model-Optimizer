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

"""Support quantization for megatron linear layers."""

import ast
import importlib
import inspect
import io
import re
import textwrap
import types
from contextlib import contextmanager, suppress
from functools import cache, partial
from typing import Any

import megatron.core.parallel_state as mcore_parallel
import megatron.core.tensor_parallel.layers as megatron_parallel
import megatron.core.transformer.mlp as megatron_mlp
import megatron.core.transformer.moe.experts as megatron_moe
import megatron.core.transformer.moe.shared_experts as megatron_shared_experts
import torch
from megatron.core.dist_checkpointing.utils import replace_prefix_for_sharding
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelGroupedLinear,
    TEColumnParallelLinear,
    TEDotProductAttention,
    TELayerNormColumnParallelLinear,
    TELinear,
    TERowParallelGroupedLinear,
    TERowParallelLinear,
)
from megatron.core.models.gpt import GPTModel
from megatron.core.parallel_state import get_data_parallel_group
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from megatron.core.transformer import MegatronModule
from megatron.core.transformer.attention import Attention
from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint
from megatron.core.utils import get_pg_rank, get_pg_size, get_tensor_model_parallel_group_if_none

from modelopt.torch.opt.dynamic import DynamicModule
from modelopt.torch.opt.plugins.mcore_dist_checkpointing import register_checkpoint_tensor_owner
from modelopt.torch.opt.plugins.megatron import (
    _MegatronMLP,
    ensure_metadata_has_dp_cp_group,
    register_modelopt_extra_state_callbacks,
)
from modelopt.torch.utils import safe_load, warn_rank_0
from modelopt.torch.utils.distributed import ParallelState

from ..algorithms import AutoQuantizeGradientSearcher
from ..conversion import maybe_promote_nvfp4_static_quantizer
from ..ggml.common import (
    PINNED_IMPORTANCE_PREFIX,
    PINNED_PAYLOAD_PREFIX,
    check_pin_blocks,
    check_pin_rotation,
    pin_names,
    pins_fit,
    resize_pins,
)
from ..nn import (
    GroupedQuantizer,
    QuantModule,
    QuantModuleRegistry,
    SequentialQuantizer,
    TensorQuantizer,
)
from ..nn.modules.quant_linear import RealQuantLinear
from ..qtensor import QTensorWrapper
from ..utils import sync_moe_expert_amax
from ..utils.layerwise_calib import LayerActivationCollector
from .custom import CUSTOM_MODEL_PLUGINS, _ParallelLinear
from .gated_delta_net import GatedDeltaNetStateQuantMixin
from .transformer_engine import _QuantTEGroupedLinear, _QuantTELayerNormLinear, _QuantTELinear

try:
    from megatron.core.transformer.experimental_attention_variant.dsa import DSAttention

    HAS_DSA = True
except ImportError:
    HAS_DSA = False

try:
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet

    HAS_GDN = True
except ImportError:
    HAS_GDN = False


def _in_proj_split_mixers() -> tuple[type, ...]:
    """The Megatron mixers that save their ``in_proj`` weight split by component."""
    mixers = []
    for module, name in [
        ("megatron.core.ssm.mamba_mixer", "MambaMixer"),
        ("megatron.core.ssm.gated_delta_net.common", "_GDNBase"),
        ("megatron.core.ssm.gated_delta_product", "GatedDeltaProductMixer"),
    ]:
        with suppress(ImportError, AttributeError):
            mixers.append(getattr(importlib.import_module(module), name))
    return tuple(mixers)


__all__ = []


def _check_nvfp4_static_tp_supported(model: torch.nn.Module) -> None:
    """Raise if using NVFP4-static weight quantization with TP>1.

    Static-block _amax is shard-local but sharded_state_dict treats it as replicated.
    """
    offending = []
    for name, module in model.named_modules():
        if not isinstance(module, QuantModule):
            continue
        parallel_state = getattr(module, "parallel_state", None)
        if parallel_state is None:
            continue
        tp_group = getattr(parallel_state, "tensor_parallel_group", None)
        if tp_group is None or not tp_group.is_initialized() or tp_group.world_size() <= 1:
            continue
        weight_quantizer = getattr(module, "weight_quantizer", None)
        if weight_quantizer is None:
            continue
        leaves = (
            list(weight_quantizer)
            if isinstance(weight_quantizer, (SequentialQuantizer, GroupedQuantizer))
            else [weight_quantizer]
        )
        if any(leaf.is_nvfp4_static for leaf in leaves):
            offending.append((name, tp_group.world_size()))
    if offending:
        raise NotImplementedError(
            "Static-block NVFP4 weight quantization (e.g. MSE) is not supported with TP > 1. Please re-run with TP=1. "
            f"Offending modules (showing first 5 of {len(offending)}): {offending[:5]}"
        )


def _initialize_grouped_weight_quantizer_state(module: torch.nn.Module) -> None:
    """Create per-expert buffers as destinations for the subsequent checkpoint load."""
    grouped_leaves = [
        quantizer if isinstance(quantizer, torch.nn.Sequential) else [quantizer]
        for quantizer in [module.weight_quantizer[idx] for idx in range(module.num_gemms)]
    ]
    for sibling_leaves in zip(*grouped_leaves):
        eligible_leaves = [
            quantizer
            for quantizer in sibling_leaves
            if (
                quantizer.is_enabled
                and not quantizer.is_mx_format
                and not getattr(quantizer, "_dynamic", False)
                and not getattr(quantizer, "_lsq", False)
            )
        ]
        for state_name in ("_amax", "_global_amax"):
            reference = next(
                (
                    state
                    for quantizer in eligible_leaves
                    if (state := getattr(quantizer, state_name, None)) is not None
                ),
                None,
            )
            if reference is None:
                continue
            for quantizer in eligible_leaves:
                if getattr(quantizer, state_name, None) is None:
                    quantizer.register_buffer(state_name, torch.zeros_like(reference))


def real_quant_module_get_extra_state(self) -> dict:
    """Populating real_quantizer_state and q_tensor_state."""
    extra_state = {}

    if isinstance(self, RealQuantLinear) and isinstance(self.weight, QTensorWrapper):
        real_quantizer_state = self.weight_quantizer.get_modelopt_state()
        q_tensor_state = self.weight.get_state()
    elif isinstance(self, RealQuantLinear):
        real_quantizer_state = self.weight_quantizer.get_modelopt_state()
        q_tensor_state = {}
    else:
        real_quantizer_state = None
        q_tensor_state = None

    extra_state["modelopt_real_quantizer_state"] = real_quantizer_state
    extra_state["modelopt_q_tensor_state"] = q_tensor_state

    return extra_state


def quant_module_get_extra_state(self) -> dict:
    """Populating the extra_state when state_dict() is called.

    quantizer_state, real_quantizer_state, and q_tensor_state are usually stored
    with in the modelopt_state metadata where the keys are the full module name. The issue
    is that MCore model's full module name can change
    if pipeline-parallelism (PP) and expert-parallelism (EP)
    are changing. Alternatively, we store quantizer_state in
    QuantModule's extra_state with QuantModule.get_extra_state()
    which avoids the need to store the full module name.
    """
    # ``GPTModel.sharded_state_dict`` pops ``output_layer._extra_state`` and asserts it carries no
    # data ("Expected output layer extra state to be empty", mcore models/gpt/gpt_model.py), so an
    # output_layer with nothing quantized must contribute none. Scoped to output_layer: for every
    # other module this quantizer_state is the only record that its quantizers were disabled (e.g.
    # by auto_quantize or disable_quantizer), and dropping it would restore them enabled.
    # A disabled output_layer is still converted to RealQuantLinear by ``mtq.compress``, but its
    # weight is left uncompressed (pack_real_quantize_weight skips disabled quantizers), so there is
    # likewise no real-quant state to keep.
    if (
        getattr(self, "_modelopt_output_layer", False)
        and not isinstance(getattr(self, "weight", None), QTensorWrapper)
        and not any(isinstance(m, TensorQuantizer) and m.is_enabled for m in self.modules())
    ):
        return {}

    extra_state = {}

    quantizer_state = {}
    for name, module in self.named_modules():
        if isinstance(module, TensorQuantizer):
            quantizer_state[name] = module.get_modelopt_state()

    extra_state["modelopt_quantizer_state"] = quantizer_state
    # A gated linear_fc1's GGML pins are saved in Megatron's SwiGLU layout (not 0.49.0rc0's).
    if not getattr(self, "_legacy_ggml_pin_layout", False):
        # What sharded_state_dict() writes unless a 0.49.0rc0 checkpoint's layout was read (it stays
        # until forgotten or the next read).
        extra_state["modelopt_swiglu_ggml_pins"] = True

    # Handle real_quantizer_state and q_tensor_state
    extra_state.update(real_quant_module_get_extra_state(self))

    return extra_state


def real_quant_module_set_extra_state(self, state: Any):
    """Restore q_tensor_state when load_state_dict() is called.

    We skip restoring real_quantizer_state (if exists), since it is the same as
    the weight_quantizer fake quantizer_state.

    Finally, q_tensor_state is restored if meta device initialization is used. During
    meta-device initialization, real_quantize is not called.
    QTensorWrapper should replace the original weight parameter. Due to TP, we also need
    to adjust q_tensor_data_shape and its metadata shape attribute to use the local weight shape.

    When not using meta device initialization, real_quantize is called during compress mode
    restore where the QTensor will be recomputed based on the local weights. Hence we don't
    need to restore q_tensor_state.

    Note:
        The entire restore process can happen on meta device and be materialized later
        with to_empty(). However, to_empty() will reassign the parameter and the
        QTensorWrapper will be removed. We patch RealQuantLinear._apply to preserve
        QTensorWrapper when to_empty() is applied.
    """
    q_tensor_state = state.get("modelopt_q_tensor_state", None)

    if q_tensor_state:
        q_tensor_metadata = q_tensor_state["metadata"]
        q_tensor_metadata["shape"] = self.weight.shape
        q_tensor_data_dtype = q_tensor_state["quantized_data.dtype"]
        q_tensor_shape = self.weight.shape

        # If q_tensor_data_type is uint8, then it is compressed format of 2 elements.
        if q_tensor_data_dtype == torch.uint8:
            q_tensor_shape = list(q_tensor_shape)
            q_tensor_shape[-1] = q_tensor_shape[-1] // 2
            q_tensor_shape = torch.Size(q_tensor_shape)

        self._parameters["weight"] = QTensorWrapper(
            qtensor=torch.empty(
                q_tensor_shape,  # Use the local shape directly (TP-aware)
                dtype=q_tensor_data_dtype,
                device=self.weight.device,
            ),
            metadata=q_tensor_metadata,
        )


def quant_module_set_extra_state(self, state: Any):
    """Restore quantizer_state when load_state_dict() is called.

    With quantizer_state stored in extra_state (MCore `torch-dist`),
    set_extra_state() is used to perform the functionality
    conversion.restore_quantizer_state().
    load_state_dict() is called twice during MCore resume.
    The state_dict only contains the extra_state in the first time.
    set_extra_state() is trigger by the end of the load_state_dict()
    where QuantModule.modelopt_post_restore() will reinitialize
    amax and scalars to the correct shape.
    The 2nd load_state_dict() is loading all states including amax and
    scalars. We disable QuantModule.modelopt_post_restore() to avoid
    reinitialization since set_extra_state() is called at the end.

    We first restore all fake quantizer_state. Per QuantModule can have
    weight_quantizer, input_quantizer, and output_quantizer.

    Once all quantizer_state are resumed, modelopt_post_restore() is called
    to adjust the shape of all buffers (amax, pre_qunat_scale, _scale, ...) since
    the local shape can be different from the shape in the state due to change
    in tensor parallelism (TP).
    """
    if state is None or not self.allow_post_restore:
        return
    # TODO: Drop the 0.49.0rc0 pin layout (sharded like any column-parallel state) in a future release.
    if getattr(self, "_modelopt_sharded_extra_state_restore", False):
        # Only a sharded restore plans its weight load in the checkpoint's layout; a local state
        # dict (mto.restore()) loads this rank's tensors whatever the layout.
        self._legacy_ggml_pin_layout = "modelopt_swiglu_ggml_pins" not in state

    quantizer_state = state.get("modelopt_quantizer_state", None)

    if quantizer_state is not None:
        for name, module in self.named_modules():
            if isinstance(module, TensorQuantizer):
                quantizer_substate = quantizer_state.get(name)
                if quantizer_substate is None:
                    # Per-expert quantizers ("weight_quantizer.<i>") are saved per EP rank, so a
                    # module loaded at smaller EP (e.g. EP1 export from an EP16 ckpt) has more
                    # experts than the saved state. Per-expert properties are uniform across
                    # experts (amax rides separately as globally-indexed sharded tensors), so
                    # fall back to expert 0's state. Rewrite only the expert index right after
                    # weight_quantizer, preserving deeper suffixes (e.g. a SequentialQuantizer level
                    # weight_quantizer.<i>.<lvl>); non-expert names are left unchanged.
                    fallback = re.sub(r"(weight_quantizer)\.\d+", r"\1.0", name)
                    quantizer_substate = quantizer_state.get(fallback)
                if quantizer_substate is None:
                    continue
                maybe_promote_nvfp4_static_quantizer(module, quantizer_substate)
                module.set_from_modelopt_state(quantizer_substate, properties_only=False)
        self.modelopt_post_restore()

    # Handle real_quantizer_state and q_tensor_state
    real_quant_module_set_extra_state(self, state)

    self.allow_post_restore = False


def _create_incompatible_method(method_name: str):
    """Create a method that raises an error for incompatible flash decode methods."""

    def _incompatible_method(self, *args, **kwargs):
        raise NotImplementedError(
            f"{method_name} is not compatible with ModelOpt KV cache quantization. "
            f"KV cache quantization requires core_attention to be called. "
            f"Please raise an issue at https://github.com/NVIDIA/Model-Optimizer if you need this feature."
        )

    return _incompatible_method


def _resolve_output_layer_untied(model: torch.nn.Module) -> bool | None:
    """Whether ``output_layer`` weights are untied from the input embeddings, or None if unknown."""
    # named_modules() yields the root first, so the root's own flag wins when it has one.
    for name, module in model.named_modules():
        # Skip subtrees that do not own the language model's output_layer: the vision tower (never
        # quantized here) and a distillation teacher, which may be tied differently from the
        # student it is wrapped with.
        if "vision_model" in name or "_teacher_model" in name:
            continue
        shared = getattr(module, "share_embeddings_and_output_weights", None)
        if shared is not None:
            return not bool(shared)
    return None


def _output_layer_untied(config) -> bool:
    """Whether ``output_layer`` is untied, for use from ``sharded_state_dict``.

    Prefers the flag recorded by ``megatron_replace_quant_module_hook`` (the only source available
    under Megatron-Bridge, which has no global args store), then Megatron-LM's
    ``--untie-embeddings-and-output-weights``.
    """
    untied = getattr(config, "modelopt_output_layer_untied", None)
    if untied is not None:
        return untied
    try:
        from megatron.training import get_args as _mlm_get_args

        return bool(getattr(_mlm_get_args(), "untie_embeddings_and_output_weights", False))
    except (ImportError, AssertionError) as e:
        # ImportError: no megatron.training. AssertionError: get_args() before initialize_megatron.
        # Warn once per config rather than on every save and every load.
        if not getattr(config, "_modelopt_warned_output_layer_untied", False):
            warn_rank_0(
                f"Failed to get Megatron arg untie_embeddings_and_output_weights: {e}. "
                "Treating output_layer as tied; its quantizer state will not be saved or "
                "restored. If output_layer is in fact untied, it will be exported unquantized."
            )
            config._modelopt_warned_output_layer_untied = True
        return False


# Statement kinds of the upstream GPTModel.sharded_state_dict bodies patched below. Newer
# megatron-core also accepts an empty tensor placeholder (one more assignment).
_GPT_SSD_STATEMENTS = (
    ["Assign", "Assign", "Assign", "Assert", "Return"],
    ["Assign", "Assign", "Assign", "Assign", "Assert", "Return"],
)


def _output_layer_extra_state_has_data(entry: Any) -> bool:
    """True when a sharded state-dict entry carries a payload."""
    data = getattr(entry, "data", entry)
    if isinstance(data, torch.Tensor):
        return data.numel() > 0
    return data is not None and bool(data)


@cache
def keep_gpt_output_layer_extra_state() -> bool:
    """Keep ``output_layer._extra_state`` so a quantized ``lm_head`` can be checkpointed.

    ``GPTModel.sharded_state_dict`` drops that entry and asserts it is empty, so a quantized
    output_layer otherwise fails to save and loads back unquantized. ``@cache`` makes this
    idempotent -- the body runs once per process, so a repeat call cannot double-patch or re-warn.

    TODO: remove once megatron-core migrates GPTModel to HybridModel, expected in nemo:26.10.
    """
    try:
        src = textwrap.dedent(inspect.getsource(GPTModel.sharded_state_dict))
        func = ast.parse(src).body[0]
    except (OSError, TypeError, SyntaxError, IndexError):
        func = None  # no usable source to compare against; leave megatron-core alone
    body = func.body if isinstance(func, ast.FunctionDef) else []
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]  # docstring
    if [type(stmt).__name__ for stmt in body] not in _GPT_SSD_STATEMENTS:
        warn_rank_0(
            "GPTModel.sharded_state_dict is not the version ModelOpt patches; leaving it as is. "
            "If it does not keep a populated output_layer._extra_state, saving a quantized "
            "output_layer will fail and loading one will silently drop its quantizers."
        )
        return False

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        sharded_state_dict = super(GPTModel, self).sharded_state_dict(
            prefix, sharded_offsets, metadata
        )
        key = f"{prefix}output_layer._extra_state"
        if key in sharded_state_dict and not _output_layer_extra_state_has_data(
            sharded_state_dict[key]
        ):
            sharded_state_dict.pop(key)  # upstream behaviour for the empty placeholder
        return sharded_state_dict

    GPTModel.sharded_state_dict = sharded_state_dict
    return True


def megatron_replace_quant_module_hook(model: torch.nn.Module):
    """Configure Megatron-Core model quantization support.

    This callback is called before the QuantModule replacement to reuse the current
    custom callback infra. However, it is meant to target each QuantModule.
    Since the callback is called when megatron is installed, we do a type check on
    MegatronModule first. For each MegatronModule,
    1. We change TransformerConfig to enable heterogenous distributed checkpointing.
    2. We enable all sub- QuantModule to store quantizer_state as extra_state by
       typing-matching the QuantModuleRegistry.
    3. For Attention modules, we configure them to use core_attention path for KV cache quantization.
    """
    # sharded_state_dict backs both save and load planning, so applying this for every
    # Megatron model means no caller can forget it and lose a quantized output_layer.
    keep_gpt_output_layer_extra_state()
    untied = _resolve_output_layer_untied(model)

    def _configure_attention_for_kv_cache_quant(module: Attention):
        """Configure Attention module for KV cache quantization compatibility."""
        # Disable flash_decode if enabled - it bypasses core_attention (only called during inference)
        if getattr(module.config, "flash_decode", False):
            warn_rank_0(
                "flash_decode=True is incompatible with ModelOpt KV cache quantization. "
                "Setting flash_decode=False. Flash decode bypasses core_attention during decode phase."
            )
            module.config.flash_decode = False

        # Set dtype and device for core_attention (needed for modelopt_post_restore)
        assert hasattr(module, "core_attention"), "Attention module must have core_attention"
        param = next(iter(module.parameters()), None)
        if param is not None:
            module.core_attention.dtype = param.dtype
            module.core_attention.device = param.device

        # Patch flash_decode and flash_decode_and_prefill to raise errors
        module.flash_decode = types.MethodType(_create_incompatible_method("flash_decode"), module)
        module.flash_decode_and_prefill = types.MethodType(
            _create_incompatible_method("flash_decode_and_prefill"), module
        )

    def _register_extra_state_callbacks(model: torch.nn.Module):
        for name, module in model.named_modules():
            if type(module) in QuantModuleRegistry:
                if name.endswith("output_layer"):
                    module._modelopt_output_layer = True
                register_modelopt_extra_state_callbacks(
                    module,
                    quant_module_get_extra_state,
                    quant_module_set_extra_state,
                )

            # Configure Attention modules for KV cache quantization
            if isinstance(module, Attention):
                _configure_attention_for_kv_cache_quant(module)

    in_proj_split_mixers = _in_proj_split_mixers()
    for name, module in model.named_modules():
        if isinstance(module, in_proj_split_mixers) and hasattr(module, "in_proj"):
            # Known before any restore reads the load plan (Megatron-LM's doesn't): see
            # _MegatronParallelLinear._check_pin_reshard.
            # Before conversion, so not through modelopt_note_weight_sharding.
            module.in_proj._modelopt_weight_factory = True
        if isinstance(module, MegatronModule):
            if "vision_model" not in name:
                # We only enable hetereogenous_dist_checkpoint for language model, vision model is not quantized
                module.config.hetereogenous_dist_checkpoint = True
                # Read back via ``self.config`` in sharded_state_dict; output_layer shares its
                # parent MegatronModule's config object. The teacher may be tied differently.
                if untied is not None and "_teacher_model" not in name:
                    module.config.modelopt_output_layer_untied = untied
            _register_extra_state_callbacks(module)


CUSTOM_MODEL_PLUGINS.add(megatron_replace_quant_module_hook)


class _MegatronParallelLinear(_ParallelLinear):
    _functionals_to_replace = [
        (megatron_parallel, "linear_with_grad_accumulation_and_async_allreduce"),
        (megatron_parallel, "linear_with_frozen_weight"),
    ]

    def _setup(self):
        if not hasattr(self, "parallel_state") or self.parallel_state is None:
            data_parallel_group = None
            try:
                data_parallel_group = get_data_parallel_group(with_context_parallel=True)
            except AssertionError:
                warn_rank_0("Context parallel group is not initialized, using data parallel group")
                data_parallel_group = get_data_parallel_group()
            self.parallel_state = ParallelState(
                data_parallel_group,
                mcore_parallel.get_tensor_model_parallel_group(),
            )

        if getattr(self, "gradient_accumulation_fusion", False):
            warn_rank_0(
                "gradient_accumulation_fusion is not supported with ModelOpt quantization. "
                "Setting gradient_accumulation_fusion to False."
            )
            self.gradient_accumulation_fusion = False

        super()._setup()

    def _weight_quantizer_leaves(self):
        """Each weight with each of its leaf quantizers and that quantizer's name in this module."""
        names = {leaf: name for name, leaf in self.named_modules()}
        return [
            (weight, leaf, names[leaf])
            for weight, quantizer in self.iter_weights_for_calibration()
            for leaf in quantizer.modules()
            if isinstance(leaf, TensorQuantizer)
        ]

    def _check_pin_reshard(self, leaves, legacy: bool) -> bool:
        """Whether ``leaves``' GGML pins were saved at another TP size; raise if they'd load misplaced.

        ``leaves`` pairs each weight with its quantizer, or with the quantizer's saved state;
        ``legacy`` says the pins are in 0.49.0rc0's layout.
        """
        unfit = [
            (weight, quantizer) for weight, quantizer in leaves if not pins_fit(quantizer, weight)
        ]
        if not unfit:
            return False
        if isinstance(self.weight_quantizer, GroupedQuantizer):
            raise NotImplementedError(
                "GGML pins of grouped experts can't be loaded at another expert "
                "tensor-parallel size. Load the checkpoint at the size it was saved at."
            )
        gated_fc1 = getattr(self, "_modelopt_gated_fc1", False)
        if gated_fc1 and legacy:
            raise ValueError(
                "This checkpoint stores the GGML pins of a gated MLP in ModelOpt 0.49.0rc0's "
                "layout, which can't be loaded at another tensor-parallel size. Load it at the "
                "size it was saved at, call modelopt.torch.opt.plugins."
                "forget_megatron_checkpoint_layout on every rank after the weight load "
                "(load_modelopt_megatron_checkpoint does), and save it again with this version, "
                "which lifts this restriction (other TP limits on GGML pins still apply)."
            )
        # Pins are sharded plainly, or like a gated linear_fc1's weight; not like one Megatron
        # splits by component (e.g. a Mamba or GatedDeltaNet in_proj).
        weight_factory = getattr(self, "_modelopt_weight_factory", None)
        if weight_factory and not gated_fc1:
            raise ValueError(
                "GGML pins can't be loaded at another tensor-parallel size here: Megatron shards "
                "this layer's weight by component. Load the checkpoint at the tensor-parallel "
                "size it was saved at."
            )
        if weight_factory is None and not gated_fc1:
            # Set by ModelOpt's restore from the load plan; another restore (e.g. Megatron-LM's)
            # doesn't say how Megatron shards the weight.
            raise ValueError(
                "GGML pins can't be loaded at another tensor-parallel size through this restore, "
                "which doesn't say how Megatron shards this layer's weight. Restore with ModelOpt's "
                "restore_sharded_modelopt_state, or at the tensor-parallel size the checkpoint was "
                "saved at."
            )
        for weight, quantizer in unfit:
            check_pin_blocks(quantizer, weight, sharded_blocks=self._is_row_parallel)
        return True

    def modelopt_post_restore(self, prefix: str = ""):
        # GGML pins are restored at the saved shard's shape; the sharded load fills this rank's.
        leaves = [(weight, leaf) for weight, leaf, _ in self._weight_quantizer_leaves()]
        if self._check_pin_reshard(leaves, getattr(self, "_legacy_ggml_pin_layout", False)):
            for weight, leaf in leaves:
                resize_pins(leaf, weight)
        super().modelopt_post_restore(prefix=prefix)

    @staticmethod
    def modelopt_tensor_owner(tensor_key: str) -> str | None:
        """The module (by checkpoint key) whose layout reader alone loads ``tensor_key``: a pin's."""
        return (
            tensor_key.split(".weight_quantizer")[0]
            if PINNED_PAYLOAD_PREFIX in tensor_key
            else None
        )

    def modelopt_read_checkpoint_layout(self, state: dict, check_only: bool = False):
        """Read how a checkpoint loaded into this converted module laid out its state.

        Return the layout (whether 0.49.0rc0's), which ``modelopt_apply_checkpoint_layout`` notes.
        Raise, leaving the noted layout unchanged, if this module can't load the checkpoint's
        state; ``check_only`` only skips noting the layout.
        """
        legacy = "modelopt_swiglu_ggml_pins" not in state
        saved = state.get("modelopt_quantizer_state") or {}
        names = {name for _, _, name in self._weight_quantizer_leaves()}
        for name, substate in saved.items():
            if pin_names(substate) and name not in names:
                raise ValueError(
                    f"This checkpoint has GGML pins in {name}, which this quantized model doesn't "
                    "have (e.g. it was quantized with another recipe), so they wouldn't load. Load "
                    "it into a model that isn't quantized yet."
                )
        leaves = []
        for weight, leaf, name in self._weight_quantizer_leaves():
            substate = saved.get(name)
            if substate is None:
                continue
            # The load only fills the pins this module already has.
            if not pin_names(substate) <= pin_names(leaf):
                raise ValueError(
                    "This checkpoint has GGML pins that this quantized model has no buffers for "
                    "(e.g. its weights were never pinned), so they wouldn't load. Load it into a "
                    "model that isn't quantized yet, whose restore creates them."
                )
            # The model keeps its own rotation when it loads the pins.
            check_pin_rotation(substate, leaf, weight)
            leaves.append((weight, substate))
        self._check_pin_reshard(leaves, legacy)
        if not check_only:
            self.modelopt_apply_checkpoint_layout(legacy)
        return legacy

    def modelopt_apply_checkpoint_layout(self, layout: bool):
        """Plan keys in the layout ``modelopt_read_checkpoint_layout`` read, until forgotten."""
        self._legacy_ggml_pin_layout = layout

    def _process_quantizer_amax(self, k, v, quantizer_state_dict):
        if v.ndim == 4:
            quantizer_state_dict[k] = v.squeeze(1).squeeze(-1)
        else:
            quantizer_state_dict[k] = (
                v.view(self.weight.shape[0], -1) if v.numel() > 1 else v.view(-1)
            )

    def _process_activation_quantizer_pre_quant_scale(self, k, v, quantizer_state_dict):
        quantizer_state_dict[k] = v

    def _get_shard_axis_dict(self, state_dict):
        raise NotImplementedError

    def _parameter_to_keep_in_quantizer_state_dict(self, key):
        """Determine whether a parameter should be kept in the quantizer_state_dict.

        Used to include additional quantization parameters (e.g., _scale for real quant)
        beyond the default amax and pre_quant_scale tensors.

        Note: When adding parameters here, update _get_shard_axis_dict accordingly for sharding.
        """
        return False

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        # Ensure metadata has dp_cp_group to avoid None subscript errors
        metadata = ensure_metadata_has_dp_cp_group(metadata)

        # Only allow output_layer quantization when embeddings and output_weights are untied
        # When embedding and output_layer are sharing weights, PP>1 will have
        #    output_layer.input_quantizer._amax but TP-only does not. This lead to
        #    state_dict mismatch.
        if prefix.endswith("output_layer."):
            if not _output_layer_untied(self.config):
                return super().sharded_state_dict(prefix, sharded_offsets, metadata)

        quantizer_state_dict = {}
        for k, v in self.state_dict(prefix="", keep_vars=True).items():
            if "_quantizer" in k and "_amax" in k:
                self._process_quantizer_amax(k, v, quantizer_state_dict)
            elif k == "input_quantizer._pre_quant_scale":
                self._process_activation_quantizer_pre_quant_scale(k, v, quantizer_state_dict)
            elif (
                self._parameter_to_keep_in_quantizer_state_dict(k)
                or PINNED_PAYLOAD_PREFIX in k
                or PINNED_IMPORTANCE_PREFIX in k
            ):
                quantizer_state_dict[k] = v
            elif "quantizer" in k:
                warn_rank_0(
                    f"Quantizer state {k} is not supported for sharded_state_dict. "
                    "Please use regular state_dict."
                )
        sharded_axis_dict = self._get_shard_axis_dict(quantizer_state_dict)
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        sharded_state_dict.update(
            **make_sharded_tensors_for_checkpoint(
                quantizer_state_dict, prefix, sharded_axis_dict, sharded_offsets
            )
        )
        return sharded_state_dict

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for k in list(state_dict.keys()):
            if not any(qt + "_quantizer" in k for qt in ["weight", "input", "output"]):
                continue
            name = k.split(prefix)[-1] if prefix else k
            state_dict[k] = state_dict[k].view_as(self.state_dict()[name])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def modelopt_note_weight_sharding(self, by_factory: bool):
        """Note whether Megatron shards this layer's weight through a factory (e.g. by component)."""
        self._modelopt_weight_factory = by_factory

    def modelopt_forget_checkpoint_layout(self):
        """Plan keys in this module's own layout again.

        Only a read (on every rank) sets a checkpoint's layout and only this clears it, never a plan
        or a load, which can stop on one rank only: TP peers then still plan the same keys.
        """
        self._legacy_ggml_pin_layout = False


register_checkpoint_tensor_owner(_MegatronParallelLinear.modelopt_tensor_owner)


@QuantModuleRegistry.register(
    {megatron_parallel.ColumnParallelLinear: "megatron_ColumnParallelLinear"}
)
class _MegatronColumnParallelLinear(_MegatronParallelLinear):
    _is_column_parallel = True

    def _get_shard_axis_dict(self, state_dict):
        """Getting the sharded axis for amax and pre_quant_scale.

        By default, ColumnParallelLinear shards the output dimension (dim=0). However,
        depending the quantization algorithm, not all amax or pre_quant_scale need
        to be sharded.

        We check the quantizer.axis to decide whether an amax needs to be sharded.
        Except for dynamic block quantization (NVFP4, axis: None) or per-tensor (FP8,
        axis: None), the rest of algorithms all need to be sharded

        Prequant scaling is applied per-input-channel; hence no sharding is required.
        """
        shard_axis_dict = {}
        for k in state_dict:
            # _global_amax needs no channel shard axis (replicated scalar; for grouped experts it
            # rides with the global expert identity assigned in the grouped sharded_state_dict).
            if k.endswith("_global_amax"):
                continue
            if "weight_quantizer." in k:
                # A pinned payload's importance spans the input columns, which are not sharded here.
                if PINNED_IMPORTANCE_PREFIX in k:
                    continue
                weight_quantizer_axis = self.get_submodule(k.rsplit(".", 1)[0]).axis
                # GGML payloads are ``[out_features, in_features / block, block_bytes]``.
                if weight_quantizer_axis is not None or PINNED_PAYLOAD_PREFIX in k:
                    shard_axis_dict[k] = 0
        return shard_axis_dict


@QuantModuleRegistry.register({megatron_parallel.RowParallelLinear: "megatron_RowParallelLinear"})
class _MegatronRowParallelLinear(_MegatronParallelLinear):
    _is_row_parallel = True

    def _get_shard_axis_dict(self, state_dict):
        """Getting the sharded axis for amax and pre_quant_scale.

        By default, RowParallelLinear shards the input dimension (dim=1). However,
        depending the quantization algorithm, not all amax or pre_quant_scale need
        to be shard.

        We check the quantizer.axis to decide whether an amax needs to be sharded.
        Only static block quantization needs to be sharded and its axis is either (0,) or (0, 2).
        The first case is used in AWQ the later case is used in blocked 2D quantization.
        Dynamic block quantization (NVFP4 axis:None), per-tensor (FP8, axis: None)
        and per-channel (INT8_SQ or FP8_PER_CHANNEL, axis: 1) do not require input sharding.

        Prequant scaling is applied per-input-channel; hence it is always sharded.
        """
        shard_axis_dict = {}
        for k in state_dict:
            # _global_amax needs no channel shard axis (replicated scalar; for grouped experts it
            # rides with the global expert identity assigned in the grouped sharded_state_dict).
            if k.endswith("_global_amax"):
                continue
            if "weight_quantizer." in k:
                weight_quantizer_axis = None
                if isinstance(self.weight_quantizer, TensorQuantizer):
                    weight_quantizer_axis = self.weight_quantizer.axis
                elif "weight_quantizer.0." in k:
                    weight_quantizer_axis = self.weight_quantizer[0].axis
                elif "weight_quantizer.1." in k:
                    weight_quantizer_axis = self.weight_quantizer[1].axis
                # A pinned payload's importance spans the input columns this layer shards. GGML
                # quantizers have a tuple axis, so this is checked first.
                if PINNED_IMPORTANCE_PREFIX in k:
                    shard_axis_dict[k] = 0
                elif isinstance(weight_quantizer_axis, tuple) or PINNED_PAYLOAD_PREFIX in k:
                    shard_axis_dict[k] = 1
            if k == "input_quantizer._pre_quant_scale":
                shard_axis_dict[k] = 0
        return shard_axis_dict


@QuantModuleRegistry.register(
    {
        megatron_mlp.MLP: "megatron_MegatronMLP",
        # Its own forward keeps it from matching the MLP registration; its linear_fc1 is gated too.
        megatron_shared_experts.SharedExpertMLP: "megatron_SharedExpertMLP",
    }
)
class _QuantMegatronMLP(_MegatronMLP):
    """Module to support special handling of `linear_fc1` in `sharded_state_dict()` of MCore `MLP`."""

    _modelopt_state_keys = [
        r"weight_quantizer\.(\d+\.)*_amax$",
        r"weight_quantizer\.(\d+\.)*_scale$",
        # GGML pins have the weight's rows, so a gated linear_fc1's split into gate and up rows too.
        rf".*weight_quantizer\.(\d+\.)*{PINNED_PAYLOAD_PREFIX}\w+$",
    ]

    @property
    def _quantized_fc1(self):
        """The quantized linear_fc1, also when an adapter wraps it (e.g. Megatron-Bridge's LoRA)."""
        return getattr(self.linear_fc1, "to_wrap", self.linear_fc1)

    def _setup(self):
        super()._setup()
        # Lets linear_fc1 tell 0.49.0rc0's pin layout apart (see quant_module_set_extra_state).
        self._quantized_fc1._modelopt_gated_fc1 = self.config.gated_linear_unit

    def _is_swiglu_state(self, key, sharded_tensor) -> bool:
        # 0.49.0rc0 saved a gated linear_fc1's pins like any column-parallel state.
        if PINNED_PAYLOAD_PREFIX in key and getattr(
            self._quantized_fc1, "_legacy_ggml_pin_layout", False
        ):
            return False
        # A shared expert is registered for its pins: its other state (e.g. LoRA's B) keeps the
        # layout it was saved in before.
        if PINNED_PAYLOAD_PREFIX not in key and isinstance(
            self, megatron_shared_experts.SharedExpertMLP
        ):
            return False
        return super()._is_swiglu_state(key, sharded_tensor)

    def _forces_singleton_local_shards(self) -> bool:
        # A shared expert plans its other state as unconverted, with the caller's setting.
        return not isinstance(self, megatron_shared_experts.SharedExpertMLP)

    def _has_own_swiglu_keys(self, key) -> bool:
        # Pins in this layout never share 0.49.0rc0's keys (same global shape, other row order), so
        # a load that skips reading the layout fails rather than misplacing rows.
        return PINNED_PAYLOAD_PREFIX in key


class _RealQuantMegatronParallelLinear(RealQuantLinear):
    allow_real_quant_gemm = True
    _scale_tensor_shard_axis = None

    def _parameter_to_keep_in_quantizer_state_dict(self, key):
        return any(k in key for k in self.list_of_scale_tensors)

    def _get_shard_axis_dict(self, state_dict):
        shard_axis_dict = super()._get_shard_axis_dict(state_dict)
        for k in state_dict:
            if (
                any(k.endswith(suffix) for suffix in self.list_of_scale_tensors)
                and state_dict[k].dim() > 1
            ):
                assert self._scale_tensor_shard_axis is not None, (
                    "scale_tensor_shard_axis is not set, please set it in the subclass"
                )
                shard_axis_dict[k] = self._scale_tensor_shard_axis
        return shard_axis_dict

    def modelopt_post_restore(self, prefix: str = ""):
        """Post restore to correctly configure the realquant scales.

        ModelOpt restores the TensorQuantizer states such as `_amax` and `_pre_quant_scale` to their
        shape before saving. However this is not enough for MCore/distributed frameworks since the tensor parallelism
        could change between saving and restoring. If the tensor parallelism changes, the shape of the quantizer
        states also changes. So we need to re-calculate the quantizer states.

        Note:
            During real quantization, weight_quantizer._fake_quant is set to False which trigger the real quant
            forward path and lead to error. We enable the weight_quantizer fake_quant forward path while recompute
            the correct shape.
        """
        self.weight_quantizer._fake_quant = True
        super().modelopt_post_restore(prefix=prefix)
        self.weight_quantizer._fake_quant = False

        if hasattr(self.weight_quantizer, "_scale"):
            # Recompute all real quantization buffer shapes
            self.weight_quantizer._real_quantize(self.weight)

    def _forward_impl(self, input, *args, **kwargs):
        """Use real quant gemm if available.

        Here the forward is patched such that real quant gemm can be called if available. Both conditions
        below must be satisfied (static and dynamic check based on input args) to use the kernel.
        Otherwise, we fallback.

        Note:
            RealQuantLinear.forward() is doing the same check inside and will fall back to use the super
            class forward(). This is not desired since _forward_impl introduces much more args and kwargs
            while the original forward only takes 1 positional argument. We must above the fallback path
            in RealQuantLinear.forward().
        """
        if (
            self._should_run_real_quant_gemm
            and input.numel() > 1
            and self.has_real_quant_gemm_impl(input, *args, **kwargs)
        ):
            allreduce_dgrad = kwargs.get("allreduce_dgrad", False)
            tp_group = kwargs.get("tp_group")
            sequence_parallel = kwargs.get("sequence_parallel", False)

            tp_group = get_tensor_model_parallel_group_if_none(tp_group)

            if sequence_parallel:
                input = gather_from_sequence_parallel_region(
                    input, tensor_parallel_output_grad=True, group=tp_group
                )
            else:
                input = input

            return RealQuantLinear.forward(
                self,
                input,
                allreduce_dgrad=allreduce_dgrad,
                tp_group=tp_group,
            )
        else:
            return super()._forward_impl(input, *args, **kwargs)


class _RealQuantMegatronColumnParallelLinear(
    _RealQuantMegatronParallelLinear, _MegatronColumnParallelLinear
):
    _scale_tensor_shard_axis = 0

    def forward(self, input, *args, **kwargs):
        return _MegatronColumnParallelLinear.forward(self, input, *args, **kwargs)


class _RealQuantMegatronRowParallelLinear(
    _RealQuantMegatronParallelLinear, _MegatronRowParallelLinear
):
    _scale_tensor_shard_axis = 1

    def forward(self, input, *args, **kwargs):
        return _MegatronRowParallelLinear.forward(self, input, *args, **kwargs)


@QuantModuleRegistry.register({megatron_moe.SequentialMLP: "megatron_moe_SequentialMLP"})
class _MegatronSequentialMLP(DynamicModule):
    def _setup(self):
        if (
            self.config.expert_model_parallel_size > 1
            and self.config.tensor_model_parallel_size > 1
        ):
            raise ValueError(
                "TP+EP is not supported by QuantSequentialMLP. Set either TP or EP to 1!"
            )

        if not hasattr(self, "parallel_state") or self.parallel_state is None:
            self.parallel_state = ParallelState(
                mcore_parallel.get_expert_data_parallel_group(),
                tensor_parallel_group=mcore_parallel.get_expert_tensor_parallel_group(),
                expert_model_parallel_group=mcore_parallel.get_expert_model_parallel_group(),
            )

        # These child linears are still native MCore modules here. Seed `_parallel_state`
        # directly so the later QuantModule conversion sees the intended parallel state.
        for expert in self.local_experts:
            expert.linear_fc1._parallel_state = self.parallel_state
            expert.linear_fc2._parallel_state = self.parallel_state

    def layer_sync_moe_local_experts_amax(self, sync_weight_amax=False):
        """Sync quantizer amax across local experts in a SequentialMLP.

        Always syncs input quantizer amax across experts. Optionally syncs weight
        quantizer amax as well, so all experts share one effective weight scale --
        opt-in, since experts otherwise keep an independent amax each, as
        ``TEGroupedLinear``'s per-expert ``GroupedQuantizer`` does.

        Args:
            sync_weight_amax: If True, also sync weight quantizer amax across experts.

        This function operates on a single rank and does not require distributed sync.
        Distributed amax sync across EP and ETP (for RowParallel) happens in
        model_calib.max_calibrate(). This function should be called before the
        distributed sync to ensure the amax values are synchronized across the layer first.

        Note:
            Because there are logic which calls collective communication based on whether amax is not None,
            we need to guarantee that all experts must have amax. Otherwise, there will be deadlock
            when synchronizing over EP since some ranks may have amax None and not calling the collective
            communication.
        """
        sync_moe_expert_amax(self.local_experts, sync_weight_amax=sync_weight_amax)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Override the default to enable singleton_local_shards.

        Note:
            singleton_local_shards must be added to the metadata; otherwise, all experts
            amax are packed to gather and currently the TP replica_id for linear_fc1
            is incorrect. This limits TP=ETP=1 when EP>1. Otherwise, there will be
            sharded_state_dict access error.
        """
        if metadata is None:
            metadata = {}
        metadata["singleton_local_shards"] = True
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        return sharded_state_dict


@QuantModuleRegistry.register({TERowParallelLinear: "te_mcore_RowParallelLinear"})
class _QuantTEMCoreRowParallelLinear(_QuantTELinear, _MegatronRowParallelLinear):
    pass


@QuantModuleRegistry.register({TEColumnParallelLinear: "te_mcore_ColumnParallelLinear"})
class _QuantTEMCoreColumnParallelLinear(_QuantTELinear, _MegatronColumnParallelLinear):
    pass


@QuantModuleRegistry.register({TELinear: "te_mcore_Linear"})
class _QuantTEMCoreLinear(_QuantTELinear):
    def _setup(self):
        # Sync ranges over the replicas of this layer: its pipeline stage's tensor-, data- and
        # context-parallel ranks (which may see different sequence shards). The default group
        # spans all ranks, which hangs or mixes layers across pipeline stages.
        if self.parallel_state is None and mcore_parallel.model_parallel_is_initialized():
            self.parallel_state = ParallelState(
                mcore_parallel.get_tensor_and_data_parallel_group(with_context_parallel=True)
            )
        super()._setup()


@QuantModuleRegistry.register(
    {TELayerNormColumnParallelLinear: "te_mcore_LayerNormColumnParallelLinear"}
)
class _QuantTELayerNormColumnParallelLinear(_QuantTELayerNormLinear, _MegatronColumnParallelLinear):
    pass


_EXPERT_QUANTIZER = re.compile(r"weight_quantizer\.(\d+)(?=\.|$)")


# Quantized subclasses to support TEGroupedLinear quantization
class _QuantMegatronTEGroupedLinear(_QuantTEGroupedLinear, _MegatronParallelLinear):
    def modelopt_post_load_extra_state(self):
        _initialize_grouped_weight_quantizer_state(self)

    def _held_experts_state(self, extra_states: list) -> dict | None:
        """The extra state of this rank's experts, each expert's from the EP rank that saved it.

        ``extra_states[i]`` is the extra state Megatron saved with local expert ``i``: that of the
        linear on the EP rank that held it, whose expert indices differ at another EP size. None if
        they aren't ModelOpt's.
        """
        decoded: dict = {}
        states: list[dict | None] = []
        for extra_state in extra_states:
            payload = (
                extra_state.detach().cpu().numpy().tobytes()
                if isinstance(extra_state, torch.Tensor)
                else b""
            )
            state = None
            # ModelOpt saves its extra state with torch.save (a zip).
            if payload.startswith(b"PK"):
                if payload not in decoded:
                    decoded[payload] = safe_load(payload)
                saved = decoded[payload].get("modelopt_quantizer_state") or {}
                if any(_EXPERT_QUANTIZER.match(name) for name in saved):
                    state = decoded[payload]
            states.append(state)
        if all(state is None for state in states):
            # Not ModelOpt's grouped experts' state (e.g. native, or from before it was per
            # expert): the module's own extra state applies.
            return None
        # Every expert's must then be ModelOpt's, whichever comes first: another one would leave
        # that expert with another's pins.
        for i, state in enumerate(states):
            if state is None:
                raise ValueError(
                    f"This checkpoint's extra state for local expert {i} of a grouped linear is "
                    "missing or isn't ModelOpt's per-expert quantizer state, so its GGML pins can't "
                    "be restored."
                )
        held = [state for state in states if state is not None]
        first_expert = get_pg_rank(self._expert_parallel_groups()[0]) * self.num_gemms
        quantizer_state = {
            name: substate
            for name, substate in (held[0].get("modelopt_quantizer_state") or {}).items()
            if not _EXPERT_QUANTIZER.match(name)
        }
        for i, state in enumerate(held):
            saved = state.get("modelopt_quantizer_state") or {}
            experts = {m[1] for name in saved if (m := _EXPERT_QUANTIZER.match(name))}
            # Every EP rank holds as many experts.
            expert = str((first_expert + i) % len(experts))
            for name, substate in saved.items():
                if (m := _EXPERT_QUANTIZER.match(name)) and m[1] == expert:
                    quantizer_state[f"weight_quantizer.{i}{name[m.end() :]}"] = substate
        return {**held[0], "modelopt_quantizer_state": quantizer_state}

    def modelopt_read_checkpoint_layout(
        self, state: dict, check_only: bool = False, expert_states: list | None = None
    ):
        if expert_states is not None:
            state = self._held_experts_state(expert_states) or state
        return super().modelopt_read_checkpoint_layout(state, check_only)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # _sharded_state_dict_grouped adds _extra_state{gemm_idx} for gemm_idx:[1, num_gemms] in
        # sharded_state_dict which is same as _extra_state. The _extra_state{gemm_idx} is used for
        # TE Fp8 checkpoint, we need to remove the _extra_state{gemm_idx} for gemm_idx:[1, num_gemms]
        # for modelopt checkpoint restore
        filtered_state_dict = {
            k: v
            for k, v in state_dict.items()
            if not any(k.endswith(f"_extra_state{num}") for num in range(1, self.num_gemms))
        }
        # In the sharded extra-state restore (e.g. at another EP size), each expert takes the state
        # it was saved with (``_extra_state<i>``), which its plan requests for every local expert.
        # mto.restore()'s state dict has one _extra_state for all of them.
        entries = [state_dict.get(f"{prefix}_extra_state{i or ''}") for i in range(self.num_gemms)]
        if getattr(self, "_modelopt_sharded_extra_state_restore", False) and any(
            entry is not None for entry in entries
        ):
            # Every local expert's entry, expert 0's too.
            missing = [i for i, entry in enumerate(entries) if entry is None]
            if missing:
                raise ValueError(
                    f"This checkpoint has no extra state for local expert "
                    f"{', '.join(map(str, missing))} of a grouped linear, so its quantizer state "
                    "(e.g. GGML pins) can't be restored."
                )
            state = self._held_experts_state(entries)
            if state is not None:
                buffer = io.BytesIO()
                torch.save(state, buffer)
                filtered_state_dict[f"{prefix}_extra_state"] = torch.frombuffer(
                    bytearray(buffer.getvalue()), dtype=torch.uint8
                )
        return super()._load_from_state_dict(filtered_state_dict, prefix, *args, **kwargs)

    def _process_quantizer_amax(self, k, v, quantizer_state_dict):
        # Per-expert quantizers have independent checkpoint keys. Preserve their native
        # scalar, channel, or block shape instead of flattening them through the legacy
        # single-quantizer path.
        if re.match(r"weight_quantizer\.\d+\..+_amax$", k):
            quantizer_state_dict[k] = v
        else:
            quantizer_state_dict[k] = v.view(-1) if v.numel() == 1 else v

    def _expert_parallel_groups(self):
        """Return ``(ep_group, expt_tp_group, expt_dp_group)`` for fused experts."""
        pg_collection = getattr(self, "_pg_collection", None)
        if pg_collection is not None:
            return pg_collection.ep, pg_collection.expt_tp, pg_collection.expt_dp
        return (
            mcore_parallel.get_expert_model_parallel_group(),
            mcore_parallel.get_expert_tensor_parallel_group(),
            mcore_parallel.get_expert_data_parallel_group(),
        )

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Emit per-expert quantizer amax with the same global expert identity as the weights.

        The base linear emits ``weight_quantizer.{local_i}._amax`` with the local index and no
        expert offset, so every EP rank writes identical keys and ``torch_dist`` dedup keeps only
        one rank's experts. Here we mirror Megatron ``TEGroupedLinear._sharded_state_dict_grouped``:
        each fused expert comes with its ``global_expert_idx`` (baked into the key prefix under
        ``singleton_local_shards``, otherwise an EP sharded-offset) so all ``num_global_experts``
        persist and reshard to any EP. Shared, whole-linear quantizer buffers (e.g.
        ``input_quantizer``) keep the plain replicated path.
        """
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        singleton_local_shards = bool((metadata or {}).get("singleton_local_shards", False))

        # Weights/bias/_extra_state come from the wrapped TE grouped linear, which already
        # assigns each expert its global identity. Skip _MegatronParallelLinear's local-index
        # amax emission by starting from the base MCore module's sharded_state_dict.
        sharded_state_dict = super(_MegatronParallelLinear, self).sharded_state_dict(
            prefix, sharded_offsets, metadata
        )

        # Collect the quantizer buffers exactly like _MegatronParallelLinear.sharded_state_dict.
        quantizer_state_dict = {}
        for k, v in self.state_dict(prefix="", keep_vars=True).items():
            if "_quantizer" in k and "_amax" in k:
                self._process_quantizer_amax(k, v, quantizer_state_dict)
            elif k == "input_quantizer._pre_quant_scale":
                self._process_activation_quantizer_pre_quant_scale(k, v, quantizer_state_dict)
            elif (
                self._parameter_to_keep_in_quantizer_state_dict(k)
                or PINNED_PAYLOAD_PREFIX in k
                or PINNED_IMPORTANCE_PREFIX in k
            ):
                quantizer_state_dict[k] = v
            elif "quantizer" in k:
                warn_rank_0(
                    f"Quantizer state {k} is not supported for sharded_state_dict. "
                    "Please use regular state_dict."
                )

        # Channel shard axes (per real key); _global_amax stays un-sharded along channels but
        # still rides with the expert identity below.
        shard_axis_dict = self._get_shard_axis_dict(quantizer_state_dict)
        ep_group, expt_tp_group, expt_dp_group = self._expert_parallel_groups()

        # Split per-expert weight_quantizer.{i}.* from shared (input/output) quantizer buffers.
        expert_re = re.compile(r"^weight_quantizer\.(\d+)\.(.+)$")
        per_expert_subs = [[] for _ in range(self.num_gemms)]
        shared_state = {}
        for k, v in quantizer_state_dict.items():
            m = expert_re.match(k)
            if m:
                per_expert_subs[int(m.group(1))].append((m.group(2), v, shard_axis_dict.get(k)))
            else:
                shared_state[k] = v

        # Shared quantizer buffers have no expert identity in their keys or offsets. Keep the
        # dense TP/DP defaults so replica IDs distinguish EP ranks; using expt_tp/expt_dp here
        # would collide across EP ranks. Expert-axis sharding would require an EP-aware
        # replica ID in addition to the expert process groups.
        shared_axis_dict = {k: shard_axis_dict[k] for k in shared_state if k in shard_axis_dict}
        sharded_state_dict.update(
            make_sharded_tensors_for_checkpoint(
                shared_state, prefix, shared_axis_dict, sharded_offsets
            )
        )

        # Per-expert amax: assign the same global expert identity the weights use.
        num_global_experts = get_pg_size(ep_group) * self.num_gemms
        local_expert_indices_offset = get_pg_rank(ep_group) * self.num_gemms
        ep_axis = len(sharded_offsets)
        for gemm_idx, subs in enumerate(per_expert_subs):
            if not subs:
                continue
            global_expert_idx = local_expert_indices_offset + gemm_idx
            if singleton_local_shards:
                expert_prefix = f"{global_expert_idx}.{prefix}"
                new_sharded_offsets = sharded_offsets
            else:
                expert_prefix = prefix
                new_sharded_offsets = (
                    *sharded_offsets,
                    (ep_axis, global_expert_idx, num_global_experts),
                )
            expert_state = {f"{gemm_idx}.weight_quantizer.{sub}": v for sub, v, _ in subs}
            expert_axis = {
                f"{gemm_idx}.weight_quantizer.{sub}": axis
                for sub, _, axis in subs
                if axis is not None
            }
            sub_sd = make_sharded_tensors_for_checkpoint(
                expert_state,
                "",
                expert_axis,
                new_sharded_offsets,
                tp_group=expt_tp_group,
                dp_cp_group=expt_dp_group,
            )
            # Rewrite each ShardedTensor.key to carry the global expert identity (dict keys,
            # which map to the local buffers on restore, are left untouched).
            replace_prefix_for_sharding(sub_sd, f"{gemm_idx}.", expert_prefix)
            for sub, _, _ in subs:
                sh_ten = sub_sd[f"{gemm_idx}.weight_quantizer.{sub}"]
                sharded_state_dict[f"{prefix}weight_quantizer.{gemm_idx}.{sub}"] = sh_ten
        return sharded_state_dict


@QuantModuleRegistry.register(
    {TEColumnParallelGroupedLinear: "megatron_TEColumnParallelGroupedLinear"}
)
class _MegatronTEGroupedColumnParallelLinear(
    _QuantMegatronTEGroupedLinear, _MegatronColumnParallelLinear
):
    pass


@QuantModuleRegistry.register({TERowParallelGroupedLinear: "megatron_TERowParallelGroupedLinear"})
class _MegatronTEGroupedRowParallelLinear(
    _QuantMegatronTEGroupedLinear, _MegatronRowParallelLinear
):
    pass


@QuantModuleRegistry.register({megatron_moe.TEGroupedMLP: "megatron_moe_TEGroupedMLP"})
class _MegatronTEGroupedMLP(_MegatronMLP):
    def _setup(self):
        if not hasattr(self, "parallel_state") or self.parallel_state is None:
            self.parallel_state = ParallelState(
                mcore_parallel.get_expert_data_parallel_group(),
                tensor_parallel_group=mcore_parallel.get_expert_tensor_parallel_group(),
                expert_model_parallel_group=mcore_parallel.get_expert_model_parallel_group(),
            )
        # These child linears are still native MCore modules here. Seed `_parallel_state`
        # directly so the later QuantModule conversion sees the intended parallel state.
        self.linear_fc1._parallel_state = self.parallel_state
        self.linear_fc2._parallel_state = self.parallel_state


@QuantModuleRegistry.register({TEDotProductAttention: "TEDotProductAttention"})
class _QuantCoreAttention(QuantModule):
    """Core attention (TEDotProductAttention, DSAttention) with KV cache quantization.

    Adds q/k/v_bmm_quantizers that quantize the post-RoPE query, key and value tensors.
    """

    def _setup(self):
        """Initialize quantizers for Q, K, V tensors."""
        self.q_bmm_quantizer = TensorQuantizer()
        self.k_bmm_quantizer = TensorQuantizer()
        self.v_bmm_quantizer = TensorQuantizer()

        # Set parallel_state for distributed sync of BMM quantizers
        try:
            data_parallel_group = get_data_parallel_group(with_context_parallel=True)
        except AssertionError:
            data_parallel_group = get_data_parallel_group()
        self.parallel_state = ParallelState(
            data_parallel_group,
            mcore_parallel.get_tensor_model_parallel_group(),
        )

    def forward(self, query, key, value, *args, **kwargs):
        """Apply post-RoPE quantization to KV cache."""
        # Quantize Q, K, V
        query = self.q_bmm_quantizer(query)
        if value is None:
            # Absorbed MLA (DSAttention) passes value=None: the key is the KV latent that both K
            # and V are read from, so calibrate V on it too (output unused) to export a V scale.
            if self.v_bmm_quantizer._if_calib:
                self.v_bmm_quantizer(key)
        else:
            value = self.v_bmm_quantizer(value)
        key = self.k_bmm_quantizer(key)
        return super().forward(query, key, value, *args, **kwargs)

    def modelopt_post_restore(self, name=""):
        """Restore quantizer states after model loading."""
        for tq in [self.q_bmm_quantizer, self.k_bmm_quantizer, self.v_bmm_quantizer]:
            # TODO: Add support for non-scalar states such as
            # Affine KVCache  bias vector which is per head per channel
            if not all(v.numel() == 1 for v in tq.state_dict().values()):
                raise NotImplementedError(
                    "Only scalar states are supported for KV Cache/BMM Quantizers"
                )
        # dtype and device should have been set in `megatron_replace_quant_module_hook`
        # via `_configure_attention_for_kv_cache_quant`
        assert hasattr(self, "device") and hasattr(self, "dtype")
        self.to(device=self.device, dtype=self.dtype)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        # Currently we do not need sharded_state_dict for core attention since the amax are scalar values.
        # However we would need this in future to support non-scalar states such as
        # Affine KVCache Quant bias vector.
        state_dict = self.state_dict(prefix="", keep_vars=True)
        return make_sharded_tensors_for_checkpoint(state_dict, prefix, {}, sharded_offsets)


if HAS_DSA:

    @QuantModuleRegistry.register({DSAttention: "megatron_DSAttention"})
    class _QuantDSAttention(_QuantCoreAttention):
        """DSAttention with KV-cache quantization.

        torch's state_dict() / load_state_dict() route ``_extra_state`` only through classes that
        override these; TEDotProductAttention does, DSAttention does not, so without them the
        quantizer state (including amax) was dropped from checkpoints. They exist for that class
        check: at runtime the instance-level modelopt callbacks shadow them, so don't remove them.
        """

        def get_extra_state(self):
            return quant_module_get_extra_state(self)

        def set_extra_state(self, state):
            quant_module_set_extra_state(self, state)


if HAS_GDN:

    @QuantModuleRegistry.register({GatedDeltaNet: "megatron_GatedDeltaNet"})
    class _QuantGatedDeltaNet(GatedDeltaNetStateQuantMixin):
        """GatedDeltaNet with fake quantization of the recurrent state at kernel chunk boundaries.

        Routes ``self.gated_delta_rule`` through state/W QDQ from both Megatron's direct
        forward and older split-forward layouts. The older dynamic-batching inference
        paths (``ssm_prefill`` / ``ssm_decode``) are left untouched.
        """

        # Class-level overrides so torch routes the quantizer state through ``_extra_state``
        # (GatedDeltaNet has none); see _QuantDSAttention.
        def get_extra_state(self):
            return quant_module_get_extra_state(self)

        def set_extra_state(self, state):
            quant_module_set_extra_state(self, state)

        def _setup(self):
            super()._setup()
            try:
                data_parallel_group = get_data_parallel_group(with_context_parallel=True)
            except AssertionError:
                data_parallel_group = get_data_parallel_group()
            self.parallel_state = ParallelState(
                data_parallel_group,
                mcore_parallel.get_tensor_model_parallel_group(),
            )
            # The fused in_proj ends with the beta / alpha gates, which recipes and every export
            # keep in BF16 (vLLM's in_proj_ba is too narrow for FP4 kernels), so leave them
            # unquantized here too.
            names = list(getattr(self, "in_proj_split_names", ()))
            if not isinstance(self.in_proj, TELayerNormColumnParallelLinear):
                warn_rank_0(
                    f"GatedDeltaNet in_proj is a {type(self.in_proj).__name__}, so fake quantization"
                    " also quantizes its beta / alpha gates, which exports keep in BF16."
                )
            elif names[-2:] == ["beta", "alpha"]:
                local_rows = sum(self.in_proj_split_sections)
                gate_rows = sum(self.in_proj_split_sections[-2:])
                self.in_proj._modelopt_unquantized_output_rows = slice(
                    local_rows - gate_rows, local_rows
                )

        @contextmanager
        def _quantized_gdn_kernel(self):
            gated_delta_rule = self.gated_delta_rule
            self.gated_delta_rule = partial(
                self._state_quantized_chunk_gated_delta_rule, gated_delta_rule
            )
            try:
                yield
            finally:
                self.gated_delta_rule = gated_delta_rule

        def forward(self, *args, **kwargs):
            if hasattr(GatedDeltaNet, "forward_pre_attn_and_core_attn"):
                return super().forward(*args, **kwargs)
            with self._quantized_gdn_kernel():
                return super().forward(*args, **kwargs)

        def forward_pre_attn_and_core_attn(self, *args, **kwargs):
            with self._quantized_gdn_kernel():
                return super().forward_pre_attn_and_core_attn(*args, **kwargs)

        def validate_linear_attention(self):
            super().validate_linear_attention()
            if self.config.context_parallel_size > 1 and (
                self.gdn_state_quantizer.is_enabled or self.gdn_w_quantizer.is_enabled
            ):
                raise NotImplementedError("GDN QAT does not support Megatron context parallelism.")


def _is_supported_megatron_model(model: torch.nn.Module) -> bool:
    return isinstance(model, MegatronModule)


@contextmanager
def _megatron_grad_ckpt_context(model: torch.nn.Module):
    # Megatron configures activation recompute at model build time via TransformerConfig,
    # so there is no runtime flag to flip here.
    yield


def _is_param_grad_enabled_for_megatron(pname: str, model: torch.nn.Module) -> bool:
    return "weight" in pname


AutoQuantizeGradientSearcher.register_custom_support(
    _is_supported_megatron_model,
    _megatron_grad_ckpt_context,
    _is_param_grad_enabled_for_megatron,
)


def get_mcore_layerwise_calibration_layers(
    model: torch.nn.Module,
) -> list[torch.nn.Module] | torch.nn.ModuleList | None:
    # VLM wrappers (e.g. GLM-5.3-Flash) keep the decoder only on their language model.
    if not hasattr(model, "decoder") and isinstance(
        getattr(model, "language_model", None), MegatronModule
    ):
        model = model.language_model
    if not hasattr(model, "decoder") or not hasattr(model.decoder, "layers"):
        return None
    decoder_layers = model.decoder.layers
    if getattr(model, "output_layer", None) is None:
        return decoder_layers
    layers = list(decoder_layers)
    layers.append(model.output_layer)
    return layers


LayerActivationCollector.register_decoder_layer_support(
    _is_supported_megatron_model, get_mcore_layerwise_calibration_layers
)
