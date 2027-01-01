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
import dataclasses
import importlib
import inspect
import io
import math
import re
import textwrap
import types
from contextlib import contextmanager, suppress
from copy import copy
from functools import cache, partial
from itertools import pairwise
from typing import Any

import megatron.core.parallel_state as mcore_parallel
import megatron.core.tensor_parallel.layers as megatron_parallel
import megatron.core.transformer.mlp as megatron_mlp
import megatron.core.transformer.moe.experts as megatron_moe
import megatron.core.transformer.moe.shared_experts as megatron_shared_experts
import torch
from megatron.core import tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedTensorFactory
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
from modelopt.torch.opt.plugins import mcore_dist_checkpointing
from modelopt.torch.opt.plugins.mcore_dist_checkpointing import _defer_layout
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
    pins_fit,
    resize_pins,
)
from ..linear_attention.config import LinearAttentionConfig
from ..linear_attention.training import _lengths, linear_attention_training_phase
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
from ..utils.moe_router import _PostFC2RouterWeightingMixin
from .custom import CUSTOM_MODEL_PLUGINS, _ParallelLinear
from .gated_delta_net import GatedDeltaNetStateQuantMixin
from .kda import KimiDeltaAttentionStateQuantMixin
from .linear_attention import _LinearAttentionQuantMixin
from .transformer_engine import _QuantTEGroupedLinear, _QuantTELayerNormLinear, _QuantTELinear

try:
    from megatron.core.transformer.experimental_attention_variant.dsa import DSAttention

    HAS_DSA = True
except ImportError:
    HAS_DSA = False

try:
    from megatron.core.transformer.experimental_attention_variant.simplified_sparse_attention import (
        SimplifiedSparseAttentionCore,
    )
except ImportError:
    SimplifiedSparseAttentionCore = None

try:
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet

    HAS_GDN = True
except ImportError:
    HAS_GDN = False

try:
    from megatron.core.ssm.gated_delta_net import KimiDeltaAttention

    HAS_KDA = True
except ImportError:
    HAS_KDA = False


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


def _saves_quantizer_state(module: torch.nn.Module) -> bool:
    """Whether a state_dict of ``module`` carries its quantizers' state as ``_extra_state``.

    PyTorch saves ``_extra_state`` only for a class that overrides ``get_extra_state``, so a
    callback registered on the instance alone (e.g. on a plain ``nn.Conv1d``) never runs.
    """
    return quant_module_get_extra_state in getattr(
        module, "modelopt_get_extra_state_callbacks", ()
    ) and any("get_extra_state" in vars(cls) for cls in type(module).__mro__[:-2])


def _check_quantizer_state_checkpointed(model: torch.nn.Module) -> None:
    """Raise if a Megatron distributed checkpoint would drop some calibrated quantizer state.

    A quantized module inside a Megatron module needs its own or a parent's ``_extra_state`` to
    carry its quantizers' state; without it, a restore rebuilds them without buffers such as
    ``_amax``, and a strict load of the checkpoint fails on them. Disabled quantizers count too:
    disabling one keeps its buffers.
    """
    # Whether a module, or a parent, saves its quantizers' state / is in a Megatron module (see
    # megatron_replace_quant_module_hook), by name; named_modules visits parents first.
    saved: dict[str, bool] = {}
    registered: dict[str, bool] = {}
    offending = []
    for name, module in model.named_modules():
        parent = name.rpartition(".")[0]  # The root ("") has none yet.
        saved[name] = saved.get(parent, False) or _saves_quantizer_state(module)
        registered[name] = registered.get(parent, False) or hasattr(
            module, "modelopt_get_extra_state_callbacks"
        )
        if (
            isinstance(module, TensorQuantizer)
            and registered[name]
            and not saved[name]
            and next(module.buffers(), None) is not None
        ):
            offending.append(name)
    if offending:
        raise NotImplementedError(
            "A Megatron distributed checkpoint can't save the state of these quantizers: no module "
            "holding them saves ModelOpt's extra state, so a restore would leave out their buffers "
            "(e.g. _amax). Disable them in the quantization config and quantize the unquantized "
            f"model again. Offending quantizers (first 5 of {len(offending)}): "
            f"{offending[:5]}"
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
    if _saves_swiglu_rows(self):
        # This gated linear_fc1's per-row weight quantizer state is saved in Megatron's SwiGLU layout.
        extra_state["modelopt_swiglu_quantizer_state"] = True
    elif "_modelopt_mlp" in self.__dict__ and self.__dict__.get("_legacy_swiglu_tp_ratios"):
        # This plan saves it in a legacy checkpoint's layout (see _legacy_swiglu_factory): record the
        # sizes that checkpoint saved it at.
        ratios = self._legacy_swiglu_tp_ratios
        extra_state["modelopt_swiglu_legacy_numels"] = {k: n for k, (_, n) in ratios.items()}
    elif _gated_grouped_fc1(self) and self.__dict__.get("_legacy_swiglu_tp_ratios"):
        # As above, for the per-row state of its experts only (see _swiglu_row_buffers).
        rows = _swiglu_row_buffers(self)
        ratios = self._legacy_swiglu_tp_ratios
        extra_state["modelopt_swiglu_legacy_numels"] = {
            k: n for k, (_, n) in ratios.items() if k in rows
        }
    if isinstance(self, _LinearAttentionQuantMixin) and self.linear_attention_config.rounding:
        extra_state["modelopt_linear_attention_state"] = self.linear_attention_config.model_dump()

    # Handle real_quantizer_state and q_tensor_state
    extra_state.update(real_quant_module_get_extra_state(self))

    return extra_state


def _saves_swiglu_rows(module) -> bool:
    """Whether ``module``'s save plan puts per-row weight quantizer state in the SwiGLU layout.

    As its gated MLP's plan decides (``_QuantMegatronMLP._is_swiglu_state``).
    """
    mlp = module.__dict__.get("_modelopt_mlp")
    quantizer = getattr(module, "weight_quantizer", None)
    if mlp is None or quantizer is None or not mlp.config.gated_linear_unit:
        return False
    keys = (f"linear_fc1.weight_quantizer.{name}" for name, _ in quantizer.named_buffers())
    return any(_PER_ROW_STATE.match(key) and mlp._is_swiglu_state(key, None) for key in keys)


def _has_swiglu_rows(tensor: torch.Tensor, rows: int, row_block: int = 1) -> bool:
    """Whether ``tensor`` has a gated linear_fc1 weight's ``rows``: gate, then up.

    Each row's blocks may be flattened (e.g. compressed INT4 AWQ's scale); per-tensor or
    per-column state has no rows, nor TRT-LLM's NVFP4 scale, flat uint8 in CUTLASS's tile order.
    2D-block state (``row_block`` rows per block, e.g. FP8 2D blocks) has a row of blocks per
    ``row_block`` rows.
    """
    if tensor.dtype == torch.uint8 and tensor.dim() == 1:
        return False
    if row_block > 1:
        # Only whole blocks of gate rows, then of up rows: a block across both has no such place.
        return (
            tensor.dim() > 1
            and rows % (2 * row_block) == 0
            and tensor.shape[0] == rows // row_block
        )
    return tensor.dim() > 0 and tensor.shape[0] >= rows and tensor.shape[0] % rows == 0


def _row_block(module, name: str) -> int:
    """Weight rows per block along the rows of weight quantizer buffer ``name`` (1 unless 2D blocks)."""
    try:
        quantizer = module.get_submodule(name.rpartition(".")[0])
    except AttributeError:
        return 1
    block_sizes = getattr(quantizer, "block_sizes", None) or {}
    return block_sizes.get(-2) or block_sizes.get(0) or 1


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
    if state is None:
        return
    if isinstance(self, _LinearAttentionQuantMixin) and "modelopt_linear_attention_state" in state:
        policy = LinearAttentionConfig(**state["modelopt_linear_attention_state"])
        if not self.allow_post_restore and policy != self.linear_attention_config:
            raise ValueError("Cannot change the state rounding policy on a repeated restore")
        if self.allow_post_restore:
            # Restore the policy before quantizer restoration invokes modelopt_post_restore.
            self.linear_attention_config = policy

    if not self.allow_post_restore:
        # Restored already, so not rebuilt again. A later load (e.g. Megatron's own, of another
        # checkpoint) still planned a gated linear_fc1's rows in the layout this module noted;
        # a restore in progress notes it once its ranks agree.
        if not _restoring_layouts() and _swiglu_row_buffers(self):
            _check_rows_planned(self, _swiglu_layout(self, state))
        return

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
        # The sharded load then fills the buffers in the shapes this plans, also at another TP size.
        self._modelopt_resharding_restore = True
        try:
            self.modelopt_post_restore()
        finally:
            del self._modelopt_resharding_restore
    try:
        layout = _swiglu_layout(self, state)
    except Exception as e:
        # A sharded restore raises it on every rank once each has read its own layouts.
        if not _defer_layout(e):
            raise
    else:
        apply_layout = partial(_note_swiglu_layout, self, layout)
        if not _defer_layout(apply_layout, self, layout):
            # TODO(OMNIML-6311): a dense linear_fc1 isn't checked here: a restore by another loader
            # (e.g. Megatron-LM core's) plans it after this notes its layout, which a plain load
            # into a model quantized in this process can't tell apart from its plan made already.
            if _gated_grouped_fc1(self):
                _check_rows_planned(self, layout)
            apply_layout()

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


def _checkpoint_tp_group(linear):
    """The TP group Megatron shards ``linear``'s weight with in checkpoints.

    TE-backed linears keep it as ``_tp_group``: TE's own ``tp_group`` can be unset for experts whose
    communication the token dispatcher handles.
    """
    group = getattr(linear, "_tp_group", None)
    if group is None:
        group = getattr(linear, "tp_group", None)
    # Megatron's helper falls back to its default groups only when given neither group.
    return get_tensor_model_parallel_group_if_none(group)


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

    def _check_pin_reshard(self, leaves) -> bool:
        """Whether ``leaves``' GGML pins were saved at another TP size; raise if they'd load misplaced.

        ``leaves`` pairs each weight with its quantizer.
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
        leaves = [
            (weight, leaf)
            for weight, quantizer in self.iter_weights_for_calibration()
            for leaf in quantizer.modules()
            if isinstance(leaf, TensorQuantizer)
        ]
        try:
            reshard = self._check_pin_reshard(leaves)
        except Exception:
            # Converted already, whichever restore this is: refuse to plan a load (see below).
            self._modelopt_partly_restored = True
            raise
        if reshard:
            for weight, leaf in leaves:
                resize_pins(leaf, weight)
        super().modelopt_post_restore(prefix=prefix)

    def modelopt_read_checkpoint_layout(self, state: dict, check_only: bool = False, saved=None):
        """Read how a checkpoint loaded into this converted module laid out its per-row state.

        Return the layout (see ``_swiglu_layout``), which ``modelopt_apply_checkpoint_layout``
        notes. Raise, leaving the noted layout unchanged, if this module can't place the
        checkpoint's rows (``saved``: its tensors under this module, by name: global shape);
        ``check_only`` only skips noting the layout.
        """
        layout = _swiglu_layout(self, state, saved)
        if not check_only:
            self.modelopt_apply_checkpoint_layout(layout)
        return layout

    def modelopt_apply_checkpoint_layout(self, layout: tuple):
        """Plan keys in the layout ``modelopt_read_checkpoint_layout`` read, until forgotten."""
        _note_swiglu_layout(self, layout)

    def modelopt_check_saved_tensors(self, saved: set[str], layout=None):
        """Raise if the checkpoint saves per-row state (by name under this module) its load won't request.

        E.g. a tensor whose metadata its extra state lacks, gate and up rows (``_w``/``_v``) of state
        this module holds without rows (e.g. quantized per tensor), or, given the ``layout`` it read
        (see ``_swiglu_layout``), a row buffer saved under the other layout's keys than it selects.
        """
        mlp = self.__dict__.get("_modelopt_mlp")
        if mlp is None or not mlp.config.gated_linear_unit:
            return
        buffers = dict(self.named_buffers())
        rows = _swiglu_row_buffers(self)
        pin_layout = layout[2] if layout is not None else {}
        for name in saved:
            buffer = re.sub(r"_[wv]$", "", name)
            if buffer.startswith("weight_quantizer.") and PINNED_PAYLOAD_PREFIX in buffer:
                if buffer not in buffers:
                    raise ValueError(f"The checkpoint saves {name}, but its GGML pin is missing.")
        for buffer in buffers:
            if not buffer.startswith("weight_quantizer.") or PINNED_PAYLOAD_PREFIX not in buffer:
                continue
            split = {f"{buffer}_w", f"{buffer}_v"}
            requested = {buffer} if pin_layout.get(buffer, False) else split
            found = ({buffer} | split) & saved
            if found != requested:
                raise ValueError(
                    f"The checkpoint saves GGML pin {buffer} as {sorted(found)}, but its load "
                    f"would request {sorted(requested)}."
                )
        # Without a layout read (e.g. its extra state isn't ModelOpt's), the load plans its own.
        legacy = layout[0] if layout is not None else not _SAVE_SWIGLU_ROWS
        for buffer in rows:
            split = {f"{buffer}_w", f"{buffer}_v"}
            requested = {buffer} if legacy else split
            found = ({buffer} | split) & saved
            if found and not requested <= found:
                raise ValueError(
                    f"The checkpoint saves this gated linear_fc1's {buffer} as {sorted(found)}, but "
                    f"its load would request {sorted(requested)} (e.g. leaves saved in different "
                    "layouts, or no ModelOpt state recording its layout)."
                )
        if layout is None:
            # Saved rows' order and axis only a read layout tells: any non-scalar state may hold
            # rows (in the saving ranks' order, or a square layer's other axis), whatever this
            # module's own buffer is.
            unplaced = sorted(
                name
                for name in saved
                if _PER_ROW_STATE.match(f"linear_fc1.{(buffer := re.sub(r'_[wv]$', '', name))}")
                and buffer in buffers
                and buffers[buffer].numel() > 1
            )
            if unplaced:
                raise ValueError(
                    f"The checkpoint saves this gated linear_fc1's {unplaced}, but no ModelOpt "
                    "state of it records the tensor parallelism or axis it was saved at."
                )
        for name in saved:
            buffer = re.sub(r"_[wv]$", "", name)
            if not _PER_ROW_STATE.match(f"linear_fc1.{buffer}"):
                continue
            if buffer not in buffers:
                raise ValueError(
                    f"The checkpoint saves {name} for this gated linear_fc1, which has no buffer to "
                    "load it into (its saved state records no metadata for it, or a failed restore "
                    "left it out)."
                )
            if name != buffer and buffer not in rows:
                raise ValueError(
                    f"The checkpoint saves {name}, gate and up rows of this gated linear_fc1's "
                    f"{buffer}, which this model holds without rows (e.g. quantized per tensor): "
                    "its load wouldn't request them. Load it into a model quantized alike."
                )

    def modelopt_row_state_geometry(self, state: dict | None = None):
        """This module's per-row weight quantizer state as its plan places it (see ``_row_geometry``)."""
        return _row_geometry(self, state)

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

    def _refuse_partly_restored(self):
        """Raise if a restore into this module failed partway (a retry's restore would skip it)."""
        if getattr(self, "_modelopt_partly_restored", False):
            raise RuntimeError(
                "A ModelOpt restore into this model failed after converting it, leaving it partly "
                "restored: build the model again before restoring or loading."
            )

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        self._refuse_partly_restored()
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
                quantizer_state_dict,
                prefix,
                sharded_axis_dict,
                sharded_offsets,
                # Sharded like the weight: an expert linear's TP group is the expert TP group.
                tp_group=_checkpoint_tp_group(self),
                dp_cp_group=metadata["dp_cp_group"],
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
        self._legacy_swiglu_quantizer_state = None
        self.__dict__.pop("_legacy_swiglu_tp_ratios", None)
        self.__dict__.pop("_legacy_swiglu_pin_state", None)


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


# A gated linear_fc1's own per-row weight quantizer state, by checkpoint key.
_PER_ROW_STATE = re.compile(r".*linear_fc1\.weight_quantizer\.(\d+\.)*_(amax|scale)$")

# TODO(OMNIML-6311): Save it in Megatron's SwiGLU layout (TP-invariant) by default once
# Megatron-Bridge's and Megatron-LM's own loaders read a checkpoint's layout. Until then it is saved
# as before, and ModelOpt's restores read both layouts.
_SAVE_SWIGLU_ROWS = False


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
        # linear_fc1's own weight quantizer (not, e.g., a PEFT LoRA adapter's inside it).
        _PER_ROW_STATE.pattern,
        # GGML pins have the weight's rows, so a gated linear_fc1's split into gate and up rows too.
        rf".*weight_quantizer\.(\d+\.)*{PINNED_PAYLOAD_PREFIX}\w+$",
    ]

    @property
    def _quantized_fc1(self):
        """The quantized linear_fc1, also when an adapter wraps it (e.g. Megatron-Bridge's LoRA)."""
        return getattr(self.linear_fc1, "to_wrap", self.linear_fc1)

    def _setup(self):
        super()._setup()
        # Its pins are sharded like its weight, so they can load at another TP size.
        self._quantized_fc1._modelopt_gated_fc1 = self.config.gated_linear_unit
        # linear_fc1 records the layout this plan saves its state in (see _saves_swiglu_rows). Not a
        # submodule: set past nn.Module's registration.
        object.__setattr__(self._quantized_fc1, "_modelopt_mlp", self)

    def _is_swiglu_state(self, key, sharded_tensor) -> bool:
        # A shared expert's other state (e.g. LoRA's B) keeps the layout it was saved in before it
        # was registered.
        if (
            PINNED_PAYLOAD_PREFIX not in key
            and not _PER_ROW_STATE.match(key)
            and isinstance(self, megatron_shared_experts.SharedExpertMLP)
        ):
            return False
        if PINNED_PAYLOAD_PREFIX in key:
            pins = getattr(self._quantized_fc1, "_legacy_swiglu_pin_state", {})
            name = key.rpartition("linear_fc1.")[2]
            return super()._is_swiglu_state(key, sharded_tensor) and not pins.get(name, False)
        # Legacy checkpoints have only linear_fc1's per-row quantizer state in the old layout (e.g.
        # not LoRA's B). Without a checkpoint's layout to plan, the module's own (_SAVE_SWIGLU_ROWS).
        legacy = getattr(self._quantized_fc1, "_legacy_swiglu_quantizer_state", None)
        if legacy is None:
            legacy = not _SAVE_SWIGLU_ROWS
        return self._is_swiglu_row_state(key, sharded_tensor) and not (
            _PER_ROW_STATE.match(key) and legacy
        )

    def _is_swiglu_row_state(self, key, sharded_tensor) -> bool:
        if not super()._is_swiglu_state(key, sharded_tensor):
            return False
        # Classified by the quantizer's own buffer, before the save reshapes it (e.g. a per-input-
        # channel amax is saved viewed as rows).
        fc1 = self._quantized_fc1
        name = key.rpartition("linear_fc1.")[2]
        tensor = dict(fc1.named_buffers()).get(name)
        if tensor is None and sharded_tensor is not None:
            tensor = sharded_tensor.data
        return tensor is not None and _has_swiglu_rows(
            tensor, fc1.weight.shape[0], _row_block(fc1, name)
        )

    def _forces_singleton_local_shards(self) -> bool:
        # A shared expert plans its other state as unconverted, with the caller's setting.
        return not isinstance(self, megatron_shared_experts.SharedExpertMLP)

    def _has_own_swiglu_keys(self, key) -> bool:
        # Pins always take their own gate and up keys, whatever the caller's singleton_local_shards;
        # so does a shared expert's per-row state, which the legacy layout saves under the same key
        # and global shape.
        return PINNED_PAYLOAD_PREFIX in key or (
            isinstance(self, megatron_shared_experts.SharedExpertMLP)
            and bool(_PER_ROW_STATE.match(key))
        )

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        # A legacy checkpoint saved at another TP size (see _swiglu_layout).
        tp_ratios = getattr(self._quantized_fc1, "_legacy_swiglu_tp_ratios", None)
        if self.config.gated_linear_unit and tp_ratios:
            for k, v in sharded_state_dict.items():
                name = k.rpartition("linear_fc1.")[2]
                if name in tp_ratios and self._is_swiglu_row_state(k, v):
                    sharded_state_dict[k] = _legacy_swiglu_factory(v, *tp_ratios[name])
        return sharded_state_dict


def _gated_grouped_fc1(module) -> bool:
    """Whether ``module`` is gated grouped experts' linear_fc1: Megatron shards its weight by gate and up."""
    return (
        isinstance(module, _QuantMegatronTEGroupedLinear)
        and module._is_column_parallel
        and module.config.gated_linear_unit
    )


def _restoring_layouts() -> bool:
    """Whether a ModelOpt restore is collecting the layouts modules read (see ``_defer_layout``)."""
    return mcore_dist_checkpointing._deferred_layouts is not None


def _check_rows_planned(module, layout):
    """Raise if a load planned a gated linear_fc1's rows in another layout than ``layout``.

    ModelOpt's restores read the checkpoint's layout before the load plans its keys. A load without
    them (e.g. Megatron-Bridge's or Megatron-LM's own, into a model quantized already) reads it only
    here, after its plan: at another (expert) TP size, its rows would have loaded misplaced.
    """
    rows = _swiglu_row_buffers(module)

    def row_ratios(ratios):
        return {name: ratio for name, ratio in (ratios or {}).items() if name in rows}

    if row_ratios(layout[1]) != row_ratios(module.__dict__.get("_legacy_swiglu_tp_ratios")):
        raise ValueError(
            "This checkpoint saved a gated linear_fc1's per-row weight quantizer state at another "
            "(expert) tensor-parallel size, and this load planned its rows without reading the "
            "checkpoint's layout. Restore with restore_sharded_modelopt_state first, or load at "
            "the (expert) tensor-parallel size it was saved at."
        )


def _note_swiglu_layout(module, layout):
    (
        module._legacy_swiglu_quantizer_state,
        module._legacy_swiglu_tp_ratios,
        module._legacy_swiglu_pin_state,
    ) = layout


def _ggml_pin_layout(module, state, saved) -> dict[str, bool]:
    """Read each gated FC1 pin's unsplit or gate/up keys from actual checkpoint metadata."""
    mlp = module.__dict__.get("_modelopt_mlp")
    if saved is None or mlp is None or not mlp.config.gated_linear_unit:
        return {}
    pins = {
        name: buffer
        for name, buffer in module.named_buffers()
        if name.startswith("weight_quantizer.") and PINNED_PAYLOAD_PREFIX in name
    }
    shapes = {
        f"{name}.{buffer}": tuple(meta.get("shape", ()))
        for name, substate in (state.get("modelopt_quantizer_state") or {}).items()
        for buffer, meta in substate.get("_pytorch_state_metadata", {}).get("buffers", {}).items()
    }
    for name in saved:
        buffer = re.sub(r"_[wv]$", "", name)
        if buffer.startswith("weight_quantizer.") and PINNED_PAYLOAD_PREFIX in buffer:
            if buffer not in pins:
                raise ValueError(f"The checkpoint saves {name}, but its GGML pin is missing.")
    result = {}
    for name, buffer in pins.items():
        split = {f"{name}_w", f"{name}_v"}
        found = ({name} | split) & saved.keys()
        if found == {name}:
            # Old pins stored each TP rank's [gate, up] rows without the weight's factory.
            # Different TP sizes need an additional row-order conversion, not plain sharding.
            if shapes.get(name) != tuple(buffer.shape):
                raise NotImplementedError(
                    f"Legacy unsplit GGML pin {name} must load at its saved tensor parallelism."
                )
            result[name] = True
        elif found == split:
            result[name] = False
        else:
            raise ValueError(
                f"The checkpoint must save GGML pin {name} unsplit or as one complete gate/up "
                f"pair, not {sorted(found)}."
            )
    return result


def _swiglu_layout(
    module, state, saved=None
) -> tuple[bool, dict[str, tuple[int, int]] | None, dict[str, bool]]:
    """How ``state``'s checkpoint laid out a gated linear_fc1's per-row quantizer state.

    Whether in the legacy layout, and if so the per-row state it saved at another TP size. Raises if
    the checkpoint's sizes can't place this module's rows; ModelOpt's restores then raise on every
    rank before any module notes its layout.
    """
    # TODO(OMNIML-6311): Drop the legacy layout only once the SwiGLU writer has been the default for a
    # release (the default writer still saves it).
    pins = _ggml_pin_layout(module, state, saved)
    saved_shapes = {
        f"{name}.{buffer}": tuple(meta["shape"])
        for name, substate in (state.get("modelopt_quantizer_state") or {}).items()
        if name.split(".")[0] == "weight_quantizer"
        for buffer, meta in substate.get("_pytorch_state_metadata", {}).get("buffers", {}).items()
        if buffer in ("_amax", "_scale") and "shape" in meta
    }
    mlp = module.__dict__.get("_modelopt_mlp")
    gated = (mlp is not None and mlp.config.gated_linear_unit) or _gated_grouped_fc1(module)
    numels = _weight_quantizer_numels(module)
    # A tensor the checkpoint holds (``saved``, also as gate and up rows) with more than one value,
    # whose axis its state doesn't record, in either layout.
    for name, shape in (saved or {}).items() if gated else ():
        buffer = re.sub(r"_[wv]$", "", name)
        if _PER_ROW_STATE.match(f"linear_fc1.{buffer}") and buffer in numels:
            # Gate and up rows prove row state, even of one value each.
            if buffer not in saved_shapes and (name != buffer or math.prod(shape) > 1):
                raise ValueError(
                    f"The checkpoint saves {name}, but its ModelOpt state records no shape for it."
                )
    legacy_numels = state.get("modelopt_swiglu_legacy_numels", {})
    for name in _blocks_across_gate_and_up(module) if gated else ():
        # Saved as plain rows of blocks, which hold this rank's rows only at the same TP size.
        shape = saved_shapes.get(name)
        saved_numel = legacy_numels.get(name, None if shape is None else math.prod(shape))
        if saved_numel is not None and saved_numel != numels[name]:
            raise ValueError(
                f"{name}'s blocks each hold both gate and up rows of this gated linear_fc1, so it "
                "restores only at the (expert) tensor parallelism size it was saved at."
            )
    if "modelopt_swiglu_quantizer_state" in state:
        return False, None, pins
    saved_numels = {name: math.prod(shape) for name, shape in saved_shapes.items()}
    # Saved in an older checkpoint's layout (see quant_module_get_extra_state).
    saved_numels.update(legacy_numels)
    if _gated_grouped_fc1(module):
        # Every expert is sized alike: one this state doesn't hold (e.g. at a smaller EP size) as
        # expert 0, as quant_module_set_extra_state restores it.
        for name in _swiglu_row_buffers(module):
            expert0 = _EXPERT_QUANTIZER.sub("weight_quantizer.0", name, count=1)
            if name not in saved_numels and expert0 in saved_numels:
                saved_numels[name] = saved_numels[expert0]
    # State saved at another TP size, by key: tp_size * numel // saved_numel ranks saved it.
    saved_tp_sizes = {
        _check_saved_numel(name, rows, numels[name], saved_numels.get(name), _tp_size(module))
        for name, rows in _swiglu_row_buffers(module).items()
    }
    if len(saved_tp_sizes) > 1:
        # One checkpoint, saved at one TP size: its buffers would be planned at different ones.
        raise ValueError(
            f"The checkpoint's sizes of this gated linear_fc1's per-row state imply different "
            f"tensor parallelism sizes {sorted(saved_tp_sizes)}."
        )
    if gated:
        # Column-parallel, so each row's shape is the same at any TP size: one saved along another
        # axis (e.g. per input channel of a square linear_fc1) can have as many values, saved under
        # the same key and global shape, but they aren't this buffer's rows.
        for name, buffer in module.weight_quantizer.named_buffers(prefix="weight_quantizer"):
            shape = saved_shapes.get(name)
            if _PER_ROW_STATE.match(f"linear_fc1.{name}") and shape is not None:
                if shape[1:] != tuple(buffer.shape[1:]):
                    raise ValueError(
                        f"The checkpoint saved {name} as {list(shape)}, along another axis than "
                        f"this gated linear_fc1's {list(buffer.shape)}: quantize it alike."
                    )
    return (
        True,
        {
            name: (numels[name], saved)
            for name, saved in saved_numels.items()
            if numels.get(name, saved) != saved
        },
        pins,
    )


def _swiglu_row_buffers(module) -> dict[str, int]:
    """A gated linear_fc1's per-row weight quantizer buffers, by state-dict name: its rows.

    Counted in blocks for 2D-block state, whose rows of blocks are placed like rows.
    """
    if _gated_grouped_fc1(module):
        # Each expert's own rows, by its weight quantizer weight_quantizer.<i>.
        return {
            name: rows // block
            for name, buffer in module.weight_quantizer.named_buffers(prefix="weight_quantizer")
            if (m := _EXPERT_QUANTIZER.match(name))
            and _PER_ROW_STATE.match(f"linear_fc1.{name}")
            and _has_swiglu_rows(
                buffer,
                rows := getattr(module, f"weight{m[1]}").shape[0],
                block := _row_block(module, name),
            )
        }
    mlp = module.__dict__.get("_modelopt_mlp")
    quantizer = getattr(module, "weight_quantizer", None)
    if mlp is None or quantizer is None or not mlp.config.gated_linear_unit:
        return {}
    # Rows of linear_fc1 itself: a flattened buffer (e.g. a compressed INT4 scale) has more entries.
    return {
        name: module.weight.shape[0] // _row_block(module, name)
        for name, buffer in quantizer.named_buffers(prefix="weight_quantizer")
        if _PER_ROW_STATE.match(f"linear_fc1.{name}")
        and mlp._is_swiglu_row_state(f"linear_fc1.{name}", None)
    }


def _blocks_across_gate_and_up(module) -> set[str]:
    """A gated linear_fc1's 2D-block buffers by state-dict name whose blocks hold gate and up rows."""
    names = set()
    for name, buffer in module.weight_quantizer.named_buffers(prefix="weight_quantizer"):
        expert = _EXPERT_QUANTIZER.match(name) if _gated_grouped_fc1(module) else None
        if not _PER_ROW_STATE.match(f"linear_fc1.{name}") or (
            _gated_grouped_fc1(module) and expert is None
        ):
            continue
        rows = getattr(module, f"weight{expert[1]}" if expert else "weight").shape[0]
        block = _row_block(module, name)
        if (
            block > 1
            and buffer.dim() > 1
            and buffer.shape[0] == -(-rows // block)
            and not _has_swiglu_rows(buffer, rows, block)
        ):
            names.add(name)
    return names


def _row_geometry(module, state=None) -> tuple:
    """A gated linear_fc1's per-row weight quantizer buffers: each one's shape and whether it has rows.

    With ``state``, also the shapes it saved them in. Peers holding the same module compare it: a
    buffer one rebuilt per-tensor and another per-row plans a replicated value on one and a row
    shard on the other, under the same key.
    """
    mlp = module.__dict__.get("_modelopt_mlp")
    quantizer = getattr(module, "weight_quantizer", None)
    if mlp is None or quantizer is None or not mlp.config.gated_linear_unit:
        return ()
    rows = _swiglu_row_buffers(module)
    live = tuple(
        sorted(
            (name, tuple(buffer.shape), name in rows)
            for name, buffer in quantizer.named_buffers(prefix="weight_quantizer")
            if _PER_ROW_STATE.match(f"linear_fc1.{name}")
        )
    )
    saved = tuple(
        sorted(
            (f"{name}.{buffer}", tuple(meta.get("shape", ())))
            for name, substate in ((state or {}).get("modelopt_quantizer_state") or {}).items()
            if name.split(".")[0] == "weight_quantizer"
            for buffer, meta in substate.get("_pytorch_state_metadata", {})
            .get("buffers", {})
            .items()
            if buffer in ("_amax", "_scale")
        )
    )
    return live, saved


def _tp_size(module) -> int:
    """The tensor-parallel size gated ``module``'s state is sharded at: its MLP's (expert TP for experts)."""
    if isinstance(module, _QuantMegatronTEGroupedLinear):
        return get_pg_size(module._expert_parallel_groups()[1])
    group = getattr(module.__dict__.get("_modelopt_mlp"), "tp_group", None)
    if group is None:
        return mcore_parallel.get_tensor_model_parallel_world_size()
    return get_pg_size(group)


def _check_saved_numel(name: str, rows: int, numel: int, saved: int | None, tp_size: int) -> int:
    """The TP size a legacy checkpoint saved per-row state ``name`` at, from its ``saved`` size.

    Raise unless it places the rows as ``_legacy_swiglu_factory`` plans them: ``rows`` gate and up
    rows of this rank's ``numel``, saved by a whole number of ranks, in blocks both sizes hold whole.
    """
    saved_tp_size = tp_size * numel // saved if saved and saved > 0 else 0
    if not saved_tp_size or saved_tp_size * saved != tp_size * numel:
        raise ValueError(
            f"The checkpoint records no usable size for {name} ({saved}) to place its rows at "
            f"tensor parallelism {tp_size}."
        )
    held = math.lcm(tp_size, saved_tp_size) // tp_size
    if rows % (2 * held):
        raise ValueError(
            f"{name}'s {rows} gate and up rows don't split into the blocks of the checkpoint's "
            f"tensor parallelism {saved_tp_size}."
        )
    return saved_tp_size


def _weight_quantizer_numels(module) -> dict[str, int]:
    """Size of each weight quantizer buffer of ``module``, by state-dict name."""
    quantizer = getattr(module, "weight_quantizer", None)
    if quantizer is None:
        return {}
    return {name: b.numel() for name, b in quantizer.named_buffers(prefix="weight_quantizer")}


def _legacy_swiglu_factory(sharded_tensor, numel, saved_numel):
    """Plan a gated ``linear_fc1``'s row state in a legacy checkpoint's layout at another TP size.

    Legacy checkpoints shard it like any column-parallel state, as each saving rank's ``[gate, up]``
    rows. This rank's gate and up rows are planned as blocks at their offsets in that layout, so a
    load fills them, and a save (e.g. after a load that failed before its plan) writes them there.
    """
    axis = sharded_tensor.prepend_axis_num
    tp_size = sharded_tensor.axis_fragmentations[axis]
    tp_rank = sharded_tensor.global_offset[axis] // sharded_tensor.local_shape[0]
    saved_tp_size = tp_size * numel // saved_numel
    # Gate (and up) rows in blocks that this rank and each saving rank hold whole.
    blocks = math.lcm(tp_size, saved_tp_size)
    held, saved = blocks // tp_size, blocks // saved_tp_size
    rows = sharded_tensor.local_shape[0] // (2 * held)

    def build_fn(key, data, replica_id, flattened_range):
        shards = []
        for half in range(2):
            for i in range(held):
                block = tp_rank * held + i
                offset = list(sharded_tensor.global_offset)
                offset[axis] = ((2 * (block // saved) + half) * saved + block % saved) * rows
                fragmentations = list(sharded_tensor.axis_fragmentations)
                fragmentations[axis] = 2 * blocks
                local = data.narrow(0, (half * held + i) * rows, rows)
                # Megatron may remap the factory's key (e.g. to global layer numbers under PP).
                shards.append(
                    dataclasses.replace(
                        sharded_tensor,
                        key=key,
                        data=local,
                        local_shape=tuple(local.shape),
                        global_offset=tuple(offset),
                        axis_fragmentations=tuple(fragmentations),
                        replica_id=replica_id,
                    )
                )
        return shards

    return ShardedTensorFactory(
        sharded_tensor.key, sharded_tensor.data, build_fn, torch.cat, sharded_tensor.replica_id
    )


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
class _MegatronSequentialMLP(_PostFC2RouterWeightingMixin, DynamicModule):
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
        # The sizes a re-save recorded of its legacy layout (see _swiglu_layout), by expert alike.
        legacy_numels = {}
        for i, state in enumerate(held):
            saved = state.get("modelopt_quantizer_state") or {}
            experts = {m[1] for name in saved if (m := _EXPERT_QUANTIZER.match(name))}
            # Every EP rank holds as many experts.
            expert = str((first_expert + i) % len(experts))
            for name, substate in saved.items():
                if (m := _EXPERT_QUANTIZER.match(name)) and m[1] == expert:
                    quantizer_state[f"weight_quantizer.{i}{name[m.end() :]}"] = substate
            for name, numel in (state.get("modelopt_swiglu_legacy_numels") or {}).items():
                if (m := _EXPERT_QUANTIZER.match(name)) and m[1] == expert:
                    legacy_numels[f"weight_quantizer.{i}{name[m.end() :]}"] = numel
        state = {**held[0], "modelopt_quantizer_state": quantizer_state}
        state.pop("modelopt_swiglu_legacy_numels", None)
        if legacy_numels:
            state["modelopt_swiglu_legacy_numels"] = legacy_numels
        return state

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
        self._refuse_partly_restored()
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
        rows = _swiglu_row_buffers(self)
        legacy_ratios = {
            name: ratio
            for name, ratio in (self.__dict__.get("_legacy_swiglu_tp_ratios") or {}).items()
            if name in rows
        }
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
                name = f"weight_quantizer.{gemm_idx}.{sub}"
                if name in legacy_ratios:
                    # A gated linear_fc1's rows as a checkpoint at another expert TP size laid them
                    # out (see _swiglu_layout).
                    sh_ten = _legacy_swiglu_factory(sh_ten, *legacy_ratios[name])
                sharded_state_dict[f"{prefix}{name}"] = sh_ten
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
class _MegatronTEGroupedMLP(_PostFC2RouterWeightingMixin, _MegatronMLP):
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


def _core_attention_data_parallel_group():
    """Use the group sharing an attention layer's checkpoint tensors."""
    try:
        return get_data_parallel_group(with_context_parallel=True)
    except AssertionError:
        return get_data_parallel_group()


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
        self.parallel_state = ParallelState(
            _core_attention_data_parallel_group(),
            mcore_parallel.get_tensor_model_parallel_group(),
        )

    def forward(self, query, key, value, *args, **kwargs):
        """Apply post-RoPE quantization to KV cache."""
        inputs = (query, key, value)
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
        if any(new is not old for new, old in zip((query, key, value), inputs)):
            # Megatron hands Q, K and V in as strided views of one fused QKV buffer, and a
            # quantizer returns a new contiguous tensor. Quantizing only some of them (e.g. K
            # and V for the KV cache) leaves a mix of the two layouts, which Transformer Engine's
            # attention silently misreads (wrong outputs, no error; seen with TE 2.18 in both
            # THD and SBHD formats). Give it one consistent layout.
            query, key, value = (t if t is None else t.contiguous() for t in (query, key, value))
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


class _QuantSimplifiedSparseAttentionCore(_QuantCoreAttention):
    """Quantize sparse attention operands and keep the native indexer checkpoint layout."""

    _operand_quantizer_names = ("q_bmm_quantizer", "k_bmm_quantizer", "v_bmm_quantizer")

    def _operand_quantizers(self):
        return tuple(getattr(self, name) for name in self._operand_quantizer_names)

    def modelopt_validate_calibration(self, *, rank_local, uses_awq):
        """Reject SSA operand recipes that calibration, forward, or checkpointing cannot support."""
        replicas = get_pg_size(_core_attention_data_parallel_group()) if rank_local else 1
        for name in self._operand_quantizer_names:
            operand = getattr(self, name)
            stages = operand if isinstance(operand, SequentialQuantizer) else (operand,)
            for index, quantizer in enumerate(stages):
                if not quantizer.is_enabled:
                    continue
                if not quantizer.fake_quant:
                    raise NotImplementedError(
                        f"Sparse attention {name} stage {index + 1} requires fake quantization "
                        "because native SSA receives dequantized operands."
                    )
                static_bias = quantizer.bias_type == "static"
                if static_bias and any(isinstance(axis, int) for axis in quantizer.bias):
                    raise NotImplementedError(
                        f"Sparse attention {name} does not support axis-based static affine bias. "
                        "Use a scalar KV-cache recipe such as nvfp4."
                    )
                if quantizer._use_constant_amax or quantizer._constant_amax is not None:
                    continue
                # Native SSA passes [sequence, batch, head, channel] operands to QDQ.
                alias_axis = quantizer._axis_from_block_sizes(4)
                needs_amax = not quantizer._dynamic and (
                    alias_axis is not None or not quantizer.is_mx_format
                )
                if alias_axis is not None:
                    non_scalar_layout = bool(alias_axis)
                else:
                    non_scalar_layout = (
                        isinstance(quantizer.axis, int)
                        or bool(quantizer.axis)
                        or quantizer.is_static_block_quant
                    )
                if needs_amax and non_scalar_layout:
                    raise NotImplementedError(
                        f"Sparse attention {name} stage {index + 1} requires scalar calibrated amax. "
                        "Use a per-tensor or dynamic-block KV-cache recipe such as nvfp4."
                    )
                # AWQ temporarily keeps only stage 0 and revisits sequential weights afterward.
                if uses_awq and index > 0 and (needs_amax or static_bias):
                    raise NotImplementedError(
                        f"AWQ cannot calibrate sparse attention {name} stage {index + 1}. "
                        "Use max calibration or keep data-driven operand calibration in stage 1."
                    )
                if replicas > 1 and needs_amax:
                    raise NotImplementedError(
                        f"Sparse attention {name} requires shared amax across its {replicas} DP/CP "
                        f"replicas, but {', '.join(rank_local)} keeps local statistics. "
                        "Calibrate with distributed_sync=True."
                    )

    def modelopt_check_saved_tensors(self, saved, layout=None):
        """Reject saved operand buffers that the checkpoint metadata did not reconstruct."""
        prefixes = tuple(f"{name}." for name in self._operand_quantizer_names)
        orphaned = {key for key in saved if key.startswith(prefixes)} - dict(
            self.named_buffers()
        ).keys()
        if orphaned:
            raise ValueError(f"Sparse attention checkpoint is missing state for {sorted(orphaned)}")

    # PyTorch checks for class-level overrides before calling the serialization hooks.
    def get_extra_state(self):
        return quant_module_get_extra_state(self)

    def set_extra_state(self, state):
        quant_module_set_extra_state(self, state)

    def _validate_scalar_operand_state(self):
        """Reject non-scalar operand buffers at the SSA checkpoint boundary."""
        if any(
            value.numel() != 1
            for quantizer in self._operand_quantizers()
            for value in quantizer.state_dict().values()
        ):
            raise NotImplementedError(
                "Sparse attention operand quantizers require scalar checkpoint state"
            )

    def modelopt_post_restore(self, name=""):
        self._validate_scalar_operand_state()
        for quantizer in self._operand_quantizers():
            quantizer.to(device=self.device)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        self._validate_scalar_operand_state()
        # The base quantized core flattens leaf state. The native core delegates to its indexer.
        return self.original_cls.sharded_state_dict(self, prefix, sharded_offsets, metadata)


if SimplifiedSparseAttentionCore is not None:
    QuantModuleRegistry.register(
        {SimplifiedSparseAttentionCore: "megatron_SimplifiedSparseAttentionCore"}
    )(_QuantSimplifiedSparseAttentionCore)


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


class _MegatronLinearAttentionMixin(_LinearAttentionQuantMixin):
    """Wrap the kernel call in both direct and recomputed Megatron forwards."""

    # PyTorch requires class-level overrides to save/load ``_extra_state``;
    # instance-level ModelOpt callbacks alone are not sufficient for GDN or KDA.
    def get_extra_state(self):
        return quant_module_get_extra_state(self)

    def set_extra_state(self, state):
        quant_module_set_extra_state(self, state)

    def _setup(self):
        super()._setup()
        self._register_temp_attribute("_linear_attention_gate_inputs", None)
        self._register_temp_attribute("_linear_attention_recompute", False)
        try:
            data_parallel_group = get_data_parallel_group(with_context_parallel=True)
        except AssertionError:
            data_parallel_group = get_data_parallel_group()
        self.parallel_state = ParallelState(
            data_parallel_group,
            mcore_parallel.get_tensor_model_parallel_group(),
        )
        # Older checkpoints can lack the extra state of the state adapter.
        self._register_load_state_dict_pre_hook(
            lambda state_dict, prefix, *args, **kwargs: state_dict.setdefault(
                f"{prefix}_extra_state"
            )
        )

    @property
    def _serving_arithmetic(self):
        return (
            self.linear_attention_config.backend == "serving" and self.linear_attention_is_enabled
        )

    def _prepare_input_for_gated_delta_rule(self, *args, **kwargs):
        # Preserve raw BF16 Q/K: prefill stores normalized BF16 operands, whereas
        # decode normalizes inside its FP32 update. One shared pre-normalization
        # would irreversibly change the suffix state trajectory.
        normalize = self.use_qk_l2norm
        if self._serving_arithmetic:
            self.use_qk_l2norm = False
        try:
            return super()._prepare_input_for_gated_delta_rule(*args, **kwargs)
        finally:
            self.use_qk_l2norm = normalize

    @contextmanager
    def _quantized_linear_attention_kernel(self):
        kernel = self.gated_delta_rule
        previous_gates = self._linear_attention_gate_inputs

        def run_kernel(*args, **kwargs):
            kwargs["use_qk_l2norm_in_kernel"] = self.use_qk_l2norm
            if self._linear_attention_gate_inputs is None:
                raise NotImplementedError(
                    "Serving state QAT requires raw gates captured by Megatron's _compute_gates hook"
                )
            kwargs["gate_inputs"] = self._linear_attention_gate_inputs
            return self._linear_attention_kernel(kernel, *args, **kwargs)

        self.gated_delta_rule = run_kernel
        self._linear_attention_gate_inputs = None
        try:
            yield
        finally:
            self.gated_delta_rule = kernel
            self._linear_attention_gate_inputs = previous_gates

    def forward(self, *args, **kwargs):
        self.validate_linear_attention_execution()
        recompute = getattr(self, "recompute_gdn", False)
        capture = self._serving_arithmetic and self.training and recompute
        previous = self._linear_attention_recompute
        self._linear_attention_recompute = capture
        if capture:
            # The adapter checkpoints the same core, with microbatch-local metadata.
            self.recompute_gdn = False
        try:
            return super().forward(*args, **kwargs)
        finally:
            self._linear_attention_recompute = previous
            if capture:
                self.recompute_gdn = recompute

    def _forward_compute(self, hidden_states, *args, **kwargs):
        return self._run_linear_attention_compute(
            super()._forward_compute, hidden_states, *args, **kwargs
        )

    def forward_pre_attn_and_core_attn(self, hidden_states, *args, **kwargs):
        # Core's two-stage schedules can call this entry point without forward().
        self.validate_linear_attention_execution()
        return self._run_linear_attention_compute(
            super().forward_pre_attn_and_core_attn, hidden_states, *args, **kwargs
        )

    def _run_linear_attention_compute(self, compute, hidden_states, *args, **kwargs):
        if not self._serving_arithmetic:
            return compute(hidden_states, *args, **kwargs)
        lengths = self._linear_attention_prefill_lengths
        sequence_lengths = self._linear_attention_sequence_lengths
        if lengths is None:
            raise ValueError("State quantization requires explicit prefill lengths")
        arguments = inspect.signature(compute).bind(hidden_states, *args, **kwargs)
        packed = arguments.arguments.get("packed_seq_params")
        cu_seqlens = arguments.arguments.get("cu_seqlens_q")
        if packed is not None and packed.qkv_format == "thd":
            if cu_seqlens is None:
                cu_seqlens = packed.cu_seqlens_q_padded
                if cu_seqlens is None:
                    cu_seqlens = packed.cu_seqlens_q
            actual = packed.cu_seqlens_q
            if actual is None:
                if sequence_lengths is None:
                    raise ValueError(
                        "Packed state QAT requires valid sequence_lengths or cu_seqlens_q"
                    )
            else:
                real_bounds = _lengths(actual, "Packed boundaries")
                valid = tuple(end - start for start, end in pairwise(real_bounds))
                if sequence_lengths is None:
                    sequence_lengths = valid
                elif len(sequence_lengths) != len(valid) or any(
                    length > end for length, end in zip(sequence_lengths, valid)
                ):
                    raise ValueError("Sequence lengths exceed the packed valid token counts")
        boundaries = self._linear_attention_cu_seqlens.resolve(cu_seqlens)
        if self._linear_attention_recompute:
            # Packed metadata may refer to buffers reused by a later pipeline microbatch.
            for name, value in list(arguments.arguments.items()):
                if name == "cu_seqlens_q" and value is not None:
                    arguments.arguments[name] = value.clone()
                elif name == "packed_seq_params" and value is not None:
                    snapshot = copy(value)
                    for key, tensor in vars(value).items():
                        if isinstance(tensor, torch.Tensor):
                            setattr(snapshot, key, tensor.clone())
                    arguments.arguments[name] = snapshot

        # Megatron checkpoint preserves RNG, but does not capture PyTorch autocast.
        autocast_enabled = torch.is_autocast_enabled("cuda")
        autocast_dtype = torch.get_autocast_dtype("cuda")

        def write_mode():
            state = self._linear_attn_state
            return self.linear_attention_config.rounding, state.is_enabled, state._if_quant

        saved_mode = write_mode() if self._linear_attention_recompute else None

        def run(hidden):
            if saved_mode is not None and write_mode() != saved_mode:
                raise RuntimeError("The state write mode changed during selective recompute")
            with (
                torch.autocast("cuda", enabled=autocast_enabled, dtype=autocast_dtype),
                linear_attention_training_phase(
                    self, lengths, sequence_lengths=sequence_lengths, cu_seqlens=boundaries
                ),
                self._quantized_linear_attention_kernel(),
            ):
                return compute(hidden, *arguments.args[1:], **arguments.kwargs)

        if self._linear_attention_recompute:
            if self.config.fp8 or getattr(self.config, "fp4", None):
                # Match Megatron-Core's checkpoint dispatch so TE restores its FP8/FP4 RNG and
                # recipe state during recompute.
                from megatron.core.extensions.transformer_engine import te_checkpoint

                return te_checkpoint(
                    run,
                    self.config.distribute_saved_activations,
                    tensor_parallel.random.get_cuda_rng_tracker,
                    mcore_parallel.get_tensor_model_parallel_group(),
                    hidden_states,
                )
            return tensor_parallel.checkpoint(
                run, self.config.distribute_saved_activations, hidden_states
            )
        return run(hidden_states)

    def validate_linear_attention_execution(self):
        super().validate_linear_attention_execution()
        self._validate_linear_attention_config()
        active = self.linear_attention_is_enabled
        serving = self.linear_attention_config.backend == "serving" and active
        if active and not serving:
            self.validate_linear_attention()
        if self.config.context_parallel_size > 1 and active:
            raise NotImplementedError("GDN/KDA QAT does not support Megatron context parallelism.")
        if serving and self.training and self.config.recompute_granularity == "full":
            raise NotImplementedError(
                "State QAT supports selective GDN recompute, not full-layer recompute"
            )
        if serving and (
            not hasattr(super(), "_compute_gates")
            or not (
                hasattr(super(), "_forward_compute")
                or hasattr(super(), "forward_pre_attn_and_core_attn")
            )
        ):
            raise NotImplementedError(
                "Serving state QAT requires Megatron-Core's _compute_gates and either "
                "_forward_compute or forward_pre_attn_and_core_attn to preserve raw gates and "
                "packed sequence lengths. Upgrade Megatron-Core."
            )

    def _validate_linear_attention_config(self):
        if self._serving_arithmetic and self.config.deterministic_mode:
            raise NotImplementedError("Serving state QAT requires non-deterministic kernels")
        if self._serving_arithmetic and (
            not hasattr(super(), "_prepare_input_for_gated_delta_rule")
            or getattr(self, "gdn_pre_gated_delta_rule_fusion", False)
        ):
            raise NotImplementedError(
                "Serving arithmetic requires Megatron's unfused input-preparation hook"
            )


if HAS_GDN:

    @QuantModuleRegistry.register({GatedDeltaNet: "megatron_GatedDeltaNet"})
    class _QuantGatedDeltaNet(_MegatronLinearAttentionMixin, GatedDeltaNetStateQuantMixin):
        """Megatron GDN with serving-aligned state fake quantization."""

        _linear_attention_kernel = (
            GatedDeltaNetStateQuantMixin._state_quantized_chunk_gated_delta_rule
        )

        def _compute_gates(self, a_log, dt_bias, batch, seq_len, *gate_feats):
            gate, inputs = super()._compute_gates(a_log, dt_bias, batch, seq_len, *gate_feats)
            if self._serving_arithmetic:
                raw_beta, raw_gate = gate_feats
                # Native prefill/decode own gate activation and its phase-specific rounding.
                self._linear_attention_gate_inputs = (
                    raw_gate.reshape(batch, seq_len, -1),
                    raw_beta.reshape(batch, seq_len, -1),
                    a_log,
                    dt_bias,
                )
            return gate, inputs

        def _setup(self):
            super()._setup()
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
            if self._serving_arithmetic or hasattr(GatedDeltaNet, "forward_pre_attn_and_core_attn"):
                return super().forward(*args, **kwargs)
            with self._quantized_gdn_kernel():
                return super().forward(*args, **kwargs)

        def forward_pre_attn_and_core_attn(self, *args, **kwargs):
            if self._serving_arithmetic:
                return super().forward_pre_attn_and_core_attn(*args, **kwargs)
            with self._quantized_gdn_kernel():
                return super().forward_pre_attn_and_core_attn(*args, **kwargs)


if HAS_KDA:

    @QuantModuleRegistry.register({KimiDeltaAttention: "megatron_KimiDeltaAttention"})
    class _QuantKimiDeltaAttention(
        _MegatronLinearAttentionMixin, KimiDeltaAttentionStateQuantMixin
    ):
        """Megatron KDA with decode-aware state fake quantization."""

        _linear_attention_kernel = KimiDeltaAttentionStateQuantMixin._state_quantized_chunk_kda

        def _validate_linear_attention_config(self):
            super()._validate_linear_attention_config()
            if self._serving_arithmetic and (
                getattr(self.config, "kda_safe_gate", False)
                or getattr(self.config, "kda_lower_bound", None) is not None
            ):
                raise NotImplementedError("Serving KDA state QAT requires unbounded softplus gates")

        def _compute_gates(self, a_log, dt_bias, batch, seq_len, *gate_feats):
            gate, inputs = super()._compute_gates(a_log, dt_bias, batch, seq_len, *gate_feats)
            if self._serving_arithmetic:
                raw_gate, raw_beta = gate_feats
                self._linear_attention_gate_inputs = (
                    raw_gate.reshape_as(gate),
                    raw_beta.reshape_as(inputs["beta"]),
                    a_log,
                    dt_bias,
                )
            return gate, inputs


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
