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

"""Plugin to add NAS/Pruning support for megatron-core Language models like GPT and Mamba."""

import types
from abc import ABC
from collections.abc import Callable, Sequence
from functools import partial

import torch
import torch.nn as nn
import transformer_engine as te
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelGroupedLinear,
    TEColumnParallelLinear,
    TEDotProductAttention,
    TELayerNormColumnParallelLinear,
    TELinear,
    TERowParallelGroupedLinear,
    TERowParallelLinear,
)
from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from megatron.core.models.gpt import GPTModel
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.parallel_state import is_pipeline_first_stage, is_pipeline_last_stage
from megatron.core.ssm.gated_delta_net import GatedDeltaNet
from megatron.core.tensor_parallel.layers import (
    ColumnParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
)
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.moe import moe_utils
from megatron.core.transformer.moe.experts import SequentialMLP, TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.multi_latent_attention import MLASelfAttention
from megatron.core.transformer.transformer_layer import TransformerLayer

from modelopt.torch.nas.modules import DynamicModuleList
from modelopt.torch.opt.dynamic import DynamicModule
from modelopt.torch.opt.hparam import HPType
from modelopt.torch.trace import Symbol
from modelopt.torch.utils import distributed as dist
from modelopt.torch.utils import make_divisible

from ..hparams.concat import build_concat_hp
from ..modules import _DynamicLayerNorm
from ..modules.utils import get_sliced_tensor, get_sliced_tensor_by_slices
from ..registry import DMRegistry
from ..traced_hp import TracedHp

# Megatron-LM instantiates Nemotron-H et al. as HybridModel; the deprecated MambaModel subclass
# shares its forward, so DMRegistry resolves those instances to this registration as well.
SUPPORTED_MODELS = {
    GPTModel: "megatron.core.models.gpt.GPTModel",
    HybridModel: "megatron.core.models.hybrid.HybridModel",
}

try:
    import mamba_ssm  # noqa: F401
    from megatron.core.ssm.mamba_layer import MambaLayer
    from megatron.core.ssm.mamba_mixer import ExtendedRMSNorm, MambaMixer

    HAS_MAMBA = True
except ImportError:
    HAS_MAMBA = False

# Attention module types that _DynamicTransformerLayer converts.
_ATTENTION_TYPES: tuple[type, ...] = (SelfAttention, MLASelfAttention, GatedDeltaNet)

# This module only registers DynamicModules; it exports no public API.
__all__ = []


# Local Parallel Linear DynamicModules ##########################################################################
class _DynamicParallelLinear(DynamicModule):
    """A parallel linear layer with dynamic hyperparams."""

    def _setup(self, *, input_size: TracedHp | None = None, output_size: TracedHp | None = None):
        # register hyperparameters
        if input_size is None:
            input_size = TracedHp(list(range(1, self.input_size + 1)))
        self._register_hparam("input_size", input_size)

        if output_size is None:
            output_size = TracedHp(list(range(1, self.output_size + 1)))
        self._register_hparam("output_size", output_size)

        # register dynamic attributes of the class
        self._register_dynamic_attribute("weight", self._get_weight)
        self._register_dynamic_attribute("bias", self._get_bias)

    @staticmethod
    def _get_weight(mod: "_DynamicParallelLinear", weight: torch.Tensor) -> torch.Tensor:
        return get_sliced_tensor(mod, weight, "output_size", "input_size")

    @staticmethod
    def _get_bias(mod: "_DynamicParallelLinear", bias: torch.Tensor | None) -> torch.Tensor | None:
        return get_sliced_tensor(mod, bias, "output_size")


@DMRegistry.register(
    {ColumnParallelLinear: "megatron.core.tensor_parallel.layers.ColumnParallelLinear"}
)
class _DynamicColumnParallelLinear(_DynamicParallelLinear):
    """A ColumnParallelLinear layer with dynamic hyperparams."""

    def _setup(self, *, input_size: TracedHp | None = None, output_size: TracedHp | None = None):
        super()._setup(input_size=input_size, output_size=output_size)
        self._register_dynamic_attribute(
            "output_size_per_partition", lambda mod, val: mod.output_size
        )


@DMRegistry.register({RowParallelLinear: "megatron.core.tensor_parallel.layers.RowParallelLinear"})
class _DynamicRowParallelLinear(_DynamicParallelLinear):
    """A RowParallelLinear layer with dynamic hyperparams."""

    def _setup(self, *, input_size: TracedHp | None = None, output_size: TracedHp | None = None):
        super()._setup(input_size=input_size, output_size=output_size)
        self._register_dynamic_attribute(
            "input_size_per_partition", lambda mod, val: mod.input_size
        )


# TE Parallel Linear DynamicModules ################################################################
class _DynamicTEParallelLinear(DynamicModule):
    """Base for TE parallel linear layers that use in_features/out_features naming."""

    def _setup(self, *, input_size: TracedHp | None = None, output_size: TracedHp | None = None):
        if input_size is None:
            input_size = TracedHp(list(range(1, self.in_features + 1)))
        self._register_hparam("input_size", input_size)

        if output_size is None:
            output_size = TracedHp(list(range(1, self.out_features + 1)))
        self._register_hparam("output_size", output_size)

        self._register_dynamic_attribute("weight", self._get_weight)
        # TE stores a zero-length tensor (not None) when bias=False; only register if non-empty
        if hasattr(self, "bias") and self.bias is not None and self.bias.numel() > 0:
            self._register_dynamic_attribute("bias", self._get_bias)
        self._register_dynamic_attribute("in_features", lambda mod, val: mod.input_size)
        self._register_dynamic_attribute("out_features", lambda mod, val: mod.output_size)

    @staticmethod
    def _get_weight(mod: "_DynamicTEParallelLinear", weight: torch.Tensor) -> torch.Tensor:
        return get_sliced_tensor(mod, weight, "output_size", "input_size")

    @staticmethod
    def _get_bias(
        mod: "_DynamicTEParallelLinear", bias: torch.Tensor | None
    ) -> torch.Tensor | None:
        return get_sliced_tensor(mod, bias, "output_size")


@DMRegistry.register(
    {TEColumnParallelLinear: "megatron.core.extensions.transformer_engine.TEColumnParallelLinear"}
)
class _DynamicTEColumnParallelLinear(_DynamicTEParallelLinear):
    """A TEColumnParallelLinear layer with dynamic hyperparams."""


@DMRegistry.register(
    {TERowParallelLinear: "megatron.core.extensions.transformer_engine.TERowParallelLinear"}
)
class _DynamicTERowParallelLinear(_DynamicTEParallelLinear):
    """A TERowParallelLinear layer with dynamic hyperparams."""


@DMRegistry.register({TELinear: "megatron.core.extensions.transformer_engine.TELinear"})
class _DynamicTELinear(_DynamicTEParallelLinear):
    """A (non-parallel) TELinear layer with dynamic hyperparams (e.g. MLA down projections)."""


@DMRegistry.register(
    {
        TELayerNormColumnParallelLinear: (
            "megatron.core.extensions.transformer_engine.TELayerNormColumnParallelLinear"
        )
    }
)
class _DynamicTELayerNormColumnParallelLinear(_DynamicTEParallelLinear):
    """A TELayerNormColumnParallelLinear with dynamic hyperparams (includes fused layernorm)."""

    def _setup(self, *, input_size: TracedHp | None = None, output_size: TracedHp | None = None):
        super()._setup(input_size=input_size, output_size=output_size)
        self._register_dynamic_attribute("layer_norm_weight", self._get_ln_param)
        if hasattr(self, "layer_norm_bias") and self.layer_norm_bias is not None:
            self._register_dynamic_attribute("layer_norm_bias", self._get_ln_param)

    @staticmethod
    def _get_ln_param(
        mod: "_DynamicTELayerNormColumnParallelLinear", val: torch.Tensor | None
    ) -> torch.Tensor | None:
        return get_sliced_tensor(mod, val, "input_size")


# Embedding DynamicModule ##########################################################################
@DMRegistry.register(
    {
        VocabParallelEmbedding: "megatron.core.tensor_parallel.layers.VocabParallelEmbedding",
        nn.Embedding: "nn.Embedding",
    },
)
class _DynamicEmbedding(DynamicModule):
    """A Embedding layer with dynamic hyperparams."""

    def _setup(self, *, embedding_dim: TracedHp | None = None):
        if embedding_dim is None:
            embedding_dim = TracedHp(list(range(1, self.embedding_dim + 1)))
        self._register_hparam("embedding_dim", embedding_dim)
        self._register_dynamic_attribute("weight", self._get_weight)

    @staticmethod
    def _get_weight(mod: "_DynamicEmbedding", weight: torch.Tensor) -> torch.Tensor:
        """Return the weight tensor of the embedding layer."""
        return get_sliced_tensor(mod, weight, None, "embedding_dim")


@DMRegistry.register(
    {
        LanguageModelEmbedding: "megatron.core.models.common.embeddings.language_model_embedding.LanguageModelEmbedding"
    }
)
class _DynamicLanguageModelEmbedding(DynamicModule):
    """A LanguageModelEmbedding layer with dynamic hyperparams."""

    def _setup(self):
        # Use same embedding_dim hparam for position and tokentype embeddings
        DMRegistry.convert(self.word_embeddings)
        hp_hidden_size = self.word_embeddings.get_hparam("embedding_dim")
        if hasattr(self, "position_embeddings") and self.position_embeddings is not None:
            DMRegistry.convert(self.position_embeddings, embedding_dim=hp_hidden_size)
        if hasattr(self, "tokentype_embeddings") and self.tokentype_embeddings is not None:
            DMRegistry.convert(self.tokentype_embeddings, embedding_dim=hp_hidden_size)

    def export(self) -> torch.nn.Module:
        self.word_embeddings.export()
        if hasattr(self, "position_embeddings") and self.position_embeddings is not None:
            self.position_embeddings.export()
        if hasattr(self, "tokentype_embeddings") and self.tokentype_embeddings is not None:
            self.tokentype_embeddings.export()
        return super().export()


# TE Normalization DynamicModule ###################################################################
@DMRegistry.register(
    {te.pytorch.LayerNorm: "te.pytorch.LayerNorm", te.pytorch.RMSNorm: "te.pytorch.RMSNorm"}
)
class _DynamicTENorm(_DynamicLayerNorm):
    """A ``te.pytorch.{Layer/RMS}Norm`` layer with dynamic hyperparams."""

    def _setup(self, *, num_features: TracedHp):
        """Setup the TENorm dynamic module with pre-defined num_features hparam."""
        self._register_hparam("num_features", num_features)
        # register dynamic attributes
        self._register_dynamic_attribute("weight", self._cut_to_active_features)
        if hasattr(self, "bias"):  # Bias is not present in RMSNorm
            self._register_dynamic_attribute("bias", self._cut_to_active_features)


# MLP DynamicModule ################################################################################
@DMRegistry.register(
    {
        MLP: "megatron.core.transformer.mlp.MLP",
        SharedExpertMLP: "megatron.core.transformer.moe.shared_experts.SharedExpertMLP",
    }
)
class _DynamicMLP(DynamicModule):
    """An MLP layer with dynamic hyperparams.

    Use for standard MLP and inside MoE layers (SequentialMLP and SharedExpertMLP).
    """

    def _setup(self, *, hidden_size: TracedHp, hp_name: str):
        """Setup the MLP dynamic module with global hidden_size hparam."""
        assert self.input_size == self.config.hidden_size, (
            "MLP input_size must be equal to hidden_size"
        )
        self.hparam_name = hp_name

        ffn_hidden_size = TracedHp(list(range(1, self.config.ffn_hidden_size + 1)))
        self._register_hparam(self.hparam_name, ffn_hidden_size)

        linear_fc1_output_size = (
            build_concat_hp([ffn_hidden_size] * 2)
            if self.config.gated_linear_unit
            else ffn_hidden_size
        )
        DMRegistry.convert(
            self.linear_fc1, input_size=hidden_size, output_size=linear_fc1_output_size
        )

        DMRegistry.convert(self.linear_fc2, input_size=ffn_hidden_size, output_size=hidden_size)

        self._register_dynamic_attribute("input_size", lambda mod, val: mod.linear_fc1.input_size)

    def modify(self, ffn_hidden_size_divisor: int, **kwargs) -> None:
        """Modify the ffn_hidden_size hparam choices based on search space config."""
        hp_mlp = self.get_hparam(self.hparam_name)
        choices = {int(make_divisible(c, ffn_hidden_size_divisor)) for c in hp_mlp.choices}  # type: ignore[arg-type]
        hp_mlp.choices = list(set(hp_mlp.choices) & choices | {hp_mlp.original})

    def export(self) -> torch.nn.Module:
        """Export the dynamic module to a torch.nn.Module."""
        self.linear_fc1.export()
        self.linear_fc2.export()
        return super().export()


# SelfAttention DynamicModules #####################################################################
def expand_head_indices(heads: torch.LongTensor, hidden_size_per_head: int) -> torch.LongTensor:
    """Expand each head index to hidden_size_per_head indices and offset by head * hidden_size_per_head."""
    return (
        heads[:, None].repeat(1, hidden_size_per_head) * hidden_size_per_head
        + torch.arange(hidden_size_per_head, device=heads.device)[None, :]
    ).flatten()


class NumAttentionHeadsHp(TracedHp):
    """Configurable hparam for total number of attention heads.

    Choices are constrained to be multiples of num_query_groups to maintain valid GQA configurations.
    Provides group-aware sorting and slicing through active_slice property.
    """

    def __init__(self, num_attention_heads: int, num_query_groups: int) -> None:
        """Initialize with choices that are multiples of num_query_groups."""
        choices = [
            h * num_query_groups for h in range(1, num_attention_heads // num_query_groups + 1)
        ]
        super().__init__(choices)
        self._num_query_groups = num_query_groups

    @property
    def num_heads_per_group(self) -> int:
        """Return the active number of heads per group."""
        active = self.active
        assert isinstance(active, int)
        return active // self._num_query_groups

    @property
    def active_slice(self) -> torch.LongTensor:
        """Return sorted indices for attention heads with group-aware sorting.

        Heads are sorted within each query group to maintain GQA structure.
        """
        max_heads_per_group = self.max // self._num_query_groups

        if self._slice_order is None:
            all_head_ranking = torch.arange(self.max).view(self._num_query_groups, -1)
        else:
            # Reshape to 2D if needed: [num_query_groups, max_heads_per_group]
            all_head_ranking = self._slice_order.view(self._num_query_groups, max_heads_per_group)

        # Select active heads per group (keep all query groups, trim heads within each group)
        selected_attn_heads = all_head_ranking[:, : self.num_heads_per_group].flatten()

        return selected_attn_heads


# NOTE: We provide a parent class since we do not register to DMRegistry.
class _DynamicTEQKVLayerNormColumnParallelLinear(DynamicModule, TELayerNormColumnParallelLinear):
    """TE's fused LayerNorm+ColumnParallelLinear for QKV projection with dynamic attributes."""

    def _setup(self, *, num_attention_heads: NumAttentionHeadsHp, hidden_size: TracedHp):
        self._register_hparam("input_size", hidden_size)
        self._register_hparam("num_attention_heads", num_attention_heads)
        self._register_dynamic_attribute(
            "out_features",
            lambda mod, val: (
                (num_attention_heads.active + 2 * mod.config.num_query_groups)
                * mod.config.kv_channels
            ),
        )
        # in_features must track input_size so TE's forward-time inp_shape[-1] == in_features
        # assertion holds when hidden_size is pruned.
        self._register_dynamic_attribute("in_features", lambda mod, val: mod.input_size)
        self._register_dynamic_attribute("weight", self._get_weight)
        # TE stores a zero-length tensor (not None) when bias=False; only register if non-empty
        if hasattr(self, "bias") and self.bias is not None and self.bias.numel() > 0:
            self._register_dynamic_attribute("bias", self._get_bias)
        self._register_dynamic_attribute("layer_norm_weight", self._get_ln_param)
        if hasattr(self, "layer_norm_bias") and self.layer_norm_bias is not None:
            self._register_dynamic_attribute("layer_norm_bias", self._get_ln_param)

    def _get_output_size_indices(self) -> torch.LongTensor:
        """Get the indices of the output size based on sorted + pruned attention heads.

        QKV layout: For each query group: [Q_head_0, ..., Q_head_n, K_head, V_head]

        Example: 32 attention heads (8 groups x 4 heads/group) → 48 QKV heads (8 groups x 6)

        Attention layout (8 groups x 4 heads/group):
            Group 0: [0, 1, 2, 3],  Group 1: [4, 5, 6, 7],  ...,  Group 7: [28, 29, 30, 31]

        QKV layout (8 groups x 6 heads/group):
            Group 0: [0, 1, 2, 3, 4, 5]    (Q0, Q1, Q2, Q3, K, V)
            Group 1: [6, 7, 8, 9, 10, 11]  (Q0, Q1, Q2, Q3, K, V)
            ...
            Group 7: [42, 43, 44, 45, 46, 47]

        If active_slice returns top-2 ranked Q heads per group (by importance):
            E.g., [3, 1, 7, 4, 9, 11, ...] (ranked by importance within each group)
            Reshaped per-group: [[3, 1], [7, 4], [9, 11], ...]
            Group IDs: [[0, 0], [1, 1], [2, 2], ...]
            Local positions: [[3, 1], [3, 0], [1, 3], ...]
            After mapping to QKV: [[3, 1], [9, 6], [13, 15], ...]
            With K,V added: [[3, 1, 4, 5], [9, 6, 10, 11], [13, 15, 16, 17], ...]
        """
        nheads_hp: NumAttentionHeadsHp = self.get_hparam("num_attention_heads")
        nquery_groups = self.config.num_query_groups
        max_nheads_per_group = nheads_hp.max // nquery_groups
        nheads_per_group = nheads_hp.num_heads_per_group
        qkv_heads_per_group = max_nheads_per_group + 2  # Q heads + K head + V head

        if nheads_hp._slice_order is None and nheads_hp.active == nheads_hp.max:
            return slice((max_nheads_per_group + 2) * nquery_groups * self.config.kv_channels)

        # Get sorted and pruned Q head indices: [nquery_groups * active_num_heads_per_group]
        q_head_indices = nheads_hp.active_slice
        assert isinstance(q_head_indices, torch.LongTensor)

        q_head_indices_per_group = q_head_indices.view(nquery_groups, nheads_per_group).cpu()

        # Map from attention layout to QKV layout
        # Determine which group each Q head belongs to
        group_ids = q_head_indices_per_group // max_nheads_per_group

        # Subtract old offset to get local position within attention group
        local_pos_in_attn = q_head_indices_per_group - group_ids * max_nheads_per_group

        # Add new offset to map to QKV layout (same local position, different group stride)
        q_head_indices = group_ids * qkv_heads_per_group + local_pos_in_attn

        # Add K,V head indices for each group (always at fixed positions within each group)
        # K head is at position max_nheads_per_group, V head at max_nheads_per_group + 1
        kv_head_indices = (
            torch.arange(nquery_groups)[:, None] * qkv_heads_per_group
            + torch.arange(max_nheads_per_group, qkv_heads_per_group)[None, :]
        )

        # Concatenate Q and K,V heads: [nquery_groups, active_num_heads_per_group + 2]
        selected_qkv_heads = torch.cat([q_head_indices, kv_head_indices], dim=1).flatten()

        # Expand to dimension indices
        selected_indices = expand_head_indices(selected_qkv_heads, self.config.kv_channels)

        return selected_indices.cpu()

    @staticmethod
    def _get_weight(
        mod: "_DynamicTEQKVLayerNormColumnParallelLinear", weight: torch.Tensor
    ) -> torch.Tensor:
        return get_sliced_tensor_by_slices(
            weight, [mod._get_output_size_indices(), mod.get_hparam("input_size").active_slice]
        )

    @staticmethod
    def _get_bias(
        mod: "_DynamicTEQKVLayerNormColumnParallelLinear", bias: torch.Tensor | None
    ) -> torch.Tensor | None:
        if bias is None:
            return bias
        return get_sliced_tensor_by_slices(bias, [mod._get_output_size_indices()])

    @staticmethod
    def _get_ln_param(
        mod: "_DynamicTEQKVLayerNormColumnParallelLinear", val: torch.Tensor | None
    ) -> torch.Tensor | None:
        return get_sliced_tensor(mod, val, "input_size")


# NOTE: We provide a parent class since we do not register to DMRegistry.
class _DynamicTEProjRowParallelLinear(DynamicModule, TERowParallelLinear):
    """TE's RowParallelLinear for output projection with dynamic attributes."""

    def _setup(self, *, num_attention_heads: NumAttentionHeadsHp, hidden_size: TracedHp):
        self._register_hparam("output_size", hidden_size)
        self._register_hparam("num_attention_heads", num_attention_heads)
        self._register_dynamic_attribute(
            "in_features", lambda mod, val: num_attention_heads.active * mod.config.kv_channels
        )
        self._register_dynamic_attribute("weight", self._get_weight)
        # TE stores a zero-length tensor (not None) when bias=False; only register if non-empty
        if hasattr(self, "bias") and self.bias is not None and self.bias.numel() > 0:
            self._register_dynamic_attribute("bias", self._get_bias)

    def _get_input_size_indices(self) -> torch.LongTensor:
        """Get the indices of the input size based on sorted + pruned heads and query groups."""
        nheads_hp = self.get_hparam("num_attention_heads")
        if nheads_hp._slice_order is None and nheads_hp.active == nheads_hp.max:
            return slice(nheads_hp.max * self.config.kv_channels)

        selected_attn_heads = nheads_hp.active_slice
        assert isinstance(selected_attn_heads, torch.LongTensor)
        selected_indices = expand_head_indices(selected_attn_heads, self.config.kv_channels)

        return selected_indices.cpu()

    @staticmethod
    def _get_weight(mod: "_DynamicTEProjRowParallelLinear", weight: torch.Tensor) -> torch.Tensor:
        return get_sliced_tensor_by_slices(
            weight, [mod.get_hparam("output_size").active_slice, mod._get_input_size_indices()]
        )

    @staticmethod
    def _get_bias(
        mod: "_DynamicTEProjRowParallelLinear", bias: torch.Tensor | None
    ) -> torch.Tensor | None:
        return get_sliced_tensor(mod, bias, "output_size")


class _DynamicAttention(DynamicModule):
    """Base for dynamic attention modules. Default policy prunes hidden_size only (not heads).

    Subclasses set the input projection(s) reading hidden_size (``_column_proj_name``, or override
    ``_input_proj_names``) and the row/output projection (``_row_proj_name``), and may override
    ``_prunes_attention_heads`` (+ ``_setup``/``export``) to also prune attention heads.
    ``_has_fused_input_layernorm`` is False when the input layernorm is a separate module (e.g. MLA)
    rather than fused into the input projection (used by the hidden_size importance estimator).
    """

    _column_proj_name = "linear_qkv"
    _row_proj_name = "linear_proj"
    _has_fused_input_layernorm = True

    def _input_proj_names(self) -> tuple[str, ...]:
        """Names of the input projections that read hidden_size (one for fused QKV)."""
        return (self._column_proj_name,)

    def _prunes_attention_heads(self) -> bool:
        return False

    def _setup(self, *, hidden_size: TracedHp):
        # hidden_size-only: tie input projection(s) input and row output to hidden_size, rest static.
        for name in self._input_proj_names():
            col = getattr(self, name)
            DMRegistry.convert(
                col, input_size=hidden_size, output_size=TracedHp([col.out_features])
            )
        row = getattr(self, self._row_proj_name)
        DMRegistry.convert(row, input_size=TracedHp([row.in_features]), output_size=hidden_size)

    def export(self) -> torch.nn.Module:
        for name in self._input_proj_names():
            getattr(self, name).export()
        getattr(self, self._row_proj_name).export()
        return super().export()


@DMRegistry.register({SelfAttention: "megatron.core.transformer.attention.SelfAttention"})
class _DynamicSelfAttention(_DynamicAttention):
    """A SelfAttention layer with dynamic hyperparams (prunes num_attention_heads and hidden_size).

    NOTE: Layernorms apply on hidden_size_per_attention_head hence no need to convert to dynamic.
    When a fused output gate is present (``config.attention_output_gate``, e.g. Qwen3.5), head
    pruning is not yet supported, so only hidden_size is pruned (base-class policy).
    """

    def _prunes_attention_heads(self) -> bool:
        return not getattr(self.config, "attention_output_gate", False)

    def _setup(self, *, hidden_size: TracedHp):
        """Setup the SelfAttention dynamic module with global hidden_size hparam."""
        if not self._prunes_attention_heads():
            super()._setup(hidden_size=hidden_size)
            return
        # Register hparams
        num_attention_heads = NumAttentionHeadsHp(
            self.num_attention_heads_per_partition, self.num_query_groups_per_partition
        )
        self._register_hparam("num_attention_heads", num_attention_heads)

        # Register dynamic attributes
        self._register_dynamic_attribute(
            "num_attention_heads_per_partition", lambda mod, val: self.num_attention_heads
        )

        # Convert the TEDotProductAttention to dynamic module
        assert isinstance(self.core_attention, TEDotProductAttention)
        # Use type(self.core_attention) (not TEDotProductAttention) so model-specific subclasses
        # (e.g. Gemma3's Gemma3TEDotProductAttention) keep their overridden behavior post-conversion.
        _DynamicTEDotProductAttention: DynamicModule = type(  # noqa: N806
            "_DynamicTEDotProductAttention",
            (DynamicModule, type(self.core_attention)),
            {"_setup": lambda self: None},
        )
        _DynamicTEDotProductAttention.convert(self.core_attention)
        self.core_attention._register_dynamic_attribute(
            "num_attention_heads", lambda mod, val: self.num_attention_heads_per_partition
        )

        # Convert the fused qkv and output projection linear layer to dynamic module
        _DynamicTEQKVLayerNormColumnParallelLinear.convert(
            self.linear_qkv,
            num_attention_heads=num_attention_heads,
            hidden_size=hidden_size,
        )
        self._convert_linear_proj(num_attention_heads=num_attention_heads, hidden_size=hidden_size)

    def _convert_linear_proj(
        self, *, num_attention_heads: NumAttentionHeadsHp, hidden_size: TracedHp
    ) -> None:
        """Convert linear_proj to a dynamic module.

        Overridable so model-specific output projections (e.g. Gemma3's post-LN
        ``TERowParallelLinearLayerNorm``) can register their extra dynamic state.
        """
        _DynamicTEProjRowParallelLinear.convert(
            self.linear_proj,
            num_attention_heads=num_attention_heads,
            hidden_size=hidden_size,
        )

    def export(self) -> torch.nn.Module:
        """Export the dynamic module to a torch.nn.Module."""
        if self._prunes_attention_heads():
            self.core_attention.export()  # core_attention is converted only when pruning heads
        return super().export()  # exports the column/row projections + base machinery


@DMRegistry.register({GatedDeltaNet: "megatron.core.ssm.gated_delta_net.GatedDeltaNet"})
class _DynamicGatedDeltaNet(_DynamicAttention):
    """A GatedDeltaNet (Qwen3.5 et al.) layer with dynamic hyperparams (prunes hidden_size only)."""

    _column_proj_name = "in_proj"
    _row_proj_name = "out_proj"


@DMRegistry.register(
    {MLASelfAttention: "megatron.core.transformer.multi_latent_attention.MLASelfAttention"}
)
class _DynamicMLASelfAttention(_DynamicAttention):
    """An MLA (DeepSeek et al.) layer with dynamic hyperparams (prunes hidden_size only).

    Q/KV latent ranks and head dims stay static (the separate input layernorm is pruned to
    hidden_size by _DynamicTransformerLayer, not here).
    """

    _has_fused_input_layernorm = False

    def _input_proj_names(self) -> tuple[str, ...]:
        # Q reads hidden via linear_q_down_proj (Q-LoRA) or linear_q_proj; KV via linear_kv_down_proj.
        q_proj = "linear_q_down_proj" if self.config.q_lora_rank else "linear_q_proj"
        return (q_proj, "linear_kv_down_proj")


# MoE DynamicModules ###############################################################################
# Add ABC to avoid TypeError: object layout differs (because parent if TopKRouter inherits from ABC)
@DMRegistry.register({TopKRouter: "megatron.core.transformer.moe.router.TopKRouter"})
class _DynamicTopKRouter(ABC, DynamicModule):
    """A TopKRouter with dynamic hyperparams."""

    def _setup(self, *, hidden_size: TracedHp, num_experts: TracedHp):
        """Setup the TopKRouter dynamic module with global hidden_size hparam."""
        # Register hparams for router weight dimensions
        # Router weight shape: [num_experts, hidden_size]
        self._register_hparam("num_experts", num_experts)
        self._register_hparam("hidden_size", hidden_size)

        # Register dynamic attributes
        self._register_dynamic_attribute("weight", self._get_router_weight)
        if self.config.add_bias_linear:
            self._register_dynamic_attribute("bias", self._get_slice_by_num_experts)
        if self.enable_expert_bias:
            self._register_dynamic_attribute(
                "local_tokens_per_expert", self._get_slice_by_num_experts
            )
            self._register_dynamic_attribute("expert_bias", self._get_slice_by_num_experts)

    @staticmethod
    def _get_router_weight(mod: "_DynamicTopKRouter", weight: torch.Tensor) -> torch.Tensor:
        return get_sliced_tensor(mod, weight, "num_experts", "hidden_size")

    @staticmethod
    def _get_slice_by_num_experts(mod: "_DynamicTopKRouter", val: torch.Tensor) -> torch.Tensor:
        return get_sliced_tensor(mod, val, "num_experts")


@DMRegistry.register({SequentialMLP: "megatron.core.transformer.moe.experts.SequentialMLP"})
class _DynamicSequentialMLP(DynamicModule):
    """A SequentialMLP with dynamic hyperparams."""

    def _setup(self, *, hidden_size: TracedHp):
        """Setup the SequentialMLP dynamic module with global hidden_size hparam."""
        # Register hparam for number of active experts (will be shared with _DynamicTopKRouter's hp)
        num_moe_experts = TracedHp(list(range(1, self.num_local_experts + 1)))
        self._register_hparam("num_local_experts", num_moe_experts)

        # Convert local_experts list and each individual expert MLP to dynamic modules
        DynamicModuleList.convert(self.local_experts)
        self.local_experts.depth = num_moe_experts  # Reuse same hparam for depth
        for expert in self.local_experts:
            DMRegistry.convert(expert, hidden_size=hidden_size, hp_name="moe_ffn_hidden_size")

    def modify(self, ffn_hidden_size_divisor: int = 1, **kwargs) -> None:
        """Modify each expert's moe_ffn_hidden_size hparam choices based on search space config."""
        for expert in self.local_experts:
            expert.modify(ffn_hidden_size_divisor=ffn_hidden_size_divisor)

    def export(self) -> torch.nn.Module:
        """Export the dynamic module to a standard SequentialMLP."""
        for expert in self.local_experts:
            expert.export()
        self.local_experts.export()
        return super().export()


@DMRegistry.register(
    {
        TEColumnParallelGroupedLinear: (
            "megatron.core.extensions.transformer_engine.TEColumnParallelGroupedLinear"
        ),
        TERowParallelGroupedLinear: (
            "megatron.core.extensions.transformer_engine.TERowParallelGroupedLinear"
        ),
    }
)
class _DynamicTEGroupedLinear(DynamicModule):
    """A TEGroupedLinear (column/row parallel) with dynamic hyperparams for grouped-GEMM MoE.

    TEGroupedMLP fuses all local experts into two grouped linears, each storing the per-expert
    weights as separate ``weight0..weight{num_gemms-1}`` params (shape ``[out, in]``, optional
    ``bias{i}``). ``moe_ffn_hidden_size`` / ``hidden_size`` slice each expert weight by
    ``output_size`` (rows) / ``input_size`` (cols) like a normal linear; ``num_local_experts``
    reorders/drops experts by remapping position ``j`` to the ``j``-th most important expert and
    exposing ``num_gemms = num_local_experts.active`` so TE only reads the kept experts.
    """

    def _setup(self, *, input_size: TracedHp, output_size: TracedHp, num_local_experts: TracedHp):
        assert not self.single_grouped_weight, (
            "moe_single_grouped_weight=True is not supported for grouped-GEMM pruning yet."
        )
        # input_size/output_size/num_local_experts are all shared with the sibling grouped linear
        # (and num_local_experts additionally with the router) via _DynamicTEGroupedMLP.
        self._register_hparam("input_size", input_size)
        self._register_hparam("output_size", output_size)
        self._register_hparam("num_local_experts", num_local_experts)

        self._register_dynamic_attribute("num_gemms", lambda mod, val: num_local_experts.active)
        self._register_dynamic_attribute("in_features", lambda mod, val: input_size.active)
        self._register_dynamic_attribute("out_features", lambda mod, val: output_size.active)
        for j in range(self.num_gemms):
            self._register_dynamic_attribute(f"weight{j}", partial(self._get_expert_param, pos=j))
            if self.use_bias:
                self._register_dynamic_attribute(f"bias{j}", partial(self._get_expert_param, pos=j))

    @staticmethod
    def _get_expert_param(mod: "_DynamicTEGroupedLinear", val: torch.Tensor, *, pos: int):
        """Dynamic getter for weight{pos}/bias{pos}: map position -> ranked expert, then slice."""
        hp = mod.get_hparam("num_local_experts")
        max_experts = hp.max
        assert isinstance(max_experts, int)
        order = hp._slice_order.tolist() if hp._slice_order is not None else range(max_experts)
        e = order[pos]
        is_weight = val.dim() == 2
        raw = mod._parameters[f"{'weight' if is_weight else 'bias'}{e}"]
        slices = [mod.get_hparam("output_size").active_slice]
        if is_weight:
            slices.append(mod.get_hparam("input_size").active_slice)
        return get_sliced_tensor_by_slices(raw, slices)

    def export(self) -> torch.nn.Module:
        """Export to a standard TEGroupedLinear with the kept experts sliced + reordered in place."""
        # Read all sliced/reordered params (via the dynamic getters) before mutating any, then drop
        # the per-expert weight/bias attrs so the base export only folds num_gemms/in/out_features.
        active = self.get_hparam("num_local_experts").active
        assert isinstance(active, int)
        weights = [getattr(self, f"weight{j}").detach().clone() for j in range(active)]
        biases = [
            getattr(self, f"bias{j}").detach().clone() for j in range(active) if self.use_bias
        ]
        for name in [n for n in list(self._parameters) if n.startswith(("weight", "bias"))]:
            delattr(self, name)

        super().export()  # num_gemms -> active, in/out_features -> sliced sizes, class un-patched

        for j, weight in enumerate(weights):
            self.register_parameter(f"weight{j}", torch.nn.Parameter(weight))
        for j, bias in enumerate(biases):
            self.register_parameter(f"bias{j}", torch.nn.Parameter(bias))
        return self


@DMRegistry.register({TEGroupedMLP: "megatron.core.transformer.moe.experts.TEGroupedMLP"})
class _DynamicTEGroupedMLP(DynamicModule):
    """A TEGroupedMLP (grouped-GEMM MoE experts) with dynamic hyperparams.

    Mirrors ``_DynamicSequentialMLP`` but the experts are two fused ``TEGroupedLinear`` layers rather
    than an ``nn.ModuleList`` of per-expert MLPs. Since Minitron prunes homogeneously, all experts
    share a single ``moe_ffn_hidden_size`` hparam (unlike the SequentialMLP path which registers one per expert).
    """

    def _setup(self, *, hidden_size: TracedHp):
        """Setup the TEGroupedMLP dynamic module with global hidden_size hparam."""
        num_local_experts = TracedHp(list(range(1, self.num_local_experts + 1)))
        self._register_hparam("num_local_experts", num_local_experts)

        moe_ffn_hidden_size = TracedHp(list(range(1, self.config.moe_ffn_hidden_size + 1)))
        self._register_hparam("moe_ffn_hidden_size", moe_ffn_hidden_size)

        linear_fc1_output_size = (
            build_concat_hp([moe_ffn_hidden_size] * 2)
            if self.config.gated_linear_unit
            else moe_ffn_hidden_size
        )
        DMRegistry.convert(  # _DynamicTEGroupedLinear
            self.linear_fc1,
            input_size=hidden_size,
            output_size=linear_fc1_output_size,
            num_local_experts=num_local_experts,
        )
        DMRegistry.convert(  # _DynamicTEGroupedLinear
            self.linear_fc2,
            input_size=moe_ffn_hidden_size,
            output_size=hidden_size,
            num_local_experts=num_local_experts,
        )

    def modify(self, ffn_hidden_size_divisor: int = 1, **kwargs) -> None:
        """Modify the shared moe_ffn_hidden_size hparam choices based on search space config."""
        hp = self.get_hparam("moe_ffn_hidden_size")
        choices = {int(make_divisible(c, ffn_hidden_size_divisor)) for c in hp.choices}  # type: ignore[arg-type]
        hp.choices = list(set(hp.choices) & choices | {hp.original})

    def export(self) -> torch.nn.Module:
        """Export the dynamic module to a standard TEGroupedMLP."""
        self.linear_fc1.export()
        self.linear_fc2.export()
        return super().export()


@DMRegistry.register({MoELayer: "megatron.core.transformer.moe.moe_layer.MoELayer"})
class _DynamicMoELayer(DynamicModule):
    """A MoELayer with dynamic hyperparams."""

    def _setup(self, *, hidden_size: TracedHp):
        """Setup the MoELayer dynamic module with global hidden_size hparam."""
        # Routed experts run on hidden_size, unless MoE latent projections (e.g. Nemotron-3 latent
        # MoE) compress to a static latent dim; then fc1/fc2_latent_proj carry hidden_size and the
        # experts run in the latent dim. The router and shared experts always run on hidden_size.
        expert_io_size = hidden_size
        if getattr(self.config, "moe_latent_size", None):
            # TODO: also prune moe_latent_size. Make latent_size a configurable TracedHp shared
            # across fc1/fc2_latent_proj and every expert's fc1.input / fc2.output, register an
            # activation-based importance estimator on the latent projection output (like ffn), and
            # add a moe_latent_size_divisor to get_mcore_minitron_config. Kept static for now.
            latent_size = TracedHp([self.config.moe_latent_size])
            DMRegistry.convert(
                self.fc1_latent_proj, input_size=hidden_size, output_size=latent_size
            )
            DMRegistry.convert(
                self.fc2_latent_proj, input_size=latent_size, output_size=hidden_size
            )
            expert_io_size = latent_size

        # Convert to dynamic modules
        # Reuse _DynamicSequentialMLP's num_moe_experts hparam for _DynamicTopKRouter's hparam so
        #   importance estimator and depth hparam is retained.
        DMRegistry.convert(self.experts, hidden_size=expert_io_size)
        num_moe_experts_hp = self.experts.get_hparam("num_local_experts")
        DMRegistry.convert(self.router, hidden_size=hidden_size, num_experts=num_moe_experts_hp)

        # NOTE: Use num_moe_experts hparam name in top-level module to match TransformerConfig's name
        self._register_hparam("num_moe_experts", num_moe_experts_hp)
        self._register_dynamic_attribute(
            "num_local_experts",
            lambda mod, val: num_moe_experts_hp.active,  # EP = 1
        )
        if self.use_shared_expert:
            DMRegistry.convert(
                self.shared_experts,
                hidden_size=hidden_size,
                hp_name="moe_shared_expert_intermediate_size",
            )

    def forward(self, *args, **kwargs):
        """Forward pass for the MoE layer."""
        # Dont allow forward if model is sorted / trimmed unless the token dispatcher has been
        # reinitialized (via _export_reinit_token_dispatcher in _prune or export).
        if (
            isinstance(self, DynamicModule)
            and not getattr(self, "_token_dispatcher_reinitialized", False)
            and (
                self.get_hparam("num_moe_experts")._slice_order is not None
                or self.get_hparam("num_moe_experts").active
                != self.get_hparam("num_moe_experts").max
            )
        ):
            raise RuntimeError("Only run forward after exporting the pruned model")
        return super().forward(*args, **kwargs)

    def modify(
        self, *, num_moe_experts_divisor: int = 1, ffn_hidden_size_divisor: int = 1, **kwargs
    ):
        """Modify MoE hparam choices based on search space config."""
        # Modify num_moe_experts hparam choices (applies to both router and experts)
        expert_hp = self.get_hparam("num_moe_experts")
        choices = {int(make_divisible(c, num_moe_experts_divisor)) for c in expert_hp.choices}  # type: ignore[arg-type]
        expert_hp.choices = list(set(expert_hp.choices) & choices | {expert_hp.original})

        # Modify expert FFN hparam choices
        self.experts.modify(ffn_hidden_size_divisor=ffn_hidden_size_divisor)
        if self.use_shared_expert:
            self.shared_experts.modify(ffn_hidden_size_divisor)

    def _export_reinit_token_dispatcher(self) -> None:
        """Reinitialize the token dispatcher after pruning."""
        model_comm_pgs = moe_utils.get_default_pg_collection()
        # NOTE: Update config.num_moe_experts for correct router initialization.
        self.config.num_moe_experts = self.num_moe_experts
        self.token_dispatcher = type(self.token_dispatcher)(
            self.num_local_experts, list(range(self.num_local_experts)), self.config, model_comm_pgs
        )

        if self.use_shared_expert and self.shared_expert_overlap:
            self.token_dispatcher.set_shared_experts(self.shared_experts)

        # Allow forward after token dispatcher reinitialization
        self._token_dispatcher_reinitialized = True

    def export(self) -> torch.nn.Module:
        """Export the dynamic module to a standard MoELayer."""
        self.router.export()
        self.experts.export()
        if getattr(self.config, "moe_latent_size", None):
            self.fc1_latent_proj.export()
            self.fc2_latent_proj.export()
        if self.use_shared_expert:
            self.shared_experts.export()
        self._export_reinit_token_dispatcher()
        return super().export()


# TransformerLayer DynamicModule ###################################################################
@DMRegistry.register(
    {TransformerLayer: "megatron.core.transformer.transformer_layer.TransformerLayer"}
)
class _DynamicTransformerLayer(DynamicModule):
    """A TransformerLayer layer with dynamic hyperparams."""

    def _setup(self, *, hidden_size: TracedHp):
        """Setup the TransformerLayer dynamic module with global hidden_size hparam."""
        # Convert the self-attention and mlp/moe layers to dynamic modules
        # NOTE: Mamba stack layers have either Attention or MLP, not both unlike GPT models
        if isinstance(self.self_attention, _ATTENTION_TYPES):
            DMRegistry.convert(self.self_attention, hidden_size=hidden_size)
            # MLA has a separate input layernorm on hidden_size (not fused into the input projection).
            if not isinstance(self.input_layernorm, IdentityOp):
                DMRegistry.convert(self.input_layernorm, num_features=hidden_size)

        if isinstance(self.mlp, (MLP, MoELayer)):
            # pre_mlp_layernorm is IdentityOp for dense MLP (fused into linear_fc1),
            # but RMSNorm for MoETransformerLayer (separate from MoE experts)
            if not isinstance(self.pre_mlp_layernorm, IdentityOp):
                DMRegistry.convert(self.pre_mlp_layernorm, num_features=hidden_size)
            if isinstance(self.mlp, MoELayer):
                setup_kwargs = {}
            else:
                setup_kwargs = {"hp_name": "ffn_hidden_size"}
            DMRegistry.convert(self.mlp, hidden_size=hidden_size, **setup_kwargs)

    def modify(
        self,
        *,
        ffn_hidden_size_divisor: int = 1,
        num_moe_experts_divisor: int = 1,
        **kwargs,  # Unused hparams
    ) -> None:
        """Modify TransformerLayer hparam choices based on search space config."""
        # Modify MLP hparam (regular or MoE)
        if isinstance(self.mlp, (MLP, MoELayer)):
            self.mlp.modify(
                ffn_hidden_size_divisor=ffn_hidden_size_divisor,
                num_moe_experts_divisor=num_moe_experts_divisor,
            )

    def export(self):
        """Export the dynamic module to a torch.nn.Module."""
        # self_attention / input_layernorm are DynamicModules once converted in _setup.
        if isinstance(self.self_attention, DynamicModule):
            self.self_attention.export()
            if isinstance(self.input_layernorm, DynamicModule):  # separate input LN (MLA only)
                self.input_layernorm.export()
        if isinstance(self.mlp, (MLP, MoELayer)):
            if not isinstance(self.pre_mlp_layernorm, IdentityOp):
                self.pre_mlp_layernorm.export()
            self.mlp.export()
        return super().export()


# Mamba DynamicModules #############################################################################
class MambaNumHeadsHp(TracedHp):
    """An hparam for Mamba's num_heads.

    Need special handling for active_slice property to trim heads within each group.
    """

    def __init__(self, nheads: int, ngroups: int = 1) -> None:
        """Initialize choices as multiples of ngroups."""
        choices = [h * ngroups for h in range(1, nheads // ngroups + 1)]
        super().__init__(choices)
        self._ngroups = ngroups

    @property
    def active_slice(self) -> TracedHp.ActiveSlice:
        """Return the currently active sorted indices by trimming heads within each group."""
        if self._slice_order is None:
            if self.active == self.max:
                return slice(self.max)
            slice_order = torch.arange(self.max)
        else:
            slice_order = self._slice_order
        target_nheads_per_group = self.active // self._ngroups
        return slice_order.view(self._ngroups, -1)[:, :target_nheads_per_group].flatten()


class MambaDInnerHp(TracedHp):
    """An hparam for Mamba's d_inner.

    Mamba's d_inner is a multiplication of mamba_num_heads and mamba_head_dim hparams.
    """

    def __init__(self, mamba_num_heads: MambaNumHeadsHp, mamba_head_dim: TracedHp) -> None:
        """Initialize the Mamba d_inner hparam."""
        self._mamba_num_heads = mamba_num_heads
        self._mamba_head_dim = mamba_head_dim
        choices = self._get_choices()
        original = mamba_num_heads.original * mamba_head_dim.original
        super().__init__(choices, original)
        self._is_configurable = False
        self._importance_estimators = None

    @property  # type: ignore[misc]
    def active(self) -> int:
        """Return the active value of the hparam."""
        assert isinstance(self._mamba_num_heads.active, int)
        assert isinstance(self._mamba_head_dim.active, int)
        return self._mamba_num_heads.active * self._mamba_head_dim.active

    @property
    def active_slice(self) -> TracedHp.ActiveSlice:
        """Return the currently active sorted indices or slice corresponding to the active value."""
        num_heads_active_slice = self._mamba_num_heads.active_slice
        head_dim_active_slice = self._mamba_head_dim.active_slice
        if isinstance(num_heads_active_slice, slice):
            num_heads_active_slice = torch.LongTensor(range(num_heads_active_slice.stop))
        if isinstance(head_dim_active_slice, slice):
            head_dim_active_slice = torch.LongTensor(range(head_dim_active_slice.stop))

        indices = torch.arange(self.max).view(self._mamba_num_heads.max, self._mamba_head_dim.max)
        active_slice = indices[num_heads_active_slice, :][:, head_dim_active_slice].flatten()

        # check if active_slice corresponds to the vanilla slice
        if torch.equal(active_slice, torch.arange(self.max)):
            return slice(self.max)

        return active_slice

    def _get_choices(self) -> Sequence[HPType]:
        return sorted(
            {
                num_heads * head_dim
                for num_heads in self._mamba_num_heads.choices
                for head_dim in self._mamba_head_dim.choices
            }
        )

    def reset_choices(self) -> None:
        """Reset the choices of the Mamba d_inner hparam using updated choices of mamba_num_heads and mamba_head_dim."""
        self._choices = self._get_choices()

    @property  # type: ignore[misc]
    def choices(self) -> Sequence[HPType]:
        """Return available choices."""
        return self._get_choices()

    def _resolve_dependencies(
        self, sym: Symbol, get_hp: Callable[[Symbol], TracedHp]
    ) -> dict[Symbol, TracedHp]:
        raise NotImplementedError("MambaDInnerHp does not support `_resolve_dependencies`!")


torch.serialization.add_safe_globals([NumAttentionHeadsHp, MambaNumHeadsHp, MambaDInnerHp])


class _DynamicExtendedRMSNorm(DynamicModule):
    """An ExtendedRMSNorm (GroupNorm) layer with dynamic hyperparams.

    Very similar to _DynamicGroupNorm but with group_size dynamic attribute instead of num_groups.
    Will be registered to DMRegistry if Mamba is available.
    """

    def _setup(self):
        # register hidden_size as hyperparameter
        orig_hidden_size = self.weight.shape[0]
        num_groups = orig_hidden_size // self.group_size
        choices = [
            c
            for c in range(num_groups, orig_hidden_size + 1)
            if c % num_groups == 0 and c % self.group_size == 0
        ]
        self._register_hparam("hidden_size", TracedHp(choices, original=orig_hidden_size))

        # register num_groups as a dynamic attribute so group size is same
        self._register_temp_attribute("_num_groups", num_groups)
        self._register_dynamic_attribute("group_size", self._get_group_size)

        # register dynamic attributes
        dyn_attrs = ["weight", "bias"]
        for attr in dyn_attrs:
            self._register_dynamic_attribute(attr, self._cut_to_active_hidden_size)

    @staticmethod
    def _get_group_size(mod: "_DynamicExtendedRMSNorm", value: int) -> int:
        return mod.hidden_size // mod._num_groups

    @staticmethod
    def _cut_to_active_hidden_size(mod: "_DynamicExtendedRMSNorm", value: torch.Tensor | None):
        return get_sliced_tensor(mod, value, "hidden_size")


class _MambaContextParallelProxy:
    """A proxy for the MambaContextParallel class.

    This is used to return dynamic values for specific attributes of the MambaContextParallel class.
    """

    def __init__(self, mixer, cp):
        """Initialize the proxy."""
        object.__setattr__(self, "_mixer", mixer)
        object.__setattr__(self, "_cp", cp)

    def __getattribute__(self, name):
        """Return the dynamic value for the given attribute."""
        mixer = object.__getattribute__(self, "_mixer")
        if name in ("d_inner_local_tp", "d_inner_local_tpcp"):
            return mixer.d_inner
        if name in ("nheads_local_tp", "nheads_local_tpcp"):
            return mixer.nheads
        if name == "conv1d_weight_cp1":
            return mixer.conv1d_weight
        if name == "conv1d_bias_cp1":
            return mixer.conv1d_bias
        if name == "dt_bias_cp1":
            return mixer.dt_bias
        if name == "A_log_cp1":
            return mixer.A_log
        if name == "D_cp1":
            return mixer.D
        # Delegate to the underlying cp object for everything else, but
        # rebind bound methods so that `self` inside them is this proxy.
        cp = object.__getattribute__(self, "_cp")
        attr = getattr(cp, name)
        # Avoid meddling with dunder/special attributes
        if isinstance(name, str) and name.startswith("__"):
            return attr
        # Rebind methods originally bound to the underlying cp instance
        if (
            callable(attr)
            and hasattr(attr, "__self__")
            and getattr(attr, "__self__", None) is cp
            and hasattr(attr, "__func__")
        ):
            return types.MethodType(attr.__func__, self)
        return attr

    def __setattr__(self, name, value):
        if name in ("_mixer", "_cp"):
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_cp"), name, value)


class _DynamicMambaMixer(DynamicModule):
    """A MambaMixer layer with dynamic hyperparams.

    Will be registered to DMRegistry if Mamba is available.
    """

    def _setup(self, *, hidden_size: TracedHp):
        """Setup the MambaMixer dynamic module with global hidden_size hparam."""
        assert self.d_inner == self.nheads * self.headdim, "d_inner must be nheads * headdim"

        # Register hyperparameters for Mamba heads and head dimensions
        mamba_num_heads = MambaNumHeadsHp(self.nheads, self.ngroups)
        # MCore 0.21's cuDNN scan kernel runs only the head dim it was built with.
        if getattr(self.config, "mamba_kernel_backend", "triton") == "cudnn":
            mamba_head_dim = TracedHp([self.headdim])
        else:
            mamba_head_dim = TracedHp(list(range(1, self.headdim + 1)))
        d_inner = MambaDInnerHp(mamba_num_heads, mamba_head_dim)
        bc = TracedHp([2 * self.ngroups * self.d_state])  # not configurable

        self._register_hparam("d_model", hidden_size)
        self._register_hparam("d_inner", d_inner)
        self._register_hparam("mamba_num_heads", mamba_num_heads)
        self._register_hparam("mamba_head_dim", mamba_head_dim)
        self._register_hparam("bc", bc)
        self._register_dynamic_attribute("d_inner_local_tp", lambda mod, val: self.d_inner)

        # Register dynamic attributes
        self._register_dynamic_attribute("nheads", lambda mod, val: self.mamba_num_heads)
        self._register_dynamic_attribute("nheads_local_tp", lambda mod, val: self.nheads)
        self._register_dynamic_attribute("headdim", lambda mod, val: self.mamba_head_dim)

        # Convert to dynamic modules
        in_proj_output_size = build_concat_hp(
            [d_inner, d_inner, bc, mamba_num_heads]
        )  # z, x, B, C, dt
        DMRegistry.convert(self.in_proj, input_size=hidden_size, output_size=in_proj_output_size)

        conv_dim = build_concat_hp([d_inner, bc])  # z, B, C

        def _slice_conv(mod, val, _hp=conv_dim):
            return get_sliced_tensor_by_slices(val, [_hp.active_slice])

        self._register_dynamic_attribute("conv1d_weight", _slice_conv)  # [conv_dim, 1, d_conv]
        self._register_dynamic_attribute("conv1d_bias", _slice_conv)  # [conv_dim]

        if self.rmsnorm:
            DMRegistry.convert(self.norm)
            self.norm.hidden_size = d_inner

        DMRegistry.convert(self.out_proj, input_size=d_inner, output_size=hidden_size)

        # Register dynamic attributes for Mamba-specific parameters
        self._register_dynamic_attribute("dt_bias", self._get_dt_bias_A_log_D)
        self._register_dynamic_attribute("A_log", self._get_dt_bias_A_log_D)
        self._register_dynamic_attribute("D", self._get_dt_bias_A_log_D)
        assert not self.D_has_hdim, "D_has_hdim is not supported yet"

        self.cp = _MambaContextParallelProxy(self, self.cp)

        # Newer MCore runs the training conv + scan in a submodule that keeps its own ``headdim``.
        if hasattr(self, "split_conv1d_scan"):
            DMRegistry.convert(self.split_conv1d_scan, mamba_head_dim=mamba_head_dim)

    @staticmethod
    def _get_dt_bias_A_log_D(mod: "_DynamicMambaMixer", data: torch.Tensor) -> torch.Tensor:  # noqa: N802
        """Return the sliced data based on mamba_num_heads's active_slice."""
        return get_sliced_tensor(mod, data, "mamba_num_heads")

    def refresh_cache(self) -> None:
        """Resize MCore's decode caches to the active heads before MCore refills them."""
        _resize_mamba_decode_cache(self)
        super().refresh_cache()

    def _get_decode_A_neg_exp(self) -> torch.Tensor:  # noqa: N802
        """Newer MCore's decode ``-exp(A_log)``, from the active heads on every call.

        MCore caches it once per ``eval()``, but ModelOpt can change the active heads (their number
        or order) at any time, e.g. while a search samples subnets in eval mode.
        """
        a_neg_exp = -torch.exp(self.A_log.float())
        return a_neg_exp.view(-1, 1, 1).expand(-1, self.headdim, self.d_state)

    def _use_inference_param_caches(self) -> bool:
        """Never read MCore 0.21's other inference caches (e.g. FP32 conv weights) either."""
        return False

    def export(self) -> torch.nn.Module:
        """Export the dynamic module to a torch.nn.Module."""
        self.in_proj.export()
        self.out_proj.export()
        if self.rmsnorm:
            self.norm.export()
        if hasattr(self, "split_conv1d_scan"):
            self.split_conv1d_scan.export()
        mod = super().export()
        _resize_mamba_decode_cache(mod)
        return mod


def _resize_mamba_decode_cache(mixer: torch.nn.Module) -> None:
    """Resize newer MCore's decode caches when ModelOpt changes the active head count.

    ModelOpt slices ``A_log`` and the conv parameters, but MCore's caches keep their original shape.
    Allocate matching storage, and mark it stale, also at the same shape (the heads may be
    reordered), so MCore's ``refresh_cache()`` recomputes them from the active heads before using
    them. A dynamic mixer's decode doesn't read the caches (see ``_DynamicMambaMixer``); an exported
    one does.
    """
    cache = getattr(mixer, "_A_neg_exp_cache", None)
    if cache is not None:
        if cache.shape != mixer.A_log.shape:
            mixer._A_neg_exp_cache = torch.empty_like(mixer.A_log, dtype=torch.float32)
        mixer._A_neg_exp_cache_stale = True

    # MCore 0.21+ keeps all FP32 inference caches in one ``MambaInferenceParamCache``.
    cache = getattr(mixer, "_inference_cache", None)
    if cache is None:
        return
    sources = {
        "A_neg_exp": mixer.A_log,
        "conv_weight": mixer.conv1d_weight[:, 0],  # [conv_dim, 1, d_conv] -> [conv_dim, d_conv]
        "conv_bias": mixer.conv1d_bias,
        "dt_bias": mixer.dt_bias,
    }
    for name, src in sources.items():
        buf = getattr(cache, name, None)
        if buf is not None and buf.shape != src.shape:
            setattr(cache, name, torch.empty(src.shape, dtype=torch.float32, device=src.device))
    cache.stale = True


class _DynamicMambaSplitConv1dScan(DynamicModule):
    """MCore's fused conv1d + SSD scan of a Mamba mixer, with the mixer's dynamic head dim.

    Will be registered to DMRegistry if Mamba is available.
    """

    def _setup(self, *, mamba_head_dim: TracedHp):
        """Follow the mixer's ``mamba_head_dim``, without a hparam (subnet-config key) of its own."""
        self._register_dynamic_attribute("headdim", lambda mod, val: mamba_head_dim.active)


class _DynamicMambaLayer(DynamicModule):
    """A MambaLayer layer with dynamic hyperparams.

    Will be registered to DMRegistry if Mamba is available.
    """

    def _setup(self, *, hidden_size: TracedHp):
        """Setup the MambaLayer dynamic module with global hidden_size hparam."""
        # Convert to dynamic module
        DMRegistry.convert(self.mixer, hidden_size=hidden_size)

    def modify(
        self,
        *,
        mamba_head_dim_divisor: int = 1,
        **kwargs,  # Unused hparams
    ) -> None:
        """Modify Mamba hyperparameters."""
        # Modify MambaMixer hparams
        hp = self.mixer.get_hparam("mamba_head_dim")
        choices = {int(make_divisible(c, mamba_head_dim_divisor)) for c in hp.choices}
        hp.choices = list(set(hp.choices) & choices | {hp.original})

    def export(self):
        """Export the dynamic module to a torch.nn.Module."""
        self.mixer.export()
        return super().export()


if HAS_MAMBA:
    DMRegistry.register({ExtendedRMSNorm: "megatron.core.ssm.mamba_mixer.ExtendedRMSNorm"})(
        _DynamicExtendedRMSNorm
    )

    DMRegistry.register({MambaMixer: "megatron.core.ssm.mamba_mixer.MambaMixer"})(
        _DynamicMambaMixer
    )

    DMRegistry.register({MambaLayer: "megatron.core.ssm.mamba_layer.MambaLayer"})(
        _DynamicMambaLayer
    )

    try:  # MCore 0.21+
        from megatron.core.ssm.mamba_mixer import (
            CudnnMambaSplitConv1dScan,
            TritonMambaSplitConv1dScan,
        )

        DMRegistry.register(
            {
                CudnnMambaSplitConv1dScan: "megatron.core.ssm.mamba_mixer.CudnnMambaSplitConv1dScan",
                TritonMambaSplitConv1dScan: (
                    "megatron.core.ssm.mamba_mixer.TritonMambaSplitConv1dScan"
                ),
            }
        )(_DynamicMambaSplitConv1dScan)
    except ImportError:
        pass


# GPTModel / HybridModel DynamicModule ##############################################################
@DMRegistry.register(SUPPORTED_MODELS)
class _DynamicMCoreLanguageModel(DynamicModule):
    """A GPTModel / HybridModel with dynamic hyperparams."""

    def _setup(self):
        assert self.config.tensor_model_parallel_size == 1, "Only TP=1 is supported."
        assert self.config.virtual_pipeline_model_parallel_size is None, (
            "Virtual pipeline parallel is not supported."
        )
        assert not self.config.sequence_parallel, "Sequence parallel is not supported."
        assert self.config.context_parallel_size == 1, "Context parallel is not supported."
        assert self.config.expert_model_parallel_size == 1, "Expert parallel is not supported."
        assert self.pre_process == is_pipeline_first_stage()
        assert self.post_process == is_pipeline_last_stage()

        # Register num_layers hparam for depth pruning
        self._register_hparam("num_layers", TracedHp(list(range(1, self.config.num_layers + 1))))

        # Convert layers to dynamic modules and set the shared hidden_size hparam for all layers
        if is_pipeline_first_stage():
            DMRegistry.convert(self.embedding)
            hidden_size = self.embedding.word_embeddings.get_hparam("embedding_dim")
        else:
            hidden_size = None
        hidden_size = dist.broadcast(hidden_size, src=0)
        self._register_hparam("hidden_size", hidden_size)

        for i in range(len(self.decoder.layers)):
            DMRegistry.convert(self.decoder.layers[i], hidden_size=hidden_size)

        if is_pipeline_last_stage():
            # NOTE: GPTModel has final_layernorm, HybridModel has final_norm
            DMRegistry.convert(
                getattr(
                    self.decoder,
                    "final_layernorm" if hasattr(self.decoder, "final_layernorm") else "final_norm",
                ),
                num_features=hidden_size,
            )
            DMRegistry.convert(self.output_layer, input_size=hidden_size)
            self.output_layer.get_hparam("output_size").choices = [self.output_layer.output_size]

    def modify(
        self,
        *,
        hidden_size_divisor: int = 1,
        ffn_hidden_size_divisor: int = 1,
        mamba_head_dim_divisor: int = 1,
        num_moe_experts_divisor: int = 1,
        num_layers_divisor: int = 1,
    ):
        """Modify the dynamic choices of the module according to provided keyword arguments.

        Args:
            hidden_size_divisor: The divisor of the hidden_size.
            ffn_hidden_size_divisor: The divisor of the mlp ffn_hidden_size.
            mamba_head_dim_divisor: The divisor of the mamba head_dim.
            num_moe_experts_divisor: The divisor of the number of MoE experts.
            num_layers_divisor: The divisor of the number of layers.
        """
        for hp_name, divisor in [
            ("hidden_size", hidden_size_divisor),
            ("num_layers", num_layers_divisor),
        ]:
            hp = self.get_hparam(hp_name)
            choices = {int(make_divisible(c, divisor)) for c in hp.choices}  # type: ignore[arg-type]
            hp.choices = list(set(hp.choices) & choices | {hp.original})

        for layer in self.decoder.layers:
            layer.modify(
                ffn_hidden_size_divisor=ffn_hidden_size_divisor,
                mamba_head_dim_divisor=mamba_head_dim_divisor,
                num_moe_experts_divisor=num_moe_experts_divisor,
            )

    def export(self) -> torch.nn.Module:
        """Export the dynamic module to a torch.nn.Module."""
        # Drop layers if depth pruning is enabled - handled by mcore_minitron.py
        if is_pipeline_first_stage():
            self.embedding.export()
        for layer in self.decoder.layers:
            layer.export()
        if is_pipeline_last_stage():
            getattr(
                self.decoder,
                "final_layernorm" if hasattr(self.decoder, "final_layernorm") else "final_norm",
            ).export()
            self.output_layer.export()
        return super().export()
