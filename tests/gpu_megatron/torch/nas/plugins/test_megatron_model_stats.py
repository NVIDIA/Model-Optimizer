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

"""Tests for modelopt.torch.nas.plugins.megatron_model_stats.

Two test groups:
  - TestMcoreParamCountFormulas: pure arithmetic / no GPU needed.
  - Live model tests (_test_formula_matches_*): build a real MCore model on GPU,
    compare the analytical formula result against mcore_param_count_live().
"""

from types import SimpleNamespace

import pytest
from _test_utils.torch.megatron.models import HAS_MAMBA, get_mcore_gpt_model, get_mcore_hybrid_model

from modelopt.torch.nas.plugins.megatron_model_stats import (
    mcore_memory_footprint_mb,
    mcore_param_count,
    mcore_param_count_live,
)

# ---------------------------------------------------------------------------
# Small reference dimensions - easy to verify by hand
# ---------------------------------------------------------------------------

_H = 4  # hidden_size
_NH = 2  # num_attention_heads
_NKV = 1  # num_query_groups
_KV = 2  # kv_channels (== _H // _NH)
_FFN = 8  # ffn_hidden_size
_NE = 2  # num_moe_experts
_TOPK = 1  # moe_router_topk
_MOE_FFN = 8  # moe_ffn_hidden_size
_MNH = 2  # mamba_num_heads
_MDH = 2  # mamba_head_dim
_MNG = 2  # mamba_num_groups
_MDS = 2  # mamba_state_dim
_V = 10  # vocab_size

_BASE_CFG = SimpleNamespace(
    hidden_size=_H,
    num_layers=1,
    num_attention_heads=_NH,
    num_query_groups=_NKV,
    kv_channels=_KV,
    ffn_hidden_size=_FFN,
    num_moe_experts=_NE,
    moe_router_topk=_TOPK,
    moe_ffn_hidden_size=_MOE_FFN,
    moe_shared_expert_intermediate_size=None,
    moe_shared_expert_gate=False,
    mamba_num_heads=_MNH,
    mamba_head_dim=_MDH,
    mamba_num_groups=_MNG,
    mamba_state_dim=_MDS,
    gated_linear_unit=False,
    add_bias_linear=False,
    normalization="RMSNorm",
    qk_layernorm=False,
    attention_output_gate=False,
    moe_layer_freq=1,
)

# Pre-computed expected component sizes (all verified by hand):

_LN = _H  # single RMSNorm weight

# Embedding + final RMSNorm + output layer (untied)
_BASE_UNTIED = _V * _H + _LN + _H * _V  # 40 + 4 + 40 = 84

# Attention sublayer (*):
#   linear_qkv weight:  H * (NH + 2*NKV) * KV  +  input_layernorm: H
#   linear_proj weight: NH * KV * H
_QKV = _H * (_NH + 2 * _NKV) * _KV  # 4 * 4 * 2 = 32
_PROJ = _NH * _KV * _H  # 2 * 2 * 4 = 16
_ATTN = _QKV + _LN + _PROJ  # 32 + 4 + 16 = 52

# Dense MLP sublayer (-):
#   linear_fc1: H * FFN  +  pre_mlp_layernorm: H
#   linear_fc2: FFN * H
_DENSE_MLP = _H * _FFN + _LN + _FFN * _H  # 32 + 4 + 32 = 68

# MoE sublayer (E):
#   always-active: pre_mlp_layernorm + router weight (NE * H)  [not per-expert]
#   per routed expert: fc1 (H * MOE_FFN) + fc2 (MOE_FFN * H)
_MOE_ALWAYS = _LN + _NE * _H  # 4 + 8 = 12
_MOE_PER_EXP = _H * _MOE_FFN + _MOE_FFN * _H  # 32 + 32 = 64
_MOE_TOTAL = _MOE_ALWAYS + _NE * _MOE_PER_EXP  # 12 + 128 = 140
_MOE_ACTIVE = _MOE_ALWAYS + _TOPK * _MOE_PER_EXP  # 12 + 64 = 76

# Mamba sublayer (M):
#   in_proj:  H * (2*d_inner + 2*MNG*MDS + MNH)  +  input_layernorm: H
#   out_proj: d_inner * H
#   conv1d (depthwise):  conv_dim * d_conv  +  conv_dim  (weight + bias)
#   scalars: A_log + dt_bias + D  -> 3 * MNH
#   internal RMSNorm on d_inner: d_inner
_D_INNER = _MNH * _MDH  # 2 * 2 = 4
_IN_PROJ_OUT = 2 * _D_INNER + 2 * _MNG * _MDS + _MNH  # 8 + 8 + 2 = 18
_CONV_DIM = _D_INNER + 2 * _MNG * _MDS  # 4 + 8 = 12
_MAMBA = (
    _H * _IN_PROJ_OUT  # in_proj weight
    + _LN  # input_layernorm
    + _D_INNER * _H  # out_proj
    + _CONV_DIM * 4
    + _CONV_DIM  # conv weight + bias
    + 3 * _MNH  # scalars
    + _D_INNER  # internal RMSNorm
)  # 72 + 4 + 16 + 60 + 6 + 4 = 162

# GatedDeltaNet (linear-attention) sublayer, e.g. Qwen3-Next / Qwen3.5:
#   in_proj:  H * (2*key_dim + 2*val_dim + 2*LNV)  +  input_layernorm: H
#   conv1d (depthwise, no bias):  (2*key_dim + val_dim) * conv_kernel
#   scalars:  A_log + dt_bias  -> 2 * LNV
#   gated out_norm (RMSNorm here) over value head dim: LVD  +  out_proj: val_dim * H
_LNK, _LKD = 2, 2  # linear_num_key_heads, linear_key_head_dim
_LNV, _LVD = 2, 2  # linear_num_value_heads, linear_value_head_dim
_LCK = 4  # linear_conv_kernel_dim
_KEY_DIM = _LNK * _LKD  # 4
_VAL_DIM = _LNV * _LVD  # 4
_GDN = (
    _H * (2 * _KEY_DIM + 2 * _VAL_DIM + 2 * _LNV)  # in_proj weight: 4 * 20 = 80
    + _LN  # input_layernorm
    + (2 * _KEY_DIM + _VAL_DIM) * _LCK  # conv1d: 12 * 4 = 48
    + 2 * _LNV  # A_log + dt_bias
    + _LVD  # gated out_norm (value head dim)
    + _VAL_DIM * _H  # out_proj: 4 * 4 = 16
)  # 80 + 4 + 48 + 4 + 2 + 16 = 154

_GDN_OVERRIDES = {
    "experimental_attention_variant": "gated_delta_net",
    "linear_attention_freq": 4,
    "linear_num_key_heads": _LNK,
    "linear_key_head_dim": _LKD,
    "linear_num_value_heads": _LNV,
    "linear_value_head_dim": _LVD,
    "linear_conv_kernel_dim": _LCK,
}

# Multi-Latent Attention (MLA) sublayer, e.g. DeepSeek:
#   input_layernorm: H
#   q:  q_down (q_lora*H) + q RMSNorm (q_lora) + q_up (nh*(qk_head+qk_rope)*q_lora)
#   kv: kv_down ((kv_lora+qk_rope)*H) + kv RMSNorm (kv_lora) + kv_up (nh*(qk_head+v_head)*kv_lora)
#   o_proj: nh*v_head*H
_QLORA, _KVLORA = 3, 2  # q_lora_rank, kv_lora_rank
_QKH, _QKR, _VH = 2, 2, 2  # qk_head_dim, qk_pos_emb_head_dim, v_head_dim
_QHD = _QKH + _QKR  # q head dim = 4
_MLA = (
    _LN  # input_layernorm
    + _QLORA * _H  # q_down_proj: 3*4 = 12
    + _QLORA  # q RMSNorm
    + _NH * _QHD * _QLORA  # q_up_proj: 2*4*3 = 24
    + (_KVLORA + _QKR) * _H  # kv_down_proj: 4*4 = 16
    + _KVLORA  # kv RMSNorm
    + _NH * (_QKH + _VH) * _KVLORA  # kv_up_proj: 2*4*2 = 16
    + _NH * _VH * _H  # o_proj: 2*2*4 = 16
)  # 4 + 12 + 3 + 24 + 16 + 2 + 16 + 16 = 93

_MLA_OVERRIDES = {
    "multi_latent_attention": True,
    "q_lora_rank": _QLORA,
    "kv_lora_rank": _KVLORA,
    "qk_head_dim": _QKH,
    "qk_pos_emb_head_dim": _QKR,
    "v_head_dim": _VH,
}

# Latent MoE (e.g. Nemotron-3-Super): shared hidden<->latent projections, routed experts run in
# the latent dim; router + shared expert stay on hidden_size.
_MOE_LATENT = 3  # moe_latent_size
_LATENT_PROJ = (
    _H * _MOE_LATENT + _MOE_LATENT * _H
)  # fc1_latent_proj + fc2_latent_proj = 12 + 12 = 24
_MOE_PER_EXP_LATENT = _MOE_LATENT * _MOE_FFN + _MOE_FFN * _MOE_LATENT  # 3*8 + 8*3 = 48
_MOE_LATENT_TOTAL = _MOE_ALWAYS + _LATENT_PROJ + _NE * _MOE_PER_EXP_LATENT  # 12 + 24 + 2*48 = 132
_MOE_LATENT_ACTIVE = _MOE_ALWAYS + _LATENT_PROJ + _TOPK * _MOE_PER_EXP_LATENT  # 12 + 24 + 48 = 84


# ---------------------------------------------------------------------------
# Formula tests (no GPU required)
# ---------------------------------------------------------------------------


class TestMcoreParamCountFormulas:
    def test_single_attention_layer(self):
        total, active = mcore_param_count(_BASE_CFG, _V, hybrid_layer_pattern="*")
        expected = _BASE_UNTIED + _ATTN
        assert total == expected
        assert active == expected  # attention has no MoE split

    def test_single_dense_mlp_layer(self):
        total, active = mcore_param_count(_BASE_CFG, _V, hybrid_layer_pattern="-")
        expected = _BASE_UNTIED + _DENSE_MLP
        assert total == expected
        assert active == expected

    def test_single_moe_layer_total_and_active(self):
        total, active = mcore_param_count(_BASE_CFG, _V, hybrid_layer_pattern="E")
        assert total == _BASE_UNTIED + _MOE_TOTAL
        assert active == _BASE_UNTIED + _MOE_ACTIVE
        assert active < total

    def test_single_mamba_layer(self):
        total, active = mcore_param_count(_BASE_CFG, _V, hybrid_layer_pattern="M")
        expected = _BASE_UNTIED + _MAMBA
        assert total == expected
        assert active == expected

    def test_hybrid_pattern_is_sum_of_per_layer_costs(self):
        pattern = "MEM*E"
        total, active = mcore_param_count(_BASE_CFG, _V, hybrid_layer_pattern=pattern, num_layers=5)
        assert total == _BASE_UNTIED + 2 * _MAMBA + 2 * _MOE_TOTAL + _ATTN
        assert active == _BASE_UNTIED + 2 * _MAMBA + 2 * _MOE_ACTIVE + _ATTN

    def test_gated_delta_net_hybrid_pattern(self):
        # Qwen3.5 hybrid (Megatron-Bridge): G = GatedDeltaNet-only layer, independent of the
        # per-layer ``linear_attention_freq`` (which counts pattern positions there).
        total, active = mcore_param_count(
            _BASE_CFG, _V, hybrid_layer_pattern="GE*E", num_layers=4, **_GDN_OVERRIDES
        )
        assert total == _BASE_UNTIED + _GDN + _ATTN + 2 * _MOE_TOTAL
        assert active == _BASE_UNTIED + _GDN + _ATTN + 2 * _MOE_ACTIVE

    def test_pipe_char_ignored(self):
        base = mcore_param_count(_BASE_CFG, _V, hybrid_layer_pattern="ME", num_layers=2)
        with_pipe = mcore_param_count(_BASE_CFG, _V, hybrid_layer_pattern="M|E", num_layers=2)
        assert base == with_pipe

    def test_mtp_separator_strips_suffix(self):
        # Everything from '/' onward is MTP and must be ignored.
        base = mcore_param_count(_BASE_CFG, _V, hybrid_layer_pattern="M")
        with_mtp = mcore_param_count(_BASE_CFG, _V, hybrid_layer_pattern="M/E*")
        assert base == with_mtp

    def test_tied_vocab_excludes_output_layer(self):
        untied, _ = mcore_param_count(
            _BASE_CFG, _V, share_embeddings_and_output_weights=False, hybrid_layer_pattern="M"
        )
        tied, _ = mcore_param_count(
            _BASE_CFG, _V, share_embeddings_and_output_weights=True, hybrid_layer_pattern="M"
        )
        assert untied - tied == _V * _H

    def test_moe_topk_equals_num_experts_gives_equal_total_active(self):
        total, active = mcore_param_count(
            _BASE_CFG, _V, hybrid_layer_pattern="E", moe_router_topk=_NE
        )
        assert total == active

    def test_empty_pattern_only_base_params(self):
        total, active = mcore_param_count(_BASE_CFG, _V, hybrid_layer_pattern="", num_layers=0)
        assert total == _BASE_UNTIED
        assert active == _BASE_UNTIED

    def test_layernorm_adds_bias_over_rmsnorm(self):
        # LayerNorm has weight + bias vs RMSNorm weight-only, so LayerNorm models are larger.
        rmsnorm, _ = mcore_param_count(_BASE_CFG, _V, hybrid_layer_pattern="*")
        layernorm, _ = mcore_param_count(
            _BASE_CFG, _V, hybrid_layer_pattern="*", normalization="LayerNorm"
        )
        assert layernorm > rmsnorm

    def test_pure_gpt_dense_scales_with_num_layers(self):
        # All-dense GPT (num_moe_experts=None): each layer = attn + dense MLP.
        total_1, _ = mcore_param_count(_BASE_CFG, _V, num_layers=1, num_moe_experts=None)
        total_2, _ = mcore_param_count(_BASE_CFG, _V, num_layers=2, num_moe_experts=None)
        assert total_2 - total_1 == _ATTN + _DENSE_MLP

    def test_pure_gpt_moe_layer_freq(self):
        # moe_layer_freq=2: layer indices 0, 2 are MoE; 1, 3 are dense.
        total, active = mcore_param_count(_BASE_CFG, _V, num_layers=4, moe_layer_freq=2)
        assert total == _BASE_UNTIED + 4 * _ATTN + 2 * _MOE_TOTAL + 2 * _DENSE_MLP
        assert active == _BASE_UNTIED + 4 * _ATTN + 2 * _MOE_ACTIVE + 2 * _DENSE_MLP

    def test_gated_delta_net_layers(self):
        # GatedDeltaNet hybrid (Qwen3-Next / Qwen3.5): every linear_attention_freq-th layer keeps
        # full attention, the rest use GDN linear attention. freq=4, num_layers=4 -> layers 0,1,2 GDN,
        # layer 3 full attention (dense MLP throughout).
        total, _ = mcore_param_count(
            _BASE_CFG, _V, num_layers=4, num_moe_experts=None, **_GDN_OVERRIDES
        )
        assert total == _BASE_UNTIED + 3 * (_GDN + _DENSE_MLP) + (_ATTN + _DENSE_MLP)
        # Real Qwen3.5 configs store the pattern as an explicit per-layer list (1=linear/GDN, 0=full)
        # instead of an int cadence; the equivalent list ([1,1,1,0] == freq 4 here) must match.
        total_list, _ = mcore_param_count(
            _BASE_CFG,
            _V,
            num_layers=4,
            num_moe_experts=None,
            **{**_GDN_OVERRIDES, "linear_attention_freq": [1, 1, 1, 0]},
        )
        assert total_list == total

    def test_gated_delta_net_differs_from_plain_attention(self):
        # Without the variant flag, the same layers are counted as plain attention (no GDN dispatch).
        gdn, _ = mcore_param_count(
            _BASE_CFG, _V, num_layers=4, num_moe_experts=None, **_GDN_OVERRIDES
        )
        plain, _ = mcore_param_count(_BASE_CFG, _V, num_layers=4, num_moe_experts=None)
        assert plain == _BASE_UNTIED + 4 * (_ATTN + _DENSE_MLP)
        assert gdn - plain == 3 * (_GDN - _ATTN)  # 3 GDN layers replace 3 attention layers

    def test_multi_latent_attention_layers(self):
        # MLA (DeepSeek): every attention sublayer uses the low-rank q/kv projections instead of QKV.
        total, _ = mcore_param_count(
            _BASE_CFG, _V, num_layers=2, num_moe_experts=None, **_MLA_OVERRIDES
        )
        assert total == _BASE_UNTIED + 2 * (_MLA + _DENSE_MLP)

    def test_latent_moe_layer_total_and_active(self):
        # Latent MoE: shared hidden<->latent projections + routed experts in the latent dim.
        total, active = mcore_param_count(
            _BASE_CFG, _V, hybrid_layer_pattern="E", moe_latent_size=_MOE_LATENT
        )
        assert total == _BASE_UNTIED + _MOE_LATENT_TOTAL
        assert active == _BASE_UNTIED + _MOE_LATENT_ACTIVE


# ---------------------------------------------------------------------------
# Memory footprint tests (no GPU required)
# ---------------------------------------------------------------------------

_MB = 1024**2
_SEQ = 4  # sequence_length used in memory tests
_BSZ = 1  # batch_size used in memory tests

# Mamba state size (per layer, batch=1, dtype=2 bytes):
#   conv_state = batch * conv_dim * (d_conv - 1)  where d_conv=4
#   ssm_state  = batch * MNH * MDH * MDS
_MAMBA_CONV_DIM = _D_INNER + 2 * _MNG * _MDS  # same as _CONV_DIM = 12
_MAMBA_CONV_STATE = _BSZ * _MAMBA_CONV_DIM * (4 - 1)  # 1 * 12 * 3 = 36
_MAMBA_SSM_STATE = _BSZ * _MNH * _MDH * _MDS  # 1 * 2 * 2 * 2 = 8
_MAMBA_STATE_BYTES = (_MAMBA_CONV_STATE + _MAMBA_SSM_STATE) * 2  # * dtype_bytes=2 = 88


class TestMcoreMemoryFootprint:
    def _mem(self, pattern, num_layers=1, sequence_length=_SEQ, batch_size=_BSZ, **kw):
        return mcore_memory_footprint_mb(
            _BASE_CFG,
            _V,
            hybrid_layer_pattern=pattern,
            dtype_bytes=2,
            sequence_length=sequence_length,
            batch_size=batch_size,
            num_layers=num_layers,
            **kw,
        )

    def test_total_equals_sum_of_components(self):
        params_mb, kv_cache_mb, mamba_state_mb, total_mb = self._mem("M*", num_layers=2)
        assert total_mb == pytest.approx(params_mb + kv_cache_mb + mamba_state_mb)

    def test_params_mb_consistent_with_param_count(self):
        # params_mb must equal total_params * dtype_bytes / GB
        params_mb, _, _, _ = self._mem("*")
        total, _ = mcore_param_count(_BASE_CFG, _V, hybrid_layer_pattern="*")
        assert params_mb == pytest.approx(total * 2 / _MB)

    def test_dtype_bytes_scales_params_mb(self):
        params_mb2, _, _, _ = self._mem("*")
        params_mb4, _, _, _ = mcore_memory_footprint_mb(
            _BASE_CFG,
            _V,
            hybrid_layer_pattern="*",
            dtype_bytes=4,
            sequence_length=_SEQ,
            batch_size=_BSZ,
        )
        assert params_mb4 == pytest.approx(params_mb2 * 2)

    def test_kv_cache_mb_zero_for_pure_mamba(self):
        _, kv_cache_mb, _, _ = self._mem("M")
        assert kv_cache_mb == 0.0

    def test_mamba_state_mb_zero_for_pure_gpt(self):
        _, _, mamba_state_mb, _ = self._mem(None, num_layers=1)  # no hybrid pattern -> pure GPT
        assert mamba_state_mb == 0.0

    def test_kv_cache_mb_exact_for_single_attention_layer(self):
        # kv_per_layer = 2 * batch * seq * NKV * KV * dtype_bytes
        expected_bytes = 2 * _BSZ * _SEQ * _NKV * _KV * 2
        _, kv_cache_mb, _, _ = self._mem("*")
        assert kv_cache_mb == pytest.approx(expected_bytes / _MB)

    def test_kv_cache_scales_linearly_with_seq_and_batch(self):
        # KV cache is linear in both sequence_length and batch_size.
        _, base_kv, _, _ = self._mem("*")
        _, kv_seq4, _, _ = self._mem("*", sequence_length=_SEQ * 4)
        _, kv_bsz4, _, _ = self._mem("*", batch_size=4)
        assert kv_seq4 == pytest.approx(base_kv * 4)
        assert kv_bsz4 == pytest.approx(base_kv * 4)

    def test_kv_cache_dtype_bytes_independent_of_param_dtype(self):
        # kv_cache_dtype_bytes=4 doubles kv_cache_mb but not params_mb
        params_mb2, kv_cache_mb2, _, _ = self._mem("*")
        params_mb_kv4, kv_cache_mb_kv4, _, _ = mcore_memory_footprint_mb(
            _BASE_CFG,
            _V,
            hybrid_layer_pattern="*",
            dtype_bytes=2,
            kv_cache_dtype_bytes=4,
            sequence_length=_SEQ,
            batch_size=_BSZ,
        )
        assert kv_cache_mb_kv4 == pytest.approx(kv_cache_mb2 * 2)
        assert params_mb_kv4 == pytest.approx(params_mb2)

    def test_mamba_state_mb_exact(self):
        _, _, mamba_state_mb, _ = self._mem("M")
        assert mamba_state_mb == pytest.approx(_MAMBA_STATE_BYTES / _MB)

    def test_gated_delta_net_state_mb_exact(self):
        # conv window over q/k/v (2*key_dim + val_dim) x kernel + delta-rule state LNV x LKD x LVD
        expected_bytes = ((2 * _KEY_DIM + _VAL_DIM) * _LCK + _LNV * _LKD * _LVD) * 2
        _, kv_cache_mb, state_mb, _ = self._mem("G", **_GDN_OVERRIDES)
        assert kv_cache_mb == 0.0
        assert state_mb == pytest.approx(expected_bytes / _MB)

    def test_mamba_state_scales_with_num_mamba_layers(self):
        _, _, mamba_state1, _ = self._mem("M")
        _, _, mamba_state2, _ = self._mem("MM", num_layers=2)
        assert mamba_state2 == pytest.approx(mamba_state1 * 2)


# ---------------------------------------------------------------------------
# Live model tests: formula must match mcore_param_count_live() exactly
# ---------------------------------------------------------------------------


def _test_formula_matches_gpt_model(rank, size, parallelism):
    model = get_mcore_gpt_model(
        tensor_model_parallel_size=1 if parallelism != "tp" else size,
        pipeline_model_parallel_size=1 if parallelism != "pp" else size,
        initialize_megatron=True,
        num_layers=4,
        hidden_size=64,
        num_attention_heads=8,
        num_query_groups=4,
        ffn_hidden_size=128,
        vocab_size=128,
        normalization="RMSNorm",
        activation_func="swiglu",
        bf16=True,
    ).cuda()

    expected_total, expected_active = mcore_param_count(
        model.config,
        model.vocab_size,
        model.share_embeddings_and_output_weights,
    )
    actual = mcore_param_count_live(model)

    assert expected_total == expected_active, "Non-MoE GPT: total must equal active"
    assert expected_total == actual, (
        f"Formula ({expected_total:,}) != live model ({actual:,}) for {parallelism}"
    )


@pytest.mark.parametrize("parallelism", ["tp", "pp"])
def test_formula_matches_gpt_model(dist_workers, parallelism, num_gpus):
    """Builds a real GPTModel and asserts the analytical formula matches the live count."""
    if num_gpus == 1 and parallelism != "tp":
        pytest.skip("Skipping as redundant test on 1 GPU")
    dist_workers.run(_test_formula_matches_gpt_model, parallelism=parallelism)


def _test_formula_matches_gpt_moe_model(rank, size, parallelism):
    model = get_mcore_gpt_model(
        tensor_model_parallel_size=1 if parallelism != "tp" else size,
        pipeline_model_parallel_size=1 if parallelism != "pp" else size,
        expert_model_parallel_size=1 if parallelism != "ep" else size,
        initialize_megatron=True,
        num_layers=4,
        hidden_size=64,
        num_attention_heads=8,
        ffn_hidden_size=128,
        moe_grouped_gemm=True,
        num_moe_experts=4,
        moe_ffn_hidden_size=64,
        moe_shared_expert_intermediate_size=16,
        vocab_size=128,
        normalization="RMSNorm",
        activation_func="swiglu",
        moe_layer_freq=2,
        bf16=True,
    ).cuda()

    expected_total, expected_active = mcore_param_count(
        model.config,
        model.vocab_size,
        model.share_embeddings_and_output_weights,
    )
    actual = mcore_param_count_live(model)

    assert expected_active < expected_total, "MoE model: active must be less than total"
    assert expected_total == actual, (
        f"Formula total ({expected_total:,}) != live model ({actual:,}) for {parallelism}"
    )


@pytest.mark.parametrize("parallelism", ["tp", "pp", "ep"])
def test_formula_total_matches_gpt_moe_model(dist_workers, parallelism, num_gpus):
    """Builds a GPTModel with MoE layers; formula total must match the live param count."""
    if num_gpus == 1 and parallelism != "tp":
        pytest.skip("Skipping as redundant test on 1 GPU")
    dist_workers.run(_test_formula_matches_gpt_moe_model, parallelism=parallelism)


def _test_formula_matches_hybrid_model(rank, size, parallelism):
    hidden_size = 64
    mamba_head_dim = 16
    mamba_num_heads = hidden_size // mamba_head_dim  # 4
    pattern = "ME*-GE"  # 6-layer hybrid

    model = get_mcore_hybrid_model(
        tensor_model_parallel_size=1 if parallelism != "tp" else size,
        pipeline_model_parallel_size=1 if parallelism != "pp" else size,
        expert_model_parallel_size=1 if parallelism != "ep" else size,
        initialize_megatron=True,
        num_layers=len(pattern),
        hidden_size=hidden_size,
        num_attention_heads=8,
        mamba_head_dim=mamba_head_dim,
        mamba_num_heads=mamba_num_heads,
        mamba_num_groups=max(size, 2) if parallelism == "tp" else 2,  # divisible by tp_size
        vocab_size=128,
        hybrid_layer_pattern=pattern,
        moe_grouped_gemm=False,
        num_moe_experts=4,
        moe_ffn_hidden_size=64,
        moe_shared_expert_intermediate_size=None,
        linear_num_key_heads=4,
        linear_key_head_dim=16,
        linear_num_value_heads=8,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        bf16=True,
    ).cuda()

    hybrid_layer_pattern = getattr(model, "hybrid_layer_pattern", pattern)
    expected_total, _ = mcore_param_count(
        model.config,
        model.vocab_size,
        model.share_embeddings_and_output_weights,
        hybrid_layer_pattern=hybrid_layer_pattern,
    )
    actual = mcore_param_count_live(model)

    assert expected_total == actual, (
        f"Formula ({expected_total:,}) != live model ({actual:,}) for {parallelism}"
    )


@pytest.mark.parametrize("parallelism", ["tp", "pp", "ep"])
def test_formula_matches_hybrid_model(dist_workers, parallelism, num_gpus):
    """Builds a Mamba/MoE/attention/MLP/GDN HybridModel; formula must match the live param count."""
    if num_gpus == 1 and parallelism != "tp":
        pytest.skip("Skipping as redundant test on 1 GPU")
    if not HAS_MAMBA:
        pytest.skip("Mamba not installed")
    dist_workers.run(_test_formula_matches_hybrid_model, parallelism=parallelism)
