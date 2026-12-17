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


from unittest.mock import patch

import pytest
import torch
from _test_utils.import_helper import skip_if_no_mamba

skip_if_no_mamba()

from _test_utils.torch.megatron.models import get_mcore_hybrid_model
from _test_utils.torch.megatron.utils import run_mcore_inference
from megatron.core.parallel_state import is_pipeline_first_stage, is_pipeline_last_stage
from megatron.core.ssm.mamba_mixer import MambaMixer
from megatron.core.transformer.transformer_config import TransformerConfig

import modelopt.torch.nas as mtn
from modelopt.torch.nas.plugins.megatron import (
    MambaDInnerHp,
    MambaNumHeadsHp,
    _DynamicColumnParallelLinear,
    _DynamicEmbedding,
    _DynamicExtendedRMSNorm,
    _DynamicMambaLayer,
    _DynamicMambaMixer,
    _DynamicMCoreLanguageModel,
    _DynamicTELayerNormColumnParallelLinear,
    _DynamicTENorm,
    _DynamicTERowParallelLinear,
)
from modelopt.torch.nas.traced_hp import TracedHp
from modelopt.torch.opt.utils import named_dynamic_modules, search_space_size
from modelopt.torch.prune.plugins.mcore_minitron import get_mcore_minitron_config
from modelopt.torch.utils.random import centroid

SEED = 1234


def _test_mamba_search_space(rank, size):
    channel_divisor = 4
    mamba_head_dim_divisor = 4

    num_layers = size
    hybrid_layer_pattern = "M" * size  # all layers are Mamba layers
    hidden_size = channel_divisor * 4
    mamba_state_dim = channel_divisor
    mamba_head_dim = mamba_head_dim_divisor * 2
    mamba_num_groups = 2
    max_sequence_length = 8
    vocab_size = 32
    batch_size = 2

    model = get_mcore_hybrid_model(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=size,
        initialize_megatron=True,
        num_layers=num_layers,
        hybrid_layer_pattern=hybrid_layer_pattern,
        hidden_size=hidden_size,
        mamba_state_dim=mamba_state_dim,
        mamba_head_dim=mamba_head_dim,
        mamba_num_groups=mamba_num_groups,
        max_sequence_length=max_sequence_length,
        vocab_size=vocab_size,
        transformer_impl="transformer_engine",
    ).cuda()
    mamba_num_heads = model.decoder.layers[0].mixer.nheads

    mtn.convert(
        model,
        [
            (
                "mcore_minitron",
                get_mcore_minitron_config(
                    hidden_size_divisor=channel_divisor,
                    ffn_hidden_size_divisor=channel_divisor,
                    mamba_head_dim_divisor=mamba_head_dim_divisor,
                    num_layers_divisor=1,
                ),
            )
        ],
    )

    assert isinstance(model, _DynamicMCoreLanguageModel)
    if is_pipeline_first_stage():
        assert isinstance(model.embedding.word_embeddings, _DynamicEmbedding)
    for layer in model.decoder.layers:
        assert isinstance(layer, _DynamicMambaLayer)
        assert isinstance(layer.mixer, _DynamicMambaMixer)
        assert isinstance(layer.mixer.in_proj, _DynamicTELayerNormColumnParallelLinear)
        assert isinstance(layer.mixer.out_proj, _DynamicTERowParallelLinear)
        # The mixer's conv is raw parameters (dynamically sliced), not a module
        assert {"conv1d_weight", "conv1d_bias"} <= layer.mixer._dm_attribute_manager.da_keys()
        if layer.mixer.rmsnorm:
            assert isinstance(layer.mixer.norm, _DynamicExtendedRMSNorm)
    if is_pipeline_last_stage():
        assert isinstance(model.decoder.final_norm, _DynamicTENorm)
        assert isinstance(model.output_layer, _DynamicColumnParallelLinear)

    # NOTE: `search_space_size` does not reduce across TP/PP groups
    ss_size_per_pp = search_space_size(model)
    num_heads_choices = mamba_num_heads // mamba_num_groups
    head_dim_choices = mamba_head_dim // mamba_head_dim_divisor
    hidden_size_choices = hidden_size // channel_divisor
    num_layers_per_pp = num_layers // size
    assert (
        ss_size_per_pp
        == (num_heads_choices * head_dim_choices) ** num_layers_per_pp
        * num_layers
        * hidden_size_choices
    )

    # Make sure forward pass works on min and centroid subnets
    prompt_tokens = torch.randint(0, vocab_size, (batch_size, max_sequence_length)).cuda()
    model.eval()
    for sample_func in [min, max, centroid]:
        mtn.sample(model, sample_func)
        # A decode step uses the active heads, also when the subnet changes in eval mode.
        _assert_decode_uses_active_heads(model)
        # A cast refills MCore 0.21's caches at once, still at the previous subnet's shape.
        model.bfloat16()
        output = run_mcore_inference(model, prompt_tokens, model.hidden_size)
        assert output.shape == (batch_size, max_sequence_length, vocab_size)

    # Export a pruned subnet (narrower heads) whose heads are reordered in eval mode without
    # changing their count: the exported mixer's decode must use the reordered heads too. The
    # inference first leaves MCore's decode cache refreshed for that subnet in its original order.
    mtn.sample(model, max)
    for layer in model.decoder.layers:
        head_dim = layer.mixer.get_hparam("mamba_head_dim")
        head_dim.active = min(head_dim.choices)
    run_mcore_inference(model, prompt_tokens, model.hidden_size)
    for layer in model.decoder.layers:
        num_heads = layer.mixer.get_hparam("mamba_num_heads")
        assert num_heads.max // mamba_num_groups >= 2  # a reorder within each group changes it
        num_heads.enforce_order(
            torch.arange(num_heads.max).view(mamba_num_groups, -1).flip(1).flatten()
        )

    # A subnet config from before MCore 0.21 (no scan submodule) still selects strictly.
    config = mtn.get_subnet_config(model)
    mtn.select(model, {k: v for k, v in config.items() if "split_conv1d_scan" not in k})

    # Make sure export and forward pass works on the pruned, reordered model
    mtn.export(model)
    _assert_decode_uses_active_heads(model)
    _ = run_mcore_inference(model, prompt_tokens, model.hidden_size)
    assert not any(named_dynamic_modules(model))


def _assert_decode_uses_active_heads(model):
    """A single-token decode step matches one using MCore's own ``-exp(A_log)``, computed afresh."""
    if not hasattr(MambaMixer, "_get_decode_A_neg_exp"):  # an MCore without the decode cache
        return
    for layer in model.decoder.layers:
        mixer = layer.mixer
        conv_shape, ssm_shape = mixer.mamba_state_shapes_per_request()
        width = 2 * mixer.d_inner_local_tp + 2 * mixer.ngroups_local_tp * mixer.d_state
        zxbcdt = torch.randn(1, 1, width + mixer.nheads_local_tp, device="cuda").bfloat16()
        # FP32 conv states of bf16 params: MCore 0.21+ also reads its FP32 conv-weight cache.
        conv_state = torch.randn(1, *conv_shape, device="cuda")
        ssm_state = torch.randn(1, *ssm_shape, device="cuda")
        # The mixer's own decode (no_grad, eval: a cache or ModelOpt's override) against MCore's
        # getter with grad enabled, which computes -exp(A_log) of the active heads afresh.
        with torch.no_grad():
            out = mixer.ssm_decode(zxbcdt.clone(), conv_state.clone(), ssm_state.clone())
        fresh = MambaMixer._get_decode_A_neg_exp.__get__(mixer)
        with (
            patch.object(mixer, "_get_decode_A_neg_exp", lambda: fresh().detach()),
            torch.enable_grad(),
        ):
            ref = mixer.ssm_decode(zxbcdt.clone(), conv_state.clone(), ssm_state.clone())
        assert torch.equal(out, ref.detach())


@pytest.mark.timeout(150)  # usually ~70s, but up to 123s on slow runners
def test_mamba_search_space(dist_workers):
    dist_workers.run(_test_mamba_search_space)


def _test_mamba_cudnn_keeps_head_dim(rank, size):
    # Build the cuDNN scan without its device / package check: the test never runs the kernel.
    with patch("megatron.core.ssm.mamba_mixer.cudnn_mamba2_unsupported_reason", return_value=None):
        model = get_mcore_hybrid_model(
            initialize_megatron=True,
            num_layers=1,
            hybrid_layer_pattern="M",
            hidden_size=128,  # 4 heads (configurable) of the head dim 64 the kernel needs
            mamba_num_groups=1,
            mamba_state_dim=128,
            mamba_head_dim=64,
            mamba_kernel_backend="cudnn",
        )
    mtn.convert(model, [("mcore_minitron", get_mcore_minitron_config(mamba_head_dim_divisor=32))])
    assert model.decoder.layers[0].mixer.get_hparam("mamba_head_dim").choices == [64]


def test_mamba_cudnn_keeps_head_dim(dist_workers):
    if not hasattr(TransformerConfig, "mamba_kernel_backend"):
        pytest.skip("Megatron-Core without the cuDNN Mamba backend")
    dist_workers.run(_test_mamba_cudnn_keeps_head_dim)


def test_mamba_num_heads_hp():
    num_heads = MambaNumHeadsHp(8, ngroups=2)  # 4 heads per group
    assert num_heads.choices == [2, 4, 6, 8]
    assert num_heads.active_slice == slice(8)

    num_heads.active = 4  # 2 heads per group
    assert num_heads.active_slice.tolist() == [0, 1, 4, 5]

    num_heads_ranking = torch.tensor([1, 0, 3, 2, 4, 7, 6, 5])
    num_heads_ranking.argsort = lambda *args, **kwargs: num_heads_ranking
    num_heads._get_importance = lambda: num_heads_ranking
    num_heads.enforce_order(num_heads.importance.argsort(descending=True))
    assert num_heads.active_slice.tolist() == [1, 0, 4, 7]


def test_mamba_d_inner_hp():
    num_heads = TracedHp([2, 4, 6, 8])
    head_dim = TracedHp([1, 2, 3])
    d_inner = MambaDInnerHp(num_heads, head_dim)

    assert d_inner.choices == [2, 4, 6, 8, 12, 16, 18, 24]
    assert d_inner.active_slice == slice(24)

    # Set importance and slice order
    num_heads._get_importance = lambda: torch.tensor([2.2, 0.1, 1.1, 2.1, 3.0, 2.0, 0.0, 1.0])
    head_dim._get_importance = lambda: torch.tensor([2.0, 3.0, 1.0])
    num_heads.enforce_order(torch.argsort(num_heads.importance, descending=True))
    head_dim.enforce_order(torch.argsort(head_dim.importance, descending=True))
    assert num_heads.active_slice.tolist() == [4, 0, 3, 5, 2, 7, 1, 6]
    assert head_dim.active_slice.tolist() == [1, 0, 2]

    # check if we get correct selection of sorted + pruned heads after setting active values
    num_heads.active = 6  # top 6 heads
    head_dim.active = 2  # top 2 dims per head
    assert d_inner.active == 12  # (6 * 2)
    assert d_inner.active_slice.tolist() == [13, 12, 1, 0, 10, 9, 16, 15, 7, 6, 22, 21]
