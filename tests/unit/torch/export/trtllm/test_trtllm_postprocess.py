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

from contextlib import contextmanager

import pytest
import torch

from modelopt.torch.export.trtllm import postprocess as trt_post
from modelopt.torch.export.trtllm.model_config import (
    LINEAR_ROW,
    QUANTIZATION_INT4_AWQ,
    QUANTIZATION_NVFP4_AWQ,
    EmbeddingConfig,
    LinearConfig,
    ModelConfig,
)
from modelopt.torch.export.trtllm.postprocess import pad_embedding_lm_head


@pytest.mark.parametrize("has_embedding", [True, False])
@pytest.mark.parametrize("has_lm_head", [True, False])
def test_pad_embedding_lm_head_skips_absent_fields(has_embedding, has_lm_head):
    config = ModelConfig(vocab_size=100)
    if has_embedding:
        config.vocab_embedding = EmbeddingConfig(weight=torch.ones(100, 8))
    if has_lm_head:
        config.lm_head = LinearConfig(weight=torch.ones(100, 8))

    pad_embedding_lm_head(config)

    assert config.vocab_size == 128
    for field in (config.vocab_embedding, config.lm_head):
        if field is not None:
            assert field.weight.shape == (128, 8)
            assert torch.equal(field.weight[:100], torch.ones(100, 8))
            assert not field.weight[100:].any()


def test_merge_row_linear_preserves_calibrated_awq_block_scaling_factors(monkeypatch):
    """Row-parallel AWQ merge preserves calibrated scales when unpadded and recomputes when padded."""
    # Unpadded: 2 TP ranks, each weight (4, 16) with block_size=8 -> per-rank scale (4, 2)
    w0 = torch.ones(4, 16)
    w1 = torch.ones(4, 16) * 2.0
    s0 = torch.full((4, 2), 0.123)
    s1 = torch.full((4, 2), 0.456)

    cfg = LinearConfig(
        linear_type=LINEAR_ROW,
        weight=w0,
        weights_scaling_factor=s0,
        awq_block_size=8,
        quantization=QUANTIZATION_INT4_AWQ,
    )
    model_cfg = ModelConfig()
    model_cfg.lm_head = cfg

    @contextmanager
    def _fake_gather(tensor, ranks, group):
        if tensor is w0:
            yield [w0, w1]
        elif tensor is s0:
            yield [s0, s1]
        else:
            yield [tensor, tensor]

    monkeypatch.setattr(trt_post, "get_tensors_parallel", _fake_gather)
    trt_post._merge_model_configs_to_first_tp(model_cfg, ranks=[0, 1], group=None)

    assert torch.equal(cfg.weights_scaling_factor, torch.cat([s0, s1], dim=1))

    # Padded per-rank scale shape (4, 3) covers 24 > 16 weights/rank -> must recalculate from merged weight
    w0_pad = torch.ones(4, 16)
    w1_pad = torch.ones(4, 16) * 2.0
    s0_pad = torch.full((4, 3), 0.123)
    s1_pad = torch.full((4, 3), 0.456)
    cfg_pad = LinearConfig(
        linear_type=LINEAR_ROW,
        weight=w0_pad,
        weights_scaling_factor=s0_pad,
        awq_block_size=8,
        quantization=QUANTIZATION_INT4_AWQ,
    )
    model_cfg_pad = ModelConfig()
    model_cfg_pad.lm_head = cfg_pad

    @contextmanager
    def _fake_gather_padded(tensor, ranks, group):
        if tensor is w0_pad:
            yield [w0_pad, w1_pad]
        elif tensor is s0_pad:
            yield [s0_pad, s1_pad]
        else:
            yield [tensor, tensor]

    monkeypatch.setattr(trt_post, "get_tensors_parallel", _fake_gather_padded)
    trt_post._merge_model_configs_to_first_tp(model_cfg_pad, ranks=[0, 1], group=None)

    expected_recalc = trt_post.get_scaling_factor_from_weight(torch.cat([w0_pad, w1_pad], dim=1), 8)
    assert torch.equal(cfg_pad.weights_scaling_factor, expected_recalc)


def test_merge_row_linear_nvfp4_recomputes_primary_and_secondary_scales(monkeypatch):
    """Unpadded NVFP4 row-parallel merge must recompute primary/secondary scales together."""
    w0 = torch.ones(4, 16)
    w1 = torch.ones(4, 16) * 4.0
    s0 = torch.full((4, 1), 0.5)
    s1 = torch.full((4, 1), 0.5)
    s2_0 = torch.tensor(0.25)
    s2_1 = torch.tensor(1.0)

    cfg = LinearConfig(
        linear_type=LINEAR_ROW,
        weight=w0,
        weights_scaling_factor=s0,
        weights_scaling_factor_2=s2_0,
        awq_block_size=16,
        quantization=QUANTIZATION_NVFP4_AWQ,
    )
    model_cfg = ModelConfig()
    model_cfg.lm_head = cfg

    @contextmanager
    def _fake_gather(tensor, ranks, group):
        if tensor is w0:
            yield [w0, w1]
        elif tensor is s0:
            yield [s0, s1]
        elif tensor is s2_0:
            yield [s2_0, s2_1]
        else:
            yield [tensor, tensor]

    recomputed_s1 = torch.full((4, 2), 0.75)
    recomputed_s2 = torch.tensor(0.875)
    seen_calls = []

    def _fake_nvfp4_scales(weight, block_size):
        seen_calls.append((weight.shape, block_size))
        return recomputed_s1, recomputed_s2

    monkeypatch.setattr(trt_post, "get_tensors_parallel", _fake_gather)
    monkeypatch.setattr(
        trt_post.NVFP4QTensor, "get_weights_scaling_factor", staticmethod(_fake_nvfp4_scales)
    )
    trt_post._merge_model_configs_to_first_tp(model_cfg, ranks=[0, 1], group=None)

    assert seen_calls == [((4, 32), 16)]
    assert torch.equal(cfg.weights_scaling_factor, recomputed_s1)
    assert torch.equal(cfg.weights_scaling_factor_2, recomputed_s2)
