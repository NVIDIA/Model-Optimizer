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

"""Tiny models and test geometry shared by the SoloSpec unit tests."""

import torch
from _test_utils.torch.transformers_models import get_tiny_nemotron_h, get_tiny_qwen3

SEQ_LEN = 40
BLOCK_LEN = 6
ANCHORS = [5, 13, 22, 30]
MASK_ID = 3


def get_tiny_hybrid_nemotron_h(dtype=torch.float32):
    """A tiny NemotronH in eval mode, Mamba layers before and after attention, with weights large
    enough that a wrong conv window or SSM state at an anchor moves the outputs."""
    model = get_tiny_nemotron_h(
        dtype=dtype,
        num_hidden_layers=6,
        hybrid_override_pattern="ME*E*M",
        max_position_embeddings=64,
        initializer_range=0.1,
    )
    return model.eval()


def get_tiny_solospec_qwen3(dtype=torch.float32, **config):
    """A tiny Qwen3 in eval mode, with weights as large as the NemotronH's."""
    model = get_tiny_qwen3(
        dtype=dtype,
        num_hidden_layers=3,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        max_position_embeddings=64,
        initializer_range=0.1,
        **config,
    )
    return model.eval()


# A tiny model of every SoloSpec family, by model type.
TINY_FAMILY_MODELS = {
    "nemotron_h": get_tiny_hybrid_nemotron_h,
    "qwen3": get_tiny_solospec_qwen3,
}


def true_rows(model, input_ids, anchors):
    """The block rows of each window holding the corpus tokens, as the verifier reads them."""
    embed = model.get_input_embeddings()
    return torch.stack([embed(input_ids[0, a : a + BLOCK_LEN]) for a in anchors.tolist()])
