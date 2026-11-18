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

"""Tiny models, test geometry and the tool loader shared by the SoloSpec tests."""

import importlib.util
from functools import partial
from pathlib import Path

import torch
from _test_utils.torch.misc import set_seed
from _test_utils.torch.transformers_models import SEED, get_tiny_nemotron_h, get_tiny_qwen3
from transformers import AutoModelForCausalLM

SEQ_LEN = 40
BLOCK_LEN = 6
ANCHORS = [5, 13, 22, 30]
MASK_ID = 3


def load_solospec_tool(name):
    """Import ``examples/speculative_decoding/solospec_tools/<name>.py``."""
    path = Path(__file__).parents[4] / "examples" / "speculative_decoding" / "solospec_tools"
    spec = importlib.util.spec_from_file_location(f"solospec_{name}", path / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def get_tiny_solospec_qwen3_5(dtype=torch.float32):
    """A tiny Qwen3.5 vision-language wrapper in eval mode, Gated DeltaNet around attention."""
    # Qwen3.5 needs a newer transformers than the oldest one CI imports this module with.
    from transformers import Qwen3_5Config

    return _tiny_qwen3_5(Qwen3_5Config, dtype)


def get_tiny_solospec_qwen3_5_moe(dtype=torch.float32):
    """A tiny Qwen3.5-MoE wrapper in eval mode: Qwen3.5 with MoE MLPs, as Qwen3.6-35B-A3B."""
    from transformers import Qwen3_5MoeConfig

    return _tiny_qwen3_5(
        Qwen3_5MoeConfig,
        dtype,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
    )


def _tiny_qwen3_5(config_class, dtype, **text_config):
    from transformers import AutoModelForImageTextToText

    set_seed(SEED)
    text_config = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 3,
        "layer_types": ["linear_attention", "full_attention", "linear_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "vocab_size": 64,
        "max_position_embeddings": 64,
        "initializer_range": 0.1,
        **text_config,
    }
    vision_config = {
        "hidden_size": 16,
        "intermediate_size": 16,
        "depth": 1,
        "num_heads": 2,
        "out_hidden_size": 64,
        "deepstack_visual_indexes": [],
    }
    config = config_class(
        text_config=text_config,
        vision_config=vision_config,
        initializer_range=0.1,
        # Vision tokens, which text-only tests never feed.
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )
    return AutoModelForImageTextToText.from_config(config, dtype=dtype).eval()


def text_only_causal_lm(model):
    """The text-only causal LM of a vision-language ``model``, with its language model and head."""
    text = AutoModelForCausalLM.from_config(model.config.text_config, dtype=model.dtype)
    text.get_decoder().load_state_dict(model.get_decoder().state_dict())
    text.get_output_embeddings().load_state_dict(model.get_output_embeddings().state_dict())
    return text.eval()


def get_tiny_solospec_gemma4(dtype=torch.float32, **text_config):
    """A tiny Gemma-4 vision-language wrapper in eval mode, as Gemma-4-26B-A4B: its sliding window
    of 8, before a global layer with K = V, is shorter than the prefixes of the later anchors."""
    from transformers import AutoModelForImageTextToText, Gemma4Config

    set_seed(SEED)
    text_config = {
        "vocab_size": 64,
        "hidden_size": 64,
        "intermediate_size": 48,
        "num_hidden_layers": 3,
        "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
        "sliding_window": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "global_head_dim": 32,
        "num_global_key_value_heads": 1,
        "attention_k_eq_v": True,
        "enable_moe_block": True,
        "num_experts": 8,
        "top_k_experts": 2,
        "moe_intermediate_size": 16,
        "hidden_size_per_layer_input": 0,
        "num_kv_shared_layers": 0,
        "final_logit_softcapping": 30.0,
        "use_bidirectional_attention": "vision",
        "max_position_embeddings": 64,
        "initializer_range": 0.1,
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {
                "rope_type": "proportional",
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
            },
        },
        **text_config,
    }
    vision_config = {
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "patch_size": 4,
        "pooling_kernel_size": 2,
        "position_embedding_size": 64,
    }
    config = Gemma4Config(
        text_config=text_config, vision_config=vision_config, initializer_range=0.1
    )
    return AutoModelForImageTextToText.from_config(config, dtype=dtype).eval()


# A tiny model of every SoloSpec family, by model type, and the dense Gemma-4.
TINY_FAMILY_MODELS = {
    "nemotron_h": get_tiny_hybrid_nemotron_h,
    "qwen3": get_tiny_solospec_qwen3,
    # main.py trains a Qwen3.5 checkpoint as its text-only causal LM.
    "qwen3_5": lambda **kwargs: text_only_causal_lm(get_tiny_solospec_qwen3_5(**kwargs)),
    "qwen3_5_moe": lambda **kwargs: text_only_causal_lm(get_tiny_solospec_qwen3_5_moe(**kwargs)),
    "gemma4": get_tiny_solospec_gemma4,
    # As Gemma-4-31B: the MLP alone, without the MoE next to it.
    "gemma4_dense": partial(
        get_tiny_solospec_gemma4,
        enable_moe_block=False,
        num_experts=None,
        top_k_experts=None,
        moe_intermediate_size=None,
    ),
}


def true_rows(model, input_ids, anchors):
    """The block rows of each window holding the corpus tokens, as the verifier reads them."""
    embed = model.get_input_embeddings()
    return torch.stack([embed(input_ids[0, a : a + BLOCK_LEN]) for a in anchors.tolist()])


def authors_shared_experts(probs, k, valid_rows):
    """The SoloSpec authors' block-shared expert vote [W, k] of router ``probs`` [W, rows, E].

    Rows after the pending one vote with the Nemotron row weights, the last one past the end; rows
    past ``valid_rows`` [W] are left out. Ties go to the lower id.
    """
    row_weights = [10, 8, 7, 6, 5, 4, 3, 2.5, 2, 1.5] + [1] * 10 + [0.5] * 12
    experts = []
    for w in range(probs.shape[0]):
        rows = range(1, int(valid_rows[w]))
        weights = [row_weights[min(r - 1, len(row_weights) - 1)] for r in rows]
        pooled = sum(wt * probs[w, r] for wt, r in zip(weights, rows)) / sum(weights)
        order = sorted(range(pooled.numel()), key=lambda e: (-pooled[e].item(), e))
        experts.append(order[:k])
    return torch.tensor(experts)
