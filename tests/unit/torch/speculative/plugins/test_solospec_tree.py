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

"""CPU test of SoloSpec's tree-decoding backend on tiny models."""

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")
import transformers
from _test_utils.torch.speculative.solospec import TINY_FAMILY_MODELS
from _test_utils.torch.speculative.tree import TREE, RandomHead
from packaging.version import Version

import modelopt.torch.speculative as mtsp
from modelopt.torch.speculative.plugins.solospec_decode import solospec_generate
from modelopt.torch.speculative.plugins.solospec_draft import MIN_TRANSFORMERS_VERSION
from modelopt.torch.speculative.plugins.solospec_tree import SoloSpecTreeBackend
from modelopt.torch.speculative.tree_decoding import tree_generate

pytestmark = pytest.mark.skipif(
    Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION),
    reason=f"SoloSpec needs transformers>={MIN_TRANSFORMERS_VERSION}",
)


# The other families draft, verify and advance as these do: their own tests pin those passes.
@pytest.mark.parametrize("family", ["qwen3", "nemotron_h"])
def test_tree_decoding_is_lossless(family):
    """Across steps the backend keeps the verifier's state, attention-only or recurrent: greedy
    trees decode the chains' completion, and sampled trees of any scores the same stream."""
    model = TINY_FAMILY_MODELS[family]()
    config = {
        "solospec_lora_rank": 4,
        "solospec_lora_alpha": 8,
        "solospec_mask_token_id": 18,
        "solospec_block_len": 6,
    }
    mtsp.convert(model, [("solospec", config)])
    torch.manual_seed(100)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(std=0.05)
    backend = SoloSpecTreeBackend(model)
    torch.manual_seed(0)
    prompt = torch.randint(19, 32, (9,))
    greedy = tree_generate(backend, prompt, 30, seed=0, temperature=0, **TREE)
    assert greedy.tokens == solospec_generate(model, prompt, 30).tokens
    sampled = [
        tree_generate(backend, prompt, 30, seed=0, temperature=1.0, top_p=0.95, head=head, **TREE)
        for head in (None, RandomHead(TREE["candidates"], backend.max_depth))
    ]
    assert sampled[0].tokens == sampled[1].tokens
    common = min(len(out.stream) for out in sampled)
    assert sampled[0].stream[:common] == sampled[1].stream[:common]
    assert max(n for out in (greedy, *sampled) for n in out.block_tokens) >= 2
