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

"""The SoloSpec drafter's LoRA and its PEFT-format adapter files, on a tiny model."""

import json

import pytest
import torch

pytest.importorskip("peft")
from _test_utils.torch.transformers_models import get_tiny_llama
from safetensors.torch import load_file, save_file

from modelopt.torch.speculative.plugins.solospec_lora import (
    inject_lora,
    load_lora_weights,
    save_lora_weights,
    set_lora_enabled,
)

TARGETS = r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"


def _lora(model):
    return {name: param for name, param in model.named_parameters() if "lora_" in name}


def _model_with_lora(rank=4):
    model = get_tiny_llama()
    inject_lora(model, TARGETS, rank=rank, alpha=8)
    return model


def test_the_lora_alone_trains_and_its_files_load_exactly(tmp_path):
    """The LoRA, in FP32 on a BF16 base, is all that trains, also after switching it off and on;
    its saved adapter loads into another model exactly."""
    model = get_tiny_llama().eval()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        base_output = model(input_ids, use_cache=False).logits
    inject_lora(model, TARGETS, rank=4, alpha=8)
    lora = _lora(model)
    assert lora
    assert all(p.dtype == torch.float32 for p in lora.values())
    with torch.no_grad():
        for p in lora.values():
            p.normal_()
        adapted_output = model(input_ids, use_cache=False).logits
        assert not torch.allclose(adapted_output, base_output)
        set_lora_enabled(model, False)
        torch.testing.assert_close(model(input_ids, use_cache=False).logits, base_output)
        assert all(p.requires_grad == (n in lora) for n, p in model.named_parameters())
        set_lora_enabled(model, True)
        torch.testing.assert_close(model(input_ids, use_cache=False).logits, adapted_output)
    assert all(p.requires_grad == (n in lora) for n, p in model.named_parameters())
    save_lora_weights(model, tmp_path, TARGETS, rank=4, alpha=8)
    other = _model_with_lora()
    load_lora_weights(other, tmp_path)
    assert all(torch.equal(p, _lora(other)[n]) for n, p in lora.items())


@pytest.mark.parametrize("case", ["rank", "options", "shape"])
def test_loading_refuses_an_adapter_that_does_not_fit(tmp_path, case):
    """An adapter of another rank, with options plain LoRA lacks, or with a tensor of another shape
    is refused before any tensor is copied."""
    model = _model_with_lora()
    save_lora_weights(model, tmp_path, TARGETS, rank=4, alpha=8)
    match = {"rank": "rank, alpha", "options": "plain LoRA", "shape": "another shape"}[case]
    if case == "rank":
        model = _model_with_lora(rank=8)
    elif case == "options":
        config = tmp_path / "adapter_config.json"
        config.write_text(json.dumps({**json.loads(config.read_text()), "use_dora": True}))
    else:
        # One row of the last A matrix, which copy_ would broadcast, after tensors that differ.
        tensors = load_file(tmp_path / "adapter_model.safetensors")
        key = max(k for k in tensors if "lora_A" in k)
        tensors = {k: t + 1 for k, t in tensors.items()} | {key: tensors[key][:1].contiguous()}
        save_file(tensors, tmp_path / "adapter_model.safetensors")
    before = {n: p.clone() for n, p in _lora(model).items()}
    with pytest.raises(ValueError, match=match):
        load_lora_weights(model, tmp_path)
    assert all(torch.equal(p, before[n]) for n, p in _lora(model).items())
