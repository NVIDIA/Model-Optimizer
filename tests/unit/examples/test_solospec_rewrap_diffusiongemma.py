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

"""CPU tests of ``examples/speculative_decoding/solospec_tools/rewrap_diffusiongemma.py``."""

import pytest
import torch
from safetensors.torch import load_file, save_file

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Gemma4Config"):
    pytest.skip("Gemma-4 needs a newer transformers", allow_module_level=True)
from _test_utils.torch.speculative.solospec import get_tiny_solospec_gemma4, load_solospec_tool
from _test_utils.torch.transformers_models import get_tiny_tokenizer

rewrap_diffusiongemma = load_solospec_tool("rewrap_diffusiongemma")

_LANGUAGE_MODEL, _DECODER = "model.language_model.", "model.decoder."


def _checkpoints(tmp_path):
    """A tiny Gemma-4 checkpoint, and other decoder weights with a self-conditioning block."""
    gemma4 = tmp_path / "gemma4"
    get_tiny_solospec_gemma4(dtype=torch.bfloat16).save_pretrained(gemma4, max_shard_size="100KB")
    get_tiny_tokenizer().save_pretrained(gemma4)
    torch.manual_seed(1)
    stock = {k: v for f in sorted(gemma4.glob("*.safetensors")) for k, v in load_file(f).items()}
    decoder = {
        _DECODER + k.removeprefix(_LANGUAGE_MODEL): torch.randn_like(v)
        for k, v in stock.items()
        if k.startswith(_LANGUAGE_MODEL)
    }
    decoder[f"{_DECODER}self_conditioning.up_proj.weight"] = torch.ones(4, 4, dtype=torch.bfloat16)
    return stock, decoder


def _rewrap(tmp_path, decoder):
    (tmp_path / "diffusiongemma").mkdir()
    save_file(decoder, tmp_path / "diffusiongemma" / "model.safetensors")
    dirs = ("gemma4", "diffusiongemma", "output")
    rewrap_diffusiongemma.main([f"--{d}={tmp_path / d}" for d in dirs])
    return tmp_path / "output"


def test_loads_as_gemma4_with_the_decoder_weights(tmp_path):
    stock, decoder = _checkpoints(tmp_path)
    output = _rewrap(tmp_path, decoder)

    for name in ["config.json", "tokenizer.json", "model.safetensors.index.json"]:
        assert (output / name).read_bytes() == (tmp_path / "gemma4" / name).read_bytes()
    model, info = transformers.AutoModelForCausalLM.from_pretrained(
        output, output_loading_info=True
    )
    assert not any(info.values()), info
    state = model.state_dict()
    for key, tensor in stock.items():
        if key.startswith(_LANGUAGE_MODEL):
            tensor = decoder[_DECODER + key.removeprefix(_LANGUAGE_MODEL)]
        assert torch.equal(state[key].view(torch.int16), tensor.view(torch.int16)), key


@pytest.mark.parametrize("change", ["missing", "unknown"])
def test_refuses_a_decoder_that_does_not_map_one_to_one(tmp_path, change):
    _, decoder = _checkpoints(tmp_path)
    key = f"{_DECODER}norm.weight"
    if change == "missing":
        del decoder[key]
    else:
        decoder[f"{_DECODER}final_norm.weight"] = decoder[key].clone()
    with pytest.raises(ValueError, match="do not map one to one"):
        _rewrap(tmp_path, decoder)
    assert not (tmp_path / "output").exists()
