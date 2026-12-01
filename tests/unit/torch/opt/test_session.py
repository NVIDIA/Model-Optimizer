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

"""What a ModelOptSession reads off a workflow's model, and what a call given one works with."""

import types

import pytest

from modelopt.torch.opt import ModelOptSession, SessionModelInfo

transformers = pytest.importorskip("transformers")


def _tiny_llama():
    config = transformers.LlamaConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=64,
    )
    return transformers.LlamaForCausalLM(config)


def test_a_models_config_is_its_own_and_a_decoder_layer_has_none():
    model = _tiny_llama()

    model_info = SessionModelInfo.of(model)
    assert model_info.hf_config is model.config
    assert model_info.model_type == "llama"
    assert SessionModelInfo.of(model.model.layers[0]) == SessionModelInfo()


def test_a_pipelines_components_each_have_their_own_config():
    text_encoder = _tiny_llama()
    pipe = types.SimpleNamespace(components={"text_encoder": text_encoder, "scheduler": object()})

    model_info = SessionModelInfo.of(pipe)
    assert model_info.model_type is None
    assert model_info.components.keys() == {"text_encoder"}
    assert model_info.components["text_encoder"].hf_config is text_encoder.config


def test_a_call_works_with_the_session_it_is_given_else_reads_one_off_its_model():
    model = _tiny_llama()
    workflow = ModelOptSession(model=SessionModelInfo(model_type="llava"))

    assert ModelOptSession.resolve(workflow, model) is workflow
    assert ModelOptSession.resolve(None, model).model == SessionModelInfo.of(model)
    with pytest.raises(ValueError, match="does not describe"):
        ModelOptSession.resolve(ModelOptSession(), model)
