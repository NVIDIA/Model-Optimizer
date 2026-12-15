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

import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from _test_utils.torch.transformers_models import create_tiny_llama_dir
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples/megatron_lm"


@pytest.fixture
def hf_import(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE_DIR))
    return importlib.import_module("hf_import")


def test_import_rejects_existing_checkpoint(tmp_path, hf_import):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    tracker = checkpoint / "latest_checkpointed_iteration.txt"
    tracker.write_text("release")

    with pytest.raises(FileExistsError):
        hf_import.import_hf_checkpoint(tmp_path / "hf", checkpoint)

    assert tracker.read_text() == "release"


def test_import_hands_off_saved_checkpoint(tmp_path, monkeypatch, hf_import):
    def import_ckpt(source, destination, *, trust_remote_code):
        destination.mkdir()
        (destination / "source").write_text(source)
        (destination / "trust_remote_code").write_text(str(trust_remote_code))

    def resolve_checkpoint_path(destination):
        assert (destination / "source").is_file()
        return destination

    bridge = ModuleType("megatron.bridge")
    checkpoint_io = ModuleType("megatron.bridge.conversion.checkpoint")
    monkeypatch.setattr(
        bridge, "AutoBridge", SimpleNamespace(import_ckpt=import_ckpt), raising=False
    )
    monkeypatch.setattr(
        checkpoint_io, "resolve_checkpoint_path", resolve_checkpoint_path, raising=False
    )
    monkeypatch.setitem(sys.modules, bridge.__name__, bridge)
    monkeypatch.setitem(sys.modules, checkpoint_io.__name__, checkpoint_io)
    monkeypatch.chdir(tmp_path)

    checkpoint = hf_import.import_hf_checkpoint(
        "synthetic/tiny-model", "native", trust_remote_code=True
    )

    assert checkpoint == tmp_path / "native"
    assert (checkpoint / "source").read_text() == "synthetic/tiny-model"
    assert (checkpoint / "trust_remote_code").read_text() == "True"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the Megatron-LM GPU runtime")
def test_import_persists_native_checkpoint(tmp_path, hf_import):
    # The checkpoint helpers are only present in the Megatron-LM conversion runtime.
    bridge = pytest.importorskip("megatron.bridge")
    checkpoint_io = pytest.importorskip("megatron.bridge.conversion.checkpoint")
    hf_path = create_tiny_llama_dir(
        tmp_path, with_tokenizer=True, num_attention_heads=4, num_hidden_layers=1
    )

    root = hf_import.import_hf_checkpoint(hf_path, tmp_path / "megatron")
    iteration = checkpoint_io.resolve_checkpoint_path(root)
    config, _ = checkpoint_io.load_model_config(iteration)

    assert checkpoint_io.get_hf_source_from_model_config(config)[0] == str(hf_path)
    assert config.restore_modelopt_state is False

    source_tokenizer = AutoTokenizer.from_pretrained(hf_path)
    saved_tokenizer = AutoTokenizer.from_pretrained(iteration / "tokenizer")
    assert saved_tokenizer.get_vocab() == source_tokenizer.get_vocab()
    assert saved_tokenizer.special_tokens_map == source_tokenizer.special_tokens_map

    hf_config = AutoConfig.from_pretrained(hf_path)
    expected = AutoModelForCausalLM.from_pretrained(hf_path).get_input_embeddings().weight
    hf_path.rename(tmp_path / "original_hf")
    with checkpoint_io.temporary_distributed_context():
        (model,) = bridge.AutoBridge.from_hf_config(hf_config).load_megatron_model(
            root, mixed_precision_wrapper=None
        )
    embedding = model.embedding.word_embeddings.weight[: len(saved_tokenizer)]
    torch.testing.assert_close(embedding.cpu(), expected.to(embedding.dtype), rtol=0, atol=0)
