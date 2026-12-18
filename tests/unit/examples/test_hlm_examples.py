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

"""CPU tests for the vLLM-side scripts of the hierarchical LM head example."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

_EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "speculative_decoding" / "hlm"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _EXAMPLE_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dump = _load("dump_draft_hidden_states_vllm")
serving = _load("check_hlm_serving")

MANIFEST = {"num_shards": 2, "seed": 0, "prompts": ["a.jsonl"]}


def test_recorder_never_stages_rows_past_the_cap(tmp_path):
    recorder = dump.Recorder(max_rows=10, device="cpu")
    recorder.record(torch.randn(6, 4))
    recorder.record(torch.randn(6, 4))  # crosses the cap
    recorder.record(torch.randn(6, 4))  # past it
    assert sum(chunk.shape[0] for chunk in recorder.gpu_rows) == 10
    assert recorder.flush(tmp_path / "rows.safetensors") == 10
    assert load_file(tmp_path / "rows.safetensors")["hidden_states"].shape == (10, 4)
    assert recorder.flush(tmp_path / "empty.safetensors") == 0


def test_recorder_keep_fraction_samples_rows():
    recorder = dump.Recorder(keep_fraction=0.5, device="cpu")
    recorder.record(torch.randn(10000, 2))
    assert 4500 < recorder.gpu_count < 5500


def test_rerun_with_fewer_shards_is_refused(tmp_path):
    dump.prepare_output_dir(tmp_path, MANIFEST, 0, overwrite=False)
    (tmp_path / "hidden_s001_b00000.safetensors").touch()
    with pytest.raises(FileExistsError, match="another run layout"):
        dump.prepare_output_dir(tmp_path, {**MANIFEST, "num_shards": 1}, 0, overwrite=True)
    assert (tmp_path / "hidden_s001_b00000.safetensors").exists()


def test_recordings_without_manifest_are_refused(tmp_path):
    (tmp_path / "hidden_s000_b00000.safetensors").touch()
    with pytest.raises(FileExistsError, match="without"):
        dump.prepare_output_dir(tmp_path, MANIFEST, 0, overwrite=True)


def test_overwrite_replaces_only_this_shard(tmp_path):
    dump.prepare_output_dir(tmp_path, MANIFEST, 0, overwrite=False)
    for shard in (0, 1):
        (tmp_path / f"hidden_s{shard:03d}_b00000.safetensors").touch()
    with pytest.raises(FileExistsError, match="--overwrite"):
        dump.prepare_output_dir(tmp_path, MANIFEST, 0, overwrite=False)
    dump.prepare_output_dir(tmp_path, MANIFEST, 0, overwrite=True)
    assert sorted(path.name for path in tmp_path.glob("hidden_*")) == [
        "hidden_s001_b00000.safetensors"
    ]


class _Head:
    num_centroids, centroid_intermediate_top_k = 8, 2

    def forward(self, hidden_states, weight):
        return "logits"

    def get_top_tokens(self, hidden_states, weight):
        return "tokens"


def _probe(head):
    probe = serving.HLMProbe()
    probe.model_runner = SimpleNamespace(
        speculator=SimpleNamespace(model=SimpleNamespace(masked_embedding=head))
    )
    return probe


def test_serving_check_counts_hierarchical_scoring():
    head = _Head()
    probe = _probe(head)
    loaded = probe.hlm_probe_install()
    assert head.get_top_tokens(None, None) == "tokens"
    config = {"num_centroids": 8, "centroid_intermediate_top_k": 2}
    serving.check(loaded, probe.hlm_probe_calls(), config)
    with pytest.raises(RuntimeError, match="does not match"):
        serving.check(loaded, probe.hlm_probe_calls(), {**config, "centroid_intermediate_top_k": 4})


def test_serving_check_rejects_dense_or_idle_head():
    probe = _probe(None)
    with pytest.raises(RuntimeError, match="dense head"):
        serving.check(probe.hlm_probe_install(), probe.hlm_probe_calls(), {})
    probe = _probe(_Head())
    loaded = probe.hlm_probe_install()
    with pytest.raises(RuntimeError, match="never scored"):
        serving.check(loaded, probe.hlm_probe_calls(), dict(loaded))
