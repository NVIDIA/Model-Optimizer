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

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from _test_utils.torch.transformers_models import create_tiny_llama_dir
from transformers import AutoModelForCausalLM, AutoTokenizer

_SCRIPT = (
    Path(__file__).parents[3]
    / "examples/windows/accuracy_benchmark/kl_divergence_metrics/compute_kl_divergence.py"
)
_SPEC = importlib.util.spec_from_file_location("compute_kl_divergence", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
compute_kl_divergence = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(compute_kl_divergence)

_TEXT = "The quick brown fox jumps over the lazy dog. " * 8


@pytest.mark.parametrize("save_output", [True, False])
def test_reports_kl_divergence(tmp_path, monkeypatch, capsys, save_output):
    ref_dir = create_tiny_llama_dir(tmp_path / "ref", with_tokenizer=True)
    tar_dir = create_tiny_llama_dir(tmp_path / "tar", with_tokenizer=True)
    ref = AutoModelForCausalLM.from_pretrained(ref_dir, dtype=torch.float32)
    tar = AutoModelForCausalLM.from_pretrained(tar_dir, dtype=torch.float32)
    with torch.no_grad():
        tar.lm_head.weight.add_(0.1 * torch.randn_like(tar.lm_head.weight))
        tar.save_pretrained(tar_dir)
        input_ids = AutoTokenizer.from_pretrained(ref_dir)(_TEXT, return_tensors="pt").input_ids
        ref_log_probs, tar_log_probs = (m(input_ids).logits[0].log_softmax(-1) for m in (ref, tar))
    expected = F.kl_div(tar_log_probs, ref_log_probs, reduction="batchmean", log_target=True).item()

    output = tmp_path / "results.json"
    argv = ["compute_kl_divergence.py", "--device", "cpu"]
    argv += ["--model1", str(ref_dir), "--model1_type", "hf"]
    argv += ["--model2", str(tar_dir), "--model2_type", "hf"]
    if save_output:
        argv += ["--output", str(output)]
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(compute_kl_divergence, "get_wikitext2", lambda: _TEXT)

    assert compute_kl_divergence.main() == 0
    if save_output:
        reported = json.loads(output.read_text())["kl_divergence"]["average"]
    else:
        reported = float(capsys.readouterr().out.split("Average KL divergence:")[-1].split()[0])
    assert reported == pytest.approx(expected, rel=1e-3)
