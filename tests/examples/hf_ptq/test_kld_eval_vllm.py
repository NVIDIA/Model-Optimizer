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

import json
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _test_utils.torch.transformers_models import create_tiny_qwen3_dir
from packaging.version import Version
from transformers import AutoTokenizer

_HF_PTQ_DIR = Path(__file__).resolve().parents[3] / "examples" / "hf_ptq"
if str(_HF_PTQ_DIR) not in sys.path:
    sys.path.insert(0, str(_HF_PTQ_DIR))

import kld_eval
import kld_eval_vllm


def _dataset(tmp_path, rows=4):
    path = tmp_path / "prompts"
    path.mkdir()
    with open(path / "test.jsonl", "w") as f:
        f.writelines(
            json.dumps({"messages": [{"role": "user", "content": f"Count to {i}."}]}) + "\n"
            for i in range(rows)
        )
    return str(path)


def _args(base, quantized, dataset):
    return kld_eval_vllm.parse_args(
        [
            *("--base_ckpt_path", str(base), "--quantized_ckpt_path", str(quantized)),
            *("--kld_dataset", dataset, "--kld_num_examples", "4", "--kld_max_new_tokens", "8"),
        ]
    )


def test_prompts_refuse_another_tokenizer_and_a_context_without_room_to_score(tmp_path):
    base = create_tiny_qwen3_dir(tmp_path, with_tokenizer=True, max_position_embeddings=64)
    dataset = _dataset(tmp_path)

    prompts, max_model_len = kld_eval_vllm.load_prompts(_args(base, base, dataset))
    assert len(prompts) == 4
    # The scoring pass generates one token after the longest prompt and a full continuation.
    needed = max(map(len, prompts)) + 8 + 1
    assert max_model_len == needed

    quantized = tmp_path / "quantized"
    shutil.copytree(base, quantized)
    config = json.loads((quantized / "config.json").read_text())
    config["max_position_embeddings"] = needed
    (quantized / "config.json").write_text(json.dumps(config))
    assert kld_eval_vllm.load_prompts(_args(base, quantized, dataset))[1] == needed
    config["max_position_embeddings"] = needed - 1
    (quantized / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="exceeds the model's context"):
        kld_eval_vllm.load_prompts(_args(base, quantized, dataset))

    shutil.rmtree(quantized)
    shutil.copytree(base, quantized)
    # Same size and same prompt ids, but two tokens no prompt uses trade ids.
    spec = json.loads((quantized / "tokenizer.json").read_text())
    vocab = spec["model"]["vocab"]
    a, b = sorted(vocab, key=vocab.get)[-2:]
    assert {vocab[a], vocab[b]}.isdisjoint(token for prompt in prompts for token in prompt)
    vocab[a], vocab[b] = vocab[b], vocab[a]
    (quantized / "tokenizer.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="tokenizer differs"):
        kld_eval_vllm.load_prompts(_args(base, quantized, dataset))


def test_conditional_kl_ignores_probability_moved_outside_the_top_k():
    log_p = torch.log_softmax(torch.tensor([[2.0, 1.0, 0.0]]), dim=-1)
    # vLLM's full-vocabulary log-probabilities, with most of the mass moved to a fourth token.
    log_q = torch.log_softmax(torch.tensor([[2.0, 1.0, 0.0, 5.0]]), dim=-1)[:, :3]

    assert kld_eval.conditional_kl(log_p, log_q).item() == pytest.approx(0.0, abs=1e-6)
    assert kld_eval.conditional_kl(log_p, log_q.flip(-1)).item() > 0.1


def test_top_k_rows_skip_the_prompt_token_vllm_puts_first():
    # FlatLogprobs layout: row 0 is empty, then each row is [prompt token, top-1, ..., top-k].
    flat = SimpleNamespace(
        start_indices=[0, 0, 3],
        end_indices=[0, 3, 6],
        token_ids=[7, 7, 5, 9, 2, 4],
        logprobs=[-0.1, -0.1, -2.0, -3.0, -0.5, -0.9],
    )
    ids, values = kld_eval_vllm.top_k_rows(flat, [1, 2], 2)
    np.testing.assert_array_equal(ids, [[7, 5], [2, 4]])
    np.testing.assert_allclose(values, [[-0.1, -2.0], [-0.5, -0.9]])

    with pytest.raises(RuntimeError, match="not 3"):
        kld_eval_vllm.top_k_rows(flat, [1], 3)


@pytest.mark.parametrize(
    ("config", "hf_quant_config", "declared"),
    [
        ({"kv_cache_scheme": {"type": "float", "num_bits": 8, "dynamic": False}}, None, "FP8"),
        ({"kv_cache_scheme": "NVFP4"}, None, "NVFP4"),
        ({"quant_algo": "NVFP4"}, {"quantization": {"kv_cache_quant_algo": "FP8"}}, None),
        (None, {"quantization": {"kv_cache_quant_algo": "FP8"}}, "FP8"),
        (None, None, None),
    ],
)
def test_declared_kv_cache_is_read_where_vllm_reads_it(tmp_path, config, hf_quant_config, declared):
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": config}))
    if hf_quant_config is not None:
        (tmp_path / "hf_quant_config.json").write_text(json.dumps(hf_quant_config))
    assert kld_eval_vllm.declared_kv_cache(str(tmp_path)) == declared


@pytest.mark.parametrize(("served", "dropped"), [("fp8", False), ("auto", True)])
def test_kv_cache_report_warns_only_when_vllm_drops_the_declared_quantization(
    tmp_path, capsys, served, dropped
):
    fp8 = {"kv_cache_scheme": {"type": "float", "num_bits": 8, "dynamic": False}}
    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": fp8}))
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=served),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )
    # Unit scales, as the exporter writes for fp8_cast and for any FP8 scale below 1.
    llm = SimpleNamespace(
        llm_engine=SimpleNamespace(vllm_config=config),
        collective_rpc=lambda method: [[(1.0, 1.0), (1.0, 1.0)]],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kld_eval_vllm._report_kv_cache(llm, str(tmp_path))
    assert bool(caught) == dropped
    assert ("K/V scales from 1 to 1" in capsys.readouterr().out) != dropped


def _score(base, quantized, dataset):
    command = [sys.executable, "kld_eval_vllm.py", "--base_ckpt_path", str(base)]
    command += ["--quantized_ckpt_path", str(quantized), "--kld_dataset", dataset]
    command += ["--kld_num_examples", "4", "--kld_max_new_tokens", "16", "--kld_top_k", "16"]
    result = subprocess.run(command, cwd=_HF_PTQ_DIR, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return float(re.search(r"Conditional top-k KL: (\S+) nats", result.stdout).group(1))


@pytest.mark.usefixtures("exclusive_gpu")
def test_kld_is_zero_against_itself_and_positive_against_a_changed_checkpoint(tmp_path):
    vllm = pytest.importorskip("vllm")
    if Version(vllm.__version__).release < kld_eval_vllm.MIN_VLLM_VERSION.release:
        pytest.skip(f"needs vLLM {kld_eval_vllm.MIN_VLLM_VERSION} or later")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    base, model = create_tiny_qwen3_dir(
        tmp_path, with_tokenizer=True, return_model=True, max_position_embeddings=256
    )
    dataset = _dataset(tmp_path)

    changed = tmp_path / "changed"
    with torch.no_grad():
        model.lm_head.weight.add_(0.5 * torch.randn_like(model.lm_head.weight))
    model.save_pretrained(changed)
    AutoTokenizer.from_pretrained(base).save_pretrained(changed)

    assert _score(base, base, dataset) == pytest.approx(0.0, abs=1e-4)
    assert _score(base, changed, dataset) > 1e-3
