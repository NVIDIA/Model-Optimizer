# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Test attention sparsity example script."""

import runpy
import sys

import pytest
import transformers
from _test_utils.examples.run_command import MODELOPT_ROOT, extend_cmd_parts, run_example_command

from modelopt.torch.utils import memory_monitor

_HF_SA = MODELOPT_ROOT / "examples/llm_sparsity/attention_sparsity/hf_sa.py"


def run_attention_sparsity_command(*, model: str, method: str = "skip_softmax_calib", **kwargs):
    """Run attention sparsity example script.

    Args:
        model: Path to model
        method: Sparse attention method (corresponds to --sparse_attn arg)
        **kwargs: Additional arguments to pass to the script
    """
    kwargs.update(
        {
            "model_name_or_path": model,
            "sparse_attn": method,
        }
    )
    kwargs.setdefault("seq_len", 128)
    kwargs.setdefault("max_new_tokens", 16)

    cmd_parts = extend_cmd_parts(["python", "hf_sa.py"], **kwargs)
    run_example_command(cmd_parts, "llm_sparsity/attention_sparsity")


@pytest.mark.parametrize("method", ["skip_softmax_calib"])
def test_attention_sparsity(tiny_llama_path, tmp_path, method):
    """Test sparse attention with TinyLlama (with and without calibration)."""
    run_attention_sparsity_command(
        model=tiny_llama_path,
        method=method,
        seq_len=128,
        max_new_tokens=10,
    )


class _TokenizerLoadReachedError(Exception):
    """Stops hf_sa.py at its tokenizer load, the second of its two loads."""


@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_trust_remote_code_reaches_both_loaders(monkeypatch, tmp_path, trust_remote_code):
    """The checkpoint's own code stays off unless --trust_remote_code is given, for both loads.

    Runs the script's real command line in-process up to its loads, which are stubbed: nothing is
    downloaded or loaded, and tmp_path stands in for the checkpoint directory.
    """
    trusted = {}

    def load_model(path, **kwargs):
        trusted["model"] = kwargs.get("trust_remote_code", False)  # Transformers' default

    def load_tokenizer(path, **kwargs):
        trusted["tokenizer"] = kwargs.get("trust_remote_code", False)
        raise _TokenizerLoadReachedError

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load_model)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load_tokenizer)
    # Its sampling thread would outlive the test.
    monkeypatch.setattr(memory_monitor, "launch_memory_monitor", lambda: None)
    flags = ["--trust_remote_code"] if trust_remote_code else []
    monkeypatch.setattr(sys, "argv", ["hf_sa.py", "--model_name_or_path", str(tmp_path), *flags])

    with pytest.raises(_TokenizerLoadReachedError):
        runpy.run_path(str(_HF_SA), run_name="__main__")
    assert trusted == {"model": trust_remote_code, "tokenizer": trust_remote_code}
