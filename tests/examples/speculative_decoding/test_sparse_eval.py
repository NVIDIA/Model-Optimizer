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
"""A held-out sparse-policy split is scored by the speculative-decoding trainer."""

import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")

import modelopt.torch.speculative as mtsp

_EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "speculative_decoding"
VOCAB, TOPK = 64, 8


@pytest.fixture(scope="module")
def eagle_utils():
    sys.path.insert(0, str(_EXAMPLE_DIR))
    try:
        import eagle_utils

        return eagle_utils
    finally:
        sys.path.pop(0)


def _write_records(path, n):
    torch.manual_seed(0)
    with gzip.open(path, "wt") as f:
        for i in range(n):
            f.write(
                json.dumps(
                    {
                        "id": f"r{i}",
                        "prompt_ids": torch.randint(0, VOCAB, (3,)).tolist(),
                        "gen_ids": torch.randint(0, VOCAB, (4,)).tolist(),
                        "topk_tok": torch.randint(0, VOCAB, (4, TOPK)).tolist(),
                        "topk_lp": torch.randn(4, TOPK).log_softmax(-1).tolist(),
                    }
                )
                + "\n"
            )


def test_trainer_logs_eval_loss_on_the_held_out_split(eagle_utils, tmp_path):
    _write_records(tmp_path / "s.jsonl.gz", n=40)
    data_args = SimpleNamespace(
        mode="sparse",
        sparse_data_path=str(tmp_path),
        sparse_cache_dir=str(tmp_path / "cache"),
        sparse_source_weights=None,
        sample_size=-1,
        vlm_processor=None,
        sparse_eval_fraction=0.25,
    )
    data_module = eagle_utils.make_speculative_data_module(None, data_args, train_len=16)
    assert len(data_module["eval_dataset"]) == 10

    cfg = transformers.LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = transformers.LlamaForCausalLM(cfg)
    mtsp.convert(model, [("external", {"external_loss": "tvd_ce"})])
    trainer = eagle_utils.EagleTrainerWithAccLog(
        model=model,
        args=transformers.TrainingArguments(
            output_dir=str(tmp_path / "out"),
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            max_steps=2,
            eval_strategy="steps",
            eval_steps=2,
            prediction_loss_only=True,
            save_strategy="no",
            report_to="none",
            use_cpu=True,
        ),
        **data_module,
    )
    trainer.can_return_loss = True  # as main.py sets it
    trainer.train()

    evals = [h["eval_loss"] for h in trainer.state.log_history if "eval_loss" in h]
    assert len(evals) == 1 and evals[0] > 0
    # eval batches must not be folded into the logged training accuracy
    assert len(trainer.state.training_accs) == 2
