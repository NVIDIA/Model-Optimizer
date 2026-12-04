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

"""hf_ptq's generation previews of a model its distribution plan shards.

Each rank previews the first sample of its own calibration shard, so the ranks finish decoding at
different steps; a sharded model's previews keep every rank decoding until all have finished, and
keep ``generate`` from moving a MoE's experts off the backend quantization hooks.
"""

import contextlib
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from _test_utils.torch.transformers_models import get_tiny_tokenizer

from modelopt.torch.utils.distributed import DistributionPlan, set_distribution_plan

_EXAMPLES_DIR = Path(__file__).resolve().parents[3] / "examples" / "hf_ptq"
_CKPT = "/ckpt/model"


@pytest.fixture
def hf_ptq(monkeypatch):
    monkeypatch.syspath_prepend(str(_EXAMPLES_DIR))
    return importlib.import_module("hf_ptq")


class _PreviewModel(torch.nn.Module):
    """A model whose ``generate`` records the kwargs each preview passes it, and how often it entered
    the decode hook that Transformers' ``generate`` enters to switch a MoE's experts."""

    def __init__(self, plan=None):
        super().__init__()
        self.config = SimpleNamespace(is_encoder_decoder=False, model_type="qwen3_moe")
        self.calls = []
        self.switches = 0
        if plan is not None:
            set_distribution_plan(self, plan)

    @contextlib.contextmanager
    def _optimize_model_for_decode(self):
        self.switches += 1
        yield

    def generate(self, input_ids, **kwargs):
        self.calls.append(kwargs)
        with self._optimize_model_for_decode():
            return torch.cat([input_ids, input_ids[:, :1]], dim=1)


_PREVIEW_PLANS = pytest.mark.parametrize(
    ("plan", "lockstep"),
    [
        (None, False),
        (DistributionPlan(4), False),
        (DistributionPlan(4, ep_size=4), True),
        (DistributionPlan(4, dense="fsdp"), True),
        (DistributionPlan(1, dense="fsdp"), False),
    ],
    ids=["single_process", "replicated", "expert_parallel", "fsdp2", "one_rank_fsdp2"],
)


@_PREVIEW_PLANS
def test_a_sharded_model_previews_in_lockstep(hf_ptq, monkeypatch, plan, lockstep):
    """Each rank previews its own calibration shard's first sample, so the ranks finish decoding at
    different steps. A sharded model runs a collective in every forward, and a rank that stopped
    early left the others blocked in it: Qwen3-30B-A3B NVFP4 at EP4 hung in the post-PTQ preview.
    Both previews keep every rank of a sharded model decoding until all have finished."""
    model = _PreviewModel(plan)
    loader = [{"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3)}]
    args = SimpleNamespace(
        specdec_offline_dataset=None,
        skip_generate=False,
        verbose=False,
        local_checkpoint_path=_CKPT,
        trust_remote_code=False,
    )
    monkeypatch.setattr(hf_ptq, "export_quantized", lambda *args, **kwargs: None)

    ids, mask, before = hf_ptq.pre_quantize(args, model, "qwen3_moe", None, loader, False)
    hf_ptq.post_quantize(
        args,
        model,
        model,
        "qwen3_moe",
        get_tiny_tokenizer(),
        None,
        ids,
        mask,
        before,
        False,
        None,
        loader,
    )

    synced = [call.get("synced_gpus", False) for call in model.calls]
    assert synced == [lockstep, lockstep]  # before and after quantization
    assert model.switches == 0  # neither preview lets generate move the experts off their backend
