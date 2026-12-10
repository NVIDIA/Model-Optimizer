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

"""Shared metadata-reference lifetime around a collective Bridge export."""

import copy
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as torch_dist
from safetensors.torch import save_file

from modelopt.torch.utils.plugins import mbridge_fakequant


class _ReferenceBridge:
    failure_rank = None
    reference_path = None

    def __init__(self, path, config):
        self.hf_pretrained = SimpleNamespace(
            model_name_or_path=str(path), config=config, trust_remote_code=False
        )

    @classmethod
    def from_hf_pretrained(cls, path, *, trust_remote_code, local_files_only):
        assert local_files_only and not trust_remote_code
        cls.reference_path = Path(path)
        if torch_dist.get_rank() == cls.failure_rank:
            raise RuntimeError("Reference factory failed")
        return cls(path, json.loads((Path(path) / "config.json").read_text()))


def _reference_lifetime(source, output, case, rank, size):
    config = json.loads((source / "config.json").read_text())
    original = _ReferenceBridge(source, config)
    original_state = copy.deepcopy(config)
    source_files = {p.name: p.read_bytes() for p in source.iterdir()}
    entered = False
    with (
        patch.object(_ReferenceBridge, "failure_rank", 1 if case == "peer-error" else None),
        patch.object(_ReferenceBridge, "reference_path", None),
        patch.object(
            mbridge_fakequant.dist, "barrier", wraps=mbridge_fakequant.dist.barrier
        ) as barrier,
    ):
        try:
            with mbridge_fakequant.floating_hf_reference(original, output) as floating:
                entered = True
                assert floating is not original
                reference = Path(floating.hf_pretrained.model_name_or_path)
                assert reference.is_dir() and reference.stat().st_mode & 0o777 == 0o700
                assert not list(reference.rglob("*.safetensors"))
                assert not list(reference.rglob("*.bin"))
                assert floating.hf_pretrained.config["num_nextn_predict_layers"] == 0
                assert floating.hf_pretrained.config["expert_dtype"] == "bf16"
                assert "quantization_config" not in floating.hf_pretrained.config
                keys = json.loads((reference / "model.safetensors.index.json").read_text())[
                    "weight_map"
                ]
                assert set(keys) == {
                    "layers.0.ffn.experts.0.w2.weight",
                    "layers.0.attn.weight",
                    "layers.0.attn.scale",
                    "layers.0.hc_ffn_scale",
                    "layers.0.ffn.gate.tid2eid",
                    "mtp.0.e_proj.weight",
                }
                if case == "body-error":
                    raise RuntimeError("Exporter failed")
        except (ValueError, RuntimeError):
            if case == "success":
                raise
        else:
            assert case == "success"
        reference = _ReferenceBridge.reference_path
        if case == "success":
            assert entered and reference is not None and not reference.exists()
        else:
            barrier.assert_not_called()
            assert entered == (case == "body-error")
            if reference is not None:
                assert reference.is_dir()  # Abort evidence remains; cleanup collectives could hang.
    assert original.hf_pretrained.config == original_state
    assert {p.name: p.read_bytes() for p in source.iterdir()} == source_files
    assert not output.exists()


@pytest.mark.parametrize(
    "case", ["success", "unsafe-shard", "packed-index", "peer-error", "body-error"]
)
def test_floating_reference_is_shared_and_preserves_sources(cpu_dist_workers, tmp_path, case):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v4",
                "dtype": "bfloat16",
                "expert_dtype": "fp4",
                "quantization_config": {"quant_method": "fp8"},
                "num_nextn_predict_layers": 0,
            }
        )
    )
    keys = dict.fromkeys(
        (
            "layers.0.ffn.experts.0.w2.weight",
            "layers.0.ffn.experts.0.w2.scale",
            "layers.0.attn.weight",
            "layers.0.attn.scale",
            "layers.0.hc_ffn_scale",
            "layers.0.ffn.gate.tid2eid",
            "mtp.0.e_proj.weight",
        ),
        "model.safetensors",
    )
    if case == "unsafe-shard":
        keys["layers.0.ffn.experts.0.w2.weight"] = "../outside.safetensors"
    if case == "packed-index":
        keys["layers.0.ffn.experts.0.qweight"] = "model.safetensors"
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": keys}))
    tensors = {name: torch.ones(1) for name in keys}
    tensors["layers.0.ffn.experts.0.w2.weight"] = torch.zeros((2, 128), dtype=torch.uint8)
    save_file(tensors, source / "model.safetensors")
    (source / "pytorch_model.bin").write_bytes(b"Legacy tensor payload must not be copied")
    cpu_dist_workers.run(partial(_reference_lifetime, source, tmp_path / "export", case))
