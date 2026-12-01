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
"""Which exporter export_quantized_megatron_to_hf.py picks, alike on every rank."""

import argparse
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from _test_utils.torch.distributed.utils import spawn_multiprocess_job

_EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "megatron_bridge"


def _export_script():
    if str(_EXAMPLE_DIR) not in sys.path:
        sys.path.insert(0, str(_EXAMPLE_DIR))
    return importlib.import_module("export_quantized_megatron_to_hf")


def _args(**kwargs):
    defaults = {"modelopt_megatron_exporter": False, "export_extra_modules": False}
    return argparse.Namespace(**{**defaults, "tp_size": 1, "pp_size": 1, **kwargs})


class _Bridge:
    def save_hf_pretrained_modelopt(self, *args, **kwargs):
        raise AssertionError("not reached")


def _one_rank_lacks_the_writer(rank, size):
    export = _export_script()
    import megatron.bridge.models.conversion.modelopt_utils as modelopt_utils

    bridge = _Bridge() if rank == 0 else SimpleNamespace()
    with patch.object(
        modelopt_utils,
        "check_exportable_quantizers",
        side_effect=AssertionError("entered Megatron-Bridge's preflight"),
    ):
        assert not export.use_bridge_export(bridge, [torch.nn.Linear(4, 4)], _args(), False)


@pytest.mark.timeout(120)
def test_a_rank_without_the_bridge_writer_sends_every_rank_to_modelopt():
    """Rank 1 lacks Megatron-Bridge's writer: both ranks fall back, and neither enters its preflight."""
    spawn_multiprocess_job(2, _one_rank_lacks_the_writer)


def test_a_forced_modelopt_export_of_an_iq_checkpoint_needs_tp_and_pp_1():
    export = _export_script()
    args = _args(modelopt_megatron_exporter=True, tp_size=2, pp_size=2)
    with (
        patch.object(export, "uses_iq_quantization", return_value=True),
        pytest.raises(ValueError, match="--tp_size 1 --pp_size 1"),
    ):
        export.use_bridge_export(_Bridge(), [torch.nn.Linear(4, 4)], args, False)
