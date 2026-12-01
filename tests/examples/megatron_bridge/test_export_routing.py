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
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from _test_utils.examples.megatron_example_runner import _load_example_module
from _test_utils.torch.distributed.utils import spawn_multiprocess_job

import modelopt.torch.quantization as mtq


def _export_script():
    return _load_example_module("export_quantized_megatron_to_hf.py", "megatron_bridge")


def _args(**kwargs):
    defaults = {"modelopt_megatron_exporter": False, "export_extra_modules": False}
    return argparse.Namespace(**{**defaults, "tp_size": 1, "pp_size": 1, **kwargs})


class _Bridge:
    def save_hf_pretrained_modelopt(self, *args, **kwargs):
        raise AssertionError("not reached")


def _int8_weight_only_linear():
    linear = torch.nn.Linear(16, 16)
    mtq.quantize(linear, mtq.INT8_WEIGHT_ONLY_CFG, lambda m: m(torch.randn(2, 16)))
    return linear


def _rank_1_only(case, rank, size):
    export = _export_script()
    # Imported in the worker, so the pytest process never loads Megatron-Bridge.
    import megatron.bridge.models.conversion.modelopt_utils as modelopt_utils

    bridge, model = _Bridge(), torch.nn.Linear(4, 4)
    if rank == 1 and case == "no_writer":
        bridge = SimpleNamespace()
    if case == "unexportable_weight":
        # On every rank: calibration syncs ranges across ranks. Only rank 1 then holds it.
        int8_weight_only = _int8_weight_only_linear()  # a format Bridge's writer can't pack
        model = int8_weight_only if rank == 1 else model
    with patch.object(
        modelopt_utils,
        "check_exportable_quantizers",
        side_effect=AssertionError("entered Megatron-Bridge's preflight"),
    ):
        assert not export.use_bridge_export(bridge, [model], _args(), False)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("case", ["no_writer", "unexportable_weight"])
def test_one_rank_without_bridge_support_sends_every_rank_to_modelopt(case):
    """Rank 1 alone lacks Bridge support: every rank falls back before Bridge's preflight.

    Rank 1 lacks Megatron-Bridge's writer, or holds a weight it can't pack (INT8 weight-only).
    """
    spawn_multiprocess_job(2, partial(_rank_1_only, case))


def test_a_forced_modelopt_export_of_an_iq_checkpoint_needs_tp_and_pp_1():
    export = _export_script()
    args = _args(modelopt_megatron_exporter=True, tp_size=2, pp_size=2)
    with (
        patch.object(export, "uses_iq_quantization", return_value=True),
        pytest.raises(ValueError, match="--tp_size 1 --pp_size 1"),
    ):
        export.use_bridge_export(_Bridge(), [torch.nn.Linear(4, 4)], args, False)


def test_a_bridge_that_post_processes_exported_weights_falls_back_to_modelopt():
    """Megatron-Bridge rejects such bridges (e.g. Nemotron 3.5 Super VL's) only once exporting."""
    export = _export_script()

    class _PostProcessing:
        def postprocess_hf_export_weights(self, path):
            pass

    bridge = _Bridge()
    bridge._model_bridge = _PostProcessing()
    with patch.object(export, "unexportable_weight", return_value=None):
        assert not export.use_bridge_export(bridge, [torch.nn.Linear(4, 4)], _args(), False)
