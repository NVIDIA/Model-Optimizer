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

"""CPU tests for the Megatron exporter's cross-rank export preflight."""

import torch

from modelopt.torch.export.unified_export_megatron import GPTModelExporter
from modelopt.torch.quantization.config import QuantizerAttributeConfig
from modelopt.torch.quantization.nn import TensorQuantizer


def _agree_on_an_unquantized_writer(rank, size):
    linear = torch.nn.Linear(16, 16, bias=False)
    if rank == 0:
        linear.weight_quantizer = TensorQuantizer(QuantizerAttributeConfig(num_bits=(4, 3)))
    exporter = object.__new__(GPTModelExporter)
    exporter.model = torch.nn.Module()
    exporter.model.decoder = torch.nn.Sequential(linear)
    exporter.rules = {}

    # The last rank writes the config but holds no quantized layer; every rank must know.
    assert exporter._gather_quantization_formats(is_writer_rank=rank == size - 1) == (
        None,
        ["fp8"],
        [],
        True,
    )


def test_preflight_agrees_over_gloo_without_cuda(cpu_dist_workers):
    """The export preflight's metadata exchange runs on a CPU / Gloo process group."""
    cpu_dist_workers.run(_agree_on_an_unquantized_writer)
