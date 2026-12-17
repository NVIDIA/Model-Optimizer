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

"""Tests for development-only mask-reuse topology discovery."""

import pytest
from _test_utils.torch.mask_reuse import discovery_record, write_records

import modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_topology as topology
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse import (
    MaskReuseCalibrationError,
)


def test_discovery_reader_rejects_missing_candidate_edge(tmp_path):
    path = tmp_path / "topology.jsonl"
    row = discovery_record("calibration", "cal-0", 0.5, "a" * 64)
    write_records(path, [row])
    source = topology.load_topology_discovery_captures(path)
    assert next(iter(source)).attention_layers == (0, 1, 2, 3)
    del row["consumer_candidates_by_layer"]["3"]["1"]
    write_records(path, [row])
    with pytest.raises(MaskReuseCalibrationError):
        list(source)
