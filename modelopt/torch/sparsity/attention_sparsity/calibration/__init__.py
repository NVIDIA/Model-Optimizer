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

"""Calibration framework for sparse attention methods."""

from .calibrate import calibrate_sparse_attention
from .calibrator import DynamicThresholdCalibrator
from .checkpoint_manifest import (
    CHECKPOINT_MANIFEST_NAME,
    CheckpointManifestError,
    StableFileSnapshot,
    VerifiedCheckpointManifest,
    create_checkpoint_manifest,
    read_stable_file_snapshot,
    stable_file_sha256,
    verify_checkpoint_manifest,
)
from .mask_reuse import (
    AnchorLayerStats,
    MaskReuseCalibrationError,
    canonical_prefill_threshold_scale_factor,
)
from .mask_reuse_accuracy import protect_mask_reuse, refit_mask_reuse_for_accuracy
from .mask_reuse_benchmark import assess_mask_reuse_benchmark_gates, summarize_mask_reuse_accuracy
from .mask_reuse_compact import (
    CompactMaskReuseCapture,
    CompactMaskReuseCaptureSource,
    calibrate_compact_mask_reuse_policy,
    load_compact_mask_reuse_captures,
)
from .mask_reuse_solver import (
    MaskReuseAllocationPause,
    MaskReuseSolverConfig,
    MaskReuseSolverError,
    MaskReuseSolverFailure,
)
from .mask_reuse_topology import (
    TopologyDiscoveryCapture,
    TopologyDiscoveryCaptureSource,
    calibrate_mask_reuse_topology,
    load_topology_discovery_captures,
)
from .ruler_dataset import RulerDatasetBuilder

__all__ = [
    "CHECKPOINT_MANIFEST_NAME",
    "AnchorLayerStats",
    "CheckpointManifestError",
    "CompactMaskReuseCapture",
    "CompactMaskReuseCaptureSource",
    "DynamicThresholdCalibrator",
    "MaskReuseAllocationPause",
    "MaskReuseCalibrationError",
    "MaskReuseSolverConfig",
    "MaskReuseSolverError",
    "MaskReuseSolverFailure",
    "RulerDatasetBuilder",
    "StableFileSnapshot",
    "TopologyDiscoveryCapture",
    "TopologyDiscoveryCaptureSource",
    "VerifiedCheckpointManifest",
    "assess_mask_reuse_benchmark_gates",
    "calibrate_compact_mask_reuse_policy",
    "calibrate_mask_reuse_topology",
    "calibrate_sparse_attention",
    "canonical_prefill_threshold_scale_factor",
    "create_checkpoint_manifest",
    "load_compact_mask_reuse_captures",
    "load_topology_discovery_captures",
    "protect_mask_reuse",
    "read_stable_file_snapshot",
    "refit_mask_reuse_for_accuracy",
    "stable_file_sha256",
    "summarize_mask_reuse_accuracy",
    "verify_checkpoint_manifest",
]
