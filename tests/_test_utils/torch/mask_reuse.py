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

"""Independent exhaustive checks for the PR-stack review's wrong-result cases."""

import json
import math
from hashlib import sha256

from modelopt.torch.sparsity.attention_sparsity.calibration.checkpoint_manifest import (
    create_checkpoint_manifest,
)

FIT = {
    "formula": "a * exp(b * target_sparsity)",
    "prefill": {"a": 1.0, "b": 1.0, "min_observed_sparsity": 0.4, "max_observed_sparsity": 0.8},
}


def checkpoint(tmp_path, layers=3, heads=2, *, layer_types=None):
    root = tmp_path / "checkpoint"
    root.mkdir(parents=True)
    config = {"num_hidden_layers": layers, "num_attention_heads": heads}
    if layer_types is not None:
        config["layer_types"] = layer_types
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors").write_bytes(b"synthetic")
    return create_checkpoint_manifest(root, model="test-model")


def _invocation(split, prompt_id, target, checkpoint_sha256):
    threshold_log2 = target * math.log2(math.e) - math.log2(256)
    return {
        "capture_schema_version": 2,
        "model": "test-model",
        "checkpoint_manifest_sha256": checkpoint_sha256,
        "split": split,
        "partition": "development" if split == "calibration" else "outer_test",
        "inner_fold": 0 if split == "calibration" else None,
        "prompt_id": prompt_id,
        "source": f"dataset/{split}",
        "source_group_sha256": sha256(f"group/{prompt_id}".encode()).hexdigest(),
        "source_capture_sha256": sha256(prompt_id.encode()).hexdigest(),
        "min_kv_tokens": 129,
        "max_kv_tokens": 512,
        "target_sparsity_hex": target.hex(),
        "sample_length": 256,
        "threshold_log2_hex": threshold_log2.hex(),
        "threshold_lambda_hex": (2.0**threshold_log2).hex(),
        "expected_geometry": {"q_tokens": 256, "kv_tokens": 256, "q_start_tokens": 0},
    }


def write_records(path, rows):
    path.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows)
    )
    return sha256(path.read_bytes()).hexdigest()


def compact_record(split, prompt_id, target, checkpoint_sha256):
    if target == 0.5:
        retained = [2, 3]
        anchor_dropped = [0.005, 0.005]
        matrix = [[0.001, 0.001], [0.001, 0.001]]
    else:
        retained = [1, 2]
        anchor_dropped = [0.02, 0.02]
        matrix = (
            [[0.01, 0.03], [0.04, 0.01]]
            if split == "calibration"
            else [[0.015, 0.05], [0.05, 0.015]]
        )
    request = _invocation(split, prompt_id, target, checkpoint_sha256)
    return {
        "compact_capture_schema_version": 1,
        "invocation": request,
        "geometry": request["expected_geometry"],
        "global_num_heads": 2,
        "eligible_tiles": 3,
        "anchor_stats_by_layer": {
            "0": {"retained_tiles": retained, "dropped_mass": anchor_dropped}
        },
        "consumer_layers": {"1": {"anchor_layer": 0, "dropped_mass": matrix}},
    }


def discovery_record(split, prompt_id, target, checkpoint_sha256, *, hostile_heldout=False):

    mass = 0.005 if target == 0.5 else 0.01
    anchors = {}
    consumers = {}
    for layer in range(4):
        kept = (2 if target == 0.5 else 1) + layer % 2
        anchors[str(layer)] = {"retained_tiles": [kept] * 2, "dropped_mass": [mass] * 2}
        if layer:
            consumers[str(layer)] = {
                str(donor): {
                    "dropped_mass": [
                        [mass if (donor, layer) in {(0, 1), (2, 3)} else 0.05] * 2 for _ in range(2)
                    ]
                }
                for donor in range(layer)
            }
    if split == "heldout" and hostile_heldout:
        for consumer, donor in (("1", "0"), ("3", "2")):
            consumers[consumer][donor]["dropped_mass"] = [[0.9] * 2 for _ in range(2)]
    request = _invocation(split, prompt_id, target, checkpoint_sha256)
    return {
        "topology_discovery_capture_schema_version": 1,
        "invocation": request,
        "geometry": request["expected_geometry"],
        "global_num_heads": 2,
        "eligible_tiles": 3,
        "attention_layers": [0, 1, 2, 3],
        "max_reuse_span": 3,
        "anchor_stats_by_layer": anchors,
        "consumer_candidates_by_layer": consumers,
    }


def records(builder, digest, *, targets=(0.5, 0.7), **kwargs):
    return [
        builder(split, prompt, target, digest, **kwargs)
        for split, prompt in (("calibration", "cal-0"), ("heldout", "held-0"))
        for target in targets
    ]
