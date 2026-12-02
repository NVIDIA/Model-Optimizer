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

"""Unit tests for calibrate-once sensitivity probes (``QdqProbeBuilder`` and ``score``)."""

from __future__ import annotations

import os
import sys

import numpy as np
import onnx
import pytest
from _test_utils.onnx.quantization.sensitivity.models import (
    SYNTHETIC_OP_SCOPE,
    build_conv_mm_ln_onnx,
    deterministic_calibration,
)
from onnx import TensorProto, helper, numpy_helper

from modelopt.onnx.quantization.sensitivity.qdq_probe import QdqProbeBuilder
from modelopt.onnx.quantization.sensitivity.score import score


def _qdq(src: str, prefix: str) -> list[onnx.NodeProto]:
    return [
        helper.make_node("QuantizeLinear", [src, "s", "zp"], [f"{prefix}_q"], name=f"{prefix}_Q"),
        helper.make_node(
            "DequantizeLinear", [f"{prefix}_q", "s", "zp"], [f"{prefix}_dq"], name=f"{prefix}_DQ"
        ),
    ]


def _toy_qdq_model() -> onnx.ModelProto:
    """x -> QDQ -> {add_1, add_2}; w -> QDQ -> Transpose -> add_3; DQ-only int8 -> add_4."""
    nodes = [
        *_qdq("x", "x"),
        helper.make_node("Add", ["x_dq", "x_dq"], ["a1"], name="add_1"),
        helper.make_node("Add", ["x_dq", "a1"], ["a2"], name="add_2"),
        *_qdq("w", "w"),
        helper.make_node("Transpose", ["w_dq"], ["w_t"], name="w_transpose", perm=[1, 0]),
        helper.make_node("Add", ["a2", "w_t"], ["a3"], name="add_3"),
        helper.make_node("DequantizeLinear", ["w8", "s", "zp"], ["w8_dq"], name="w8_DQ"),
        helper.make_node("Add", ["a3", "w8_dq"], ["y"], name="add_4"),
    ]
    graph = helper.make_graph(
        nodes,
        "toy",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
        initializer=[
            numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "zp"),
            numpy_helper.from_array(np.ones((2, 2), dtype=np.float32), "w"),
            numpy_helper.from_array(np.ones((2, 2), dtype=np.int8), "w8"),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _names(model: onnx.ModelProto) -> set[str]:
    return {n.name for n in model.graph.node}


def _inputs(model: onnx.ModelProto, name: str) -> list[str]:
    return list(next(n for n in model.graph.node if n.name == name).input)


class TestQdqProbeBuilder:
    def test_kept_pair_is_shared_by_all_consumers(self):
        builder = QdqProbeBuilder(_toy_qdq_model(), ["add_1", "add_2", "add_3", "add_4"])
        probe = builder.build(["add_1"])
        assert {"x_Q", "x_DQ"} <= _names(probe)
        assert _inputs(probe, "add_2")[0] == "x_dq"
        assert {"w_Q", "w_DQ"}.isdisjoint(_names(probe))
        assert _inputs(probe, "w_transpose") == ["w"]
        onnx.checker.check_model(probe)

    def test_pair_behind_copy_op_belongs_to_its_target(self):
        builder = QdqProbeBuilder(_toy_qdq_model(), ["add_1", "add_2", "add_3", "add_4"])
        assert builder.owned_keys["add_3"] == {"w"}
        probe = builder.build(["add_3"])
        assert {"w_Q", "w_DQ"} <= _names(probe)
        assert {"x_Q", "x_DQ"}.isdisjoint(_names(probe))
        assert _inputs(probe, "add_1") == ["x", "x"]

    def test_dq_only_initializer_stays_quantized(self):
        builder = QdqProbeBuilder(_toy_qdq_model(), ["add_1", "add_2", "add_3", "add_4"])
        assert builder.fixed_dq_count == 1
        assert not builder.has_qdq(["add_4"])
        assert "w8_DQ" in _names(builder.build(["add_1"]))

    def test_restore_returns_full_graph(self):
        model = _toy_qdq_model()
        before = [n.SerializeToString() for n in model.graph.node]
        builder = QdqProbeBuilder(model, ["add_1", "add_2", "add_3", "add_4"])
        builder.build(["add_3"])
        builder.restore()
        assert [n.SerializeToString() for n in model.graph.node] == before


class TestCalibrateOnceScore:
    @pytest.fixture
    def onnx_path(self, tmp_path):
        path = str(tmp_path / "model.onnx")
        build_conv_mm_ln_onnx(path)
        return path

    def _score(self, onnx_path, **kwargs):
        return score(
            onnx_path,
            deterministic_calibration(8),
            granularity="node",
            calibration_method="max",
            calibration_eps=["cpu"],
            op_types_scope=SYNTHETIC_OP_SCOPE,
            log_level="warning",
            **kwargs,
        )

    def test_matches_per_target_scan(self, onnx_path):
        once = self._score(onnx_path, scan_mode="calibrate_once")
        per_target = self._score(onnx_path, scan_mode="per_target")
        assert once["scan_mode"] == "calibrate_once"
        assert set(once["scores"]) == set(per_target["scores"])
        for name, value in per_target["scores"].items():
            assert once["scores"][name] == pytest.approx(value, rel=1e-3, abs=1e-6)

    def test_num_score_samples_and_cached_graph(self, onnx_path, tmp_path):
        checkpoint = str(tmp_path / "scores.json")
        result = self._score(onnx_path, num_score_samples=4, checkpoint_path=checkpoint)
        assert result["num_calibration_samples"] == 8
        assert result["num_score_samples"] == 4
        assert result["scores"]
        assert onnx.load(f"{checkpoint}.qdq_max.onnx").graph.node

    def test_score_eps_used_for_scoring_passes(self, onnx_path, monkeypatch):
        score_mod = sys.modules[score.__module__]
        seen = []
        real_run = score_mod._run_inference

        def spy(path, calib_dict, eps):
            seen.append(list(eps))
            return real_run(path, calib_dict, ["cpu"])

        monkeypatch.setattr(score_mod, "_run_inference", spy)
        result = self._score(onnx_path, score_eps=["cuda:0", "cpu"])
        assert result["score_eps"] == ["cuda:0", "cpu"]
        assert len(seen) > 1
        assert all(eps == ["cuda:0", "cpu"] for eps in seen)

    def test_remove_one_scores_drift_reduction(self, onnx_path):
        add_one = self._score(onnx_path)
        remove_one = self._score(onnx_path, probe_mode="remove_one")
        assert remove_one["probe_mode"] == "remove_one"
        assert remove_one["full_graph_score"] > 0
        assert set(remove_one["scores"]) == set(add_one["scores"])
        assert all(0.0 <= v <= remove_one["full_graph_score"] for v in remove_one["scores"].values())

    def test_nodes_scope_restricts_targets(self, onnx_path):
        names = sorted(self._score(onnx_path)["scores"])[:2]
        result = self._score(onnx_path, nodes_scope=names, probe_mode="remove_one")
        assert set(result["scores"]) | set(result["failed"]) == set(names)

    def test_remove_one_requires_calibrate_once(self, onnx_path):
        with pytest.raises(ValueError, match="requires scan_mode"):
            self._score(onnx_path, probe_mode="remove_one", scan_mode="per_target")

    def test_scoring_sessions_use_affinity_thread_count(self, onnx_path, monkeypatch):
        score_mod = sys.modules[score.__module__]
        threads = []
        real_create = score_mod.create_inference_session

        def spy(path, eps, **kwargs):
            threads.append(kwargs.get("intra_op_num_threads"))
            return real_create(path, eps, **kwargs)

        monkeypatch.setattr(score_mod, "create_inference_session", spy)
        self._score(onnx_path)
        assert threads
        assert set(threads) == {len(os.sched_getaffinity(0))}
