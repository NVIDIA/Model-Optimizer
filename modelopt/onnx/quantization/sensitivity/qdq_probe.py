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

"""Build single-target sensitivity probes from one calibrated, fully quantized QDQ graph.

The per-target scan calls :func:`modelopt.onnx.quantization.quantize` once per target, which
recalibrates the whole model every time. Calibration statistics for a tensor do not depend on which
other tensors are quantized, so the same probe can be cut from a single "maximal" graph in which
every scan target is quantized: keep the Q/DQ pairs that feed the target and bypass every other
pair back to its floating-point source.

A kept pair stays shared by every consumer of its tensor, matching how ORT inserts one Q/DQ per
tensor (``replace_input_of_all_nodes``) when only that target is quantized.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import onnx

from modelopt.onnx.logging_config import logger
from modelopt.onnx.op_types import is_copy_op

if TYPE_CHECKING:
    from collections.abc import Iterable

_Q = "QuantizeLinear"
_DQ = "DequantizeLinear"
# Ops ModelOpt/ORT may place between a DQ and its quantized consumer (e.g. a weight Transpose).
_PASSTHROUGH_EXTRA = {"Cast"}


class QdqProbeBuilder:
    """Cut per-target probe graphs out of a fully quantized QDQ model."""

    def __init__(self, qdq_model: onnx.ModelProto, target_nodes: Iterable[str]):
        """Index the Q/DQ pairs of ``qdq_model`` by the target nodes they feed.

        Args:
            qdq_model: QDQ model where every scan target was quantized in one ``quantize()`` call.
            target_nodes: Names of all scan-target nodes. Q/DQ pairs are attributed to the target
                nodes that consume them, directly or through copy/Cast ops.
        """
        self.model = qdq_model
        graph = qdq_model.graph
        self._orig_nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in graph.node]
        targets = set(target_nodes)
        graph_outputs = {o.name for o in graph.output}
        producer = {out: n for n in graph.node for out in n.output}
        consumers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
        for n in graph.node:
            for inp in n.input:
                consumers[inp].append(n)

        # DQ output -> FP source tensor of its Q. Pairs are toggled per FP source, so duplicate
        # pairs on the same tensor are kept or bypassed together.
        self._dq_fp_src: dict[str, str] = {}
        # Target node -> FP source tensors whose Q/DQ feeds it.
        self.owned_keys: dict[str, set[str]] = defaultdict(set)
        self.fixed_dq_count = 0
        for dq in graph.node:
            if dq.op_type != _DQ or dq.output[0] in graph_outputs:
                continue
            q = producer.get(dq.input[0])
            if q is None or q.op_type != _Q:
                # DQ-only (pre-quantized initializer): there is no FP source to restore.
                self.fixed_dq_count += 1
                continue
            self._dq_fp_src[dq.output[0]] = q.input[0]
            for owner in self._owning_targets(dq.output[0], consumers, targets):
                self.owned_keys[owner].add(q.input[0])
        if self.fixed_dq_count:
            logger.warning(
                f"{self.fixed_dq_count} DequantizeLinear node(s) have no QuantizeLinear producer "
                "and stay quantized in every probe."
            )

    @staticmethod
    def _owning_targets(
        tensor: str, consumers: dict[str, list[onnx.NodeProto]], targets: set[str]
    ) -> set[str]:
        owners: set[str] = set()
        stack, seen = [tensor], set()
        while stack:
            name = stack.pop()
            if name in seen:
                continue
            seen.add(name)
            for node in consumers.get(name, []):
                if node.name in targets:
                    owners.add(node.name)
                elif is_copy_op(node.op_type) or node.op_type in _PASSTHROUGH_EXTRA:
                    stack.extend(node.output)
        return owners

    def has_qdq(self, keep: Iterable[str]) -> bool:
        """Return whether any Q/DQ pair feeds the given target nodes."""
        return any(self.owned_keys.get(name) for name in keep)

    def build(self, keep: Iterable[str]) -> onnx.ModelProto:
        """Return the model with Q/DQ kept only on tensors feeding ``keep``.

        The returned proto is ``self.model`` with its node list rewritten in place; initializers
        are shared and untouched. Call :meth:`restore` before building the next probe.
        """
        kept = set().union(*(self.owned_keys.get(name, set()) for name in keep))
        rewire = {
            dq_out: fp_src for dq_out, fp_src in self._dq_fp_src.items() if fp_src not in kept
        }
        nodes = []
        dropped_q_outputs: set[str] = set()
        for node in self._orig_nodes:
            if node.op_type == _DQ and node.output[0] in rewire:
                dropped_q_outputs.add(node.input[0])
                continue
            if any(inp in rewire for inp in node.input):
                node = onnx.NodeProto.FromString(node.SerializeToString())
                for i, inp in enumerate(node.input):
                    if inp in rewire:
                        node.input[i] = rewire[inp]
            nodes.append(node)
        used = {inp for n in nodes for inp in n.input} | {o.name for o in self.model.graph.output}
        nodes = [
            n
            for n in nodes
            if not (
                n.op_type == _Q and n.output[0] in dropped_q_outputs and n.output[0] not in used
            )
        ]
        del self.model.graph.node[:]
        self.model.graph.node.extend(nodes)
        return self.model

    def restore(self) -> None:
        """Put back the fully quantized node list."""
        del self.model.graph.node[:]
        self.model.graph.node.extend(self._orig_nodes)
