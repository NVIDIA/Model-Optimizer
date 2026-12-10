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

"""Per-run graph access and phase metadata shared by DLA rules and passes."""

from onnxscript import ir
from onnxscript.rewriter import pattern

from .common import initializer_factory

__all__ = ["DlaGraph"]


class DlaGraph:
    """Keep one live IR model and share graph access across DLA rewrites."""

    def __init__(self, model: ir.Model):
        """Bind live graph access and initializer naming to this conversion only."""
        self.model = model
        self.add_initializer = initializer_factory(model.graph)

    @property
    def initializers(self):
        """Return the current initializer table, including later additions/removals."""
        return self.model.graph.initializers

    @property
    def inputs(self):
        """Return current public input values."""
        return self.model.graph.inputs

    def apply_patterns(self, rules: list[pattern.RewriteRule]) -> int:
        """Apply one ordered SDK rewrite batch."""
        return pattern.RewriteRuleSet(rules).apply_to_model(self.model) if rules else 0

    def apply_pass(self, transform: ir.passes.InPlacePass) -> ir.passes.PassResult:
        """Run a direct in-place pass through the SDK's contract checks."""
        return transform(self.model)
