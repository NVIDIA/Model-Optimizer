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

"""CPU tests for how SoloSpec collects what it knows about each model."""

from collections import defaultdict

import pytest

pytest.importorskip("transformers")
import transformers
from packaging.version import Version
from transformers import AutoConfig

from modelopt.torch.models import get_specs
from modelopt.torch.speculative.plugins import solospec_families
from modelopt.torch.speculative.plugins.solospec_draft import MIN_TRANSFORMERS_VERSION

pytestmark = pytest.mark.skipif(
    Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION),
    reason=f"SoloSpec needs transformers>={MIN_TRANSFORMERS_VERSION}",
)


def test_model_types_of_one_spec_share_its_behaviour():
    """Model types sharing a spec, as text sub-model types do, must each register its behaviour."""
    model_types = defaultdict(list)
    for spec in get_specs():
        if spec.solospec_spec is not None:
            model_types[id(spec.solospec_spec)].append(spec.model_type)
    for sharing in model_types.values():
        families = [solospec_families.family_of(AutoConfig.for_model(t)) for t in sharing]
        assert all(family == families[0] for family in families), sharing
    # A registration replaces the generic behaviour: NemotronH advances in closed form, not by replay.
    # Named, not imported here, so that only the plugin's discovery can have registered it.
    advance = solospec_families.family_of(AutoConfig.for_model("nemotron_h")).recurrent.advance
    assert f"{advance.__module__}.{advance.__name__}" == (
        "modelopt.torch.models.nemotron_h.modeling_solospec.advance_mamba_states"
    )
