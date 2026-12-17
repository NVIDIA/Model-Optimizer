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

"""The vLLM dump resolves aux layers without modelopt -- so it can drift from it.

``compute_hidden_states_vllm.py`` runs in a stock vLLM container where importing
``modelopt.torch`` fails, so it carries its own copy of the preset logic. A copy that
nothing compares against is a copy that silently diverges: the 'eagle' preset -- which
is ``add_aux_layers_args``' *default* -- was missing from it entirely, so the documented
invocation died on ``int('eagle')`` before the dump began.

These tests pin the standalone resolver to the real ``hf_eagle`` helper. Unlike the
dump script, the unit suite *can* import modelopt, so the comparison is against the
actual source of truth rather than a third transcription of the formula -- a drift
guard written against its own copy would guard nothing.
"""

import importlib.util
import sys

import pytest
from _test_utils.examples.run_command import MODELOPT_ROOT

from modelopt.torch.speculative.plugins.hf_eagle import default_eagle_aux_layer_ids
from modelopt.torch.speculative.plugins.modeling_dflash import build_target_layer_ids

_COLLECT = MODELOPT_ROOT / "examples" / "speculative_decoding" / "collect_hidden_states"
sys.path.insert(0, str(_COLLECT))

_SPEC = importlib.util.spec_from_file_location(
    "chs_vllm", _COLLECT / "compute_hidden_states_vllm.py"
)
assert _SPEC is not None and _SPEC.loader is not None
chs_vllm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(chs_vllm)

resolve = chs_vllm._resolve_aux_layers_standalone

# Spans tiny models through 80-layer frontier stacks; includes counts small enough that
# the formula's max(0, ...) clamps collapse ids together.
LAYER_COUNTS = [4, 6, 8, 12, 24, 28, 32, 36, 48, 52, 61, 80]


@pytest.mark.parametrize("num_layers", LAYER_COUNTS)
def test_eagle_preset_matches_the_shared_helper(num_layers):
    """The standalone copy must agree with modelopt's own EAGLE layer selection.

    Disagreement is silent: the dump writes plausible-looking hidden states from the
    wrong layers, and only a poor acceptance rate much later reveals it.
    """
    assert resolve("eagle", num_layers) == default_eagle_aux_layer_ids(num_layers)


def test_eagle_is_resolvable_because_it_is_the_documented_default():
    """Regression for nvbugs/6753684: `--aux-layers eagle` raised ValueError.

    ``add_aux_layers_args`` defaults to 'eagle', so omitting the flag entirely used to
    crash the dump before it started.
    """
    assert resolve("eagle", 24) == [1, 11, 20]


def test_dflash_preset_still_resolves():
    assert resolve("dflash", 32, num_draft=5) == [1, 8, 15, 22, 29]


@pytest.mark.parametrize("num_layers", range(1, 40))
def test_dflash_preset_matches_the_shared_helper(num_layers):
    """Same pinning as EAGLE, including where the shared helper *refuses*.

    A target with fewer layers than the draft has no valid assignment, so
    ``build_target_layer_ids`` raises. Without the matching guard the standalone
    copy silently deduplicated down to a short list -- e.g. ``[1]`` for a 4-layer
    target -- and the dump would write fewer aux layers than the draft consumes.
    """
    try:
        expected = sorted(set(build_target_layer_ids(num_layers, 5)))
    except ValueError:
        with pytest.raises(ValueError, match="must be >="):
            resolve("dflash", num_layers, num_draft=5)
    else:
        assert resolve("dflash", num_layers, num_draft=5) == expected


def test_explicit_id_list_still_resolves():
    assert resolve("2,5,8", 32) == [2, 5, 8]


@pytest.mark.parametrize("spec", ["bogus", "EAGLE3", "", "eagle3"])
def test_unknown_spec_explains_what_is_accepted(spec):
    """A bare ``invalid literal for int()`` hides what the caller should have passed."""
    with pytest.raises(ValueError, match="'eagle' / 'dflash' presets"):
        resolve(spec, 32)


def test_out_of_range_ids_are_rejected():
    with pytest.raises(ValueError, match="out of range"):
        resolve("2,99", 32)


@pytest.mark.parametrize("num_layers", [8, 24, 32, 48, 94])
def test_dflash_ids_are_shifted_to_the_layer_output_vllm_serves(num_layers):
    """DFlash reads layer ``lid``'s OUTPUT; vLLM's extract id ``k`` is layer ``k``'s INPUT.

    vLLM's DFlash serving taps ``[i + 1 for i in target_layer_ids]``, and online training
    reads ``hidden_states[lid + 1]``. A dump that passed the preset ids straight through
    tapped one layer early: on a 48-layer target, ``[1, 12, 23, 34, 45]`` instead of
    ``[2, 13, 24, 35, 46]``, so the served draft saw inputs it was never trained on.
    """
    ids = resolve("dflash", num_layers, num_draft=5)
    extract = chs_vllm._vllm_extract_layer_ids("dflash", ids, num_layers)
    assert extract == [*(i + 1 for i in build_target_layer_ids(num_layers, 5)), num_layers]
    assert extract[-1] == num_layers and len(set(extract)) == len(extract)


def test_dflash_shift_on_a_48_layer_target():
    ids = resolve("dflash", 48, num_draft=5)
    assert chs_vllm._vllm_extract_layer_ids("dflash", ids, 48) == [2, 13, 24, 35, 46, 48]


@pytest.mark.parametrize(("spec", "num_layers"), [("eagle", 32), ("2,5,8", 32)])
def test_eagle_and_explicit_ids_pass_through(spec, num_layers):
    """vLLM serves EAGLE-3 aux ids as given; explicit lists are already vLLM ids."""
    ids = resolve(spec, num_layers)
    assert chs_vllm._vllm_extract_layer_ids(spec, ids, num_layers) == [*ids, num_layers]
