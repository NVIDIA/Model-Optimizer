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

"""Translate a transformers-targeted ``quant_cfg`` to Megatron-Core quantizer names.

Recipes name transformers modules (``q_proj``, ``gate_proj``, ``lm_head``) while Megatron-Core
renames and fuses them (``linear_qkv``, ``linear_fc1``, ``output_layer``). Megatron-Bridge converts
each Megatron weight from known transformers parameters: :func:`quantizer_counterparts` turns those
pairs into pairs of quantizers and :func:`translate_quant_cfg_to_megatron` applies them to a
``quant_cfg``. This module does not import Megatron-Bridge;
``modelopt.torch.utils.plugins.mbridge.weight_counterparts_from_bridge`` reads the pairs of a model
off its bridge.
"""

import fnmatch
import functools
import itertools
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .config import QuantizerCfgEntry, RawQuantizeQuantCfgType, normalize_quant_cfg_list
from .conversion import _normalize_fused_experts_quantizer_name

__all__ = [
    "QuantizerCounterpart",
    "WeightCounterpart",
    "quantizer_counterparts",
    "translate_quant_cfg_to_megatron",
    "unpaired_quantizers",
]

_KV_SUFFIXES = ("q_bmm_quantizer", "k_bmm_quantizer", "v_bmm_quantizer")
_GATED_DELTA_NET_SUFFIXES = ("gdn_state_quantizer", "gdn_w_quantizer")
# A grouped experts module keeps the weight of its local expert ``k`` as ``weight<k>``.
_GROUPED_WEIGHT = re.compile(r"\.weight(\d+)$")
# The Megatron export splits GatedDeltaNet's fused ``in_proj`` and writes ``in_proj_a`` and
# ``in_proj_b`` unquantized whatever the fused quantizer does (``_gated_delta_net_slicing``). Recipes
# exclude them while quantizing the other pieces, so the fused quantizer follows the other pieces.
_UNQUANTIZED_ON_EXPORT = re.compile(r"\.in_proj_[ab]\.weight$")
# A layer or expert index: a whole dotted segment of digits.
_INDEX = re.compile(r"(?<=\.)\d+(?=\.|$)")


@dataclass(frozen=True)
class WeightCounterpart:
    """A Megatron weight and the transformers parameters it is converted from.

    ``megatron`` names the weight in the model being quantized (this rank's layers and experts),
    ``hf`` the transformers parameters with their global numbering (``...q_proj.weight``, or a fused
    one such as ``...experts.gate_up_proj``) and ``expert`` the global index of its expert, if any.
    ``global_name`` names the weight with the global numbering too, as in the whole model; it is
    ``megatron`` when not given.
    """

    megatron: str
    hf: tuple[str, ...]
    expert: int | None = None
    global_name: str | None = None


@dataclass(frozen=True)
class QuantizerCounterpart:
    """A Megatron quantizer's name in the whole model and the transformers quantizers it stands for."""

    global_name: str
    hf: tuple[str, ...]


def quantizer_counterparts(weights: Iterable[WeightCounterpart]) -> dict[str, QuantizerCounterpart]:
    """Pair the quantizers of the modules owning ``weights`` with the transformers ones they stand for.

    A module's ``weight`` pairs its weight, input and output quantizers. The weight of a grouped
    experts module's local expert ``k`` (``weight<k>``) pairs ``weight_quantizer.<k>``, and the
    module's input and output quantizers stand for those of all its experts. Megatron keeps an
    attention's KV-cache quantizers on its ``core_attention``, transformers on the module owning
    ``o_proj``; a GatedDeltaNet's state quantizers sit on the module owning its fused ``in_proj``.
    The result is keyed by the quantizers' names in the model being quantized.
    """
    pairs: dict[str, dict[str, None]] = defaultdict(dict)
    global_names: dict[str, str] = {}

    def pair(quantizer: str, global_quantizer: str, hf: Iterable[str]) -> None:
        pairs[quantizer].update(dict.fromkeys(hf))
        global_names[quantizer] = global_quantizer

    for weight in weights:
        local = _module_and_weight_quantizer(weight.megatron)
        if local is None:
            continue
        module, weight_quantizer = local
        global_module, global_weight_quantizer = (
            _module_and_weight_quantizer(weight.global_name or weight.megatron) or local
        )
        pair(weight_quantizer, global_weight_quantizer, _hf_quantizers(weight, "weight_quantizer"))
        for suffix in ("input_quantizer", "output_quantizer"):
            pair(f"{module}.{suffix}", f"{global_module}.{suffix}", _hf_quantizers(weight, suffix))
        owners = {hf.removesuffix(".weight").rpartition(".")[0] for hf in weight.hf}
        parent, _, child = module.rpartition(".")
        global_parent = global_module.rpartition(".")[0]
        if len(owners) != 1:
            continue
        (owner,) = owners
        if child == "linear_proj" and parent.endswith("self_attention"):
            for suffix in _KV_SUFFIXES:
                pair(
                    f"{parent}.core_attention.{suffix}",
                    f"{global_parent}.core_attention.{suffix}",
                    [f"{owner}.{suffix}"],
                )
        elif child == "in_proj" and len(weight.hf) > 1:
            for suffix in _GATED_DELTA_NET_SUFFIXES:
                pair(f"{parent}.{suffix}", f"{global_parent}.{suffix}", [f"{owner}.{suffix}"])
    return {
        name: QuantizerCounterpart(global_names[name], tuple(hf))
        for name, hf in pairs.items()
        if hf
    }


def _module_and_weight_quantizer(weight: str) -> tuple[str, str] | None:
    """The module owning the Megatron weight named ``weight`` and that weight's quantizer."""
    grouped = _GROUPED_WEIGHT.search(weight)
    if grouped:
        module = weight[: grouped.start()]
        return module, f"{module}.weight_quantizer.{grouped[1]}"
    if weight.endswith(".weight"):
        module = weight.removesuffix(".weight")
        return module, f"{module}.weight_quantizer"
    return None


def _hf_quantizers(weight: WeightCounterpart, suffix: str) -> list[str]:
    """The transformers ``suffix`` quantizers of ``weight``'s transformers parameters."""
    names = []
    for hf in weight.hf:
        if len(weight.hf) > 1 and _UNQUANTIZED_ON_EXPORT.search(hf):
            continue
        if hf.endswith(".weight"):
            names.append(f"{hf.removesuffix('.weight')}.{suffix}")
            continue
        # A parameter outside a linear module, such as fused experts, names its quantizers after
        # itself. Fused experts keep one quantizer per expert, as ``<param>_weight_quantizers.<k>``.
        # Transformers gives such a parameter no output quantizer, so the Megatron one pairs with
        # the name it would have.
        quantizer = f"{hf}_{suffix}"
        per_expert = weight.expert is not None and suffix != "output_quantizer"
        names.append(f"{quantizer}s.{weight.expert}" if per_expert else quantizer)
    return names


def unpaired_quantizers(
    quantizer_names: Iterable[str], counterparts: Mapping[str, QuantizerCounterpart]
) -> list[str]:
    """The quantizers ``counterparts`` misses, e.g. those of a module no transformers weight maps to.

    A quantizer counts as paired when it, its container or all it contains is.
    """
    paired = set(counterparts)
    containers = {name.rpartition(".")[0] for name in counterparts}
    return [
        name
        for name in quantizer_names
        if name not in paired and name not in containers and name.rpartition(".")[0] not in paired
    ]


@functools.cache
def _forms(name: str) -> tuple[str, ...]:
    """The names ``set_quantizer_by_cfg`` matches a quantizer by: its own and, for a per-expert one, its list's."""
    normalized = _normalize_fused_experts_quantizer_name(name)
    return (name,) if normalized == name else (name, normalized)


def _matcher(entry: QuantizerCfgEntry) -> Callable[[str], bool] | None:
    """Match like ``set_quantizer_by_cfg``; None for ``parent_class`` entries, which are class-based."""
    if entry.get("parent_class"):
        return None
    match = re.compile(fnmatch.translate(entry["quantizer_name"])).match

    @functools.cache
    def matches(name: str) -> bool:
        return any(match(form) for form in _forms(name))

    return matches


def _resolve(
    actions: Sequence[tuple[bool, Any]], matchers: Sequence[Callable | None], names: Sequence[str]
) -> tuple[bool, Any] | None:
    """The (enable, cfg) the entries' ``actions`` leave a quantizer in, applied in order.

    An entry applies, like in ``set_quantizer_by_cfg``, when it matches any of the ``names``.
    """
    state = None
    for (enable, cfg), match in zip(actions, matchers):
        if match is not None and any(match(name) for name in names):
            state = (enable, cfg if cfg is not None else (state[1] if state else None))
    return state


def _alike(a: tuple[bool, Any] | None, b: tuple[bool, Any] | None) -> bool:
    """Whether two states leave a quantizer alike; the attributes of a disabled one do not matter."""
    return a == b or (a is not None and b is not None and not a[0] and not b[0])


def _describe(state: tuple[bool, Any] | None) -> str:
    if state is None:
        return "not configured"
    enable, cfg = state
    if not enable:
        return "disabled"
    cfgs = cfg if isinstance(cfg, list) else [] if cfg is None else [cfg]
    return f"enabled {[c.model_dump(exclude_unset=True) for c in cfgs]}"[:100]


def _check_pieces_alike(
    entries: Sequence[QuantizerCfgEntry],
    matchers: Sequence[Callable | None],
    counterparts: Mapping[str, QuantizerCounterpart],
) -> None:
    """Raise if the entries leave the transformers pieces of one Megatron quantizer in different states.

    An entry that matches the Megatron name in the whole model applies to every piece, so it can
    realign them.
    """
    actions = [(entry["enable"], entry["cfg"]) for entry in entries]
    conflicts: dict[str, list[tuple[str, Sequence[str], list]]] = defaultdict(list)
    for name, counterpart in counterparts.items():
        pieces = counterpart.hf
        if len(pieces) > 1:
            states = [
                _resolve(actions, matchers, (piece, counterpart.global_name)) for piece in pieces
            ]
            if not all(_alike(state, states[0]) for state in states[1:]):
                conflicts[_INDEX.sub("*", name)].append((name, pieces, states))
    if not conflicts:
        return
    lines = []
    for shape, found in conflicts.items():
        name, pieces, states = found[0]
        by_state: dict[str, list[str]] = defaultdict(list)
        for piece, state in zip(pieces, states):
            by_state[_describe(state)].append(piece)
        described = "".join(
            f"\n      {state}: {', '.join(names[:3])}"
            + (f" and {len(names) - 3} more" if len(names) > 3 else "")
            for state, names in by_state.items()
        )
        lines.append(f"  {shape} ({len(found)} instance(s)), e.g. {name}:{described}")
    raise ValueError(
        "One Megatron-Core quantizer stands for transformers quantizers that the quant_cfg "
        "configures differently, e.g. the q/k/v_proj Megatron fuses or the experts one grouped "
        "quantizer serves. Configure the pieces alike, or exclude all of them:\n" + "\n".join(lines)
    )


class _Universe:
    """The quantizers of the Megatron model, by shape: the name with each index as ``*``."""

    def __init__(self, names: Iterable[str]):
        self.shapes: dict[str, list[str]] = defaultdict(list)
        for name in names:
            self.shapes[_INDEX.sub("*", name)].append(name)
        self._overlapping: dict[str, list[str]] = {}

    def reaches_others(self, glob: str, shape: str, chosen: set[str]) -> bool:
        """Whether ``glob``, written for ``shape``, also selects a quantizer outside ``chosen``.

        A ``*`` spans dots, so a glob can reach quantizers of another shape. Whether it reaches a
        shape does not depend on that shape's indices, so one name per shape tells.
        """
        if shape not in self._overlapping:
            match = re.compile(fnmatch.translate(shape)).match
            self._overlapping[shape] = [
                other
                for other, names in self.shapes.items()
                if other != shape and any(match(form) for form in _forms(names[0]))
            ]
        match = re.compile(fnmatch.translate(glob)).match
        return any(
            name not in chosen and any(match(form) for form in _forms(name))
            for other in self._overlapping[shape]
            for name in self.shapes[other]
        )


def _key(indices: Sequence[str], wild: Sequence[int]) -> tuple[str, ...]:
    return tuple("*" if position in wild else index for position, index in enumerate(indices))


def _fill(shape: str, indices: Sequence[str]) -> str:
    head, *parts = shape.split("*")
    return head + "".join(index + part for index, part in zip(indices, parts))


def _globs(selected: Sequence[str], universe: _Universe) -> list[str]:
    """Globs that select exactly ``selected`` among the quantizers of ``universe``.

    Per shape, the fewest globs come from keeping just the indices that tell the selected
    quantizers from the others: none when all of the shape are selected.
    """
    chosen = set(selected)
    by_shape: dict[str, list[str]] = defaultdict(list)
    for name in selected:
        by_shape[_INDEX.sub("*", name)].append(name)
    globs = []
    for shape, names in by_shape.items():
        peers = universe.shapes[shape]
        indices = {name: _INDEX.findall(name) for name in peers}
        positions = range(shape.count("*"))
        best: tuple[tuple[int, ...], set[tuple[str, ...]]] | None = None
        for count in range(len(positions), -1, -1):
            for wild in itertools.combinations(positions, count):
                keys = {_key(indices[name], wild) for name in names}
                if (best is None or len(keys) < len(best[1])) and all(
                    peer in chosen for peer in peers if _key(indices[peer], wild) in keys
                ):
                    best = (wild, keys)
            if best is not None and len(best[1]) == 1:
                break
        assert best is not None  # keeping every index selects each name alone
        wild, keys = best
        for key in sorted(keys):
            glob = _fill(shape, key)
            if universe.reaches_others(glob, shape, chosen):
                globs.extend(name for name in names if _key(indices[name], wild) == key)
            else:
                globs.append(glob)
    return globs


def translate_quant_cfg_to_megatron(
    quant_cfg: RawQuantizeQuantCfgType, counterparts: Mapping[str, QuantizerCounterpart]
) -> list[QuantizerCfgEntry]:
    """Translate a ``quant_cfg`` that names transformers modules to Megatron-Core quantizer names.

    ``counterparts`` pairs each quantizer of the Megatron model with its name in the whole model and
    the transformers quantizers it stands for (:func:`quantizer_counterparts`). An entry selects a
    quantizer through either of those names, so layer and expert indices number the whole model's
    layers and experts at any pipeline or expert parallelism. Every original entry is kept in place.
    After it come globs for the Megatron quantizers the entry selects but not by its own glob, so
    entries that already match, such as Megatron-spelled ones and ``parent_class`` ones, pass
    through unchanged. The globs select exactly those quantizers. An entry whose own glob would
    also reach quantizers through this rank's layer or expert indices (``*layers.0.*`` on a later
    pipeline stage) is replaced by the globs for the quantizers it selects.

    A Megatron quantizer that stands for several transformers ones, e.g. ``linear_qkv``'s for
    ``q/k/v_proj`` or a grouped experts module's input quantizer for its experts', has a single
    state, so the entries must leave all its transformers pieces in the same state once all are
    applied (an entry that matches the Megatron name applies to every piece, and disabled pieces are
    alike). GatedDeltaNet's ``in_proj_a`` and ``in_proj_b`` are not pieces: the export writes them
    unquantized anyway, so entries that name only them have no effect.

    Args:
        quant_cfg: The ``quant_cfg`` in any form :func:`normalize_quant_cfg_list` accepts.
        counterparts: Each Megatron quantizer, its name in the whole model and the transformers
            quantizers it stands for.

    Raises:
        ValueError: If the entries leave the pieces of one Megatron quantizer in different states.
    """
    entries = normalize_quant_cfg_list(quant_cfg)
    matchers = [_matcher(entry) for entry in entries]
    _check_pieces_alike(entries, matchers, counterparts)
    universe = _Universe(counterparts)

    translated = []
    for entry, match in zip(entries, matchers):
        if match is None:
            translated.append(entry)
            continue
        selected, astray = [], False
        for name, counterpart in counterparts.items():
            if match(counterpart.global_name) or any(map(match, counterpart.hf)):
                selected.append(name)
            elif match(name):
                astray = True
        if not astray:
            translated.append(entry)
            selected = [name for name in selected if not match(name)]
        translated.extend(
            entry.model_copy(update={"quantizer_name": glob}) for glob in _globs(selected, universe)
        )
    return translated
