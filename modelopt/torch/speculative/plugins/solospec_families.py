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

"""What SoloSpec knows about each model, read off the per-model specs.

A model's data is the ``solospec_spec`` section of its spec in
``modelopt/torch/models/<model_type>/specs.py``. Behaviour that SoloSpec's generic code lacks for
one model lives in that package's ``modeling_solospec.py``, which registers it here on import.
"""

import importlib
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field

from torch import nn

from modelopt.torch.models import get_spec, get_specs

from .solospec_draft import replay_advance

__all__ = [
    "FAMILY_FIELDS",
    "RecurrentMixer",
    "SoloSpecFamily",
    "family_of",
    "register_modeling",
    "route_topk",
]


@contextmanager
def _overriding(objects: Iterable, name: str, value):
    """Set attribute ``name`` of every object to ``value``, and back to its own on exit."""
    objects = list(objects)
    saved = [getattr(o, name) for o in objects]
    for o in objects:
        setattr(o, name, value)
    try:
        yield
    finally:
        for o, v in zip(objects, saved):
            setattr(o, name, v)


def route_topk(objects: Iterable, attr: str, k: int, what: str) -> AbstractContextManager:
    """Context under which ``objects`` route each token to its top ``k`` experts: a ``draft_topk``.

    ``objects`` are a ``what`` model's MoE routers, or the configs they read, whose ``attr`` is the
    number of experts per token. Refuses a model without them, or a larger ``k``, changing nothing.
    """
    objects = list(objects)
    if not objects:
        raise NotImplementedError(f"This {what} has no MoE layers to route.")
    native = min(getattr(o, attr) for o in objects)
    if k > native:
        raise ValueError(
            f"solospec_draft_moe_topk {k} exceeds the model's {native} experts per token."
        )
    return _overriding(objects, attr, k)


@dataclass(frozen=True)
class RecurrentMixer:
    """The mixer of a family's recurrent (``linear_attention``) layers, and how to advance its state."""

    attr: str  # decoder-layer attribute that holds the mixer
    # (mixers, conv, recurrent, inputs, lengths) -> (conv, recurrent): the verifier states after the
    # first lengths[w] recorded rows of each window; changes none of its arguments.
    advance: Callable[..., tuple[dict, dict]]
    # (mixers, inputs, anchors, sequence) -> (conv, recurrent): the verifier states after the rows
    # before each anchor of batch row sequence[w], from the mixer inputs of one clean forward over the
    # batch. None feeds the clean pass in segments that end at the anchors instead.
    anchor_states: Callable[..., tuple[dict, dict]] | None = None


@dataclass(frozen=True)
class SoloSpecFamily:
    """What SoloSpec must know about one model family."""

    # PEFT regex: injected within the decoder's layer list and saved in adapter_config.json, where
    # it applies to the whole model, so it must select the same modules in both.
    lora_target_modules: str
    # The mixer of the recurrent layers; None for a family without them.
    recurrent: RecurrentMixer | None = None
    # Makes transformers' modules compute like the served verifier, or warns of numerics SoloSpec
    # is not validated with; run once when converting.
    match_serving_numerics: Callable[[nn.Module], None] | None = None
    # (model) -> context under which transformers' module-level code computes like the served
    # verifier; every forward of the converted model runs in it.
    serving_context: Callable[[nn.Module], AbstractContextManager] | None = None
    # SoloSpecConfig fields that only this family reads, with the values they take when unset.
    config_defaults: dict[str, object] = field(default_factory=dict)
    # (model, k) -> context under which the MoE layers route each token to its top k experts.
    # Called when converting, it refuses a k the model cannot route.
    draft_topk: Callable[[nn.Module, int], AbstractContextManager] | None = None
    # (model, k, block_len) -> context under which the MoE layers route each window of block_len
    # rows to the k experts with the highest router probabilities pooled over its rows inside the
    # sequence, which solospec_draft.draft_valid_rows() gives. Refuses a k likewise.
    draft_shared_topk: Callable[..., AbstractContextManager] | None = None


# By model type, what each model's modeling_solospec.py registers.
_ADVANCE: dict[str, Callable[..., tuple[dict, dict]]] = {}
_ANCHOR_STATES: dict[str, Callable[..., tuple[dict, dict]]] = {}
_MATCH_SERVING_NUMERICS: dict[str, Callable[[nn.Module], None]] = {}
_SERVING_CONTEXT: dict[str, Callable[[nn.Module], AbstractContextManager]] = {}
_DRAFT_TOPK: dict[str, Callable[..., AbstractContextManager]] = {}
_DRAFT_SHARED_TOPK: dict[str, Callable[..., AbstractContextManager]] = {}


def register_modeling(
    model_type: str,
    *,
    advance=None,
    anchor_states=None,
    match_serving_numerics=None,
    serving_context=None,
    draft_topk=None,
    draft_shared_topk=None,
):
    """Register the behaviour of ``model_type`` that SoloSpec's generic code lacks.

    ``advance`` replaces :func:`replay_advance` for the model's recurrent layers; ``anchor_states``
    lets the clean pass run in one forward (see :class:`RecurrentMixer`); ``match_serving_numerics``
    runs once when converting and ``serving_context`` around every forward; ``draft_topk`` and
    ``draft_shared_topk`` route the draft pass's MoE layers (see :class:`SoloSpecFamily`).
    """
    for registry, value in (
        (_ADVANCE, advance),
        (_ANCHOR_STATES, anchor_states),
        (_MATCH_SERVING_NUMERICS, match_serving_numerics),
        (_SERVING_CONTEXT, serving_context),
        (_DRAFT_TOPK, draft_topk),
        (_DRAFT_SHARED_TOPK, draft_shared_topk),
    ):
        if value is not None:
            registry[model_type] = value


def family_of(config) -> SoloSpecFamily:
    """The family of a model with the HF config ``config``; raises for any other model type."""
    # By the root model type: the text model type would also admit wrappers SoloSpec cannot drive
    # (nemotron_h_omni's text model type is nemotron_h, but its decoder has no layer list).
    model_type = config.model_type
    spec = get_spec(model_type)
    if spec is None or spec.solospec_spec is None:
        supported = sorted(s.model_type for s in get_specs() if s.solospec_spec is not None)
        raise NotImplementedError(
            f"SoloSpec supports the model types {supported}, not {model_type!r}: it needs to know "
            "where the drafter LoRA goes and how to advance recurrent states."
        )
    data = spec.solospec_spec
    recurrent = None
    if data.recurrent_mixer is not None:
        advance = _ADVANCE.get(model_type, replay_advance)
        recurrent = RecurrentMixer(
            attr=data.recurrent_mixer, advance=advance, anchor_states=_ANCHOR_STATES.get(model_type)
        )
    return SoloSpecFamily(
        lora_target_modules=data.lora_target_modules,
        recurrent=recurrent,
        match_serving_numerics=_MATCH_SERVING_NUMERICS.get(model_type),
        serving_context=_SERVING_CONTEXT.get(model_type),
        config_defaults=dict(data.config_defaults),
        draft_topk=_DRAFT_TOPK.get(model_type),
        draft_shared_topk=_DRAFT_SHARED_TOPK.get(model_type),
    )


# Config fields that some family reads alone; every other family refuses a value for them.
FAMILY_FIELDS = frozenset(
    name
    for spec in get_specs()
    if spec.solospec_spec is not None
    for name, _ in spec.solospec_spec.config_defaults
)

# The model types with a modeling_solospec.py. Model-specific behaviour registers itself on import,
# so it is imported once register_modeling exists.
_MODELING_MODEL_TYPES = ("gemma4", "nemotron_h", "qwen3_5", "qwen3_5_moe")
for _model_type in _MODELING_MODEL_TYPES:
    importlib.import_module(f"modelopt.torch.models.{_model_type}.modeling_solospec")
