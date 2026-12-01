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

"""A ModelOpt workflow's session: what its calls share, passed to each of them explicitly."""

import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from modelopt.torch.export.layerwise_export import LayerwiseExporter
    from modelopt.torch.utils.distributed import DistributionPlan

__all__ = [
    "ModelOptSession",
    "SessionDistribution",
    "SessionModelInfo",
    "SessionRunState",
    "SourceCheckpoint",
]


@dataclass(frozen=True)
class SessionModelInfo:
    """What a ModelOpt workflow knows about its model, read off the model's own config.

    Read it off the workflow's root model, the one the load returns, with :meth:`of`. A call
    handed a part of that model then still sees the root's facts. Read off the part, they could
    differ: a VLM's language model has a sub-config of another model type, and a decoder layer has
    no config at all.
    """

    hf_config: "PretrainedConfig | None" = None
    """The model's transformers config, the model's own object rather than a copy. ``None`` for a
    model without one, such as a diffusers model or pipeline."""

    model_type: str | None = None
    """The model's transformers model type, under which its specs in ``modelopt/torch/models`` are
    found. ``None`` for a model without one."""

    name_or_path: str | None = None
    """The checkpoint the model's config names (``_name_or_path``). ``None`` for a model built from
    a config."""

    components: Mapping[str, "SessionModelInfo"] = field(default_factory=dict)
    """A diffusion pipeline's model components by name, each read off itself."""

    @classmethod
    def of(cls, model: object) -> "SessionModelInfo":
        """Read the config of ``model``: a model, or a diffusion pipeline with its components."""
        # ``or None``: a model built with ``from_config`` has ``_name_or_path == ""``, which would
        # otherwise name the current directory.
        name_or_path = getattr(getattr(model, "config", None), "_name_or_path", None) or None
        if name_or_path is not None:
            name_or_path = str(name_or_path)
        components = getattr(model, "components", None)
        if not isinstance(model, torch.nn.Module) and isinstance(components, Mapping):
            return cls(
                name_or_path=name_or_path,
                components={
                    name: cls.of(component)
                    for name, component in components.items()
                    if isinstance(component, torch.nn.Module)
                },
            )
        # Deferred: modelopt.torch.models imports far more than this module needs.
        from modelopt.torch.models import hf_model_type

        config = getattr(model, "config", None)
        # A transformers config can only exist once transformers is imported, so checking its
        # class never imports transformers itself.
        transformers = sys.modules.get("transformers")
        is_hf_config = transformers is not None and isinstance(
            config, transformers.PretrainedConfig
        )
        return cls(
            hf_config=config if is_hf_config else None,
            model_type=hf_model_type(model),
            name_or_path=name_or_path,
        )


@dataclass(frozen=True)
class SourceCheckpoint:
    """The checkpoint a model was loaded from, as its export needs to know it.

    ``path`` is the checkpoint: a local directory, or a Hub ID, which nothing is read from.
    ``unplaced_keys`` are its tensors the model has no parameter for, such as an MTP head, which
    the export copies over unchanged.
    """

    path: str
    unplaced_keys: tuple[str, ...] = ()


@dataclass(eq=False)
class SessionRunState:
    """What one ModelOpt call of a workflow hands a later one."""

    source: SourceCheckpoint | None = None
    """The checkpoint the workflow's model was loaded from, as its load recorded it
    (:func:`~modelopt.torch.utils.plugins.model_load_utils.load_pretrained`): the export copies its
    tensors the model has no parameter for, and its non-model files, over."""

    layerwise_exporter: "LayerwiseExporter | None" = None
    """The export a layerwise calibration with ``layerwise.export_dir`` started, which
    :func:`~modelopt.torch.export.export_hf_checkpoint` finishes."""


@dataclass(eq=False)
class SessionDistribution:
    """How the workflow's model is distributed over the run's ranks."""

    plan: "DistributionPlan | None" = None
    """The plan the model was loaded by
    (:func:`~modelopt.torch.utils.plugins.model_load_utils.load_pretrained`), and the one a load
    given no ``distribution`` loads by."""


@dataclass(eq=False)
class ModelOptSession:
    """A ModelOpt workflow's session: what the workflow's calls share.

    A script creates one per workflow, such as one model's load, calibration and export, and
    passes it to each ModelOpt call as ``modelopt_session=``. The calls read the facts they need
    from it rather than off the module they are handed, which may be only a part of the
    workflow's model, and record there what they hand on. A call given none reads the facts off
    that module, as ModelOpt always has (:meth:`from_model`).
    """

    model: SessionModelInfo | None = None
    """The workflow's model, read off its root (:meth:`SessionModelInfo.of`); ``None`` until the
    load or the script sets it."""

    run: SessionRunState = field(default_factory=SessionRunState)
    """What the workflow's calls hand on to one another."""

    distributed: SessionDistribution = field(default_factory=SessionDistribution)
    """How the workflow's model is distributed."""

    @classmethod
    def from_model(cls, model: object) -> "ModelOptSession":
        """Read the session a call given none works with off ``model``, the module it is handed.

        Besides the model's own config, that is what earlier calls given none left on the model for
        later ones: the checkpoint and plan its load recorded, and the layerwise export a
        calibration started.
        """
        # Deferred: modelopt.torch.utils.distributed imports torch.distributed's whole API.
        from modelopt.torch.utils.distributed import recorded_distribution_plan

        # An exporter exists only once its module is imported, so this never imports the export.
        layerwise = sys.modules.get("modelopt.torch.export.layerwise_export")
        exporter = (
            None if layerwise is None else getattr(model, layerwise.LAYERWISE_EXPORTER_ATTR, None)
        )
        is_module = isinstance(model, torch.nn.Module)
        return cls(
            model=SessionModelInfo.of(model),
            run=SessionRunState(source=_recorded_source(model), layerwise_exporter=exporter),
            distributed=SessionDistribution(
                plan=recorded_distribution_plan(model) if is_module else None
            ),
        )

    @classmethod
    def resolve(
        cls, modelopt_session: "ModelOptSession | None", model: object
    ) -> "ModelOptSession":
        """Return ``modelopt_session``, or for a call given none, the session read off ``model``.

        A public entry point's first step. The functions it calls take the facts it resolved and
        never resolve a session themselves.

        Raises:
            ValueError: if ``modelopt_session`` does not say what its workflow's model is.
        """
        if modelopt_session is None:
            return cls.from_model(model)
        if modelopt_session.model is None:
            raise ValueError(
                "The ModelOptSession passed in does not describe its workflow's model. Load the "
                "model with load_pretrained(..., modelopt_session=...), which fills the session in, "
                "or set modelopt_session.model = SessionModelInfo.of(root_model)."
            )
        return modelopt_session


def _recorded_source(model: object) -> SourceCheckpoint | None:
    """The checkpoint a load recorded on ``model``, for a call given no session.

    :func:`~modelopt.torch.utils.plugins.model_load_utils.record_unplaced_source_keys` records it.
    """
    path = getattr(model, "_modelopt_source_checkpoint", None)
    if path is None:
        return None
    keys = getattr(model, "_modelopt_unplaced_source_keys", None) or ()
    return SourceCheckpoint(str(path), tuple(keys))
