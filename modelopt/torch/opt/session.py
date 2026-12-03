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

__all__ = ["ModelOptSession", "SessionModelInfo"]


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

    components: Mapping[str, "SessionModelInfo"] = field(default_factory=dict)
    """A diffusion pipeline's model components by name, each read off itself."""

    @classmethod
    def of(cls, model: object) -> "SessionModelInfo":
        """Read the config of ``model``: a model, or a diffusion pipeline with its components."""
        components = getattr(model, "components", None)
        if not isinstance(model, torch.nn.Module) and isinstance(components, Mapping):
            return cls(
                components={
                    name: cls.of(component)
                    for name, component in components.items()
                    if isinstance(component, torch.nn.Module)
                }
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
        return cls(hf_config=config if is_hf_config else None, model_type=hf_model_type(model))


@dataclass(eq=False)
class ModelOptSession:
    """A ModelOpt workflow's session: what the workflow's calls share.

    A script creates one per workflow, such as one model's load, calibration and export, and
    passes it to each ModelOpt call as ``modelopt_session=``. The calls read the facts they need
    from it rather than off the module they are handed, which may be only a part of the
    workflow's model. A call given none reads them off that module, as ModelOpt always has
    (:meth:`from_model`).
    """

    model: SessionModelInfo | None = None
    """The workflow's model, read off its root (:meth:`SessionModelInfo.of`); ``None`` until a script
    sets it."""

    @classmethod
    def from_model(cls, model: object) -> "ModelOptSession":
        """Read the session a call given none works with off ``model``, the module it is handed."""
        return cls(model=SessionModelInfo.of(model))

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
                "The ModelOptSession passed in does not describe its workflow's model. Set "
                "modelopt_session.model = SessionModelInfo.of(model) on the workflow's root model "
                "first, or create the session with ModelOptSession.from_model(model)."
            )
        return modelopt_session
