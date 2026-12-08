# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""DFlash conversion/restore utilities."""

import warnings

from torch import nn

from modelopt.torch.opt.conversion import ModelLikeModule
from modelopt.torch.opt.dynamic import _DMRegistryCls
from modelopt.torch.opt.mode import ConvertReturnType, MetadataDict

from ..config import DFlashConfig

DFlashDMRegistry = _DMRegistryCls(prefix="DFlash")  # global instance for the registry
# Domino reuses the dflash mode/config/recipe but converts the base model to a
# DFlash module augmented with a causal correction head. It is selected via
# ``dflash_architecture_config.projector_type == "domino"`` and lives in its own
# registry so its wrapper (HFDominoModel) does not overwrite HFDFlashModel.
DominoDMRegistry = _DMRegistryCls(prefix="Domino")
# DSpark also reuses the dflash mode/config/recipe, converting the base model to a
# DFlash backbone augmented with a lightweight sequential (Markov) head and an
# optional confidence head. Selected via
# ``dflash_architecture_config.projector_type == "dspark"`` and kept in its own
# registry so its wrapper (HFDSparkModel) does not overwrite HFDFlashModel.
DSparkDMRegistry = _DMRegistryCls(prefix="DSpark")
# DFlash2 also reuses the dflash mode/config/recipe, converting the base model to a
# DFlash backbone whose sublayers are wrapped in grouped dynamic convolutions, plus a
# low-rank candidate selector. Selected via
# ``dflash_architecture_config.projector_type == "dflash2"`` and kept in its own
# registry so its wrapper (HFDFlash2Model) does not overwrite HFDFlashModel.
DFlash2DMRegistry = _DMRegistryCls(prefix="DFlash2")
# LiLiCorr also reuses the dflash mode/config/recipe, converting the base model to a
# DFlash backbone augmented with a reranker over the candidate lattice the backbone
# already produces. Selected via
# ``dflash_architecture_config.projector_type == "lilicorr"`` and kept in its own
# registry so its wrapper (HFLiLiCorrModel) does not overwrite HFDFlashModel.
LiLiCorrDMRegistry = _DMRegistryCls(prefix="LiLiCorr")

# dflash_architecture_config.projector_type -> the registry holding that variant's wrapper.
_REGISTRY_BY_PROJECTOR_TYPE = {
    None: DFlashDMRegistry,
    "dflash": DFlashDMRegistry,
    "domino": DominoDMRegistry,
    "dspark": DSparkDMRegistry,
    "dflash2": DFlash2DMRegistry,
    "lilicorr": LiLiCorrDMRegistry,
}

# Deprecated dflash_architecture_config keys (removed in 0.50), each with the model attribute
# that now fixes its value, and why.
_DEPRECATED_ARCHITECTURE_KEYS = {
    "shift_label": (
        "_label_shift",
        (
            "projector_type fixes the label alignment (dspark and domino predict the token at "
            "anchor + k + 1, the others the token at anchor + k)"
        ),
    ),
}


def _drop_deprecated_keys(arch_config: dict, dm_cls: type) -> dict:
    """Return ``arch_config`` without the deprecated keys, warning on each value ``dm_cls`` matches.

    A value ``dm_cls`` contradicts raises instead: it never took effect, so the run would not
    train what its config says.
    """
    for key in sorted(_DEPRECATED_ARCHITECTURE_KEYS.keys() & arch_config.keys()):
        attr, reason = _DEPRECATED_ARCHITECTURE_KEYS[key]
        if arch_config[key] != getattr(dm_cls, attr):
            raise ValueError(
                f"dflash_architecture_config.{key}={arch_config[key]!r} contradicts the model: "
                f"{reason}. Remove it."
            )
        warnings.warn(
            f"dflash_architecture_config.{key} is deprecated and will be removed in 0.50: "
            f"{reason}. Remove it.",
            FutureWarning,
            stacklevel=2,
        )
    return {k: v for k, v in arch_config.items() if k not in _DEPRECATED_ARCHITECTURE_KEYS}


def convert_to_dflash_model(model: nn.Module, config: DFlashConfig) -> ConvertReturnType:
    """Convert the model to a DFlash (or Domino) model as per `config`."""
    model = model.init_modellike() if isinstance(model, ModelLikeModule) else model

    # merge custom config with default config (lazy import to avoid circular)
    from .default_config import default_dflash_config

    custom_config = config.dflash_architecture_config
    config.dflash_architecture_config = {**default_dflash_config, **custom_config}

    projector_type = config.dflash_architecture_config.get("projector_type")
    registry = _REGISTRY_BY_PROJECTOR_TYPE.get(projector_type)
    if registry is None:
        supported = [name for name in _REGISTRY_BY_PROJECTOR_TYPE if name is not None]
        raise ValueError(
            f"Unsupported dflash_architecture_config.projector_type: {projector_type!r}. "
            f"Expected one of {supported} ('dflash' is the default)."
        )

    registry.register_subclass(type(model), "base_model_class")
    dm_cls = registry[type(model)]
    config.dflash_architecture_config = _drop_deprecated_keys(
        config.dflash_architecture_config, dm_cls
    )
    # Check before converting, which modifies the model in place, so a rejected config
    # leaves the caller's model unchanged.
    dm_cls.check_config(model, config)

    dflash_model = registry.convert(model)
    dflash_model.modify(config)

    # The width the draft was built at. Checkpoints saved before a draft could set its own
    # width have no metadata; restore_dflash_model rebuilds those at the base width.
    metadata = {"draft_hidden_size": dflash_model.dflash_config.hidden_size}
    return dflash_model, metadata


def restore_dflash_model(
    model: nn.Module, config: DFlashConfig, metadata: MetadataDict
) -> nn.Module:
    """Function for restoring a previously converted model to a DFlash model."""
    # Warm start is a one-time training-time init; the restored weights would overwrite it
    # anyway, and replaying it on the meta device would raise.
    config = config.model_copy(update={"dflash_init_checkpoint": None})
    # Unchecked: checkpoints saved before the deprecation carry values that never took effect.
    config.dflash_architecture_config = {
        k: v
        for k, v in config.dflash_architecture_config.items()
        if k not in _DEPRECATED_ARCHITECTURE_KEYS
    }
    if "draft_hidden_size" not in metadata and "hidden_size" in config.dflash_architecture_config:
        # Saved before a draft could set its own width: its hidden_size was ignored and the
        # draft built at the base model's width. Rebuild it that way so its weights load.
        warnings.warn(
            "This DFlash checkpoint was saved before drafts could set their own width, so its "
            f"dflash_architecture_config.hidden_size="
            f"{config.dflash_architecture_config['hidden_size']} was ignored and the draft was "
            "built at the base model's width. Restoring it at that width.",
            stacklevel=2,
        )
        config.dflash_architecture_config = {
            k: v for k, v in config.dflash_architecture_config.items() if k != "hidden_size"
        }
    return convert_to_dflash_model(model, config)[0]
