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

"""SoloSpec conversion/restore utilities."""

from torch import nn

from modelopt.torch.opt.conversion import ModelLikeModule
from modelopt.torch.opt.dynamic import _DMRegistryCls
from modelopt.torch.opt.mode import ConvertReturnType, MetadataDict

from ..config import SoloSpecConfig

__all__ = ["SoloSpecDMRegistry", "convert_to_solospec_model", "restore_solospec_model"]

SoloSpecDMRegistry = _DMRegistryCls(prefix="SoloSpec")  # global instance for the registry


def convert_to_solospec_model(model: nn.Module, config: SoloSpecConfig) -> ConvertReturnType:
    """Convert the model to a SoloSpec model as per ``config``."""
    model = model.init_modellike() if isinstance(model, ModelLikeModule) else model
    SoloSpecDMRegistry.register_subclass(type(model), "base_model_class")
    solospec_cls = SoloSpecDMRegistry[type(model)]
    # Before the class swap, so that a refusal leaves the model's class and parameters as they were.
    solospec_cls.check_convertible(model, config)
    solospec_model = solospec_cls.convert(model)
    solospec_model.modify(config)
    return solospec_model, {}


def restore_solospec_model(
    model: nn.Module, config: SoloSpecConfig, metadata: MetadataDict
) -> nn.Module:
    """Restore a converted SoloSpec model; the adapter weights come from the saved state."""
    assert not metadata, "No metadata expected!"
    config = config.model_copy(update={"solospec_init_adapter": None})
    return convert_to_solospec_model(model, config)[0]
