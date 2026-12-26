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

"""SoloSpec model: the base model is the verifier and, with its LoRA enabled, the drafter."""

from modelopt.torch.opt.dynamic import DynamicModule

__all__ = ["SoloSpecModel"]


class SoloSpecModel(DynamicModule):
    """Base SoloSpec model; framework plugins implement ``modify`` details."""

    @classmethod
    def check_convertible(cls, model, config) -> None:
        """Raise if ``model`` cannot become this SoloSpec model under ``config``.

        Runs before the class swap and changes neither ``model`` nor ``config``, so a refusal leaves
        the model's class and parameters as they were. The base class accepts every model.
        """

    def _setup(self):
        pass

    def modify(self, config):
        """Store the SoloSpec settings on the model."""
        for field in type(config).model_fields:
            setattr(self, field, getattr(config, field))
