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

"""DFlash model to support block-wise parallel speculative decoding."""

from modelopt.torch.opt.dynamic import DynamicModule


class DFlashModel(DynamicModule):
    """Base DFlash Model."""

    def _setup(self):
        """Register temporary attributes for the DFlash module."""
        self._register_temp_attribute("dflash_module", None)

    @classmethod
    def check_config(cls, model, config):
        """Raise if ``config`` can't convert ``model``; runs before conversion modifies it."""

    def modify(self, config):
        """Base DFlash Model modify function. Child class should implement the details."""
        self.dflash_offline = config.dflash_offline
        self.dflash_block_size = config.dflash_block_size
        self.dflash_freeze_base_model = config.dflash_freeze_base_model
        self.dflash_loss_decay_factor = config.dflash_loss_decay_factor
        self.dflash_loss_objective = config.dflash_loss_objective
        self.dflash_dpace_alpha = config.dflash_dpace_alpha
        # dflash_dpace_alpha range is validated on DFlashConfig at construction time.
        # Which of these three weights the block positions is reported by
        # HFDFlashModel.modify, the first place that knows if the variant pins the scheme.
        self.dflash_self_logit_distillation = config.dflash_self_logit_distillation
        self.dflash_num_anchors = config.dflash_num_anchors
        self.dflash_report_acc = config.dflash_report_acc
        self.dflash_use_torch_compile = config.dflash_use_torch_compile
        self.dflash_swa_window_size = config.dflash_swa_window_size
        self.dflash_draft_attention = config.dflash_draft_attention
        self.dflash_attention_sink = config.dflash_attention_sink
        self.dflash_init_checkpoint = config.dflash_init_checkpoint
        self.dflash_use_flex_attention = config.dflash_use_flex_attention
        self.dflash_export_rope_scaling = config.dflash_export_rope_scaling
