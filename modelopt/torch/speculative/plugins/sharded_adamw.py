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

"""Whole-parameter state sharding for the DDP draft trainer."""

import torch
import torch.distributed as dist
from torch.distributed.optim import ZeroRedundancyOptimizer

from .master_weight_adamw import MasterWeightAdamW

__all__ = ["ShardedMasterWeightAdamW"]


class ShardedMasterWeightAdamW(ZeroRedundancyOptimizer):
    """Run master-weight AdamW once per parameter within each contiguous group of DDP ranks.

    DDP reduces gradients before clipping. ZeRO broadcasts updated model weights within
    the group. Call consolidate_state_dict on all group ranks before saving on its leader.
    """

    def __init__(self, params, shard_size, **kwargs):
        """Partition optimizer state across equal-size groups, preferably within each node."""
        if not dist.is_initialized() or shard_size < 2 or dist.get_world_size() % shard_size:
            raise ValueError("master_weight_shard_size must divide the DDP world size.")
        group, _ = dist.new_subgroups(group_size=shard_size)
        # Bucket views can change weight alignment and the gradients of compiled models.
        super().__init__(
            params,
            optimizer_class=MasterWeightAdamW,
            process_group=group,
            **kwargs,
        )
        # The trainer's precision check inspects the local state after the first update.
        self.state = self.optim.state
        self._fresh = True
        self._checkpoint = None

    def step(self, closure=None, **kwargs):
        """Apply the local update and invalidate any previous snapshot."""
        self._fresh = False
        self._checkpoint = None
        return super().step(closure, **kwargs)

    def consolidate_state_dict(self, to=0):
        """Collect FP32 state on the group writer without serializing large CUDA tensors."""
        self._checkpoint = None
        snapshot = torch.optim.Optimizer.state_dict(self)
        local = snapshot["state"]
        parameters = [p for group in self.param_groups for p in group["params"]]
        # Only exchange the layout as Python objects. A late first gradient means
        # the set of initialized parameters can differ between shards.
        layout = {i: (s["step"].item(), [k for k in s if k != "step"]) for i, s in local.items()}
        layouts: list[dict] = [{} for _ in range(self.world_size)]
        dist.all_gather_object(layouts, layout, group=self.process_group)
        state = {}
        for owner, entries in enumerate(layouts):
            src = dist.get_global_rank(self.process_group, owner)
            for i, (step, keys) in entries.items():
                if self.rank == to:
                    state[i] = {"step": torch.tensor(step, dtype=torch.float32)}
                for key in keys:
                    if self.rank == owner:
                        value = local[i][key].contiguous()
                    elif owner != to:
                        p = parameters[i]
                        value = torch.empty(p.shape, dtype=torch.float32, device=p.device)
                    else:
                        continue
                    if owner != to:
                        dist.broadcast(value, src=src, group=self.process_group)
                    if self.rank == to:
                        state[i][key] = value.to("cpu", copy=True)
        if self.rank == to:
            self._checkpoint = {**snapshot, "state": state}

    def state_dict(self):
        """Provide Accelerate's initial empty state or a complete, current checkpoint."""
        if self._fresh:
            return torch.optim.Optimizer.state_dict(self)
        if self._checkpoint is None:
            raise RuntimeError("Call consolidate_state_dict on all ranks before saving.")
        return self._checkpoint

    def load_state_dict(self, state_dict):
        """Load the owned parameters from an ordinary master-weight AdamW checkpoint."""
        # Loading through the outer optimizer would also cast a second state copy
        # to the model dtype. Let the master optimizer restore its own FP32 tensors.
        groups = []
        state = {}
        for group, local, saved in zip(
            self.param_groups, self.optim.param_groups, state_dict["param_groups"], strict=True
        ):
            indices = dict(zip(group["params"], saved["params"], strict=True))
            keys = [indices[p] for p in local["params"]]
            groups.append({**saved, "params": keys})
            state.update({k: state_dict["state"][k] for k in keys if k in state_dict["state"]})
        self.optim.load_state_dict({"param_groups": groups, "state": state})
        for group, local in zip(self.param_groups, self.optim.param_groups, strict=True):
            group.update({k: v for k, v in local.items() if k != "params"})
        self.state = self.optim.state
        self._fresh = not state_dict["state"]
        self._checkpoint = None
