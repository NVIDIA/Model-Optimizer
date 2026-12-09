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

import io
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from modelopt.torch.opt.plugins import mcore_dist_checkpointing as checkpoint


@pytest.mark.parametrize("read_saved_layout", [False, True], ids=["deferred", "checked"])
def test_extra_state_restore_applies_agreed_layout(monkeypatch, read_saved_layout):
    """Saved tensor metadata can refine a deferred layout before agreement and application."""
    deferred_layout = (False, None)
    checked_layout = (True, {"rows": (2, 4)})
    expected = checked_layout if read_saved_layout else deferred_layout
    agreed = False

    class LayoutModule(torch.nn.Module):
        modelopt_set_extra_state_callbacks = ()
        applied = None

        def set_extra_state(self, state):
            if getattr(self, "scheduled", False):
                return
            self.scheduled = True
            assert self._modelopt_sharded_extra_state_restore
            assert checkpoint._defer_layout(
                partial(self.modelopt_apply_checkpoint_layout, deferred_layout),
                self,
                deferred_layout,
            )

        def modelopt_read_checkpoint_layout(self, state, check_only=False, saved=None):
            assert state == {"layout": "saved"}
            assert check_only and not agreed
            assert saved == {"weight_quantizer._amax": (2, 1)}
            return checked_layout

        def modelopt_check_saved_tensors(self, saved, layout=None):
            assert saved == {"weight_quantizer._amax"}
            assert layout == expected
            assert self.applied is None

        def modelopt_apply_checkpoint_layout(self, layout):
            assert agreed
            self.applied = layout

    model = torch.nn.Module()
    model.layer = LayoutModule()
    if not read_saved_layout:
        model.layer.modelopt_read_checkpoint_layout = None
    extra_state = io.BytesIO()
    torch.save({"layout": "saved"}, extra_state)
    saved_state = torch.tensor(list(extra_state.getvalue()), dtype=torch.uint8)
    shard = SimpleNamespace(key="layer._extra_state", global_offset=())
    monkeypatch.setattr(
        checkpoint,
        "_load_extra_state",
        lambda *args: ({"layer._extra_state": shard}, {"layer._extra_state": saved_state}),
    )
    monkeypatch.setattr(
        checkpoint.dist_checkpointing,
        "load_tensors_metadata",
        lambda *args: {"layer.weight_quantizer._amax": SimpleNamespace(global_shape=(2, 1))},
    )
    agree_layouts = checkpoint._agree_layouts

    def agree(layouts):
        nonlocal agreed
        assert model.layer.applied is None
        assert layouts == {"layer._extra_state@()": ([], None, checkpoint._comparable(expected))}
        agree_layouts(layouts)
        agreed = True

    monkeypatch.setattr(checkpoint, "_agree_layouts", agree)
    checkpoint._load_extra_state_from_sharded_checkpoint(model, "checkpoint", "")

    assert agreed and model.layer.applied == expected
    assert not model.layer._modelopt_sharded_extra_state_restore


@pytest.mark.parametrize(
    "name",
    [
        "remove_per_module_state",
        "save_modelopt_state",
        "restore_modelopt_state",
        "save_sharded_modelopt_state",
        "restore_sharded_modelopt_state",
    ],
)
def test_public_functions_are_deprecated(monkeypatch, name):
    """Each public function warns that the plugin is deprecated, naming its replacement."""
    fn = getattr(checkpoint, name)
    assert hasattr(fn, "__wrapped__")
    if name.startswith(("save_sharded", "restore_sharded")):
        return  # These need a distributed checkpoint; the decorator is the same.
    args = {
        "remove_per_module_state": ({},),
        "save_modelopt_state": ([torch.nn.Linear(2, 2)], {}),
        "restore_modelopt_state": ([torch.nn.Linear(2, 2)], {}),
    }[name]
    monkeypatch.setattr(
        checkpoint.mpu, "set_virtual_pipeline_model_parallel_rank", lambda rank: None
    )
    with pytest.warns(FutureWarning, match=rf"mcore_dist_checkpointing\.{name} is deprecated"):
        fn(*args)
