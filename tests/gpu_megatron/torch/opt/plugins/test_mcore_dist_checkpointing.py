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
from unittest.mock import patch

import pytest
import torch

from modelopt.torch.opt.plugins import mcore_dist_checkpointing as checkpoint


def _test_sharded_save_refuses_on_all_ranks(tmp_path, rank, size):
    class Stage(torch.nn.Module):
        def modelopt_validate_checkpoint(self):
            if rank == 1:
                raise NotImplementedError("Stage has non-scalar checkpoint state.")

    model = Stage()
    checkpoint.mto.ModeloptStateManager(model, init_state=True)
    with (
        patch.object(
            checkpoint.dist_checkpointing,
            "save",
            side_effect=AssertionError("A peer reached the writer after validation failed."),
        ),
        pytest.raises((NotImplementedError, RuntimeError), match="non-scalar checkpoint"),
    ):
        checkpoint.save_sharded_modelopt_state.__wrapped__([model], tmp_path)
    assert not (tmp_path / "modelopt_state").exists()


def test_sharded_save_refuses_on_all_ranks(tmp_path, dist_workers_size_2):
    dist_workers_size_2.run(partial(_test_sharded_save_refuses_on_all_ranks, tmp_path))


@pytest.mark.parametrize("read_saved_layout", [False, True], ids=["deferred", "checked"])
@pytest.mark.parametrize(
    "metadata", [None, {"singleton_local_shards": False}], ids=["default", "legacy"]
)
def test_extra_state_restore_applies_agreed_layout(monkeypatch, read_saved_layout, metadata):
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
    expected_metadata = metadata

    def load_extra_state(loaded_model, checkpoint_name, prefix, metadata=None):
        assert loaded_model is model and checkpoint_name == "checkpoint" and prefix == ""
        assert metadata is expected_metadata
        return {"layer._extra_state": shard}, {"layer._extra_state": saved_state}

    monkeypatch.setattr(checkpoint, "_load_extra_state", load_extra_state)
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
    checkpoint._load_extra_state_from_sharded_checkpoint(model, "checkpoint", "", metadata=metadata)

    assert agreed and model.layer.applied == expected
    assert not model.layer._modelopt_sharded_extra_state_restore


def test_failed_mode_restore_refuses_a_retry(monkeypatch, tmp_path):
    """A restore that fails while replaying modes leaves the model refusing a retry."""
    (tmp_path / "modelopt_state").mkdir()
    monkeypatch.setattr(
        checkpoint.dist_checkpointing,
        "load_common_state_dict",
        lambda _: {"modelopt_version": "0", "modelopt_state_dict": []},
    )
    monkeypatch.setattr(checkpoint, "_validate_modelopt_state", lambda _: None)

    def convert_then_fail(model, state):
        model[0] = torch.nn.Linear(2, 2)  # Converted partway.
        raise ValueError("mode check failed")

    monkeypatch.setattr(checkpoint.mto, "restore_from_modelopt_state", convert_then_fail)
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    restore = checkpoint.restore_sharded_modelopt_state.__wrapped__
    with pytest.raises(ValueError, match="mode check failed"):
        restore([model], tmp_path)
    with pytest.raises(RuntimeError, match="partly restored"):
        restore([model], tmp_path)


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
