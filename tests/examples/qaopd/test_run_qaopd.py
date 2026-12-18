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

import runpy
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

run_qaopd = runpy.run_path(str(Path(__file__).parents[3] / "examples/qaopd/run_qaopd.py"))


def test_config_write_failure_allows_retry(tmp_path, monkeypatch):
    original_open = Path.open

    @contextmanager
    def interrupted_open(path, mode="r", *args, **kwargs):
        with original_open(path, mode, *args, **kwargs) as stream:
            if mode not in ("w", "x"):
                yield stream
                return

            def write(contents):
                stream.write(contents[:3])
                stream.flush()
                raise OSError("interrupted write")

            yield SimpleNamespace(write=write)

    write_config = run_qaopd["write_config"]
    contents = "distillation:\n  max_num_steps: 2\n"
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", interrupted_open)
        with pytest.raises(OSError):
            write_config(tmp_path, "native", contents)
    assert not list(tmp_path.iterdir())
    path = write_config(tmp_path, "native", contents)
    assert path.read_text() == contents
    assert write_config(tmp_path, "native", contents) == path
    path.write_text("different configuration")
    with pytest.raises(ValueError):
        write_config(tmp_path, "native", contents)
    assert path.read_text() == "different configuration"
    assert list(tmp_path.iterdir()) == [path]
