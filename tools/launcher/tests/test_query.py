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

"""How common/query.py turns thinking on or off.

The script runs at import and needs ``openai`` and ``datasets``, so it runs as a subprocess
against minimal stand-ins for both: the fake client records every request.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

_QUERY = Path(__file__).resolve().parents[1] / "common" / "query.py"

_OPENAI = """
import json, os

class _Message:
    content = "answer"

class _Completion:
    choices = [type("Choice", (), {"message": _Message})]

class _Completions:
    def create(self, **kwargs):
        with open(os.environ["REQUEST_LOG"], "a") as f:
            f.write(json.dumps(kwargs) + "\\n")
        return _Completion()

class OpenAI:
    def __init__(self, base_url=None):
        self.chat = type("Chat", (), {"completions": _Completions()})
"""

_DATASETS = """
import json

class Dataset:
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        return self.rows[i]
    def select(self, idx):
        return Dataset([self.rows[i] for i in idx])
    def shard(self, num_shards, index):
        return Dataset(self.rows[index::num_shards])
    def map(self, fn, num_proc=None):
        return Dataset([{**row, **fn(dict(row))} for row in self.rows])
    def to_json(self, path):
        with open(path, "w") as f:
            f.writelines(json.dumps(row) + "\\n" for row in self.rows)

def load_dataset(fmt, data_files, split):
    with open(data_files[split]) as f:
        return Dataset([json.loads(line) for line in f])
"""


def _query(tmp_path, shard_id, *flags):
    """Generate one shard of a two-row, two-shard dataset. Returns (requests, saved rows)."""
    stubs = tmp_path / "stubs"
    stubs.mkdir(exist_ok=True)
    (stubs / "openai.py").write_text(_OPENAI)
    (stubs / "datasets.py").write_text(_DATASETS)
    data = tmp_path / "prompts.jsonl"
    row = json.dumps({"messages": [{"role": "user", "content": "Hi"}]})
    data.write_text(f"{row}\n{row}\n")  # one row per shard; an empty shard fails the script
    log = tmp_path / "requests.jsonl"
    log.unlink(missing_ok=True)
    save = tmp_path / f"out{shard_id}"
    subprocess.run(
        [sys.executable, str(_QUERY), "http://x/v1", "target", "--data", str(data),
         "--save", str(save), "--shard-id", str(shard_id), "--num-shards", "2", *flags],
        env={"PYTHONPATH": str(stubs), "REQUEST_LOG": str(log)},
        check=True,
        capture_output=True,
    )  # fmt: skip
    requests = [json.loads(line) for line in log.read_text().splitlines()]
    rows = [
        json.loads(line) for line in (save / f"shard_{shard_id}.jsonl").read_text().splitlines()
    ]
    return requests[1:], rows  # the first request is the warm-up


def _user_text(request):
    return request["messages"][-1]["content"]


def test_default_turns_thinking_off_on_even_shards_with_the_suffix(tmp_path):
    """Unchanged behavior: Qwen3's /no_think suffix, on even-numbered shards only."""
    requests, rows = _query(tmp_path, 0)
    assert _user_text(requests[0]) == "Hi /no_think"
    assert "extra_body" not in requests[0]
    assert rows[0]["messages"][0]["content"] == "Hi /no_think"
    assert "chat_template_kwargs" not in rows[0]
    requests, _ = _query(tmp_path, 1)
    assert _user_text(requests[0]) == "Hi"


@pytest.mark.parametrize(("shard_id", "thinking", "off"), [(0, "on", False), (1, "off", True)])
def test_thinking_flag_applies_to_every_shard(tmp_path, shard_id, thinking, off):
    """'on' and 'off' override the even/odd shard split of the default."""
    requests, _ = _query(tmp_path, shard_id, "--thinking", thinking)
    assert _user_text(requests[0]).endswith("/no_think") is off


def test_template_switch_leaves_the_prompt_alone_and_records_the_kwargs(tmp_path):
    """No suffix reaches the server or the saved prompt; the kwargs do, per row."""
    requests, rows = _query(tmp_path, 1, "--thinking", "off", "--thinking-switch", "template")
    assert _user_text(requests[0]) == "Hi"
    assert requests[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert rows[0]["messages"][0]["content"] == "Hi"
    assert json.loads(rows[0]["chat_template_kwargs"]) == {"enable_thinking": False}


def test_template_switch_with_thinking_on_sends_nothing_extra(tmp_path):
    """With thinking on, no kwargs reach the server and the row saves an empty string."""
    requests, rows = _query(tmp_path, 0, "--thinking", "on", "--thinking-switch", "template")
    assert "extra_body" not in requests[0]
    assert rows[0]["chat_template_kwargs"] == ""
