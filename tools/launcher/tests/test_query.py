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

"""How common/query.py handles thinking and saves rows, and the limit vllm/query.sh passes it.

The script runs at import and needs ``openai`` and ``datasets``, so it runs as a subprocess
against minimal stand-ins for both: the fake client records every request.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_COMMON = Path(__file__).resolve().parents[1] / "common"
_QUERY = _COMMON / "query.py"

_OPENAI = """
import json, os

class _Message:
    content = "answer"

class _Completion:
    choices = [
        type("Choice", (), {"message": _Message,
                            "finish_reason": os.environ["FINISH_REASON"]})
    ]

class _BadRequest(Exception):
    status_code = 400

class _Completions:
    def create(self, **kwargs):
        with open(os.environ["REQUEST_LOG"], "a") as f:
            f.write(json.dumps(kwargs) + "\\n")
        if os.environ["REJECT"] and kwargs["messages"][-1]["content"].startswith("Too long"):
            raise _BadRequest(os.environ["REJECT"])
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
        return [row[i] for row in self.rows] if isinstance(i, str) else self.rows[i]
    def select(self, idx):
        return Dataset([self.rows[i] for i in idx])
    def shard(self, num_shards, index):
        return Dataset(self.rows[index::num_shards])
    def map(self, fn, num_proc=None):
        return Dataset([{**row, **fn(dict(row))} for row in self.rows])
    def filter(self, fn, num_proc=None):
        return Dataset([row for row in self.rows if fn(row)])
    def to_json(self, path):
        with open(path, "w") as f:
            f.writelines(json.dumps(row) + "\\n" for row in self.rows)

def load_dataset(fmt, data_files, split):
    with open(data_files[split]) as f:
        return Dataset([json.loads(line) for line in f])
"""


def _query(tmp_path, shard_id, *flags, finish_reason="stop", reject="", messages=None, stats=None):
    """Generate one shard of a two-row, two-shard dataset. Returns (requests, saved rows).

    ``messages`` is each row's conversation (default: one user turn, "Hi"). A non-empty
    ``reject`` is the 400 message the server returns for a turn starting "Too long". ``stats``,
    a dict, receives the shard's ``.done`` counts.
    """
    stubs = tmp_path / "stubs"
    stubs.mkdir(exist_ok=True)
    (stubs / "openai.py").write_text(_OPENAI)
    (stubs / "datasets.py").write_text(_DATASETS)
    data = tmp_path / "prompts.jsonl"
    row = json.dumps({"messages": messages or [{"role": "user", "content": "Hi"}]})
    data.write_text(f"{row}\n{row}\n")  # one row per shard; an empty shard fails the script
    log = tmp_path / "requests.jsonl"
    log.unlink(missing_ok=True)
    save = tmp_path / f"out{shard_id}"
    subprocess.run(
        [sys.executable, str(_QUERY), "http://x/v1", "target", "--data", str(data),
         "--save", str(save), "--shard-id", str(shard_id), "--num-shards", "2", *flags],
        env={"PYTHONPATH": str(stubs), "REQUEST_LOG": str(log), "FINISH_REASON": finish_reason,
             "REJECT": reject},
        check=True,
        capture_output=True,
    )  # fmt: skip
    requests = [json.loads(line) for line in log.read_text().splitlines()]
    rows = [
        json.loads(line) for line in (save / f"shard_{shard_id}.jsonl").read_text().splitlines()
    ]
    if stats is not None:
        stats.update(json.loads((save / f"shard_{shard_id}.done").read_text()))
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


def test_template_switch_with_thinking_on_sends_and_records_it(tmp_path):
    """Thinking on is sent and saved too, never left to a template whose default may be off."""
    requests, rows = _query(tmp_path, 0, "--thinking", "on", "--thinking-switch", "template")
    assert requests[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert json.loads(rows[0]["chat_template_kwargs"]) == {"enable_thinking": True}


@pytest.mark.parametrize(
    ("flags", "finish_reason", "saved", "counts"),
    [
        ((), "stop", 1, {"no_response": 0, "length_limited": 0}),
        ((), "length", 0, {"no_response": 0, "length_limited": 1}),
        (("--keep-length-limited",), "length", 1, {"no_response": 0, "length_limited": 1}),
        # The length estimate stops the turn before it is sent.
        (("--max-tokens", "8", "--max-total-length", "4"), "stop", 0,
         {"no_response": 1, "length_limited": 0}),
    ],
)  # fmt: skip
def test_saves_only_rows_with_a_complete_response(tmp_path, flags, finish_reason, saved, counts):
    """Rows cut off at --max-tokens or with no response are dropped, and counted."""
    stats = {}
    _, rows = _query(tmp_path, 0, *flags, finish_reason=finish_reason, stats=stats)
    assert len(rows) == saved
    assert stats == {"rows": 1, "saved": saved, **counts}
    if saved:
        assert rows[0]["finish_reason"] == finish_reason


@pytest.mark.parametrize("answered", [0, 1])
def test_a_turn_the_server_rejects_is_not_saved(tmp_path, answered):
    """A context-length 400 ends the row, which keeps only its answered turns."""
    earlier = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "old"}]
    messages = [*earlier * answered, {"role": "user", "content": "Too long"}]
    stats = {}
    _, rows = _query(
        tmp_path, 0, reject="Prompt is longer than the maximum model length of 8192.",
        messages=messages, stats=stats,
    )  # fmt: skip
    assert stats == {"rows": 1, "saved": answered, "no_response": 1 - answered, "length_limited": 0}
    if answered:
        assert [m["role"] for m in rows[0]["messages"]] == ["user", "assistant"]


@pytest.mark.parametrize(("marker", "redone"), [("done\n", True), ('{"rows": 1}\n', False)])
def test_a_shard_is_skipped_only_if_its_marker_has_the_counts(tmp_path, marker, redone):
    """An older ``done`` marker, or one written only in part, does not mark its shard done."""
    save = tmp_path / "out0"
    save.mkdir()
    (save / "shard_0.jsonl").write_text("")
    (save / "shard_0.done").write_text(marker)
    requests, _ = _query(tmp_path, 0)
    assert bool(requests) == redone


@pytest.mark.parametrize(
    ("args", "max_total_length"),
    [
        (["--max-model-len", "16384", "--"], "16384"),
        (["--max-model-len=16384", "--"], "16384"),
        (["--max-model-len", "16384", "--", "--max-total-length", "4096"], "4096"),
    ],
)
def test_query_sh_passes_the_server_limit_to_query_py(tmp_path, args, max_total_length):
    """query.py gets the server's --max-model-len as --max-total-length unless it has its own."""
    (tmp_path / "common" / "vllm").mkdir(parents=True)
    for name in ("service_utils.sh", "vllm/query.sh"):
        shutil.copy(_COMMON / name, tmp_path / "common" / name)
    (tmp_path / "common" / "query.py").write_text(
        f"import sys; open({str(tmp_path / 'query_args')!r}, 'w').write('\\n'.join(sys.argv))"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # exec, so query.sh's kill stops the stub server.
    for tool, body in (("pip", "exit 0"), ("pip3", "exit 0"), ("curl", "echo 200"),
                       ("vllm", "exec sleep 30")):  # fmt: skip
        (bin_dir / tool).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / tool).chmod(0o755)
    subprocess.run(
        ["bash", "common/vllm/query.sh", "--model", "target", *args],
        cwd=tmp_path, env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        check=True, capture_output=True, timeout=20,
    )  # fmt: skip
    query_args = (tmp_path / "query_args").read_text().split("\n")
    assert query_args.count("--max-total-length") == 1
    assert query_args[query_args.index("--max-total-length") + 1] == max_total_length
