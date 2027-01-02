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

import json
import runpy
from pathlib import Path

prepare_data = runpy.run_path(str(Path(__file__).parents[3] / "examples/qaopd/prepare_data.py"))


def test_prepare_skips_non_object_rows(tmp_path):
    source = {
        "key": "math",
        "id": "fixture/math",
        "revision": "fixture",
        "file": "math.jsonl",
        "weight": 1,
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
    }
    rows = [
        {
            "license": source["license"],
            "messages": [
                {"role": "user", "content": f"Question {i}"},
                {"role": "assistant", "content": "Earlier context"},
                {"role": "user", "content": f"Follow-up {i}"},
                {"role": "assistant", "content": "FINAL_REFERENCE", "reasoning_content": "SECRET"},
            ],
        }
        for i in range(4)
    ]
    inputs = tmp_path / "math.jsonl"
    valid = b"".join(prepare_data["encode"](row) for row in rows)
    malformed = b'null\n[]\n"string"\n123\ntrue\n'
    inputs.write_bytes(malformed + valid)
    outputs, manifest = prepare_data["prepare"]([source], 2, 2, 42, 32, 4096, tmp_path)
    inputs.write_bytes(valid)
    clean_outputs, _ = prepare_data["prepare"]([source], 2, 2, 42, 32, 4096, tmp_path)
    assert outputs == clean_outputs
    assert manifest["sources"][0]["rejected"] == {"non-object record": 5}
    train = [json.loads(row) for row in outputs["train.jsonl"].splitlines()]
    heldout = [json.loads(row) for row in outputs["heldout.jsonl"].splitlines()]
    assert len(train) == len(heldout) == 2
    assert {row["id"] for row in train}.isdisjoint(row["id"] for row in heldout)
    assert all(row["messages"][-1]["role"] == "user" for row in train + heldout)
    assert all(row["messages"][1]["content"] == "Earlier context" for row in train + heldout)
    assert b"FINAL_REFERENCE" not in b"".join(outputs.values())
    assert b"SECRET" not in b"".join(outputs.values())
