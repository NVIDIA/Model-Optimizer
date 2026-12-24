#!/usr/bin/env python3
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

"""Prepare a public prompt blend from a model recipe source manifest on CPU."""

import argparse
import hashlib
import json
import re
import urllib.request
from collections import Counter
from itertools import islice
from pathlib import Path

HERE = Path(__file__).resolve().parent


def encode(value):
    return (
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def convert(raw, source, max_prompt_chars):
    if not isinstance(raw, dict):
        raise ValueError("non-object record")
    if str(raw.get("license", "")).lower() != source["license"].lower():
        raise ValueError("license")
    if raw.get("tools") or raw.get("tool"):
        raise ValueError("tools")
    messages = raw.get("messages")
    if (
        not isinstance(messages, list)
        or len(messages) < 2
        or not all(isinstance(m, dict) for m in messages)
        or messages[-1].get("role") != "assistant"
    ):
        raise ValueError("missing final reference")
    prompt = []
    for message in messages[:-1]:
        role, content = message.get("role"), message.get("content")
        if (
            role not in ("system", "user", "assistant")
            or not isinstance(content, str)
            or message.get("tool_calls")
        ):
            raise ValueError("non-text or tool conversation")
        # Whitelist prompt context; no reasoning_content or source answer fields.
        prompt.append({"role": role, "content": content})
    if not prompt or prompt[-1]["role"] != "user":
        raise ValueError("prompt must end with user")
    if normalized(prompt[-1]["content"]) in ("", "-", "none", "null", "n/a"):
        raise ValueError("empty or placeholder question")
    if sum(len(m["content"]) for m in prompt) > max_prompt_chars:
        raise ValueError("prompt character budget")
    identity = sha(encode([{**m, "content": normalized(m["content"])} for m in prompt]))
    questions = "\n".join(m["content"] for m in prompt if m["role"] == "user")
    identities = {identity, sha(normalized(questions).encode())}
    if isinstance(raw.get("problem"), str) and raw["problem"].strip():
        identities.add(sha(normalized(raw["problem"]).encode()))
    if raw.get("question_id"):
        identities.add(sha(f"{source['id']}:{raw['question_id']}".encode()))
    attribution = {
        "dataset": source["id"],
        "revision": source["revision"],
        "file": source["file"],
        "component": source["key"],
        "license": source["license"],
        "license_url": source["license_url"],
        "changes": "Final assistant reference and reasoning fields removed; prompt context retained.",
        **{key: raw.get(key) for key in ("uuid", "url", "user_name", "user_url", "data_source")},
    }
    return {"id": identity, "messages": prompt, "attribution": attribution}, identities


def read_candidates(lines, source, max_source_rows, max_prompt_chars, seen):
    prefix_hash = hashlib.sha256()
    rows_read, bytes_read = 0, 0
    candidates = []
    rejected = Counter()
    for line in islice(lines, max_source_rows):
        prefix_hash.update(line)
        rows_read += 1
        bytes_read += len(line)
        try:
            row, identities = convert(json.loads(line), source, max_prompt_chars)
        except (ValueError, KeyError, TypeError) as exc:
            rejected[str(exc)] += 1
            continue
        if seen.intersection(identities):
            rejected["duplicate prompt or problem"] += 1
            continue
        seen.update(identities)
        candidates.append(row)
    return candidates, {
        "source": source,
        "source_rows_read": rows_read,
        "source_bytes_read": bytes_read,
        "source_prefix_sha256": prefix_hash.hexdigest(),
        "unique_candidates": len(candidates),
        "rejected": dict(sorted(rejected.items())),
    }


def allocate(count, sources):
    """Allocate exact integer counts with largest remainders and stable tie breaking."""
    total = sum(s["weight"] for s in sources)
    counts = [count * s["weight"] // total for s in sources]
    order = sorted(
        range(len(sources)),
        key=lambda i: (-(count * sources[i]["weight"] % total), sources[i]["key"]),
    )
    for i in order[: count - sum(counts)]:
        counts[i] += 1
    return counts


def prepare(
    sources, train_count, validation_count, seed, max_source_rows, max_prompt_chars, source_dir=None
):
    train_counts = allocate(train_count, sources)
    validation_counts = allocate(validation_count, sources)
    train, validation, receipts = [], [], []
    seen = set()
    for source, train_n, validation_n in zip(sources, train_counts, validation_counts):
        if source_dir:
            stream = (source_dir / f"{source['key']}.jsonl").open("rb")
        else:
            url = f"https://huggingface.co/datasets/{source['id']}/resolve/{source['revision']}/{source['file']}"
            stream = urllib.request.urlopen(url, timeout=60)
        with stream:
            candidates, receipt = read_candidates(
                stream, source, max_source_rows, max_prompt_chars, seen
            )
        needed = train_n + validation_n
        if len(candidates) < needed:
            raise ValueError(
                f"{source['key']}: only {len(candidates)} unique candidates in the bounded "
                f"prefix; need {needed}. Increase --max-source-rows or the prompt budget."
            )
        candidates.sort(key=lambda row: sha(f"{seed}:{row['id']}".encode()))
        train.extend(candidates[:train_n])
        validation.extend(candidates[train_n:needed])
        receipts.append({**receipt, "train_rows": train_n, "heldout_rows": validation_n})
    train.sort(key=lambda row: sha(f"{seed}:train:{row['id']}".encode()))
    validation.sort(key=lambda row: sha(f"{seed}:heldout:{row['id']}".encode()))
    calibration = [
        {"text": "\n".join(f"{m['role']}: {m['content']}" for m in row["messages"])}
        for row in train
    ]
    outputs = {
        "train.jsonl": b"".join(map(encode, train)),
        "heldout.jsonl": b"".join(map(encode, validation)),
        "calibration.jsonl": b"".join(map(encode, calibration)),
    }
    manifest = {
        "sources": receipts,
        "seed": seed,
        "sampling": (
            "Bounded raw prefix per source; license/text/character filtering; global prompt/"
            "question deduplication; largest-remainder source quotas for each split; seeded "
            "SHA256 ordering and disjoint slices. Not uniform corpus sampling."
        ),
        "max_source_rows": max_source_rows,
        "max_prompt_chars": max_prompt_chars,
        "train_rows": len(train),
        "heldout_rows": len(validation),
        "calibration": "Training prompt text only; no heldout prompts or reference completions.",
        "benchmark_decontamination": "Not established by this sample builder.",
        "files": {
            name: {"sha256": sha(data), "bytes": len(data)} for name, data in outputs.items()
        },
    }
    return outputs, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", type=Path, required=True, help="Model recipe sources.lock.json"
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "data")
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Read local <source key>.jsonl prefixes instead of HTTPS; verify their origin",
    )
    parser.add_argument("--train", type=int, default=32)
    parser.add_argument("--heldout", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-source-rows", type=int, default=256)
    parser.add_argument("--max-prompt-chars", type=int, default=4096)
    args = parser.parse_args()
    if min(args.train, args.heldout, args.max_source_rows, args.max_prompt_chars) <= 0:
        parser.error("Counts and character budget must be positive")
    if args.output_dir.exists():
        parser.error("Output directory already exists; choose a new path to preserve evidence")
    lock_bytes = args.sources.read_bytes()
    sources = json.loads(lock_bytes)["dataset"]["sources"]
    if not sources or len({s["key"] for s in sources}) != len(sources):
        parser.error("Dataset sources must be nonempty and have unique keys")
    if any(type(s["weight"]) is not int or s["weight"] <= 0 for s in sources):
        parser.error("Source weights must be positive integers")
    outputs, manifest = prepare(
        sources,
        args.train,
        args.heldout,
        args.seed,
        args.max_source_rows,
        args.max_prompt_chars,
        args.source_dir,
    )
    manifest["sources_lock_sha256"] = sha(lock_bytes)
    manifest["builder_sha256"] = sha(Path(__file__).read_bytes())
    manifest["source_access"] = (
        "Caller-supplied local prefix; verify origin independently"
        if args.source_dir
        else "HTTPS pinned dataset revisions"
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, data in outputs.items():
        (args.output_dir / name).write_bytes(data)
    (args.output_dir / "manifest.json").write_bytes(encode(manifest))
    print(
        json.dumps(
            {
                "train": manifest["train_rows"],
                "heldout": manifest["heldout_rows"],
                "sources": [
                    {
                        "key": s["source"]["key"],
                        "train": s["train_rows"],
                        "heldout": s["heldout_rows"],
                    }
                    for s in manifest["sources"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
