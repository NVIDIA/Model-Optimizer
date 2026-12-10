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
"""Prepare a weightless DeepSeek-V4 HF layout reference for native-checkpoint export."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

__all__ = ["prepare_export_reference"]


def prepare_export_reference(source: Path, output: Path) -> None:
    """Copy local HF layout metadata, excluding encoded scale companions and all weights."""
    source, output = source.resolve(), output.resolve()
    config = json.loads((source / "config.json").read_text())
    index = json.loads((source / "model.safetensors.index.json").read_text())
    if config.get("model_type") != "deepseek_v4":
        raise ValueError("The source must be a DeepSeek-V4 HuggingFace directory.")
    quantization = config.get("quantization_config") or {}
    if quantization and quantization.get("quant_method") != "fp8":
        raise ValueError("Use a floating-point or official DeepSeek FP8/MXFP4 source.")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("The source must contain a nonempty safetensors weight_map.")
    if any(
        not isinstance(key, str) or not isinstance(shard, str) for key, shard in weight_map.items()
    ):
        raise ValueError("Safetensors tensor names and shard filenames must be strings.")
    if any(
        Path(shard).name != shard
        or "\\" in shard
        or "\0" in shard
        or not shard.endswith(".safetensors")
        for shard in weight_map.values()
    ):
        raise ValueError("Shard mappings must be simple .safetensors filenames.")
    scales = {key for key in weight_map if key.endswith(".scale")}
    for key in scales:
        if key.removesuffix(".scale") + ".weight" not in weight_map:
            raise ValueError(f"Encoded scale has no matching weight: {key}")
    index["weight_map"] = {key: shard for key, shard in weight_map.items() if key not in scales}
    if not index["weight_map"]:
        raise ValueError("The reference must retain native tensor names.")
    # The source byte count describes encoded weights, not this weightless reference.
    index.get("metadata", {}).pop("total_size", None)
    config.pop("quantization_config", None)
    config.update(expert_dtype="bf16", dtype="bfloat16", torch_dtype="bfloat16")

    names = {
        "LICENSE",
        "LICENSE.txt",
        "LICENSE.md",
        "NOTICE",
        "NOTICE.txt",
        "README.md",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "vocab.txt",
        "merges.txt",
    }
    metadata = [
        path
        for path in source.rglob("*")
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(source).parts)
        and (path.name in names or path.suffix in {".py", ".jinja", ".model", ".tiktoken"})
    ]
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("The output directory must be new or empty.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staged = Path(temporary)
        for path in metadata:
            destination = staged / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        (staged / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (staged / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
        if output.exists():
            output.rmdir()
        staged.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Existing local HF model directory."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New or empty layout-reference directory."
    )
    args = parser.parse_args()
    prepare_export_reference(args.source, args.output)
