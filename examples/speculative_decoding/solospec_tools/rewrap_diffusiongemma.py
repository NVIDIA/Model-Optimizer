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

"""Gemma-4-26B-A4B-it with the decoder of DiffusionGemma-26B-A4B-it as its language model.

SoloSpec trains DiffusionGemma-26B-A4B as it decodes causally, from this checkpoint: everything of
google/gemma-4-26B-A4B-it (its config, tokenizer and processor files, and every tensor outside
``model.language_model.``), with each ``model.language_model.<k>`` taken from ``model.decoder.<k>``
of google/diffusiongemma-26B-A4B-it. The decoder's self-conditioning block
(``model.decoder.self_conditioning.``), which a causal decode does not run, and the rest of
DiffusionGemma are left out. Refuses unless the decoder's other tensors map one to one onto the
language model's, with their shapes and dtypes. Works shard by shard, holding one of Gemma-4's
shards in memory::

    python rewrap_diffusiongemma.py --gemma4 <gemma-4-26B-A4B-it> \\
        --diffusiongemma <diffusiongemma-26B-A4B-it> --output <new directory>
"""

import argparse
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from modelopt.torch.utils.plugins.hf_checkpoint_utils import (
    copy_non_safetensor_files_from_ckpt,
    indexed_weight_map,
)

_INDEX = "model.safetensors.index.json"
_LANGUAGE_MODEL = "model.language_model."
_DECODER = "model.decoder."
_SELF_CONDITIONING = "model.decoder.self_conditioning."


class _Checkpoint:
    """A safetensors checkpoint directory, read one tensor at a time."""

    def __init__(self, path):
        self.path = Path(path)
        self.weight_map = indexed_weight_map(self.path)
        if not self.weight_map:
            raise FileNotFoundError(f"{path} holds neither {_INDEX} nor model.safetensors")
        self._shards = {
            name: safe_open(self.path / name, "pt") for name in set(self.weight_map.values())
        }

    def __getitem__(self, key):
        return self._shards[self.weight_map[key]].get_tensor(key)

    def header(self, key):
        """The dtype name and shape of a tensor, read without its data."""
        tensor = self._shards[self.weight_map[key]].get_slice(key)
        return tensor.get_dtype(), tensor.get_shape()


def _decoder_keys(gemma4, diffusiongemma):
    """The DiffusionGemma decoder tensor that replaces each language-model tensor of Gemma-4."""
    decoder_keys = {
        _LANGUAGE_MODEL + key.removeprefix(_DECODER): key
        for key in diffusiongemma.weight_map
        if key.startswith(_DECODER) and not key.startswith(_SELF_CONDITIONING)
    }
    language_model = {key for key in gemma4.weight_map if key.startswith(_LANGUAGE_MODEL)}
    unpaired = sorted(language_model ^ decoder_keys.keys())
    differ = sorted(
        key
        for key in language_model & decoder_keys.keys()
        if gemma4.header(key) != diffusiongemma.header(decoder_keys[key])
    )
    if unpaired or differ:
        raise ValueError(
            f"The {_DECODER} tensors of --diffusiongemma do not map one to one onto the "
            f"{_LANGUAGE_MODEL} tensors of --gemma4: {len(unpaired)} have no counterpart, e.g. "
            f"{unpaired[:3]}, and {len(differ)} differ in shape or dtype, e.g. {differ[:3]}; pass "
            "the checkpoints of gemma-4-26B-A4B-it and diffusiongemma-26B-A4B-it"
        )
    return decoder_keys


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gemma4", required=True, help="The gemma-4-26B-A4B-it directory.")
    parser.add_argument(
        "--diffusiongemma", required=True, help="The diffusiongemma-26B-A4B-it directory."
    )
    parser.add_argument("--output", required=True, help="A new directory for the checkpoint.")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        parser.error(f"--output {output} exists; pass a new directory")

    gemma4, diffusiongemma = _Checkpoint(args.gemma4), _Checkpoint(args.diffusiongemma)
    decoder_keys = _decoder_keys(gemma4, diffusiongemma)

    output.mkdir(parents=True)
    copy_non_safetensor_files_from_ckpt(gemma4.path, output)
    if (gemma4.path / _INDEX).exists():
        shutil.copy(gemma4.path / _INDEX, output / _INDEX)
    for shard in sorted(set(gemma4.weight_map.values())):
        tensors = {
            key: diffusiongemma[decoder_keys[key]] if key in decoder_keys else gemma4[key]
            for key, name in gemma4.weight_map.items()
            if name == shard
        }
        save_file(tensors, output / shard, metadata={"format": "pt"})
        print(f"wrote {shard}", flush=True)
    print(f"{len(decoder_keys)} language-model tensors taken from the decoder into {output}")


if __name__ == "__main__":
    main()
