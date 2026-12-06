# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Export a HF checkpoint (with ModelOpt state) for deployment."""

import argparse
import json
from pathlib import Path

import torch

import modelopt.torch.opt as mto
from modelopt.torch.export import export_speculative_decoding
from modelopt.torch.speculative.mtp import load_native_mtp_for_export
from modelopt.torch.speculative.utils import (
    CONFIG_OVERRIDES_HELP,
    load_vlm_or_llm,
    parse_config_overrides,
)
from modelopt.torch.utils.plugins.hf_checkpoint_utils import resolve_checkpoint_file


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export a HF checkpoint (with ModelOpt state) for deployment."
    )
    parser.add_argument("--model_path", type=str, default="Path of the trained checkpoint.")
    parser.add_argument("--trust_remote_code", action="store_true", help="Trust remote code")
    parser.add_argument(
        "--export_path", type=str, default="Destination directory for exported files."
    )
    parser.add_argument(
        "--config_overrides",
        type=str,
        default=None,
        help=CONFIG_OVERRIDES_HELP,
    )
    parser.add_argument("--device", help="Device for native MTP requantization (default: cpu).")
    return parser.parse_args()


def _is_native_mtp_checkpoint(model_path: str) -> bool:
    config_path = Path(model_path) / "config.json"
    if not config_path.is_file():
        return False

    # Legacy HF checkpoints may link to external configs. Native export enforces containment.
    target = config_path.resolve(strict=True)
    bounded_config = resolve_checkpoint_file(target.parent, target.name)
    config = json.loads(bounded_config.read_text(encoding="utf-8"))
    return isinstance(config, dict) and ("mtp_boost" in config or "mtp_export" in config)


def main():
    """Export a trained speculative decoding checkpoint."""
    args = parse_args()
    if _is_native_mtp_checkpoint(args.model_path):
        if args.config_overrides:
            raise ValueError(
                "Native MTP export uses the original configuration; omit --config_overrides."
            )
        model = load_native_mtp_for_export(args.model_path, device=args.device or "cpu")
    else:
        if args.device:
            raise ValueError("--device is only supported for native MTP checkpoints.")
        mto.enable_huggingface_checkpointing()
        model = load_vlm_or_llm(
            args.model_path,
            dtype="auto",
            trust_remote_code=args.trust_remote_code,
            config_overrides=parse_config_overrides(args.config_overrides),
        )
    model.eval()
    with torch.inference_mode():
        export_speculative_decoding(model, export_dir=args.export_path)
    print(f"Exported checkpoint to {args.export_path}")


if __name__ == "__main__":
    main()
