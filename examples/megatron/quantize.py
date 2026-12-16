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

"""Apply fixed ModelOpt PTQ to a native Megatron-LM checkpoint or a Hugging Face model."""

import argparse
from pathlib import Path

import modelopt.torch.quantization as mtq
from modelopt.recipe.presets import (
    KV_CACHE_NONE,
    KV_QUANT_CFG_CHOICES,
    QUANT_CFG_CHOICES,
    RecipeSupersededAction,
    resolve_ptq_config,
)
from modelopt.torch.utils import distributed as dist
from modelopt.torch.utils import print_rank_0

DEFAULT_TEXT_CALIB_DATASET = "cnn_nemotron_v2_mix"


def get_args(argv=None) -> argparse.Namespace:
    """Parse the ModelOpt PTQ command."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--megatron_checkpoint", type=Path, help="Unquantized Megatron checkpoint.")
    source.add_argument("--hf_model_name_or_path", help="Hugging Face model ID or local directory.")
    parser.add_argument(
        "--hf_import_path",
        type=Path,
        help="Fresh path for the unquantized native checkpoint written for a Hugging Face source.",
    )
    parser.add_argument("--export_megatron_path", required=True, type=Path)
    parser.add_argument(
        "--tokenizer_model", help="Hugging Face tokenizer directory or Hub ID overriding metadata."
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--recipe", help="Fixed ModelOpt PTQ recipe YAML or built-in name.")
    parser.add_argument(
        "--quant_cfg",
        action=RecipeSupersededAction,
        help=f"Legacy preset ({', '.join(QUANT_CFG_CHOICES)}) or full ModelOpt quantization config.",
    )
    parser.add_argument(
        "--kv_cache_quant",
        action=RecipeSupersededAction,
        default=KV_CACHE_NONE,
        choices=[KV_CACHE_NONE, *KV_QUANT_CFG_CHOICES],
    )
    parser.add_argument(
        "--weight_only", action=RecipeSupersededAction, nargs=0, const=True, default=False
    )
    parser.add_argument("--output_qdq_weight", action="store_true")
    parser.add_argument("--calib_dataset_name", default=DEFAULT_TEXT_CALIB_DATASET)
    parser.add_argument("--calib_num_samples", type=int, default=1024)
    parser.add_argument("--calib_batch_size", type=int, default=1)
    parser.add_argument("--seq_length", type=int, default=4096)

    args = parser.parse_args(argv)
    if args.hf_model_name_or_path is not None:
        if args.hf_import_path is None:
            parser.error("--hf_model_name_or_path requires --hf_import_path.")
        imported = args.hf_import_path.expanduser().resolve()
        output = args.export_megatron_path.resolve()
        if imported.is_relative_to(output) or output.is_relative_to(imported):
            parser.error(
                "--hf_import_path and --export_megatron_path must be separate directories."
            )
        if output.exists():
            parser.error(f"Choose a fresh --export_megatron_path: {output}")
    elif args.hf_import_path is not None:
        parser.error("--hf_import_path requires --hf_model_name_or_path.")
    if args.recipe is None and args.quant_cfg is None:
        parser.error("Specify --recipe or --quant_cfg.")
    if min(args.calib_num_samples, args.calib_batch_size, args.seq_length) <= 0:
        parser.error("Calibration sample count, batch size and sequence length must be positive.")
    return args


def main(args: argparse.Namespace) -> None:
    """Load, quantize and save the native model with an initialized torchrun world group."""
    # The example also supports showing CLI help without Megatron-LM installed.
    from runtime import load_native_model, save_native_model

    from modelopt.torch.utils.plugins.megatron_calibration import (
        get_megatron_calibration_forward_loop,
    )

    config = resolve_ptq_config(
        args.recipe,
        args.quant_cfg,
        kv_cache_quant=args.kv_cache_quant,
        weight_only=args.weight_only,
    )
    model, run_config, tokenizer = load_native_model(
        args.megatron_checkpoint,
        args.export_megatron_path,
        tokenizer_model=args.tokenizer_model,
        trust_remote_code=args.trust_remote_code,
    )
    forward_loop = None
    if mtq.need_calibration(config):
        forward_loop = get_megatron_calibration_forward_loop(
            tokenizer,
            dataset_name=args.calib_dataset_name,
            num_samples=args.calib_num_samples,
            batch_size=args.calib_batch_size,
            seq_length=args.seq_length,
            pack=True,
            device=next(model.parameters()).device,
        )

    mtq.quantize(model, config, forward_loop)
    if args.output_qdq_weight:
        mtq.initialize_qdq_weights(model)
    save_native_model(model, run_config, tokenizer)
    print_rank_0(f"Saved trainable ModelOpt checkpoint to {args.export_megatron_path}")


def run(args: argparse.Namespace) -> None:
    """Prepare the selected source and run the native PTQ command."""
    if args.hf_model_name_or_path is not None:
        # Only the HF CLI path needs the checkpoint conversion helper.
        from hf_import import import_hf_checkpoint

        args.megatron_checkpoint = import_hf_checkpoint(
            args.hf_model_name_or_path,
            args.hf_import_path,
            trust_remote_code=args.trust_remote_code,
        )
    dist.setup()
    try:
        main(args)
    except BaseException:
        dist.abort()
        raise
    finally:
        dist.cleanup()


if __name__ == "__main__":
    run(get_args())
