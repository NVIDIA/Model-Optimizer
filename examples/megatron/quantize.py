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

"""Apply ModelOpt PTQ or AutoQuantize to native Megatron-LM or Hugging Face weights."""

import argparse
import importlib
from functools import partial
from pathlib import Path

import modelopt.torch.quantization as mtq
from modelopt.recipe import ModelOptAutoQuantizeRecipe, ModelOptPTQRecipe, load_recipe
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
    parser.add_argument(
        "--recipe", help="ModelOpt PTQ or AutoQuantize recipe YAML or built-in name."
    )
    parser.add_argument("--tp_size", type=int, help="Override tensor parallelism for AutoQuantize.")
    parser.add_argument("--ep_size", type=int, help="Override expert parallelism for AutoQuantize.")
    parser.add_argument(
        "--auto_quantize_checkpoint", type=Path, help="Directory for reusable search scores."
    )
    parser.add_argument(
        "--auto_quantize_hf_config",
        help="Optional HF model ID or directory for translating recipe selectors.",
    )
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
    recipe = load_recipe(args.recipe) if args.recipe else None
    args.autoquant_recipe = recipe if isinstance(recipe, ModelOptAutoQuantizeRecipe) else None
    if args.autoquant_recipe is not None:
        # Keep fixed CLI help and argument parsing usable without example/runtime imports.
        from megatron_autoquant import validate_auto_quantize

        from modelopt.torch.utils.vlm_dataset_utils import get_supported_vlm_datasets

        try:
            validate_auto_quantize(
                recipe,
                pp_size=1,
                cp_size=1,
                text=args.calib_dataset_name not in get_supported_vlm_datasets(),
                checkpoint=args.auto_quantize_checkpoint,
            )
        except ValueError as exc:
            parser.error(str(exc))
        if args.seq_length < 2 or any(
            size is not None and size < 1 for size in (args.tp_size, args.ep_size)
        ):
            parser.error("AutoQuantize requires sequence length >= 2 and positive parallel sizes.")
        if args.auto_quantize_checkpoint is not None:
            scores = args.auto_quantize_checkpoint.expanduser().resolve()
            for path in (args.megatron_checkpoint, args.hf_import_path, args.export_megatron_path):
                path = path.expanduser().resolve() if path is not None else None
                if path is not None and (
                    scores.is_relative_to(path) or path.is_relative_to(scores)
                ):
                    parser.error("Use separate AutoQuantize score, source and export directories.")
            args.auto_quantize_checkpoint = scores
    else:
        if any(
            value is not None
            for value in (
                args.tp_size,
                args.ep_size,
                args.auto_quantize_checkpoint,
                args.auto_quantize_hf_config,
            )
        ):
            parser.error("AutoQuantize options require an AutoQuantize recipe.")
        if recipe is not None and not isinstance(recipe, ModelOptPTQRecipe):
            parser.error("Expected a PTQ or AutoQuantize recipe.")
    args.fixed_config = (
        recipe.quantize.model_dump() if isinstance(recipe, ModelOptPTQRecipe) else None
    )
    return args


def _configure_autoquant_model(config, *, args):
    from megatron_autoquant import validate_auto_quantize

    transformer = config.transformer
    validate_auto_quantize(
        args.autoquant_recipe,
        pp_size=transformer.pipeline_model_parallel_size,
        cp_size=transformer.context_parallel_size,
        text=not any(
            getattr(config, name, None) is not None
            for name in ("vision_config", "vision", "audio_config")
        ),
        checkpoint=args.auto_quantize_checkpoint,
    )
    if args.tp_size is not None:
        transformer.tensor_model_parallel_size = args.tp_size
        if args.tp_size == 1:
            transformer.sequence_parallel = False
    if args.ep_size is not None:
        transformer.expert_model_parallel_size = args.ep_size
    ep_size = transformer.expert_model_parallel_size
    num_experts = transformer.num_moe_experts
    if ep_size > 1 and (not num_experts or num_experts % ep_size):
        raise ValueError("Expert parallelism requires an even partition of the routed experts.")
    transformer.moe_grouped_gemm = False
    transformer.moe_use_grouped_tensor = False
    transformer.moe_single_grouped_weight = False
    transformer.moe_single_grouped_bias = False


def _selector_bridge(config, args):
    metadata = getattr(config, "extra_checkpoint_metadata", None) or {}
    explicit_reference = args.auto_quantize_hf_config or args.hf_model_name_or_path
    reference = explicit_reference or metadata.get("hf_model_id")
    if reference is None:
        return None
    # Load only the architecture's config. Native checkpoints can use Megatron-only selectors.
    from megatron.bridge import AutoBridge
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(
        reference,
        revision=metadata.get("hf_model_revision")
        if reference == metadata.get("hf_model_id")
        else None,
        trust_remote_code=args.trust_remote_code,
    )
    return AutoBridge.from_hf_config(hf_config)


def main(args: argparse.Namespace) -> None:
    """Load, quantize and save the native model with an initialized torchrun world group."""
    # The example also supports showing CLI help without Megatron-LM installed.
    from runtime import load_native_model, save_native_model

    from modelopt.torch.utils.plugins.megatron_calibration import (
        get_megatron_calibration_dataloader,
        get_megatron_calibration_forward_loop,
    )

    configure = (
        partial(_configure_autoquant_model, args=args)
        if args.autoquant_recipe is not None
        else None
    )
    if configure is not None:
        # Require registration of Megatron's quantized linears and sequential expert hooks.
        importlib.import_module("modelopt.torch.quantization.plugins.megatron")
    model, run_config, tokenizer, source = load_native_model(
        args.megatron_checkpoint,
        args.export_megatron_path,
        tokenizer_model=args.tokenizer_model,
        trust_remote_code=args.trust_remote_code,
        configure_model=configure,
    )
    calibration = {
        "dataset_name": args.calib_dataset_name,
        "num_samples": args.calib_num_samples,
        "batch_size": args.calib_batch_size,
        "seq_length": args.seq_length,
        "pack": True,
        "device": next(model.parameters()).device,
    }
    if args.autoquant_recipe is not None:
        from megatron.core.transformer.moe.experts import SequentialMLP
        from megatron.core.transformer.moe.moe_layer import MoELayer
        from megatron_autoquant import run_auto_quantize

        transformer = run_config.model.transformer
        with dist.fail_together("Prepare Megatron AutoQuantize calibration"):
            if any(
                isinstance(module, MoELayer) and not isinstance(module.experts, SequentialMLP)
                for module in model.modules()
            ):
                raise ValueError(
                    "AutoQuantize requires the model builder to use sequential experts."
                )
            bridge = _selector_bridge(run_config.model, args)
            # GPTQ and imatrix gather rank-local statistics. Give replicas of dense and routed
            # weights the same data in the same order, including when EP is carved out of DP.
            loader = get_megatron_calibration_dataloader(tokenizer, **calibration, replicate=True)
        if not run_auto_quantize(
            model,
            args.autoquant_recipe,
            loader,
            source=source,
            checkpoint=args.auto_quantize_checkpoint,
            topology=(
                dist.size(),
                transformer.tensor_model_parallel_size,
                transformer.expert_model_parallel_size,
                transformer.expert_tensor_parallel_size,
                transformer.sequence_parallel,
            ),
            batch_size=args.calib_batch_size,
            bridge=bridge,
        ):
            return
    else:
        config = args.fixed_config or resolve_ptq_config(
            None,
            args.quant_cfg,
            kv_cache_quant=args.kv_cache_quant,
            weight_only=args.weight_only,
        )
        forward_loop = (
            get_megatron_calibration_forward_loop(tokenizer, **calibration)
            if mtq.need_calibration(config)
            else None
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
