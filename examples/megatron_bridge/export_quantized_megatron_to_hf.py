# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Export a quantized Megatron checkpoint (produced by quantize.py) to a HuggingFace (unified)
checkpoint that can be deployed directly with TensorRT-LLM, vLLM, or SGLang.

The process is as follows:
  1. Build the Megatron-Core model structure + tokenizer from the original HuggingFace model.
  2. Load the quantized Megatron checkpoint (ModelOpt state + weights are restored automatically).
  3. Export the model to a HuggingFace (unified) checkpoint. Megatron-Bridge writes it at any
     TP / EP / PP when it provides ``AutoBridge.save_hf_pretrained_modelopt`` and can export every
     enabled quantizer (e.g. the KV-cache ones only since Megatron-Bridge #7057). Otherwise, and for
     what it doesn't cover (GGML / IQ formats, --export_extra_modules), ModelOpt's Megatron
     exporter writes it at tensor_model_parallel_size=1: use --pp_size and/or --ep_size to shard a
     large model, except GGML / IQ formats (TP=1 and PP=1). A VLM's language-model-only (QAD)
     checkpoint is loaded over the HF weights, so its export carries the HF vision tower.

Example usage to export an FP8 checkpoint produced by quantize.py:

    torchrun --nproc_per_node 2 export_quantized_megatron_to_hf.py \
        --hf_model_name_or_path Qwen/Qwen3-8B \
        --megatron_path /tmp/Qwen3-8B-FP8-megatron \
        --pp_size 2 \
        --export_unified_hf_path /tmp/Qwen3-8B-FP8-hf

With --vllm_fakequant_export, the weight quantizers are instead folded into BF16 weights and the
model is saved through Megatron-Bridge (any TP / EP / PP, LLMs and VLMs). The enabled activation and
KV-cache quantizers go to quantizer_state.pth and quant_recipe.yaml sidecars, which
examples/vllm_serve/vllm_serve_fakequant.py loads to evaluate the checkpoint with vLLM. Formats
without them (e.g. weight-only GGML IQ2) need no sidecars and serve with stock vLLM:

    torchrun --nproc_per_node 2 export_quantized_megatron_to_hf.py \
        --hf_model_name_or_path Qwen/Qwen3-8B \
        --megatron_path /tmp/Qwen3-8B-NVFP4-QAD/checkpoints \
        --tp_size 2 \
        --vllm_fakequant_export \
        --export_unified_hf_path /tmp/Qwen3-8B-NVFP4-QAD-vllm-fq

DeepSeek-V4 uses ModelOpt's exporter for both packed and weight-only fake-quant checkpoints,
preserving each non-expert parameter's dtype. It requires --exclude_mtp, --no_moe_grouped_gemm,
TP=1 and PP=1. Use --quantizer_parent_path when restoring trained weights over a PTQ quantizer state.

See `README.md` in this directory for more details.
"""

import argparse
import json
import re
import warnings
from functools import partial
from pathlib import Path

import torch
from mlflow_utils import (
    NON_PARAMS,
    add_mlflow_args,
    checkpoint_name,
    checkpoint_root,
    mlflow_run,
    resolve_mlflow_args,
)

import modelopt.torch.quantization as mtq
import modelopt.torch.utils.distributed as dist
from modelopt.torch.export import (
    copy_non_model_files,
    ensure_local_checkpoint,
    export_mcore_gpt_to_hf,
)
from modelopt.torch.export.plugins.vllm_fakequant_megatron import (
    check_mcore_vllm_fakequant_quantizers,
)
from modelopt.torch.export.quant_utils import uses_iq_quantization
from modelopt.torch.export.quantized_weight_export import get_quantized_weight_export_spec
from modelopt.torch.export.unified_export_megatron import has_hybrid_export_rules
from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.utils import print_args, print_rank_0
from modelopt.torch.utils.mlflow import Tool, masked_args


def _mbridge_call(name, *args, **kwargs):
    # Keep --help and metadata preflight usable without importing Megatron or initializing CUDA.
    from modelopt.torch.utils.plugins import mbridge

    return getattr(mbridge, name)(*args, **kwargs)


get_language_model = partial(_mbridge_call, "get_language_model")
is_vlm_config = partial(_mbridge_call, "is_vlm_config")
load_mbridge_model_from_hf = partial(_mbridge_call, "load_mbridge_model_from_hf")
load_modelopt_megatron_checkpoint = partial(_mbridge_call, "load_modelopt_megatron_checkpoint")
resolve_modelopt_megatron_checkpoint = partial(
    _mbridge_call, "resolve_modelopt_megatron_checkpoint"
)
use_moe_grouped_gemm = partial(_mbridge_call, "use_moe_grouped_gemm")


def is_safe_repo(*args, **kwargs):
    # Optional native dependencies are needed only after metadata preflight.
    from megatron.bridge.models.hf_pretrained.utils import is_safe_repo as check

    return check(*args, **kwargs)


def unwrap_model(model):
    # Importing Megatron can initialize CUDA; metadata-only checks do not need it.
    from megatron.core.utils import unwrap_model as unwrap

    return unwrap(model)


EXPORT = Tool(
    name="megatron_bridge_export",
    tracks=(
        "Track this export on an MLflow server, uploading the command and the run log, and "
        "writing .experiment.json into --export_unified_hf_path."
    ),
    variant_help="the Megatron checkpoint's directory name",
    variant=lambda args: checkpoint_name(args.megatron_path),
    model=lambda args: args.hf_model_name_or_path,
    checkpoint=lambda args: args.export_unified_hf_path,
    source=lambda args: checkpoint_root(args.megatron_path),
    non_params=NON_PARAMS,
)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--hf_model_name_or_path",
        type=str,
        required=True,
        help="Original HuggingFace model (used for the model structure, tokenizer, and config).",
    )
    parser.add_argument(
        "--megatron_path",
        type=str,
        required=True,
        help="Path to the quantized Megatron checkpoint produced by quantize.py.",
    )
    parser.add_argument(
        "--quantizer_parent_path",
        type=str,
        default=None,
        help=(
            "Restore quantizers and ModelOpt state from this native PTQ checkpoint, then load "
            "the trained --megatron_path without restoring its ModelOpt modes."
        ),
    )
    parser.add_argument(
        "--exclude_mtp",
        action="store_true",
        help="Export only the main model. Required for DeepSeek-V4; does not copy source MTP.",
    )
    parser.add_argument(
        "--export_unified_hf_path",
        type=str,
        required=True,
        help="Directory to write the exported HuggingFace (unified) checkpoint to.",
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument(
        "--no_moe_grouped_gemm",
        action="store_true",
        help=(
            "Force SequentialMLP for MoE experts instead of the fused TEGroupedMLP (grouped GEMM). "
            "By default grouped GEMM is used unless the architecture cannot export it to "
            "HuggingFace, in which case SequentialMLP is selected automatically."
        ),
    )
    parser.add_argument(
        "--vllm_fakequant_export",
        action="store_true",
        help=(
            "Fold the weight quantizers into BF16 weights and save through Megatron-Bridge, for "
            "accuracy evaluation in vLLM of formats it has no kernels for (e.g. NVFP4 QAD on "
            "Hopper, GGML IQ2). Enabled activation and KV-cache quantizers go to "
            "quantizer_state.pth and quant_recipe.yaml sidecars for vllm_serve_fakequant.py. "
            "DeepSeek-V4 weight-only export uses ModelOpt's writer and preserves parameter dtypes."
        ),
    )
    parser.add_argument(
        "--export_extra_modules",
        action="store_true",
        help=(
            "Write the EAGLE draft module as a separate draft checkpoint instead of the model "
            "(ModelOpt's Megatron exporter only, at --tp_size 1)."
        ),
    )
    parser.add_argument(
        "--modelopt_megatron_exporter",
        action="store_true",
        help=(
            "Export with ModelOpt's Megatron exporter (--tp_size 1 only) even where "
            "Megatron-Bridge's quantized export applies, e.g. to compare the two."
        ),
    )

    parser.add_argument(
        "--tp_size",
        type=int,
        default=1,
        help=(
            "Tensor parallel size. Megatron-Bridge's exports support any; ModelOpt's Megatron "
            "exporter (GGML / IQ formats, --export_extra_modules) needs 1."
        ),
    )
    parser.add_argument("--pp_size", type=int, default=1, help="Pipeline parallel size")
    parser.add_argument(
        "--ep_size",
        type=int,
        default=1,
        help="Expert parallel size; shards the experts across ranks",
    )
    parser.add_argument(
        "--num_layers_in_first_pipeline_stage",
        type=int,
        default=None,
        help="Number of layers in the first pipeline stage (Uneven Pipeline Parallelism)",
    )
    parser.add_argument(
        "--num_layers_in_last_pipeline_stage",
        type=int,
        default=None,
        help="Number of layers in the last pipeline stage (Uneven Pipeline Parallelism)",
    )

    add_mlflow_args(parser, EXPORT)

    args = parser.parse_args()
    resolve_mlflow_args(args, parser, EXPORT)

    # Flipped by main() once the HuggingFace checkpoint is on disk, which is what the MLflow
    # provenance pointer claims authorship of.
    args.checkpoint_exported = False

    return args


def validate_export_request(args: argparse.Namespace, source_config: dict) -> bool:
    """Validate DSV4's main-model export request before loading any model or creating output."""
    is_deepseek_v4 = source_config.get("model_type") == "deepseek_v4" or (
        "DeepseekV4ForCausalLM" in (source_config.get("architectures") or [])
    )
    if not is_deepseek_v4:
        if getattr(args, "exclude_mtp", False):
            raise ValueError("--exclude_mtp currently applies only to DeepSeek-V4 export.")
        return False
    if not getattr(args, "exclude_mtp", False):
        raise ValueError("DeepSeek-V4 export requires explicit --exclude_mtp.")
    if args.tp_size != 1 or args.pp_size != 1 or args.ep_size < 1:
        raise ValueError(
            "DeepSeek-V4 export requires --tp_size 1 --pp_size 1 and positive --ep_size."
        )
    num_experts = source_config.get("n_routed_experts")
    if num_experts is not None and num_experts % args.ep_size:
        raise ValueError("DeepSeek-V4's routed expert count must be divisible by --ep_size.")
    if not args.no_moe_grouped_gemm:
        raise ValueError("DeepSeek-V4 export requires explicit --no_moe_grouped_gemm.")
    if args.export_extra_modules:
        raise ValueError(
            "DeepSeek-V4 supports main-model export only, without --export_extra_modules."
        )
    if any(
        getattr(args, name, None) is not None
        for name in ("num_layers_in_first_pipeline_stage", "num_layers_in_last_pipeline_stage")
    ):
        raise ValueError("DeepSeek-V4 main-model export does not support pipeline layer overrides.")
    output = Path(args.export_unified_hf_path)
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError("DeepSeek-V4 export needs a fresh, empty output directory.")
    return True


def preflight_export(args: argparse.Namespace) -> bool:
    """Agree on the source metadata, output and topology on every rank before loading weights."""

    def inspect():
        config = json.loads((Path(args.local_checkpoint_path) / "config.json").read_text())
        dsv4 = validate_export_request(args, config)
        return (
            dsv4,
            config,
            str(Path(args.export_unified_hf_path).resolve()),
            args.tp_size,
            args.pp_size,
            args.ep_size,
            getattr(args, "quantizer_parent_path", None),
            getattr(args, "exclude_mtp", False),
        )

    def agree(found):
        if any(value != found[0] for value in found[1:]):
            raise ValueError("Export source, destination or parallelism differs across ranks.")
        return found[0][0]

    return dist.all_reduce("Export metadata preflight", inspect, combine=agree)


def check_deepseek_v4_weight_only(model: list) -> None:
    """Require foldable weight-only quantization on the unwrapped DSV4 model chunks."""

    def check():
        for chunk in model:
            for name, quantizer in chunk.named_modules():
                if not isinstance(quantizer, TensorQuantizer):
                    continue
                if (
                    quantizer.rotate_is_enabled
                    or quantizer.rotate_back_is_enabled
                    or quantizer.pre_quant_scale is not None
                ):
                    raise ValueError("DeepSeek-V4 fake export cannot discard quantizer transforms.")
                if not (quantizer.is_enabled and quantizer._if_quant):
                    continue
                routed_weight = re.search(
                    r"\.mlp\.experts\.local_experts\.\d+\.linear_fc[12]\.weight_quantizer$",
                    "." + name,
                )
                if not routed_weight or quantizer.num_bits != "iq2_xxs":
                    raise ValueError(
                        "DeepSeek-V4 fake export supports only routed-expert IQ2_XXS weight "
                        f"quantizers, not {name}."
                    )
                if not quantizer.fake_quant:
                    raise ValueError(f"DeepSeek-V4 cannot fold a real weight quantizer: {name}.")
        return True

    dist.all_reduce("DeepSeek-V4 weight-only fake export", check, combine=all)


def export_deepseek_v4_fakequant(model: list, args, trust_remote_code: bool) -> None:
    """Fold unwrapped DSV4 chunks and export without Bridge's source-format requantization."""
    check_deepseek_v4_weight_only(model)
    for chunk in model:
        mtq.fold_weight(chunk)
    export_unified_hf(model[0], args, trust_remote_code)


def export_vllm_fakequant(bridge, model: list, export_dir: str) -> None:
    """Fold the weight quantizers into BF16 weights and save them with Megatron-Bridge.

    Megatron-Bridge writes the enabled quantizers' ranges and settings under HF names to
    ``quantizer_state.pth`` and ``quant_recipe.yaml``, the sidecars ``vllm_serve_fakequant.py``
    loads; it writes none when no quantizer is left enabled (e.g. weight-only formats).
    """
    # Native Bridge is optional until this export path is selected.
    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge

    if not hasattr(MegatronModelBridge, "build_modelopt_quantizer_recipe"):
        raise RuntimeError(
            "--vllm_fakequant_export needs a Megatron-Bridge that writes the quantizer sidecars "
            "(quantizer_state.pth and quant_recipe.yaml); see the Pre-Requisites in "
            "examples/megatron_bridge/README.md."
        )
    for chunk in model:
        check_mcore_vllm_fakequant_quantizers(unwrap_model(chunk))
        mtq.fold_weight(unwrap_model(chunk))
    bridge.save_hf_pretrained(model, export_dir)
    if dist.is_master():
        # The weights are BF16, so a pre-quantized source's quantization config would misdescribe them.
        config_path = Path(export_dir) / "config.json"
        config = json.loads(config_path.read_text())
        if config.pop("quantization_config", None) is not None:
            config_path.write_text(json.dumps(config, indent=2))
        (Path(export_dir) / "hf_quant_config.json").unlink(missing_ok=True)
    dist.barrier()


def unexportable_weight(model: list) -> str | None:
    """A quantized weight on this rank whose format Megatron-Bridge's writer can't pack, if any.

    Megatron-Bridge packs each weight with ModelOpt's functional export, which supports fewer
    formats (e.g. not INT4 AWQ or INT8 weight-only) than ModelOpt's Megatron exporter; this runs
    its metadata-only check over every weight parameter, named as Megatron-Bridge names them (e.g.
    grouped experts' ``weight0``, ``weight1``, ...), before anything is written. Any error counts
    as unexportable, so no rank raises before the ranks agree.
    """
    for chunk in model:
        for name, module in unwrap_model(chunk).named_modules():
            for weight_name, _ in module.named_parameters(recurse=False):
                if not re.fullmatch(r"weight\d*", weight_name):
                    continue
                try:
                    get_quantized_weight_export_spec(module, weight_name)
                except Exception as e:
                    return f"{name}.{weight_name}: {e}"
    return None


def bridge_rejected_by_quantized_export(bridge) -> str | None:
    """The model bridge ``save_hf_pretrained_modelopt`` refuses up front, or None.

    It refuses bridges without standalone HF export and bridges that post-process the exported
    weights (e.g. Nemotron 3.5 Super VL's), which a quantized export can't do yet.
    """
    # TODO: drop the post-processing check once Megatron-Bridge supports quantization-safe export
    # post-processing (OMNIML-6311).
    # Native Bridge is optional until this export path is selected.
    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge

    try:
        model_bridge_type = type(bridge._model_bridge)
    except (AttributeError, ValueError, NotImplementedError):  # no resolvable model bridge
        return None
    base = MegatronModelBridge.postprocess_hf_export_weights
    if (
        not getattr(model_bridge_type, "SUPPORTS_HF_PRETRAINED_EXPORT", True)
        or getattr(model_bridge_type, "postprocess_hf_export_weights", base) is not base
    ):
        return model_bridge_type.__name__
    return None


def bridge_export_unsupported(
    bridge, model: list, args: argparse.Namespace
) -> tuple[str | None, bool]:
    """Why Megatron-Bridge's quantized export can't write this checkpoint, alike on every rank.

    Returns the reason (None if it can) and whether the checkpoint has GGML / IQ formats, which
    ModelOpt's Megatron exporter writes at TP=1 and PP=1 only. Megatron-Bridge's export needs
    ``AutoBridge.save_hf_pretrained_modelopt`` and doesn't cover GGML / IQ formats, extra modules
    (EAGLE), or models whose bridge it rejects (see :func:`bridge_rejected_by_quantized_export`),
    and packs fewer weight formats (see :func:`unexportable_weight`). Older Megatron-Bridge
    versions also reject some quantizers (e.g. KV-cache ones).
    """
    try:
        from megatron.bridge.models.conversion.modelopt_utils import check_exportable_quantizers
    except ImportError:  # a Megatron-Bridge without the quantized export
        check_exportable_quantizers = None
    # Every rank's facts, agreed in one collective before any rank decides (pipeline stages hold
    # different layers, and ranks may differ in what they import).
    flags = torch.tensor(
        [
            int(
                check_exportable_quantizers is None
                or not hasattr(bridge, "save_hf_pretrained_modelopt")
            ),
            int(any(uses_iq_quantization(unwrap_model(chunk)) for chunk in model)),
            # Not scanned when ModelOpt's exporter is forced.
            int(
                not args.modelopt_megatron_exporter
                and (weight := unexportable_weight(model)) is not None
            ),
        ],
        dtype=torch.int,
        # NCCL reduces CUDA tensors; gloo (e.g. a CPU test group) CPU ones.
        device="cuda"
        if torch.distributed.is_initialized() and torch.distributed.get_backend() == "nccl"
        else "cpu",
    )
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
    no_writer, ggml, unexportable = (bool(flag) for flag in flags.tolist())
    if args.modelopt_megatron_exporter:
        return "--modelopt_megatron_exporter", ggml
    if no_writer:
        return "this Megatron-Bridge has no save_hf_pretrained_modelopt", ggml
    if args.export_extra_modules:
        return "--export_extra_modules", ggml
    # The same model bridge on every rank.
    if (rejected := bridge_rejected_by_quantized_export(bridge)) is not None:
        return f"Megatron-Bridge's quantized export rejects {rejected}", ggml
    if ggml:
        return "the checkpoint has GGML / IQ formats", True
    if unexportable:
        detail = f": {weight}" if weight is not None else " on another rank"
        return f"Megatron-Bridge can't pack some quantized weights{detail}", False
    try:
        # Collective: raises on every rank if any rank holds a quantizer it can't export.
        check_exportable_quantizers(model)
    except RuntimeError as e:
        return f"Megatron-Bridge can't export some quantizers ({e})", False
    return None, False


def use_bridge_export(bridge, model: list, args: argparse.Namespace) -> bool:
    """Whether Megatron-Bridge writes the unified export, else ModelOpt's Megatron exporter.

    Decided alike on every rank, which all raise if the exporter it falls to can't run at this
    parallelism (also when --modelopt_megatron_exporter or --export_extra_modules selects it).
    """
    unsupported, ggml = bridge_export_unsupported(bridge, model, args)
    if unsupported is None:
        return True
    # Native Core is optional until exporter routing inspects a built model.
    from megatron.core.models.hybrid.hybrid_model import HybridModel

    # Before the parallelism errors below, which a rerun at the parallelism they ask for wouldn't
    # get past. The same model type on every rank.
    language_model, _ = get_language_model(unwrap_model(model[0]))
    if isinstance(language_model, HybridModel) and not has_hybrid_export_rules(
        arch := bridge.hf_pretrained.config.architectures[0]
    ):
        if args.modelopt_megatron_exporter:
            # Forcing skips Megatron-Bridge's checks: run them to tell whether it would export this.
            unforced = argparse.Namespace(**{**vars(args), "modelopt_megatron_exporter": False})
            unsupported, _ = bridge_export_unsupported(bridge, model, unforced)
        reason = f"ModelOpt's Megatron exporter has no rules for {arch} as a hybrid model"
        if unsupported is None:
            raise NotImplementedError(
                f"{reason}: drop --modelopt_megatron_exporter to export with Megatron-Bridge."
            )
        raise NotImplementedError(
            f"Neither exporter can export this checkpoint: Megatron-Bridge's quantized export "
            f"doesn't apply ({unsupported}), and {reason}."
        )
    if ggml and (args.tp_size != 1 or args.pp_size != 1):
        raise ValueError(
            f"Megatron-Bridge's quantized export doesn't apply ({unsupported}), and ModelOpt's "
            "Megatron exporter writes GGML / IQ formats at --tp_size 1 and --pp_size 1 only: "
            "export with --tp_size 1 --pp_size 1."
        )
    if args.tp_size != 1:
        raise ValueError(
            f"Megatron-Bridge's quantized export doesn't apply ({unsupported}), and ModelOpt's "
            "Megatron exporter needs --tp_size 1: export with --tp_size 1 (and --pp_size / "
            "--ep_size to shard the model)."
        )
    print_rank_0(f"Exporting with ModelOpt's Megatron exporter: {unsupported}.")
    return False


def load_quantized_checkpoint(bridge, model: list, args: argparse.Namespace) -> None:
    """Load the quantized Megatron checkpoint into ``model``.

    Megatron-Bridge saves the whole in-memory model, and a VLM's QAD checkpoint holds only the
    language model: for its Megatron-Bridge export, the HF weights (with the vision tower) load
    first and the checkpoint over them. Each checkpoint iteration is resolved once. When a PTQ
    parent is supplied, its quantizers are restored before loading the trained checkpoint's weights
    without its ModelOpt modes.
    """
    parent_path = getattr(args, "quantizer_parent_path", None)
    if parent_path is not None:
        parent_checkpoint, _ = resolve_modelopt_megatron_checkpoint(model, parent_path)
        print_rank_0(f"Restoring quantizers from Megatron checkpoint {parent_checkpoint}...")
        load_modelopt_megatron_checkpoint(model, parent_checkpoint, restore_modelopt_state=True)

    checkpoint_path, language_model_only = resolve_modelopt_megatron_checkpoint(
        model, args.megatron_path
    )
    # The vLLM fake-quant export loaded the HF weights already, and ModelOpt's exporter, when
    # selected up front, copies the vision tower from the HF source itself.
    if language_model_only and not (
        args.vllm_fakequant_export
        or args.modelopt_megatron_exporter
        or args.export_extra_modules
        or getattr(args, "is_deepseek_v4", False)
    ):
        bridge.load_hf_weights(model, args.local_checkpoint_path)
    print_rank_0(f"Loading quantized Megatron checkpoint from {checkpoint_path}...")
    if parent_path is None:
        load_modelopt_megatron_checkpoint(model, checkpoint_path)
    else:
        load_modelopt_megatron_checkpoint(model, checkpoint_path, restore_modelopt_state=False)


def export_bridge_hf(bridge, model: list, args: argparse.Namespace) -> None:
    """Export the quantized model to a unified HF checkpoint with Megatron-Bridge (any TP/EP/PP)."""
    print_rank_0(
        "Exporting to HuggingFace (unified) checkpoint with Megatron-Bridge at "
        f"{args.export_unified_hf_path}..."
    )
    bridge.save_hf_pretrained_modelopt(
        model, args.export_unified_hf_path, source_path=args.local_checkpoint_path
    )
    # Megatron-Bridge saves only the config, tokenizer and remote code; carry over the source's
    # other non-model files (README, chat templates, assets) as ModelOpt's exporter does.
    if dist.is_master():
        copy_non_model_files(args.local_checkpoint_path, args.export_unified_hf_path)


def export_unified_hf(unwrapped_model, args: argparse.Namespace, trust_remote_code: bool) -> None:
    """Export the quantized model to a unified HF checkpoint with ModelOpt's Megatron exporter."""
    # Extra modules (Medusa / EAGLE / MTP) only exist on the last pipeline stage. Use an all-reduce
    # MAX over all ranks (rather than a broadcast from a hard-coded source rank) so the decision is
    # correct regardless of pipeline placement / global rank ordering.
    has_extra_modules = hasattr(unwrapped_model, "eagle_module") or hasattr(
        unwrapped_model, "medusa_heads"
    )
    if torch.distributed.is_initialized():
        flag = torch.tensor(
            [int(has_extra_modules)], dtype=torch.int, device=torch.cuda.current_device()
        )
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        has_extra_modules = bool(flag.item())
    export_extra_modules = has_extra_modules and args.export_extra_modules

    print_rank_0(
        f"Exporting to HuggingFace (unified) checkpoint at {args.export_unified_hf_path}..."
    )
    # TODO: Gemma3-VL is not in export_mcore_gpt_to_hf's per-arch mappings yet.
    # This script falls back to this exporter only where Megatron-Bridge's can't export (or when
    # --modelopt_megatron_exporter asks for it), so it doesn't pass the deprecation warning on.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "export_mcore_gpt_to_hf is deprecated", DeprecationWarning
        )
        options = {"export_mtp": False} if getattr(args, "exclude_mtp", False) else {}
        export_mcore_gpt_to_hf(
            unwrapped_model,
            args.local_checkpoint_path,
            export_extra_modules=export_extra_modules,
            dtype=torch.bfloat16,
            export_dir=args.export_unified_hf_path,
            trust_remote_code=trust_remote_code,
            **options,
        )


def main(args: argparse.Namespace):
    # --hf_model_name_or_path stays as given. Later steps read the local copy of the whole
    # checkpoint in local_checkpoint_path, since exporters read the source's files from local disk
    # only; hub_model_id is the Hub ID, or None for a local path.
    args.hub_model_id, args.local_checkpoint_path = ensure_local_checkpoint(
        args.hf_model_name_or_path
    )
    args.is_deepseek_v4 = preflight_export(args)
    trust_remote_code = is_safe_repo(
        trust_remote_code=args.trust_remote_code, hf_path=args.local_checkpoint_path
    )
    if args.vllm_fakequant_export and args.modelopt_megatron_exporter:
        raise ValueError(
            "--modelopt_megatron_exporter selects the unified export's exporter; it doesn't apply "
            "to --vllm_fakequant_export."
        )
    if args.vllm_fakequant_export and args.export_extra_modules:
        raise ValueError("--export_extra_modules is not supported with --vllm_fakequant_export.")

    provider_overrides = {
        "tensor_model_parallel_size": args.tp_size,
        "pipeline_model_parallel_size": args.pp_size,
        "expert_model_parallel_size": args.ep_size,
        "expert_tensor_parallel_size": 1,  # Expert tensor parallelism is not supported
        "num_layers_in_first_pipeline_stage": args.num_layers_in_first_pipeline_stage,
        "num_layers_in_last_pipeline_stage": args.num_layers_in_last_pipeline_stage,
        "pipeline_dtype": torch.bfloat16,
    }
    if args.is_deepseek_v4:
        provider_overrides["mtp_num_layers"] = 0

    # Build the model structure from HF
    bridge, _provider, model, _unwrapped_model, _tokenizer = load_mbridge_model_from_hf(
        hf_model_name_or_path=args.local_checkpoint_path,
        trust_remote_code=trust_remote_code,
        moe_grouped_gemm=use_moe_grouped_gemm(
            args.local_checkpoint_path,
            trust_remote_code=trust_remote_code,
            force_sequential=args.no_moe_grouped_gemm,
        ),
        provider_overrides=provider_overrides,
        init_model_parallel=True,
        # The weights come from the Megatron checkpoint. Megatron-Bridge saves the whole in-memory
        # model, and a VLM's QAD checkpoint holds only the language model, so load the HF vision
        # tower first.
        load_weights=args.vllm_fakequant_export
        and is_vlm_config(args.local_checkpoint_path, trust_remote_code=trust_remote_code),
    )
    # Load the quantized checkpoint (with the correct layer spec) rather than reconstructing it from the checkpoint
    # config, which avoids the non-serializable layer-spec issue for MoE / Mamba models.
    load_quantized_checkpoint(bridge, model, args)
    unwrapped_model = unwrap_model(model[0])
    mtq.merge_quant_lora(unwrapped_model)

    if args.vllm_fakequant_export:
        print_rank_0(f"Exporting vLLM fake-quant checkpoint to {args.export_unified_hf_path}...")
        if args.is_deepseek_v4:
            export_deepseek_v4_fakequant(
                [unwrap_model(chunk) for chunk in model], args, trust_remote_code
            )
        else:
            export_vllm_fakequant(bridge, model, args.export_unified_hf_path)
    elif not args.is_deepseek_v4 and use_bridge_export(bridge, model, args):
        export_bridge_hf(bridge, model, args)
    else:
        export_unified_hf(unwrapped_model, args, trust_remote_code)
    args.checkpoint_exported = True
    print_rank_0(f"Exported HuggingFace checkpoint to {args.export_unified_hf_path}")


if __name__ == "__main__":
    args = get_args()
    dist.setup()
    try:
        print_args(masked_args(args))
        # Entered inside the try: opening the run is fatal by design, and the peers of a rank
        # that exits without dist.abort() stay blocked on the first collective.
        with mlflow_run(args, EXPORT):
            main(args)
    except BaseException:
        dist.abort()  # peers may be stuck in a collective this rank will never reach
    finally:
        dist.cleanup()
