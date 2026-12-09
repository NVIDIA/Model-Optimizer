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
     what it doesn't cover (--export_extra_modules), ModelOpt's Megatron exporter writes it at
     tensor_model_parallel_size=1: use --pp_size and/or --ep_size to shard a large model, except
     GGML / IQ formats (TP=1 and PP=1). A VLM's language-model-only (QAD) checkpoint is loaded
     over the HF weights, so its export carries the HF vision tower.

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

See `README.md` in this directory for more details.
"""

import argparse
import json
import re
import warnings
from pathlib import Path

import torch
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.hf_pretrained.utils import is_safe_repo
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.utils import unwrap_model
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
from modelopt.torch.utils import print_args, print_rank_0, warn_rank_0
from modelopt.torch.utils.mlflow import Tool, masked_args
from modelopt.torch.utils.plugins.mbridge import (
    get_language_model,
    is_vlm_config,
    load_mbridge_model_from_hf,
    load_modelopt_megatron_checkpoint,
    resolve_modelopt_megatron_checkpoint,
    use_moe_grouped_gemm,
)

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
            "quantizer_state.pth and quant_recipe.yaml sidecars for vllm_serve_fakequant.py."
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
            "Deprecated, planned for removal in ModelOpt 0.51.0 with the exporter. Export with "
            "ModelOpt's Megatron exporter (--tp_size 1 only) even where Megatron-Bridge's "
            "quantized export applies, e.g. to compare the two."
        ),
    )

    parser.add_argument(
        "--tp_size",
        type=int,
        default=1,
        help=(
            "Tensor parallel size. Megatron-Bridge's exports support any; ModelOpt's Megatron "
            "exporter (e.g. --export_extra_modules) needs 1."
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


def export_vllm_fakequant(bridge, model: list, export_dir: str) -> None:
    """Fold the weight quantizers into BF16 weights and save them with Megatron-Bridge.

    Megatron-Bridge writes the enabled quantizers' ranges and settings under HF names to
    ``quantizer_state.pth`` and ``quant_recipe.yaml``, the sidecars ``vllm_serve_fakequant.py``
    loads; it writes none when no quantizer is left enabled (e.g. weight-only formats).
    """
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
    formats (e.g. not INT4 AWQ or INT8 W8A8) than ModelOpt's Megatron exporter; this runs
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
    ``AutoBridge.save_hf_pretrained_modelopt`` and doesn't cover extra modules (EAGLE) or models
    whose bridge it rejects (see :func:`bridge_rejected_by_quantized_export`), and packs fewer
    weight formats (see :func:`unexportable_weight`), e.g. not a GGML / IQ weight whose TP shards
    would split its blocks. Older Megatron-Bridge versions also reject some quantizers (e.g.
    KV-cache ones).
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
    if unexportable:
        detail = f": {weight}" if weight is not None else " on another rank"
        return f"Megatron-Bridge can't pack some quantized weights{detail}", ggml
    try:
        # Collective: raises on every rank if any rank holds a quantizer it can't export.
        check_exportable_quantizers(model)
    except RuntimeError as e:
        return f"Megatron-Bridge can't export some quantizers ({e})", ggml
    return None, ggml


def use_bridge_export(bridge, model: list, args: argparse.Namespace) -> bool:
    """Whether Megatron-Bridge writes the unified export, else ModelOpt's Megatron exporter.

    Decided alike on every rank, which all raise if the exporter it falls to can't run at this
    parallelism (also when --modelopt_megatron_exporter or --export_extra_modules selects it).
    """
    unsupported, ggml = bridge_export_unsupported(bridge, model, args)
    if unsupported is None:
        return True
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
    warn_rank_0(
        f"Exporting with ModelOpt's Megatron exporter ({unsupported}). It is deprecated and "
        "planned for removal in ModelOpt 0.51.0, with this script's fallback to it: this "
        "checkpoint then needs a Megatron-Bridge export path, or an earlier ModelOpt.",
        FutureWarning,
    )
    return False


def load_quantized_checkpoint(bridge, model: list, args: argparse.Namespace) -> None:
    """Load the quantized Megatron checkpoint into ``model``.

    Megatron-Bridge saves the whole in-memory model, and a VLM's QAD checkpoint holds only the
    language model: for its Megatron-Bridge export, the HF weights (with the vision tower) load
    first and the checkpoint over them. The checkpoint iteration is resolved once for both steps.
    """
    checkpoint_path, language_model_only = resolve_modelopt_megatron_checkpoint(
        model, args.megatron_path
    )
    # The vLLM fake-quant export loaded the HF weights already, and ModelOpt's exporter, when
    # selected up front, copies the vision tower from the HF source itself.
    if language_model_only and not (
        args.vllm_fakequant_export or args.modelopt_megatron_exporter or args.export_extra_modules
    ):
        bridge.load_hf_weights(model, args.local_checkpoint_path)
    print_rank_0(f"Loading quantized Megatron checkpoint from {checkpoint_path}...")
    load_modelopt_megatron_checkpoint(model, checkpoint_path)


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
    # use_bridge_export warned already, with the reason this script falls back to it.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "export_mcore_gpt_to_hf is deprecated", DeprecationWarning
        )
        export_mcore_gpt_to_hf(
            unwrapped_model,
            args.local_checkpoint_path,
            export_extra_modules=export_extra_modules,
            dtype=torch.bfloat16,
            export_dir=args.export_unified_hf_path,
            trust_remote_code=trust_remote_code,
        )


def main(args: argparse.Namespace):
    # --hf_model_name_or_path stays as given. Later steps read the local copy of the whole
    # checkpoint in local_checkpoint_path, since exporters read the source's files from local disk
    # only; hub_model_id is the Hub ID, or None for a local path.
    args.hub_model_id, args.local_checkpoint_path = ensure_local_checkpoint(
        args.hf_model_name_or_path
    )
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

    # Build the model structure from HF
    bridge, _provider, model, _unwrapped_model, _tokenizer = load_mbridge_model_from_hf(
        hf_model_name_or_path=args.local_checkpoint_path,
        trust_remote_code=trust_remote_code,
        moe_grouped_gemm=use_moe_grouped_gemm(
            args.local_checkpoint_path,
            trust_remote_code=trust_remote_code,
            force_sequential=args.no_moe_grouped_gemm,
        ),
        provider_overrides={
            "tensor_model_parallel_size": args.tp_size,
            "pipeline_model_parallel_size": args.pp_size,
            "expert_model_parallel_size": args.ep_size,
            "expert_tensor_parallel_size": 1,  # Expert tensor parallelism is not supported
            "num_layers_in_first_pipeline_stage": args.num_layers_in_first_pipeline_stage,
            "num_layers_in_last_pipeline_stage": args.num_layers_in_last_pipeline_stage,
            "pipeline_dtype": torch.bfloat16,
        },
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
        export_vllm_fakequant(bridge, model, args.export_unified_hf_path)
    elif use_bridge_export(bridge, model, args):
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
