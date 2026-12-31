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
     enabled quantizer. Otherwise ModelOpt's Megatron exporter writes it at
     tensor_model_parallel_size=1: use --pp_size and/or --ep_size to shard a large model, except
     GGML / IQ formats (TP=1 and PP=1). A VLM's
     language-model-only (QAD) checkpoint is loaded over the HF weights, so its export carries the
     HF vision tower. --export_extra_modules writes the speculative-decoding (EAGLE-3) draft
     instead of the model, at any parallelism.

Example usage to export an FP8 checkpoint produced by quantize.py:

    torchrun --nproc_per_node 2 export_quantized_megatron_to_hf.py \
        --hf_model_name_or_path Qwen/Qwen3-8B \
        --megatron_path /tmp/Qwen3-8B-FP8-megatron \
        --pp_size 2 \
        --export_unified_hf_path /tmp/Qwen3-8B-FP8-hf

With --vllm_fakequant_export, weight quantizers are folded into floating-point weights and
Megatron-Bridge saves them for evaluation (any TP / EP / PP, LLMs and VLMs).
Encoded HF references require Bridge's dtype-preserving plain-export API.
The enabled activation and KV-cache quantizers go to quantizer_state.pth and quant_recipe.yaml sidecars, which
examples/vllm_serve/vllm_serve_fakequant.py loads to evaluate the checkpoint with vLLM. Formats
without them (e.g. weight-only GGML IQ2) need no sidecars and serve with stock vLLM:

    torchrun --nproc_per_node 2 export_quantized_megatron_to_hf.py \
        --hf_model_name_or_path Qwen/Qwen3-8B \
        --megatron_path /tmp/Qwen3-8B-NVFP4-QAD/checkpoints \
        --tp_size 2 \
        --vllm_fakequant_export \
        --export_unified_hf_path /tmp/Qwen3-8B-NVFP4-QAD-vllm-fq

The HF reference supplies names, formats, and shard layout; the trained weights and ModelOpt
state come from --megatron_path. --exclude_mtp omits MTP blocks with either writer; packed
deployment prefers AutoBridge.save_hf_pretrained_modelopt and retains the native compatibility
fallback for unsupported checkpoints.

See `README.md` in this directory for more details.
"""

import argparse
import json
import re
import warnings
from contextlib import contextmanager
from functools import partial
from importlib import import_module
from inspect import signature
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
from modelopt.torch.export import copy_non_model_files, ensure_local_checkpoint
from modelopt.torch.export.convert_hf_config import exclude_mtp_from_hf_config
from modelopt.torch.export.plugins.vllm_fakequant_megatron_checks import (
    check_mcore_vllm_fakequant_quantizers,
    get_state_export_recipe,
)
from modelopt.torch.export.quant_utils import uses_iq_quantization
from modelopt.torch.export.quantized_weight_export import get_quantized_weight_export_spec
from modelopt.torch.quantization.linear_attention import get_linear_attention_layers
from modelopt.torch.utils import print_args, print_rank_0, warn_rank_0
from modelopt.torch.utils.mlflow import Tool, masked_args


def _mbridge_call(name, *args, **kwargs):
    # Native dependencies are optional until an export path is selected.
    backend = import_module("modelopt.torch.utils.plugins.mbridge")
    return getattr(backend, name)(*args, **kwargs)


def _bridge_module_name(name: str) -> str:
    return _mbridge_call("bridge_module_name", name)


get_checkpoint_vocab_size = partial(_mbridge_call, "get_checkpoint_vocab_size")
get_language_model = partial(_mbridge_call, "get_language_model")
is_vlm_config = partial(_mbridge_call, "is_vlm_config")
load_mbridge_model_from_hf = partial(_mbridge_call, "load_mbridge_model_from_hf")
load_modelopt_megatron_checkpoint = partial(_mbridge_call, "load_modelopt_megatron_checkpoint")
resolve_megatron_moe_layout = partial(_mbridge_call, "resolve_megatron_moe_layout")
resolve_modelopt_megatron_checkpoint = partial(
    _mbridge_call, "resolve_modelopt_megatron_checkpoint"
)
use_moe_grouped_gemm = partial(_mbridge_call, "use_moe_grouped_gemm")


def is_safe_repo(*args, **kwargs):
    # Optional native dependencies are needed only after metadata preflight.
    return import_module(_bridge_module_name("hf_pretrained.utils")).is_safe_repo(*args, **kwargs)


def export_megatron_speculative_draft(*args, **kwargs):
    # Imports Megatron, which metadata-only checks do not need.
    from modelopt.torch.export import export_megatron_speculative_draft as export

    return export(*args, **kwargs)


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
        help=(
            "HuggingFace reference for model structure, tokenizer, config and export layout. "
            "Encoded references need Bridge's dtype-preserving fake-export API."
        ),
    )
    parser.add_argument(
        "--megatron_path",
        type=str,
        required=True,
        help="Path to the quantized Megatron checkpoint produced by quantize.py.",
    )
    parser.add_argument(
        "--exclude_mtp",
        action="store_true",
        help="Omit MTP blocks from the model and exported HF configuration with either writer.",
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
            "The expert layout must match the saved Megatron checkpoint."
        ),
    )
    parser.add_argument(
        "--vllm_fakequant_export",
        action="store_true",
        help=(
            "Fold weight quantizers and save floating-point weights through Megatron-Bridge, for "
            "accuracy evaluation in vLLM of formats it has no kernels for (e.g. NVFP4 QAD on "
            "Hopper, GGML IQ2). Enabled activation and KV-cache quantizers go to "
            "quantizer_state.pth and quant_recipe.yaml sidecars for vllm_serve_fakequant.py. "
            "Trained weights and ModelOpt state still come from --megatron_path."
        ),
    )
    parser.add_argument(
        "--export_extra_modules",
        action="store_true",
        help=(
            "Write the speculative-decoding (EAGLE-3) draft module as a separate HF draft "
            "checkpoint instead of the model; export the model in a run without this flag."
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
            "exporter needs 1."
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


def _native_exporter():
    # The deprecated backend is optional for Bridge-only export, including after its removal.
    module_name = "modelopt.torch.export.unified_export_megatron"
    try:
        backend = import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        raise RuntimeError(
            "The native Megatron export fallback is unavailable; use a Megatron-Bridge "
            "with save_hf_pretrained_modelopt support for this checkpoint."
        ) from error
    if not callable(getattr(backend, "export_mcore_gpt_to_hf", None)):
        raise RuntimeError(
            "The native Megatron export fallback has been removed; use "
            "Megatron-Bridge's save_hf_pretrained_modelopt for this checkpoint."
        )
    return backend


def validate_export_request(
    args: argparse.Namespace, source_config: dict, *, native: bool = False
) -> dict:
    """Validate shared metadata, and the native mapping only when that writer is selected."""
    if args.ep_size < 1:
        raise ValueError("--ep_size must be positive.")
    text_config = source_config.get("text_config") or source_config
    if args.vllm_fakequant_export:
        source = args.local_checkpoint_path
        destination = args.export_unified_hf_path
        if source is not None and destination is not None:
            if Path(source).resolve() == Path(destination).resolve():
                raise ValueError("Fake export destination must differ from its HF reference.")
        if _encoded_hf_reference(source_config) and not _bridge_preserves_parameter_dtype():
            raise RuntimeError(
                "Fake export from an encoded HF reference needs Megatron-Bridge's "
                'weight_dtype="megatron" API (Megatron-LM #10249). Upgrade Bridge or use '
                "a matching floating-point HF reference; see examples/megatron_bridge/README.md."
            )
    num_experts = next(
        (
            text_config[key]
            for key in ("num_local_experts", "n_routed_experts", "num_experts")
            if text_config.get(key) is not None
        ),
        None,
    )
    if num_experts is not None and num_experts % args.ep_size:
        raise ValueError("The routed expert count must be divisible by --ep_size.")
    if not native:
        return {}
    architectures = source_config.get("architectures") or []
    rules = _native_exporter().all_mcore_hf_export_mapping.get(
        architectures[0] if architectures else "", {}
    )
    capabilities = {
        name: rules[name]
        for name in (
            "main_model_only",
            "unsharded_weights_only",
            "sequential_experts_only",
            "require_empty_output",
            "per_layer_quantization_config",
            "preserve_parameter_dtype",
            "weight_only",
            "supported_weight_formats",
            "quantized_module_patterns",
        )
        if name in rules
    }
    if args.tp_size != 1:
        raise ValueError("ModelOpt's native writer requires --tp_size 1.")
    if capabilities.get("main_model_only"):
        if not args.exclude_mtp:
            raise ValueError("The selected mapping requires explicit --exclude_mtp.")
    if capabilities.get("unsharded_weights_only"):
        if args.tp_size != 1 or args.pp_size != 1:
            raise ValueError("The selected mapping requires --tp_size 1 --pp_size 1.")
        if any(
            getattr(args, name, None) is not None
            for name in ("num_layers_in_first_pipeline_stage", "num_layers_in_last_pipeline_stage")
        ):
            raise ValueError("The selected mapping does not support pipeline layer overrides.")
    if capabilities.get("sequential_experts_only") and not args.no_moe_grouped_gemm:
        raise ValueError("The selected mapping requires explicit --no_moe_grouped_gemm.")
    if capabilities.get("require_empty_output"):
        output = Path(args.export_unified_hf_path)
        if output.is_symlink() or (
            output.exists() and (not output.is_dir() or any(output.iterdir()))
        ):
            raise ValueError("The selected mapping needs a fresh, empty output directory.")
    return capabilities


def preflight_export(args: argparse.Namespace, *, native: bool = False) -> dict:
    """Agree on export metadata and the selected writer's limits on every rank."""

    def inspect():
        config = json.loads((Path(args.local_checkpoint_path) / "config.json").read_text())
        capabilities = validate_export_request(args, config, native=native)
        return (
            capabilities,
            config,
            str(Path(args.export_unified_hf_path).resolve()),
            args.tp_size,
            args.pp_size,
            args.ep_size,
            args.num_layers_in_first_pipeline_stage,
            args.num_layers_in_last_pipeline_stage,
            args.megatron_path,
            getattr(args, "exclude_mtp", False),
            args.no_moe_grouped_gemm,
            args.vllm_fakequant_export,
            args.modelopt_megatron_exporter,
            args.export_extra_modules,
            native,
        )

    def agree(found):
        if any(value != found[0] for value in found[1:]):
            raise ValueError("Export source, destination or parallelism differs across ranks.")
        return found[0][0]

    return dist.all_reduce("Export metadata preflight", inspect, combine=agree)


def _encoded_hf_reference(config: dict) -> bool:
    for scope in (config, config.get("text_config") or {}):
        quantization = scope.get("quantization_config") or {}
        if any(
            value and str(value).lower() != "none"
            for value in (quantization.get("quant_method"), quantization.get("quant_algo"))
        ):
            return True
        for name in ("dtype", "torch_dtype", "expert_dtype"):
            dtype = str(scope.get(name, "")).lower().removeprefix("torch.")
            if dtype.startswith(
                ("fp4", "fp8", "float8", "nvfp4", "mxfp4", "int", "uint", "iq", "q4", "q8")
            ):
                return True
    return False


def _bridge_preserves_parameter_dtype(bridge=None) -> bool:
    if bridge is None:
        # Bridge is optional until export is selected; --help needs no native dependencies.
        from megatron.bridge import AutoBridge

        bridge = AutoBridge
    save = getattr(bridge, "save_hf_pretrained", None)
    return (
        callable(save)
        and "weight_dtype" in signature(save).parameters
        and "megatron" in getattr(bridge, "SUPPORTED_WEIGHT_DTYPE_MODES", ())
    )


def _save_kimi_linear_weights(bridge, model, export_dir: Path) -> None:
    """Match the HF router bias dtype without downcasting the KDA gate parameters."""
    source = bridge.hf_pretrained.state.source

    def weights():
        for name, tensor in bridge.export_hf_weights([model], cpu=True):
            # Megatron keeps router biases in FP32 even for BF16 checkpoints.
            # A global weight_dtype would also cast A_log and dt_bias to BF16.
            if name.endswith(".gate.e_score_correction_bias"):
                tensor = tensor.to(dtype=source[name].dtype)
            yield name, tensor

    source.save_generator(weights(), export_dir, strict=True)


def _clean_float_export_config(export_dir: Path) -> None:
    """Drop packed weight declarations copied from the HF reference and an older state recipe."""
    config_path = export_dir / "config.json"
    config = json.loads(config_path.read_text())
    changed = False
    for scope in (config, config.get("text_config")):
        if isinstance(scope, dict) and "quantization_config" in scope:
            del scope["quantization_config"]
            changed = True
    if changed:
        config_path.write_text(json.dumps(config, indent=2))
    (export_dir / "hf_quant_config.json").unlink(missing_ok=True)
    # A state export writes its recipe after this. One left by an earlier export would apply to
    # the new weights.
    (export_dir / "linear_attention_recipe.yaml").unlink(missing_ok=True)


def _agree_on_state_recipe(recipes: list[str | None]) -> str | None:
    if any(recipe != recipes[0] for recipe in recipes):
        raise ValueError(
            "Every rank must hold the same FP4 state policy; choose a pipeline layout with "
            "linear attention on every stage"
        )
    return recipes[0]


def export_linear_attention_state(
    bridge, model, export_dir: Path, recipe: str, *, kimi_linear: bool
) -> None:
    """Keep dynamic state QDQ in a standalone recipe with no calibrated tensors.

    Collective: rank 0 writes the files, and a failure there raises on every rank.
    """
    conflicts = (
        "vllm_fq_modelopt_state.pth",
        "quantizer_state.pth",
        "quant_recipe.yaml",
        "hf_quant_config.json",
        "linear_attention_recipe.yaml",
    )

    def prepare():
        if any((export_dir / name).exists() for name in conflicts):
            raise ValueError("Use a fresh export directory without other quantization sidecars")
        export_dir.mkdir(parents=True, exist_ok=True)
        bridge.hf_pretrained.save_artifacts(export_dir)

    dist.broadcast_from("State export directory", prepare)
    # State has no HF weight mapping. The validated policy is saved separately,
    # so exclude just its quantizers from Bridge's activation-sidecar discovery.
    name = "*kda_state_quantizer" if kimi_linear else "*gdn_state_quantizer"
    with mtq.set_quantizer_by_cfg_context(model, [{"quantizer_name": name, "enable": False}]):
        if kimi_linear:
            _save_kimi_linear_weights(bridge, model, export_dir)
        else:
            # Apply the zero-centered GDN norm conversion in FP32: BF16 would lose small trained
            # changes when it adds 1. Every other weight keeps its dtype.
            for layer in get_linear_attention_layers(model):
                layer.out_norm.float()
            bridge.save_hf_weights([model], export_dir)

    def finish():
        _clean_float_export_config(export_dir)
        (export_dir / "linear_attention_recipe.yaml").write_text(recipe)

    dist.broadcast_from("State export recipe", finish)


def export_vllm_fakequant(bridge, model: list, export_dir: str) -> None:
    """Fold weight quantizers and save floating-point values through stock Bridge.

    Megatron-Bridge writes the enabled quantizers' ranges and settings under HF names to
    ``quantizer_state.pth`` and ``quant_recipe.yaml``, the sidecars ``vllm_serve_fakequant.py``
    loads; it writes none when no quantizer is left enabled (e.g. weight-only formats).
    """

    if not callable(getattr(bridge._model_bridge, "build_modelopt_quantizer_recipe", None)):
        raise RuntimeError(
            "--vllm_fakequant_export needs a Megatron-Bridge that writes the quantizer sidecars "
            "(quantizer_state.pth and quant_recipe.yaml), such as the one in nemo:26.12."
        )
    if _bridge_preserves_parameter_dtype(bridge):
        save_options = {"weight_dtype": "megatron"}
    else:
        config = bridge.hf_pretrained.config
        config = config if isinstance(config, dict) else config.to_dict()
        if _encoded_hf_reference(config):
            raise RuntimeError(
                'Encoded HF references need Bridge\'s weight_dtype="megatron" API '
                "(Megatron-LM #10249); upgrade Bridge or use a floating-point HF reference."
            )
        save_options = {}
    for chunk in model:
        check_mcore_vllm_fakequant_quantizers(unwrap_model(chunk))
    for chunk in model:
        mtq.fold_weight(unwrap_model(chunk))
    bridge.save_hf_pretrained(model, export_dir, **save_options)

    dist.broadcast_from(
        "Fake-quantized export configuration", lambda: _clean_float_export_config(Path(export_dir))
    )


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
    # Native Bridge is optional until this export path is selected.
    model_bridge_class = import_module(
        _bridge_module_name("conversion.model_bridge")
    ).MegatronModelBridge

    try:
        model_bridge_type = type(bridge._model_bridge)
    except (AttributeError, ValueError, NotImplementedError):  # no resolvable model bridge
        return None
    base = model_bridge_class.postprocess_hf_export_weights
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
    ``AutoBridge.save_hf_pretrained_modelopt`` and doesn't cover models whose bridge it rejects
    (see :func:`bridge_rejected_by_quantized_export`), and packs fewer weight formats (see
    :func:`unexportable_weight`), e.g. not a GGML / IQ weight whose TP shards would split its
    blocks.
    """
    module_name = _bridge_module_name("conversion.modelopt_utils")
    try:
        utilities = import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        check_exportable_quantizers = None
    else:
        check_exportable_quantizers = getattr(utilities, "check_exportable_quantizers", None)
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
    # The same model bridge on every rank.
    if (rejected := bridge_rejected_by_quantized_export(bridge)) is not None:
        return f"Megatron-Bridge's quantized export rejects {rejected}", ggml
    if unexportable:
        detail = f": {weight}" if weight is not None else " on another rank"
        return f"Megatron-Bridge can't pack some quantized weights{detail}", ggml
    assert check_exportable_quantizers is not None
    try:
        # Collective: raises on every rank if any rank holds a quantizer it can't export.
        check_exportable_quantizers(model)
    except RuntimeError as e:
        return f"Megatron-Bridge can't export some quantizers ({e})", ggml
    return None, ggml


def use_bridge_export(bridge, model: list, args: argparse.Namespace) -> bool:
    """Whether Megatron-Bridge writes the unified export, else ModelOpt's Megatron exporter.

    Decided alike on every rank, which all raise if the exporter it falls to can't run at this
    parallelism (also when --modelopt_megatron_exporter selects it).
    """
    unsupported, ggml = bridge_export_unsupported(bridge, model, args)
    if unsupported is None:
        return True
    # Native Core is optional until exporter routing inspects a built model.
    from megatron.core.models.hybrid.hybrid_model import HybridModel

    # Before the parallelism errors below, which a rerun at the parallelism they ask for wouldn't
    # get past. The same model type on every rank.
    language_model, _ = get_language_model(unwrap_model(model[0]))
    if isinstance(language_model, HybridModel) and not _native_exporter().has_hybrid_export_rules(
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


def load_quantized_checkpoint(
    bridge, model: list, args: argparse.Namespace, checkpoint_path: str
) -> None:
    """Load the quantized Megatron checkpoint into ``model``.

    Megatron-Bridge saves the whole in-memory model, and a VLM's QAD checkpoint holds only the
    language model: for its Megatron-Bridge export, the HF weights (with the vision tower) load
    first and the checkpoint over them. The checkpoint iteration is resolved once for both steps.
    """
    checkpoint_path, language_model_only = resolve_modelopt_megatron_checkpoint(
        model, checkpoint_path
    )
    # The vLLM fake-quant export loaded the HF weights already, ModelOpt's exporter, when selected
    # up front, copies the vision tower from the HF source itself, and a draft export needs none.
    if language_model_only and not (
        args.vllm_fakequant_export or args.modelopt_megatron_exporter or args.export_extra_modules
    ):
        bridge.load_hf_weights(model, args.local_checkpoint_path)
    print_rank_0(f"Loading quantized Megatron checkpoint from {checkpoint_path}...")
    load_modelopt_megatron_checkpoint(model, checkpoint_path)


@contextmanager
def without_eagle_draft(model: list):
    """Detach any EAGLE draft, which the main-model exporters have no mapping for."""
    chunks = [unwrap_model(chunk) for chunk in model]
    drafts = [chunk._modules.pop("eagle_module", None) for chunk in chunks]
    try:
        yield
    finally:
        for chunk, draft in zip(chunks, drafts):
            if draft is not None:
                chunk._modules["eagle_module"] = draft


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
    print_rank_0(
        f"Exporting to HuggingFace (unified) checkpoint at {args.export_unified_hf_path}..."
    )
    # TODO: Gemma3-VL is not in export_mcore_gpt_to_hf's per-arch mappings yet.
    # use_bridge_export warned already, with the reason this script falls back to it.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "export_mcore_gpt_to_hf is deprecated", DeprecationWarning
        )
        options = {"export_mtp": False} if getattr(args, "exclude_mtp", False) else {}
        _native_exporter().export_mcore_gpt_to_hf(
            unwrapped_model,
            args.local_checkpoint_path,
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
    if args.vllm_fakequant_export and args.modelopt_megatron_exporter:
        raise ValueError(
            "--vllm_fakequant_export uses Megatron-Bridge and cannot be combined with "
            "--modelopt_megatron_exporter."
        )
    if args.export_extra_modules and (
        args.vllm_fakequant_export or args.modelopt_megatron_exporter
    ):
        raise ValueError(
            "--export_extra_modules exports only the draft, which neither "
            "--vllm_fakequant_export nor --modelopt_megatron_exporter applies to."
        )
    native_requested = args.modelopt_megatron_exporter
    preflight_export(args, native=native_requested)
    trust_remote_code = is_safe_repo(
        trust_remote_code=args.trust_remote_code, hf_path=args.local_checkpoint_path
    )
    provider_overrides = {
        "gradient_accumulation_fusion": False,
        "tensor_model_parallel_size": args.tp_size,
        "pipeline_model_parallel_size": args.pp_size,
        "expert_model_parallel_size": args.ep_size,
        "expert_tensor_parallel_size": 1,  # Expert tensor parallelism is not supported
        "num_layers_in_first_pipeline_stage": args.num_layers_in_first_pipeline_stage,
        "num_layers_in_last_pipeline_stage": args.num_layers_in_last_pipeline_stage,
        "pipeline_dtype": torch.bfloat16,
    }
    if args.exclude_mtp:
        provider_overrides["mtp_num_layers"] = 0

    # Pin the iteration before reading any dimensions from a live checkpoint root.
    checkpoint_path, checkpoint_layout = resolve_megatron_moe_layout(args.megatron_path)
    # Kimi-Linear has a custom hybrid layer factory and grouped expert mappings
    # in Bridge. ModelOpt's legacy HF mapping table does not describe them.
    kimi_linear = args.vllm_fakequant_export and (
        json.loads((Path(args.local_checkpoint_path) / "config.json").read_text()).get("model_type")
        == "kimi_linear"
    )
    if kimi_linear:
        if args.no_moe_grouped_gemm or checkpoint_layout is False:
            raise ValueError("Kimi-Linear requires its native grouped expert layout")
        # Training can pad the HF vocabulary to accommodate the extended tokenizer.
        provider_overrides["vocab_size"] = get_checkpoint_vocab_size(checkpoint_path)

    # Build the model structure from HF
    bridge, _provider, model, _unwrapped_model, _tokenizer = load_mbridge_model_from_hf(
        hf_model_name_or_path=args.local_checkpoint_path,
        trust_remote_code=trust_remote_code,
        moe_grouped_gemm=kimi_linear
        or use_moe_grouped_gemm(
            args.local_checkpoint_path,
            trust_remote_code=trust_remote_code,
            force_sequential=args.no_moe_grouped_gemm,
            checkpoint_layout=checkpoint_layout,
        ),
        provider_overrides=provider_overrides,
        init_model_parallel=True,
        # The weights come from the Megatron checkpoint. Megatron-Bridge saves the whole in-memory
        # model, and a VLM's QAD checkpoint holds only the language model, so load the HF vision
        # tower first.
        load_weights=args.vllm_fakequant_export
        and is_vlm_config(args.local_checkpoint_path, trust_remote_code=trust_remote_code),
    )
    if args.exclude_mtp:
        # Bridge saves its source HF config; the model provider override alone does not update it.
        exclude_mtp_from_hf_config(bridge.hf_pretrained.config)
    # Load the quantized checkpoint (with the correct layer spec) rather than reconstructing it from the checkpoint
    # config, which avoids the non-serializable layer-spec issue for MoE / Mamba models.
    load_quantized_checkpoint(bridge, model, args, checkpoint_path)
    unwrapped_model = unwrap_model(model[0])
    mtq.merge_quant_lora(unwrapped_model)

    # A draft-only export has its own validation and never exports the base model. The state policy
    # covers the base model only, so its scan and export leave out an EAGLE draft.
    state_recipe = None
    if not args.export_extra_modules:
        with without_eagle_draft(model):
            state_recipe = dist.all_reduce(
                "FP4 state policy",
                lambda: get_state_export_recipe(unwrapped_model, kimi_linear=kimi_linear),
                combine=_agree_on_state_recipe,
            )
    if state_recipe is not None:
        if not args.vllm_fakequant_export or len(model) != 1:
            raise ValueError(
                "K128 state export requires --vllm_fakequant_export and one model chunk per rank"
            )
        if kimi_linear and dist.size() != 1:
            raise ValueError("Kimi-Linear state export runs on one rank")
        with without_eagle_draft(model):
            export_linear_attention_state(
                bridge,
                unwrapped_model,
                Path(args.export_unified_hf_path),
                state_recipe,
                kimi_linear=kimi_linear,
            )
    elif args.vllm_fakequant_export:
        print_rank_0(f"Exporting vLLM fake-quant checkpoint to {args.export_unified_hf_path}...")
        export_vllm_fakequant(bridge, model, args.export_unified_hf_path)
    elif args.export_extra_modules:
        print_rank_0(
            f"Exporting the speculative-decoding draft to {args.export_unified_hf_path}..."
        )
        export_megatron_speculative_draft(unwrapped_model, args.export_unified_hf_path)
    else:
        with without_eagle_draft(model):
            if use_bridge_export(bridge, model, args):
                export_bridge_hf(bridge, model, args)
            else:
                if not native_requested:
                    preflight_export(args, native=True)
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
