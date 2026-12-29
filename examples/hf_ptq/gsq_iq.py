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

"""Paired IQ GPTQ/GSQ experiment for Qwen3.8-27B, scored by conditional top-k KL."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import time
from pathlib import Path

import kld_eval
import torch

import modelopt.torch.quantization as mtq
from modelopt.eval import kld
from modelopt.recipe import load_recipe
from modelopt.torch.quantization.ggml.gsq import IQGSQResult, quantize_iq_gsq
from modelopt.torch.quantization.utils import is_quantized_linear
from modelopt.torch.utils.dataset_utils import get_dataset_dataloader
from modelopt.torch.utils.plugins.model_load_utils import get_model, get_tokenizer

__all__ = ["prepare_data", "source_identity", "source_revision", "token_fingerprint"]

MODEL_ID = "Qwen/Qwen3.8-27B"
CALIBRATION_DATASET = "cnn_nemotron_v2_mix"
CALIBRATION_SEQUENCES = 128
SEQUENCE_LENGTH = 2048
FORMATS = ("iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s")


def source_revision(repository: Path) -> str:
    """Read the checkout commit without requiring Git inside the evaluation container."""
    metadata = repository / ".git"
    if metadata.is_file():
        directive = metadata.read_text().strip()
        if not directive.startswith("gitdir: "):
            raise ValueError("Unsupported Git metadata file")
        metadata = (repository / directive.removeprefix("gitdir: ")).resolve()
    common = metadata
    if (metadata / "commondir").is_file():
        common = (metadata / (metadata / "commondir").read_text().strip()).resolve()
    revision = (metadata / "HEAD").read_text().strip()
    if revision.startswith("ref: "):
        reference = revision.removeprefix("ref: ")
        revision = ""
        for directory in (metadata, common):
            if (directory / reference).is_file():
                revision = (directory / reference).read_text().strip()
                break
        if not revision and (common / "packed-refs").is_file():
            for line in (common / "packed-refs").read_text().splitlines():
                candidate, _, name = line.partition(" ")
                if name == reference:
                    revision = candidate
                    break
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Git metadata does not resolve to a 40-character source commit")
    return revision


def source_identity(model_path: str | Path, model_revision: str) -> dict:
    """Verify the official cached snapshot and hash its actual weights and tokenizer artifacts."""
    snapshot = Path(model_path).resolve(strict=True)
    if tuple(snapshot.parts[-3:]) != ("models--Qwen--Qwen3.8-27B", "snapshots", model_revision):
        raise ValueError(
            "Model path must be the official Qwen3.8-27B cached snapshot at the declared revision"
        )
    index = snapshot / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values())
    if not shards or any(
        Path(name).name != name or not name.endswith(".safetensors") for name in shards
    ):
        raise ValueError("The model index must name weight shards inside its snapshot")
    required = ("config.json", "tokenizer.json", "tokenizer_config.json", index.name)
    if any(not (snapshot / name).is_file() for name in required):
        raise ValueError(
            "The official snapshot is missing a required configuration or tokenizer artifact"
        )
    artifacts = shards | {
        path.name
        for path in snapshot.iterdir()
        if path.is_file() and path.suffix in (".json", ".jinja", ".txt", ".model")
    }
    files = {}
    for name in sorted(artifacts):
        path = snapshot / name
        target = path.resolve(strict=True)
        if name in shards and (
            not path.is_symlink()
            or target.parent != snapshot.parents[1] / "blobs"
            or not re.fullmatch(r"[0-9a-f]{64}", target.name)
        ):
            raise ValueError(f"Weight shard {name} must reference an immutable SHA256 cache blob")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if name in shards and digest != target.name:
            raise ValueError(f"Weight shard {name} does not match its SHA256 cache blob")
        files[name] = {"sha256": digest, "bytes": target.stat().st_size}
    return {"model": MODEL_ID, "revision": model_revision, "files": files}


def token_fingerprint(sequences: list[list[int]]) -> str:
    """Hash token IDs and sequence boundaries for reproducible data accounting."""
    return hashlib.sha256(json.dumps(sequences).encode()).hexdigest()


def prepare_data(tokenizer, args, context_limit=None):
    """Return calibration rows, the test and validation prompts, and their fingerprints.

    The test prompts are the ones ``hf_ptq.py --kld_eval`` scores. The validation prompts, the rows
    after them, choose between budgets and are loaded only when there is more than one.
    """
    loader = get_dataset_dataloader(
        CALIBRATION_DATASET,
        tokenizer,
        num_samples=CALIBRATION_SEQUENCES,
        max_sample_length=SEQUENCE_LENGTH,
        apply_chat_template=True,
        pack=True,
        shuffle_seed=args.seed,
    )
    calibration = torch.cat([batch["input_ids"] for batch in loader])
    if len(calibration) != CALIBRATION_SEQUENCES:
        raise ValueError(f"Calibration needs {CALIBRATION_SEQUENCES} rows, got {len(calibration)}")
    count = args.kld_num_examples
    prompts = kld.load_prompts(
        tokenizer,
        args.kld_dataset,
        2 * count if len(set(args.num_steps)) > 1 else count,
        args.kld_max_new_tokens,
        context_limit,
    )
    splits = {"test": prompts[:count], "validation": prompts[count:]}
    metadata = {
        "seed": args.seed,
        "calibration_dataset": CALIBRATION_DATASET,
        "calibration_shape": list(calibration.shape),
        "calibration_sha256": token_fingerprint(calibration.tolist()),
        "kld_options": {k: v for k, v in vars(args).items() if k.startswith("kld_")},
        "prompts": {
            name: {"count": len(rows), "token_sha256": token_fingerprint(rows)}
            for name, rows in splits.items()
        },
    }
    return calibration, splits, metadata


def _write_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    """Run the fixed five-format comparison, selecting budgets on validation only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=list(FORMATS))
    parser.add_argument("--num-steps", nargs="+", type=int, choices=(200, 500), default=[200])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-tolerance", type=float, default=1e-6)
    parser.add_argument("--dry-run", action="store_true")
    kld.add_options(parser.add_argument_group("Conditional top-k KL"))
    args = parser.parse_args()
    kld.check_options(args, parser)
    if not re.fullmatch(r"[0-9a-f]{40}", args.model_revision):
        parser.error("The model revision must be an immutable 40-character commit hash")
    if args.validation_tolerance < 0 or not math.isfinite(args.validation_tolerance):
        parser.error("Validation tolerance must be finite and nonnegative")
    budgets = sorted(set(args.num_steps))
    if budgets[0] != 200:
        parser.error("The 200-update budget is required; 500 is the only optional alternative")
    verified_source = source_identity(args.model_path, args.model_revision)
    source_config_bytes = (Path(args.model_path) / "config.json").read_bytes()
    source_config = json.loads(source_config_bytes)
    text_config = source_config.get("text_config", source_config)
    source_dtype = text_config.get(
        "dtype",
        text_config.get(
            "torch_dtype", source_config.get("dtype", source_config.get("torch_dtype"))
        ),
    )
    if (
        source_config.get("quantization_config") is not None
        or text_config.get("quantization_config") is not None
    ):
        parser.error("The source must be the unquantized BF16 Qwen3.8-27B checkpoint")
    if source_dtype not in ("bfloat16", "torch.bfloat16"):
        parser.error("The source configuration must declare BF16 weights")
    if source_config.get("model_type") != "qwen3_5" or not any(
        name in ("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM")
        for name in source_config.get("architectures", [])
    ):
        parser.error("Use the official Qwen3.8-27B checkpoint with its Qwen3_5 architecture")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "results.json"
    tokenizer = get_tokenizer(args.model_path)
    calibration, splits, data_metadata = prepare_data(
        tokenizer, args, text_config.get("max_position_embeddings")
    )
    report = {
        "model": MODEL_ID,
        "model_path": args.model_path,
        "model_revision": args.model_revision,
        "source_config_sha256": hashlib.sha256(source_config_bytes).hexdigest(),
        "verified_source": verified_source,
        "code_commit": source_revision(Path(__file__).resolve().parents[2]),
        "hostname": platform.node(),
        "versions": {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "datasets")
        },
        "data": data_metadata,
        "budgets": budgets,
        "validation_tolerance": args.validation_tolerance,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "formats": {},
    }
    identity = {
        "code_commit": report["code_commit"],
        "model_revision": args.model_revision,
        "verified_source": verified_source,
        "source_config_sha256": report["source_config_sha256"],
        "data": data_metadata,
        "budgets": budgets,
        "validation_tolerance": args.validation_tolerance,
        "float32_matmul_precision": report["float32_matmul_precision"],
        "source_files": {
            str(path.relative_to(Path(__file__).resolve().parents[2])): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in (
                Path(__file__).resolve(),
                Path(kld_eval.__file__).resolve(),
                Path(kld.__file__).resolve(),
                Path(__file__).resolve().parents[2] / "modelopt/torch/quantization/ggml/gptq.py",
                *sorted(
                    (Path(__file__).resolve().parents[2] / "modelopt/torch/quantization/ggml").glob(
                        "gsq*.py"
                    )
                ),
            )
        },
    }
    identity_path = args.output_dir / "run-identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError(
            "Existing experiment outputs belong to different data, settings, or source"
        )
    if report_path.exists():
        report["formats"] = json.loads(report_path.read_text())["formats"]
    _write_report(identity_path, identity)
    _write_report(report_path, report)
    if args.dry_run:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Run the quantization experiment on a CUDA GPU allocation")
    report["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    references: dict[str, list] = {}
    for format_name in dict.fromkeys(args.formats):
        if "improved" in report["formats"].get(format_name, {}):
            continue
        torch.manual_seed(args.seed)
        model = get_model(args.model_path, attn_implementation="eager").eval()
        if model.get_input_embeddings().weight.dtype != torch.bfloat16 or any(
            module.weight.dtype != torch.bfloat16
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear)
            and "mlp" in name
            and "vision" not in name
            and "visual" not in name
        ):
            raise ValueError("The loaded language model must have BF16 embeddings and MLP weights")
        device = model.get_input_embeddings().weight.device
        if not references:  # The original model's answers are the same for every format.
            references = {
                name: kld_eval.collect_reference(
                    model,
                    prompts,
                    pad_token_id=tokenizer.eos_token_id
                    if tokenizer.pad_token_id is None
                    else tokenizer.pad_token_id,
                    max_new_tokens=args.kld_max_new_tokens,
                    generation_batch_size=args.kld_generation_batch_size,
                    top_k=args.kld_top_k,
                    score_tokens=args.kld_score_tokens,
                    seed=args.kld_seed,
                )
                for name, prompts in splits.items()
                if prompts
            }
        config = load_recipe(f"general/ptq/{format_name}").quantize.model_dump(exclude_unset=True)
        config["quant_cfg"].extend(
            [
                {"quantizer_name": "*visual*", "enable": False},
                {"quantizer_name": "*vision*", "enable": False},
            ]
        )

        @torch.no_grad()
        def forward_loop(current_model):
            for sequence in calibration:
                current_model(sequence.unsqueeze(0).to(device), use_cache=False)

        for index in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(index)
        started = time.perf_counter()
        checkpoint_dir = args.output_dir / format_name
        final_checkpoint = checkpoint_dir / "result.pt"
        if final_checkpoint.exists():
            result = IQGSQResult.load(final_checkpoint)
            mtq.quantize(model, {**config, "algorithm": None}, forward_loop=None)
            result.activate(model, 0)
        else:
            result = quantize_iq_gsq(
                model,
                config,
                forward_loop,
                num_steps=tuple(budgets),
                seed=args.seed,
                checkpoint_dir=checkpoint_dir,
            )
            result.save(final_checkpoint)
        quantized_names = [
            name
            for name, module in model.named_modules()
            if is_quantized_linear(module) and module.weight_quantizer.is_enabled
        ]
        if not quantized_names or any(
            "mlp" not in name or "visual" in name or "vision" in name for name in quantized_names
        ):
            raise RuntimeError("The experiment requires quantization of language MLPs only")
        entry = {
            "recipe": f"general/ptq/{format_name}",
            "quantization_config": config,
            "quantization_seconds": time.perf_counter() - started,
            "peak_allocated_bytes": {
                str(i): torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())
            },
            "quantized_linears": quantized_names,
            "model_dtype": str(next(model.parameters()).dtype),
            "local_reconstruction": result.metrics,
            "validation_kld": {},
        }
        report["formats"][format_name] = entry
        _write_report(report_path, report)
        selected = budgets[0]
        if len(budgets) > 1:
            validation = entry["validation_kld"]
            for budget in (0, *budgets):
                result.activate(model, budget)
                validation[str(budget)] = kld_eval.score(model, references["validation"])
                _write_report(report_path, report)
            for budget in budgets[1:]:
                if validation[str(budget)] < validation[str(selected)] - args.validation_tolerance:
                    selected = budget
        entry["selected_updates"] = selected
        entry["test_kld"] = {}
        for label, budget in (("gptq", 0), ("gsq", selected)):
            result.activate(model, budget)
            entry["test_kld"][label] = kld_eval.score(model, references["test"])
            _write_report(report_path, report)
        entry["kld_difference"] = entry["test_kld"]["gsq"] - entry["test_kld"]["gptq"]
        entry["improved"] = entry["kld_difference"] < 0
        _write_report(report_path, report)
        del result, model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
