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

"""Recipe-driven weight search and source-weight finalization for Bridge QAD."""

import hashlib
import json
import math
import os
from pathlib import Path

import modelopt.torch.quantization as mtq
from modelopt.recipe import ModelOptAutoQuantizeRecipe
from modelopt.torch.quantization.algorithms import AUTO_QUANTIZE_SEARCHERS
from modelopt.torch.quantization.hf_to_megatron import translate_quant_cfg_to_megatron
from modelopt.torch.utils import distributed as dist
from modelopt.torch.utils import print_rank_0, safe_load
from modelopt.torch.utils.plugins.hf_checkpoint_utils import indexed_weight_map

__all__ = [
    "auto_quantize_inputs",
    "auto_quantize_provenance",
    "run_auto_quantize",
    "validate_auto_quantize",
]


def validate_auto_quantize(recipe, *, pp_size=1, cp_size=1, compress=False):
    """Refuse unsupported search modes before loading or converting the model."""
    aq = recipe.auto_quantize
    if pp_size != 1 or cp_size != 1:
        raise ValueError("Bridge AutoQuantize currently requires --pp_size 1 --cp_size 1.")
    if compress:
        raise ValueError("Bridge AutoQuantize saves uncompressed QAD checkpoints; omit --compress.")
    if aq.constraints.cost_model != "weight" or recipe.kv_auto_quantize is not None:
        raise ValueError(
            "Bridge AutoQuantize currently supports weight search only, without a KV search."
        )
    if aq.auto_quantize_method not in ("gradient", "kl_div"):
        raise ValueError("Bridge AutoQuantize currently supports gradient and kl_div scoring.")


def auto_quantize_inputs(recipe, mappings, layer_indices, *, num_experts=0):
    """Resolve recipe selectors through the same registry that maps Bridge's weights."""
    aq = recipe.auto_quantize

    def quant_cfg(entries):
        return [
            e.model_dump()
            for e in translate_quant_cfg_to_megatron(
                entries, mappings, layer_indices, num_experts=num_experts
            )
        ]

    def module_patterns(patterns):
        # The translator understands quantizer names; project its hits back onto modules.
        suffix = ".weight_quantizer"
        entries = quant_cfg([{"quantizer_name": p + suffix, "enable": True} for p in patterns])
        return list(dict.fromkeys(e["quantizer_name"].removesuffix(suffix) for e in entries))

    def config(cfg):
        if cfg is None:
            return None
        result = cfg.model_dump()
        result["quant_cfg"] = quant_cfg(result["quant_cfg"])
        return result

    constraints = aq.constraints.model_dump(exclude_none=True)
    if aq.uses_predicted_damage_target:
        constraints.pop("effective_bits", None)
    if aq.cost_excluded_layers:
        constraints.setdefault("cost", {})["excluded_module_name_patterns"] = module_patterns(
            aq.cost_excluded_layers
        )
    return {
        "constraints": constraints,
        # Candidates match module-relative names during search, not full model paths.
        "quantization_formats": [fmt.model_dump() for fmt in aq.candidate_formats],
        "module_search_spaces": [
            {
                "module_name_patterns": module_patterns(space.module_name_patterns),
                "quantization_formats": [fmt.model_dump() for fmt in space.candidate_formats],
                "allow_no_quant": space.allow_no_quant,
            }
            for space in aq.module_search_spaces
        ],
        "disabled_layers": module_patterns(aq.disabled_layers),
        "fixed_quantization_config": config(recipe.quantize),
        "method": {"method": aq.auto_quantize_method, **(aq.method_options or {})},
    }


def auto_quantize_provenance(model_path, data_loader):
    """Bind reuse to resolved model files and this rank's actual tokenized calibration batches."""

    def model_digest():
        if dist.rank() != 0:
            return None
        root = Path(model_path).resolve()
        if not root.is_dir():
            raise ValueError("AutoQuantize provenance needs a resolved local model directory.")
        weights = {root / name for name in indexed_weight_map(root).values()}
        if not weights:
            index = root / "pytorch_model.bin.index.json"
            weights = (
                {root / name for name in json.loads(index.read_text())["weight_map"].values()}
                if index.is_file()
                else set(root.glob("pytorch_model*.bin"))
            )
        if not weights:
            raise ValueError("Cannot identify the resolved HF model's weight files.")
        # Hash loader-owned assets, not score/export directories stored underneath the source.
        files = weights | {
            path
            for path in root.iterdir()
            if path.is_file()
            and path.suffix in {".json", ".model", ".py", ".tiktoken", ".jinja", ".txt"}
        }
        digest = hashlib.sha256()
        for path in sorted(files):
            digest.update(json.dumps([str(path.relative_to(root)), path.stat().st_size]).encode())
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        return {"path": str(root), "sha256": digest.hexdigest()}

    source = dist.all_reduce(
        "Bridge AutoQuantize source identity", model_digest, lambda values: values[0]
    )
    digest = hashlib.sha256()
    for batch in data_loader:
        for name in ("input_ids", "attention_mask"):
            value = batch[name].detach().cpu().contiguous()
            digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
            digest.update(value.numpy().tobytes())
    return {"model": source, "calibration_sha256": digest.hexdigest()}


def _checkpoint_state(checkpoint, recipe, provenance):
    if checkpoint is None:
        return None
    # Use the searcher's own file/directory and per-rank naming rules.
    searcher = AUTO_QUANTIZE_SEARCHERS[recipe.auto_quantize.auto_quantize_method]()
    searcher.config = {"checkpoint": checkpoint}
    checkpoint_file = searcher._get_checkpoint_path()
    assert checkpoint_file is not None
    path = Path(checkpoint_file)
    metadata = path.with_name(path.name + ".bridge.json")
    signature = hashlib.sha256(
        json.dumps(
            {
                "recipe": recipe.model_dump(mode="json"),
                "source": provenance,
                "rank": dist.rank(),
                "world_size": dist.size(),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    with dist.fail_together("Bridge AutoQuantize checkpoint provenance"):
        root = Path(checkpoint)
        if root.is_file():
            raise ValueError(
                "Bridge AutoQuantize requires a checkpoint directory, not a single file."
            )
        root.mkdir(parents=True, exist_ok=True)
        if metadata.exists():
            if json.loads(metadata.read_text())["signature"] != signature:
                raise ValueError(
                    "AutoQuantize checkpoint belongs to another recipe, source or layout; use a new path."
                )
        elif path.exists():
            raise ValueError(
                "AutoQuantize checkpoint has no Bridge provenance; use a new checkpoint path."
            )
        else:
            metadata.parent.mkdir(parents=True, exist_ok=True)
            metadata.write_text(json.dumps({"signature": signature}))
        # A calibration-only resume saves back to this file after scoring.
        state = (
            safe_load(path, map_location="cpu", mmap=False, weights_only=True)
            if path.is_file()
            else None
        )
    return state


def _same_stage(values):
    if len(set(values)) != 1:
        raise ValueError(
            "Incomplete AutoQuantize checkpoint state across ranks; restart search in a new checkpoint directory."
        )
    return values[0]


def run_auto_quantize(
    model,
    recipe: ModelOptAutoQuantizeRecipe,
    data_loader,
    *,
    mappings,
    layer_indices,
    forward_step,
    forward_backward_step=None,
    checkpoint=None,
    score_batch_size=1,
    provenance=None,
):
    """Search, or finalize saved scores on fresh source weights; return whether to save for QAD.

    A recipe with ``finalize_algorithm`` needs two identical invocations: the first saves scores,
    the second calibrates the frozen formats without retaining another model-sized weight copy.
    """
    validate_auto_quantize(recipe)
    aq = recipe.auto_quantize
    if aq.finalize_algorithm is not None and not checkpoint:
        raise ValueError("finalize_algorithm requires --auto_quantize_checkpoint.")
    with dist.fail_together("Bridge AutoQuantize recipe translation"):
        if score_batch_size < 1 or len(data_loader) < 1:
            raise ValueError(
                "AutoQuantize requires a nonempty calibration loader and positive scoring batch size."
            )
        num_experts = getattr(getattr(model, "config", None), "num_moe_experts", 0) or 0
        inputs = auto_quantize_inputs(recipe, mappings, layer_indices, num_experts=num_experts)
        kv_entries = (
            [
                e.model_dump()
                for e in translate_quant_cfg_to_megatron(
                    aq.kv_cache.quant_cfg, mappings, layer_indices, num_experts=num_experts
                )
                if e.quantizer_name != "*"
            ]
            if aq.kv_cache is not None
            else []
        )
    # A directory with a trailing separator cannot trigger BaseSearcher's legacy single-file fallback.
    checkpoint = str(Path(checkpoint).absolute()) + os.sep if checkpoint is not None else None
    state = _checkpoint_state(checkpoint, recipe, provenance)
    stage = dist.all_reduce(
        "Bridge AutoQuantize checkpoint stage",
        lambda: (
            bool(state and state.get("quantizer_states")),
            bool(state and state.get("candidate_stats")),
        ),
        _same_stage,
    )
    finalize = aq.finalize_algorithm is not None and stage[1]

    def calibrate(module):
        for batch in data_loader:
            forward_step(module, batch)

    if finalize:
        with dist.fail_together("Bridge AutoQuantize frozen config"):
            names = dict(model.named_modules())
            if any(
                name not in names
                for stat in state["candidate_stats"].values()
                for name in stat["module_names"]
            ):
                raise ValueError(
                    "AutoQuantize scores name modules absent from this Megatron model."
                )
            quant_config = mtq.get_auto_quantize_config(
                state, inputs["constraints"], algorithm=aq.finalize_algorithm
            )
        mtq.quantize(model, quant_config, calibrate)
    else:
        mtq.auto_quantize(
            model,
            **inputs,
            data_loader=data_loader,
            forward_step=forward_step,
            forward_backward_step=forward_backward_step
            if aq.auto_quantize_method == "gradient"
            else None,
            num_calib_steps=len(data_loader),
            num_score_steps=min(
                len(data_loader), max(math.ceil(aq.score_size / score_batch_size), 1)
            ),
            checkpoint=checkpoint,
            checkpoint_state=state or {},
            verbose=True,
        )
        if aq.finalize_algorithm is not None:
            print_rank_0(
                "Saved AutoQuantize scores; rerun the same command to finalize the QAD checkpoint."
            )
            return False

    if aq.kv_cache is not None:
        mtq.set_quantizer_by_cfg(model, kv_entries)
        with mtq.set_quantizer_by_cfg_context(
            model, [{"quantizer_name": "*", "enable": False}, *kv_entries]
        ):
            mtq.calibrate(model, algorithm=aq.kv_cache.algorithm, forward_loop=calibrate)
    return True
