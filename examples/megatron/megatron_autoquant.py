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


"""AutoQuantize search and fresh-checkpoint calibration for Megatron-LM PTQ."""

import hashlib
import json
import math
import os
import re
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.hf_to_megatron import (
    QuantizerCounterpart,
    WeightCounterpart,
    quantizer_counterparts,
    translate_quant_cfg_to_megatron,
)
from modelopt.torch.utils import distributed as dist
from modelopt.torch.utils import print_rank_0, safe_load

__all__ = ["run_auto_quantize", "validate_auto_quantize"]

_EXPERT = re.compile(r"\.experts\.local_experts\.(\d+)\.")


def validate_auto_quantize(recipe, *, pp_size, cp_size, text, checkpoint):
    """Check supported recipe and runtime settings before resolving model weights."""
    aq = recipe.auto_quantize
    if pp_size != 1 or cp_size != 1 or not text:
        raise ValueError("Megatron-LM AutoQuantize requires text calibration with PP=1 and CP=1.")
    if aq.constraints.cost_model != "weight" or recipe.kv_auto_quantize is not None:
        raise ValueError("Megatron-LM AutoQuantize supports weight search without KV-cache search.")
    if aq.auto_quantize_method not in ("gradient", "kl_div"):
        raise ValueError("Megatron-LM AutoQuantize supports gradient and kl_div scoring.")
    if aq.finalize_algorithm is not None and checkpoint is None:
        raise ValueError("finalize_algorithm requires --auto_quantize_checkpoint.")


def _weight_counterparts(model, registry=None, rename=None):
    for module_name, module in model.named_modules():
        if not module_name or not hasattr(module, "weight"):
            continue
        # A tied output layer has no weight Parameter but still represents the HF head.
        name = f"{module_name}.weight"
        global_name, expert_index = name, None
        if expert := _EXPERT.search(name):
            # PP=1 keeps layer numbering global. MoELayer knows the global expert indices
            # assigned to its SequentialMLP, even with expert tensor parallelism.
            layer = model.get_submodule(name[: expert.start()])
            expert_index = layer.local_expert_indices[int(expert[1])]
            global_name = f"{name[: expert.start(1)]}{expert_index}{name[expert.end(1) :]}"
        mapping = registry.megatron_to_hf_lookup(global_name) if registry is not None else None
        hf = mapping.hf_param if mapping is not None else ()
        hf = tuple(hf.values()) if isinstance(hf, dict) else (hf,) if isinstance(hf, str) else hf
        hf = tuple(rename(key) for key in hf if not key.endswith(".__init_only__"))
        yield WeightCounterpart(name, hf, expert_index, global_name)


def _counterparts(model, bridge):
    registry = rename = None
    if bridge is not None:
        # Transformers' conversion table can fuse experts and rename checkpoint keys.
        import transformers
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import (
            WeightConverter,
            WeightRenaming,
            rename_source_key,
        )

        # AutoBridge has no public mapping-registry accessor.
        registry = bridge._model_bridge.mapping_registry()
        config = bridge.hf_pretrained
        model_class = getattr(transformers, (config.architectures or [""])[0], None)
        conversions = []
        if model_class is not None and not type(config).__module__.startswith(
            "transformers_modules"
        ):
            with torch.device("meta"):
                conversions = get_model_conversion_mapping(model_class._from_config(config))
        renamings = [rule for rule in conversions if isinstance(rule, WeightRenaming)]
        converters = [rule for rule in conversions if isinstance(rule, WeightConverter)]

        def rename(key):
            return rename_source_key(key, renamings, converters)[0]

    weights = list(_weight_counterparts(model, registry, rename))
    pairs = quantizer_counterparts(weights)
    # Native-only weights also need global numbering for indexed EP selectors.
    for weight in weights:
        for suffix in ("weight_quantizer", "input_quantizer", "output_quantizer"):
            name = f"{weight.megatron.removesuffix('.weight')}.{suffix}"
            global_name = f"{weight.global_name.removesuffix('.weight')}.{suffix}"
            pairs.setdefault(name, QuantizerCounterpart(global_name, ()))
    return pairs


def _search_inputs(recipe, pairs):
    aq = recipe.auto_quantize
    # Project quantizer counterparts onto their owning modules, preserving the packed HF
    # parameter name for fused experts. The same translation validates mixed fused selectors.
    module_pairs = {
        name.removesuffix(".weight_quantizer"): QuantizerCounterpart(
            pair.global_name.removesuffix(".weight_quantizer"),
            tuple(
                re.sub(r"(?:\.weight_quantizer|_weight_quantizers?)(?:\.\d+)?$", "", hf)
                for hf in pair.hf
            ),
        )
        for name, pair in pairs.items()
        if name.endswith(".weight_quantizer")
    }

    def patterns(values):
        entries = [{"quantizer_name": value, "enable": True} for value in values]
        return list(
            dict.fromkeys(
                e.quantizer_name for e in translate_quant_cfg_to_megatron(entries, module_pairs)
            )
        )

    def quant_cfg(entries):
        return [e.model_dump() for e in translate_quant_cfg_to_megatron(entries, pairs)]

    constraints = aq.constraints.model_dump(exclude_none=True)
    if aq.cost_excluded_layers:
        constraints.setdefault("cost", {})["excluded_module_name_patterns"] = patterns(
            aq.cost_excluded_layers
        )
    fixed = recipe.quantize.model_dump() if recipe.quantize is not None else None
    if fixed is not None:
        fixed["quant_cfg"] = quant_cfg(fixed["quant_cfg"])
    return {
        "constraints": constraints,
        "quantization_formats": [fmt.model_dump() for fmt in aq.candidate_formats],
        "module_search_spaces": [
            {
                "module_name_patterns": patterns(space.module_name_patterns),
                "quantization_formats": [fmt.model_dump() for fmt in space.candidate_formats],
                "allow_no_quant": space.allow_no_quant,
            }
            for space in aq.module_search_spaces
        ],
        "disabled_layers": patterns(aq.disabled_layers),
        "fixed_quantization_config": fixed,
        "method": {"method": aq.auto_quantize_method, **(aq.method_options or {})},
    }


def _source_digest(source):
    # Bind scores to the actual iteration, independent of the tracker and other outputs.
    digest = hashlib.sha256()
    shards = sorted(source.glob("*.distcp"))
    if not shards:
        raise ValueError(
            f"AutoQuantize needs a torch_dist checkpoint with weight shards at {source}."
        )
    for path in [source / ".metadata", source / "run_config.yaml", *shards]:
        digest.update(json.dumps([path.name, path.stat().st_size]).encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _signature(source, loader, inputs, topology, score_steps):
    model = dist.broadcast_from("Megatron AutoQuantize source", lambda: _source_digest(source))
    # A new bit budget only re-solves the saved scores. The finalize algorithm also runs later.
    search_inputs = {
        **inputs,
        "constraints": {k: v for k, v in inputs["constraints"].items() if k != "effective_bits"},
    }
    # Block-size configurations mix integer axes and named keys.
    digest = hashlib.sha256(repr((1, model, search_inputs, topology, score_steps)).encode())

    def calibration_digest():
        for batch in loader:
            for name in ("input_ids", "attention_mask"):
                tensor = batch[name].detach().cpu().contiguous()
                digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
                digest.update(tensor.numpy().tobytes())
        return digest.hexdigest()

    return dist.all_reduce(
        "Megatron AutoQuantize calibration provenance", calibration_digest, _all_same
    )


def _all_same(values):
    if any(value != values[0] for value in values[1:]):
        raise ValueError(
            "AutoQuantize requires matching search groups and score progress across ranks."
        )
    return values[0]


def _saved_scores(checkpoint, signature):
    """Read this rank's score file and agree on the phase before any model mutation."""
    if checkpoint is None:
        return None
    root = Path(checkpoint)
    rank = dist.rank()
    path = root / f"rank{rank}.pth"
    manifest = root / f"rank{rank}.source.json"
    with dist.fail_together("Megatron AutoQuantize score provenance"):
        root.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            if path.exists():
                raise ValueError(
                    "AutoQuantize score file has no source provenance. Use a fresh score directory."
                )
            # Publish a whole record without replacing another invocation's provenance.
            with TemporaryDirectory(dir=root, prefix=".provenance-") as temporary:
                staged = Path(temporary) / manifest.name
                staged.write_text(json.dumps(signature))
                with suppress(FileExistsError):
                    os.link(staged, manifest)
        if json.loads(manifest.read_text()) != signature:
            raise ValueError(
                "AutoQuantize scores belong to another source, layout, recipe or calibration set."
            )
        state = (
            safe_load(path, map_location="cpu", mmap=True, weights_only=True)
            if path.exists()
            else None
        )
        if state is not None and (
            state.get("checkpoint_rank"),
            state.get("checkpoint_world_size"),
        ) != (rank, dist.size()):
            raise ValueError(
                "AutoQuantize score checkpoint does not match this rank and world size."
            )
    complete = dist.all_reduce(
        "Megatron AutoQuantize score phase",
        lambda: (
            bool(state),
            bool(state and state["candidate_stats"]),
            state.get("search_id") if state else None,
        ),
        _all_same,
    )
    return state if complete[1] else None


def _forward_step(model, batch):
    # Optional Megatron dependency; the search and provenance helpers are also exercised on CPU.
    from modelopt.torch.utils.plugins.megatron_generate import prepare_megatron_inputs

    tokens, positions, mask = prepare_megatron_inputs(model, batch["input_ids"])
    logits = model(tokens, positions, mask, runtime_gather_output=False)
    return logits[:, : batch["input_ids"].shape[1]][batch["attention_mask"].bool()]


def _forward_backward_step(model, batch):
    # Reuse prefill's sequence-parallel padding and causal mask policy.
    from modelopt.torch.utils.plugins.megatron_generate import prepare_megatron_inputs

    input_ids = batch["input_ids"]
    tokens, positions, mask = prepare_megatron_inputs(model, input_ids)
    labels = torch.zeros_like(tokens)
    labels[:, : input_ids.shape[1] - 1] = input_ids[:, 1:]
    valid = batch["attention_mask"].bool()
    loss_mask = torch.zeros_like(tokens, dtype=torch.bool)
    loss_mask[:, : input_ids.shape[1] - 1] = valid[:, 1:] & valid[:, :-1]
    losses = model(tokens, positions, mask, labels=labels, runtime_gather_output=False)
    loss = losses.float().masked_fill(~loss_mask, 0).sum() / loss_mask.sum().clamp_min(1)
    loss.backward()
    return loss.detach()


def run_auto_quantize(
    model, recipe, loader, *, source, checkpoint, topology, batch_size, bridge=None
):
    """Return whether the fresh native model is ready to save or needs another invocation."""
    aq = recipe.auto_quantize
    with dist.fail_together("Megatron AutoQuantize selectors"):
        if len(loader) < 1:
            raise ValueError("AutoQuantize requires at least one calibration batch.")
        pairs = _counterparts(model, bridge)
        inputs = _search_inputs(recipe, pairs)
        kv = (
            [
                e.model_dump()
                for e in translate_quant_cfg_to_megatron(aq.kv_cache.quant_cfg, pairs)
                if e.quantizer_name != "*"
            ]
            if aq.kv_cache is not None
            else []
        )
    # Megatron's search groups all local experts' corresponding projections into the same
    # format choice across EP. Reject rank-dependent selector results before starting collectives.
    dist.all_reduce("Megatron AutoQuantize search inputs", lambda: repr(inputs), _all_same)
    score_steps = min(len(loader), max(1, math.ceil(aq.score_size / batch_size)))
    state = None
    if checkpoint is not None:
        signature = _signature(Path(source), loader, inputs, topology, score_steps)
        state = _saved_scores(checkpoint, signature)

    def calibrate(module):
        # Layerwise algorithms stop the forward early through their own hooks.
        from modelopt.torch.utils.plugins.megatron_generate import megatron_prefill

        for batch in loader:
            megatron_prefill(module, batch["input_ids"], skip_return_logits=True)

    if aq.finalize_algorithm is not None and state is not None:
        with dist.fail_together("Megatron AutoQuantize frozen formats"):
            names = dict(model.named_modules())
            if any(
                name not in names
                for row in state["candidate_stats"].values()
                for name in row["module_names"]
            ):
                raise ValueError(
                    "Saved AutoQuantize scores refer to modules absent from the native model."
                )
            config = mtq.get_auto_quantize_config(
                state, inputs["constraints"], algorithm=aq.finalize_algorithm
            )
        dist.all_reduce(
            "Megatron AutoQuantize selected formats",
            lambda: repr(config["quant_cfg"]),
            _all_same,
        )
        mtq.quantize(model, config, calibrate)
    else:
        mtq.auto_quantize(
            model,
            **inputs,
            data_loader=loader,
            forward_step=_forward_step,
            forward_backward_step=_forward_backward_step
            if aq.auto_quantize_method == "gradient"
            else None,
            num_calib_steps=len(loader),
            num_score_steps=score_steps,
            checkpoint=str(Path(checkpoint).absolute()) + "/" if checkpoint is not None else None,
            verbose=True,
        )
        if aq.finalize_algorithm is not None:
            print_rank_0(
                "Saved AutoQuantize scores. Rerun from the same native source to finalize."
            )
            return False
    if kv:
        mtq.set_quantizer_by_cfg(model, kv)
        with mtq.set_quantizer_by_cfg_context(
            model, [{"quantizer_name": "*", "enable": False}, *kv]
        ):
            mtq.calibrate(model, algorithm=aq.kv_cache.algorithm, forward_loop=calibrate)
    return True
