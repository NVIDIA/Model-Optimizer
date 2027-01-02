# Adapted from https://github.com/IST-DASLab/GSQ/tree/03fc16484c369e3127225615d5e03e8d3a6043e3
# (src/quantization/gumbel_quantizer_int.py and src/trainer.py)

# Copyright (c) IST-DASLab
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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

"""GPTQ-initialized Gumbel-Softmax refinement of native IQ candidate bundles.

The method is GSQ, from Dadgarnia et al., "GSQ: Highly-Accurate Low-Precision Scalar Quantization
for LLMs via Gumbel-Softmax Sampling" (https://arxiv.org/abs/2604.18556), whose reference
implementation is https://github.com/IST-DASLab/GSQ. This module adapts it to llama.cpp's native IQ
formats: instead of integer shifts around each GPTQ code, GSQ picks among whole native grid bundles,
so every refined layer stays a packed IQ checkpoint.
"""

import hashlib
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from modelopt.torch.utils import print_rank_0

from ..config import LayerwiseConfig
from ..model_quant import quantize
from .common import pin_packed_weight
from .gptq import post_update_hook, raise_row_scales, row_gains
from .gsq_candidates import build_candidates
from .registry import IQ_FORMAT_REGISTRY

__all__ = ["IQGSQResult", "quantize_iq_gsq"]

# The reference implementation's defaults, except both learning rates (its 1e-4 and 5e-5). The
# prior has its size (std x strength) but favors GPTQ's bundle, and scales are relative to GPTQ's:
# https://github.com/IST-DASLab/GSQ/blob/03fc16484c369e3127225615d5e03e8d3a6043e3/src/config.py#L36-L57
_SETTINGS: dict[str, Any] = {
    "logit_lr": 1e-3,
    "relative_scale_lr": 1e-3,
    "temperature": (2.0, 0.05),
    "logit_multiplier": (100.0, 500.0),
    "logit_prior": 0.06,
    "logit_noise_std": 0.01,
    "logit_weight_decay": 1.0,
    "lion_betas": (0.9, 0.95),
    "lr_floor": 0.1,
    "checkpoint_interval": 25,
    "rows_per_chunk": 4096,
}


@dataclass
class IQGSQResult:
    """Native GPTQ and GSQ states that can be activated without requantization."""

    payloads: dict[str, dict[int, torch.Tensor]] = field(default_factory=dict)
    formats: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)

    @torch.no_grad()
    def activate(self, model: torch.nn.Module, num_steps: int) -> None:
        """Activate a budget, or the paired GPTQ payload and inference weights with ``num_steps=0``.

        This does not restore GPTQ's unrounded training weights, importance or search scales.
        Shared storage requires identical weight views and payloads. Every target is checked before
        any write, but the writes are not atomic: after a failure, activate a budget again.
        """
        targets = []
        shared = {}
        for name, states in self.payloads.items():
            module = model.get_submodule(name)
            quantizer = module.weight_quantizer
            format_name = self.formats[name]
            if quantizer.backend != "ggml" or quantizer.num_bits != format_name:
                raise ValueError(f"IQ GSQ format does not match module {name!r}.")
            if num_steps not in states:
                raise ValueError(f"No IQ GSQ checkpoint for {num_steps} updates at {name!r}.")
            payload = states[num_steps]
            fmt = IQ_FORMAT_REGISTRY[format_name]
            weight = module.weight
            if weight.ndim != 2 or weight.shape[-1] <= 0 or weight.shape[-1] % fmt.block_size:
                raise ValueError(
                    f"IQ GSQ requires complete {fmt.block_size}-weight blocks at {name!r}."
                )
            expected = (*weight.shape[:-1], weight.shape[-1] // fmt.block_size, fmt.block_bytes)
            if payload.dtype != torch.uint8 or tuple(payload.shape) != expected:
                raise ValueError(f"IQ GSQ payload shape does not match module {name!r}.")
            # Writes to an offloaded or sharded weight would not reach its backing storage.
            if weight.is_meta or isinstance(weight, DTensor):
                raise ValueError(
                    f"IQ GSQ activation requires resident, unsharded weights: {name!r}."
                )
            storage = (weight.device, weight.untyped_storage().data_ptr())
            if storage in shared:
                prior, prior_format, prior_payload = shared[storage]
                if (
                    weight.shape != prior.shape
                    or weight.stride() != prior.stride()
                    or weight.storage_offset() != prior.storage_offset()
                    or format_name != prior_format
                    or not torch.equal(payload.cpu(), prior_payload.cpu())
                ):
                    raise ValueError(
                        "IQ GSQ shared weights require identical views and checkpoints."
                    )
            shared[storage] = (weight, format_name, payload)
            targets.append((module, quantizer, fmt, payload))
        captured = {(name, "weight") for name in self.payloads}
        for owner, module in model.named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                if param.is_meta or isinstance(param, DTensor):
                    continue
                storage = (param.device, param.untyped_storage().data_ptr())
                if storage in shared and (owner, param_name) not in captured:
                    raise ValueError(
                        f"IQ GSQ cannot write weights shared with uncaptured {owner}.{param_name}."
                    )
        pins = []
        for module, quantizer, fmt, payload in targets:
            payload = payload.to(module.weight.device)
            decoded = fmt.dequantize(
                payload, torch.tensor(module.weight.shape), dtype=module.weight.dtype
            )
            module.weight.copy_(decoded)
            pins.append((module, quantizer, fmt, payload))
        # Shared parameters must receive all writes before either quantizer records its source.
        for module, quantizer, fmt, payload in pins:
            pin_packed_weight(quantizer, fmt.name, payload, source=module.weight)

    def save(self, path: str | Path) -> None:
        """Save native payloads and metrics atomically, with owner-only file permissions."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _save_checkpoint(
            {"payloads": self.payloads, "formats": self.formats, "metrics": self.metrics}, path
        )

    @classmethod
    def load(cls, path: str | Path) -> "IQGSQResult":
        """Load native states on the CPU, without optimizer or executable model objects.

        The states become weights on activation, so load only files from a trusted source.
        """
        return cls(**torch.load(path, map_location="cpu", weights_only=True))


def quantize_iq_gsq(
    model: torch.nn.Module,
    quant_cfg: dict,
    forward_loop,
    *,
    num_steps: tuple[int, ...] = (200,),
    num_alternatives: int = 4,
    seed: int = 42,
    checkpoint_dir: str | Path | None = None,
    candidate_weights: Literal["original", "gptq"] = "original",
) -> IQGSQResult:
    """Run paired IQ GPTQ and GSQ, leaving the model at its exact GPTQ baseline.

    Every GSQ budget fits the same original weights under the undamped covariance, from fixed
    candidates: GPTQ's bundle and alternatives encoded as ``candidate_weights`` selects.
    Like GPTQ's, each refined row then gets a gain of one under GPTQ's damped Hessian, undoing the
    shrink of the least-squares fit. Calibration propagates the GPTQ prefix; activate a GSQ budget
    only after calibration ends.

    Args:
        model: The model to quantize in place; it ends at the paired GPTQ baseline.
        quant_cfg: An IQ GGML config whose algorithm is GPTQ, optionally followed by imatrix.
        forward_loop: The calibration loop, as for :func:`mtq.quantize`.
        num_steps: The update budgets to refine for. Each is an independent run from the GPTQ
            payload, and :meth:`IQGSQResult.activate` selects one by its count.
        num_alternatives: The alternative bundles GSQ may pick at each sub-block besides GPTQ's,
            up to the format's local-scale choices (8 for IQ1_M, 16 for the others). The
            candidate coefficients and their autograd product each take about
            ``4 * rows * columns * (num_alternatives + 1)`` bytes per 4,096-row chunk.
        seed: The random seed of the refinement.
        checkpoint_dir: A directory of per-layer results. A layer whose saved inputs match is
            reused instead of refined again, and changed inputs are refused. Only use a
            directory that untrusted users cannot write.
        candidate_weights: What the alternatives encode. ``"original"`` encodes the original
            weights at the payload's scales. ``"gptq"`` encodes GPTQ's error-compensated weights at
            the scales GPTQ chose its codes at, giving the codes GPTQ nearly chose.

    A refusal or error during calibration leaves the model partially quantized, as with
    :func:`mtq.quantize`.
    """
    budgets = tuple(sorted(set(num_steps)))
    if not budgets or any(not isinstance(n, int) or isinstance(n, bool) or n < 2 for n in budgets):
        raise ValueError("IQ GSQ requires positive update budgets of at least two steps.")
    if isinstance(num_alternatives, bool) or not isinstance(num_alternatives, int):
        raise TypeError("IQ GSQ num_alternatives must be an integer.")
    if candidate_weights not in ("original", "gptq"):
        raise ValueError("IQ GSQ candidate_weights must be 'original' or 'gptq'.")
    algorithms = quant_cfg.get("algorithm")
    algorithms = algorithms if isinstance(algorithms, list) else [algorithms]
    methods = [a.get("method") if isinstance(a, dict) else a for a in algorithms]
    if methods not in (["gptq"], ["gptq", "imatrix"]):
        raise ValueError(
            "IQ GSQ supports only GPTQ initialization, optionally followed by imatrix."
        )
    for algorithm in algorithms:
        # A dict, or a LayerwiseConfig a dict algorithm keeps as given.
        layerwise = LayerwiseConfig.model_validate(
            (algorithm.get("layerwise") if isinstance(algorithm, dict) else None) or {}
        )
        # A resume skips capturing the restored layers.
        if layerwise.checkpoint_dir is not None:
            raise ValueError(
                "IQ GSQ does not support layerwise.checkpoint_dir; use its checkpoint_dir argument."
            )
        # The export packs each calibrated layer's weights, which activation then cannot rewrite.
        if layerwise.enable and layerwise.export_dir is not None:
            raise ValueError(
                "IQ GSQ does not support layerwise.export_dir; export after activation."
            )
    for rule in quant_cfg.get("quant_cfg", []):
        cfg = rule.get("cfg", rule)
        if rule.get("enable", True) and "num_bits" in cfg:
            if cfg["num_bits"] not in IQ_FORMAT_REGISTRY or cfg.get("backend") != "ggml":
                raise ValueError("IQ GSQ supports only the native GGML IQ weight formats.")
            choices = IQ_FORMAT_REGISTRY[cfg["num_bits"]].num_choices
            if not 1 <= num_alternatives <= choices:
                raise ValueError(f"{cfg['num_bits']} takes 1 to {choices} IQ GSQ alternatives.")
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        raise ValueError("IQ GSQ currently supports a single process.")
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if (
            hasattr(module, "num_experts")
            or hasattr(module, "num_gemms")
            or (
                isinstance(weight, torch.Tensor)
                and weight.ndim > 2
                and not isinstance(module, torch.nn.modules.conv._ConvNd)
            )
        ):
            raise ValueError(
                f"IQ GSQ supports only dense 2-D weights; fused or grouped experts at {name!r} "
                "are unsupported."
            )
    names = {id(module): name for name, module in model.named_modules()}
    result = IQGSQResult()
    directory = None if checkpoint_dir is None else Path(checkpoint_dir)

    def capture(helper, teacher, covariance, payload, perc_damp, compensated, search_scales):
        if helper._weight_quantizer is not None or teacher.ndim != 2:
            raise ValueError("IQ GSQ does not support per-expert GPTQ helpers.")
        name = names[id(helper.module)]
        format_name = helper.weight_quantizer.num_bits
        if format_name not in IQ_FORMAT_REGISTRY:
            raise ValueError(f"IQ GSQ cannot refine {format_name!r} at {name!r}.")
        block_size = IQ_FORMAT_REGISTRY[format_name].block_size
        if teacher.shape[-1] % block_size:
            raise ValueError(f"IQ GSQ requires complete {block_size}-weight blocks at {name!r}.")
        source, source_scales = compensated, search_scales
        if candidate_weights == "original":
            source, source_scales = teacher, None
        elif compensated is None or search_scales is None:
            raise ValueError(f"IQ GSQ needs GPTQ's compensated weights and scales at {name!r}.")
        path = (
            None
            if directory is None
            else directory / f"{hashlib.sha256(name.encode()).hexdigest()}.pt"
        )
        signature = None
        if path is not None:
            signature = (
                budgets,
                num_alternatives,
                seed,
                _SETTINGS,
                perc_damp,
                candidate_weights,
                # Refuses layers saved when a checkpoint replaced a whole chunk of rows at once.
                "per-row checkpoints",
                _fingerprint(teacher),
                _fingerprint(covariance),
                # The original weights are the teacher, already fingerprinted.
                None if source_scales is None else _fingerprint(source),
                None if source_scales is None else _fingerprint(source_scales),
            )
        if path is not None and path.exists():
            cached = torch.load(path, map_location="cpu", weights_only=True)
            if cached["signature"] != signature or not torch.equal(
                cached["states"][0], payload.cpu()
            ):
                raise ValueError(f"IQ GSQ resume inputs changed at {name!r}.")
            states, metrics = cached["states"], cached["metrics"]
        else:
            print_rank_0(f"[{name}] IQ GSQ budgets {budgets}")
            started = time.monotonic()
            states, metrics = _refine_linear(
                teacher,
                covariance,
                helper.h_inv,
                payload,
                source,
                source_scales,
                format_name,
                budgets,
                num_alternatives,
                seed,
            )
            metrics["candidate_weights"] = candidate_weights
            metrics["seconds"] = time.monotonic() - started
            if path is not None:
                _save_checkpoint(
                    {"signature": signature, "states": states, "metrics": metrics}, path
                )
        result.payloads[name] = states
        result.formats[name] = format_name
        result.metrics[name] = metrics

    # Entered first, so a nested call is refused before anything changes.
    with post_update_hook(capture):
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
        quantize(model, quant_cfg, forward_loop=forward_loop)
    if not result.payloads:
        raise ValueError("IQ GSQ calibration did not reach an eligible IQ linear layer.")
    return result


def _save_checkpoint(state, path):
    # Exclusive creation prevents collisions and symlink following in shared directories.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            torch.save(state, temporary)
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def _fingerprint(tensor: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for chunk in tensor.detach().split(64):
        digest.update(chunk.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def _error(weight: torch.Tensor, teacher: torch.Tensor, covariance: torch.Tensor) -> torch.Tensor:
    delta = weight.float() - teacher.float()
    return (delta.mm(covariance) * delta).sum() / delta.shape[0]


def _row_errors(weight: torch.Tensor, teacher: torch.Tensor, covariance: torch.Tensor):
    delta = weight.float() - teacher.float()
    return (delta.mm(covariance) * delta).sum(dim=1)


def _refine_linear(
    teacher,
    hessian,
    h_inv,
    payload,
    source,
    source_scales,
    format_name,
    budgets,
    num_alternatives,
    seed,
):
    states: dict[int, list[torch.Tensor]] = {0: [payload.detach().cpu().clone()]}
    states.update({n: [] for n in budgets})
    errors: dict[int, float] = dict.fromkeys((0, *budgets), 0.0)
    changed = dict.fromkeys(budgets, 0)
    devices = [teacher.device.index] if teacher.is_cuda else []
    with torch.inference_mode(False), torch.enable_grad(), torch.random.fork_rng(devices=devices):
        covariance = hessian.detach().to(teacher.device, copy=True).div_(2)
        if not torch.isfinite(covariance).all():
            raise ValueError("IQ GSQ requires finite calibration covariance.")
        importance = covariance.diagonal().clamp_min(0).sqrt()
        # Output rows have independent objectives, so their best native states can be combined.
        rows = _SETTINGS["rows_per_chunk"]
        if source_scales is not None:
            source_scales = source_scales.reshape(teacher.shape[0], -1)
        for start in range(0, teacher.shape[0], rows):
            reference = teacher[start : start + rows].detach().clone()
            native = payload[start : start + rows].detach().clone()
            candidates = build_candidates(
                format_name,
                source[start : start + rows].detach(),
                native,
                importance=importance,
                max_candidates=num_alternatives + 1,
                scales=None if source_scales is None else source_scales[start : start + rows],
            )
            for n in budgets:
                torch.random.default_generator.manual_seed(seed + start)
                if teacher.is_cuda:
                    torch.cuda.default_generators[teacher.device.index].manual_seed(seed + start)
                packed, before, after, changed_bundles = _optimize(
                    reference, covariance, h_inv, candidates, native, format_name, n
                )
                states[n].append(packed.detach().cpu())
                errors[n] += after * reference.shape[0] / teacher.shape[0]
                changed[n] += changed_bundles
            errors[0] += before * reference.shape[0] / teacher.shape[0]
    joined = {n: torch.cat(chunks, dim=0) for n, chunks in states.items()}
    return joined, {
        "reconstruction_error": errors,
        "selected_noninitial_bundles": changed,
        "budgets": list(budgets),
        "num_alternatives": num_alternatives,
        "seed": seed,
        "optimizer": _SETTINGS.copy(),
    }


@torch.no_grad()
def _unit_gain(packed, teacher, covariance, h_inv, format_name):
    """Raise each row's scales to GPTQ's gain of one, and return the payload and its row errors."""
    fmt = IQ_FORMAT_REGISTRY[format_name]
    shape = torch.tensor(teacher.shape)
    decoded = fmt.dequantize(packed, shape, dtype=torch.float32)
    packed, _ = raise_row_scales(fmt, packed, row_gains(h_inv, teacher, decoded))
    decoded = fmt.dequantize(packed, shape, dtype=teacher.dtype)
    return packed, _row_errors(decoded, teacher, covariance)


def _optimize(teacher, covariance, h_inv, candidates, native, format_name, num_steps):
    fmt = IQ_FORMAT_REGISTRY[format_name]
    coefficients = candidates.coefficients.detach()
    valid = candidates.valid_mask
    base_scale = candidates.base_scale.detach().float().clone()
    shape = torch.tensor(teacher.shape)

    best_payload = native.clone()
    with torch.no_grad():
        native_weight = fmt.dequantize(native, shape, dtype=teacher.dtype)
        best_errors = _row_errors(native_weight, teacher, covariance)
    initial_errors = best_errors.clone()
    # Bundles each row's best payload moved off GPTQ's.
    best_changed = torch.zeros_like(best_errors, dtype=torch.long)
    logits = (
        torch.randn(coefficients.shape[:-1], device=teacher.device) * _SETTINGS["logit_noise_std"]
    )
    logits[..., 0] += _SETTINGS["logit_prior"]
    logits.requires_grad_()
    relative_scale = torch.zeros_like(base_scale, requires_grad=True)
    moments = [torch.zeros_like(p) for p in (logits, relative_scale)]
    for step in range(num_steps):
        progress = step / (num_steps - 1)
        first, last = _SETTINGS["temperature"]
        temperature = first + (last - first) * progress
        first, last = _SETTINGS["logit_multiplier"]
        multiplier = first + (last - first) * progress
        probabilities = F.gumbel_softmax(
            (logits * multiplier).masked_fill(~valid, -torch.inf), tau=temperature, dim=-1
        )
        scale = base_scale * relative_scale.clamp(-3, 3).exp()
        weight = (probabilities.unsqueeze(-1) * coefficients).sum(dim=-2)
        weight = (weight * scale[..., None, None]).reshape_as(teacher)
        loss = _error(weight, teacher, covariance)
        loss.backward()
        floor = _SETTINGS["lr_floor"]
        decay = floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
        with torch.no_grad():
            for parameter, moment, lr, wd in (
                (logits, moments[0], _SETTINGS["logit_lr"], _SETTINGS["logit_weight_decay"]),
                (relative_scale, moments[1], _SETTINGS["relative_scale_lr"], 0.0),
            ):
                gradient = parameter.grad
                beta1, beta2 = _SETTINGS["lion_betas"]
                update = moment.mul(beta1).add(gradient, alpha=1 - beta1).sign_()
                parameter.mul_(1 - lr * decay * wd).add_(update, alpha=-lr * decay)
                moment.mul_(beta2).add_(gradient, alpha=1 - beta2)
                parameter.grad = None
            if (step + 1) % _SETTINGS["checkpoint_interval"] == 0 or step + 1 == num_steps:
                if not torch.isfinite(loss):
                    raise FloatingPointError("IQ GSQ optimization produced a nonfinite loss.")
                hard_scale = (base_scale * relative_scale.clamp(-3, 3).exp()).half().float()
                choice = logits.masked_fill(~valid, -torch.inf).argmax(dim=-1)
                packed = candidates.pack(choice, hard_scale)
                # The gain can raise the fit's error, so checkpoints compete with the native
                # payload, which GPTQ already gained, as they will be stored. Rows have independent
                # errors and gains, so each keeps its own best checkpoint.
                packed, errors = _unit_gain(packed, teacher, covariance, h_inv, format_name)
                better = torch.isfinite(errors) & (errors < best_errors)
                best_payload[better] = packed[better]
                best_errors = torch.where(better, errors, best_errors)
                changed = choice.reshape(len(choice), -1).count_nonzero(dim=1)
                best_changed = torch.where(better, changed, best_changed)
    return (
        best_payload,
        float(initial_errors.mean()),
        float(best_errors.mean()),
        int(best_changed.sum()),
    )
