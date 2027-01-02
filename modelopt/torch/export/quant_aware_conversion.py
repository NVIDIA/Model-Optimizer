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

"""Quantization-aware reverse weight conversion for unified HF export.

Background
----------
``transformers`` may apply a ``conversion_mapping`` when loading a model, so the
in-memory parameter names differ from the original model-hub checkpoint (e.g. fused
``mlp.gate_up_proj``, renamed MoE leaves, reordered ``model``/``language_model``
prefix). On save, ``transformers`` reverses this via ``revert_weight_conversion`` so
the on-disk names match the hub checkpoint again.

ModelOpt's unified export disables that reverse (it raises ``RuntimeError`` on 0-d
scalar scale tensors such as ``weight_scale_2``/``input_scale``), so a quantized
export emits the *in-memory* (post-conversion) names — violating the unified
checkpoint contract that names stay aligned with the original hub checkpoint.

This module performs the reverse in a quantization-aware way: it carries each
weight's companion scale tensors (``weight_scale``, ``weight_scale_2``,
``input_scale``, ``weight_scale_inv``, ``bias``) through the rename and un-fuse
operations.

Scope
-----
Three reverse primitives cover the conversion_mapping cases:

* **Rename** — a key-level string substitution. Because a quantized linear stores
  every tensor under ``<module>.<leaf>``, renaming the module substring rewrites the
  weight and all its scale siblings together with no tensor manipulation.
* **Split** — un-fuse an output-dim concatenation (e.g. dense ``gate_up_proj`` ->
  ``gate_proj`` + ``up_proj``). ``weight``/``weight_scale``/``weight_scale_inv``/
  ``bias`` are chunked along the fused (output) dim; 0-d scalar ``weight_scale_2``/
  ``input_scale`` are duplicated to each part (they are per-tensor and shared).
* **Merge** — re-fuse tensors split by a conversion mapping (e.g. RADIO
  ``attention.{q,k,v}_proj`` -> ``attn.qkv``). Complete tensor groups are concatenated
  in source-pattern order and the conversion's sub-model scope is preserved. Only
  unquantized merges are supported; any companion quantization scale triggers the
  safe fallback because concatenating scales alone cannot preserve quantization semantics.

MoE experts need only **Rename**: ModelOpt's export already expands the fused,
stacked in-memory experts (``experts.gate_up_proj`` of shape ``[E, 2F, H]``) into
per-expert 2-D linears (``experts.<i>.gate_proj`` / ``up_proj`` / ``down_proj``)
before save, so the reverse just maps those per-expert leaf names back to the hub
leaves (e.g. ``gate_proj`` -> ``w1``, ``up_proj`` -> ``w3``, ``down_proj`` -> ``w2``).

Reverse rules are derived from the model's conversion mapping via transformers'
``reverse_transform()``. Any op shape not covered raises
:class:`QuantConversionUnsupportedError` so the caller falls back to the legacy
(in-memory-name) behavior rather than emit a silently-wrong checkpoint.
"""

import contextlib
import functools
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import try_to_load_from_cache
from huggingface_hub.errors import HFValidationError

from modelopt.torch.utils.plugins.hf_checkpoint_utils import indexed_weight_map

logger = logging.getLogger(__name__)

__all__ = [
    "QuantConversionUnsupportedError",
    "RenameRule",
    "SplitRule",
    "apply_reverse_rules",
    "build_reverse_name_mapper",
    "revert_quant_config_names",
    "revert_weight_conversion_quant_aware",
]

# Tensor leaves that belong to a single quantized linear module. A rename of the
# parent module path applies uniformly to all of these.
_QUANT_STATE_SUFFIXES = (
    ".weight_scale",
    ".weight_scale_2",
    ".weight_scale_inv",
    ".input_scale",
)
_LEAF_SUFFIXES = (".weight", *_QUANT_STATE_SUFFIXES, ".bias")

# Checkpoint tensors a load-time rewrite folds into a weight -- compressed-tensors' stored
# parameters, FP8's activation scale -- and so lists as sources next to it. They name the same
# module as that weight; here they only matter for reading the module's leaf off a pattern.
_LOAD_SIBLING_SUFFIXES = (
    ".weight_packed",
    ".weight_global_scale",
    ".weight_shape",
    ".weight_zero_point",
    ".weight_g_idx",
    ".activation_scale",
)

# Leaves that are per-tensor scalars (0-d) and must be *duplicated*, not split, when
# a fused module is un-fused.
_SCALAR_LEAF_SUFFIXES = (".weight_scale_2", ".input_scale")


class QuantConversionUnsupportedError(Exception):
    """Raised when a conversion op cannot be reversed quant-aware (caller falls back)."""


@dataclass(frozen=True)
class RenameRule:
    """Reverse of a ``WeightRenaming``: ``re.sub(pattern, repl, key)`` on every key.

    ``scope_prefixes`` mirrors transformers' ``WeightTransform._scoped_match``: a rule
    collected from a *sub-model* carries the sub-module path it was scoped to, and its
    patterns are written relative to that sub-model's own root. Such a rule must only be
    applied to keys under one of these prefixes, with the prefix stripped before the
    match and re-attached after. Empty tuple means the rule is unscoped (whole-model).
    """

    pattern: str
    repl: str
    scope_prefixes: tuple[str, ...] = ()


@dataclass(frozen=True)
class SplitRule:
    """Reverse of an output-dim ``Concatenate``: un-fuse one module into ``parts``.

    Args:
        fused_suffix: module suffix of the fused tensor, e.g. ``".gate_up_proj"``.
        part_suffixes: ordered replacements, e.g. ``(".gate_proj", ".up_proj")``.
        dim: the fused (output) dim along which ``weight``/``weight_scale``/``bias``
            are chunked. NVFP4 ``weight`` is ``[out, in//2]`` and ``weight_scale`` is
            ``[out, in//block]`` so the output dim is ``0`` for both.
    """

    fused_suffix: str
    part_suffixes: tuple[str, ...]
    dim: int = 0


@dataclass(frozen=True)
class _MergeRule:
    """Internal reverse of ``Chunk``, retaining the live HF converter for scoped matching."""

    converter: Any
    dim: int


def _split_leaf_tensor(leaf: str, tensor: torch.Tensor, n: int, idx: int, dim: int):
    """Return the ``idx``-th of ``n`` parts of ``tensor`` for tensor leaf ``leaf``."""
    if leaf in _SCALAR_LEAF_SUFFIXES or tensor.dim() == 0:
        # Per-tensor scalar shared across the fused parts -> duplicate.
        return tensor.clone()
    size = tensor.size(dim)
    if size % n != 0:
        raise QuantConversionUnsupportedError(
            f"cannot split leaf '{leaf}' of size {size} along dim {dim} into {n} parts"
        )
    return tensor.chunk(n, dim=dim)[idx].clone()


def _apply_split_rule(state_dict: dict[str, torch.Tensor], rule: SplitRule) -> None:
    """Un-fuse all modules matching ``rule.fused_suffix`` in place."""
    n = len(rule.part_suffixes)
    # Collect (module_path, leaf, key) for every tensor under a fused module.
    fused_keys: list[tuple[str, str, str]] = []
    for key in state_dict:
        for leaf in _LEAF_SUFFIXES:
            if key.endswith(rule.fused_suffix + leaf):
                module = key[: -len(leaf)][: -len(rule.fused_suffix)]
                fused_keys.append((module, leaf, key))
                break

    for module, leaf, key in fused_keys:
        tensor = state_dict.pop(key)
        # A 3-D expert tensor here means stacked experts (MergeModulelist) — out of scope. Other
        # weights split along their output dim whatever their rank, as a short convolution's
        # [channels, 1, kernel] or a GGML payload's [rows, blocks, bytes] do.
        if leaf == ".weight" and tensor.dim() >= 3 and _is_stacked_expert_key(key):
            raise QuantConversionUnsupportedError(
                f"stacked 3-D expert tensor '{key}' (ndim={tensor.dim()}) is not supported; "
                "un-stacking experts + their scales is a follow-up"
            )
        for idx, part in enumerate(rule.part_suffixes):
            target_key = module + part + leaf
            if target_key in state_dict:
                raise QuantConversionUnsupportedError(f"split collision on '{target_key}'")
            state_dict[target_key] = _split_leaf_tensor(leaf, tensor, n, idx, rule.dim)


def _apply_merge_rule(
    state_dict: dict[str, torch.Tensor], rule: _MergeRule, unmatched: list[str] | None = None
) -> None:
    """Merge all complete tensor groups matched by a reversed ``WeightConverter``.

    A rule matching no key is refused, unless ``unmatched`` is given: it then gets the refusal's
    message instead (see :func:`revert_weight_conversion_quant_aware`).
    """
    converter = rule.converter
    source_patterns = tuple(_as_list(converter.source_patterns))
    groups: dict[str, dict[str, str]] = {}

    for key in state_dict:
        # ``rename_source_key`` owns scope handling: it strips the converter's prefix for
        # matching and re-attaches it to the result.
        target_key, source_pattern = converter.rename_source_key(key)
        if source_pattern is None:
            continue
        # A weight-specific pattern need not match the module's companion scale keys.
        if key.endswith(".weight"):
            module = key.removesuffix(".weight")
            if any(module + leaf in state_dict for leaf in _QUANT_STATE_SUFFIXES):
                raise QuantConversionUnsupportedError(
                    f"cannot merge quantization state for '{module}'; "
                    "only unquantized tensor groups are supported"
                )
        sources = groups.setdefault(target_key, {})
        if source_pattern in sources:
            raise QuantConversionUnsupportedError(
                f"multiple tensors for merge source '{source_pattern}' into '{target_key}'"
            )
        sources[source_pattern] = key

    if not groups:
        message = (
            f"merge rule for {source_patterns} matched no state-dict key "
            f"(scope_prefix={getattr(converter, 'scope_prefix', None)!r}, "
            f"base_model_prefix={getattr(converter, 'base_model_prefix', None)!r})"
        )
        if unmatched is None:
            raise QuantConversionUnsupportedError(message)
        unmatched.append(message)
        return

    for target_key, sources in groups.items():
        missing = [pattern for pattern in source_patterns if pattern not in sources]
        if missing:
            raise QuantConversionUnsupportedError(
                f"incomplete merge into '{target_key}'; missing source patterns {missing}"
            )
        source_keys = [sources[pattern] for pattern in source_patterns]
        tensors = [state_dict[key] for key in source_keys]
        if target_key.endswith(_QUANT_STATE_SUFFIXES):
            raise QuantConversionUnsupportedError(
                f"cannot merge quantization state into '{target_key}'; "
                "only unquantized tensor groups are supported"
            )
        if any(tensor.dim() == 0 for tensor in tensors):
            raise QuantConversionUnsupportedError(
                f"cannot merge scalar tensors into '{target_key}'"
            )
        dtypes = {tensor.dtype for tensor in tensors}
        if len(dtypes) > 1:
            raise QuantConversionUnsupportedError(
                f"cannot merge mixed dtypes {sorted(str(dtype) for dtype in dtypes)} "
                f"into '{target_key}'"
            )
        if target_key in state_dict and target_key not in source_keys:
            raise QuantConversionUnsupportedError(f"merge collision on '{target_key}'")
        try:
            merged = torch.cat(tensors, dim=rule.dim)
        except (IndexError, RuntimeError) as exc:
            shapes = [tuple(tensor.shape) for tensor in tensors]
            raise QuantConversionUnsupportedError(
                f"cannot merge tensors with shapes {shapes} into '{target_key}'"
            ) from exc
        for source_key in source_keys:
            state_dict.pop(source_key)
        state_dict[target_key] = merged


def _idempotent_pattern(pattern: str, repl: str) -> str:
    """Stop a rename rule from re-matching its own replacement.

    Tensors copied from the source checkpoint skip the forward conversion and reach the reverse
    pass already in hub naming, so a rule like ``input_conditioner`` ->
    ``radio_model.input_conditioner`` would add its prefix twice. When the replacement is
    ``<prefix> + <pattern>``, skip keys that already carry the prefix.
    """
    if len(repl) > len(pattern) and repl.endswith(pattern):
        return f"(?<!{re.escape(repl[: -len(pattern)])}){pattern}"
    return pattern


def _compile_rename_rules(rename_rules: list[RenameRule]):
    """Pre-compile rename rules into ``(compiled_pattern, repl, scope_prefixes)`` triples."""
    return [
        (re.compile(_idempotent_pattern(r.pattern, r.repl)), r.repl, r.scope_prefixes)
        for r in rename_rules
    ]


def _sub_scoped(pattern: re.Pattern, repl: str, key: str, scope_prefixes: tuple[str, ...]) -> str:
    """Apply one rename rule to ``key``, honoring the rule's sub-model scope.

    Mirrors transformers' ``WeightTransform._scoped_match``: for a scoped rule, the first
    matching prefix is stripped, the pattern is applied to the remaining suffix, and the
    prefix is re-attached. A scoped rule that matches no prefix never applies -- this is
    what keeps a sub-model's rule (e.g. the vision tower's "add ``vision_model.``" prefix
    change) from rewriting sibling namespaces of the parent multimodal model.
    """
    if not scope_prefixes:
        return pattern.sub(repl, key)
    for prefix in scope_prefixes:
        if key.startswith(prefix):
            return prefix + pattern.sub(repl, key[len(prefix) :])
    return key


def _apply_rename_rules(key: str, compiled) -> str:
    """Apply renames in order, keeping quantization scales with their weight."""
    for pattern, repl, scope_prefixes in compiled:
        renamed = _sub_scoped(pattern, repl, key, scope_prefixes)
        for suffix in _QUANT_STATE_SUFFIXES:
            if not key.endswith(suffix):
                continue
            # Weight-specific patterns (e.g. ``^head\.weight$``) need not match
            # scale keys. Derive their module path from the same weight rename.
            weight_key = key.removesuffix(suffix) + ".weight"
            renamed_weight = _sub_scoped(pattern, repl, weight_key, scope_prefixes)
            if renamed_weight != weight_key:
                if not renamed_weight.endswith(".weight"):
                    raise QuantConversionUnsupportedError(
                        f"cannot align scale '{key}' with renamed weight '{renamed_weight}'"
                    )
                aligned = renamed_weight.removesuffix(".weight") + suffix
                if renamed not in (key, aligned):
                    raise QuantConversionUnsupportedError(
                        f"conflicting scale rename for '{key}': '{renamed}' vs '{aligned}'"
                    )
                renamed = aligned
            break
        key = renamed
    return key


def apply_reverse_rules(
    state_dict: dict[str, torch.Tensor],
    split_rules: list[SplitRule],
    rename_rules: list[RenameRule],
    merge_rules: list[_MergeRule] | None = None,
    source_keys: set[str] | None = None,
    *,
    unmatched_merges: list[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Apply quant-aware reverse conversion: tensor transforms first, then renames.

    Splits and merges run on the in-memory (post-conversion) names; renames then map
    the resulting keys back to the original hub names. Renames are applied in order.
    ``merge_rules`` is an internal hook for model-derived rules: unlike the public
    rename/split descriptors, each rule retains a live transformers converter for
    scoped matching. Call :func:`revert_weight_conversion_quant_aware` to derive them.

    ``source_keys`` are the tensor names of the checkpoint the model was loaded from.
    They let a rename that would otherwise invent a name resolve to the spelling the
    checkpoint actually carries; omitting them applies the rules unchanged.

    ``unmatched_merges``, when given, collects the refusal message of each merge rule that
    matched no key instead of raising; see :func:`revert_weight_conversion_quant_aware`.
    """
    out = dict(state_dict)
    for rule in split_rules:
        _apply_split_rule(out, rule)
    for merge_rule in merge_rules or []:
        _apply_merge_rule(out, merge_rule, unmatched_merges)

    rename = _SourceAwareRenamer(rename_rules, source_keys)
    renamed: dict[str, torch.Tensor] = {}
    for key, value in out.items():
        new_key = rename(key)
        if new_key in renamed:
            raise QuantConversionUnsupportedError(f"rename collision on '{new_key}'")
        renamed[new_key] = value
    return renamed


def revert_weight_conversion_quant_aware(
    model, state_dict: dict[str, torch.Tensor], *, unmatched_merges: list[str] | None = None
):
    """Reverse a transformers conversion_mapping on a quantized state dict.

    Builds reverse rules from the model's conversion mapping and applies them
    carrying companion scale tensors. Raises :class:`QuantConversionUnsupportedError`
    when the mapping uses an op that cannot be reversed quant-aware yet, so the
    caller can fall back to the legacy behavior.

    ``unmatched_merges`` is for a ``state_dict`` that holds one rank's share of the model,
    with each merge group whole on one rank: a merge rule matching none of its keys appends
    the refusal's message there instead of raising, since other ranks may hold the rule's
    groups. The caller refuses a rule that no rank matched.
    """
    split_rules, merge_rules, rename_rules, expert_fused_leaves, source_keys = _build_reverse_rules(
        model
    )
    if not split_rules and not merge_rules and not rename_rules:
        return state_dict
    _assert_experts_pre_expanded(state_dict, expert_fused_leaves)
    return apply_reverse_rules(
        state_dict,
        split_rules,
        rename_rules,
        merge_rules,
        source_keys,
        unmatched_merges=unmatched_merges,
    )


def build_reverse_name_mapper(model, *, tensor_keys: bool = False):
    """Build a ``str -> str`` mapper for reverse renames and unquantized merges.

    The exported weight tensors are reverted to the original hub names by
    :func:`revert_weight_conversion_quant_aware`, but the quantization config's module
    references (``exclude_modules`` and, for mixed precision, ``quantized_layers`` keys)
    are built from the in-memory module names and would otherwise stay in the
    post-conversion namespace -- so a deployment loader matching those patterns against
    the (reverted) hub-named modules finds no match, silently loads an excluded BF16
    layer as quantized, and fails. Applying the same rename rules to those name strings
    keeps them aligned with the weights. Merge-source names also map to the fused module
    so exact BF16 exclusions stay aligned. Quantized merges are rejected by the weight
    conversion; splits have no single target name and are not mapped here.

    Set ``tensor_keys=True`` for complete state-dict keys instead of module references.
    Per-tensor exporters must separately reject split and merge rules.

    Returns ``None`` when no renaming applies. Raises
    :class:`QuantConversionUnsupportedError` when the mapping can't be reversed, so the
    caller can keep the in-memory names for BOTH weights and config (mutually consistent).
    """
    _, merge_rules, rename_rules, _, source_keys = _build_reverse_rules(model)
    if not merge_rules and not rename_rules:
        return None
    rename = _SourceAwareRenamer(rename_rules, source_keys)

    def _apply(text: str) -> str:
        for rule in merge_rules:
            text, _ = rule.converter.rename_source_key(text)
        return rename(text)

    def _map(name: str) -> str:
        if tensor_keys:
            return _apply(name)
        base, suffix = name, ""
        if name.endswith(".*"):
            base, suffix = name[:-2], ".*"
        elif name.endswith("*"):
            base, suffix = name[:-1], "*"
        # Probe a real weight key so tensor-specific patterns match; the added leaf also
        # prevents container renames ending in ``.`` from consuming the trailing wildcard.
        mapped = _apply(base + ".weight")
        mapped = mapped.removesuffix(".weight")
        return mapped + suffix

    return _map


def revert_quant_config_names(
    quantization: dict, mapper, *, module_names: Iterable[str] = ()
) -> None:
    """Revert layer-reference keys to hub names, in place.

    ``mapper`` is the callable from :func:`build_reverse_name_mapper` (a no-op when
    ``None``). Applies to the ModelOpt ``{"quantization": {...}}`` sub-dict before it is
    written / format-converted, so both ``hf_quant_config.json`` and the embedded
    ``config.json`` ``quantization_config`` inherit the reverted names.

    ``module_names`` supplies concrete pre-conversion names to expand exclusions whose
    wildcard coverage changes during conversion (e.g. ``attention*`` -> ``attn.qkv``).
    """
    if mapper is None or not isinstance(quantization, dict):
        return
    exclude = quantization.get("exclude_modules")
    if exclude:
        module_mapping = {name: mapper(name) for name in module_names}
        mapped_exclude = []
        for pattern in exclude:
            mapped_pattern = mapper(pattern)
            matches = [
                mapped for name, mapped in module_mapping.items() if fnmatchcase(name, pattern)
            ]
            if matches and any(
                fnmatchcase(name, pattern) != fnmatchcase(mapped, mapped_pattern)
                for name, mapped in module_mapping.items()
            ):
                mapped_exclude.extend(dict.fromkeys(matches))
            else:
                mapped_exclude.append(mapped_pattern)
        quantization["exclude_modules"] = mapped_exclude
    quantized_layers = quantization.get("quantized_layers")
    if isinstance(quantized_layers, dict) and quantized_layers:
        quantization["quantized_layers"] = {mapper(k): v for k, v in quantized_layers.items()}
    kv_cache_quantized_layers = quantization.get("kv_cache_quantized_layers")
    if isinstance(kv_cache_quantized_layers, dict) and kv_cache_quantized_layers:
        quantization["kv_cache_quantized_layers"] = {
            mapper(k): v for k, v in kv_cache_quantized_layers.items()
        }


def _is_stacked_expert_key(key: str) -> bool:
    """Whether ``key`` holds the experts stacked: an expert key with no per-expert index.

    An expanded expert's tensors may be 3-D too, as a GGML payload's ``[rows, blocks, bytes]`` is.
    Like the expert leaf renames, this relies on transformers naming fused expert modules
    ``experts``. Split rules come only from dense ``Chunk`` converters, which never target experts.
    """
    return ".experts." in key and re.search(r"\.experts\.\d+\.", key) is None


def _assert_experts_pre_expanded(
    state_dict: dict[str, torch.Tensor], expert_fused_leaves: list[str]
) -> None:
    """Guard the expert rename path against experts that were not pre-expanded.

    The expert reverse is emitted as key renames anchored on the per-expert index
    (``.experts.<i>.<leaf>``). If ModelOpt did not expand the fused/stacked experts,
    a key like ``.experts.gate_up_proj`` (a 3-D ``[E, ...]`` tensor) survives: no
    per-expert rename matches it, so it would ship unrenamed under the wrong name.
    Mirror the split path's 3-D guard and raise so the caller falls back to legacy
    (in-memory-name) export instead of emitting a silently mis-named checkpoint.
    """
    if not expert_fused_leaves:
        return
    fused = re.compile(
        r"\.experts\.(?:"
        + "|".join(re.escape(leaf) for leaf in expert_fused_leaves)
        + r")(?:_bias)?(?:\.|$)"
    )
    for key, tensor in state_dict.items():
        stacked = _is_stacked_expert_key(key) and getattr(tensor, "ndim", 0) >= 3
        if fused.search(key) or stacked:
            raise QuantConversionUnsupportedError(
                f"experts not pre-expanded (stacked/fused expert tensor '{key}'); "
                "quant-aware reverse conversion cannot rename it"
            )


def _scope_prefixes(rev) -> tuple[str, ...]:
    """Candidate key prefixes a scoped sub-model transform may apply under.

    transformers tags a conversion collected from a sub-model with ``scope_prefix`` (the
    sub-module path). Some versions also tag a ``base_model_prefix`` and match keys
    against ``base_model_prefix.scope_prefix.`` first and ``scope_prefix.`` second;
    versions without ``base_model_prefix`` match only ``scope_prefix``. The ``getattr``
    fallback covers both: an absent ``base_model_prefix`` leaves just ``scope_prefix.``.
    Returned in priority order, each with a trailing dot. Empty tuple when the transform is
    unscoped (owned by the root model), in which case its patterns already address the full
    key space.
    """
    scope = getattr(rev, "scope_prefix", None)
    if scope is None:
        return ()
    scope_dot = f"{scope}." if scope != "" else ""
    base = getattr(rev, "base_model_prefix", None) or ""
    base_dot = f"{base}." if base != "" else ""
    # Deduplicate while preserving order. An empty candidate is kept: it only arises for
    # ``scope_prefix == ""`` and, matching transformers, acts as the always-matching
    # fallback that applies the pattern to the whole key.
    seen: list[str] = []
    for c in (base_dot + scope_dot, scope_dot):
        if c not in seen:
            seen.append(c)
    return tuple(seen)


_SAFETENSORS_INDEX = "model.safetensors.index.json"
_SAFETENSORS_SINGLE = "model.safetensors"


def _checkpoint_dir(path: str, revision: str | None = None) -> Path | None:
    """Local directory holding ``path``'s safetensors checkpoint, or ``None``.

    ``path`` is a :attr:`name_or_path`, so it is either a local directory or a hub id.
    A hub id is resolved against the local HF cache only -- this never downloads, and
    an uncached hub id simply yields ``None``.

    ``revision`` pins the lookup to the commit the model was actually loaded from.
    Without it the cache lookup defaults to ``main``, which for a model loaded from a
    pinned revision could read a *different* snapshot's names and filter the wrong
    rules. ``None`` keeps the hub default, which is correct when the revision is
    unknown because nothing else identifies the snapshot.

    A non-default ``cache_dir`` is *not* covered: ``transformers`` does not record it
    on the model, so a model loaded from one resolves here against the default cache
    and most likely finds nothing -- which leaves the guard inert and behavior
    unchanged, the safe direction.
    """
    directory = Path(path)
    if directory.is_dir():
        return directory
    for filename in (_SAFETENSORS_INDEX, _SAFETENSORS_SINGLE):
        try:
            cached = try_to_load_from_cache(path, filename, revision=revision)
        except HFValidationError:  # not a well-formed hub id either
            return None
        # Returns the file path on a hit, and a sentinel object (not a str) for a
        # cached "this file does not exist" result.
        if isinstance(cached, str):
            return Path(cached).parent
    return None


def _source_checkpoint_keys(model) -> set[str] | None:
    """Tensor names of the checkpoint ``model`` was loaded from, or ``None``.

    ``None`` means "unknown" and leaves the reverse conversion exactly as it was: it is
    returned for a model built from a config, a hub id absent from the local HF cache,
    or a checkpoint layout this does not recognize.
    """
    config = getattr(model, "config", None)
    path = getattr(model, "name_or_path", None) or getattr(config, "_name_or_path", None)
    if not path:
        return None
    try:
        # ``transformers`` records the resolved commit on the config; a hub-id lookup
        # must use it rather than falling back to ``main``.
        directory = _checkpoint_dir(path, getattr(config, "_commit_hash", None))
        if directory is None:
            return None
        # ``indexed_weight_map`` is the repo's one index reader: ``weight_map`` for a
        # sharded checkpoint, ``safe_open`` keys for a single file, ``{}`` for neither.
        # An empty result means "nothing recorded", which is exactly our unknown.
        return set(indexed_weight_map(directory)) or None
    except Exception as exc:  # unreadable or malformed checkpoint -> treat as unknown
        # Deliberately no path and no exception text: SECURITY.md warns that logs may
        # carry sensitive paths, and the type alone identifies the failure mode.
        logger.debug("Cannot read source checkpoint keys: %s", type(exc).__name__)
        return None


def _non_idempotent_renames(rules: list[RenameRule], source_keys: set[str] | None) -> set[int]:
    """Indices of reverse renames that only ever invent names the source lacks.

    A reverse rename maps an in-memory name back to its source-checkpoint name, so it
    must be a *no-op* on names that are already in source form -- the same invariant
    :func:`_idempotent_pattern` enforces for prefix rules. A rule that breaks it may be
    inventing a name rather than restoring one.

    That happens when a model declares a backwards-compatibility *load* rename as a
    reversible ``WeightRenaming``. Reversing it rewrites the canonical name to a legacy
    spelling the published checkpoint never used, and a deployment loader keyed on the
    canonical name then cannot find the tensor.

    A rule is flagged only on positive evidence: it must rewrite at least one source key,
    and every source key it rewrites must land on a name absent from the checkpoint.

    Flagging is not a verdict. A rule can be *needed* for one namespace and wrong for
    another -- a mixed-namespace checkpoint whose sparse layers are stored under one
    container name and whose dense and vision layers are already stored under the
    in-memory one. :class:`_SourceAwareRenamer` therefore decides per key, and a flagged
    rule still applies wherever it produces a name the checkpoint actually carries.
    """
    if not source_keys:
        return set()
    suspect: set[int] = set()
    for index, rule in enumerate(rules):
        pattern = re.compile(_idempotent_pattern(rule.pattern, rule.repl))
        rewrites_a_source_key = False
        every_result_absent = True
        for key in source_keys:
            mapped = _sub_scoped(pattern, rule.repl, key, rule.scope_prefixes)
            if mapped == key:
                continue
            rewrites_a_source_key = True
            if mapped in source_keys:
                every_result_absent = False
                break
        if rewrites_a_source_key and every_result_absent:
            suspect.add(index)
    return suspect


class _SourceAwareRenamer:
    """Apply reverse renames, preferring names the source checkpoint actually carries.

    The reverse of a rename is ambiguous: given a canonical in-memory name, both the
    canonical and a legacy spelling are valid pre-images, and nothing inside the model
    breaks the tie. The checkpoint the model was loaded from does, so a key whose
    rewritten name is absent from it is resolved against the rules that do not invent
    names (see :func:`_non_idempotent_renames`).

    Deciding per key rather than per rule matters: no rule is ever discarded, so a rule
    that a mixed-namespace checkpoint needs for one set of layers keeps applying there
    while the same rule stops rewriting layers already stored in their in-memory form.

    Without source evidence, or when neither candidate names a source tensor, the full
    rule chain applies unchanged -- the behavior this class replaced.
    """

    def __init__(self, rename_rules: list[RenameRule], source_keys: set[str] | None):
        self._full = _compile_rename_rules(rename_rules)
        self._source_keys = source_keys or set()
        suspect = _non_idempotent_renames(rename_rules, source_keys)
        self._reduced = (
            _compile_rename_rules(
                [rule for index, rule in enumerate(rename_rules) if index not in suspect]
            )
            if suspect
            else None
        )

    def _names_a_source_tensor(self, name: str) -> bool:
        if name in self._source_keys:
            return True
        # A tensor the export adds -- a quantizer scale, or a bias the source omits --
        # has no counterpart in the checkpoint, so it is judged by the weight of the
        # module it belongs to. That keeps every tensor of one module on the same
        # decision instead of splitting the module across two namespaces.
        parent, _, leaf = name.rpartition(".")
        return bool(leaf) and f"{parent}.weight" in self._source_keys

    def __call__(self, key: str) -> str:
        renamed = _apply_rename_rules(key, self._full)
        if self._reduced is None or self._names_a_source_tensor(renamed):
            return renamed
        reduced = _apply_rename_rules(key, self._reduced)
        return reduced if self._names_a_source_tensor(reduced) else renamed


def _drop_shadowed_prefix_renames(model, rules: list[RenameRule]) -> list[RenameRule]:
    """Drop child-model reverse renames when the child namespace already exists.

    Transformers collects conversions recursively, so a text-only ``model.*`` ->
    ``model.language_model.*`` reverse can also reach its parent VLM. In that model,
    ``model.language_model`` is already registered and applying the rule globally
    would capture both that namespace and siblings such as ``model.visual``.

    Only rules that are genuinely confined are skipped. A rule is confined when every
    one of its ``scope_prefixes`` is non-empty, because :func:`_sub_scoped` then applies
    it solely under that prefix and it cannot reach a sibling namespace. An *empty*
    candidate (which ``scope_prefix == ""`` produces) matches every key, so such a rule
    has the reach of an unscoped one and must still face this heuristic -- otherwise a
    root-scoped nested-text rename would bypass the guard added for NVBug 6525534.
    """
    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        return rules

    module_names = {name for name, _ in named_modules() if name}
    probe_suffix = ".\x00modelopt_namespace_probe"
    kept: list[RenameRule] = []
    for rule in rules:
        # `all(...)` matters: an empty candidate matches every key, so a rule carrying one
        # is not actually confined and still needs the check below.
        if rule.scope_prefixes and all(rule.scope_prefixes):
            kept.append(rule)
            continue
        pattern = re.compile(rule.pattern)
        shadowed = False
        for module_name in module_names:
            mapped = pattern.sub(rule.repl, module_name + probe_suffix)
            if not mapped.endswith(probe_suffix):
                continue
            mapped_parent = mapped[: -len(probe_suffix)]
            if mapped_parent in module_names and mapped_parent.startswith(module_name + "."):
                shadowed = True
                break
        if not shadowed:
            kept.append(rule)
    return kept


@functools.cache
def _quantization_codec_ops() -> tuple[type, ...]:
    """Transformers' ops that decode or encode a weight's on-disk quantization in place.

    Includes the identity op, which is what older releases (5.5, 5.6) reverse ``Fp8Dequantize``
    into; later ones reverse it into ``Fp8Quantize``.
    """
    ops: list[Any] = []
    # Imported apart: 5.5 imports triton atop its FP8 integration, so without triton that import
    # fails, while the identity op those releases reverse into lives in core_model_loading.
    with contextlib.suppress(Exception):  # transformers without the FP8 integration
        from transformers.integrations import finegrained_fp8

        names = ("Fp8Dequantize", "Fp8Quantize", "Fp8DecodeScale", "Fp8EncodeScale")
        ops += [getattr(finegrained_fp8, n, None) for n in names]
    with contextlib.suppress(Exception):
        from transformers import core_model_loading

        ops.append(getattr(core_model_loading, "_IdentityOp", None))
    return tuple(op for op in ops if op is not None)


def _decodes_in_place(rev, ops) -> bool:
    """Whether a reversed converter only re-encodes a weight's quantization, under the same name.

    A dequantizing load (FineGrainedFP8 ``dequantize=True``) decodes each weight in place, and
    its reverse would re-encode the weight in the source's format. The export never wants that:
    it writes ModelOpt's own quantized weights and scales. Such a converter renames nothing: the
    weight maps onto itself, and every pattern names a tensor of the same module, the weight or a
    scale the load folded into it. One naming another module would rename it, so it is not skipped.
    """
    codec_ops = _quantization_codec_ops()
    if not ops or not codec_ops or not all(isinstance(op, codec_ops) for op in ops):
        return False
    sources = [p.strip("^$") for p in _as_list(rev.source_patterns)]
    targets = [p.strip("^$") for p in _as_list(rev.target_patterns)]
    modules = {p.rpartition(".")[0] for p in (*sources, *targets)}
    return bool(sources) and sources[:1] == targets[:1] and len(modules) == 1


def _build_reverse_rules(
    model,
) -> tuple[list[SplitRule], list[_MergeRule], list[RenameRule], list[str], set[str] | None]:
    """Derive reverse rules from the model's transformers conversion mapping.

    Returns tensor-transform rules, rename rules, fused expert leaves, and the key set
    of the checkpoint the model was loaded from (``None`` when it cannot be read). The
    expert leaves guard against experts that were not pre-expanded; the key set lets
    :class:`_SourceAwareRenamer` resolve a rename against the names the checkpoint has.
    Returns empty lists when no mapping applies (export unchanged). Uses transformers'
    own ``reverse_transform()`` to get correctly-reversed name patterns, then translates
    them:

    * ``WeightRenaming`` -> :class:`RenameRule` (carries scale siblings for free).
    * Expert ``WeightConverter`` (reverse contains ``SplitModulelist``): ModelOpt's
      export already expands fused experts into per-expert 2-D linears, so only the
      per-expert leaf names need mapping back (e.g. ``gate_proj`` -> ``w1``). Emitted
      as rename rules -- no tensor manipulation.
    * Dense fusing ``WeightConverter`` (reverse is ``Chunk`` only): the fused tensor
      survives in the state dict, so it is un-fused via a :class:`SplitRule`.
    * Dense splitting ``WeightConverter`` (reverse is ``Concatenate`` only): the split
      tensors are re-fused under the transform's original sub-model scope.
    * A dequantizing load's ``WeightConverter`` (quantization codec ops only, same name): no
      rule -- the export writes ModelOpt's own quantization, not the source's.

    Raises :class:`QuantConversionUnsupportedError` for any op shape not covered, so
    the caller falls back to the legacy (in-memory-name) behavior.
    """
    try:
        conversions = getattr(model, "_weight_conversions", None)
        if conversions is None:
            from transformers.conversion_mapping import get_model_conversion_mapping

            conversions = get_model_conversion_mapping(model, add_legacy=False)
    except Exception as exc:  # transformers without conversion_mapping, or API drift
        raise QuantConversionUnsupportedError(f"could not read conversion mapping: {exc}") from exc

    if not conversions:
        return [], [], [], [], None

    try:
        from transformers.core_model_loading import (
            Chunk,
            Concatenate,
            SplitModulelist,
            WeightConverter,
            WeightRenaming,
        )
    except Exception as exc:  # transformers too old / API drift -> fall back to legacy names
        raise QuantConversionUnsupportedError(
            f"transformers.core_model_loading unavailable: {exc}"
        ) from exc

    split_rules: list[SplitRule] = []
    merge_rules: list[_MergeRule] = []
    # WeightRenamings and expert-leaf (converter-derived) renames are collected
    # separately so they can be ordered correctly on the save path -- see the
    # ``rename_rules`` assembly below.
    weight_renamings: list[RenameRule] = []
    expert_converters: list[Any] = []
    # In-memory fused expert leaf names (e.g. ``gate_up_proj``, ``down_proj``). Used by
    # the caller to detect experts that were NOT pre-expanded (stacked 3-D tensors),
    # which the per-expert-index leaf renames cannot rewrite.
    expert_fused_leaves: list[str] = []
    for conv in conversions:
        rev = _reverse_transform(conv)  # hub<-in-memory; reversed name patterns + ops
        if isinstance(rev, WeightRenaming):
            scope_prefixes = _scope_prefixes(rev)
            for pattern, repl in zip(_as_list(rev.source_patterns), _as_list(rev.target_patterns)):
                weight_renamings.append(
                    RenameRule(pattern=pattern, repl=repl, scope_prefixes=scope_prefixes)
                )
        elif isinstance(rev, WeightConverter):
            ops = list(rev.operations)
            scope_prefixes = _scope_prefixes(rev)
            if any(isinstance(op, SplitModulelist) for op in ops):
                # Expert converter: ModelOpt already un-stacked/un-fused experts to
                # per-expert 2-D linears, so only per-expert leaf names remain to map.
                expert_converters.append(rev)
                expert_fused_leaves.append(_leaf(_as_list(rev.source_patterns)[0]))
            elif ops and all(isinstance(op, Chunk) for op in ops):
                if scope_prefixes:
                    raise QuantConversionUnsupportedError(
                        "scoped dense Chunk WeightConverter cannot be reversed scope-aware"
                    )
                # Dense fused linear survives in the state dict -> un-fuse (split).
                split_rules.append(_dense_split_rule(rev, ops))
            elif len(ops) == 1 and isinstance(ops[0], Concatenate):
                if not callable(getattr(rev, "rename_source_key", None)):
                    raise QuantConversionUnsupportedError(
                        "WeightConverter.rename_source_key is unavailable in this transformers "
                        "version; cannot reverse a merge scope-aware"
                    )
                merge_rules.append(
                    _MergeRule(
                        converter=rev,
                        dim=ops[0].dim,
                    )
                )
            elif _decodes_in_place(rev, ops):
                continue
            else:
                raise QuantConversionUnsupportedError(
                    f"unsupported reverse ops: {[type(o).__name__ for o in ops]}"
                )
        else:
            raise QuantConversionUnsupportedError(f"unsupported conversion: {type(rev).__name__}")

    # Save-path order mirrors transformers' ``rename_source_key``: converters act
    # first, then WeightRenamings. Crucially, transformers *loads* by chaining the
    # renamings in list order -- a component-reordering rename (e.g.
    # ``language_model.model`` -> ``model.language_model``) fires before a rename that
    # anchors on the resulting adjacency (e.g.
    # ``.language_model.layers.N.mlp.experts.`` -> ``.block_sparse_moe.experts.``).
    # The reverse must therefore apply WeightRenamings in *reverse* list order so the
    # reorder rename runs last and does not destroy the anchor the MoE container/gate
    # renames rely on. Expert leaf renames act on disjoint ``.experts.<i>.<leaf>``
    # substrings and are applied first.
    weight_renamings = _drop_shadowed_prefix_renames(model, weight_renamings)
    rename_rules = _expert_leaf_renames(expert_converters) + list(reversed(weight_renamings))
    return (
        split_rules,
        merge_rules,
        rename_rules,
        expert_fused_leaves,
        _source_checkpoint_keys(model),
    )


# ModelOpt's export splits fused ``gate_up_proj`` (and per-expert ``*_proj_bias``) into
# these per-expert linears, in this order (see modelopt.torch.export.layer_utils.get_expert_linear_names).
_FUSED_EXPERT_WEIGHT_PART_NAMES = {"gate_up_proj": ["gate_proj", "up_proj"]}
_FUSED_EXPERT_BIAS_PART_NAMES = {
    "gate_up_proj_bias": ["gate_proj", "up_proj"],
    "up_proj_bias": ["up_proj"],
    "down_proj_bias": ["down_proj"],
}


def _bias_target_leaves(patterns: list[str]) -> list[str]:
    """The checkpoint bias leaf names ``patterns`` restore (e.g. ``w1.bias`` or ``w1_bias``)."""
    leaves = []
    for pattern in patterns:
        clean = pattern.removesuffix("$")
        leaf = _leaf(clean)
        leaves.append(f"{leaf}.bias" if clean.endswith(".bias") else leaf)
    return list(dict.fromkeys(leaves))


def _expert_leaf_renames(converters: list[Any]) -> list[RenameRule]:
    """Per-expert leaf renames for expert converters (ModelOpt pre-expands experts).

    ``rev`` reverses hub<-in-memory, so ``rev.source_patterns`` is the fused in-memory
    leaf (e.g. ``.experts.gate_up_proj``) and ``rev.target_patterns`` the hub leaves
    (e.g. ``.experts.*.w1.weight``, ``.experts.*.w3.weight``). Explicit ``*_proj_bias``
    converters scope to ``.bias`` keys so a distinct checkpoint bias name neither clobbers
    weights/scales nor is clobbered by the weight rule.
    """
    weight_entries: list[tuple[tuple[str, ...], str, str]] = []
    bias_entries: list[tuple[tuple[str, ...], str, str]] = []
    bias_targets: dict[tuple[tuple[str, ...], str], set[str]] = {}

    for rev in converters:
        src_leaf = _leaf(_as_list(rev.source_patterns)[0])
        scope = _scope_prefixes(rev)
        targets = _as_list(rev.target_patterns)
        if src_leaf in _FUSED_EXPERT_BIAS_PART_NAMES:
            part_leaves = _FUSED_EXPERT_BIAS_PART_NAMES[src_leaf]
            hub_leaves = _bias_target_leaves(targets)
            target_entries = bias_entries
        else:
            part_leaves = _FUSED_EXPERT_WEIGHT_PART_NAMES.get(src_leaf, [src_leaf])
            hub_leaves = _distinct_leaves(targets)
            target_entries = weight_entries
        if len(part_leaves) != len(hub_leaves):
            raise QuantConversionUnsupportedError(
                f"expert converter arity mismatch: {part_leaves} vs {hub_leaves}"
            )
        for part, hub in zip(part_leaves, hub_leaves):
            target_entries.append((scope, part, hub))
            if target_entries is bias_entries:
                bias_targets.setdefault((scope, part), set()).add(hub)

    rules: list[RenameRule] = []
    covered_biases: set[tuple[tuple[str, ...], str, str]] = set()
    for scope, part, hub in weight_entries:
        bias_hubs = bias_targets.get((scope, part))
        if bias_hubs is None or bias_hubs == {f"{hub}.bias"}:
            suffix = r"\b"
            covered_biases.add((scope, part, f"{hub}.bias"))
        else:
            suffix = r"\b(?!\.bias$)"
        rules.append(
            RenameRule(rf"(\.experts\.\d+\.){re.escape(part)}{suffix}", rf"\g<1>{hub}", scope)
        )
    for scope, part, hub_bias in bias_entries:
        if (scope, part, hub_bias) not in covered_biases:
            rules.append(
                RenameRule(
                    rf"(\.experts\.\d+\.){re.escape(part)}\.bias$", rf"\g<1>{hub_bias}", scope
                )
            )
    return list(dict.fromkeys(rules))


def _dense_split_rule(rev, ops) -> SplitRule:
    """Un-fuse a dense (non-expert) fused linear that survives in the state dict."""
    fused = _leaf_suffix(_as_list(rev.source_patterns)[0])
    parts = tuple("." + leaf for leaf in _distinct_leaves(_as_list(rev.target_patterns)))
    dim = next((op.dim for op in ops if hasattr(op, "dim")), 0)
    return SplitRule(fused_suffix=fused, part_suffixes=parts, dim=dim)


def _as_list(x) -> list:
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _reverse_transform(conv):
    r"""``conv.reverse_transform()``, with any ``$`` end anchor back on the reversed source patterns.

    transformers 5.21+ reverses e.g. ``WeightRenaming(r"^head\.weight$", "lm_head.weight")`` into
    ``^lm_head.weight`` -> ``head.weight$``, so a rename both matches longer keys and writes a
    literal ``$``; earlier releases gave ``^lm_head.weight$`` -> ``head.weight``.
    """
    rev = conv.reverse_transform()
    targets, sources = _as_list(rev.target_patterns), _as_list(rev.source_patterns)
    anchored = [t.endswith("$") and not t.endswith("\\$") for t in targets]
    if not any(anchored):
        return rev
    # Each pair's anchor goes back on its own source; with unpaired lists, on every source.
    on_source = anchored if len(sources) == len(targets) else [True] * len(sources)
    sources = [p + "$" if a and not p.endswith("$") else p for p, a in zip(sources, on_source)]
    targets = [t[:-1] if a else t for t, a in zip(targets, anchored)]
    kwargs = {"operations": list(rev.operations)} if hasattr(rev, "operations") else {}
    return rev.copy(sources, targets, **kwargs)


def _distinct_leaves(patterns: list[str]) -> list[str]:
    """The module leaves ``patterns`` name, each once, in order.

    A converter that loading rewrote lists every checkpoint tensor it consumes per module: a
    dequantizing quantizer adds each weight's ``weight_scale_inv``, an on-the-fly decompressor the
    stored ``weight_packed`` / ``weight_scale`` / ``weight_global_scale``. Those all name the same
    module, so repeated leaves collapse to it.
    """
    return list(dict.fromkeys(_leaf(p) for p in patterns))


def _leaf(pattern: str) -> str:
    """Bare leaf name from a conversion pattern, e.g. ``.experts.*.w1.weight`` -> ``w1``."""
    p = pattern.removesuffix("$")
    for suffix in (*_LEAF_SUFFIXES, *_LOAD_SIBLING_SUFFIXES):
        if p.endswith(suffix):
            p = p[: -len(suffix)]
            break
    return p.rstrip(".*").rsplit(".", 1)[-1]


def _leaf_suffix(pattern: str) -> str:
    """Leaf name as a module suffix, e.g. ``.gate_proj``."""
    return "." + _leaf(pattern)
