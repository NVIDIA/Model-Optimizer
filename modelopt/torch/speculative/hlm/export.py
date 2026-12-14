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

"""Write a draft checkpoint that vLLM serves with a hierarchical LM head.

The contract is vLLM's (``docs/features/speculative_decoding/hierarchical_lm_head.md``):
the draft ``config.json`` sets ``use_ordered_embeddings``, ``num_centroids`` and
``centroid_intermediate_top_k``, and the weights carry
``masked_embedding.centroids.weight`` and ``masked_embedding.token_ordering``
alongside the draft's own tensors. The dense head itself is never copied; vLLM
uses the head it already has.
"""

import json
import os
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from modelopt.torch.utils.plugins.hf_checkpoint_utils import (
    indexed_weight_map,
    resolve_checkpoint_file,
)

from .clustering import validate_token_ordering
from .router import HierarchicalRouter

__all__ = ["ROUTER_PREFIX", "export_hlm_draft", "validate_hlm_draft"]

ROUTER_PREFIX = "masked_embedding."
_CONFIG_KEYS = ("use_ordered_embeddings", "num_centroids", "centroid_intermediate_top_k")


def _weight_files(checkpoint_dir: Path) -> dict[str, Path]:
    """Map each tensor name in a safetensors checkpoint to the file holding it.

    The index (or the single ``model.safetensors``) names the files, and each is
    resolved inside the checkpoint: an index entry or link that points elsewhere on
    the host is rejected, while the links of a Hugging Face cache snapshot resolve.
    """
    weight_map = indexed_weight_map(checkpoint_dir)
    if not weight_map:
        raise FileNotFoundError(f"no model.safetensors or index under {checkpoint_dir}")
    resolved = {
        file: resolve_checkpoint_file(checkpoint_dir, file, max_bytes=None)
        for file in set(weight_map.values())
    }
    return {name: resolved[file] for name, file in weight_map.items()}


def _read_config(checkpoint_dir: Path) -> dict:
    return json.loads(resolve_checkpoint_file(checkpoint_dir, "config.json").read_text())


def _validate_router_payload(
    config: dict, centroids: torch.Tensor, token_ordering: torch.Tensor, where: object
) -> dict[str, int]:
    """The checks vLLM applies to the router config and tensors when loading a draft."""
    missing = [key for key in _CONFIG_KEYS if key not in config]
    if missing or config["use_ordered_embeddings"] is not True:
        raise ValueError(f"{where} config does not enable the router: missing {missing}")
    num_clusters = config["num_centroids"]
    top_k = config["centroid_intermediate_top_k"]
    vocab_size, hidden_size = config["vocab_size"], config["hidden_size"]
    if not 1 <= top_k <= num_clusters:
        raise ValueError(f"centroid_intermediate_top_k={top_k} outside [1, {num_clusters}]")
    if tuple(centroids.shape) != (num_clusters, hidden_size):
        raise ValueError(
            f"centroids shape {tuple(centroids.shape)} != ({num_clusters}, {hidden_size})"
        )
    if not centroids.is_floating_point() or not torch.isfinite(centroids).all():
        raise ValueError("centroids must be finite floating-point values")
    if token_ordering.numel() != vocab_size:
        raise ValueError(
            f"token_ordering has {token_ordering.numel()} ids, vocab_size={vocab_size}"
        )
    validate_token_ordering(token_ordering, num_clusters)
    return {"num_centroids": num_clusters, "centroid_intermediate_top_k": top_k}


def _check_destination(source_dir: Path, output_dir: Path) -> None:
    """Refuse a destination the single-file export would leave inconsistent."""
    if output_dir.exists() and output_dir.resolve() == source_dir.resolve():
        raise ValueError(f"output_dir must differ from source_dir ({source_dir})")
    if not output_dir.exists():
        return
    # vLLM reads an index in preference to model.safetensors, so a stale index or
    # extra shard would be served in place of the export.
    others = [
        path.name
        for pattern in ("*.safetensors", "*.safetensors.index.json")
        for path in output_dir.glob(pattern)
        if path.name != "model.safetensors"
    ]
    if others:
        raise ValueError(
            f"{output_dir} already holds other weight files ({', '.join(sorted(others))}); "
            "export into an empty directory"
        )


def export_hlm_draft(
    router: HierarchicalRouter,
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    top_k: int,
    weight_prefixes: Sequence[str] | None = None,
    centroid_dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Export ``router`` together with the draft weights it routes for.

    Args:
        router: The trained router.
        source_dir: Checkpoint holding the draft weights and ``config.json``.
            For an MTP head embedded in the target (e.g. NemotronH) this is the
            target checkpoint; for a separate draft model it is that model.
        output_dir: Where to write ``config.json`` and ``model.safetensors``.
        top_k: Default number of clusters vLLM keeps per step. It can be changed
            later by editing ``centroid_intermediate_top_k``.
        weight_prefixes: Copy only tensors whose names start with one of these,
            e.g. ``("mtp.",)`` to take just the MTP layers from a full target.
            ``None`` copies every tensor. Any existing router tensors are replaced.
        centroid_dtype: Must match the draft hidden-state dtype vLLM serves in.

    Returns:
        ``output_dir``.
    """
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    if not 1 <= top_k <= router.num_clusters:
        raise ValueError(f"top_k must be in [1, {router.num_clusters}], got {top_k}")
    _check_destination(source_dir, output_dir)
    config = _read_config(source_dir)
    if config.get("vocab_size") != router.vocab_size:
        raise ValueError(
            f"router covers {router.vocab_size} tokens but {source_dir} has "
            f"vocab_size={config.get('vocab_size')}"
        )

    files = _weight_files(source_dir)
    selected = [
        name
        for name in files
        if not name.startswith(ROUTER_PREFIX)
        and (weight_prefixes is None or name.startswith(tuple(weight_prefixes)))
    ]
    if not selected:
        raise ValueError(f"no tensors in {source_dir} match prefixes {weight_prefixes}")

    centroids = router.centroids.weight.detach().to(device="cpu", dtype=centroid_dtype)
    token_ordering = router.token_ordering.detach().cpu()
    config.update(
        use_ordered_embeddings=True,
        num_centroids=router.num_clusters,
        centroid_intermediate_top_k=top_k,
    )
    # Validate before writing anything, so a bad router leaves the destination as it was.
    _validate_router_payload(config, centroids, token_ordering, "exported")

    tensors: dict[str, torch.Tensor] = {}
    for file in sorted({files[name] for name in selected}):
        with safe_open(file, framework="pt") as handle:
            tensors.update(
                (name, handle.get_tensor(name)) for name in selected if files[name] == file
            )
    tensors[ROUTER_PREFIX + "centroids.weight"] = centroids.contiguous()
    tensors[ROUTER_PREFIX + "token_ordering"] = token_ordering.contiguous()

    output_dir.mkdir(parents=True, exist_ok=True)
    # Stage both files, then swap them in, so a failed write leaves no half export.
    staged_weights = output_dir / ".model.safetensors.tmp"
    staged_config = output_dir / ".config.json.tmp"
    try:
        save_file(tensors, staged_weights, metadata={"format": "pt"})
        staged_config.write_text(json.dumps(config, indent=2) + "\n")
        os.replace(staged_weights, output_dir / "model.safetensors")
        os.replace(staged_config, output_dir / "config.json")
    finally:
        staged_weights.unlink(missing_ok=True)
        staged_config.unlink(missing_ok=True)
    validate_hlm_draft(output_dir)
    return output_dir


def validate_hlm_draft(draft_dir: str | Path) -> dict[str, int]:
    """Apply the checks vLLM applies when it loads a hierarchical draft.

    Failing here is cheaper than failing at server start on a GPU allocation.
    Returns the router configuration.
    """
    draft_dir = Path(draft_dir)
    config = _read_config(draft_dir)
    files = _weight_files(draft_dir)
    tensors = {}
    for suffix in ("centroids.weight", "token_ordering"):
        name = ROUTER_PREFIX + suffix
        if name not in files:
            raise ValueError(f"{draft_dir} is missing {name}")
        with safe_open(files[name], framework="pt") as handle:
            tensors[suffix] = handle.get_tensor(name)
    return _validate_router_payload(
        config, tensors["centroids.weight"], tensors["token_ordering"], draft_dir
    )
