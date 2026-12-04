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

"""The KL measures the KL-based AutoQuantize searchers score candidates with.

``conditional_top_k`` (the default) is the measure ``examples/hf_ptq/kld_eval.py`` evaluates a
quantized model with: KL(baseline || candidate) in nats over the search baseline's top-k tokens
at each scored position, both distributions renormalized over those tokens, averaged within each
sequence and then across sequences. ``full_vocab_sum`` is the full-vocabulary KL summed over every
position that the searchers used before.
"""

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from modelopt.torch.utils import warn_rank_0

__all__ = ["SCORE_MASK_KEY", "TopKReference"]

KL_MEASURES = ("conditional_top_k", "full_vocab_sum")
DEFAULT_TOP_K = 2048
# The key of a scoring batch's boolean (batch, sequence) mask of the positions it scores. The
# searchers take it out of the batch before ``forward_step`` sees it.
SCORE_MASK_KEY = "score_mask"


def kl_search_config() -> dict[str, Any]:
    """The search config entries of the KL-based searchers, at their defaults."""
    return {"kl_measure": "conditional_top_k", "top_k": DEFAULT_TOP_K, "score_data_loader": None}


def validate_kl_options(config: dict, method: str) -> None:
    """Refuse KL options ``config`` cannot score with."""
    measure, top_k = config["kl_measure"], config["top_k"]
    if measure not in KL_MEASURES:
        raise ValueError(f"{method} kl_measure must be one of {KL_MEASURES}, got {measure!r}.")
    if type(top_k) is not int or top_k < 1:
        raise ValueError(f"{method} top_k must be an int >= 1, got {top_k!r}.")
    if measure == "full_vocab_sum" and config["score_data_loader"] is not None:
        raise ValueError(
            "score_data_loader needs kl_measure='conditional_top_k'; 'full_vocab_sum' scores the "
            "leading data_loader batches."
        )


def scoring_setup(config: dict, method: str, *, multi_process: bool, format_shard):
    """The top-k to score with, ``None`` for ``full_vocab_sum``, and the batches to score.

    Conditional top-k scoring runs in one process without format shards for now. Elsewhere it
    falls back, with a warning, to how the searchers scored before: ``full_vocab_sum`` on the
    leading ``data_loader`` batches. ``scoring_config`` keeps recording the measure asked for, so
    such a run's checkpoints, e.g. merged format shards, still resume under the same options.
    """
    if config["kl_measure"] == "full_vocab_sum":
        return None, config["data_loader"]
    if multi_process or format_shard is not None:
        setup = "a format shard" if format_shard is not None else "several processes"
        warn_rank_0(
            f"{method}: conditional top-k KL scoring does not support {setup} yet; scoring with "
            "kl_measure='full_vocab_sum' on the leading data_loader batches instead."
        )
        return None, config["data_loader"]
    loader = config["score_data_loader"]
    return config["top_k"], (config["data_loader"] if loader is None else loader)


def kl_scoring_config(options: Mapping) -> dict[str, Any]:
    """The KL measure ``options`` ask for, as ``scoring_config`` records it.

    Scores recorded before the measure was an option are ``full_vocab_sum``, and top-k means
    nothing to that measure.
    """
    measure = options.get("kl_measure", "full_vocab_sum")
    top_k = options.get("top_k", DEFAULT_TOP_K) if measure == "conditional_top_k" else None
    return {"kl_measure": measure, "top_k": top_k}


def split_score_mask(data):
    """``data`` without its score mask, and the mask, or ``None`` when ``data`` carries none."""
    if isinstance(data, Mapping) and SCORE_MASK_KEY in data:
        data = dict(data)
        return data, data.pop(SCORE_MASK_KEY)
    return data, None


def _scored_positions(logits: torch.Tensor, data, score_mask) -> torch.Tensor:
    """The positions of ``logits`` to score: the score mask's, else every non-padding one."""
    positions = logits.shape[:-1]
    if score_mask is None and isinstance(data, Mapping):
        attention_mask = data.get("attention_mask")
        # Logits a forward_step has already flattened carry no padding to drop.
        if isinstance(attention_mask, torch.Tensor) and attention_mask.shape == positions:
            score_mask = attention_mask
    if score_mask is None:
        return torch.ones(positions, dtype=torch.bool, device=logits.device)
    if not isinstance(score_mask, torch.Tensor) or score_mask.shape != positions:
        shape = tuple(score_mask.shape) if isinstance(score_mask, torch.Tensor) else score_mask
        raise ValueError(
            f"The {SCORE_MASK_KEY!r} of a scoring batch must be a tensor of the logits' positions "
            f"{tuple(positions)}, got {shape}."
        )
    return score_mask.to(device=logits.device, dtype=torch.bool)


class TopKReference:
    """The search baseline's top-k tokens at one batch's scored positions.

    Logits are ``(..., sequence, vocab)``; 2-D logits are one sequence.
    """

    def __init__(self, logits: torch.Tensor, data, score_mask, top_k: int):
        """Keep the top-k ids and renormalized log-probabilities of ``logits``'s scored positions."""
        if logits.ndim < 2:
            raise ValueError("Conditional top-k KL needs logits of shape (..., sequence, vocab).")
        mask = _scored_positions(logits, data, score_mask)
        per_sequence = mask.reshape(-1, mask.shape[-1])
        self._shape = logits.shape
        self._rows = per_sequence.reshape(-1).nonzero().squeeze(-1)
        counts = per_sequence.sum(dim=-1)
        # Each position weighs 1 / its sequence's scored positions: a mean per sequence.
        self._weights = 1.0 / counts[self._rows // per_sequence.shape[-1]].float()
        self.num_sequences = int((counts > 0).sum())
        self.num_positions = int(self._rows.numel())
        # Top-k before selecting the rows, so no copy of the scored rows' full vocabulary is made.
        values, ids = logits.reshape(-1, logits.shape[-1]).topk(
            min(top_k, logits.shape[-1]), dim=-1
        )
        self._ids = ids[self._rows]
        self._log_p = F.log_softmax(values[self._rows].float(), dim=-1)

    def kl(self, logits: torch.Tensor) -> torch.Tensor:
        """The sum over this batch's sequences of their mean conditional top-k KL to ``logits``."""
        if logits.shape != self._shape:
            raise ValueError(
                f"Candidate logits of shape {tuple(logits.shape)} do not match the search "
                f"baseline's {tuple(self._shape)}."
            )
        flat = logits.reshape(-1, logits.shape[-1])
        log_q = F.log_softmax(flat[self._rows[:, None], self._ids].float(), dim=-1)
        per_position = F.kl_div(log_q, self._log_p, reduction="none", log_target=True).sum(-1)
        return (per_position * self._weights).sum()
