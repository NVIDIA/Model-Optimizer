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

"""A DFlash-family drafter and its target as a backend of tree decoding.

See :mod:`modelopt.torch.speculative.tree_decoding` for the method; :class:`DFlashTreeBackend` runs
its draft, verify and commit passes on a model converted to DFlash, DFlash2 or LiLiCorr.
"""

import copy
from contextlib import contextmanager

import torch
import torch.nn.functional as F
import transformers
from packaging.version import Version

from ..tree_decoding import TreeBackend
from .hf_dflash import HFDFlashModel

__all__ = ["DFlashTreeBackend"]


class DFlashTreeBackend(TreeBackend):
    """A DFlash-family drafter, by its backbone rows, and its target, as a tree backend.

    A draft pass anchors one block at the root, right after the target features of the context;
    block row d proposes the token d positions after the root, scored by the bare LM head in FP32,
    the distribution the drafter trains. The target keeps its own transformers cache of the
    context. A verify runs the branches as one batch on a copy of it, and a commit re-runs the
    committed tokens on it, which also gives their features: recurrent states cannot be cropped
    back to an accepted prefix, so one path serves full-attention, sliding-window and
    linear-attention layers, wherever the cache continues a multi-token forward. Members whose
    served tokens come from a head on the rows (DSpark, Domino) are refused, as their trees would
    need that head's scores; DFlash2's selector and LiLiCorr's reranker are left unused.
    """

    def __init__(self, model: HFDFlashModel):
        """The tree backend of ``model``, converted to a DFlash-family drafter and in eval mode."""
        if not isinstance(model, HFDFlashModel):
            raise TypeError(
                f"DFlashTreeBackend needs a model converted to DFlash, not a {type(model).__name__}."
            )
        if model._label_shift or type(model)._draft_logits is not HFDFlashModel._draft_logits:
            raise NotImplementedError(
                f"{type(model).__name__} serves tokens from a head on its draft rows, which tree "
                "decoding does not score."
            )
        if model.dflash_offline:
            raise ValueError(
                "An offline-converted DFlash model has no base layers to verify with: convert the "
                "full base model."
            )
        if model.training:
            raise ValueError("Put the model in eval mode: in training mode its forward trains.")
        # Before 5.7, a multi-token forward on a cache restarts linear-attention layers from zero,
        # and verify and commit run such forwards.
        layer_types = getattr(model._base_llm_config, "layer_types", None) or ()
        if "linear_attention" in layer_types and Version(transformers.__version__) < Version("5.7"):
            raise RuntimeError(
                "Tree decoding a target with linear-attention layers needs transformers>=5.7, "
                f"found {transformers.__version__}."
            )
        self.model = model
        self.name = model._projector_type or "dflash"
        self.max_depth = model.dflash_block_size - 1
        self.vocab_size = model._base_model_lm_head.weight.shape[0]
        self.input_embeddings = model._base_model_embeddings.weight
        self._branches: list[list[int]] = []

    def _forward(self, input_ids, cache, **kwargs):
        return self.model(input_ids=input_ids, past_key_values=cache, use_cache=True, **kwargs)

    @contextmanager
    def session(self, input_ids):
        """Prefill the target's cache; keep the features the draft reads."""
        model = self.model
        try:
            out = self._forward(
                input_ids.to(self.input_embeddings.device)[None],
                None,
                output_hidden_states=True,
                logits_to_keep=1,
            )
            self._cache = out.past_key_values
            self._features = model._target_hidden(out.hidden_states, device=model._base_device())
            lm_head = model._base_model_lm_head
            self._head = lm_head.weight.float()
            self._bias = None if lm_head.bias is None else lm_head.bias.float()
            yield out.logits[0, -1].float()
        finally:
            self._cache = self._features = self._head = self._bias = None
            self._branches = []

    def draft(self, root, rows):
        """One block anchored at the root; the MASK token is held out."""
        root_ids = torch.tensor([[root]], device=self._features.device)
        hidden = self.model._draft_from_features(root_ids, self._features)[0, 1 : rows + 1]
        logits = F.linear(hidden.float(), self._head, self._bias)
        logits[:, self.model.mask_token_id] = -1e4
        return logits.log_softmax(-1), hidden

    def verify(self, branches):
        """The branches as one batch, right-padded, on a copy of the cache expanded to it."""
        device = self.input_embeddings.device
        ids = torch.full(
            (len(branches), max(len(branch) for branch in branches)),
            self.model.mask_token_id,
            device=device,
        )
        for w, branch in enumerate(branches):
            ids[w, : len(branch)] = torch.tensor(branch, device=device)
        cache = copy.deepcopy(self._cache)
        cache.reorder_cache(torch.zeros(len(branches), dtype=torch.long, device=device))
        self._branches = branches
        # Causal attention keeps a branch's rows off the padding after it; the copy is dropped.
        return self._forward(ids, cache).logits.float()

    def commit(self, branch, committed):
        """Run the committed tokens on the target's cache and append their features."""
        model = self.model
        tokens = self._branches[branch][:committed]
        out = self._forward(
            torch.tensor([tokens], device=self.input_embeddings.device),
            self._cache,
            output_hidden_states=True,
            logits_to_keep=1,
        )
        self._cache = out.past_key_values
        features = model._target_hidden(out.hidden_states, device=self._features.device)
        self._features = torch.cat([self._features, features], 1)
