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

"""SoloSpec's drafter and verifier as a backend of tree decoding.

See :mod:`modelopt.torch.speculative.tree_decoding` for the method; :class:`SoloSpecTreeBackend`
runs its draft, verify and commit passes on a model converted to SoloSpec.
"""

from contextlib import contextmanager, nullcontext
from dataclasses import replace

import torch

from ..tree_decoding import TreeBackend
from .hf_solospec import HFSoloSpecModel, _fp32_logits_fn
from .solospec_draft import clean_pass
from .solospec_lora import set_lora_enabled

__all__ = ["SoloSpecTreeBackend"]


def _repeat_windows(ctx, n: int):
    """``ctx``'s one window repeated ``n`` times, with its own copies of the recurrent states."""
    index = torch.zeros(n, dtype=torch.long, device=ctx.anchors.device)
    return replace(
        ctx,
        anchors=ctx.anchors[index],
        sequence=ctx.sequence[index],
        conv={i: v[index] for i, v in ctx.conv.items()},
        recurrent={i: v[index] for i, v in ctx.recurrent.items()},
    )


def _take_window(ctx, w: int):
    return replace(
        ctx,
        anchors=ctx.anchors[w : w + 1],
        sequence=ctx.sequence[w : w + 1],
        conv={i: v[w : w + 1] for i, v in ctx.conv.items()},
        recurrent={i: v[w : w + 1] for i, v in ctx.recurrent.items()},
    )


class SoloSpecTreeBackend(TreeBackend):
    """SoloSpec's drafter (the model, LoRA on) and verifier (LoRA off), as a tree backend.

    A draft pass fills a block of ``solospec_block_len`` rows after the root, carrying the verify
    rows that predicted them. Each root-to-leaf branch verifies as one window of a batch, with the
    root's recurrent states copied per window, so recurrent families verify as attention ones do;
    the accepted branch's window then advances the context and carries its own verify rows only.
    The model drafts as converted (its draft routing and weights) and ends as the verifier.
    """

    name = "solospec"

    def __init__(self, model: HFSoloSpecModel):
        """The tree backend of ``model``, converted to SoloSpec."""
        if not isinstance(model, HFSoloSpecModel):
            raise TypeError(
                "SoloSpecTreeBackend needs a model converted to SoloSpec, not a "
                f"{type(model).__name__}."
            )
        self.model = model
        self.max_depth = model.solospec_block_len - 1
        self.vocab_size = model.get_output_embeddings().weight.shape[0]
        self.input_embeddings = model.get_input_embeddings().weight
        self._device = self.input_embeddings.device
        self._mask_col = (
            torch.arange(self.vocab_size, device=self._device) == model.solospec_mask_token_id
        )
        self._verified: tuple = ()  # the last verify's windows, logits and states, for commit

    @contextmanager
    def session(self, input_ids):
        """Run the verifier over the prompt, LoRA off; yield its logits for the first token."""
        model = self.model
        serving = model._solospec_family.serving_context
        try:
            with serving(model) if serving else nullcontext():
                self._to_logits = _fp32_logits_fn(model)
                self._to_draft_logits = self._to_logits
                if model._solospec_draft_weights is not None:
                    self._to_draft_logits = _fp32_logits_fn(model, draft=True)
                set_lora_enabled(model, False)
                self._ctx = clean_pass(
                    model,
                    input_ids.to(self._device)[None],
                    torch.tensor([len(input_ids)], device=self._device),
                    model._solospec_family.recurrent,
                )
                self._carry = None
                yield self._to_logits(self._ctx.hidden[0, -1])
        finally:
            # At rest the model is the verifier, and the request's FP32 heads are freed.
            set_lora_enabled(model, False)
            self._to_logits = self._to_draft_logits = self._ctx = self._carry = None
            self._verified = ()

    def draft(self, root, rows):
        """The draft pass, LoRA on, carrying the last verify's rows."""
        root_ids = torch.tensor([root], device=self._device)
        hidden = self.model._draft(self._ctx, root_ids, self._carry)[0, 1 : rows + 1]
        draft = self._to_draft_logits(hidden).masked_fill(self._mask_col, -1e4).log_softmax(-1)
        return draft, hidden

    def verify(self, branches):
        """Every branch as one window of ``solospec_block_len`` rows, MASK past its end."""
        model = self.model
        block = torch.full(
            (len(branches), model.solospec_block_len),
            model.solospec_mask_token_id,
            device=self._device,
        )
        for w, branch in enumerate(branches):
            block[w, : len(branch)] = torch.tensor(branch, device=self._device)
        lengths = torch.tensor([len(branch) for branch in branches], device=self._device)
        windows = _repeat_windows(self._ctx, len(branches))
        block_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        verified, inputs = model._verify_block(
            windows, block, valid_rows=lengths, block_kv=block_kv
        )
        logits = self._to_logits(verified)
        self._verified = (windows, logits, inputs, lengths, block_kv)
        return logits

    def commit(self, branch, committed):
        """Advance the branch's window over the committed rows; it carries their verify rows."""
        windows, logits, inputs, lengths, block_kv = self._verified
        # Each window carries the verifier rows of its own branch only.
        ctx, carry = self.model._next_windows(
            windows,
            logits,
            inputs,
            torch.full_like(lengths, committed),
            last=windows.anchors + lengths - 1,
        )
        ctx, self._carry = _take_window(ctx, branch), tuple(c[branch : branch + 1] for c in carry)
        self._ctx = replace(
            ctx,
            keys={
                i: torch.cat([k, block_kv[i][0][branch : branch + 1, :, :committed]], -2)
                for i, k in ctx.keys.items()
            },
            values={
                i: torch.cat([v, block_kv[i][1][branch : branch + 1, :, :committed]], -2)
                for i, v in ctx.values.items()
            },
        )
