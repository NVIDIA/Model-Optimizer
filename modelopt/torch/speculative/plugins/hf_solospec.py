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


"""SoloSpec for HF causal LMs: the LoRA drafter inside the verifier and its training objective.

The objective is teacher-forced block drafting on a verifier-greedy corpus. One sequence (prompt +
verifier-greedy completion) yields several windows. Window ``w`` of pass ``t`` drafts block rows at
positions ``[s, s + block_len)``: row 0 holds the pending corpus token ``c[s]``, later rows hold MASK
(pass 0) or the soft carry of the previous pass's verify. Every pass is trained against the clean
verifier distributions; between passes a LoRA-off causal verify of the drafter's argmax proposals
provides the next carry, and the next window starts after the corpus-greedy acceptance, as at
inference.
"""

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from ...utils import warn_rank_0
from ..solospec.conversion import SoloSpecDMRegistry
from ..solospec.solospec_model import SoloSpecModel
from .solospec_draft import (
    DraftWeights,
    _check_transformers,
    check_draftable,
    clean_pass,
    draft_forward,
    recurrent_mixers,
)
from .solospec_families import FAMILY_FIELDS, family_of
from .solospec_graphs import DraftGraphs
from .solospec_lora import (
    _adapter_rank_alpha,
    inject_lora,
    load_lora_weights,
    save_lora_weights,
    set_lora_enabled,
)

__all__ = ["HFSoloSpecModel"]


def _fp32_logits_fn(model, draft: bool = False):
    """``hidden -> FP32 logits``, softcapped as the model's own; all calls share one FP32 head.

    With ``draft``, the head is its draft weight (see :class:`DraftWeights`).
    """
    head = model.get_output_embeddings()
    head = (head.solospec_draft_weight if draft else head.weight).float()
    # Unset in configs without a softcap.
    softcap = getattr(model.config.get_text_config(decoder=True), "final_logit_softcapping", None)

    def logits(hidden):
        out = F.linear(hidden.float(), head)
        return out if softcap is None else torch.tanh(out / softcap) * softcap

    return logits


def _soft_rows(embed, ids, probs):
    emb = embed(ids)  # [..., k, hidden]
    return (emb * probs.to(emb.dtype).unsqueeze(-1)).sum(-2)


def _tv_ce(s_rows, t_rows, target, out_k: int | None, temperature: float):
    """Per-row TV and CE of student logits ``s_rows`` [N, V] against ``t_rows`` and ``target`` [N].

    With ``out_k``, both are taken on the union of the student's and the teacher's top-k tokens,
    with duplicated entries masked, and CE counts only the rows whose target lies in the union;
    otherwise on the full vocabulary. Only TV is temperature-scaled. Returns ``(tv, ce, present)``,
    ``present`` [N] being 1 for the rows CE counts.
    """
    if out_k is None:
        diff = F.softmax(s_rows / temperature, -1) - F.softmax(t_rows / temperature, -1)
        ce = F.cross_entropy(s_rows, target, reduction="none")
        return 0.5 * diff.abs().sum(-1), ce, torch.ones_like(ce)
    union = torch.cat([s_rows.detach().topk(out_k, -1).indices, t_rows.topk(out_k, -1).indices], -1)
    dup = (union[:, :, None] == union[:, None, :]).tril(-1).any(-1)
    neg = torch.finfo(s_rows.dtype).min
    s_sel = s_rows.gather(-1, union).masked_fill(dup, neg)
    t_sel = t_rows.gather(-1, union).masked_fill(dup, neg)
    hit = (union == target[:, None]) & ~dup
    present = hit.any(-1).to(s_rows.dtype)
    diff = F.softmax(s_sel / temperature, -1) - F.softmax(t_sel / temperature, -1)
    tv = 0.5 * diff.abs().sum(-1)
    ce = F.cross_entropy(s_sel, hit.float().argmax(-1), reduction="none") * present
    return tv, ce, present


def _window_mean(values, weights, w_idx, num_windows, pooled):
    """Each window's ``weights``-weighted mean of ``values`` [N] over its rows ``w_idx``, or 0.

    ``pooled`` divides each window's weighted sum by the windows' mean weight instead, so that the
    windows add up to their number times the weighted mean over all their rows.
    """
    zeros = values.new_zeros(num_windows)
    den = zeros.index_add(0, w_idx, weights)
    num = zeros.index_add(0, w_idx, weights * values)
    if pooled:
        den = den.sum() / num_windows
    # Weights are not negative, so a window without weight has num 0 too.
    return num / den.masked_fill(den == 0, 1)


def _window_losses(
    student,
    teacher,
    targets,
    supervised,
    *,
    out_k: int | None,
    temperature: float,
    objective: str,
    tv_pos_decay: float,
    ce_pos_decay: float,
    pooled: bool,
):
    """Each window's main term and TV and CE means over its ``supervised`` rows.

    ``student`` and ``teacher`` are logits [W, R, V] of block rows 1..R, ``targets`` [W, R] the
    corpus tokens and ``supervised`` [W, R] a prefix of each window's rows. Block row r weighs
    exp(-decay * r) in a mean. Returns ``(main, tv, ce)`` [W], ``main`` being ``tv`` or, for the
    ``el`` objective, one minus the mean over the supervised rows of the chance that the row and
    every row before it are accepted, with 1 - TV as each row's chance. ``pooled`` takes the TV
    and CE means over the rows of all the windows (see :func:`_window_mean`); EL stays per window.
    """
    w_idx, r_idx = supervised.nonzero(as_tuple=True)
    tv, ce, present = _tv_ce(
        student[w_idx, r_idx], teacher[w_idx, r_idx], targets[w_idx, r_idx], out_k, temperature
    )
    block_row = (r_idx + 1).to(student.dtype)
    num_windows = supervised.shape[0]
    tv_weights = torch.exp(-tv_pos_decay * block_row)
    ce_weights = torch.exp(-ce_pos_decay * block_row) * present
    unit_tv = _window_mean(tv, tv_weights, w_idx, num_windows, pooled)
    unit_ce = _window_mean(ce, ce_weights, w_idx, num_windows, pooled)
    if objective == "tv":
        return unit_tv, unit_tv, unit_ce
    # Rows outside the supervised prefix count as certain.
    chance = student.new_ones(supervised.shape).index_put((w_idx, r_idx), 1 - tv)
    count = supervised.sum(-1)
    expected = (chance.cumprod(-1) * supervised).sum(-1)
    return (1 - expected / count.clamp(min=1)) * (count > 0), unit_tv, unit_ce


_SUMS = ("units", "loss_sum", "tv_sum", "ce_sum", "commit_sum")
# Per pass: each sequence's mean of these over its windows, summed over the sequences, then the
# pass's windows and the sequences that reached it.
_PASS_MEANS = ("accept", "commit", "loss")
_PASS_FIELDS = (*_PASS_MEANS, "windows", "sequences")
# Positions of the unit count and the loss sum in a metrics vector.
UNITS, LOSS_SUM = _SUMS.index("units"), _SUMS.index("loss_sum")


def metric_names(passes: int) -> list[str]:
    """The entries of the objective's metrics vector, which adds up across calls and ranks."""
    return [*_SUMS, *(f"{k}_pass{t}" for t in range(passes) for k in _PASS_FIELDS)]


def metrics_row(sums: torch.Tensor, passes: int) -> dict[str, float]:
    """The logged row of summed metrics vectors.

    ``loss``, ``tv``, ``ce`` and ``commit`` are per (window, pass) unit; the per-pass means
    ``accept<t>``, ``commit<t>`` and ``loss<t>`` average over the sequences that reached pass ``t``.
    """
    values = dict(zip(metric_names(passes), sums.tolist(), strict=True))
    units = max(values["units"], 1.0)
    row = {k.removesuffix("_sum"): values[k] / units for k in _SUMS if k != "units"}
    row["units"] = int(values["units"])
    for t in range(passes):
        reached = max(values[f"sequences_pass{t}"], 1.0)
        row.update({f"{k}{t}": values[f"{k}_pass{t}"] / reached for k in _PASS_MEANS})
        row[f"windows{t}"] = int(values[f"windows_pass{t}"])
    return row


@torch.no_grad()
def _pass_metrics(sequence, batch, unit_loss, unit_tv, unit_ce, accepted, committed):
    """A pass's ``_SUMS`` and ``_PASS_FIELDS`` as float64 vectors, without leaving the device.

    ``sequence`` [W] holds each window's sequence among the ``batch``; the other arguments hold
    the windows' values [W].
    """
    windows = torch.zeros(batch, device=sequence.device).index_add_(
        0, sequence, torch.ones(len(sequence), device=sequence.device)
    )  # [B] each sequence's windows
    # A sequence without windows adds 0, which spares the host sync of dropping it.
    means = [
        (torch.zeros_like(windows).index_add_(0, sequence, v.float()) / windows.clamp(min=1)).sum()
        for v in (accepted, committed, unit_loss)
    ]
    sums = (windows.sum(), unit_loss.sum(), unit_tv.sum(), unit_ce.sum(), committed.sum())
    fields = (*means, windows.sum(), (windows > 0).sum())
    return torch.stack([v.double() for v in sums]), torch.stack([v.double() for v in fields])


@SoloSpecDMRegistry.register({PreTrainedModel: "hf.PreTrainedModel"})
class HFSoloSpecModel(SoloSpecModel):
    """An HF causal LM whose LoRA-enabled self is the drafter and LoRA-disabled self the verifier."""

    @classmethod
    def check_convertible(cls, model, config):
        """Refuse a model or init adapter that SoloSpec cannot train, before the model changes.

        An init adapter whose tensors do not fit the model is refused only when :meth:`modify`
        loads it: checking it here would re-derive PEFT's target matching.
        """
        _check_transformers()
        # The drafter is a PEFT LoRA, which modify injects after the class swap.
        import peft  # noqa: F401

        family = family_of(model.config)
        # Draft mode drives transformers' own forward and cache, and the numerics patches reach
        # transformers' own modules only.
        if not type(model).__module__.startswith("transformers.models."):
            raise NotImplementedError(
                f"SoloSpec needs transformers' own {type(model).__name__}, not one from "
                f"{type(model).__module__}: load the model with trust_remote_code=False."
            )
        if model.get_output_embeddings() is None:
            raise NotImplementedError(
                f"SoloSpec trains the drafter on the verifier's logits, and {type(model).__name__} "
                "has no output head: load the causal LM, not its decoder."
            )
        text_config = model.config.get_text_config(decoder=True)
        check_draftable(text_config, config.solospec_block_len)
        # Transformers applies it whenever the model is in train mode, the verifier passes included.
        if getattr(text_config, "attention_dropout", 0):
            raise ValueError(
                f"SoloSpec trains the drafter on the verifier's distributions, which attention "
                f"dropout {text_config.attention_dropout} would make random: load the model with "
                "attention_dropout=0 (model.config_overrides in a recipe)."
            )
        if "linear_attention" in text_config.layer_types and family.recurrent is None:
            raise NotImplementedError(
                f"SoloSpec does not know how to advance the recurrent layers of "
                f"{model.config.model_type}."
            )
        # The routing hooks refuse a k the model cannot route.
        if config.solospec_draft_moe_topk:
            if family.draft_topk is None:
                raise NotImplementedError(
                    f"SoloSpec cannot route the draft pass of {model.config.model_type} to fewer "
                    "experts per token: unset solospec_draft_moe_topk."
                )
            family.draft_topk(model, config.solospec_draft_moe_topk)
        if config.solospec_draft_moe_shared_topk:
            if family.draft_shared_topk is None:
                raise NotImplementedError(
                    f"SoloSpec cannot share experts across the draft blocks of "
                    f"{model.config.model_type}: unset solospec_draft_moe_shared_topk."
                )
            family.draft_shared_topk(
                model, config.solospec_draft_moe_shared_topk, config.solospec_block_len
            )
        if config.solospec_draft_weight_quant:
            DraftWeights.check(model.get_decoder(), model.get_output_embeddings())
        mask = config.solospec_mask_token_id
        if mask is None:
            raise ValueError(
                "SoloSpec needs solospec_mask_token_id, a token no completion holds: set it, or "
                "load a tokenizer with a mask token in main.py."
            )
        if not 0 <= mask < model.get_input_embeddings().weight.shape[0]:
            raise ValueError(
                f"solospec_mask_token_id {mask} is no token of {type(model).__name__}."
            )
        # A field that only other families read would go unused.
        for name in sorted(FAMILY_FIELDS - family.config_defaults.keys()):
            if getattr(config, name) is not None:
                raise ValueError(f"{name} does not apply to {model.config.model_type}: unset it.")
        if config.solospec_init_adapter:
            # Also refuses an adapter without its weights or with options SoloSpec's LoRA lacks.
            _adapter_rank_alpha(config.solospec_init_adapter)

    def modify(self, config):
        """Add the drafter LoRA and match the served verifier's numerics.

        :meth:`check_convertible` has accepted the model and ``config``.
        """
        if config.solospec_init_adapter:
            # The adapter's rank and alpha win. They go into the config, which is stored with the
            # model, so that restoring rebuilds the same LoRA.
            rank, alpha = _adapter_rank_alpha(config.solospec_init_adapter)
            if (rank, alpha) != (config.solospec_lora_rank, config.solospec_lora_alpha):
                warn_rank_0(
                    f"solospec_init_adapter {config.solospec_init_adapter} has LoRA rank {rank} and "
                    f"alpha {alpha}, which replace solospec_lora_rank {config.solospec_lora_rank} "
                    f"and solospec_lora_alpha {config.solospec_lora_alpha}."
                )
            config.solospec_lora_rank, config.solospec_lora_alpha = rank, alpha
        family = family_of(self.config)
        # Unset fields of the family take its values, in the stored config too.
        for name, value in family.config_defaults.items():
            if getattr(config, name) is None:
                setattr(config, name, value)
        super().modify(config)
        self._solospec_family = family
        self._solospec_draft_weights = None
        self._solospec_graphs = None
        if self.solospec_draft_weight_quant:
            # Before the LoRA: its own layers stay exact.
            self._solospec_draft_weights = DraftWeights(
                self.get_decoder(), self.get_output_embeddings()
            )
        inject_lora(
            self,
            family.lora_target_modules,
            rank=self.solospec_lora_rank,
            alpha=self.solospec_lora_alpha,
        )
        if self.solospec_init_adapter:
            self.load_adapter_weights(self.solospec_init_adapter)
        if family.match_serving_numerics:
            family.match_serving_numerics(self)
        # At rest the model is the verifier.
        set_lora_enabled(self, False)

    def forward(self, input_ids=None, attention_mask=None, anchors=None, lengths=None, **kwargs):
        """The SoloSpec objective given ``anchors``, otherwise the verifier's forward.

        ``input_ids`` [B, S] holds B right-padded sequences of ``lengths`` [B] tokens (all S if
        ``lengths`` is None), and ``anchors`` [B, A] the sorted positions of their pass-0 windows,
        padded with -1, each with at least ``solospec_min_remaining`` tokens left in its sequence.
        The objective takes no other argument. Returns the ``loss`` and ``metrics`` of
        :meth:`_compute_loss`; the loss is a sum over (window, pass) units, which the trainer
        normalizes globally, and the metrics a vector of :func:`metric_names`.
        """
        # The family's patches of transformers' module-level code hold for this forward only.
        serving = self._solospec_family.serving_context
        with serving(self) if serving else nullcontext():
            if anchors is None:
                return super().forward(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
            if kwargs:
                raise ValueError(
                    f"The SoloSpec objective takes input_ids, anchors and lengths, not "
                    f"{', '.join(sorted(kwargs))}: drop them, or drop anchors for the verifier's "
                    "forward."
                )
            if attention_mask is not None:
                raise ValueError("SoloSpec takes the sequence lengths, not an attention mask.")
            windows = anchors >= 0
            if not windows.any():
                raise ValueError(
                    "SoloSpec batch without windows: DDP would wait for gradients it never gets."
                )
            if lengths is None:
                lengths = torch.full(
                    (input_ids.shape[0],), input_ids.shape[1], device=input_ids.device
                )
            # A later window would train a unit without targets or read past its sequence.
            latest = lengths.to(anchors.device) - self.solospec_min_remaining
            too_late = windows & (anchors > latest[:, None])
            if too_late.any():
                b = int(too_late.any(-1).nonzero()[0])
                raise ValueError(
                    f"Sequence {b} has {int(lengths[b])} tokens, so its anchors must be at most "
                    f"{int(latest[b])}: a window needs solospec_min_remaining "
                    f"({self.solospec_min_remaining}) rows left in the sequence."
                )
            try:
                loss, metrics = self._compute_loss(
                    input_ids,
                    anchors[windows],
                    windows.nonzero()[:, 0],
                    lengths.to(input_ids.device),
                )
            finally:
                # At rest the model is the verifier, also after a failed pass.
                set_lora_enabled(self, False)
            return ModelOutput(loss=loss, metrics=metrics)

    def _compute_loss(self, input_ids, anchors, sequence, lengths):
        """Run the multi-pass objective on the windows of a batch of sequences.

        Window ``w`` starts at ``anchors[w]`` of sequence ``sequence[w]``, the first
        ``lengths[sequence[w]]`` tokens of that row of ``input_ids`` [B, S]; windows come grouped
        by sequence, each sequence's sorted. One clean pass serves every window; the windows then
        draft and verify as one batch.

        Returns ``(loss, metrics)``: ``loss`` is the unnormalized sum of the per-(window, pass)
        losses and ``metrics`` the detached float64 vector of :func:`metric_names`. Whether the
        loss carries a graph follows the caller's grad mode. The LoRA is left as the last pass set
        it; :meth:`forward` turns it off.
        """
        anchors = anchors.to(input_ids.device)
        family = self._solospec_family
        set_lora_enabled(self, False)
        ctx = clean_pass(self, input_ids, anchors, family.recurrent, sequence, lengths)
        # After the clean pass, so that its FP32 head copy is not held during that pass. Every
        # pass's student logits save this one copy for backward instead of one each.
        to_logits = _fp32_logits_fn(self)
        to_draft_logits = to_logits
        if self._solospec_draft_weights is not None:
            to_draft_logits = _fp32_logits_fn(self, draft=True)

        passes = self.solospec_passes
        sums = torch.zeros(len(_SUMS), dtype=torch.float64, device=input_ids.device)
        pass_fields = sums.new_zeros(passes, len(_PASS_FIELDS))
        carry = None  # (ids [W, bl, k], probs [W, bl, k], use [W, bl]) for rows 1..bl-1
        loss = None
        for t in range(passes):
            seq_len = lengths[ctx.sequence]  # [W] length of each window's sequence
            # [W] block rows inside the sequence
            valid_rows = (seq_len - ctx.anchors).clamp(max=self.solospec_block_len)
            unit_loss, unit_tv, unit_ce, accepted, block = self._draft_pass(
                t, input_ids, seq_len, valid_rows, ctx, carry, to_logits, to_draft_logits
            )
            pass_loss = unit_loss.sum()
            loss = pass_loss if loss is None else loss + pass_loss
            # The accepted rows and the verifier's token after them, all inside the sequence.
            committed = accepted + 1
            pass_sums, pass_fields[t] = _pass_metrics(
                ctx.sequence, len(input_ids), unit_loss, unit_tv, unit_ce, accepted, committed
            )
            sums += pass_sums

            if t == passes - 1:
                break
            keep = (seq_len - ctx.anchors - committed) >= self.solospec_min_remaining
            if not keep.any():
                break
            ctx, carry = self._verify(ctx, block, valid_rows, committed, keep, seq_len, to_logits)

        return loss, torch.cat([sums, pass_fields.flatten()])

    def _draft_pass(
        self, t, input_ids, seq_len, valid_rows, ctx, carry, to_logits, to_draft_logits
    ):
        """Draft every window's block of pass ``t`` with the LoRA and score it against the verifier.

        Row 0 of a block holds the pending corpus token at the window's anchor, the other rows MASK
        or, where ``carry`` uses them, the soft rows of the last verify. ``seq_len`` [W] is the
        length of each window's sequence and ``valid_rows`` [W] its block rows inside it. Returns
        ``(unit_loss, unit_tv, unit_ce, accepted, block)``: each window's loss, TV and CE means and
        accepted rows [W], and the drafted block [W, block_len], the pending token and proposals.
        """
        bl = self.solospec_block_len
        s, sequence = ctx.anchors, ctx.sequence
        rows_k = torch.arange(1, bl, device=s.device)
        last = (seq_len - 1)[:, None]
        positions = s[:, None] + rows_k  # [W, bl-1] target positions
        valid = positions <= last
        targets = input_ids[sequence[:, None], torch.minimum(positions, last)]
        with torch.no_grad():
            teacher = to_logits(ctx.hidden[sequence[:, None], torch.minimum(positions - 1, last)])

        pending = input_ids[sequence, s]
        hidden = self._draft(ctx, pending, carry, valid_rows, graph_slot=t)
        # MASK is never proposed and gets no gradient; the teacher keeps its MASK logit.
        vocab = self.get_output_embeddings().weight.shape[0]
        mask_col = torch.arange(vocab, device=s.device) == self.solospec_mask_token_id
        logits = to_draft_logits(hidden[:, 1:]).masked_fill(mask_col, -1e4)
        with torch.no_grad():
            proposals = logits.argmax(-1)  # [W, bl-1]
            accepted = ((proposals == targets) & valid).long().cumprod(-1).sum(-1)  # [W]
            supervised = valid
            if self.solospec_loss_rows == "online":
                supervised = (rows_k[None, :] <= accepted[:, None] + 1) & valid
        main, unit_tv, unit_ce = _window_losses(
            logits,
            teacher,
            targets,
            supervised,
            out_k=self.solospec_out_k,
            temperature=self.solospec_temperature,
            objective=self.solospec_objective,
            tv_pos_decay=self.solospec_tv_pos_decay,
            ce_pos_decay=self.solospec_ce_pos_decay,
            pooled=self.solospec_pool_windows,
        )
        unit_loss = self.solospec_tv_weight * main + self.solospec_ce_weight * unit_ce  # [W]
        if self.solospec_anchor_weight:
            # Anchor terms: row 0 holds the pending token, which the verifier predicted.
            with torch.no_grad():
                anchor_teacher = to_logits(ctx.hidden[sequence, s - 1])
            anchor_student = to_draft_logits(hidden[:, 0]).masked_fill(mask_col, -1e4)
            anchor_tv, anchor_ce, _ = _tv_ce(
                anchor_student,
                anchor_teacher,
                pending,
                self.solospec_out_k,
                self.solospec_temperature,
            )
            unit_loss = unit_loss + self.solospec_anchor_weight * (anchor_tv + anchor_ce)
        return unit_loss, unit_tv, unit_ce, accepted, torch.cat([pending[:, None], proposals], 1)

    def _draft(self, ctx, pending, carry, valid_rows=None, graph_slot=None):
        """The draft pass of ``ctx``'s windows, LoRA on: final hidden states [W, block_len, hidden].

        Row 0 of a block holds the ``pending`` token [W], the other rows MASK or, where ``carry``
        uses them, its soft rows (see :meth:`_next_windows`). ``valid_rows`` [W] are each window's
        block rows inside its sequence, all of them if None.
        """
        embed = self.get_input_embeddings()
        ids = torch.full(
            (len(pending), self.solospec_block_len),
            self.solospec_mask_token_id,
            device=pending.device,
        )
        ids[:, 0] = pending
        rows = embed(ids)
        if carry is not None:
            carry_ids, carry_probs, use = carry
            rows = torch.where(use[..., None], _soft_rows(embed, carry_ids, carry_probs), rows)
        set_lora_enabled(self, True)
        with self._draft_mode():
            return draft_forward(self, ctx, rows, valid_rows=valid_rows, graph_slot=graph_slot)

    @torch.no_grad()
    def _verify_block(self, ctx, block, valid_rows=None, block_kv=None):
        """Verify the drafted ``block`` [W, block_len] with the LoRA off, causally from each anchor.

        Returns the final hidden states and the recurrent mixers' input rows by layer index;
        ``block_kv`` receives the attention layers' K/V of the block rows (see :func:`draft_forward`).
        """
        recurrent = self._solospec_family.recurrent
        mixers = recurrent_mixers(self, recurrent.attr) if recurrent else {}
        set_lora_enabled(self, False)
        return draft_forward(
            self,
            ctx,
            self.get_input_embeddings()(block),
            causal=True,
            valid_rows=valid_rows,
            graph_slot="verify",
            record=mixers,
            block_kv=block_kv,
        )

    @torch.no_grad()
    def _next_windows(self, ctx, logits, inputs, committed, last=None):
        """Each window's context and carry after it commits the first ``committed`` [W] block rows.

        ``logits`` [W, block_len, vocab] are the verify's FP32 logits, row r predicting position
        anchor + r + 1, and ``inputs`` its recurrent mixer inputs. The committed rows must be the
        verifier's own tokens, so the recurrent states advance over them; the attention K/V are the
        caller's. Next row j (position next anchor + j) carries the verify row that predicted it:
        its top-k tokens, with their probabilities at the training temperature renormalized without
        MASK. Row 0, the last verify row and rows past ``last`` [W], if given, stay MASK.
        """
        bl = self.solospec_block_len
        recurrent = self._solospec_family.recurrent
        logits = logits / self.solospec_temperature
        top_logits, top_ids = logits.topk(self.solospec_carry_topk, dim=-1)
        top_p = F.softmax(top_logits, -1) * (top_ids != self.solospec_mask_token_id)
        top_p = top_p / top_p.sum(-1, keepdim=True).clamp(min=1e-12)
        conv, states = ctx.conv, ctx.recurrent  # empty without recurrent layers
        if recurrent:
            mixers = recurrent_mixers(self, recurrent.attr)
            conv, states = recurrent.advance(mixers, ctx.conv, ctx.recurrent, inputs, committed)

        next_s = ctx.anchors + committed
        j = torch.arange(bl, device=next_s.device)
        src = committed[:, None] - 1 + j  # [W, bl]
        use = (src <= bl - 2) & (j >= 1)
        if last is not None:
            use = use & (next_s[:, None] + j <= last[:, None])
        src = src.clamp(max=bl - 1)
        # A verify row whose every candidate is MASK has nothing to carry: the row stays MASK.
        use &= (top_ids != self.solospec_mask_token_id).any(-1).gather(1, src)
        src = src[..., None].expand(-1, -1, top_ids.shape[-1])
        carry = (top_ids.gather(1, src), top_p.gather(1, src), use)
        return replace(ctx, anchors=next_s, conv=conv, recurrent=states), carry

    @torch.no_grad()
    def _verify(self, ctx, block, valid_rows, committed, keep, seq_len, to_logits):
        """Verify the drafted ``block`` with the LoRA off; return the next context and carry.

        The verifier reads the pending token and the proposals causally from the same anchor state;
        its rows give the next carry and, up to the accepted prefix (which is the corpus), the
        recurrent states at the next anchor, ``committed`` rows on. Only the windows to ``keep`` go
        on; they keep reading their sequences' clean hidden states and prefix K/V.
        """
        hidden, inputs = self._verify_block(ctx, block, valid_rows)
        ctx, carry = self._next_windows(ctx, to_logits(hidden), inputs, committed, last=seq_len - 1)
        idx = keep.nonzero().squeeze(-1)
        next_ctx = replace(
            ctx,
            anchors=ctx.anchors[idx],
            sequence=ctx.sequence[idx],
            conv={i: v[idx] for i, v in ctx.conv.items()},
            recurrent={i: v[idx] for i, v in ctx.recurrent.items()},
        )
        return next_ctx, tuple(c[idx] for c in carry)

    @contextmanager
    def _draft_mode(self):
        """The weights and expert routing of the draft pass, which the verifier does not share."""
        family = self._solospec_family
        with ExitStack() as stack:
            # Converting refused a family without the hook a set field needs.
            if self.solospec_draft_moe_topk:
                assert family.draft_topk is not None
                stack.enter_context(family.draft_topk(self, self.solospec_draft_moe_topk))
            if self.solospec_draft_moe_shared_topk:
                assert family.draft_shared_topk is not None
                k, block_len = self.solospec_draft_moe_shared_topk, self.solospec_block_len
                stack.enter_context(family.draft_shared_topk(self, k, block_len))
            if self._solospec_draft_weights is not None:
                stack.enter_context(self._solospec_draft_weights.active())
            yield

    def use_cuda_graphs(self, max_length: int):
        """Replay the draft and verify passes from CUDA graphs, for sequences of up to ``max_length``.

        Each pass captures its graphs on first use.
        """
        self._solospec_graphs = DraftGraphs(self, self.solospec_windows_per_seq, max_length)

    def load_adapter_weights(self, adapter_dir):
        """Load an adapter written by :meth:`save_adapter` into this model's LoRA, in place.

        Raises unless the adapter has this model's LoRA rank and alpha.
        """
        load_lora_weights(self, adapter_dir)

    def save_adapter(self, path):
        """Write the LoRA as a PEFT-format adapter, which :meth:`load_adapter_weights` reads."""
        save_lora_weights(
            self,
            path,
            self._solospec_family.lora_target_modules,
            self.solospec_lora_rank,
            self.solospec_lora_alpha,
        )
