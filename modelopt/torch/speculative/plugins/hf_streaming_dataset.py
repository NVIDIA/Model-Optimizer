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

"""Map-style datasets that fetch per-sample hidden states from a running inference server.

This is the streaming sibling of :class:`OfflineSupervisedDataset`: instead of
reading a pre-dumped ``.pt`` file in ``__getitem__``, it fetches the per-sample
hidden states from a live inference server over NIXL RDMA (a small HTTP sidecar
only carries the transfer metadata). It is a plain
``torch.utils.data.Dataset`` (map-style), so DDP sharding is handled the standard
way -- HF Trainer wraps it in a ``DistributedSampler`` and each rank's DataLoader
calls ``__getitem__`` only for that rank's indices. Each rank therefore fetches
**only its own shard** (no rank-0 funnel, no broadcast); aggregate read bandwidth
scales with the number of trainer ranks.

Fetch concurrency comes from the DataLoader's ``num_workers`` (each worker process
issues one blocking request at a time); there is no in-process producer thread.
Keep ``num_workers`` modest so the per-server in-flight request count
(``ranks-hitting-a-server x num_workers``) stays near the server's ``max_num_seqs``;
flooding a cold server can stall a worker past vLLM's execute-model timeout.

The base class :class:`StreamingDataset` owns the backend-/algorithm-agnostic
plumbing (tokenization, the resample-on-failure ``__getitem__`` loop, the
consecutive-failure circuit breaker, loss_mask alignment); subclasses override
:meth:`_fetch` (backend) and :meth:`_format` (algorithm).
"""

import base64
import inspect
import json
import os
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import TypedDict, cast

import httpx
import torch
from jinja2 import TemplateError, TemplateSyntaxError
from pydantic import BaseModel, ConfigDict, Field, field_validator
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase
from transformers.trainer_pt_utils import LabelSmoother

from modelopt.torch.utils import print_rank_0, warn_rank_0
from modelopt.torch.utils.loss_mask import get_loss_mask_recovery

__all__ = [
    "EagleFetchPayload",
    "EagleVllmStreamingConfig",
    "EagleVllmStreamingDataset",
    "MegatronEagleVllmStreamingDataset",
    "StreamingConfig",
    "StreamingDataset",
]

IGNORE_TOKEN_ID = LabelSmoother.ignore_index


def nixl_backends_from_env() -> list[str]:
    """NIXL backend list from ``NIXL_BACKENDS`` (comma-separated), defaulting to ``["UCX"]``.

    Shared by the trainer-side agent (here) and the producer-side connector
    (rdma_hidden_states_connector.py) so the two ALWAYS agree — they must use the same
    backend to hand off over RDMA. Default UCX (InfiniBand clusters like HSG/nrt); on AWS EFA
    set ``NIXL_BACKENDS=LIBFABRIC`` — UCX needs the EFA verbs driver (libefa-rdmav34.so) which
    the container lacks, so UCX RDMA dies there.
    """
    return os.environ.get("NIXL_BACKENDS", "UCX").split(",")


# Errors from ``_fetch`` that are genuinely transient (server overloaded / connection
# reset / timeout) and so count against the circuit breaker and trigger a resample.
# Anything else -- notably the ``RuntimeError`` raised on server token drift, or a
# programming/contract bug (``ValueError``/``KeyError``) -- is a real fault and
# propagates instead of being silently masked as a fetch miss.
_TRANSIENT_FETCH_ERRORS = (httpx.HTTPError, OSError)

# Per-row template variables must not change tokenization or the conversation.
_CHAT_TEMPLATE_RESERVED_KWARGS = (
    set(inspect.signature(PreTrainedTokenizerBase.apply_chat_template).parameters)
    - {"self", "kwargs"}
) | {"messages"}


class _ChatTemplateRenderingError(ValueError):
    pass


def _tokenize_with_loss_mask(
    tokenizer,
    conversations: list,
    answer_only_loss: bool,
    max_seq_len: int | None = None,
    template_kwargs: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize one conversation and derive its loss mask in the same call.

    Single ``apply_chat_template`` invocation so ``input_ids`` and ``loss_mask`` cannot
    drift. When ``answer_only_loss=True`` the chat template must carry ``{% generation %}``
    tags so the tokenizer can return ``assistant_masks``. When ``max_seq_len`` is set,
    truncation is delegated to the tokenizer so ids and assistant_masks are truncated
    in lockstep.

    ``assistant_masks`` requires a fast tokenizer (it needs ``char_to_token``). For
    tokenizers without it, the mask is rebuilt from token ids via a registered
    model-specific recovery (see ``modelopt.torch.utils.loss_mask``) if one matches.
    """
    recovery = None
    if answer_only_loss and not getattr(tokenizer, "is_fast", False):
        recovery = get_loss_mask_recovery(tokenizer)
    if answer_only_loss and recovery is None:
        # Fail loudly on a template without {% generation %} tags: transformers only
        # warns and returns an ALL-ZERO assistant mask, which trains every sample at
        # zero loss with no other symptom. (The regex matches the tag itself, not the
        # unrelated `add_generation_prompt` identifier most templates contain.)
        template_kwargs = dict(template_kwargs or {})
        template = (
            tokenizer.get_chat_template(
                chat_template=template_kwargs.get("chat_template"),
                tools=template_kwargs.get("tools"),
            )
            if getattr(tokenizer, "chat_template", None) or template_kwargs.get("chat_template")
            else ""
        )
        template_kwargs["chat_template"] = template
        if not re.search(r"\{%-?\s*generation\b", template):
            raise RuntimeError(
                "answer_only_loss=True needs assistant masks, but the tokenizer's chat "
                "template has no {% generation %} tags, so apply_chat_template would "
                "return an all-zero mask and training would silently run at zero loss. "
                "Pass a tagged template copy via data.chat_template (see "
                "tools/launcher/examples/MiniMaxAI/MiniMax-M3/m3_chat_template_generation.jinja "
                "for a worked example), register a loss-mask recovery "
                "(modelopt.torch.utils.loss_mask), or set answer_only_loss=false."
            )
        if not getattr(tokenizer, "is_fast", False):
            # A tagged template is not enough on a slow tokenizer: assistant-mask
            # alignment needs the fast tokenizer's char_to_token, so apply_chat_template
            # would fail downstream with an unrelated-looking error.
            raise RuntimeError(
                "answer_only_loss=True needs assistant masks, but the tokenizer is not a "
                "fast tokenizer, so apply_chat_template cannot align {% generation %} tags "
                "to tokens (char_to_token is unavailable). Use a fast tokenizer, register "
                "a loss-mask recovery (modelopt.torch.utils.loss_mask), or set "
                "answer_only_loss=false."
            )
    try:
        out = tokenizer.apply_chat_template(
            conversations,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            return_assistant_tokens_mask=answer_only_loss and recovery is None,
            add_generation_prompt=False,
            truncation=max_seq_len is not None,
            max_length=max_seq_len,
            **(template_kwargs or {}),
        )
    except TemplateSyntaxError:
        raise
    except (TemplateError, TypeError) as exc:
        raise _ChatTemplateRenderingError(type(exc).__name__) from exc
    input_ids = out["input_ids"]
    seq_len = input_ids.shape[-1]
    if not answer_only_loss:
        loss_mask = torch.ones(seq_len, dtype=torch.long)
    elif recovery is not None:
        loss_mask = recovery.compute(tokenizer, input_ids[0])
    else:
        mask = out["assistant_masks"]
        if not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, dtype=torch.long)
        loss_mask = mask.squeeze(0).to(torch.long)
    if loss_mask.shape[0] != seq_len:
        raise RuntimeError(
            f"loss_mask length {loss_mask.shape[0]} does not match input_ids length {seq_len}"
        )
    return input_ids, loss_mask


class StreamingConfig(BaseModel):
    """Static tuning knobs for :class:`StreamingDataset`.

    Bundles the rarely-changing settings (loss masking, HTTP timeout) so the dataset
    ctor takes only ``entries`` + ``tokenizer`` + this config.
    """

    model_config = ConfigDict(extra="forbid")

    answer_only_loss: bool = False
    request_timeout: float = Field(default=600.0, gt=0)
    # Token-level cap applied during tokenization (right-truncation). Must hold
    # ``max_seq_len <= vllm.max_model_len``. ``None`` disables truncation.
    max_seq_len: int | None = None
    # Circuit breaker: raise after this many consecutive _fetch failures (per worker
    # process) so a dead server doesn't silently resample the whole corpus.
    fail_after_consecutive_skips: int = Field(default=16, ge=1)


class StreamingDataset(Dataset):
    """Base class: map-style dataset that streams per-sample hidden states from a server.

    Backend- and algorithm-agnostic; subclasses implement :meth:`_fetch` (backend) and
    :meth:`_format` (algorithm). The dict shape exchanged between them is the
    algorithm-level contract, declared as a ``TypedDict`` in :attr:`fetch_payload_cls`
    and validated against the actual ``_fetch`` output on every sample.

    ``__getitem__`` must always return a valid sample for the sampler's index, so it
    resamples forward through the corpus on an unfit entry or a fetch failure rather
    than skipping (a skip would shrink the batch and desync DDP).
    """

    config_cls: type[StreamingConfig] = StreamingConfig
    # Algorithm subclasses set this to a TypedDict declaring the keys their _format
    # reads from the _fetch output. When set, base class validates _fetch's return
    # value carries all required keys (fail-loud on the first sample).
    fetch_payload_cls: type | None = None

    def __init__(
        self,
        entries: Iterable[dict],
        tokenizer,
        config: StreamingConfig | None = None,
    ):
        """Hold the full corpus; fetch lazily, per index, in ``__getitem__``.

        DDP sharding is handled by HF Trainer's ``DistributedSampler``: each rank's
        DataLoader requests only its own indices, so each rank fetches only its
        shard. The corpus order is left as given -- the sampler shuffles indices
        (seeded by ``training_args.seed``), so no shuffle is needed here.

        Args:
            entries: Untokenized per-sample dicts from the input jsonl. Schema is
                subclass-defined (see :meth:`_tokenize_entry`); passed to :meth:`_fetch`.
                A sized, indexable source (e.g. an Arrow-backed ``datasets.Dataset``) is
                kept as is, so its rows stay memory-mapped; any other iterable is
                materialized into a list.
            tokenizer: HF tokenizer; used for client-side tokenization and the
                server/client loss-mask alignment in :meth:`_fetch`.
            config: Tuning knobs (timeout, answer_only_loss, ...); defaults to
                ``self.config_cls()``. See :class:`StreamingConfig`.
        """
        self.tokenizer = tokenizer
        self.config = config if config is not None else self.config_cls()
        # Keep an indexable source (e.g. an Arrow-backed datasets.Dataset) as is: list()
        # would copy every row into each rank, and each forked worker would copy it again.
        if hasattr(entries, "__len__") and hasattr(entries, "__getitem__"):
            self.entries = cast("Sequence[dict]", entries)
        else:
            self.entries = list(entries)
        if len(self.entries) == 0:
            raise ValueError("entries is empty")
        # Per-process consecutive-failure counter for the circuit breaker. Reset to 0
        # on every successful fetch; tripped only by fetch failures (not unfit entries).
        self._consecutive_fail = 0
        self._warned_unfit_reasons: set[str] = set()
        print_rank_0(f"[{type(self).__name__}] map-style dataset over {len(self.entries)} entries")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Tokenize -> fetch -> format the sample at ``idx``, resampling on miss.

        Always returns a valid sample. An unfit entry (tokenization yields nothing) or
        a fetch failure causes a forward probe to the next index; fetch failures bump
        the circuit breaker, which raises once ``fail_after_consecutive_skips`` is hit.
        """
        n = len(self.entries)
        for offset in range(n):
            entry = self.entries[(idx + offset) % n]
            sample = self._tokenize_entry(entry)
            if sample is None:
                continue  # entry unfit pre-fetch; server not at fault, try the next one
            try:
                fetched = self._fetch(sample)
            except _TRANSIENT_FETCH_ERRORS as e:
                # Transport/IO miss: count against the circuit breaker and resample.
                # Contract violations and bugs are not caught here -- they propagate.
                warn_rank_0(f"[streaming] fetch error for {sample['cid']}: {e!r}")
                fetched = None
            if fetched is None:
                self._consecutive_fail += 1
                if self._consecutive_fail >= self.config.fail_after_consecutive_skips:
                    raise RuntimeError(
                        f"{self._consecutive_fail} consecutive _fetch failures in "
                        f"{type(self).__name__}; server likely down."
                    )
                continue  # resample forward
            self._consecutive_fail = 0
            if self.fetch_payload_cls is not None:
                # ``__required_keys__`` is a TypedDict runtime attribute mypy doesn't
                # track on ``type``; the assignment site guarantees it's a TypedDict.
                required: frozenset[str] = self.fetch_payload_cls.__required_keys__  # type: ignore[attr-defined]
                missing = required - set(fetched)
                if missing:
                    raise RuntimeError(
                        f"{type(self).__name__}._fetch missing required keys {missing}; "
                        f"{self.fetch_payload_cls.__name__} requires "
                        f"{set(required)}, got {set(fetched)}"
                    )
            return self._format(fetched)
        raise RuntimeError(
            f"{type(self).__name__}: no fetchable sample found in the entire corpus "
            f"({n} entries) starting at index {idx}."
        )

    def _tokenize_entry(self, entry: dict) -> dict | None:
        """Tokenize a single entry.

        Returns ``None`` for missing IDs/conversations, malformed serialized fields, or when
        right-truncation to ``max_seq_len`` drops the entire supervised span
        (``answer_only_loss`` mode with the assistant turn at the tail).
        """
        cid = entry.get("conversation_id") or entry.get("uuid")
        # Prefer ``conversations``, fall back to ``messages`` (the documented default format;
        # see examples README). The order matters: some corpora (e.g. Spec-Decoding-Dataset-v2)
        # carry a degenerate user-only ``messages`` stub (no assistant turn) alongside the real
        # dialogue in ``conversations`` — preferring ``conversations`` picks the real dialogue
        # there, while a ``messages``-only corpus still works via the fallback.
        try:
            for key in ("conversations", "messages"):
                convs = entry.get(key)
                if isinstance(convs, str) and convs:
                    convs = json.loads(convs)
                if convs:
                    break
            template_kwargs = entry.get("chat_template_kwargs")
            if template_kwargs is None or template_kwargs == "":
                template_kwargs = {}
            if isinstance(template_kwargs, str):
                template_kwargs = json.loads(template_kwargs)
            if not isinstance(template_kwargs, Mapping) or any(
                not isinstance(key, str) for key in template_kwargs
            ):
                self._warn_unfit(cid, "chat_template_kwargs must be an object")
                return None
            if _CHAT_TEMPLATE_RESERVED_KWARGS.intersection(template_kwargs):
                self._warn_unfit(cid, "chat_template_kwargs contains a tokenizer argument")
                return None
            template_kwargs = dict(template_kwargs)
            for key in ("tools", "reasoning_effort", "builtin_tools", "model_identity"):
                value = entry.get(key)
                if value is None or value == "":
                    continue
                if template_kwargs.get(key) is not None and template_kwargs[key] != "":
                    self._warn_unfit(cid, f"duplicate template argument: {key}")
                    return None
                template_kwargs[key] = value
            for key in ("tools", "builtin_tools"):
                value = template_kwargs.get(key)
                if value is None or value == "":
                    template_kwargs.pop(key, None)
                elif isinstance(value, str):
                    template_kwargs[key] = json.loads(value)
        except json.JSONDecodeError:
            self._warn_unfit(cid, "malformed JSON in conversation or template inputs")
            return None
        if cid is None or not convs or not isinstance(convs, list):
            self._warn_unfit(cid, "missing conversation ID or nonempty conversation list")
            return None
        if any(
            not isinstance(message, dict)
            or (message.get("role") != "assistant" and message.get("content") is None)
            for message in convs
        ):
            self._warn_unfit(cid, "non-object message or non-assistant message without content")
            return None
        for key, item_type in (("tools", dict), ("builtin_tools", str)):
            value = template_kwargs.get(key)
            if value is not None and not (
                isinstance(value, list) and all(isinstance(item, item_type) for item in value)
            ):
                self._warn_unfit(cid, f"{key} must be a list of {item_type.__name__}")
                return None
        for key in ("reasoning_effort", "model_identity"):
            value = template_kwargs.get(key)
            if value is None or value == "":
                template_kwargs.pop(key, None)
            elif not isinstance(value, str):
                self._warn_unfit(cid, f"{key} must be a string")
                return None
        try:
            input_ids, loss_mask = _tokenize_with_loss_mask(
                self.tokenizer,
                convs,
                self.config.answer_only_loss,
                max_seq_len=self.config.max_seq_len,
                template_kwargs=template_kwargs,
            )
        except _ChatTemplateRenderingError as exc:
            self._warn_unfit(cid, f"chat template rendering failed ({exc})")
            return None
        if int(loss_mask.sum()) == 0:
            self._warn_unfit(cid, "no supervised tokens after tokenization")
            return None
        return {
            "cid": str(cid),
            "token_ids": input_ids.squeeze(0).tolist(),
            "loss_mask": loss_mask,
        }

    def _warn_unfit(self, cid: object, reason: str) -> None:
        if reason not in self._warned_unfit_reasons:
            self._warned_unfit_reasons.add(reason)
            warn_rank_0(f"[streaming] skipping row {cid!r}: {reason}; further warnings suppressed")

    def _fetch(self, sample: dict) -> dict | None:
        """Backend hook: send the request and decode the server's response.

        Override in subclass. Synchronous (called from a DataLoader worker). Any
        scratch resources (per-request files, mmap'd buffers) must be released before
        returning.

        Args:
            sample: :meth:`_tokenize_entry` output:
                ``{"cid": str, "token_ids": list[int], "loss_mask": LongTensor[seq]}``.

        Returns:
            Dict carrying at least the keys declared by :attr:`fetch_payload_cls`,
            or ``None`` to skip this sample (counts toward the circuit breaker).
        """
        raise NotImplementedError("Subclasses must implement _fetch")

    def _format(self, fetched: dict) -> dict[str, torch.Tensor]:
        """Algorithm hook: shape the fetched dict into the trainer's per-sample batch.

        Override in subclass.

        Args:
            fetched: :meth:`_fetch` output; the keys declared by
                :attr:`fetch_payload_cls` are guaranteed to be present.

        Returns:
            Tensor dict consumed directly by the trainer's ``model.forward(**batch)``.
        """
        raise NotImplementedError("Subclasses must implement _format")


class EagleFetchPayload(TypedDict):
    """The dict shape every Eagle backend must produce in :meth:`_fetch`.

    Fields:
        token_ids:     ``LongTensor`` of shape ``(seq,)`` — what the server tokenized.
        hidden_states: tensor of shape ``(seq, n_captured_layers, hidden)``.
        loss_mask:     ``LongTensor`` of shape ``(seq,)``, aligned to ``token_ids``.
    """

    token_ids: torch.Tensor
    hidden_states: torch.Tensor
    loss_mask: torch.Tensor


class EagleVllmStreamingConfig(StreamingConfig):
    """Adds vLLM endpoint info on top of :class:`StreamingConfig`."""

    # One or more vLLM endpoints; fetches round-robin across them so a single fetcher
    # can spread load over several server replicas. Accepts a list or a single
    # (optionally comma-separated) string.
    server_urls: list[str]
    model: str
    # Required here (the base field is optional): the RDMA recv buffer is pre-sized and
    # registered once from max_seq_len, so it must be known before the first fetch.
    max_seq_len: int = Field(gt=0)
    # vLLM captures the residual stream BEFORE the final norm, so the trainer must re-apply it
    # before lm_head (see HFDFlashModel.forward). Set False for a post-norm producer.
    base_hidden_prenorm: bool = True
    # Whether the LAST captured plane doubles as both the final aux feature and the base
    # (KD/distillation-target) hidden. Normally they are distinct: the draft's aux layers
    # sit below the base's last layer, so the producer captures ``aux + [final]`` and the
    # trainer peels the extra plane off. A draft whose top aux id already IS the base's
    # final layer (e.g.
    # nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16-DSpark, aux ids [2,6,20,30,42,52]
    # on a 52-layer base) cannot supply a distinct extra id — vLLM captures each layer at
    # most once — so the final plane is reused for both roles.
    final_aux_is_base_hidden: bool = False

    @field_validator("server_urls", mode="before")
    @classmethod
    def _normalize_urls(cls, v):
        if isinstance(v, str):
            v = v.split(",")
        urls = [u.strip().rstrip("/") for u in v if u and str(u).strip()]
        if not urls:
            raise ValueError("server_urls must contain at least one non-empty URL")
        return urls


class EagleVllmStreamingDataset(StreamingDataset):
    """Eagle (algorithm) x vLLM (backend).

    Talks to a ``vllm serve`` instance configured with the ``RdmaHiddenStatesConnector``
    KV-transfer connector: the server captures the hidden states into a pre-registered
    pinned pool and returns a per-request id via ``kv_transfer_params.hs_req_id``; this
    dataset pulls the captured layers straight from the server's pool over NIXL RDMA (no
    disk round-trip), keyed by that id through the connector's HTTP sidecar. Expects vLLM
    to capture ``aux_layers + [final_layer]`` along ``hidden_states.shape[1]``.
    """

    config_cls = EagleVllmStreamingConfig
    fetch_payload_cls = EagleFetchPayload

    def __init__(
        self,
        entries: Iterable[dict],
        tokenizer,
        config: EagleVllmStreamingConfig,
    ):
        """Same as the base; ``config`` must include ``server_urls`` and ``model``."""
        super().__init__(entries=entries, tokenizer=tokenizer, config=config)
        self.config: EagleVllmStreamingConfig = config

    def _next_url(self) -> str:
        """Round-robin the next server URL (per-process cursor)."""
        urls = self.config.server_urls
        url = urls[self._rr % len(urls)]
        self._rr += 1
        return url

    # ---- per-worker NIXL agent + one-time remote-agent registration ----
    def _rdma(self):
        pid = os.getpid()
        if getattr(self, "_nixl_pid", None) != pid:
            from nixl._api import nixl_agent, nixl_agent_config

            _backends = nixl_backends_from_env()
            self._nixl = nixl_agent(f"hs-trainer-{pid}", nixl_agent_config(backends=_backends))
            self._nixl_pid = pid
            self._remote_agents: dict = {}
            self._recv = None
            self._recv_reg = None  # NIXL registration handle for self._recv
            _wi = torch.utils.data.get_worker_info()
            self._rr = int(os.environ.get("RANK", "0")) * (_wi.num_workers if _wi else 1) + (
                _wi.id if _wi else 0
            )
            self._http_rdma = httpx.Client(
                timeout=httpx.Timeout(self.config.request_timeout, connect=10.0)
            )
        return self._nixl

    def _remote(self, host, port):
        endpoint = (host, port)
        if endpoint not in self._remote_agents:
            meta = self._http_rdma.get(f"http://{host}:{port}/meta")
            meta.raise_for_status()
            m = meta.json()["agent_metadata"]
            self._remote_agents[endpoint] = self._nixl.add_remote_agent(base64.b64decode(m))
        return self._remote_agents[endpoint]

    def _fetch(self, sample: dict) -> EagleFetchPayload | None:
        """Fetch one sample's hidden states from the server over NIXL RDMA.

        POST the pre-tokenized prompt (``max_tokens=1``) to get the connector's
        ``hs_req_id``, poll the sidecar ``/desc`` for the transfer descriptor, then
        RDMA-READ the captured slot straight into a per-worker recv buffer -- no disk
        round-trip. Same server/client token-drift + loss-mask contract as the rest of
        the Eagle backends (fail loud on drift; pad the optional decode-step position).
        """
        agent = self._rdma()
        url = self._next_url()
        host = url.split("://", 1)[-1].split(":")[0]
        r = self._http_rdma.post(
            f"{url}/v1/completions",
            json={
                "model": self.config.model,
                "prompt": sample["token_ids"],
                "max_tokens": 1,
                "temperature": 0,
            },
        )
        r.raise_for_status()
        kv = r.json().get("kv_transfer_params") or {}
        # Fail loud on undersized pool slots: if the serve connector's max_tokens is below our
        # max_seq_len, long prompts overflow the slot and the producer silently skips capture,
        # so /desc never readies and the fetch would hang. Surface it as a clear error instead.
        conn_max_tokens = kv.get("hs_max_tokens")
        if conn_max_tokens is not None and conn_max_tokens < self.config.max_seq_len:
            raise RuntimeError(
                f"serve connector max_tokens={conn_max_tokens} < trainer max_seq_len="
                f"{self.config.max_seq_len}: prompts longer than {conn_max_tokens} tokens would "
                "be silently dropped (capture skipped) and the fetch would hang. Raise "
                "HS_MAX_TOKENS to >= max_seq_len, or unset it to auto-size from max_model_len."
            )
        rid = kv.get("hs_req_id")
        if rid is None:
            warn_rank_0(f"[streaming] no hs_req_id for {sample['cid']}")
            return None
        # The connector advertises its sidecar port per request (one source of truth);
        # fall back to the env var only if an older server omits it.
        port = int(str(kv.get("hs_sidecar_port") or os.environ.get("HS_SIDECAR_PORT", "18999")))
        remote = self._remote(host, port)
        desc = None
        deadline = time.time() + self.config.request_timeout
        while time.time() < deadline:
            rr = self._http_rdma.get(f"http://{host}:{port}/desc", params={"req_id": rid})
            if rr.status_code == 200 and rr.json().get("ready"):
                desc = rr.json()
                break
            time.sleep(0.002)
        if desc is None:
            warn_rank_0(f"[streaming] rdma desc timeout for {sample['cid']}")
            return None
        shape = tuple(desc["hs_shape"])
        dtype = getattr(torch, desc["hs_dtype"])
        feat = shape[1:]
        maxtok = self.config.max_seq_len
        if shape[0] > maxtok:
            # The server captured more tokens than the recv buffer holds (its connector
            # max_tokens > our max_seq_len). Reading would silently truncate the slice;
            # fail loud so the size mismatch is configured away, not trained on.
            raise RuntimeError(
                f"server returned {shape[0]} tokens > max_seq_len={maxtok} for "
                f"{sample['cid']}; set max_seq_len >= the serve connector's max_tokens"
            )
        if self._recv is None or self._recv.dtype != dtype or tuple(self._recv.shape[1:]) != feat:
            # plain (pageable) host tensor: NIXL/ibv_reg_mr pins the pages itself.
            # Do NOT call .pin_memory() here — dataloader workers are forked and have no
            # valid CUDA context (cudaHostAlloc -> CUDA initialization error).
            if self._recv_reg is not None:
                agent.deregister_memory(self._recv_reg)  # release the prior pin on reshape
            self._recv = torch.empty((maxtok, *feat), dtype=dtype)
            self._recv_reg = agent.register_memory([self._recv])
        view = self._recv[: shape[0]]
        ldescs = agent.get_xfer_descs([view])
        rdescs = agent.deserialize_descs(base64.b64decode(desc["hs_descs"]))
        h = agent.initialize_xfer("READ", ldescs, rdescs, remote)
        agent.transfer(h)
        # Bound the completion poll: a dead/stuck remote agent must not hang this worker
        # forever (a single hung fetch stalls its DataLoader and, in DDP, the whole world).
        xfer_deadline = time.time() + self.config.request_timeout
        while True:
            st = agent.check_xfer_state(h)
            if st == "DONE":
                break
            if st == "ERR":
                agent.release_xfer_handle(h)
                warn_rank_0(f"[streaming] rdma xfer ERR for {sample['cid']}")
                return None
            if time.time() >= xfer_deadline:
                agent.release_xfer_handle(h)
                warn_rank_0(f"[streaming] rdma xfer timeout for {sample['cid']}")
                return None
            time.sleep(0.0002)
        agent.release_xfer_handle(h)
        hidden_states = view.clone()  # copy out before /done so the gen check brackets the read
        # An HTTP failure goes through the existing fetch retry policy.
        done = self._http_rdma.get(f"http://{host}:{port}/done", params={"req_id": rid})
        done.raise_for_status()
        if not done.json()["valid"]:
            warn_rank_0(f"[streaming] slot lapped mid-read for {sample['cid']}; resampling")
            return None
        token_ids = torch.tensor(desc["token_ids"], dtype=torch.long)
        client_ids = torch.as_tensor(sample["token_ids"], dtype=token_ids.dtype)
        n = client_ids.shape[0]
        if token_ids.shape[0] not in (n, n + 1) or not torch.equal(token_ids[:n], client_ids):
            raise RuntimeError(
                f"server token_ids drift for {sample['cid']}: client_len={n}, "
                f"server_len={token_ids.shape[0]}"
            )
        loss_mask = self._align_loss_mask(sample["loss_mask"], token_ids.shape[0])
        return {"token_ids": token_ids, "hidden_states": hidden_states, "loss_mask": loss_mask}

    @staticmethod
    def _align_loss_mask(loss_mask: torch.Tensor, n: int) -> torch.Tensor:
        """Trim or right-pad ``loss_mask`` to length ``n``.

        Caller guarantees the server-side token sequence is a strict prefix of
        the client-side sequence (or the same length), so the only realignment
        ever needed is at the tail — pad the optional decode-step position
        with 0 (no client-side label).
        """
        if loss_mask.shape[0] > n:
            return loss_mask[:n]
        if loss_mask.shape[0] < n:
            pad = torch.zeros(n - loss_mask.shape[0], dtype=loss_mask.dtype)
            return torch.cat([loss_mask, pad], dim=0)
        return loss_mask

    def _split_hidden_states(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The last plane is always the base (KD-target) hidden. It is normally an extra
        # plane on top of the aux features; when the draft's top aux layer already is the
        # base's final layer the producer cannot emit a distinct extra plane, so the same
        # plane serves both roles (see ``final_aux_is_base_hidden``).
        aux_planes = (
            hidden_states if self.config.final_aux_is_base_hidden else hidden_states[:, :-1, :]
        )
        return hidden_states[:, -1, :], aux_planes

    def _format(self, fetched: EagleFetchPayload) -> dict[str, torch.Tensor]:
        base_model_hidden_states, aux_planes = self._split_hidden_states(fetched["hidden_states"])
        aux_hidden_states = aux_planes.flatten(1)

        input_ids = fetched["token_ids"].to(torch.int64)
        labels = torch.full_like(input_ids, IGNORE_TOKEN_ID)
        labels[..., :-1] = input_ids[..., 1:]

        return {
            "input_ids": input_ids,
            "base_model_hidden_states": base_model_hidden_states,
            "aux_hidden_states": aux_hidden_states,
            "attention_mask": torch.ones_like(input_ids),
            "loss_mask": fetched["loss_mask"],
            "labels": labels,
            "base_hidden_prenorm": self.config.base_hidden_prenorm,
        }


class MegatronEagleVllmStreamingDataset(EagleVllmStreamingDataset):
    """Stream BF16 features in the layout used by Megatron-LM EAGLE finetuning.

    Token IDs and the unshifted supervision mask have ``max_seq_len + 1`` entries.
    Megatron builds next-token labels from these, so both feature tensors have only
    ``max_seq_len`` rows. All padding is excluded from supervision.
    """

    def _tokenize_entry(self, entry: dict) -> dict | None:
        sample = super()._tokenize_entry(entry)
        if sample is not None and not sample["loss_mask"][1:].any():
            self._warn_unfit(sample["cid"], "no supervised next-token labels")
            return None
        return sample

    def _format(self, fetched: EagleFetchPayload) -> dict[str, torch.Tensor]:
        seq_length = self.config.max_seq_len
        token_ids = fetched["token_ids"][: seq_length + 1].to(torch.int64)
        hidden_states, aux_planes = self._split_hidden_states(fetched["hidden_states"][:seq_length])
        if hidden_states.shape[0] != min(token_ids.numel(), seq_length):
            raise ValueError("Streamed hidden states and token IDs are not aligned")
        if hidden_states.dtype != torch.bfloat16 or not aux_planes.shape[1]:
            raise ValueError("Megatron EAGLE streaming requires BF16 base and auxiliary features")
        if self.tokenizer.eos_token_id is None:
            raise ValueError("Megatron EAGLE streaming requires a tokenizer with eos_token_id")

        token_padding = seq_length + 1 - token_ids.numel()
        feature_padding = seq_length - hidden_states.shape[0]
        if feature_padding:
            aux_planes = torch.nn.functional.pad(aux_planes, (0, 0, 0, 0, 0, feature_padding))
            hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, feature_padding))
        else:
            # Detach from the multi-plane capture tensor so queued batches release its storage.
            hidden_states = hidden_states.clone()
        return {
            "input_ids": torch.nn.functional.pad(
                token_ids, (0, token_padding), value=self.tokenizer.eos_token_id
            ),
            "loss_mask": torch.nn.functional.pad(
                fetched["loss_mask"][: seq_length + 1].long(), (0, token_padding)
            ),
            "aux_hidden_states": aux_planes.flatten(1),
            "hidden_states": hidden_states,
        }
