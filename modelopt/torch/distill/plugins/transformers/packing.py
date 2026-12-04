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

"""Document-isolated forwards for recurrent, pooled and custom HF architectures."""

from itertools import pairwise

import torch

from ..._bypass_capture import _valid_token_mask

__all__ = ["batch_documents", "document_batches", "empty_document_batch"]


def batch_documents(documents, token_budget, *, max_documents=8):
    """Coalesce independent text rows without exceeding the original packed token budget."""
    supported = {
        "input_ids",
        "position_ids",
        "attention_mask",
        "valid_mask",
        "_packed_seq_ids",
        "labels",
        "loss_mask",
        "sample_ids",
        "document_ids",
    }
    if any(
        set(document) - supported
        or any(not isinstance(value, torch.Tensor) for value in document.values())
        or (document.get("attention_mask") is not None and document["attention_mask"].ndim != 2)
        for document in documents
    ):
        return documents
    result, group, width = [], [], 0

    def flush():
        if len(group) == 1:
            result.append(group[0])
            return
        batch = {}
        for key in group[0]:
            values = [document[key] for document in group]
            axis = 1 if key == "position_ids" and values[0].ndim == 3 else 0
            if key not in ("sample_ids", "document_ids") or values[0].ndim > 1:
                fill = -100 if key == "labels" else 0
                values = [
                    torch.nn.functional.pad(value, (0, width - value.shape[-1]), value=fill)
                    for value in values
                ]
            batch[key] = torch.cat(values, dim=axis)
        attention = batch.get("attention_mask")
        lengths = batch["input_ids"].new_tensor(
            [document["input_ids"].shape[-1] for document in group]
        )
        # The MSE target mask can omit prompt tokens that remain attention context.
        context = torch.arange(width, device=lengths.device)[None, :] < lengths[:, None]
        batch["attention_mask"] = context & (attention.bool() if attention is not None else True)
        result.append(batch)

    for document in documents:
        next_width = max(width, document["input_ids"].shape[-1])
        if group and (
            len(group) >= max_documents
            or next_width * (len(group) + 1) > token_budget
            or set(document) != set(group[0])
        ):
            flush()
            group, width = [], 0
        group.append(document)
        width = max(width, document["input_ids"].shape[-1])
    if group:
        flush()
    return result


def document_batches(batch):
    """Split compact packed text into independent documents, keeping token weights."""
    documents = batch.get("_packed_seq_ids")
    if documents is None:
        return [batch]
    tokens = batch.get("input_ids")
    if not isinstance(documents, torch.Tensor) or not isinstance(tokens, torch.Tensor):
        raise ValueError("Document-isolated packing requires tensor input_ids and document IDs.")
    if documents.ndim != 2 or documents.shape != tokens.shape:
        raise ValueError("Packed document IDs must be nonnegative and match token IDs.")
    # Span control flow is host-owned: transfer only the compact IDs once, not one
    # synchronizing scalar per document on the activation device.
    identities = documents.detach().cpu()
    if bool((identities < 0).any()):
        raise ValueError("Packed document IDs must be nonnegative and match token IDs.")
    if bool(identities.eq(1).all()):
        return [batch]
    for key in ("pixel_values", "pixel_values_videos", "input_features", "audio_values"):
        if batch.get(key) is not None:
            raise ValueError(
                "Packed multimodal payloads require a family-owned document_batches implementation."
            )
    batch_size, length = tokens.shape
    result = []
    for row in range(batch_size):
        ids = identities[row]
        boundaries = [0, *(ids[1:] != ids[:-1]).nonzero().flatten().add(1).tolist(), length]
        seen = set()
        for start, end in pairwise(boundaries):
            identity = int(ids[start])
            if identity == 0:
                continue
            if identity in seen:
                raise ValueError("Each packed document must occupy one contiguous token span.")
            seen.add(identity)
            document = {}
            for key, value in batch.items():
                if key == "attention_mask" and isinstance(value, torch.Tensor) and value.ndim == 4:
                    if (
                        value.shape[0] not in (1, batch_size)
                        or value.shape[-2] not in (1, length)
                        or value.shape[-1] != length
                    ):
                        raise ValueError(
                            "Packed 4D masks must broadcast over the batch and query axes."
                        )
                    mask_row = row if value.shape[0] == batch_size else 0
                    query = slice(None) if value.shape[-2] == 1 else slice(start, end)
                    value = value[mask_row : mask_row + 1, :, query, start:end]
                elif (
                    key == "position_ids"
                    and isinstance(value, torch.Tensor)
                    and value.ndim in (2, 3)
                    and value.shape[-2] in (1, batch_size)
                    and value.shape[-1] == length
                ):
                    # [batch|1, sequence] or [RoPE axes, batch|1, sequence]; singleton rows broadcast.
                    position_row = row if value.shape[-2] == batch_size else 0
                    value = value[..., position_row : position_row + 1, start:end]
                elif (
                    isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == batch_size
                ):
                    if value.ndim >= 2 and value.shape[1] == length:
                        value = value[row : row + 1, start:end]
                    else:
                        value = value[row : row + 1]
                document[key] = value
            document["_packed_seq_ids"] = torch.ones_like(tokens[row : row + 1, start:end])
            if document.get("valid_mask") is None and document.get("loss_mask") is None:
                attention = document.get("attention_mask")
                # A 4D mask describes attention edges. The document IDs define
                # its real tokens unless the caller supplies explicit validity.
                if attention is None or (
                    isinstance(attention, torch.Tensor) and attention.ndim == 4
                ):
                    document["valid_mask"] = document["_packed_seq_ids"].bool()
                else:
                    document["valid_mask"] = attention
            result.append(document)
    return result


def empty_document_batch(batch):
    """Reuse a forwardable document with no valid loss targets for a padding slot."""
    # A vision placeholder, mRoPE position or recurrent context cannot be replaced
    # by an arbitrary first token. Preserve the document's complete forward inputs.
    document = dict(batch)
    attention = batch.get("attention_mask")
    # A filler has no loss targets. Preserve contextual 4D edges even when an
    # empty packed lane has no split document from which to inherit validity.
    contextual_only = (
        batch.get("valid_mask") is None
        and batch.get("loss_mask") is None
        and isinstance(attention, torch.Tensor)
        and attention.ndim == 4
    )
    mask = None if contextual_only else _valid_token_mask(batch)
    if mask is None:
        tokens = batch.get("input_ids")
        if tokens is None:
            tokens = batch["inputs_embeds"]
        mask = torch.empty(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
    document["valid_mask"] = torch.zeros_like(mask, dtype=torch.bool)
    if document.get("loss_mask") is not None:
        document["loss_mask"] = torch.zeros_like(document["loss_mask"], dtype=torch.bool)
    return document
