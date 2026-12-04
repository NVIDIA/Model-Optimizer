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

"""Collective diagnostics reject local preparation failures before model collectives."""

from contextlib import ExitStack, nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from _test_utils.torch.distributed.utils import bounded_collectives
from torch.distributed.device_mesh import init_device_mesh


def _diagnostic_preparation_worker(rank, size, failure):
    # These optional HF-backed imports follow the test's stable5.23 admission in each worker.
    from examples.bypass import evaluate as diagnostics
    from modelopt.torch.distill.plugins.transformers import TransformersBypassAdapter

    mesh = init_device_mesh("cpu", (size,), mesh_dim_names=("dp",))
    seen = []
    success = failure in ("packed_4d", "empty_4d")

    class CollectiveModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scores = torch.nn.Parameter(torch.tensor([0.0, 1.0]))
            if failure in ("capture_count", "projection", "token_chunk"):
                self.config = SimpleNamespace(model_type="llama")
                self.head = torch.nn.Linear(2, 2)

        def get_output_embeddings(self):
            if rank == 1 and failure == "projection":
                raise RuntimeError("Simulated diagnostic projection resolution failure")
            return getattr(self, "head", None)

        def forward(self, input_ids, attention_mask=None):
            seen.append(tuple(input_ids.shape))
            dist.all_reduce(torch.ones(1), group=forward_group)
            values = self.scores.expand(*input_ids.shape, 2)
            if failure in ("capture_count", "token_chunk"):
                if rank == 1 and failure == "capture_count":
                    self.head(values)
                return self.head(values)
            return values

    with ExitStack() as resources:
        forward_group = dist.new_group(timeout=timedelta(seconds=10))
        resources.callback(dist.destroy_process_group, forward_group)
        model = CollectiveModel().train()
        adapter = TransformersBypassAdapter(mesh)
        adapter.context.process_group = forward_group
        adapter.parallelize(model)
        batch = {
            "input_ids": torch.ones(1, 4, dtype=torch.long),
            "_packed_seq_ids": torch.tensor([[1, 1, 2, 2] if rank == 0 else [1, 1, 1, 1]]),
        }
        if success:
            batch["_packed_seq_ids"] = torch.tensor(
                [
                    [0, 0, 0, 0]
                    if failure == "empty_4d" and rank == 0
                    else [1, 1, 2, 2]
                    if rank == 0
                    else [1, 2, 3, 3]
                ]
            )
            batch["attention_mask"] = torch.ones(1, 1, 4, 4, dtype=torch.bool)

        class Loader:
            def __iter__(self):
                if rank == 1 and failure == "iterator":
                    raise RuntimeError("Simulated diagnostic iterator failure")
                return iter([batch])

        original_empty = diagnostics.empty_document_batch
        original_documents = diagnostics.document_batches
        original_labels = torch.full_like
        original_prepare = TransformersBypassAdapter.prepare_batch

        def prepare(adapter, model, value):
            if rank == 1 and failure == "prepare_batch":
                raise torch.OutOfMemoryError("Simulated diagnostic model-input preparation failure")
            return original_prepare(adapter, model, value)

        def empty(value):
            if rank == 1 and failure == "padding":
                raise torch.OutOfMemoryError("Simulated diagnostic padding allocation failure")
            return original_empty(value)

        def documents(value):
            if rank == 1 and failure == "documents":
                raise torch.OutOfMemoryError("Simulated diagnostic splitting allocation failure")
            return original_documents(value)

        def labels(*args, **kwargs):
            if rank == 1 and failure == "labels":
                raise torch.OutOfMemoryError("Simulated diagnostic label allocation failure")
            return original_labels(*args, **kwargs)

        with (
            bounded_collectives(10),
            mock.patch.object(diagnostics, "TransformersBypassAdapter", return_value=adapter),
            mock.patch.object(diagnostics, "empty_document_batch", empty),
            mock.patch.object(diagnostics, "document_batches", documents),
            mock.patch.object(torch, "full_like", labels),
            mock.patch.object(TransformersBypassAdapter, "prepare_batch", prepare),
            (
                nullcontext()
                if success
                else pytest.raises(
                    ValueError,
                    match={"capture_count": "exactly one", "token_chunk": "token_chunk"}.get(
                        failure, "Simulated diagnostic"
                    ),
                )
            ) as refusal,
        ):
            chunk = rank + 1 if failure == "token_chunk" else 1
            report = diagnostics.evaluate_pair(
                model, model, Loader(), device_mesh=mesh, token_chunk=chunk
            )
        if success:
            assert report["kl_tokens"] == (4 if failure == "empty_4d" else 8)
            assert report["kld_teacher_candidate"] == 0
            assert len(seen) == 6
            assert model.training
            return
        errors = [None] * size
        dist.all_gather_object(errors, str(refusal.value), group=mesh.get_group())
        assert len(set(errors)) == 1
        assert len(seen) == (2 if failure == "padding" else 1 if failure == "capture_count" else 0)
        assert model.training


@pytest.mark.parametrize(
    "failure",
    [
        "iterator",
        "padding",
        "documents",
        "labels",
        "prepare_batch",
        "capture_count",
        "projection",
        "token_chunk",
        "packed_4d",
        "empty_4d",
    ],
)
@pytest.mark.timeout(120)
def test_diagnostic_preparation_errors_agree_before_model_collectives(cpu_dist_workers, failure):
    pytest.importorskip("transformers", minversion="5.23")
    cpu_dist_workers.run(_diagnostic_preparation_worker, failure)
