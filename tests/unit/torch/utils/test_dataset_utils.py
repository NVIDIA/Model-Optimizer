# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import functools
import itertools
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from _test_utils.torch.distributed.utils import bounded_collectives
from _test_utils.torch.transformers_models import get_tiny_tokenizer
from pydantic import ValidationError, model_validator
from torch.utils.data import DataLoader

from modelopt.torch.opt.config import ModeloptBaseConfig
from modelopt.torch.utils import dataset_utils
from modelopt.torch.utils.dataset_utils import (
    DATASET_COMBOS,
    _disable_use_cache,
    _forward_loop,
    _iter_use_cache_configs,
    _pack_documents_into_rows,
    _process_batch,
    get_dataset_dataloader,
    get_dataset_samples,
    get_max_batch_size,
    prepare_messages_for_chat_template,
    shared_sample_reader,
)
from modelopt.torch.utils.distributed import DistributionPlan, set_distribution_plan


def test_prepare_messages_for_chat_template():
    messages = [
        {
            "role": "assistant",
            "content": "answer",
            "reasoning_content": "think",
            "tool_calls": [
                {"function": {"name": "search", "arguments": '{"q": "x"}'}},
            ],
        },
    ]
    prepared = prepare_messages_for_chat_template(
        messages, reasoning_content="native", normalize_tool_calls=True
    )
    assert prepared[0]["reasoning_content"] == "think"
    assert prepared[0]["tool_calls"][0]["function"]["arguments"] == {"q": "x"}
    assert (
        prepare_messages_for_chat_template(
            messages, reasoning_content="native", normalize_tool_calls=False
        )
        is messages
    )


@pytest.mark.parametrize("include_labels", [False, True])
def test_calibration_padding_avoids_masked_gradient_rows(monkeypatch, include_labels):
    tokenizer = get_tiny_tokenizer()
    monkeypatch.setattr(
        dataset_utils, "get_dataset_samples", lambda *args, **kwargs: ["a", "a b c"]
    )
    batch = next(
        iter(
            get_dataset_dataloader(
                tokenizer=tokenizer,
                batch_size=2,
                num_samples=2,
                include_labels=include_labels,
                device="cpu",
            )
        )
    )
    mask = batch["attention_mask"].bool()
    assert tokenizer.padding_side == "left"
    if include_labels:
        causal_mask = torch.ones(mask.shape[-1], mask.shape[-1], dtype=torch.bool).tril()
        assert (causal_mask & mask[:, None, :]).any(dim=-1).all()
        assert torch.equal(batch["labels"][~mask], torch.full_like(batch["labels"][~mask], -100))
    else:
        assert not mask[0, 0] and mask[0, -1]


def setup_test_data():
    # Create sample batch data
    batch_data = {
        "input_ids": torch.ones((8, 512), dtype=torch.long),
        "attention_mask": torch.ones((8, 512), dtype=torch.long),
    }

    # Create a mock inference method that raises OOM for batch sizes > 2
    def mock_infer(**kwargs):
        batch_size = kwargs["input_ids"].shape[0]
        if batch_size > 2:
            raise torch.cuda.OutOfMemoryError

    return batch_data, mock_infer


def test_successful_processing():
    _, mock_infer = setup_test_data()

    # Test with small batch that shouldn't trigger OOM
    small_batch = {
        "input_ids": torch.ones((2, 512), dtype=torch.long),
        "attention_mask": torch.ones((2, 512), dtype=torch.long),
    }

    # Should complete without raising any exceptions
    assert _process_batch(small_batch, mock_infer) == 2


def test_oom_splitting():
    batch_data, mock_infer = setup_test_data()

    # Mock to track calls to the inference method
    mock_infer_spy = Mock(side_effect=mock_infer)

    # Process a batch that will trigger OOM and force splitting
    assert _process_batch(batch_data, mock_infer_spy) == 2

    # The batch should be split multiple times until processable sizes are reached
    # With initial batch size 8, splits occur:
    # 8 -> OOM
    # 4,4 -> OOM for the first 4
    # 2,2,2,2 -> Success
    # Total calls: 1 (initial) + 1 (size 4) + 4 (size 2) = 6
    assert mock_infer_spy.call_count == 6


def test_oom_with_single_sample():
    # Test handling of OOM with batch size 1
    single_batch = {
        "input_ids": torch.ones((1, 512), dtype=torch.long),
        "attention_mask": torch.ones((1, 512), dtype=torch.long),
    }

    def mock_infer_always_oom(**kwargs):
        raise torch.cuda.OutOfMemoryError

    # Should raise assertion error since can't split batch size 1
    with pytest.raises(AssertionError):
        _process_batch(single_batch, mock_infer_always_oom)


def test_batch_contents_preserved():
    # Create batch with distinct values to verify splitting preserves data
    batch_data = {
        "input_ids": torch.arange(4).view(4, 1),
        "attention_mask": torch.ones((4, 1), dtype=torch.long),
    }

    processed_values = []

    def mock_infer_collect(**kwargs):
        if kwargs["input_ids"].shape[0] > 2:
            raise torch.cuda.OutOfMemoryError
        processed_values.extend(kwargs["input_ids"].flatten().tolist())

    _process_batch(batch_data, mock_infer_collect)

    # Verify all values were processed in the correct order
    assert processed_values == [0, 1, 2, 3]


def test_batch_contents_preserved_with_a_known_working_batch_size():
    # A batch that arrives after an earlier one already had to be split. The
    # recursive call reports a smaller size than this walk started with, so a
    # stride fixed up front steps over the rows in between.
    batch_data = {
        "input_ids": torch.arange(8).view(8, 1),
        "attention_mask": torch.ones((8, 1), dtype=torch.long),
    }

    processed_values = []

    def mock_infer_collect(**kwargs):
        if kwargs["input_ids"].shape[0] > 2:
            raise torch.cuda.OutOfMemoryError
        processed_values.extend(kwargs["input_ids"].flatten().tolist())

    _process_batch(batch_data, mock_infer_collect, max_working_batch_size=4)

    assert processed_values == [0, 1, 2, 3, 4, 5, 6, 7]


def test_process_batch_splits_a_batch_holding_none():
    """A None value is allowed, so halving a batch must keep it rather than slice it."""
    batch_data = {
        "input_ids": torch.arange(4).view(4, 1),
        "position_ids": None,
    }

    processed_values = []

    def mock_infer_collect(**kwargs):
        if kwargs["input_ids"].shape[0] > 2:
            raise torch.cuda.OutOfMemoryError
        assert kwargs["position_ids"] is None
        processed_values.extend(kwargs["input_ids"].flatten().tolist())

    _process_batch(batch_data, mock_infer_collect)

    assert processed_values == [0, 1, 2, 3]


def test_process_batch_refuses_to_split_a_non_tensor_value():
    """Rows of a non-tensor value cannot be sliced, so say so instead of raising TypeError."""
    batch_data = {
        "input_ids": torch.arange(4).view(4, 1),
        "base_model_outputs": [{"hidden_states": torch.zeros(4, 8, 16)}],
    }

    def mock_infer(**kwargs):
        if kwargs["input_ids"].shape[0] > 2:
            raise torch.cuda.OutOfMemoryError

    with pytest.raises(ValueError, match="base_model_outputs"):
        _process_batch(batch_data, mock_infer, allowed_non_tensor_keys={"base_model_outputs"})


def test_process_batch_allowed_non_tensor_keys_accepted():
    """Non-tensor values under allowed_non_tensor_keys should not raise."""
    batch_data = {
        "input_ids": torch.ones((2, 8), dtype=torch.long),
        "base_model_outputs": [{"hidden_states": torch.zeros(2, 8, 16)}],  # non-tensor
    }

    def mock_infer(**kwargs):
        pass

    # Should not raise
    _process_batch(batch_data, mock_infer, allowed_non_tensor_keys={"base_model_outputs"})


def test_process_batch_non_tensor_without_allowlist_raises():
    """Non-tensor values without allowlist should raise AssertionError."""
    batch_data = {
        "input_ids": torch.ones((2, 8), dtype=torch.long),
        "base_model_outputs": [{"hidden_states": torch.zeros(2, 8, 16)}],
    }

    def mock_infer(**kwargs):
        pass

    with pytest.raises(AssertionError):
        _process_batch(batch_data, mock_infer)


def test_process_batch_other_keys_still_validated():
    """Non-tensor values under non-allowed keys should still raise even with allowlist set."""
    batch_data = {
        "input_ids": torch.ones((2, 8), dtype=torch.long),
        "unexpected_key": "some_string",  # not in allowed list
    }

    def mock_infer(**kwargs):
        pass

    with pytest.raises(AssertionError):
        _process_batch(batch_data, mock_infer, allowed_non_tensor_keys={"base_model_outputs"})


class _Config:
    """Minimal config stand-in; instances start with no `use_cache` attribute."""


def test_disable_use_cache_no_config_attr():
    """Model without a `config` attribute: CM is a no-op and does not raise."""
    model = torch.nn.Linear(4, 4)
    assert not hasattr(model, "config")

    with _disable_use_cache(model):
        assert not hasattr(model, "config")

    assert not hasattr(model, "config")


@pytest.mark.parametrize("prev_value", [True, False])
def test_disable_use_cache_with_existing_attr(prev_value):
    """Config that already has `use_cache`: forced to False inside, restored on exit."""
    model = torch.nn.Linear(4, 4)
    model.config = _Config()
    model.config.use_cache = prev_value

    with _disable_use_cache(model):
        assert model.config.use_cache is False
        model.config.use_cache = not prev_value

    assert model.config.use_cache is prev_value


def test_disable_use_cache_without_existing_attr():
    """Step-3.5 reads a missing cache flag directly; do not leak it after calibration."""
    model = torch.nn.Linear(4, 4)
    model.config = _Config()
    model.config.model_type = "step3p5"
    assert not hasattr(model.config, "use_cache")

    with _disable_use_cache(model, for_layerwise_capture=True):
        assert model.config.use_cache is False

    assert not hasattr(model.config, "use_cache")


@pytest.mark.parametrize("prev_value", [True, False])
def test_disable_use_cache_with_nested_text_config_existing_attr(prev_value):
    """Nested text config `use_cache` is disabled and restored."""
    model = torch.nn.Linear(4, 4)
    model.config = _Config()
    model.config.text_config = _Config()
    model.config.text_config.use_cache = prev_value

    with _disable_use_cache(model):
        assert model.config.use_cache is False
        assert model.config.text_config.use_cache is False

    assert not hasattr(model.config, "use_cache")
    assert model.config.text_config.use_cache is prev_value


def test_disable_use_cache_with_nested_text_config_without_existing_attr():
    """Nested text config `use_cache` is removed if it was added by the context."""
    model = torch.nn.Linear(4, 4)
    model.config = _Config()
    model.config.model_type = "step3p7"
    model.config.text_config = _Config()
    model.config.text_config.model_type = "step3p5"

    with _disable_use_cache(model, for_layerwise_capture=True):
        assert model.config.use_cache is False
        assert model.config.text_config.use_cache is False

    assert not hasattr(model.config, "use_cache")
    assert not hasattr(model.config.text_config, "use_cache")


def test_iter_use_cache_configs_deduplicates_text_config_alias():
    """The same config object is patched once if `config.text_config is config`."""
    model = torch.nn.Linear(4, 4)
    model.config = _Config()
    model.config.text_config = model.config

    assert list(_iter_use_cache_configs(model)) == [model.config]


@pytest.mark.parametrize("has_cache_flag", [True, False])
def test_forward_loop_runs_under_disabled_use_cache(has_cache_flag):
    """`_forward_loop` runs forward on every batch and restores `use_cache` on exit."""
    seen_use_cache: list[bool] = []

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Config()
            if has_cache_flag:
                self.config.use_cache = True

        def forward(self, **kwargs):
            seen_use_cache.append(self.config.use_cache)

    model = _Model()

    def _collate(samples):
        return {"input_ids": torch.stack([s["input_ids"] for s in samples])}

    data = [{"input_ids": torch.zeros(8, dtype=torch.long)} for _ in range(3)]
    loader = DataLoader(data, batch_size=1, collate_fn=_collate)

    _forward_loop(model, loader)

    assert seen_use_cache == [False, False, False]
    if has_cache_flag:
        assert model.config.use_cache is True
    else:
        assert not hasattr(model.config, "use_cache")


@pytest.mark.parametrize("world_size", [None, 1, 2], ids=["no-plan", "one-rank", "two-ranks"])
def test_forward_loop_raises_out_of_memory_for_a_model_over_several_ranks(world_size):
    """A model distributed over several ranks can run collectives in its forward, so a rank must not
    retry a smaller batch after running out of memory: it would run more forwards than its peers.
    Any other model splits the batch, as before."""
    batch_sizes = []

    class _Model(torch.nn.Module):
        def forward(self, input_ids):
            batch_sizes.append(input_ids.shape[0])
            if input_ids.shape[0] > 2:
                raise torch.cuda.OutOfMemoryError

    model = _Model()
    if world_size is not None:
        set_distribution_plan(model, DistributionPlan(world_size, dense="fsdp"))
    loader = DataLoader([{"input_ids": torch.zeros(8, dtype=torch.long)}] * 4, batch_size=4)

    if world_size == 2:
        with pytest.raises(torch.cuda.OutOfMemoryError):
            _forward_loop(model, loader)
        assert batch_sizes == [4]
    else:
        _forward_loop(model, loader)
        assert batch_sizes == [4, 2, 2]


@pytest.mark.parametrize("prev_value", [True, False])
def test_disable_use_cache_restores_on_exception(prev_value):
    """Restore must run even if the with-block raises."""
    model = torch.nn.Linear(4, 4)
    model.config = _Config()
    model.config.use_cache = prev_value

    with pytest.raises(RuntimeError, match="boom"), _disable_use_cache(model):
        assert model.config.use_cache is False
        model.config.use_cache = not prev_value
        raise RuntimeError("boom")

    assert model.config.use_cache is prev_value


class _ReadOnlyCacheConfig:
    @property
    def use_cache(self):
        return True


class _ValidatedCacheConfig(ModeloptBaseConfig):
    use_cache: bool = True

    @model_validator(mode="after")
    def require_cache(self):
        if not self.use_cache:
            raise ValueError("cache required")
        return self


@pytest.mark.parametrize(
    ("config_cls", "error"),
    [(_ReadOnlyCacheConfig, AttributeError), (_ValidatedCacheConfig, ValidationError)],
)
def test_disable_use_cache_restores_on_setup_error(config_cls, error):
    model = torch.nn.Linear(4, 4)
    model.config = _Config()
    model.config.use_cache = True
    model.config.text_config = config_cls()

    with pytest.raises(error), _disable_use_cache(model):
        pytest.fail("A setup error should prevent entering the context")

    assert model.config.use_cache is True
    assert model.config.text_config.use_cache is True


@pytest.mark.parametrize("custom_probe", [False, True])
def test_get_max_batch_size_oom_retry_shrinks_input(custom_probe):
    """On OOM, target_input must be re-expanded to the halved batch size.

    Regression test: previously target_input was built once and never shrunk,
    so OOM retries kept feeding the same too-large tensor to infer_method.
    """
    seq_len = 8
    sample_input = torch.ones((1, seq_len), dtype=torch.int32)

    seen_batch_sizes: list[int] = []

    def fake_call(x):
        seen_batch_sizes.append(x.shape[0])
        # First call is the single-batch probe — succeeds.
        # Second call is the target-batch attempt — OOMs.
        # Third call (after halving) — succeeds.
        if len(seen_batch_sizes) == 2:
            raise torch.cuda.OutOfMemoryError

    model = Mock(spec=torch.nn.Module)
    model.config = _Config()

    def forward_step(m, x):
        m.config.use_cache = True
        fake_call(x)

    # get_max_batch_size calls the module (model(...)) so FSDP2 hooks fire, not model.forward,
    # so route the mock's __call__ via side_effect.
    if not custom_probe:
        model.side_effect = fake_call
    model.__class__.__name__ = "DummyModel"  # not enc/dec

    free_before = 1000
    free_after = 900  # 100 bytes per batch -> target = 1000/100 = 10

    device_props = Mock()
    device_props.total_memory = 10**12

    with (
        patch("modelopt.torch.utils.dataset_utils.clear_cuda_cache"),
        patch("torch.cuda.get_device_properties", return_value=device_props),
        patch("torch.cuda.device_count", return_value=1),
        patch("torch.cuda.mem_get_info", side_effect=[(free_before, 0), (free_after, 0)]),
        patch("torch.cuda.max_memory_allocated", side_effect=[0, 0]),
    ):
        result = get_max_batch_size(
            model,
            max_sample_length=seq_len,
            sample_input_single_batch=sample_input,
            forward_step=forward_step if custom_probe else None,
        )

    # Model calls: probe(1), retry-at-target(10), retry-after-halve(5)
    assert seen_batch_sizes == [1, 10, 5]
    # Final batch is 5 -> regulated to 4 (5 // 4 * 4 = 4).
    assert result == 4
    assert not hasattr(model.config, "use_cache")


class _BatchSizeProbe(torch.nn.Module):
    """Records the batch size of every forward."""

    def __init__(self):
        super().__init__()
        self.batch_sizes = []

    def forward(self, x):
        self.batch_sizes.append(x.shape[0])


def _batch_size_job(rank, world_size, planned):
    model = _BatchSizeProbe()
    if planned:
        set_distribution_plan(model, DistributionPlan(world_size))
    # A sample takes 100 bytes: rank 0's GPU has room for 4 of them, rank 1's for 10 (regulated to 8).
    free = [400, 1000][rank]
    # What one measurement reads: the rank's own GPU, or every visible one.
    gpus = 1 if planned else 4
    measured = []

    def mem_get_info(device):
        measured.append(device)
        return (free if len(measured) <= gpus else free - 100, 0)

    with (
        # A rank left waiting in the reduction gives up in seconds.
        bounded_collectives(),
        patch("modelopt.torch.utils.dataset_utils.clear_cuda_cache"),
        patch(
            "torch.cuda.get_device_properties",
            return_value=SimpleNamespace(total_memory=10**12),
        ),
        patch("torch.cuda.device_count", return_value=4),
        # A launcher that shows each rank one GPU: every rank computes on cuda:0.
        patch("torch.cuda.current_device", return_value=0),
        patch("torch.cuda.mem_get_info", side_effect=mem_get_info),
        patch("torch.cuda.max_memory_allocated", return_value=0),
    ):
        batch_size = get_max_batch_size(
            model, max_sample_length=8, sample_input_single_batch=torch.ones((1, 8))
        )

    if planned:
        assert measured == [torch.device("cuda", 0)] * 2  # the GPU it computes on, not LOCAL_RANK
        # One probe: an OOM retry would run more forwards on some ranks.
        assert model.batch_sizes == [1]
        assert batch_size == 4  # rank 0's
    else:
        assert measured == list(range(4)) * 2  # every visible GPU, as in a single process
        assert batch_size == [4, 8][rank]  # its own


@pytest.mark.parametrize("planned", [True, False], ids=["planned", "no-plan"])
def test_get_max_batch_size_in_a_distributed_run(cpu_dist_workers, planned):
    """Every rank must run the same number of calibration steps, so ranks agree on one batch size
    for a model whose plan distributes it over them: the smallest any rank's GPU allows. A model
    with no plan recorded, such as a Megatron model, is measured by each rank as a single process
    measures it, and is not refused."""
    cpu_dist_workers.run(_batch_size_job, planned=planned)


def test_get_dataset_samples_with_unsupported_dataset(make_toy_hf_dataset):
    """A dataset not in ``SUPPORTED_DATASET_CONFIG`` loads via the auto-detect path."""
    dataset_name = make_toy_hf_dataset()  # basename never matches a registered key

    samples = get_dataset_samples(dataset_name, num_samples=5)

    assert isinstance(samples, list)
    assert len(samples) == 5
    assert all(isinstance(s, str) and len(s) > 0 for s in samples)


# ---------------------------------------------------------------------------
# Local JSONL loading — must flow through the same auto-preprocess path as a
# downloaded HF dataset, so chat / prompt / text columns are all handled.
# ---------------------------------------------------------------------------


def _write_jsonl(path, rows):
    """Write a list of dicts to *path* as JSONL. Returns the path as ``str``."""

    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    return str(path)


@pytest.fixture
def chat_tokenizer():
    """Mock tokenizer whose ``apply_chat_template`` joins messages role:content."""
    tok = Mock()
    tok.apply_chat_template = Mock(
        side_effect=lambda msgs, tokenize=False, **kw: " | ".join(
            f"{m['role']}:{m['content']}" for m in msgs
        )
    )
    return tok


class TestLocalJsonlLoading:
    """Local ``.jsonl`` paths route through HF's ``json`` builder + auto-preprocess."""

    def test_text_column(self, tmp_path):
        pytest.importorskip("datasets")
        path = _write_jsonl(
            tmp_path / "plain.jsonl",
            [{"text": f"plain {i}"} for i in range(3)],
        )
        samples = get_dataset_samples(path, num_samples=3)
        assert samples == ["plain 0", "plain 1", "plain 2"]

    def test_messages_column_uses_chat_template(self, tmp_path, chat_tokenizer):
        pytest.importorskip("datasets")
        path = _write_jsonl(
            tmp_path / "chat.jsonl",
            [
                {
                    "messages": [
                        {"role": "user", "content": f"hello {i}"},
                        {"role": "assistant", "content": f"hi {i}"},
                    ]
                }
                for i in range(3)
            ],
        )
        samples = get_dataset_samples(path, num_samples=3, tokenizer=chat_tokenizer)
        assert len(samples) == 3
        assert samples[0] == "user:hello 0 | assistant:hi 0"
        # apply_chat_template must have been invoked once per sample
        assert chat_tokenizer.apply_chat_template.call_count == 3

    def test_conversations_column_uses_chat_template(self, tmp_path, chat_tokenizer):
        """Auto-detect also recognizes ``conversations`` (Magpie-style)."""
        pytest.importorskip("datasets")
        path = _write_jsonl(
            tmp_path / "convs.jsonl",
            [
                {
                    "conversations": [
                        {"role": "user", "content": "q"},
                        {"role": "assistant", "content": "a"},
                    ]
                }
            ],
        )
        samples = get_dataset_samples(path, num_samples=1, tokenizer=chat_tokenizer)
        assert samples == ["user:q | assistant:a"]

    def test_prompt_completion_concatenated(self, tmp_path):
        pytest.importorskip("datasets")
        path = _write_jsonl(
            tmp_path / "prompt.jsonl",
            [{"prompt": "Q?", "completion": "A."}],
        )
        samples = get_dataset_samples(path, num_samples=1)
        assert samples == ["Q?\nA."]

    def test_input_output_concatenated(self, tmp_path):
        pytest.importorskip("datasets")
        path = _write_jsonl(
            tmp_path / "io.jsonl",
            [{"input": "in", "output": "out"}],
        )
        samples = get_dataset_samples(path, num_samples=1)
        assert samples == ["in\nout"]

    def test_num_samples_honored(self, tmp_path):
        """Loads only the requested number of rows even when the file is larger."""
        pytest.importorskip("datasets")
        path = _write_jsonl(
            tmp_path / "many.jsonl",
            [{"text": f"row {i}"} for i in range(100)],
        )
        samples = get_dataset_samples(path, num_samples=5)
        assert len(samples) == 5
        assert samples == [f"row {i}" for i in range(5)]

    def test_tools_forwarded_to_chat_template(self, tmp_path, chat_tokenizer):
        """If a row carries a ``tools`` field, it's passed through to apply_chat_template."""
        pytest.importorskip("datasets")
        path = _write_jsonl(
            tmp_path / "tools.jsonl",
            [
                {
                    "messages": [{"role": "user", "content": "x"}],
                    "tools": [{"name": "calc"}],
                }
            ],
        )
        get_dataset_samples(path, num_samples=1, tokenizer=chat_tokenizer)
        _, kwargs = chat_tokenizer.apply_chat_template.call_args
        assert kwargs.get("tools") == [{"name": "calc"}]

    def test_unrecognized_columns_raise(self, tmp_path):
        """Auto-detect raises ValueError when no recognized column is present.

        The HF builder loads the rows fine; auto-detect rejects them. There's no
        ``text`` field to fall back to, so the error propagates instead of being
        masked by the legacy fallback.
        """
        pytest.importorskip("datasets")
        path = _write_jsonl(
            tmp_path / "bad.jsonl",
            [{"unrelated_field": "value"}],
        )
        with pytest.raises(ValueError, match="Cannot auto-detect format"):
            get_dataset_samples(path, num_samples=1)

    def test_sparse_recognized_column_falls_through_to_text(self, tmp_path):
        """Sparse ``prompt`` column (None on most rows) must not shadow ``text``.

        HF's schema unification fills missing values with None across heterogeneous
        rows, so a row with only ``text`` ends up exposing ``prompt=None`` in the
        unified schema.  Auto-detect must skip null-valued recognized columns
        rather than crash on ``"\\n".join([None])``.
        """
        pytest.importorskip("datasets")
        rows = [
            {"text": "row a"},
            {"text": "row b", "prompt": "ignored", "completion": "stuff"},
            {"text": "row c"},
        ]
        path = _write_jsonl(tmp_path / "sparse.jsonl", rows)
        samples = get_dataset_samples(path, num_samples=3)
        # text-only rows fall through to ``text``; the prompt-bearing row uses
        # the prompt+completion path.
        assert samples == ["row a", "ignored\nstuff", "row c"]

    def test_empty_string_columns_treated_as_present(self, tmp_path):
        """Empty strings are valid values, not absent columns.

        ``prompt=""`` should still take the prompt path (caller filters empty
        results downstream), and ``text=""`` rows must not crash the load —
        only ``None`` should fall through to the next column.
        """
        pytest.importorskip("datasets")
        rows = [
            {"text": ""},  # blank but valid; caller drops empty samples
            {"prompt": "", "completion": "from-completion"},
            {"input": "", "output": "from-output"},
            {"text": "kept"},
        ]
        path = _write_jsonl(tmp_path / "blank.jsonl", rows)
        samples = get_dataset_samples(path, num_samples=4)
        # ``{"text": ""}`` produces "" and is filtered by the caller.
        # ``{"prompt": "", "completion": "from-completion"}`` joins to
        # "\nfrom-completion". ``{"input": "", "output": "from-output"}``
        # joins to "\nfrom-output".  ``{"text": "kept"}`` is kept verbatim.
        assert samples == ["\nfrom-completion", "\nfrom-output", "kept"]

    def test_empty_split_list_raises(self, tmp_path):
        path = _write_jsonl(tmp_path / "plain.jsonl", [{"text": "row"}])
        with pytest.raises(ValueError, match="at least one split name"):
            get_dataset_samples(path, num_samples=1, split=[])

    def test_legacy_text_fallback_on_hf_builder_failure(self, tmp_path, monkeypatch):
        """If the HF json builder raises, fall back to the legacy text-field reader."""
        datasets = pytest.importorskip("datasets")
        from datasets.exceptions import DatasetGenerationError

        rows = [
            {"text": "row a", "meta": 1},
            {"text": "row b", "meta": "two"},
            {"text": "row c", "meta": 3},
        ]
        path = _write_jsonl(tmp_path / "mixed.jsonl", rows)
        load_dataset_mock = Mock(side_effect=DatasetGenerationError("schema boom"))
        monkeypatch.setattr(datasets, "load_dataset", load_dataset_mock)

        with pytest.warns(UserWarning, match="fell back to legacy text-field reader"):
            samples = get_dataset_samples(path, num_samples=3)

        load_dataset_mock.assert_called_once()
        assert samples == ["row a", "row b", "row c"]


# ---------------------------------------------------------------------------
# _pack_documents_into_rows — global-stream document packing
# ---------------------------------------------------------------------------


class _FakePackTokenizer:
    """Tokenizer stub: encodes ``"N"`` → ``[50] * N`` so packed rows are inspectable.

    EOS=99 and pad=0 are sentinel IDs distinct from doc tokens (=50).
    """

    eos_token_id = 99
    pad_token_id = 0

    def encode(self, s, add_special_tokens=False):
        return [50] * int(s)


def test_pack_documents_into_rows():
    """Global-stream packing: all docs concatenated with EOS separators into one
    token stream, then sliced into uniform-length rows. Non-final rows are fully
    real (no pad); the final partial row (when the stream runs out) is padded.
    """
    tok = _FakePackTokenizer()
    # Stream layout (cumulative position after each doc+EOS):
    #   200 doc + EOS = 201  (positions 0-200)
    #   100 doc + EOS = 302  (positions 201-301)
    #    80 doc + EOS = 383  (positions 302-382)
    #   300 doc + EOS = 684  (positions 383-683)
    #   150 doc + EOS = 835  (positions 684-834)
    # Sliced into seq=512 with num_rows=2:
    #   Row 0 = stream[0:512]   — fully real
    #   Row 1 = stream[512:835] + pad — partial (323 real, 189 pad)
    ids, mask = _pack_documents_into_rows(
        ["200", "100", "80", "300", "150"], tok, seq_length=512, num_rows=2
    )

    assert ids.shape == (2, 512) and mask.shape == (2, 512)
    assert ids.dtype == torch.long and mask.dtype == torch.long

    # Row 0: stream[0:512]. EOS at positions 200, 301, 382 (after docs 1-3).
    # Doc 4 (300) starts at stream position 383 and runs through 682; row 0
    # captures only its first 129 tokens (positions 383..511), all value 50.
    assert (ids[0, :200] == 50).all() and ids[0, 200] == 99
    assert (ids[0, 201:301] == 50).all() and ids[0, 301] == 99
    assert (ids[0, 302:382] == 50).all() and ids[0, 382] == 99
    assert (ids[0, 383:512] == 50).all()  # mid-doc-4 tail, no EOS in this slice
    assert mask[0].sum() == 512  # row fully real, zero pad

    # Row 1: stream[512:835] = 171 tokens (rest of doc 4) + EOS + 150 doc + EOS
    # = 323 real tokens, rest padded.
    assert (ids[1, :171] == 50).all() and ids[1, 171] == 99
    assert (ids[1, 172:322] == 50).all() and ids[1, 322] == 99
    assert (ids[1, 323:] == 0).all()
    assert mask[1].sum() == 323


# ---------------------------------------------------------------------------
# get_dataset_dataloader — blending across multiple sources
# ---------------------------------------------------------------------------


class TestGetDatasetDataloaderBlending:
    """``get_dataset_dataloader`` accepts a list of sources and concatenates them."""

    def test_single_jsonl(self, tmp_path, tiny_tokenizer):
        pytest.importorskip("datasets")
        path = _write_jsonl(
            tmp_path / "single.jsonl",
            [{"text": f"row {i}"} for i in range(4)],
        )
        loader = get_dataset_dataloader(
            dataset_name=path,
            tokenizer=tiny_tokenizer,
            batch_size=2,
            num_samples=4,
            max_sample_length=16,
        )
        batches = list(loader)
        assert len(batches) == 2
        assert batches[0]["input_ids"].shape[0] == 2
        assert "attention_mask" in batches[0]

    def test_list_of_jsonl_blends(self, tmp_path, tiny_tokenizer):
        """Two local JSONL files concatenated into a single dataloader."""
        pytest.importorskip("datasets")
        a = _write_jsonl(tmp_path / "a.jsonl", [{"text": f"a{i}"} for i in range(3)])
        b = _write_jsonl(tmp_path / "b.jsonl", [{"text": f"b{i}"} for i in range(2)])

        loader = get_dataset_dataloader(
            dataset_name=[a, b],
            tokenizer=tiny_tokenizer,
            batch_size=5,
            num_samples=[3, 2],
            max_sample_length=16,
        )
        batches = list(loader)
        assert len(batches) == 1
        assert batches[0]["input_ids"].shape[0] == 5

    def test_mixed_formats_blended(self, tmp_path, tiny_tokenizer):
        """Mixing a text-column JSONL with a prompt/completion JSONL — both should flow."""
        pytest.importorskip("datasets")
        plain = _write_jsonl(tmp_path / "plain.jsonl", [{"text": "hello"}])
        pc = _write_jsonl(tmp_path / "pc.jsonl", [{"prompt": "Q?", "completion": "A."}])

        loader = get_dataset_dataloader(
            dataset_name=[plain, pc],
            tokenizer=tiny_tokenizer,
            batch_size=2,
            num_samples=[1, 1],
            max_sample_length=16,
        )
        batches = list(loader)
        assert len(batches) == 1
        assert batches[0]["input_ids"].shape[0] == 2

    def test_length_mismatch_raises(self, tmp_path, tiny_tokenizer):
        """``dataset_name`` and ``num_samples`` lists must align."""
        pytest.importorskip("datasets")
        a = _write_jsonl(tmp_path / "a.jsonl", [{"text": "x"}])
        b = _write_jsonl(tmp_path / "b.jsonl", [{"text": "y"}])
        with pytest.raises(AssertionError, match="same length"):
            get_dataset_dataloader(
                dataset_name=[a, b],
                tokenizer=tiny_tokenizer,
                num_samples=[1],
                max_sample_length=16,
            )


def test_multi_source_pack_shuffles_to_avoid_dominance(monkeypatch, tiny_tokenizer):
    """With ``pack=True`` and 2+ sources, samples are shuffled so a long-doc source
    can't silently exhaust the row budget and drop the other sources.

    Without shuffle, source A's 16x-oversampled docs would all come first in
    ``all_samples`` and (with sufficient row consumption per doc) fill every row.
    With the deterministic shuffle, both sources appear within the first
    ``total_rows`` worth of consumed samples.
    """

    def _fake(name, num_sample, **_kwargs):
        # Each sample is a short string identifying its source; the tokenizer
        # will encode each into a few tokens.
        return [f"{name}_doc{i}" for i in range(num_sample)]

    monkeypatch.setattr(dataset_utils, "get_dataset_samples", _fake)

    loader = get_dataset_dataloader(
        dataset_name=["src_a", "src_b"],
        tokenizer=tiny_tokenizer,
        batch_size=4,
        num_samples=[4, 4],
        max_sample_length=64,
        pack=True,
    )
    batches = list(loader)
    # input_ids are present and shaped as (rows, seq_length)
    all_ids = torch.cat([b["input_ids"] for b in batches], dim=0)
    assert all_ids.shape[1] == 64
    # Tokenize the source tags so we can check both sources appear in the packed rows
    src_a_id = tiny_tokenizer("src_a", add_special_tokens=False).input_ids[0]
    src_b_id = tiny_tokenizer("src_b", add_special_tokens=False).input_ids[0]
    flat = all_ids.flatten().tolist()
    assert src_a_id in flat, "source A tokens missing from packed rows"
    assert src_b_id in flat, (
        "source B tokens missing from packed rows — multi-source shuffle broken"
    )


class TestDatasetCombosExpansion:
    """Combo names in ``--dataset`` fan out to their registered members.

    The combo branch in ``get_dataset_dataloader`` is exercised by mocking
    ``get_dataset_samples`` so we can assert the post-expansion (name, count)
    sequence without hitting HF.
    """

    @staticmethod
    def _record_calls(monkeypatch):
        calls: list[tuple[str, int]] = []

        def _fake(name, num_sample, **_kwargs):
            calls.append((name, num_sample))
            return [f"{name}-{i}" for i in range(num_sample)]

        monkeypatch.setattr(dataset_utils, "get_dataset_samples", _fake)
        return calls

    def test_combo_expands_evenly(self, monkeypatch, tiny_tokenizer):
        calls = self._record_calls(monkeypatch)
        get_dataset_dataloader(
            dataset_name="cnn_nemotron_v2_mix",
            tokenizer=tiny_tokenizer,
            num_samples=8,
            batch_size=1,
            max_sample_length=16,
        )
        members = DATASET_COMBOS["cnn_nemotron_v2_mix"]
        assert calls == [(members[0], 4), (members[1], 4)]

    def test_combo_remainder_distributed_to_earlier_members(self, monkeypatch, tiny_tokenizer):
        calls = self._record_calls(monkeypatch)
        get_dataset_dataloader(
            dataset_name="nemotron-post-training-v3",
            tokenizer=tiny_tokenizer,
            num_samples=10,
            batch_size=1,
            max_sample_length=16,
        )
        members = DATASET_COMBOS["nemotron-post-training-v3"]
        # 10 / 7 = 1 base, remainder 3 -> first 3 get +1
        expected_counts = [2, 2, 2, 1, 1, 1, 1]
        assert calls == list(zip(members, expected_counts))

    def test_plain_and_combo_compose(self, monkeypatch, tiny_tokenizer):
        calls = self._record_calls(monkeypatch)
        get_dataset_dataloader(
            dataset_name=["cnn_dailymail", "nemotron-post-training-v3"],
            tokenizer=tiny_tokenizer,
            num_samples=[3, 7],
            batch_size=1,
            max_sample_length=16,
        )
        members = DATASET_COMBOS["nemotron-post-training-v3"]
        assert calls == [("cnn_dailymail", 3)] + [(m, 1) for m in members]

    def test_combo_overlapping_with_member_raises(self, monkeypatch, tiny_tokenizer):
        self._record_calls(monkeypatch)
        with pytest.raises(ValueError, match="combo 'cnn_nemotron_v2_mix'"):
            get_dataset_dataloader(
                dataset_name=["cnn_dailymail", "cnn_nemotron_v2_mix"],
                tokenizer=tiny_tokenizer,
                num_samples=[2, 4],
                batch_size=1,
                max_sample_length=16,
            )

    def test_get_dataset_samples_rejects_combo_name(self):
        with pytest.raises(ValueError, match="DATASET_COMBOS"):
            get_dataset_samples("cnn_nemotron_v2_mix", num_samples=1)


# ---------------------------------------------------------------------------
# shared_sample_reader: one rank reads the calibration text for all of them.
# ---------------------------------------------------------------------------


def _shared_reader_job(rank, world_size, cache_dir):
    reads = []

    def source(name, num_samples, **_kwargs):
        reads.append((name, num_samples))
        return [f"{name} document {i}" + " more" * (i % 5) for i in range(num_samples)]

    build = functools.partial(
        get_dataset_dataloader,
        dataset_name=["cnn_dailymail", "pile"],
        tokenizer=get_tiny_tokenizer(),
        num_samples=[2, 3],
        max_sample_length=16,
        pack=True,
    )
    with (
        # A rank left waiting in a broadcast gives up in seconds.
        bounded_collectives(),
        patch.object(dataset_utils, "get_dataset_samples", source),
        # A few samples per broadcast, so that each source takes several.
        patch.object(dataset_utils, "_SHARED_SAMPLES_CHARS", 64),
    ):
        expected = build().dataset.encodings  # each rank reading for itself, as a single process
        reads.clear()
        for _ in range(2):  # the second time from the cache rank 0 wrote
            reader = shared_sample_reader(cache_dir=cache_dir)
            encodings = build(sample_reader=reader).dataset.encodings
            assert encodings.keys() == expected.keys()
            assert all(torch.equal(encodings[key], expected[key]) for key in expected)

    assert reads == ([("cnn_dailymail", 32), ("pile", 48)] if rank == 0 else [])


def test_one_rank_reads_the_calibration_text_for_all(cpu_dist_workers, tmp_path):
    """Rank 0 alone reads each source, sent to the others in several broadcasts, and every rank
    builds the rows a single process builds, uneven sources and the packing shuffle included. A
    second run reads rank 0's cache instead of the sources."""
    cpu_dist_workers.run(_shared_reader_job, cache_dir=str(tmp_path))


@pytest.mark.parametrize(
    ("stall_at", "stalls"),
    [(None, False), (2, True), (8, False)],
    ids=["slow", "stalled", "stalled-after-the-last-sample-asked-for"],
)
def test_a_stall_timeout_fails_a_stalled_stream_but_not_a_slow_one(monkeypatch, stall_at, stalls):
    """``stall_timeout`` bounds the wait for each sample asked for, not the whole read."""
    datasets = pytest.importorskip("datasets")
    stalled = threading.Event()

    def load_dataset(**_kwargs):
        for i in range(10):
            if i == stall_at:
                stalled.wait(10)  # resumes, failing the test, if nothing times the read out
            time.sleep(0.05)
            yield {"article": f"document {i}"}

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    read = functools.partial(get_dataset_samples, "cnn_dailymail", 8, stall_timeout=0.3)
    try:
        if stalls:
            with pytest.raises(TimeoutError):
                read()
        else:
            assert len(read()) == 8  # 0.4 s in all
    finally:
        stalled.set()  # ends the abandoned read


def test_a_stall_guarded_read_stays_close_to_its_consumer(monkeypatch):
    """The read thread buffers a bounded number of samples ahead of a slower consumer, rather than
    the stream."""
    datasets = pytest.importorskip("datasets")
    read = []

    def load_dataset(**_kwargs):
        for i in itertools.count():
            read.append(i)
            yield {"article": f"document {i}"}

    def preprocess(sample):
        time.sleep(0.005)
        return sample["article"]

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    monkeypatch.setitem(
        dataset_utils.SUPPORTED_DATASET_CONFIG["cnn_dailymail"], "preprocess", preprocess
    )

    assert len(get_dataset_samples("cnn_dailymail", 10, stall_timeout=5)) == 10
    assert len(read) <= 10 + dataset_utils._STALL_GUARD_READ_AHEAD + 2


@pytest.mark.parametrize(
    ("dataset_name", "kwargs", "cached"),
    [
        ("cnn_dailymail", {}, True),
        ("cnn_dailymail", {"apply_chat_template": True}, False),
        ("org/unregistered-dataset", {}, False),  # its text may come from a chat template
        ("/data/calibration.jsonl", {}, False),
    ],
    ids=["registered", "chat-template", "unregistered", "local-file"],
)
def test_the_sample_cache_keeps_only_a_registered_datasets_plain_text(
    monkeypatch, tmp_path, dataset_name, kwargs, cached
):
    """Text the tokenizer may have rendered is not served to another model's run."""
    reads = []

    def source(name, num_samples, **_kwargs):
        reads.append(name)
        return [f"{name} {i}" for i in range(num_samples)]

    monkeypatch.setattr(dataset_utils, "get_dataset_samples", source)
    read = shared_sample_reader(cache_dir=tmp_path)

    first = read(dataset_name, 2, **kwargs)
    second = read(dataset_name, 2, **kwargs)

    assert first == second == [f"{dataset_name} 0", f"{dataset_name} 1"]
    assert len(reads) == (1 if cached else 2)


def test_a_damaged_cache_entry_is_read_from_the_source_again(monkeypatch, tmp_path):
    reads = []

    def source(name, num_samples, **_kwargs):
        reads.append(name)
        return [f"{name} {i}" for i in range(num_samples)]

    monkeypatch.setattr(dataset_utils, "get_dataset_samples", source)
    read = shared_sample_reader(cache_dir=tmp_path)
    read("cnn_dailymail", 2)
    (entry,) = tmp_path.glob("*.jsonl")
    entry.write_text('{"text": null}\n{"text": "kept"}\n')

    with pytest.warns(UserWarning):
        assert read("cnn_dailymail", 2) == ["cnn_dailymail 0", "cnn_dailymail 1"]
    assert len(reads) == 2


def test_a_cache_that_cannot_be_written_only_warns(monkeypatch, tmp_path):
    """A cache directory that cannot be created costs the run its cache, not the run itself."""
    monkeypatch.setattr(
        dataset_utils, "get_dataset_samples", lambda name, n, **_: [f"{name} {i}" for i in range(n)]
    )
    blocked = tmp_path / "a-file"
    blocked.touch()

    with pytest.warns(UserWarning):
        assert shared_sample_reader(cache_dir=blocked)("cnn_dailymail", 2) == [
            "cnn_dailymail 0",
            "cnn_dailymail 1",
        ]


# ---------------------------------------------------------------------------
# Arbitrary-dataset round-trips. We build a tiny on-disk dataset directory
# (``train``/``test`` parquet with a ``text`` column) and load it through the
# same non-registered ``load_dataset(path=...)`` branch a downloaded HF dataset
# would hit — keeping these unit tests fully offline rather than fetching
# ``hf-internal-testing/*`` fixtures from the Hub.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def make_toy_hf_dataset(tmp_path_factory):
    """Factory returning a local dataset-directory path with ``train``/``test`` splits."""
    pytest.importorskip("datasets")
    from datasets import Dataset

    def _make(prefix: str = "toy", num_rows: int = 10) -> str:
        d = tmp_path_factory.mktemp(prefix)
        for split in ("train", "test"):
            Dataset.from_dict(
                {"text": [f"{prefix} {split} sample {i}" for i in range(num_rows)]}
            ).to_parquet(str(d / f"{split}.parquet"))
        return str(d)

    return _make


def _dump_dataset_to_jsonl(name: str, split: str, path) -> str:
    from datasets import load_dataset

    ds = load_dataset(name, split=split)
    ds.to_json(str(path), lines=True)
    return str(path)


class TestLocalDatasetDirRoundTrips:
    """End-to-end coverage of the auto-detected (non-registered) dataset path."""

    def test_load_single_split_directly(self, make_toy_hf_dataset):
        dataset = make_toy_hf_dataset()
        samples = get_dataset_samples(dataset, num_samples=4, split="train")
        assert len(samples) == 4
        assert all(isinstance(s, str) and s for s in samples)

    def test_load_multiple_splits_directly(self, make_toy_hf_dataset):
        """``split=["train", "test"]`` divides ``num_samples`` across both splits."""
        dataset = make_toy_hf_dataset()
        samples = get_dataset_samples(dataset, num_samples=6, split=["train", "test"])
        assert len(samples) == 6
        # Default per-split is num_samples // n + remainder; for 6/2 → 3 from each.
        # We can't assert exact origin without re-reading, but both splits should
        # contribute, which we'll confirm by comparing against direct loads below.
        train_only = set(get_dataset_samples(dataset, num_samples=10, split="train"))
        test_only = set(get_dataset_samples(dataset, num_samples=10, split="test"))
        assert any(s in train_only for s in samples)
        assert any(s in test_only for s in samples)

    def test_default_split_is_train(self, make_toy_hf_dataset):
        dataset = make_toy_hf_dataset()
        default_samples = get_dataset_samples(dataset, num_samples=4)
        train_samples = get_dataset_samples(dataset, num_samples=4, split="train")
        assert default_samples == train_samples

    def test_zero_quota_split_is_not_loaded(self, monkeypatch, make_toy_hf_dataset):
        """1 sample over 2 splits → quotas [0, 1]: the zero-quota split is never opened."""
        datasets = pytest.importorskip("datasets")
        loaded, real_load_dataset = [], datasets.load_dataset

        def _spy(*args, **kwargs):
            loaded.append(kwargs.get("split"))
            return real_load_dataset(*args, **kwargs)

        monkeypatch.setattr(datasets, "load_dataset", _spy)
        get_dataset_samples(make_toy_hf_dataset(), num_samples=1, split=["train", "test"])
        assert loaded == ["test"]

    def test_download_to_jsonl_then_load(self, tmp_path, make_toy_hf_dataset):
        """Dump the dataset to JSONL, then reload it via the local-jsonl path."""
        dataset = make_toy_hf_dataset()
        jsonl_path = _dump_dataset_to_jsonl(dataset, "train", tmp_path / "train.jsonl")
        from_jsonl = get_dataset_samples(jsonl_path, num_samples=10)
        from_dir = get_dataset_samples(dataset, num_samples=10, split="train")
        assert from_jsonl == from_dir

    def test_dataloader_blending_two_datasets(self, tiny_tokenizer, make_toy_hf_dataset):
        """Two datasets concatenated via ``get_dataset_dataloader``."""
        loader = get_dataset_dataloader(
            dataset_name=[make_toy_hf_dataset("a"), make_toy_hf_dataset("b")],
            tokenizer=tiny_tokenizer,
            batch_size=4,
            num_samples=[3, 1],
            max_sample_length=16,
        )
        batches = list(loader)
        assert sum(b["input_ids"].shape[0] for b in batches) == 4

    def test_dataloader_mixing_dir_and_local_jsonl(
        self, tmp_path, tiny_tokenizer, make_toy_hf_dataset
    ):
        """Dataset directory blended with a local synthetic JSONL file."""
        local = _write_jsonl(tmp_path / "local.jsonl", [{"text": f"local {i}"} for i in range(2)])
        loader = get_dataset_dataloader(
            dataset_name=[make_toy_hf_dataset(), local],
            tokenizer=tiny_tokenizer,
            batch_size=5,
            num_samples=[3, 2],
            max_sample_length=16,
        )
        batches = list(loader)
        assert sum(b["input_ids"].shape[0] for b in batches) == 5


class TestVLMShardedIterable:
    """DP sharding of a streaming VLM calibration set: uneven per-rank counts deadlock calibration."""

    @pytest.fixture(autouse=True)
    def _needs_transformers(self):
        pytest.importorskip("transformers")

    @staticmethod
    def _counts(total: int, world: int, *, delivered: int | None = None) -> list[int]:
        """Per-rank counts when the stream delivers ``delivered`` items but ``total`` were asked for."""
        from modelopt.torch.utils.vlm_dataset_utils import (
            _HFDatasetsIterableWrapper,
            _ShardedIterable,
        )

        base = _HFDatasetsIterableWrapper(
            list(range(total if delivered is None else delivered)), num_samples=total
        )
        return [
            len(list(_ShardedIterable(base, rank=r, world=world, per_rank=total // world)))
            for r in range(world)
        ]

    @pytest.mark.parametrize("total", [1024, 1023, 1022, 510, 7])
    @pytest.mark.parametrize("world", [2, 4])
    def test_every_rank_gets_the_same_count(self, total, world):
        counts = self._counts(total, world)
        assert len(set(counts)) == 1, f"uneven shards {counts} for total={total} world={world}"
        assert counts[0] == total // world

    def test_shards_are_disjoint_and_ordered(self):
        from modelopt.torch.utils.vlm_dataset_utils import (
            _HFDatasetsIterableWrapper,
            _ShardedIterable,
        )

        base = _HFDatasetsIterableWrapper(list(range(20)), num_samples=20)
        shards = [list(_ShardedIterable(base, rank=r, world=4, per_rank=5)) for r in range(4)]
        assert shards[0][:3] == [0, 4, 8]
        flat = [x for s in shards for x in s]
        assert len(flat) == len(set(flat)), "shards overlap"

    @pytest.mark.parametrize(
        ("num_samples", "n_subsets"), [(1024, 3), (512, 3), (256, 3), (100, 7), (2, 3), (0, 3)]
    )
    def test_nemotron_subset_budget_sums_to_num_samples(self, num_samples, n_subsets):
        """A stream that delivers fewer than requested is what hands the sharder uneven counts."""
        from modelopt.torch.utils.nemotron_vlm_dataset_utils import subset_sample_targets

        subsets = [f"subset_{i}" for i in range(n_subsets)]
        targets = subset_sample_targets(num_samples, subsets)
        assert sum(targets.values()) == num_samples
        assert set(targets) == set(subsets)

    def test_short_stream_still_yields_equal_counts(self):
        """The stream can come up short (skipped shards, decode failures); ranks must stay in step."""
        counts = self._counts(total=64, world=4, delivered=57)
        assert counts == [16, 16, 16, 16], counts

    def test_accept_drops_rejected_items_and_pads_like_a_short_stream(self):
        """With the stream capped at ``per_rank * world`` (as the loaders do), a rejected item is
        never yielded and its rank pads instead, so every rank still yields ``per_rank`` items."""
        from modelopt.torch.utils.vlm_dataset_utils import (
            _HFDatasetsIterableWrapper,
            _ShardedIterable,
        )

        base = _HFDatasetsIterableWrapper(list(range(20)), num_samples=20)
        rejected = {5, 9}  # both on rank 1's stride (1, 5, 9, 13, 17)
        shards = []
        for r in range(4):
            shard = _ShardedIterable(
                base, rank=r, world=4, per_rank=5, accept=lambda x: None if x in rejected else x
            )
            if r == 1:
                with pytest.warns(UserWarning, match="3 of 5 usable samples for rank 1"):
                    shards.append(list(shard))
            else:
                shards.append(list(shard))
        assert [len(s) for s in shards] == [5, 5, 5, 5]
        assert not rejected & {x for s in shards for x in s}
        assert shards[1] == [1, 13, 17, 17, 17]

    def test_stream_shorter_than_world_is_rejected(self):
        """Fewer samples than ranks would leave some ranks with nothing to forward."""
        from modelopt.torch.utils.vlm_dataset_utils import (
            _HFDatasetsIterableWrapper,
            _ShardedIterable,
        )

        base = _HFDatasetsIterableWrapper([], num_samples=0)
        with pytest.raises(RuntimeError, match="no calibration samples"):
            list(_ShardedIterable(base, rank=0, world=2, per_rank=1))


def test_vlm_collate_inserts_image_token_a_text_only_template_drops(monkeypatch):
    """A chat template that cannot render image parts must still leave one image placeholder."""
    from PIL import Image

    from modelopt.torch.utils import vlm_dataset_utils

    example = {
        "messages": [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What?"}]}
        ],
        "image": Image.new("RGB", (8, 8)),
    }
    monkeypatch.setattr(vlm_dataset_utils, "_get_vlm_dataset", lambda *a, **k: [example])

    class _Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"] + "\n"  # str + list: what a text-only template does

    seen = {}

    class _Processor:
        image_token = "<image>"
        tokenizer = _Tokenizer()

        def __call__(self, text, images, **kwargs):
            seen["text"] = text
            return {"input_ids": torch.zeros(1, 1, dtype=torch.long)}

    loader = vlm_dataset_utils.get_vlm_dataset_dataloader(
        dataset_name="scienceqa", processor=_Processor(), num_samples=1
    )
    next(iter(loader))
    assert seen["text"] == ["<image>\nWhat?"]
