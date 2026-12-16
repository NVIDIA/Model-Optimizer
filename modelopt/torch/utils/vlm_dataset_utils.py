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

"""Utility functions for getting samples and dataloader for different VLM calibration datasets.

This module supports both:
- Small non-streaming VLM datasets (e.g., ScienceQA)
- Large streaming VLM datasets (e.g., Nemotron-VLM-Dataset-v2) where we want to avoid downloading everything.
"""

import contextlib
import copy
import inspect
import itertools
import warnings
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .fsdp2_utils import fsdp2_root_unsharded
from .logging import warn_rank_0
from .nemotron_vlm_dataset_utils import NemotronTarPlusJsonlIterable, list_repo_files_cached

# Use dict to store the config for each dataset.
# If we want to export more options to user like target languages, we need more standardized approach like dataclass.
SUPPORTED_VLM_DATASET_CONFIG: dict[str, dict[str, Any]] = {
    # Small dataset; good for tests and lightweight calibration
    "scienceqa": {"config": {"path": "derek-thomas/ScienceQA", "split": "train"}},
    # Large multi-subset dataset (use streaming to avoid downloading the entire dataset)
    "nemotron_vlm_dataset_v2": {
        "config": {"path": "nvidia/Nemotron-VLM-Dataset-v2", "split": "train", "streaming": True},
        # Document-centric subsets with in-repo media shards (charts + tables + diagrams/general),
        # a reasonable default for document/figure-heavy VLM benchmarks (e.g. MMMU). Subsets like
        # docvqa_cot/chartqa_cot are JSONL-only in the repo and require --vlm_image_root.
        "default_subsets": ["sparsetables", "plotqa_cot", "wiki_en"],
        # Cap tar shards per subset so the default download stays bounded (~9.5GB vs ~49GB for all).
        "max_shards": 1,
    },
}

__all__ = [
    "create_vlm_calibration_forward",
    "create_vlm_calibration_loop",
    "get_supported_vlm_datasets",
    "get_vlm_dataset_dataloader",
]


class _HFDatasetsIterableWrapper(torch.utils.data.IterableDataset):
    """Wrap a HF streaming IterableDataset to be compatible with torch DataLoader."""

    def __init__(self, hf_iterable, num_samples: int):
        super().__init__()
        self._hf_iterable = hf_iterable
        self._num_samples = num_samples

    def __iter__(self):
        return itertools.islice(iter(self._hf_iterable), self._num_samples)

    def __len__(self):
        return self._num_samples


class _ShardedIterable(torch.utils.data.IterableDataset):
    """Shard an iterable dataset across ranks by strided iteration (rank ``r`` of ``world``).

    Disjoint shards require every rank to iterate the same order, so the underlying stream must be
    seeded identically across ranks (as our VLM datasets are).
    """

    def __init__(self, base, rank: int, world: int, per_rank: int, accept=None):
        super().__init__()
        self._base = base
        self._rank = rank
        self._world = world
        self._per_rank = per_rank
        self._accept = accept

    def __iter__(self):
        # Yield exactly ``per_rank`` items: a rank left short blocks its peers forever on the next
        # collective. Do not derive the count from ``len(base)`` -- streaming sources define no
        # ``__len__``, and those that do report the requested count rather than what they deliver.
        # Streams can come up short (skipped shards, decode failures), so pad by repeating.
        count = 0
        last = None
        for item in itertools.islice(iter(self._base), self._rank, None, self._world):
            if count >= self._per_rank:
                return
            # Runs on this rank's own stride, so a rejected sample is dropped here (and made up for
            # by the padding below) rather than reaching the collate, where an all-rejected batch
            # would raise on this rank only.
            if self._accept is not None:
                item = self._accept(item)
                if item is None:
                    continue
            last = item
            count += 1
            yield item
        if count < self._per_rank:
            if count == 0:
                raise RuntimeError(
                    f"Rank {self._rank} received no calibration samples "
                    f"(need {self._per_rank}); the dataset stream is empty."
                )
            # Any rank can be short, so warn from this one rather than from rank 0 only.
            warnings.warn(
                f"Calibration stream delivered {count} of {self._per_rank} usable samples for rank "
                f"{self._rank}; repeating the last sample to keep ranks in step."
            )
            for _ in range(self._per_rank - count):
                yield last


def _extract_text_from_messages(messages: Any) -> str | None:
    """Best-effort extraction of a user text prompt from a chat-style `messages` field."""
    if not isinstance(messages, list):
        return None
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            # Common multimodal format: [{"type":"image"}, {"type":"text","text":"..."}]
            texts = [
                part["text"]
                for part in content
                if isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ]
            if texts:
                return "\n".join(texts)
    return None


def _messages_up_to_last_user(messages: Any) -> list[dict[str, Any]] | None:
    """Return messages truncated to the last user turn (inclusive)."""
    if not isinstance(messages, list):
        return None
    last_user_idx = None
    for i, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            last_user_idx = i
    if last_user_idx is None:
        return None
    trimmed = messages[: last_user_idx + 1]
    return [m for m in trimmed if isinstance(m, dict)]


def _extract_first_image_from_messages(messages: Any) -> Any:
    """Best-effort extraction of an image object from a chat-style `messages` field."""
    if not isinstance(messages, list):
        return None
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not (isinstance(part, dict) and part.get("type") == "image"):
                continue
            # Common keys used by HF datasets / chat templates
            for key in ("image", "images", "value", "data", "path", "image_url", "url"):
                if key in part:
                    val = part[key]
                    if isinstance(val, list) and val:
                        return val[0]
                    return val
            # Fallback: return the dict itself (some processors may accept it)
            return part
    return None


def _extract_image_ref_from_example(example: dict[str, Any]) -> Any:
    """Best-effort extraction of an image reference from a dataset example."""
    img = example.get("image")
    if img is None:
        img = example.get("images")
    if img is None:
        img = _extract_first_image_from_messages(example.get("messages"))
    return img


def _maybe_load_image(image_obj: Any, repo_id: str | None, image_root: str | Path | None) -> Any:
    """Convert common image references (path/bytes) into a PIL image if possible.

    For some streaming datasets, images are stored as file paths inside the dataset repo.
    In that case, we lazily download just the referenced files via `hf_hub_download`.
    """
    if image_obj is None:
        return None

    # If it's a list, take the first (some formats store a list for multi-image samples).
    if isinstance(image_obj, list) and image_obj:
        image_obj = image_obj[0]

    # Path-like reference
    if isinstance(image_obj, str):
        # First, try resolving against a local image root (best option for datasets that only ship JSONL refs).
        if image_root is not None:
            try:
                from PIL import Image

                local_path = Path(image_root) / image_obj
                if local_path.exists():
                    return Image.open(local_path).convert("RGB")
            except Exception:
                pass

        if repo_id is None:
            return image_obj
        try:
            from huggingface_hub import hf_hub_download
            from PIL import Image

            local_path = hf_hub_download(repo_id=repo_id, filename=image_obj, repo_type="dataset")
            return Image.open(local_path).convert("RGB")
        except Exception:
            return None

    # Dict-like reference (common in chat content items)
    if isinstance(image_obj, dict):
        # bytes payload
        if "bytes" in image_obj and isinstance(image_obj["bytes"], (bytes, bytearray)):
            try:
                from PIL import Image

                return Image.open(BytesIO(image_obj["bytes"])).convert("RGB")
            except Exception:
                return None

        # path/url-ish payloads
        for key in ("path", "image", "image_path", "file", "url", "image_url"):
            if key in image_obj and isinstance(image_obj[key], str):
                return _maybe_load_image(image_obj[key], repo_id=repo_id, image_root=image_root)

    # If it's already a PIL/numpy/torch image-like object, just return it and let the processor validate.
    return image_obj


def _get_vlm_dataset(
    dataset_name: str,
    num_samples: int,
    require_image: bool = True,
    subsets: list[str] | None = None,
    shuffle_buffer_size: int = 10_000,
    seed: int = 42,
    use_media_shards: bool = True,
    max_shards: int | None = None,
):
    """Load a portion of train dataset with the dataset name and a given size.

    Args:
        dataset_name: Name of the dataset to load.
        num_samples: Number of samples to load from the dataset.
        require_image: If True, keep only samples that have an image field.
        subsets: Optional subset/config names for multi-subset datasets (e.g., Nemotron-VLM-Dataset-v2).
        shuffle_buffer_size: Shuffle buffer size for streaming datasets (higher is "more random").
        seed: RNG seed for streaming dataset shuffle.
        use_media_shards: If True, prefer reading in-repo `media/shard_*.tar` files when available.
        max_shards: Optional cap on the number of tar shards to download/use.

    Returns:
        A hugging face Dataset.
    """
    from datasets import interleave_datasets, load_dataset

    # Load the dataset
    if dataset_name in SUPPORTED_VLM_DATASET_CONFIG:
        cfg = SUPPORTED_VLM_DATASET_CONFIG[dataset_name]["config"].copy()
        streaming = bool(cfg.pop("streaming", False))
        if max_shards is None:
            max_shards = SUPPORTED_VLM_DATASET_CONFIG[dataset_name].get("max_shards")

        if dataset_name == "nemotron_vlm_dataset_v2":
            # This dataset contains many subsets; load only the requested ones via `name=...`.
            if not subsets:
                subsets = SUPPORTED_VLM_DATASET_CONFIG[dataset_name].get("default_subsets", [])
            if not subsets:
                raise ValueError("No VLM subsets provided for nemotron_vlm_dataset_v2.")

            repo_id = cfg["path"]

            # Prefer in-repo media tar shards when present. HF `datasets` streaming alone does not join media.
            if use_media_shards:
                all_files = list_repo_files_cached(repo_id, repo_type="dataset")
                shard_paths: list[str] = []
                for subset in subsets:
                    prefix = f"{subset}/media/"
                    shard_paths.extend(
                        [
                            p
                            for p in all_files
                            if p.startswith(prefix) and p.lower().endswith(".tar")
                        ]
                    )

                shard_paths = sorted(set(shard_paths))
                if shard_paths:
                    return NemotronTarPlusJsonlIterable(
                        repo_id=repo_id,
                        subsets=subsets,
                        shard_paths=shard_paths,
                        num_samples=num_samples,
                        seed=seed,
                        shuffle_buffer_size=shuffle_buffer_size,
                        max_shards=max_shards,
                    )

            # Load each subset as a separate (streaming) dataset, then interleave.
            streams = [
                load_dataset(
                    cfg["path"],
                    name=subset,
                    split=cfg.get("split", "train"),
                    streaming=streaming,
                )
                for subset in subsets
            ]
            try:
                ds = interleave_datasets(streams)
            except Exception:
                # Fallback: round-robin by chaining (less balanced than interleave).
                ds = itertools.chain.from_iterable(streams)
        else:
            dataset = load_dataset(**cfg, streaming=streaming)
            split = cfg.get("split", "train")
            ds = dataset[split] if hasattr(dataset, "__getitem__") and split in dataset else dataset
    else:
        raise NotImplementedError(
            f"dataset {dataset_name} is not supported. Please use one of the following:"
            f" {get_supported_vlm_datasets()}."
        )

    # Streaming datasets: shuffle with a bounded buffer for sample diversity
    if streaming:
        with contextlib.suppress(Exception):
            ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer_size)

    if require_image:
        # Keep only samples with a non-null image field (ScienceQA has both).
        with contextlib.suppress(Exception):
            ds = ds.filter(
                lambda ex: (
                    ex.get("image", None) is not None
                    or ex.get("images", None) is not None
                    or _extract_image_ref_from_example(ex) is not None
                )
            )

    # Select the first `num_samples` entries (or fewer if dataset is smaller).
    try:
        return ds.select(range(min(num_samples, len(ds))))
    except Exception:
        # For streaming/iterable datasets without __len__/select, wrap for DataLoader iteration.
        return _HFDatasetsIterableWrapper(ds, num_samples=num_samples)


def get_supported_vlm_datasets() -> list[str]:
    """Retrieves a list of vlm datasets supported.

    Returns:
        A list of strings, where each string is the name of a supported dataset.

    Example usage:

    .. code-block:: python

        from modelopt.torch.utils import get_supported_vlm_datasets

        print("Supported datasets:", get_supported_vlm_datasets())
    """
    return list(SUPPORTED_VLM_DATASET_CONFIG.keys())


def get_vlm_dataset_dataloader(
    dataset_name: str = "scienceqa",
    processor: Any = None,
    batch_size: int = 1,
    num_samples: int = 512,
    device: str | torch.device | None = None,
    require_image: bool = True,
    subsets: list[str] | None = None,
    shuffle_buffer_size: int = 10_000,
    seed: int = 42,
    image_root: str | Path | None = None,
    use_media_shards: bool = True,
    max_shards: int | None = None,
    dp_size: int = 1,
    dp_rank: int = 0,
) -> DataLoader:
    """Get a dataloader with the dataset name and processor of the target model.

    Args:
        dataset_name: Name of the dataset to load.
        processor: Processor used for encoding images and text data.
        batch_size: Batch size of the returned dataloader.
        num_samples: Number of samples from the dataset.
        device: Device to move returned tensors to. If None, keep on CPU.
        require_image: If True, keep only samples that have an image field.
        dp_size: Data-parallel world size; if > 1, the dataset is sharded across DP ranks.
        dp_rank: This process's rank within the data-parallel group.

    Returns:
        An instance of dataloader.
    """
    assert processor is not None, "Please provide a valid processor."

    # Optional: allow callers to set a local image root for datasets that only ship JSON references.
    # We store it on the processor instance to avoid threading it through a bunch of nested closures.
    if image_root is not None:
        setattr(processor, "_modelopt_vlm_image_root", image_root)

    if device is not None:
        device = torch.device(device)

    dataset = _get_vlm_dataset(
        dataset_name,
        num_samples=num_samples,
        require_image=require_image,
        subsets=subsets,
        shuffle_buffer_size=shuffle_buffer_size,
        seed=seed,
        use_media_shards=use_media_shards,
        max_shards=max_shards,
    )

    # Generic HF ProcessorMixin / AutoProcessor path: tokenize & process images at collate-time.
    # For Nemotron VLM datasets, we prefer to follow the model-card flow:
    #   prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    #   inputs = processor(text=[prompt], images=[pil_image], ...)

    def _load_example_image(ex: dict[str, Any]) -> Any:
        repo_id = None
        if dataset_name == "nemotron_vlm_dataset_v2":
            repo_id = SUPPORTED_VLM_DATASET_CONFIG[dataset_name]["config"]["path"]
        image_root = getattr(processor, "_modelopt_vlm_image_root", None)
        return _maybe_load_image(
            _extract_image_ref_from_example(ex), repo_id=repo_id, image_root=image_root
        )

    def _accept(ex: dict[str, Any]) -> dict[str, Any] | None:
        img = _load_example_image(ex)
        return None if require_image and img is None else {**ex, "_image": img}

    def _collate_fn(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor] | dict[str, Any]:
        pairs: list[tuple[str, Any]] = []
        for ex in examples:
            messages = ex.get("messages")

            # Image extraction (already decoded when the per-rank filter ran)
            img = ex["_image"] if "_image" in ex else _load_example_image(ex)
            if require_image and img is None:
                continue

            # Prompt extraction
            prompt = None
            tok = getattr(processor, "tokenizer", None)

            # Datasets that ship images but no chat-style ``messages`` (e.g. ScienceQA) would
            # otherwise fall back to a text-only prompt with no image placeholder, so the processor
            # emits no image tokens and the VLM forward fails. Synthesize a single user turn with an
            # image part + the question text so the chat template emits the image token(s).
            if messages is None and img is not None:
                question = ex.get("question") or "Describe this image in detail."
                messages = [
                    {
                        "role": "user",
                        "content": [{"type": "image"}, {"type": "text", "text": question}],
                    }
                ]

            if tok is not None and messages is not None:
                trimmed = _messages_up_to_last_user(messages) or []
                # For some Nemotron-style templates, the image content expects an empty string.
                # Keep the actual image path separate for loading; blank it in the prompt message.
                prompt_msgs = copy.deepcopy(trimmed)
                for msg in prompt_msgs:
                    content = msg.get("content")
                    if isinstance(content, list):
                        for part in content:
                            if isinstance(part, dict) and part.get("type") == "image":
                                part["image"] = ""
                with contextlib.suppress(Exception):
                    prompt = tok.apply_chat_template(
                        prompt_msgs, tokenize=False, add_generation_prompt=True
                    )

            if prompt is None:
                # Fallback: best-effort question-only prompt.
                q = ex.get("question")
                if q is None and messages is not None:
                    q = _extract_text_from_messages(messages)
                prompt = q or "Describe the image."
                # A chat template that cannot render image parts leaves no placeholder, so the
                # processor emits no image tokens and the forward rejects the image features.
                image_token = getattr(processor, "image_token", None)
                if img is not None and isinstance(image_token, str) and image_token not in prompt:
                    prompt = f"{image_token}\n{prompt}"

            pairs.append((prompt, img))

        if not pairs:
            raise ValueError(
                "No usable images found in the current batch. "
                "If you're using JSONL-only subsets (e.g., docvqa_cot/chartqa_cot), provide "
                "`--vlm_image_root <dir>` so referenced paths can be resolved. "
                "If you're using asset-included subsets, keep media shard loading enabled "
                "(default) and consider increasing `--vlm_max_shards`."
            )

        prompts, images = zip(*pairs)

        kwargs: dict[str, Any] = {
            "text": list(prompts),
            "images": list(images),
            "return_tensors": "pt",
            "padding": True,
        }
        # No truncation: it clips image tokens and breaks the VLM forward
        enc = processor(**kwargs)

        # Some processors return BatchEncoding; normalize to plain dict of tensors.
        if hasattr(enc, "data"):
            enc = enc.data
        out: dict[str, Any] = dict(enc)

        # Move tensors to device if requested.
        if device is not None:
            for k, v in list(out.items()):
                if torch.is_tensor(v):
                    out[k] = v.to(device)
        return out

    # Data-parallel sharding: DistributedSampler for map-style datasets, strided iteration for
    # iterable/streaming ones (each rank then processes ~num_samples / dp_size samples).
    sampler = None
    if dp_size > 1:
        # Discriminate on dataset kind, not __len__: the streaming wrapper is an IterableDataset
        # that also defines __len__, and DataLoader rejects a sampler on an IterableDataset.
        if isinstance(dataset, torch.utils.data.IterableDataset):
            if num_samples < dp_size:
                raise ValueError(
                    f"num_samples ({num_samples}) must be at least the data-parallel size "
                    f"({dp_size}); otherwise some ranks get no calibration samples."
                )
            dataset = _ShardedIterable(
                dataset,
                rank=dp_rank,
                world=dp_size,
                per_rank=num_samples // dp_size,
                accept=_accept,
            )
        else:
            from torch.utils.data.distributed import DistributedSampler

            if require_image:
                warn_rank_0(
                    "Map-style datasets are sharded without the per-rank image filter: a batch "
                    "whose images all fail to load raises on that rank only, and the other ranks "
                    "wait in their next collective."
                )
            sampler = DistributedSampler(dataset, num_replicas=dp_size, rank=dp_rank, shuffle=False)

    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, shuffle=False, collate_fn=_collate_fn
    )


def create_vlm_calibration_forward(full_model):
    """Return ``forward(batch)``, which runs one multimodal calibration batch through the VLM.

    It filters the batch kwargs to the parameters the model's forward accepts, then calls the
    appropriate forward method. :func:`create_vlm_calibration_loop` runs it over a dataloader; an
    expert-parallel run hands it to ``distributed_forward_loop`` instead.

    Args:
        full_model: The full VLM model

    Returns:
        A function that runs one batch through ``full_model``
    """
    # Imported here: modelopt.torch.models imports modelopt.torch.utils, which imports this module.
    from modelopt.torch.models.hf import forward_calibration_batch

    # Check if model is encoder-decoder (needs decoder_input_ids instead of input_ids)
    is_enc_dec = getattr(full_model.config, "is_encoder_decoder", False)

    # Inspect model's forward signature to determine what parameters it accepts
    forward_params = inspect.signature(full_model.forward).parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in forward_params.values())
    allowed_keys = set(forward_params.keys())

    def forward(batch):
        # For encoder-decoder models, rename input_ids → decoder_input_ids
        # and disable KV caching to avoid tuple index errors in decoder layers
        if is_enc_dec and "input_ids" in batch and "pixel_values" in batch:
            batch["decoder_input_ids"] = batch.pop("input_ids")
            if "attention_mask" in batch:
                batch["decoder_attention_mask"] = batch.pop("attention_mask")
            batch["use_cache"] = False

        # Filter batch to only include parameters the model accepts
        if accepts_kwargs:
            call_kwargs = batch
        else:
            call_kwargs = {k: v for k, v in batch.items() if k in allowed_keys}
        # Remove None values
        call_kwargs = {k: v for k, v in call_kwargs.items() if v is not None}

        # A model whose plugin has its own calibration forward runs the batch itself.
        if not forward_calibration_batch(full_model, call_kwargs):
            full_model(**call_kwargs)

    return forward


def create_vlm_calibration_loop(full_model, calib_dataloader):
    """Create a calibration loop for VLM models that handles multimodal inputs.

    It runs every batch through :func:`create_vlm_calibration_forward`. An expert-parallel model
    calibrates through ``distributed_forward_loop`` instead, handed that forward and the experts'
    ``ep_mesh``, as ``hf_ptq.py`` does: on transformers 5.16 and later, quantizer insertion drops
    the experts' all-to-all forwards, which that loop re-installs before the first batch and this
    one does not.

    Args:
        full_model: The full VLM model
        calib_dataloader: DataLoader yielding multimodal batches

    Returns:
        A calibration function that can be passed to mtq.quantize()
    """

    def calibrate_loop(_model):
        forward = create_vlm_calibration_forward(full_model)
        full_model.eval()
        # The safe-forward branch calls submodules directly, skipping the FSDP2 root's pre-forward.
        with torch.no_grad(), fsdp2_root_unsharded(full_model):
            for batch in calib_dataloader:
                forward(batch)

    return calibrate_loop
