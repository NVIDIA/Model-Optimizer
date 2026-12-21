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

"""Layerwise calibration layer patching, activation capture, and checkpoint save/resume.

This module provides :class:`LayerActivationCollector`, a stateful helper that
patches decoder layers with a skip / run / capture strategy for efficient
layer-by-layer calibration, and :class:`_CheckpointState` for persisting
per-layer calibration progress to disk.

It also hosts the helpers that read and retarget a quantize config's ``layerwise``
blocks: which entry exports per layer, where a run resumes, and where its shards go.
"""

import copy
import functools
import hashlib
import json
import os
import shutil
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import torch
import torch.nn as nn
from torch.utils._pytree import tree_leaves

from modelopt.torch.opt.searcher import ForwardLoop
from modelopt.torch.utils import (
    clear_cuda_cache,
    get_available_gpu_memory,
    get_process_gpus,
    print_rank_0,
    warn_rank_0,
)
from modelopt.torch.utils import distributed as dist
from modelopt.torch.utils.dataset_utils import _disable_use_cache
from modelopt.torch.utils.network import (
    bind_forward_method,
    get_module_device,
    unpatch_forward_method,
)
from modelopt.torch.utils.serialization import safe_load, safe_save

from .core_utils import has_accelerate_offload

__all__ = [
    "LayerActivationCollector",
    "default_layerwise_resume_dir",
    "detect_resume_point",
    "get_max_layerwise_batch_size",
    "layerwise_blocks",
    "layerwise_export_block",
    "layerwise_export_requested",
    "needs_checkpoint_path_update",
    "recipe_layerwise_blocks",
    "resolve_checkpoint_dir",
    "set_layerwise_export_dir",
]


class _EarlyStopForwardError(Exception):
    """Raised to halt the forward pass after capturing layer inputs."""


@dataclass
class _LayerCalibState:
    """Mutable per-layer state used during layerwise calibration.

    Attached to each decoder layer as ``_layerwise_calib`` and accessed by the
    patched forward to decide skip / run / capture / original behaviour.
    """

    mode: str = "original"
    name: str = ""
    cached_inputs: deque = field(default_factory=deque)
    collected_inputs: list = field(default_factory=list)
    output_meta: tuple | None = None
    # Where the inputs arrived before capture moved them to the CPU; replays move them back.
    input_device: torch.device | None = None


class _SkipLayer(nn.Module):
    """Parameter-free stand-in that skips or forwards through a decoder layer.

    Replaces the real layer in the ModuleList so that framework hooks
    (accelerate, FSDP2, etc.) have no parameters to transfer. Holds a
    reference to the original layer for restoration during cleanup.
    """

    def __init__(self, original: nn.Module, *, forward_original: bool = False):
        super().__init__()
        # Bypass nn.Module.__setattr__ to avoid registering original as a submodule.
        object.__setattr__(self, "_original", original)
        self._forward_original = forward_original
        self._layerwise_calib = _LayerCalibState(mode="skip")

    _PROXY_BLOCKLIST = frozenset({"_hf_hook", "_old_forward"})

    def __getattr__(self, name: str):
        # Proxy non-special attribute lookups to the original layer so that
        # parent-model code that accesses layer-level attributes (e.g.,
        # NemotronH's ``block_type``) still works when the layer is replaced
        # with a _SkipLayer.  Accelerate hook attrs are blocked so the
        # framework does not attempt to manage this parameter-free stand-in.
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name in self._PROXY_BLOCKLIST:
                raise
            return getattr(object.__getattribute__(self, "_original"), name)

    def forward(self, *args, **kwargs):
        if self._forward_original:
            return self._original(*args, **kwargs)
        return LayerActivationCollector._zeros_from_meta(
            self._original._layerwise_calib.output_meta
        )


@contextmanager
def _hide_modules_from_traversal(slots: Sequence[tuple[nn.Module, str, nn.Module]]):
    """Retain forward behavior while hiding registered modules from traversal and state dicts."""
    proxies = {id(child): _SkipLayer(child, forward_original=True) for _, _, child in slots}

    try:
        for parent, child_name, child in slots:
            parent._modules[child_name] = proxies[id(child)]
        yield
    finally:
        for parent, child_name, child in slots:
            parent._modules[child_name] = child


class _OutsideQuantizerCalibrator:
    """Calibrate enabled quantizers outside the layerwise decoder subtrees."""

    def __init__(
        self,
        model: nn.Module,
        transformer_layers: Sequence[nn.Module],
        forward_loop: ForwardLoop,
        calib_func: Callable,
        calib_kwargs: dict[str, Any],
        qdq_from_prev: bool,
    ):
        self.model = model
        self.transformer_layers = transformer_layers
        self.forward_loop = forward_loop
        self.calib_func = calib_func
        self.calib_kwargs = calib_kwargs
        self.qdq_from_prev = qdq_from_prev

        # Inline import breaks nn -> qtensor -> utils -> layerwise_calib import cycle.
        from ..nn import TensorQuantizer

        layer_ids = {id(layer) for layer in transformer_layers}
        self.transformer_layer_slots = [
            (parent, child_name, child)
            for parent in tuple(model.modules())
            for child_name, child in parent._modules.items()
            if child is not None and id(child) in layer_ids
        ]

        with _hide_modules_from_traversal(self.transformer_layer_slots):
            self.enabled = any(
                isinstance(module, TensorQuantizer) and module.is_enabled
                for module in model.modules()
            )

    def calibrate(self):
        """Calibrate outside quantizers while decoder state is hidden from caller traversal."""
        if not self.enabled:
            return

        if has_accelerate_offload(self.model):
            warn_rank_0(
                "Layerwise calibration found enabled quantizers outside transformer layers. "
                "Calibrating them may be slow because CPU- or disk-offloaded decoder weights "
                "can be transferred for every batch."
            )

        with _hide_modules_from_traversal(self.transformer_layer_slots):
            if self.qdq_from_prev:
                self.calib_func(self.model, self.forward_loop, **self.calib_kwargs)
                return

            # Inline import breaks conversion -> utils -> layerwise_calib import cycle.
            from ..conversion import set_quantizer_by_cfg_context

            with ExitStack() as stack:
                for layer in self.transformer_layers:
                    stack.enter_context(
                        set_quantizer_by_cfg_context(
                            layer, [{"quantizer_name": "*", "enable": False}]
                        )
                    )
                self.calib_func(self.model, self.forward_loop, **self.calib_kwargs)


class LayerActivationCollector:
    """Collects layer activations for layerwise (layer-by-layer) calibration.

    Each decoder layer is patched with a unified forward whose behaviour is
    governed by a per-layer :class:`_LayerCalibState`:

    * **skip** — return a zero-filled meta-device dummy whose shape and type
      match the layer's real output (reconstructed from lightweight metadata).
      No computation or real-device allocation is performed. Tuple/list
      structure is preserved for parent code that unpacks outputs, but
      real-device inter-layer tensor operations are intentionally unsupported.
      These meta placeholders are used unconditionally (not gated by
      ``calib_mutates_weights``): a model whose parent ``forward`` runs
      real-device ops on the hidden state *between* decoder blocks is not
      supported by layerwise calibration — use non-layerwise calibration for it.
    * **run** — replay previously captured inputs through the original forward,
      ignoring whatever the parent passes in.  Only the just-calibrated layer
      uses this mode, so its output reflects updated weights.
    * **capture** — record ``(args, kwargs)`` on the CPU and raise
      ``_EarlyStopForwardError`` to halt the forward pass early.
    * **original** — call the original forward, with the inputs on the device the
      layer's captured inputs arrived on.

    Because the *run* layer discards upstream values, skip-layer outputs are
    never consumed for real computation.
    """

    _decoder_layer_support: list[tuple[Any, Any]] = []
    _LAYER_ATTR = "_layerwise_calib"

    def __init__(self, model: nn.Module, status_callback: Callable[[str], None] | None = None):
        """Initialize the collector for the given model."""
        self.model = model
        self._decoder_layers: nn.ModuleList | None = None
        self._layer_to_idx: dict[nn.Module, int] = {}
        self._patched = False
        self._status_callback = status_callback

    def _swap_to_dummy(self, idx: int):
        """Replace decoder layer *idx* with a parameter-free dummy.

        ``output_meta`` is intentionally preserved on the original layer: the
        ``_SkipLayer`` reads it to produce correctly shaped placeholder outputs
        for the parent forward pass.
        """
        assert self._decoder_layers is not None
        layer = self._decoder_layers[idx]
        layer._layerwise_calib.mode = "skip"
        layer._layerwise_calib.cached_inputs.clear()
        self._decoder_layers[idx] = _SkipLayer(layer)

    @staticmethod
    def get_decoder_layers(model: nn.Module) -> nn.ModuleList | None:
        """Return decoder layers supported by layerwise calibration."""
        for is_supported, discoverer in LayerActivationCollector._decoder_layer_support:
            if not is_supported(model):
                continue
            decoder_layers = discoverer(model)
            if decoder_layers is not None:
                return decoder_layers
        return None

    @staticmethod
    def is_supported(model: nn.Module) -> bool:
        """Whether the model supports decoder-layer layerwise calibration."""
        return LayerActivationCollector.get_decoder_layers(model) is not None

    @classmethod
    def register_decoder_layer_support(cls, is_supported: Any, discoverer: Any):
        """Register a (predicate, discoverer) pair for decoder-layer detection."""
        entry = (is_supported, discoverer)
        if entry not in cls._decoder_layer_support:
            cls._decoder_layer_support.append(entry)

    @staticmethod
    def _extract_output_meta(output):
        """Extract lightweight (shape, dtype, device) metadata from a layer output.

        Recursively handles tensors, tuples, lists, and non-tensor values (e.g. None).
        The returned structure can be passed to ``_zeros_from_meta`` to reconstruct a
        zero-filled output with identical structure, shape, and dtype. Tensor
        placeholders are allocated on the meta device; the recorded device is kept
        in metadata for checkpoint compatibility.
        """
        if isinstance(output, torch.Tensor):
            return ("tensor", output.shape, output.dtype, output.device)
        if isinstance(output, tuple):
            return (
                "tuple",
                tuple(LayerActivationCollector._extract_output_meta(o) for o in output),
            )
        if isinstance(output, list):
            return ("list", [LayerActivationCollector._extract_output_meta(o) for o in output])
        return ("other", output)

    @staticmethod
    def _zeros_from_meta(meta):
        """Reconstruct a zero-filled meta placeholder from ``_extract_output_meta`` metadata."""
        tag = meta[0]
        if tag == "tensor":
            _, shape, dtype, _device = meta
            return torch.zeros(shape, dtype=dtype, device=torch.device("meta"))
        if tag == "tuple":
            return tuple(LayerActivationCollector._zeros_from_meta(m) for m in meta[1])
        if tag == "list":
            return [LayerActivationCollector._zeros_from_meta(m) for m in meta[1]]
        # "other" values are lightweight non-tensors (e.g. None, small scalars).
        # Returned directly (not copied); safe because skip-mode outputs are
        # immediately discarded by the downstream run-mode layer.
        return meta[1]

    def _patch_all_layers(self, decoder_layers: nn.ModuleList | None = None):
        """Bind the unified forward to every decoder layer and the model. Called once.

        Args:
            decoder_layers: Pre-resolved decoder layers. If *None*, layers are
                discovered via :meth:`get_decoder_layers`.
        """

        def _patched_forward(self, *args, **kwargs):
            info: _LayerCalibState = self._layerwise_calib

            if info.mode == "skip":
                if info.output_meta is None:
                    raise RuntimeError(
                        f"Layer {info.name} is in 'skip' mode but has no output_meta. "
                        "This indicates a state-machine bug: the layer should have run "
                        "in 'run' mode (which sets output_meta) before transitioning to 'skip'."
                    )
                return LayerActivationCollector._zeros_from_meta(info.output_meta)

            if info.mode == "run":
                assert info.cached_inputs, (
                    f"Layer {info.name} is in 'run' mode but has no cached inputs to replay."
                )
                real_args, real_kwargs = _move_to_device(
                    info.cached_inputs.popleft(), info.input_device
                )
                output = self._original_forward(*real_args, **real_kwargs)
                info.output_meta = LayerActivationCollector._extract_output_meta(output)
                return output

            if info.mode == "capture":
                # Held on the CPU: every sample is kept until the next layer is done, so on the
                # GPU the cache would grow with the calibration set however small the batch.
                info.input_device = next(
                    (t.device for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)),
                    None,
                )
                info.collected_inputs.append(_move_to_device((args, kwargs), torch.device("cpu")))
                raise _EarlyStopForwardError()

            if info.input_device is not None:
                # Replays pass CPU-held inputs in; an input already on the device stays put.
                args, kwargs = _move_to_device((args, kwargs), info.input_device)
            return self._original_forward(*args, **kwargs)

        if decoder_layers is not None:
            self._decoder_layers = decoder_layers
        else:
            self._decoder_layers = self.get_decoder_layers(self.model)
        assert self._decoder_layers is not None

        self._layer_to_idx = {layer: i for i, layer in enumerate(self._decoder_layers)}
        module_to_name = {m: name for name, m in self.model.named_modules()}

        try:
            for layer in self._decoder_layers:
                layer._layerwise_calib = _LayerCalibState(
                    name=module_to_name.get(layer, type(layer).__name__),
                )
                bind_forward_method(layer, _patched_forward, "_original_forward")

            # A VLM wrapper and its language model are both patched, and the wrapper's forward calls the
            # language model's. Only the outermost call may turn the stop into ``None``: if the inner one
            # did, the wrapper would go on running its own code on a ``None`` output.
            depth = [0]

            def _early_stop_forward(module_self, *args, **kwargs):
                depth[0] += 1
                try:
                    return module_self._original_forward(*args, **kwargs)
                except _EarlyStopForwardError:
                    if depth[0] > 1:
                        raise
                    return None
                except torch.cuda.OutOfMemoryError as e:
                    # The forward loop would split the data batch and retry, but the layer in 'run'
                    # mode replays the batch it cached at full size, one cached batch per call: a
                    # retry cannot shrink it and would replay the next batch's inputs instead.
                    raise RuntimeError(
                        "Layerwise calibration ran out of GPU memory. Splitting the batch now "
                        "cannot help, since each decoder layer replays its cached inputs at the "
                        "size they were cached with; rerun with a smaller calibration batch size."
                    ) from e
                except RuntimeError as e:
                    if "meta" not in str(e).lower():
                        raise
                    raise RuntimeError(
                        "Layerwise calibration represents skipped decoder layers with "
                        "meta-device placeholder outputs, so it does not support models "
                        "that run real-device operations on the hidden state between "
                        "decoder blocks. Use non-layerwise calibration for this "
                        "architecture."
                    ) from e
                finally:
                    depth[0] -= 1

            for root in self._early_stop_roots():
                bind_forward_method(root, _early_stop_forward, "_original_forward")
        except Exception:
            self._cleanup_layers()
            raise

        self._patched = True

    def _early_stop_roots(self) -> list[nn.Module]:
        """Modules whose forward ends the pass early.

        The model, plus the language model of a VLM wrapper, which text calibration drives directly.
        """
        roots = [self.model]
        lm = getattr(self.model, "language_model", None)
        if (
            isinstance(lm, nn.Module)
            and self._decoder_layers
            and any(m is self._decoder_layers[0] for m in lm.modules())
        ):
            roots.append(lm)
        return roots

    def _cleanup_layers(self):
        """Best-effort cleanup of any patched layers and model forward."""
        if self._decoder_layers is not None:
            for idx, layer in enumerate(self._decoder_layers):
                if isinstance(layer, _SkipLayer):
                    self._decoder_layers[idx] = layer._original

        for root in self._early_stop_roots():
            if hasattr(root, "_original_forward"):
                unpatch_forward_method(root, "_original_forward")

        if self._decoder_layers is not None:
            for layer in self._decoder_layers:
                if hasattr(layer, "_original_forward"):
                    unpatch_forward_method(layer, "_original_forward")
                if hasattr(layer, self._LAYER_ATTR):
                    delattr(layer, self._LAYER_ATTR)

    def _unpatch_all_layers(self):
        """Restore original forwards and clean up state attributes. Called once."""
        if not self._patched:
            return
        self._cleanup_layers()
        self._patched = False

    def _set_layer_states(self, layer_idx: int):
        """Transition layer modes for the next calibration step.

        When calibrating layer *i*, three transitions happen:

        * Layer ``i - 2`` → **skip** (fully done, free its cached inputs).
        * Layer ``i - 1`` → **run** (replay captured inputs with calibrated weights).
        * Layer ``i``     → **capture** (record inputs, then early-stop).
        """
        assert self._decoder_layers is not None

        if layer_idx > 1:
            idx = layer_idx - 2
            if not isinstance(self._decoder_layers[idx], _SkipLayer):
                self._swap_to_dummy(idx)

        if layer_idx > 0:
            prev = self._decoder_layers[layer_idx - 1]._layerwise_calib
            if not prev.collected_inputs:
                raise RuntimeError(
                    f"Layer {layer_idx - 1} ({prev.name!r}) has no collected inputs to replay. "
                    "Layers must be calibrated sequentially — ensure get_input_activations() "
                    "was called for every preceding layer in order."
                )
            prev.mode = "run"
            prev.cached_inputs = deque(prev.collected_inputs)
            prev.collected_inputs = []

        cur = self._decoder_layers[layer_idx]._layerwise_calib
        cur.mode = "capture"
        cur.collected_inputs = []

    def _emit_status(self, status: str):
        if self._status_callback is None:
            print_rank_0(status)
        else:
            self._status_callback(status)

    def _layer_summary(self, layer_idx: int) -> str:
        """Return a one-line summary of layer modes for the current calibration step."""
        assert self._decoder_layers is not None
        n = len(self._decoder_layers)
        groups: dict[str, list[int]] = {}
        for i, layer in enumerate(self._decoder_layers):
            mode = layer._layerwise_calib.mode
            if mode in ("skip", "run", "capture"):
                groups.setdefault(mode, []).append(i + 1)

        parts = []
        for mode in ("skip", "run", "capture"):
            if mode not in groups:
                continue
            ids = groups[mode]
            parts.append(f"{mode}: {len(ids)}" if mode == "skip" else f"{mode}: {ids}")
        return f"Calibrating layer {layer_idx + 1}/{n} | {' | '.join(parts)}"

    def _log_layer_summary(self, layer_idx: int):
        self._emit_status(self._layer_summary(layer_idx))

    @torch.no_grad()
    def get_input_activations(self, layer: torch.nn.Module, forward_loop: ForwardLoop) -> list:
        """Collect input activations for *layer* by running a full model forward.

        Layers before the target are skipped or re-run (if just calibrated), the
        target layer captures its inputs, and an early-stop prevents unnecessary
        computation beyond the target.

        :meth:`_patch_all_layers` must be called before this method.

        Note: the model forward returns ``None`` for every batch during capture
        (because ``_EarlyStopForwardError`` short-circuits the forward pass).
        Callers should not rely on the model's return value within *forward_loop*.
        """
        if not self._patched:
            raise RuntimeError(
                "get_input_activations() requires _patch_all_layers() to be called first."
            )
        layer_idx = self._layer_to_idx[layer]
        self._set_layer_states(layer_idx)
        self._log_layer_summary(layer_idx)

        info = layer._layerwise_calib
        try:
            # Replaying a captured KV cache would append the same tokens to it again.
            with _disable_use_cache(self.model, for_layerwise_capture=True):
                forward_loop(self.model)
        except Exception:
            # Reset the current layer so subsequent calls don't see stale state.
            info.mode = "original"
            info.collected_inputs = []
            raise

        if not info.collected_inputs:
            info.mode = "original"
            raise RuntimeError(
                f"Layer {info.name!r} collected no inputs during forward_loop. "
                "The forward loop did not reach this layer — check that forward_loop() "
                "actually calls the model and that the layer is in the forward path."
            )

        inputs = list(info.collected_inputs)
        # Reset to original so calib_func can call the layer's real forward
        # directly.  The layer will transition to run → skip in subsequent
        # iterations via _set_layer_states.
        info.mode = "original"
        return inputs

    def get_first_layer_inputs(
        self,
        start_layer: int,
        resumed_inputs: list | None,
        forward_loop: ForwardLoop,
    ) -> list:
        """Get inputs for the first layer to calibrate, handling resume.

        If *resumed_inputs* is provided, sets skip mode on layers ``0..start_layer-1``
        and seeds the start layer's ``collected_inputs`` for subsequent
        ``cache_outputs_for_next_layer_calib`` calls.  Otherwise, captures inputs
        via a normal forward pass.
        """
        assert self._decoder_layers is not None

        if resumed_inputs is not None:
            n = len(self._decoder_layers)
            self._emit_status(f"Calibrating layer {start_layer + 1}/{n} | resumed")
            for i in range(start_layer):
                self._swap_to_dummy(i)
            layer = self._decoder_layers[start_layer]
            layer._layerwise_calib.collected_inputs = resumed_inputs
            layer._layerwise_calib.input_device = get_module_device(layer)
            layer._layerwise_calib.mode = "original"
            return resumed_inputs

        return self.get_input_activations(self._decoder_layers[start_layer], forward_loop)

    @torch.no_grad()
    def cache_outputs_for_next_layer_calib(
        self, layer: torch.nn.Module, forward_loop: ForwardLoop
    ) -> list:
        """Run a forward pass after calibrating *layer* to capture the next layer's inputs.

        This puts *layer* into "run" mode (setting its ``output_meta``) and the
        next layer into "capture" mode, then runs *forward_loop*.  Returns the
        captured inputs for the next layer.  Callers should keep *layer*
        materialized for the duration when using offload frameworks.

        Must be called only when a next layer exists (i.e. *layer* is not the
        last decoder layer).
        """
        assert self._decoder_layers is not None
        layer_idx = self._layer_to_idx[layer]
        next_idx = layer_idx + 1
        assert next_idx < len(self._decoder_layers), "No next layer to capture inputs for."

        next_layer = self._decoder_layers[next_idx]
        return self.get_input_activations(next_layer, forward_loop)


def _cuda_bytes_per_gpu(obj: Any, out: dict[int, int] | None = None) -> dict[int, int]:
    """Bytes of the CUDA tensors in a nested args/kwargs structure, per GPU."""
    out = {} if out is None else out
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            out[obj.device.index] = out.get(obj.device.index, 0) + obj.nbytes
    elif isinstance(obj, dict):
        for value in obj.values():
            _cuda_bytes_per_gpu(value, out)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _cuda_bytes_per_gpu(value, out)
    return out


def _capture_layer_inputs(
    model: nn.Module, layer: nn.Module, batch_size: int, seq_len: int, device: torch.device
):
    """Run *model* on a dummy batch until *layer* and return the ``(args, kwargs)`` it receives."""
    input_ids = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
    # One left-pad position, like padded calibration rows, so the model builds the explicit
    # attention mask that calibration batches get instead of a cheaper causal-only path.
    attention_mask = torch.ones_like(input_ids)
    attention_mask[:, 0] = 0
    info = layer._layerwise_calib
    info.mode = "capture"
    try:
        with _disable_use_cache(model):
            model(input_ids, attention_mask=attention_mask)
    finally:
        info.mode = "original"
    (inputs,) = info.collected_inputs
    info.collected_inputs = []
    return inputs


def _forward_peak_per_gpu(layer: nn.Module, args: tuple, kwargs: dict) -> dict[int, int]:
    """Peak memory one forward of *layer* adds on each GPU."""
    base = {}
    for gpu in get_process_gpus():
        torch.cuda.reset_peak_memory_stats(gpu)
        base[gpu] = torch.cuda.memory_allocated(gpu)
    layer(*args, **kwargs)
    return {
        gpu: torch.cuda.max_memory_allocated(gpu) - base.get(gpu, 0) for gpu in get_process_gpus()
    }


def _gpu_index(device: torch.device) -> int | None:
    """CUDA device index of *device*; ``None`` if it is not a GPU."""
    if device.type != "cuda":
        return None
    return torch.cuda.current_device() if device.index is None else device.index


def _layer_batch_fit(
    model: nn.Module,
    layer: nn.Module,
    gpus: set[int],
    seq_len: int,
    num_samples: int,
    memory_fraction: float,
    device: torch.device,
) -> int | None:
    """Largest batch whose forward through *layer* fits; ``None`` if no GPU memory grows with it.

    Layers of the same kind on other *gpus* cost what *layer* costs on its own GPU, so those GPUs'
    memory limits the batch too.
    """
    # The first forward only warms up: it also allocates one-off buffers like cuBLAS's workspace.
    for _ in range(2):
        args, kwargs = _capture_layer_inputs(model, layer, 1, seq_len, device)
        cached_per_sample = _cuda_bytes_per_gpu((args, kwargs))
        one = _forward_peak_per_gpu(layer, args, kwargs)
        del args, kwargs
    try:
        args, kwargs = _capture_layer_inputs(model, layer, 2, seq_len, device)
        two = _forward_peak_per_gpu(layer, args, kwargs)
    except RuntimeError as e:
        # Capturing inputs reports running out of memory as a RuntimeError raised from it.
        if not any(isinstance(x, torch.cuda.OutOfMemoryError) for x in (e, e.__cause__)):
            raise
        two = None
    finally:
        args = kwargs = None
    if two is None:
        # One sample fits but two do not: release what the failed forward left cached.
        clear_cuda_cache()
        return 1

    costs = {}
    for gpu, peak in two.items():
        per_sample = peak - one.get(gpu, 0)
        if per_sample > 0:
            costs[gpu] = (per_sample, one.get(gpu, 0) - per_sample, cached_per_sample.get(gpu, 0))
    home = _gpu_index(get_module_device(layer))
    if home in costs:
        for gpu in gpus:
            costs.setdefault(gpu, costs[home])
    fits = []
    for gpu, (per_sample, fixed, cached) in costs.items():
        # Charges any captured inputs left on a GPU, for this layer and the next. The collector
        # holds them on the CPU, so this is zero unless that changes.
        available = get_available_gpu_memory(gpu) - 2 * num_samples * cached
        fits.append(int((memory_fraction * available - fixed) // per_sample))
    return min(fits, default=None)


@torch.no_grad()
def get_max_layerwise_batch_size(
    model: nn.Module,
    seq_len: int,
    max_batch_size: int,
    num_samples: int,
    memory_fraction: float = 0.5,
    device: torch.device | None = None,
) -> int:
    """Largest calibration batch, up to *max_batch_size*, whose decoder-layer forwards fit.

    Layerwise calibration runs one decoder layer at a time, so a full-model batch probe such as
    :func:`get_max_batch_size <modelopt.torch.utils.dataset_utils.get_max_batch_size>` both
    overstates the memory a batch needs and risks running out of it. Instead, the first layer
    of each kind (by module classes and parameter shapes: dense or MoE, full or linear attention,
    and per-layer widths such as Nemotron-NAS's) runs on one and two samples of *seq_len* tokens,
    and the growth of its peak memory on each GPU is that GPU's cost per sample; every other GPU
    that runs a layer of that kind is charged the same. A batch fits
    when the layer's forward stays within *memory_fraction* of the GPU's available memory; the
    rest is left for quantizers and Hessians. Calibration holds the cached inputs of all
    *num_samples* on the CPU, so they take no GPU memory. A layer that fits one sample but not
    two gives a batch of one. The dummy token ids go to *device*, by default the model's. All
    ranks return the same, smallest batch.
    """
    batch_size = max_batch_size
    layers = LayerActivationCollector.get_decoder_layers(model)
    if layers and torch.cuda.is_available() and max_batch_size > 1:
        kinds: dict[tuple, list[nn.Module]] = {}
        for layer in layers:
            classes = tuple(sorted({type(m).__name__ for m in layer.modules()}))
            shapes = tuple(tuple(p.shape) for p in layer.parameters())
            kinds.setdefault((classes, shapes), []).append(layer)
        device = device or get_module_device(model)
        collector = LayerActivationCollector(model)
        collector._patch_all_layers(layers)
        try:
            for same_kind in kinds.values():
                indexes = (_gpu_index(get_module_device(layer)) for layer in same_kind)
                gpus = {gpu for gpu in indexes if gpu is not None}
                fit = _layer_batch_fit(
                    model, same_kind[0], gpus, seq_len, num_samples, memory_fraction, device
                )
                if fit is not None:
                    batch_size = min(batch_size, fit)
        finally:
            collector._unpatch_all_layers()
    return max(1, min(dist.allgather(batch_size)))


def _move_to_device(obj: Any, device: torch.device) -> Any:
    """Recursively move tensors to *device*. Non-tensors are returned as-is."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        moved = [_move_to_device(v, device) for v in obj]
        return type(obj)(moved)
    return obj


@functools.cache
def _hf_cache_types() -> tuple[type, ...]:
    """HF KV-cache classes that decoder-layer inputs may hold (empty without transformers)."""
    try:
        from transformers import cache_utils
    except ImportError:
        return ()
    names = ("Cache", "CacheLayerMixin", "LinearAttentionCacheLayerMixin")
    bases = tuple(b for n in names if (b := getattr(cache_utils, n, None)) is not None)
    if not bases:
        return ()
    types = tuple(
        c for c in vars(cache_utils).values() if isinstance(c, type) and issubclass(c, bases)
    )
    # transformers 5.23+ holds a layer without a cache as a DummyLayer, which has no cache base.
    dummy = getattr(cache_utils, "DummyLayer", None)
    return types if dummy is None else (*types, dummy)


def _load_checkpoint_file(path: str, map_location: Any, *, allow_caches: bool = False) -> Any:
    """Load a checkpoint file without unpickling arbitrary objects.

    The checkpoint directory is user-chosen and may be writable by others, so its files are
    untrusted input and are never loaded with ``weights_only=False`` (an explicit
    ``weights_only=True`` is not overridden by ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD``). ModelOpt's
    process-global safe globals (calibrators, QTensors, configs, hparams) still apply; files that
    can hold layer inputs (``allow_caches``) additionally accept HF KV-cache classes.
    """
    try:
        with torch.serialization.safe_globals(_hf_cache_types() if allow_caches else ()):
            return safe_load(path, map_location=map_location, weights_only=True)
    except (OSError, MemoryError, torch.OutOfMemoryError):
        raise  # not a checkpoint problem; a fresh directory would not help
    except Exception as e:  # a corrupt or forged file can fail the unpickler in many ways
        raise RuntimeError(
            f"Cannot resume from {path}: it could not be loaded as plain tensors/containers. "
            "If the file was modified or truncated, use a fresh checkpoint directory; if a layer "
            "input type is unsupported, disable checkpointing; if the error below is about "
            f"memory, free memory and retry. Original error: {e}"
        ) from e


def _read_manifest(checkpoint_dir: str) -> dict | None:
    """Read manifest.json from *checkpoint_dir*. Returns None if missing or corrupt."""
    path = os.path.join(checkpoint_dir, "manifest.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _write_manifest(
    checkpoint_dir: str,
    last_completed_layer: int,
    num_layers: int,
    save_every: int,
    calib_mutates_weights: bool,
    save_layer_state: bool,
    moe_router_weight_after_fc2: bool = False,
) -> None:
    """Atomically write manifest.json. Config keys are persisted so resume can detect drift."""
    path = os.path.join(checkpoint_dir, "manifest.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(
            {
                "last_completed_layer": last_completed_layer,
                "num_layers": num_layers,
                "save_every": save_every,
                "calib_mutates_weights": calib_mutates_weights,
                "save_layer_state": save_layer_state,
                "moe_router_weight_after_fc2": moe_router_weight_after_fc2,
            },
            f,
        )
    os.replace(tmp, path)


def _layer_dir(checkpoint_dir: str, idx: int) -> str:
    return os.path.join(checkpoint_dir, f"layer_{idx:04d}")


def _save_layer_files(
    checkpoint_dir: str,
    idx: int,
    weights: dict | None,
    qstate: dict | None,
    quantizer_buffers: dict | None,
    output_meta: tuple,
) -> None:
    """Write the per-layer files for layer *idx*.

    Exactly one of ``weights`` (full layer state_dict) or ``quantizer_buffers``
    (just the TensorQuantizer state_dict slice, used when calibration does not mutate weights)
    is written; ``full_restore`` falls back to whichever is present. Both may be None,
    along with ``qstate``, when per-layer export already captured the layer durably and
    resume will skip it rather than restore it.
    ``next_inputs.pt`` and ``manifest.json`` are deferred to window boundaries
    in :meth:`_CheckpointState.save`.
    """
    d = _layer_dir(checkpoint_dir, idx)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    if weights is not None:
        safe_save(weights, os.path.join(d, "weights.pt"))
    elif quantizer_buffers is not None:
        safe_save(quantizer_buffers, os.path.join(d, "quantizer_buffers.pt"))
    if qstate is not None:
        safe_save(qstate, os.path.join(d, "quantizer_state.pt"))
    safe_save(output_meta, os.path.join(d, "output_meta.pt"))


def detect_resume_point(checkpoint_dir: str) -> tuple[int, dict] | None:
    """Detect where to resume from an existing checkpoint directory.

    Returns ``(start_layer, manifest)`` if there is work to resume,
    or ``None`` if the directory is empty, corrupt, or calibration was already complete.
    """
    return _resume_point(_read_manifest(checkpoint_dir))


def _resume_point(manifest: dict | None) -> tuple[int, dict] | None:
    if manifest is None:
        return None
    last = manifest.get("last_completed_layer")
    total = manifest.get("num_layers")
    if last is None or total is None:
        return None
    if last + 1 >= total:
        return None
    return (last + 1, manifest)


def _reconcile_export_with_resume(
    exporter, checkpoint_dir: str | None, start_layer: int, num_layers: int
) -> bool:
    """Reconcile the shards on disk with the layer calibration will start from.

    Returns True when every layer already has a shard, so only ``finalize()`` is owed.
    """
    manifest = _read_manifest(checkpoint_dir) if checkpoint_dir is not None else None
    last = (manifest or {}).get("last_completed_layer")
    total = (manifest or {}).get("num_layers")
    if total is not None and total != num_layers:
        raise ValueError(
            f"Layerwise checkpoint at {checkpoint_dir} was written for {total} layers "
            f"but this model has {num_layers}. Use a fresh checkpoint_dir."
        )
    # detect_resume_point returns None once the manifest is complete, which puts start_layer
    # back at 0 and would recalibrate everything the shards already hold.
    if last is not None and last + 1 >= num_layers:
        exporter.assert_shards_present(num_layers)
        return True

    if start_layer > 0:
        exporter.assert_shards_present(start_layer)
    elif checkpoint_dir is not None:
        # Starting at 0 with a checkpoint_dir means no usable resume record, so calibration
        # would silently overwrite finished shards. Without one there is no resume to lose,
        # and re-exporting is the documented behaviour.
        exporter.assert_no_orphan_shards()
    return False


class _CheckpointState:
    """Manages checkpoint save and restore for layerwise calibration.

    Handles both saving per-layer checkpoints during calibration and
    restoring from a previous partial run.

    .. todo::
        Support distributed checkpoint save/restore for FSDP2:
        use ``torch.distributed.checkpoint`` (or save only from rank 0 + barrier)
        and broadcast restored state to all ranks during resume.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        num_layers: int,
        start_layer: int = 0,
        save_every: int = 1,
        calib_mutates_weights: bool = True,
        save_layer_state: bool = True,
        moe_router_weight_after_fc2: bool = False,
    ):
        if dist.is_initialized() and dist.size() > 1:
            raise RuntimeError(
                "Layerwise calibration checkpointing is not supported in "
                "multi-process distributed jobs (e.g. FSDP2). "
                "Use single-process calibration or disable checkpointing."
            )

        self.checkpoint_dir = checkpoint_dir
        self.num_layers = num_layers
        self.start_layer = start_layer
        self.save_every = save_every
        self.calib_mutates_weights = calib_mutates_weights
        # False when per-layer export runs alongside: its shards hold each layer's result,
        # so resume skips rather than restores.
        self.save_layer_state = save_layer_state
        self.moe_router_weight_after_fc2 = moe_router_weight_after_fc2
        # Tracks the most recent saved layer so save() can window-save the layers
        # since the last save event. Initialized to start_layer - 1 so the first
        # save event after resume covers the new work only.
        self._last_saved_layer = start_layer - 1

    @classmethod
    def from_folder(
        cls,
        checkpoint_dir: str | None,
        num_layers: int,
        save_every: int = 1,
        calib_mutates_weights: bool = True,
        save_layer_state: bool = True,
        moe_router_weight_after_fc2: bool = False,
    ) -> Self | None:
        """Create from folder. Detects resume point. Returns None if no checkpoint_dir."""
        if not checkpoint_dir:
            return None
        os.makedirs(checkpoint_dir, exist_ok=True)
        manifest = _read_manifest(checkpoint_dir)
        info = _resume_point(manifest)
        if manifest is not None:
            for key, new_value in (
                ("num_layers", num_layers),
                ("save_every", save_every),
                ("calib_mutates_weights", calib_mutates_weights),
                # Else a resume without export_dir recalibrates everything, then fails in
                # full_restore on files that were never written.
                ("save_layer_state", save_layer_state),
                ("moe_router_weight_after_fc2", moe_router_weight_after_fc2),
            ):
                ckpt_value = manifest.get(
                    key, False if key == "moe_router_weight_after_fc2" else None
                )
                if ckpt_value is not None and ckpt_value != new_value:
                    raise ValueError(
                        f"Checkpoint {key} mismatch: manifest has {ckpt_value!r} but "
                        f"new run uses {new_value!r}. Use a fresh checkpoint directory."
                    )
        start = info[0] if info else 0
        if start > 0:
            print_rank_0(
                f"Checkpoint: resuming layerwise calibration from layer {start}/{num_layers}"
            )
        return cls(
            checkpoint_dir,
            num_layers,
            start_layer=start,
            save_every=save_every,
            calib_mutates_weights=calib_mutates_weights,
            save_layer_state=save_layer_state,
            moe_router_weight_after_fc2=moe_router_weight_after_fc2,
        )

    def setup_resume(self, layers: nn.ModuleList) -> list | None:
        """Load output_meta for skip layers 0..K-1, return next_inputs for layer K.

        Sets ``output_meta`` on each already-calibrated layer so that
        skip mode can produce correctly shaped dummy outputs.
        """
        if self.start_layer == 0:
            return None

        last_ckpt = self.start_layer - 1

        for i in range(self.start_layer):
            d = _layer_dir(self.checkpoint_dir, i)
            meta = _load_checkpoint_file(
                os.path.join(d, "output_meta.pt"), "cpu", allow_caches=True
            )
            layers[i]._layerwise_calib.output_meta = meta

        d = _layer_dir(self.checkpoint_dir, last_ckpt)
        next_inputs_path = os.path.join(d, "next_inputs.pt")
        if not os.path.isfile(next_inputs_path):
            raise FileNotFoundError(f"Cannot resume: next_inputs.pt missing for layer {last_ckpt}")
        # Kept on the CPU, like captured inputs; replay moves them to the layer.
        return _load_checkpoint_file(next_inputs_path, "cpu", allow_caches=True)

    def full_restore(self, layers: nn.ModuleList, model: nn.Module) -> None:
        """Restore weights and quantizer state for layers 0..K-1 after the calibration loop."""
        from modelopt.torch.quantization.config import QuantizeConfig
        from modelopt.torch.quantization.conversion import restore_quantizer_state
        from modelopt.torch.quantization.utils.core_utils import (
            enable_weight_access_and_writeback,
            module_name_maps,
            set_quantizer_state_dict,
        )

        if self.start_layer == 0 or not self.save_layer_state:
            return

        dummy_config = QuantizeConfig()
        names = module_name_maps(model)
        for i in range(self.start_layer):
            layer = layers[i]
            d = _layer_dir(self.checkpoint_dir, i)

            # Resolve layer_device and load inside the context so params are
            # materialized — otherwise get_module_device can return meta.
            with enable_weight_access_and_writeback(layer, model, names):
                layer_device = get_module_device(layer)
                qstate = _load_checkpoint_file(os.path.join(d, "quantizer_state.pt"), layer_device)
                restore_quantizer_state(layer, dummy_config, {"quantizer_state": qstate})
                weights_path = os.path.join(d, "weights.pt")
                buffers_path = os.path.join(d, "quantizer_buffers.pt")
                if os.path.isfile(weights_path):
                    weights = _load_checkpoint_file(weights_path, layer_device)
                    layer.load_state_dict(weights, strict=False, assign=True)
                elif os.path.isfile(buffers_path):
                    # Non-mutating calibration mode: restore just the TensorQuantizer
                    # state_dict (carries _amax). The layer's other weights were not
                    # modified, so the in-memory values already match what would have
                    # been saved.
                    quantizer_buffers = _load_checkpoint_file(buffers_path, layer_device)
                    set_quantizer_state_dict(layer, quantizer_buffers)
                else:
                    # restore_quantizer_state freshly registered _amax via torch.empty;
                    # with neither file to fill it, the layer would silently carry
                    # uninitialized buffers. Fail loudly instead.
                    raise FileNotFoundError(
                        f"Layer {i} checkpoint at {d} is missing both weights.pt and "
                        "quantizer_buffers.pt; the checkpoint is incomplete. "
                        "Use a fresh checkpoint directory."
                    )

        print_rank_0(f"Checkpoint: restored {self.start_layer} previously calibrated layers")

    def _prune_stale_next_inputs(self, keep: int) -> None:
        """Drop every layer's cached activations but the committed boundary's."""
        for idx in range(self.num_layers):
            if idx == keep:
                continue
            stale = os.path.join(_layer_dir(self.checkpoint_dir, idx), "next_inputs.pt")
            if os.path.exists(stale):
                os.remove(stale)

    def save(
        self,
        layer_idx: int,
        model: nn.Module,
        layers: nn.ModuleList,
        next_layer_inputs: list | None = None,
    ) -> None:
        """Snapshot the just-calibrated layer; commit the window at boundaries.

        Each call reads state from ``layers[layer_idx]`` *before* the next
        iteration's capture forward swaps it to a ``_SkipLayer``, so state is
        always read from the real calibrated layer. Per-layer files are written
        every call; ``next_inputs.pt`` and the manifest are deferred to window
        boundaries so a mid-window crash leaves the manifest pointing at the
        previous boundary.
        """
        from modelopt.torch.quantization.conversion import quantizer_state
        from modelopt.torch.quantization.utils.core_utils import (
            enable_weight_access_and_writeback,
            get_quantizer_state_dict,
        )

        _cpu = torch.device("cpu")
        layer = layers[layer_idx]
        qstate = weights = quantizer_buffers = None
        if self.save_layer_state:
            with enable_weight_access_and_writeback(layer, model, writeback=False):
                qstate = _move_to_device(quantizer_state(layer), _cpu)
                if self.calib_mutates_weights:
                    weights = _move_to_device(layer.state_dict(), _cpu)
                else:
                    quantizer_buffers = _move_to_device(get_quantizer_state_dict(layer), _cpu)

        output_meta = getattr(layer._layerwise_calib, "output_meta", None)
        if output_meta is None:
            # Final-layer placeholder: never consumed by skip mode (no successor).
            output_meta = LayerActivationCollector._extract_output_meta(torch.zeros(1))

        _save_layer_files(
            self.checkpoint_dir,
            layer_idx,
            weights,
            qstate,
            quantizer_buffers,
            _move_to_device(output_meta, _cpu),
        )

        is_final = layer_idx + 1 == self.num_layers
        is_window_end = (layer_idx + 1) % self.save_every == 0
        if not (is_final or is_window_end):
            return

        # Window boundary: write next_inputs.pt + manifest to commit the window.
        if next_layer_inputs is not None:
            safe_save(
                _move_to_device(next_layer_inputs, _cpu),
                os.path.join(_layer_dir(self.checkpoint_dir, layer_idx), "next_inputs.pt"),
            )
        _write_manifest(
            self.checkpoint_dir,
            layer_idx,
            self.num_layers,
            save_every=self.save_every,
            calib_mutates_weights=self.calib_mutates_weights,
            save_layer_state=self.save_layer_state,
            moe_router_weight_after_fc2=self.moe_router_weight_after_fc2,
        )
        # Per-layer export only: its resume dir is auto-derived, so an activation set per
        # layer would dwarf a checkpoint the user never opted into. After the manifest, so
        # a crash mid-write still resumes from the previous boundary.
        if not self.save_layer_state:
            self._prune_stale_next_inputs(keep=layer_idx)
        window_start = self._last_saved_layer + 1
        self._last_saved_layer = layer_idx
        window_size = layer_idx - window_start + 1
        suffix = " (final)" if next_layer_inputs is None else ""
        if window_size > 1:
            print_rank_0(f"Checkpoint: committed window {window_start}..{layer_idx}{suffix}")
        else:
            print_rank_0(f"Checkpoint: committed layer {layer_idx}{suffix}")


def layerwise_blocks(algorithm) -> list[dict]:
    """Every ``layerwise`` block in the algorithm, which may be one entry or a list."""
    entries = algorithm if isinstance(algorithm, list) else [algorithm]
    return [
        e["layerwise"]
        for e in entries
        if isinstance(e, dict) and isinstance(e.get("layerwise"), dict)
    ]


def recipe_layerwise_blocks(recipe) -> list[dict]:
    """Every ``layerwise`` block in a recipe's algorithm(s), in order, normalized to dicts.

    Reads the parsed *recipe*, where YAML gives plain dicts and the deprecated
    ``--auto_quantize_*`` path gives config objects; :func:`layerwise_blocks` reads the
    resolved ``quant_cfg``, which is always dicts.
    """
    quantize = getattr(recipe, "quantize", None)
    algorithm = getattr(quantize, "algorithm", None)
    entries = algorithm if isinstance(algorithm, list) else [algorithm]
    blocks = []
    for entry in entries:
        block = (
            entry.get("layerwise") if isinstance(entry, dict) else getattr(entry, "layerwise", None)
        )
        if block is not None:
            blocks.append(block if isinstance(block, dict) else block.model_dump())
    return blocks


def layerwise_export_requested(blocks) -> bool:
    """Whether a recipe's ``layerwise`` blocks (:func:`recipe_layerwise_blocks`) export layerwise."""
    return any(
        block.get("export_dir") is not None and block.get("enable", False) for block in blocks
    )


def _layerwise_checkpoint_dir(algorithm) -> str | None:
    """First ``layerwise.checkpoint_dir`` across the algorithm entries, or None."""
    return next(
        (b["checkpoint_dir"] for b in layerwise_blocks(algorithm) if b.get("checkpoint_dir")),
        None,
    )


def layerwise_export_block(algorithm) -> dict | None:
    """The one ``layerwise`` block that owns per-layer export, or None.

    Export finalizes each layer's shard during calibration, so a later pass would change
    the model after its checkpoint was written: exactly one entry may set ``export_dir``,
    and it must be the last.
    """
    entries = algorithm if isinstance(algorithm, list) else [algorithm]
    exporting = [
        (i, e["layerwise"])
        for i, e in enumerate(entries)
        if isinstance(e, dict)
        and isinstance(e.get("layerwise"), dict)
        and e["layerwise"].get("export_dir") is not None
    ]
    if not exporting:
        return None
    if len(exporting) > 1:
        raise ValueError(
            f"{len(exporting)} algorithm entries set layerwise.export_dir; only one "
            "calibration pass can own the exported checkpoint."
        )
    index, block = exporting[0]
    if index != len(entries) - 1:
        raise ValueError(
            f"layerwise.export_dir is set on algorithm entry {index} of {len(entries)}; it "
            "must be the last, since a later pass would change the model after its shards "
            "were written."
        )
    return block


def default_layerwise_resume_dir(quant_cfg: dict, export_path: str) -> tuple[dict, bool]:
    """Derive ``layerwise.checkpoint_dir`` from ``export_path`` when unset.

    A sibling, not a child: nothing deletes the resume state, so inside ``export_path`` it
    would ship in the checkpoint. An explicit path is left alone.
    """
    quant_cfg = copy.deepcopy(quant_cfg)
    # The exporting block specifically: another pass's explicit checkpoint_dir says nothing
    # about where this one resumes from.
    block = layerwise_export_block(quant_cfg.get("algorithm"))
    if block is None or block.get("checkpoint_dir") is not None:
        return quant_cfg, False
    block["checkpoint_dir"] = export_path.rstrip("/") + ".layerwise_resume"
    return quant_cfg, True


def needs_checkpoint_path_update(quant_cfg: dict) -> bool:
    """Check if quant_cfg has a layerwise checkpoint_dir that should be auto-resolved to a unique subpath."""
    return _layerwise_checkpoint_dir(quant_cfg.get("algorithm")) is not None


def resolve_checkpoint_dir(quant_cfg: dict, model_path: str) -> tuple[dict, str]:
    """Append a unique ``<model_name>_<config_hash>`` subdirectory to the layerwise checkpoint_dir.

    Allows a single recipe to be reused across models without checkpoint collisions.
    Must only be called when :func:`needs_checkpoint_path_update` returns True.

    Returns ``(updated_quant_cfg, resolved_path)`` so the caller can log or
    reference the resolved path without re-deriving the dict shape.
    """
    assert needs_checkpoint_path_update(quant_cfg), "no layerwise.checkpoint_dir to resolve"

    name = model_path.rstrip("/")
    if "/" in name and not os.path.isabs(name):
        name = name.replace("/", "--")
    else:
        name = Path(name).name

    config_hash = hashlib.sha256(json.dumps(quant_cfg, default=str).encode()).hexdigest()[:8]
    suffix = f"{name}_{config_hash}"

    quant_cfg = copy.deepcopy(quant_cfg)
    # Each pass keeps its own base, so two layerwise passes cannot resolve onto one manifest.
    exporting = layerwise_export_block(quant_cfg.get("algorithm"))
    resolved = None
    for block in layerwise_blocks(quant_cfg.get("algorithm")):
        if block.get("checkpoint_dir") is None:
            continue
        block["checkpoint_dir"] = os.path.join(block["checkpoint_dir"], suffix)
        if resolved is None or block is exporting:
            resolved = block["checkpoint_dir"]
    assert resolved is not None  # needs_checkpoint_path_update found one above
    return quant_cfg, resolved


def set_layerwise_export_dir(quant_cfg: dict, export_path: str) -> dict:
    """Retarget layerwise per-layer export at ``export_path``.

    The recipe opts in via ``layerwise.export_dir``; its value is a placeholder, since the
    destination is per-run. Raises when nothing was retargeted: the caller decides to skip
    the real export from a separately parsed recipe, so a silent no-op would leave
    ``--export_path`` empty on a run reporting success.
    """
    quant_cfg = copy.deepcopy(quant_cfg)
    algorithm = quant_cfg.get("algorithm")
    block = layerwise_export_block(algorithm)
    if block is None:
        raise ValueError(
            "layerwise export is enabled but no layerwise.export_dir was found to retarget "
            f"in algorithm={algorithm!r}. The exported shards would go to the recipe's "
            "placeholder path instead of --export_path."
        )
    block["export_dir"] = export_path
    return quant_cfg
