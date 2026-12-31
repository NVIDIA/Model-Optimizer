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

"""Base class for quantization modules."""

import contextlib
import warnings
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn

from modelopt.torch.opt.dynamic import DynamicModule, _DMRegistryCls
from modelopt.torch.utils.distributed import ParallelState

from ...tensor_quant import QUANT_DESC_8BIT_PER_TENSOR
from ...utils import is_torch_export_mode
from .tensor_quantizer import SequentialQuantizer, TensorQuantizer

__all__ = [
    "QuantInputBase",
    "QuantLinearConvBase",
    "QuantModule",
    "QuantModuleRegistry",
]


class QuantModule(DynamicModule):
    """A base class for quantized modules.

    In addition, the class also provides ``parallel_state`` attribute that can be used to access
    the parallel state of the module.
    """

    _parallel_state: ParallelState

    @classmethod
    def _can_quantize(cls, module: nn.Module) -> bool:
        return True

    @classmethod
    @torch.no_grad()
    def convert(cls, module: nn.Module, **setup_kwargs: Any) -> "QuantModule":
        """Convert the module to a dynamic module."""
        if not cls._can_quantize(module):
            raise NotImplementedError(
                f"{cls.__name__} cannot quantize this {type(module).__name__} instance."
            )
        module = super().convert(module, **setup_kwargs)

        # setup parallel state now that the module is converted
        if module.parallel_state is None:
            module._initialize_parallel_state()

        return module

    @property
    def parallel_state(self) -> ParallelState | None:
        """Return the parallel state of the quant module."""
        return getattr(self, "_parallel_state", None)

    @parallel_state.setter
    def parallel_state(self, parallel_state: ParallelState):
        """Set the parallel state of the dynamic module."""
        assert isinstance(parallel_state, ParallelState), (
            "parallel_state must be a ParallelState object!"
        )
        self._parallel_state = parallel_state

    def _initialize_parallel_state(self):
        """Initialize the parallel state of the dynamic module.

        This method is called only if the `QuantModule` does not have a `parallel_state` attribute
        after `_setup` is called.
        """
        if torch.distributed.is_initialized():
            warnings.warn(
                f"Distributed training is initialized but no parallel_state is set for {type(self)}. "
                "Using default parallel_state which has data_parallel_group set to the default process group and "
                "tensor_parallel_group is unspecified. "
                "If you are using tensor parallelism for this module, you should set the parallel_state "
                "in its `_setup` method."
            )

        self.parallel_state = ParallelState(data_parallel_group=None)

    def modelopt_post_restore(self, prefix: str = ""):
        """Post-restore to correctly configure the TensorQuantizer states.

        TensorQuantizer states are restored to their shape before saving. Now we need to further configure them.
            1. For non-sharded modules this simply involves moving the TensorQuantizer states to the right device.
                This applies for regular Pytorch models and HuggingFace models.
            2. For sharded modules the restored states of TensorQuantizer could be incorrect. This is because
                parallelism such as TP might have been changed between saving and resoring. So we need to re-calculate
                the state shapes. Hence such modules should override this and implement their own logic.
        """
        # Get a parameter or buffer that does not belong to a TensorQuantizer
        non_tq_param_or_buffer = None
        for name, param_or_buffer in self.state_dict().items():
            parent = self.get_submodule(name.rsplit(".", 1)[0]) if "." in name else self
            if not isinstance(parent, TensorQuantizer):
                non_tq_param_or_buffer = param_or_buffer
                break

        if non_tq_param_or_buffer is None:
            warnings.warn(
                f"Could not identify the device for TensorQuantizer states of {prefix}. "
                "Please move the model to the right device now. This can be done by calling "
                "`model.to(device)`."
            )
            return

        # Move the TensorQuantizer states to the right device (dtype should have been restored).
        for module in self.modules():
            if isinstance(module, TensorQuantizer):
                module.to(non_tq_param_or_buffer.device)

    def iter_weights_for_calibration(self):
        """Yield ``(weight, weight_quantizer)`` pairs for weight-only calibration."""
        from modelopt.torch.quantization.utils import quantizer_attr_names, weight_attr_names

        for weight_name in weight_attr_names(self):
            weight_quantizer = getattr(self, quantizer_attr_names(weight_name).weight_quantizer)
            yield getattr(self, weight_name), weight_quantizer

    def iter_weight_quantizers_for_calibration(self):
        """Yield just the weight quantizers, without materializing the weight views.

        Callers that only inspect quantizer state must use this rather than discarding the
        weight from :meth:`iter_weights_for_calibration`. Reading a weight is free here, but a
        subclass whose weight view costs something -- the fused-MoE modules slice a 3-D DTensor
        per expert, one redistribute collective each under FSDP2 -- overrides this to skip it.
        """
        for _, weight_quantizer in self.iter_weights_for_calibration():
            yield weight_quantizer

    def iter_weight_quantizers_calibrated_in_forward(self):
        """Yield the weight quantizers the forward feeds something other than their calibration weight.

        Max calibration takes a weight quantizer's statistics from the weight that
        :meth:`iter_weights_for_calibration` yields; the ones yielded here keep collecting through
        the forward loop as well. LoRA layers, which quantize the base weight plus the adapter
        delta, override it.
        """
        yield from ()

    @staticmethod
    def _initialization_members(quantizer):
        if quantizer is None:
            return ()
        return tuple(quantizer) if isinstance(quantizer, SequentialQuantizer) else (quantizer,)

    @classmethod
    def _is_selected_for_initialization(cls, weight, quantizer):
        return (
            isinstance(weight, torch.Tensor)
            and weight.numel() > 0
            and any(q.is_enabled and q._if_quant for q in cls._initialization_members(quantizer))
        )

    def _iter_weights_for_initialization(self):
        for weight, quantizer in self.iter_weights_for_calibration():
            if self._is_selected_for_initialization(weight, quantizer):
                yield weight, quantizer

    @staticmethod
    def _weight_initialization_key(weight):
        local = weight.to_local() if hasattr(weight, "to_local") else weight
        return (
            local.device,
            local.untyped_storage().data_ptr(),
            local.storage_offset(),
            tuple(local.shape),
            tuple(local.stride()),
            local.dtype,
        )

    @torch.no_grad()
    def _initialize_qdq_weights(self, initialized):
        # Imported here: ggml/__init__ imports its backend, which imports these modules.
        from ...ggml.common import drop_search_scales

        for weight, quantizer in self._iter_weights_for_initialization():
            key = self._weight_initialization_key(weight)
            if key in initialized:
                continue
            local = weight.to_local() if hasattr(weight, "to_local") else weight
            members = self._initialization_members(quantizer)
            for member in members:
                member._qdq_initialization_shape = tuple(local.shape)
            try:
                decoded = quantizer(local).detach().clone()
            finally:
                for member in members:
                    del member._qdq_initialization_shape
            # Return from the quantizer's transformed coordinates to the latent weight domain.
            for member in reversed(members):
                if member.rotate_is_enabled and not member.rotate_back_is_enabled:
                    decoded = member._rotate_inputs(decoded)
                if member.pre_quant_scale is not None:
                    decoded.div_(member.pre_quant_scale)
            local.copy_(decoded)
            # The weight is its decoding now, which a GGML pin encodes again at its stored scales.
            for member in members:
                drop_search_scales(member)
            initialized.add(key)

    @staticmethod
    @torch.no_grad()
    def _fold_weight_quantizer(
        quantizer: TensorQuantizer | SequentialQuantizer,
        weights: Iterable[torch.Tensor],
        keep_attrs: bool = False,
    ):
        """Fold ``quantizer`` into each weight view in place, then disable and clean it once.

        ``weights`` is an iterable so a single quantizer shared across views (e.g. one
        per-tensor quantizer over all experts of a fused MoE weight) can be folded view by
        view while disabling and dropping its calibration attrs exactly once. A
        :class:`SequentialQuantizer` is folded as its whole chain.
        """
        if not quantizer.fake_quant:
            return

        members = list(quantizer) if isinstance(quantizer, SequentialQuantizer) else [quantizer]
        for weight in weights:
            folded = weight
            # Each member's output is in the weight dtype, as in the forward pass.
            for member in members:
                folded = member(folded.float().contiguous()).to(weight.dtype)
            weight.data.copy_(folded)
        quantizer.disable()
        quantizer.disable_rotate()
        for member in members:
            if keep_attrs and hasattr(member, "_pre_quant_scale"):
                # The scale is already baked into the folded weight.
                # Disable pre-quant scaling so it is not applied twice.
                member._enable_pre_quant_scale = False
            elif not keep_attrs:
                # Each of these only re-derives the folded weight (e.g. a pinned GGML payload).
                buffers = {name for name, _ in member.named_buffers(recurse=False)}
                for attr_name in buffers | {"_pre_quant_scale", "_amax"}:
                    if hasattr(member, attr_name):
                        delattr(member, attr_name)

    def _patched_forward(self):
        """The forward patched onto the instance before conversion (e.g. HF's TP wrapper), or None."""
        # Check MR: https://github.com/NVIDIA/Model-Optimizer/pull/824
        pre_fwd = getattr(self, "_forward_pre_dm", None)
        if pre_fwd is None or pre_fwd is getattr(self, "forward"):
            return None
        # A bound method whose function is a ``forward`` in the MRO is no external monkey-patch.
        fn = getattr(pre_fwd, "__func__", None)
        if fn is not None and any(cls.__dict__.get("forward") is fn for cls in type(self).mro()):
            return None
        return pre_fwd

    def _validate_fold_weight(self):
        """Validate that weight folding is supported before any module is modified."""

    def fold_weight(self, keep_attrs: bool = False):
        """Bake each fake-quant weight quantizer into its weight for faster eval.

        Every fake-quant weight quantizer is folded, including disabled quantizers whose pre-quant
        scale or rotation remains active. The folded transform is baked into the stored weight and
        then disabled, so subsequent forwards use the stored weight directly. The quantizer's
        buffers (e.g. ``_pre_quant_scale``, ``_amax``) are dropped unless ``keep_attrs``. A
        retained pre-quant scale remains stored but is made inactive because it has already been
        applied to the folded weight.
        """
        # Handle all attributes that end with _weight_quantizer
        for name in dir(self):
            attr = getattr(self, name)
            if (
                name.endswith("weight_quantizer")
                and isinstance(attr, (TensorQuantizer, SequentialQuantizer))
                and attr.fake_quant
            ):
                # Get the corresponding weight name by removing _weight_quantizer suffix
                weight_name = name[:-10]

                assert hasattr(self, weight_name), (
                    f"{name} doesn't have a corresponding {weight_name} in {self.__class__.__name__}"
                )
                weight = getattr(self, weight_name)
                if isinstance(weight, torch.Tensor):
                    self._fold_weight_quantizer(attr, (weight,), keep_attrs)


QuantModuleRegistry = _DMRegistryCls("Quant", QuantModule)


class QuantInputBase(QuantModule):
    """Base class for modules where the input is quantized."""

    input_quantizer: TensorQuantizer
    output_quantizer: TensorQuantizer
    default_quant_desc_input = QUANT_DESC_8BIT_PER_TENSOR
    default_quant_desc_output = QUANT_DESC_8BIT_PER_TENSOR

    def forward(self, input, *args, **kwargs):
        """Quantize the input before calling the original forward method."""
        input = self.input_quantizer(input)
        pre_fwd = self._patched_forward()
        if pre_fwd is not None:
            output = pre_fwd(input, *args, **kwargs)
        else:
            output = super().forward(input, *args, **kwargs)
        if isinstance(output, tuple):
            return (self.output_quantizer(output[0]), *output[1:])
        return self.output_quantizer(output)

    def _setup(self):
        """Patch the module's forward method to quantize the input."""
        self._register_temp_attribute(
            "input_quantizer", TensorQuantizer(self.default_quant_desc_input)
        )
        self._register_temp_attribute(
            "output_quantizer", TensorQuantizer(self.default_quant_desc_output)
        )
        self.output_quantizer.disable()


class QuantLinearConvBase(QuantInputBase):
    """Base class for quantized linear modules.

    Quantized linear modules are modules where both the input and the weight are quantized.
    """

    weight_quantizer: TensorQuantizer | SequentialQuantizer
    _enable_weight_quantization: bool
    default_quant_desc_weight = QUANT_DESC_8BIT_PER_TENSOR

    @contextlib.contextmanager
    def quantize_weight(self):
        """Context in which `self.weight` is quantized."""
        self._enable_weight_quantization = True
        try:
            yield
        finally:
            self._enable_weight_quantization = False

    @staticmethod
    def _get_quantized_weight(module: "QuantLinearConvBase", weight: torch.Tensor) -> torch.Tensor:
        if module._enable_weight_quantization or is_torch_export_mode():
            return module.weight_quantizer(weight)
        return weight

    def forward(self, input, *args, **kwargs):
        """Quantize the input and the weight before calling the original forward method."""
        # self.quntize_weight() setting attributes is not allowed for torch.export.
        if is_torch_export_mode():
            return super().forward(input, *args, **kwargs)

        with self.quantize_weight():
            return super().forward(input, *args, **kwargs)

    def _setup(self):
        super()._setup()
        self._register_temp_attribute(
            "weight_quantizer", TensorQuantizer(self.default_quant_desc_weight)
        )
        self._register_temp_attribute("_enable_weight_quantization", False)
        self._register_dynamic_attribute("weight", self._get_quantized_weight)


class _LegacyQuantInputBaseMixin:
    """A mixin to support legacy quantized modules which needs to have an __init__ method."""

    _quantized_cls = QuantInputBase
    default_quant_desc_input = QUANT_DESC_8BIT_PER_TENSOR
    default_quant_desc_output = QUANT_DESC_8BIT_PER_TENSOR

    def __init__(self, *args, quant_desc_input=None, **kwargs):
        """Initialize the module with its original __init__ and patch its forward."""
        self.default_quant_desc_input = quant_desc_input or self.default_quant_desc_input
        super().__init__(*args, **kwargs)
        QuantModuleRegistry.convert(self)


class _LegacyQuantLinearConvBaseMixin(_LegacyQuantInputBaseMixin):
    """A mixin to support legacy quantized modules which needs to have an __init__ method."""

    _quantized_cls = QuantLinearConvBase
    default_quant_desc_weight = QUANT_DESC_8BIT_PER_TENSOR

    def __init__(self, *args, quant_desc_input=None, quant_desc_weight=None, **kwargs):
        """Initialize the module with its original __init__ and patch its forward."""
        self.default_quant_desc_weight = quant_desc_weight or self.default_quant_desc_weight
        super().__init__(*args, quant_desc_input=quant_desc_input, **kwargs)
