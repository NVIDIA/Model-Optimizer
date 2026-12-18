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

"""Support quantization for Transformer Engine layers."""

import inspect
import warnings

import torch
import torch.nn.modules.module as torch_module
import transformer_engine as te
import transformer_engine.pytorch.module.grouped_linear as te_grouped_linear
import transformer_engine.pytorch.module.layernorm_linear as te_layernorm_linear
import transformer_engine.pytorch.module.linear as te_linear

from modelopt import env
from modelopt.torch.quantization import tensor_quant
from modelopt.torch.quantization.utils import is_torch_export_mode, replace_function
from modelopt.torch.quantization.utils.core_utils import apply_without_qdq
from modelopt.torch.quantization.utils.weight_cache import _has_active_weight_cache

from ..ggml.common import pin_names
from ..nn import GroupedQuantizer, QuantModuleRegistry, SequentialQuantizer, TensorQuantizer
from ..nn.modules.tensor_quantizer import _stacked_fake_quant_params
from .custom import _ParallelLinear


def _assert_te_fp8_enabled():
    """Check if Transformer Engine FP8 autocast is enabled and raise error if so."""
    try:
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        if FP8GlobalStateManager.is_fp8_enabled():
            raise RuntimeError(
                "Transformer Engine FP8 training (fp8_autocast) is enabled, which conflicts with "
                "ModelOpt quantization. Please disable TE FP8 autocast when using ModelOpt "
                "quantization, or use ModelOpt's FP8 quantization instead."
            )
    except ImportError:
        pass  # Older TE versions may not have this API


def _is_calibrating(quantizer):
    """Return whether a tensor or sequential quantizer collects stats or has quantization off.

    Max calibration stops the weight quantizers collecting after its direct weight pass, but keeps
    their quantization off until it finishes.
    """
    quantizers = quantizer if isinstance(quantizer, SequentialQuantizer) else (quantizer,)
    return any(
        getattr(q, "_if_calib", False) or not getattr(q, "_if_quant", True) for q in quantizers
    )


def _try_grouped_weight_quant(quantizers: GroupedQuantizer, weights: tuple[torch.Tensor, ...]):
    """Batch the expert weights while preserving Megatron's parameter-gather pre-hooks."""
    if (
        len(weights) < 2
        or len(weights) != len(quantizers)
        or torch.compiler.is_compiling()
        or is_torch_export_mode()
        or torch.jit.is_tracing()
        or torch.onnx.is_in_onnx_export()
        or torch_module._global_forward_pre_hooks
        or torch_module._global_forward_hooks
        or torch_module._global_backward_pre_hooks
        or torch_module._global_backward_hooks
        or not getattr(quantizers[0], "is_nvfp4_dynamic", False)
        # The direct kernel passes gradients through to the individual weights.
        or not getattr(quantizers[0], "_pass_through_bwd", False)
        or _has_active_weight_cache(quantizers)
    ):
        return None
    first = weights[0]
    if not all(
        type(w) in (torch.Tensor, torch.nn.Parameter)
        and w.is_cuda
        and w.numel()
        and w.device == first.device
        and w.shape == first.shape
        and w.dtype == first.dtype
        and w.requires_grad == first.requires_grad
        for w in weights
    ):
        return None
    # Megatron DDP installs parameter-gather hooks on every submodule. Only those hooks
    # can run ahead of the batch. User hooks may depend on the per-expert call order.
    hooks = [
        (hook, q, weight)
        for q, weight in zip(quantizers, weights)
        for hook in q._forward_pre_hooks.values()
    ]
    if any(
        getattr(hook, "__module__", None) != "megatron.core.distributed.distributed_data_parallel"
        for hook, _, _ in hooks
    ):
        return None
    params = _stacked_fake_quant_params(quantizers, first, allow_forward_pre_hooks=True)
    if params is None:
        return None
    for hook, q, weight in hooks:
        if hook(q, (weight,)) is not None:
            raise RuntimeError(
                "Megatron DDP parameter-gather hook unexpectedly replaced its input."
            )
    amax, _ = params
    return tensor_quant.grouped_nvfp4_fake_quant(amax, *weights)


@QuantModuleRegistry.register({te.pytorch.Linear: "te_Linear"})
class _QuantTELinear(_ParallelLinear):
    @property
    def _functionals_to_replace(self):
        return (
            [(te_linear._Linear, "apply")]
            if torch.is_grad_enabled()
            else [(te_linear._Linear, "forward")]
        )

    @_functionals_to_replace.setter
    def _functionals_to_replace(self, value):
        self._functionals_to_replace = value

    def _setup(self):
        super()._setup()
        if getattr(self, "fuse_wgrad_accumulation", False):
            warnings.warn(
                "fuse_wgrad_accumulation is not supported with ModelOpt quantization. "
                "Setting fuse_wgrad_accumulation to False."
            )
            self.fuse_wgrad_accumulation = False

    @staticmethod
    def te_quantized_linear_fn(package, func_name, self, *args, **kwargs):
        """Quantized version specifically for TE with weight first, then input."""
        _assert_te_fp8_enabled()
        # Locate `weight` and `inp` by parameter name in the un-patched `_Linear.forward`
        # signature — robust to TE versions that insert positional args between them
        # (e.g. `weight_fp8` in TE 1.x, `weight_workspace` in TE 2.15).
        # NOTE: we're called from inside `replace_function`'s context, so
        # `_Linear.forward` may currently point at the `functools.partial` wrapper
        # (whose signature collapses to `*args, **kwargs`). The original is cached at
        # `_Linear._forward` while the patch is active (when `_apply` is patched
        # instead, `_forward` is absent and `forward` is itself the original).
        # `_forward` path receives a leading None (placeholder ctx); `_apply` does not.
        orig_forward = getattr(te_linear._Linear, "_forward", te_linear._Linear.forward)
        names = list(inspect.signature(orig_forward).parameters)
        ctx_offset = 0 if func_name == "_forward" else 1
        weight_pos = names.index("weight") - ctx_offset
        inp_pos = names.index("inp") - ctx_offset
        new_args = list(args)
        new_args[weight_pos] = self.weight_quantizer(args[weight_pos])
        new_args[inp_pos] = self.input_quantizer(args[inp_pos])
        output = getattr(package, func_name)(*new_args, **kwargs)
        # TE 2.15+ returns `(out, new_weight_workspace)`; TE <= 2.14 returns just `out`.
        # Only the activation tensor participates in output quantization.
        if isinstance(output, tuple):
            return (self.output_quantizer(output[0]), *output[1:])
        return self.output_quantizer(output)

    # Override the quantized linear function
    _quantized_linear_fn = te_quantized_linear_fn


def _per_channel_amax_shape(quantizer: TensorQuantizer, weight: torch.Tensor) -> torch.Size | None:
    """The shape ``quantizer``'s per-channel amax takes for ``weight``, None if its own already fits.

    Judged by the buffer's own layout (its channel dims, of size > 1), as the kernels broadcast it,
    not by the configured axis. A one-entry amax (e.g. a constant_amax pin) fits every weight.
    """
    amax = getattr(quantizer, "_amax", None)
    if amax is None or quantizer.block_sizes or amax.numel() == 1 or amax.dim() != weight.dim():
        return None
    if all(a in (1, w) for a, w in zip(amax.shape, weight.shape)):
        return None
    return torch.Size(1 if a == 1 else w for a, w in zip(amax.shape, weight.shape))


def _amax_leaves(quantizer: torch.nn.Module) -> list:
    """``quantizer``'s leaves that quantize with their amax."""
    # A quantizer that doesn't (disabled, quantization off, or use_constant_amax) keeps the shape it
    # was saved with.
    return [
        leaf
        for leaf in quantizer.modules()
        if isinstance(leaf, TensorQuantizer)
        and leaf.is_enabled
        and leaf._if_quant
        and not leaf._use_constant_amax
    ]


def _per_channel_amax_misfits(quantizer: torch.nn.Module, weight: torch.Tensor) -> list:
    """``quantizer``'s leaves whose per-channel amax doesn't fit the channels of ``weight``."""
    return [
        leaf
        for leaf in _amax_leaves(quantizer)
        if _per_channel_amax_shape(leaf, weight) is not None
    ]


def _block_amax_misfits(quantizer: torch.nn.Module, weight: torch.Tensor) -> bool:
    """Whether a static block amax of ``quantizer`` doesn't hold one entry per block of ``weight``."""
    for leaf in _amax_leaves(quantizer):
        amax, block_sizes = getattr(leaf, "_amax", None), leaf.block_sizes
        if amax is None or not block_sizes or block_sizes.get("type") == "dynamic":
            continue
        if leaf._constant_amax is not None:
            # A configured constant amax is one value for every block.
            continue
        blocks = 1
        for ax, size in enumerate(weight.shape):
            block = block_sizes.get(ax) or block_sizes.get(ax - weight.dim())
            blocks *= -(-size // block) if block else size
        if amax.numel() != blocks:
            return True
    return False


# Register the public te.pytorch.GroupedLinear class
@QuantModuleRegistry.register({te_grouped_linear.GroupedLinear: "te_GroupedLinear"})
class _QuantTEGroupedLinear(_ParallelLinear):
    @property
    def _functionals_to_replace(self):
        return (
            [(te_grouped_linear._GroupedLinear, "apply")]
            if torch.is_grad_enabled()
            else [(te_grouped_linear._GroupedLinear, "forward")]
        )

    @_functionals_to_replace.setter
    def _functionals_to_replace(self, value):
        self._functionals_to_replace = value

    def _setup(self):
        if getattr(self, "single_grouped_weight", False):
            # TE 2.21+ (Megatron-Core ``moe_single_grouped_weight``): one ``weight`` for all GEMMs.
            raise NotImplementedError(
                "ModelOpt quantization does not support Transformer Engine GroupedLinear with "
                "single_grouped_weight=True; build the model with single_grouped_weight=False."
            )
        if getattr(self, "fuse_wgrad_accumulation", False):
            warnings.warn(
                "fuse_wgrad_accumulation is not supported with ModelOpt quantization. "
                "Setting fuse_wgrad_accumulation to False."
            )
            self.fuse_wgrad_accumulation = False

        # GroupedMLP stores the weights as weight0, weight1, etc. To run setup in order to
        # initialize the quantizer states, self.weight is used to extract shape, dtype etc. Assigning
        # self.weight0 to self.weight to run the quantizer states initialization.
        assert not hasattr(self, "weight"), "self.weight should not exist for TEGroupedLinear"
        self.weight = self.weight0
        # Memorize the original weight.dtype for modelopt_post_restore given that
        # the dtype can change later.
        super()._setup()
        # Remove self.weight after setup.
        delattr(self, "weight")

        # Each fused expert gets its own weight quantizer (independent amax), stored in a
        # GroupedQuantizer (an nn.ModuleList) surfaced as ``weight_quantizer.{i}`` so the
        # fused-experts name normalizer maps them to ``*weight_quantizer`` and the stock configs
        # apply. This replaces the single shared weight quantizer ``super()._setup()`` installed.
        self.weight_quantizer = GroupedQuantizer(
            *(TensorQuantizer() for _ in range(self.num_gemms))
        )

        # Compile only the per-expert quantizer loop. The surrounding TE grouped GEMM remains
        # eager, and the opt-in flag leaves the default execution path unchanged.
        if env.tegrouped_compile_weight_loop():
            quantizers = tuple(self.weight_quantizer)

            def quantize_weights(*weights):
                return tuple(quantizer(weight) for quantizer, weight in zip(quantizers, weights))

            self._compiled_weight_quantizer_loop = torch.compile(
                quantize_weights,
                backend="inductor",
                fullgraph=False,
                mode="reduce-overhead",
            )

    def modelopt_post_restore(self, prefix: str = ""):
        # GroupedMLP stores the weights as weight0, weight1, etc. To run post_restore in order to
        # initialize the quantizer states, self.weight is used to extract shape, dtype etc. Assigning
        # self.weight0 to self.weight to run the quantizer states initialization.
        assert not hasattr(self, "weight"), "self.weight should not exist for TEGroupedLinear"
        self.weight = self.weight0
        super().modelopt_post_restore(prefix=prefix)
        # Remove self.weight after post_restore.
        delattr(self, "weight")

        # Preserve the loaded (calibrated) per-expert amax. Recomputing via max_calibrate
        # replaces MSE/static-calibrated (and QAD-frozen) amax with max|W|, which corrupts
        # static recipes on export and overwrites frozen amax on every QAD resume. Only
        # re-calibrate a quantizer whose loaded amax is shape-INCOMPATIBLE with its weight
        # (a genuine TP/EP change between save and restore); otherwise keep it as-is.
        # weight_quantizer is a GroupedQuantizer (one per expert) after _setup; guard defensively.
        if not isinstance(self.weight_quantizer, GroupedQuantizer):
            return

        from modelopt.torch.quantization.model_calib import max_calibrate

        for i in range(self.num_gemms):
            weight_i = getattr(self, f"weight{i}", None)
            if weight_i is None:
                continue
            wq_i = self.weight_quantizer[i]
            if any(pin_names(leaf) for leaf in wq_i.modules() if isinstance(leaf, TensorQuantizer)):
                # GGML pins hold no codes to dry-run until the weights load.
                continue
            # A per-channel amax restored at another TP size, which the per-channel kernels would
            # index past its end (a device-side assert). In a sharded restore its values load with
            # the weights, so it takes this weight's shape only, without reading the (maybe not yet
            # loaded) weight. Another restore loads the buffers as saved.
            misfits = []
            if getattr(self, "_modelopt_resharding_restore", False):
                misfits = _per_channel_amax_misfits(wq_i, weight_i)
            for leaf in misfits:
                leaf._amax = leaf._amax.new_empty(_per_channel_amax_shape(leaf, weight_i))
            if misfits or weight_i.device.type != "cuda":
                continue  # export loads weights on CPU; the fp4 dry-run needs CUDA — keep loaded amax
            q = wq_i[0] if isinstance(wq_i, SequentialQuantizer) else wq_i
            if not hasattr(q, "_amax") or q._amax is None:
                continue
            prev_fake = getattr(q, "_fake_quant", True)
            q._fake_quant = True
            # The dry run checks shapes only. The buffers may not hold values yet (``mto.restore()``
            # loads the state dict after this, into empty buffers), so it runs on ones of their
            # shapes and leaves the buffers as they were.
            held = [
                (buffer, buffer.clone())
                for leaf in wq_i.modules()
                if isinstance(leaf, TensorQuantizer)
                for buffer in leaf.buffers(recurse=False)
                if buffer.is_floating_point()
            ]
            try:
                with torch.no_grad():
                    for buffer, _ in held:
                        buffer.fill_(1)
                # The block kernels index a block amax unchecked, like the per-channel ones above
                # (a device-side assert), so its size is checked here.
                shape_ok = not _block_amax_misfits(wq_i, weight_i)
                if shape_ok:
                    wq_i(weight_i)  # dry-run: succeeds iff the loaded amax fits this weight
            except Exception as e:
                # Only a genuine amax/weight shape mismatch (a TP/EP change between save and
                # restore) may fall through to the max|W| recompute below. A CUDA/OOM/device or
                # any other error must NOT be silently turned into a recompute -- that would
                # discard the stored MSE/static/QAD amax this block exists to preserve. Re-raise
                # anything that is not clearly a shape mismatch.
                msg = str(e).lower()
                is_shape_mismatch = (
                    isinstance(e, RuntimeError)
                    and any(
                        k in msg for k in ("size", "shape", "must match", "broadcast", "dimension")
                    )
                    and not any(k in msg for k in ("cuda", "out of memory", "device-side", "nccl"))
                )
                if not is_shape_mismatch:
                    raise
                shape_ok = False
            finally:
                q._fake_quant = prev_fake
                with torch.no_grad():
                    for buffer, value in held:
                        buffer.copy_(value)
            if shape_ok:
                continue  # loaded amax is valid -> keep it, do NOT recompute
            # Recompute is lossy for static recipes; never do it silently.
            warnings.warn(
                f"{type(self).__name__}: restored amax {tuple(q._amax.shape)} for expert {i} "
                f"weight_quantizer is shape-incompatible with weight {tuple(weight_i.shape)} "
                f"(likely a TP/EP change); recomputing as max|W| and discarding the stored "
                f"MSE/static/QAD amax for this expert."
            )
            wq_i.reset_amax()
            # A sharded restore runs before the weights load (e.g. Megatron-Bridge's), so NaNs in
            # that memory must not fail calibration; the checkpoint's amax replaces it.
            max_calibrate(
                wq_i, lambda wq, w=weight_i: wq(torch.nan_to_num(w)), distributed_sync=False
            )

    def iter_weights_for_calibration(self):
        """Yield ``(weight_i, weight_quantizer)`` for each of the ``num_gemms`` grouped weights."""
        grouped = isinstance(self.weight_quantizer, GroupedQuantizer)
        for i in range(self.num_gemms):
            weight_i = getattr(self, f"weight{i}", None)
            if weight_i is not None:
                yield weight_i, (self.weight_quantizer[i] if grouped else self.weight_quantizer)

    def fold_weight(self, keep_attrs: bool = False):
        """Fold each grouped weight with its corresponding fake-quant quantizer."""
        quantizer_weights: dict[TensorQuantizer | SequentialQuantizer, list[torch.Tensor]] = {}
        for weight, quantizer in self.iter_weights_for_calibration():
            if (
                isinstance(quantizer, (TensorQuantizer, SequentialQuantizer))
                and quantizer.fake_quant
            ):
                quantizer_weights.setdefault(quantizer, []).append(weight)

        for quantizer, weights in quantizer_weights.items():
            self._fold_weight_quantizer(quantizer, weights, keep_attrs)

    @staticmethod
    def te_grouped_quantized_linear_fn(package, func_name, self, *args):
        _assert_te_fp8_enabled()
        # Locate `inp` by parameter name in the un-patched `_GroupedLinear.forward`
        # signature — robust to TE versions that move the m_splits/non_tensor_args
        # slot around (e.g. `m_splits` was packed into `non_tensor_args[0]` in TE
        # 2.10-2.15, then split back out into its own arg in TE 2.16+).
        # `num_gemms` comes from `self.num_gemms` (set by the public
        # `GroupedLinear.__init__`) rather than from introspecting `*args`, so it's
        # unaffected by that churn.
        # `*weights_and_biases` is the trailing variadic: weights, then biases.
        # See `te_quantized_linear_fn` for why we look up `_forward` here.
        # `_forward` path receives a leading None (placeholder ctx); `_apply` does not.
        orig_forward = getattr(
            te_grouped_linear._GroupedLinear,
            "_forward",
            te_grouped_linear._GroupedLinear.forward,
        )
        sig_params = list(inspect.signature(orig_forward).parameters)
        ctx_offset = 0 if func_name == "_forward" else 1
        inp_pos = sig_params.index("inp") - ctx_offset
        num_gemms = self.num_gemms
        if "fwd_args" in sig_params:
            # TE 2.21+: `(inp, fwd_args, *weights_and_biases)`, with no biases when `bias=False`.
            weights_start = sig_params.index("fwd_args") + 1 - ctx_offset
        else:
            # TE <= 2.20 always passes num_gemms biases after the weights.
            weights_start = len(args) - 2 * num_gemms

        new_args = list(args)
        new_args[inp_pos] = self.input_quantizer(args[inp_pos])
        weights = tuple(args[weights_start : weights_start + num_gemms])
        # Calibration mutates collector state and must stay outside Inductor/CUDAGraph capture.
        grouped = isinstance(self.weight_quantizer, GroupedQuantizer)
        use_compiled_loop = (
            grouped
            and hasattr(self, "_compiled_weight_quantizer_loop")
            and not any(_is_calibrating(quantizer) for quantizer in self.weight_quantizer)
        )
        if use_compiled_loop:
            quantized_weights = self._compiled_weight_quantizer_loop(*weights)
        else:
            quantized_weights = (
                _try_grouped_weight_quant(self.weight_quantizer, weights) if grouped else None
            )
            if quantized_weights is None:
                quantized_weights = tuple(
                    (self.weight_quantizer[gemm_idx] if grouped else self.weight_quantizer)(weight)
                    for gemm_idx, weight in enumerate(weights)
                )
        for gemm_idx, quantized_weight in enumerate(quantized_weights):
            new_args[weights_start + gemm_idx] = quantized_weight
        output = getattr(package, func_name)(*new_args)
        # TE 2.15+ returns `(out, new_workspaces)`; TE <= 2.14 returns just `out`.
        # Only the activation tensor participates in output quantization.
        if isinstance(output, tuple):
            return (self.output_quantizer(output[0]), *output[1:])
        return self.output_quantizer(output)

    # Override the quantized linear function
    _quantized_linear_fn = te_grouped_quantized_linear_fn


def _has_transforms(quantizer) -> bool:
    """Whether ``quantizer`` scales or rotates its input before QDQ."""
    members = list(quantizer) if isinstance(quantizer, SequentialQuantizer) else [quantizer]
    return any(q.pre_quant_scale is not None or q.rotate_is_enabled for q in members)


def _transform_vjp(quantizer, grad: torch.Tensor) -> torch.Tensor:
    """Apply the VJP of ``quantizer``'s transforms (STE through QDQ) along ``grad``'s last dim."""
    members = list(quantizer) if isinstance(quantizer, SequentialQuantizer) else [quantizer]
    for member in reversed(members):
        # The normalized Hadamard transform is symmetric; rotated back after QDQ, it cancels.
        if member.rotate_is_enabled and not member.rotate_back_is_enabled:
            grad = member._rotate_inputs(grad)
        if member.pre_quant_scale is not None:
            grad = (grad * member.pre_quant_scale).to(grad.dtype)
    return grad


class _QuantLayerNormLinearFunc(torch.autograd.Function):
    """Patched version of _LayerNormLinear to quantize the input to the GEMM operation."""

    @staticmethod
    def forward(ctx, inp, ln_weight, ln_bias, weight, *args, **kwargs):
        input_quantizer, weight_quantizer, unquantized_rows = (
            _QuantLayerNormLinearFunc.modelopt_quantizers
        )

        qweight = weight_quantizer(weight)
        if unquantized_rows is not None:
            # Deployment keeps these rows in BF16: they skip QDQ but keep the quantizers' scaling
            # and rotation. Not in place: the fake-quant weight cache may hold qweight.
            row_weight = apply_without_qdq(weight_quantizer, weight[unquantized_rows])
            qweight = torch.cat(
                (
                    qweight[: unquantized_rows.start],
                    row_weight.to(qweight.dtype),
                    qweight[unquantized_rows.stop :],
                )
            )
        qweight.requires_grad = weight.requires_grad
        if ctx is not None:
            # We need to recompute the quantized input for the backward pass, so we save the input_quantizer
            ctx.modelopt_input_quantizer = input_quantizer
            ctx.modelopt_weight_quantizer = weight_quantizer
            ctx.modelopt_unquantized_rows = unquantized_rows

        original_gemm = te_layernorm_linear.general_gemm

        def _patched_general_gemm(gemm_weight, input, *gemm_args, **gemm_kwargs):
            qinput = input_quantizer(input)
            outputs = original_gemm(gemm_weight, qinput, *gemm_args, **gemm_kwargs)
            if unquantized_rows is not None:
                bias = gemm_kwargs.get("bias")
                outputs[0][..., unquantized_rows] = torch.nn.functional.linear(
                    apply_without_qdq(input_quantizer, input).to(row_weight.dtype),
                    row_weight,
                    None if bias is None else bias[unquantized_rows],
                ).to(outputs[0].dtype)
            return outputs

        with replace_function(
            te_layernorm_linear,
            "general_gemm",
            _patched_general_gemm,
        ):
            outputs = te_layernorm_linear._og_LayerNormLinear.forward(
                ctx, inp, ln_weight, ln_bias, qweight, *args, **kwargs
            )
        return outputs

    # TODO: Support non-pass-through backward behavior for activation quantization
    @staticmethod
    def backward(ctx, *grad_outputs):
        """Backward pass for _QuantLayerNormLinearFunc functional.

        The backward pass input and weight gradient estimation uses straight through estimator (STE).
        We should add support for advanced gradient estimation techniques like STE with clipping.
        However this is a low priority item.
        """
        gemm_call_counter = {"count": 0}

        original_gemm = te_layernorm_linear.general_gemm
        input_quantizer = ctx.modelopt_input_quantizer
        weight_quantizer = ctx.modelopt_weight_quantizer

        def _patched_general_gemm(a, b, *gemm_args, **gemm_kwargs):
            # The first time, gemm is used for dgrad calculation
            # dgrad GEMM; dx = dy * qw; Called as gemm(qw, dy, ...)
            if gemm_call_counter["count"] == 0:
                gemm_call_counter["count"] += 1
                if not input_transforms:
                    return original_gemm(a, b, *gemm_args, **gemm_kwargs)
                # The input transforms' VJP goes on this rank's dgrad before TE reduces it across
                # TP ranks, whose transforms can differ (e.g. SmoothQuant scales of standalone
                # column-parallel layers aren't synced), which is why _QuantTELayerNormLinear turns
                # off TE's userbuffer dgrad reduce-scatter. A quantized output (TE FP8) leaves no such
                # point: there it goes on the weight instead, at the cost of rounding the transformed
                # weight.
                if (
                    gemm_kwargs.get("extra_output") is not None
                    or gemm_kwargs.get("quantization_params") is not None
                ):
                    a = _transform_vjp(input_quantizer, a)
                    return original_gemm(a, b, *gemm_args, **gemm_kwargs)
                outputs = original_gemm(a, b, *gemm_args, **gemm_kwargs)
                # In place: TE may read the dgrad from the buffer the GEMM wrote (userbuffers).
                outputs[0].copy_(_transform_vjp(input_quantizer, outputs[0]))
                return outputs

            # The second time, gemm is used for wgrad calculation
            # wgrad GEMM; dqw = dy^T * x; Called as gemm(x, dy, ..);

            # x should be quantized input (qinput) for the backward pass as per chain rule,
            # but gemm is called with the unquantized input (a)
            # So lets first get the quantized input (qinput) and then call the gemm
            qinput = input_quantizer(a)
            # The transform VJP applies to this GEMM's gradient only, not to one it accumulates into
            # (fused wgrad accumulation).
            main_grad = gemm_kwargs.get("out") if weight_transforms else None
            accumulate = gemm_kwargs.get("accumulate", False)
            if main_grad is not None:
                gemm_kwargs = {**gemm_kwargs, "out": None, "accumulate": False}
            outputs = original_gemm(qinput, b, *gemm_args, **gemm_kwargs)
            if outputs[0] is None:
                return outputs
            rows = ctx.modelopt_unquantized_rows
            if rows is not None:
                # The forward computed these rows from the unquantized input.
                x = apply_without_qdq(input_quantizer, a)
                dy = b[..., rows].reshape(-1, rows.stop - rows.start)
                outputs[0][rows] = (dy.t() @ x.reshape(dy.shape[0], -1).to(dy.dtype)).to(
                    outputs[0].dtype
                )
            if not weight_transforms:
                return outputs
            # This is the gradient of the transformed weight; chain it to the stored weight.
            wgrad = _transform_vjp(weight_quantizer, outputs[0])
            if main_grad is not None:
                wgrad = main_grad.add_(wgrad) if accumulate else main_grad.copy_(wgrad)
            return (wgrad, *outputs[1:])

        weight_transforms = _has_transforms(weight_quantizer)
        input_transforms = _has_transforms(input_quantizer)
        with replace_function(te_layernorm_linear, "general_gemm", _patched_general_gemm):
            # During backward, the patch does not exist; autograd will automatically use
            # _QuantLayerNormLinearFunc.backward
            outputs = te_layernorm_linear._LayerNormLinear.backward(ctx, *grad_outputs)

        for name in (
            "modelopt_input_quantizer",
            "modelopt_weight_quantizer",
            "modelopt_unquantized_rows",
        ):
            delattr(ctx, name)
        return outputs


@QuantModuleRegistry.register({te.pytorch.LayerNormLinear: "te_LayerNormLinear"})
class _QuantTELayerNormLinear(_ParallelLinear):
    _functionals_to_replace = []
    # The GEMM reads the normalized forward argument: calibration reads it from the input quantizer.
    _fused_input_norm = True

    def _setup(self):
        super()._setup()
        if getattr(self, "fuse_wgrad_accumulation", False):
            warnings.warn(
                "fuse_wgrad_accumulation is not supported with ModelOpt quantization. "
                "Setting fuse_wgrad_accumulation to False."
            )
            self.fuse_wgrad_accumulation = False
        if getattr(self, "ub_overlap_rs_dgrad", False):
            # The backward applies the input transforms' VJP (e.g. a pre-quant scale) to each TP
            # rank's dgrad between its GEMM and the reduce-scatter, which this fuses. Set here, so
            # all ranks agree whatever transforms each has, with no collective in the backward.
            warnings.warn(
                "ub_overlap_rs_dgrad is not supported with ModelOpt quantization of LayerNormLinear. "
                "Setting ub_overlap_rs_dgrad to False: the dgrad is reduce-scattered after its GEMM."
            )
            self.ub_overlap_rs_dgrad = False

    def fold_weight(self, keep_attrs: bool = False):
        """Fold the weight quantizer, keeping the rows the forward pass leaves unquantized."""
        rows = getattr(self, "_modelopt_unquantized_output_rows", None)
        unquantized = None
        if rows is not None:
            with torch.no_grad():
                # Cloned: without transforms this returns a view of the weight that folding overwrites.
                unquantized = apply_without_qdq(self.weight_quantizer, self.weight[rows]).clone()
        super().fold_weight(keep_attrs)
        if unquantized is not None:
            self.weight.data[rows] = unquantized.to(self.weight.dtype)

    @torch.no_grad()
    def _initialize_qdq_weights(self, initialized):
        if not self._is_selected_for_initialization(self.weight, self.weight_quantizer):
            return
        rows = getattr(self, "_modelopt_unquantized_output_rows", None)
        original = self.weight[rows].detach().clone() if rows is not None else None
        super()._initialize_qdq_weights(initialized)
        if original is not None:
            self.weight[rows] = original

    def forward(self, *args, **kwargs):
        """Call ModelOpt patch for _LayerNormLinear functional."""
        _assert_te_fp8_enabled()
        # This is multi-process safe (such as in torch distributed jobs), not multi-thread safe
        _QuantLayerNormLinearFunc.modelopt_quantizers = (
            self.input_quantizer,
            self.weight_quantizer,
            getattr(self, "_modelopt_unquantized_output_rows", None),
        )
        with replace_function(
            te_layernorm_linear,
            "_LayerNormLinear",
            _QuantLayerNormLinearFunc,
            "_og_LayerNormLinear",
        ):
            outputs = super().forward(*args, **kwargs)
        delattr(_QuantLayerNormLinearFunc, "modelopt_quantizers")
        if isinstance(outputs, tuple):
            return (self.output_quantizer(outputs[0]), *outputs[1:])
        return self.output_quantizer(outputs)
