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

"""AdamW with fp32 master weights, for models trained in a lower precision.

The DFlash draft trains alongside a frozen bf16 target and is cast to match it, so AdamW
allocates its moments with ``zeros_like(p)`` in bf16 -- and bf16 cannot represent the
updates Adam's second moment accumulates. At ``beta2=0.999`` a single step changes ``v`` by
at most 0.1%, while the smallest change bf16 can represent near ``v`` is about 0.4%, so
every decrease rounds back to the same number, ``v`` can only grow, and since the update is
divided by ``sqrt(v)`` the effective step size shrinks on its own from step 1, at any
learning rate.

This keeps the model in its training dtype and holds the extra precision in the optimizer
instead: an fp32 master copy of each low-precision parameter, fp32 moments, the AdamW
update applied to the master, and the result copied back down. Nothing has to reconcile
dtypes at forward time, because the model never holds a dtype the rest of it does not.
"""

import torch
from torch.distributed.tensor import DTensor
from torch.optim.adamw import adamw
from transformers import TrainerCallback

try:  # ships with torch's CUDA builds; without it the update runs on torch's kernels
    import triton
    import triton.language as tl
except ImportError:
    triton = None

__all__ = ["MasterWeightAdamW", "VerifyMasterWeightsCallback"]

# State keys this optimizer adds or owns, all of which must stay fp32 across a resume.
_FP32_STATE_KEYS = ("master", "exp_avg", "exp_avg_sq", "max_exp_avg_sq")

_UPDATE_BLOCK = 2048

if triton is not None:

    @triton.jit
    def _master_adamw_kernel(
        param_ptr,
        grad_ptr,
        master_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        bias_correction1_ptr,
        bias_correction2_sqrt_ptr,
        grad_scale_ptr,
        numel,
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        has_master: tl.constexpr,
        has_grad_scale: tl.constexpr,
        has_weight_decay: tl.constexpr,
        block: tl.constexpr,
    ):
        # torch's fused AdamW math (ATen/native/cuda/fused_adam_utils.cuh) op for op, so the
        # update is bit-identical, reading the gradient and writing the parameter in their own
        # dtype rather than through fp32 copies of both.
        offs = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
        mask = offs < numel
        # torch rounds the group's float hyperparameters to fp32 before any arithmetic.
        lr, beta1, beta2 = lr.to(tl.float32), beta1.to(tl.float32), beta2.to(tl.float32)
        eps, weight_decay = eps.to(tl.float32), weight_decay.to(tl.float32)
        bias_correction1 = tl.load(bias_correction1_ptr)
        bias_correction2_sqrt = tl.load(bias_correction2_sqrt_ptr)
        grad = tl.load(grad_ptr + offs, mask=mask)
        if has_grad_scale:  # clipping's in-place `grad.mul_(scale)`, which casts the scale too
            scale = tl.load(grad_scale_ptr).to(grad.dtype).to(tl.float32)
            grad = (grad.to(tl.float32) * scale).to(grad.dtype)
        grad = grad.to(tl.float32)
        state_ptr = master_ptr if has_master else param_ptr
        param = tl.load(state_ptr + offs, mask=mask)
        exp_avg = tl.load(exp_avg_ptr + offs, mask=mask)
        exp_avg_sq = tl.load(exp_avg_sq_ptr + offs, mask=mask)
        if has_weight_decay:
            param = tl.fma(-(lr * weight_decay), param, param)
        exp_avg = tl.fma(beta1, exp_avg, tl.fma(-beta1, grad, grad))
        grad_sq = grad * grad
        exp_avg_sq = tl.fma(beta2, exp_avg_sq, tl.fma(-beta2, grad_sq, grad_sq))
        denom = tl.div_rn(tl.sqrt_rn(exp_avg_sq), bias_correction2_sqrt) + eps
        param = param - tl.div_rn(tl.div_rn(lr, bias_correction1) * exp_avg, denom)
        tl.store(state_ptr + offs, param, mask=mask)
        tl.store(exp_avg_ptr + offs, exp_avg, mask=mask)
        tl.store(exp_avg_sq_ptr + offs, exp_avg_sq, mask=mask)
        if has_master:
            tl.store(param_ptr + offs, param.to(param_ptr.dtype.element_ty), mask=mask)


def _triton_update_supported(group, params) -> bool:
    """Whether ``_master_adamw_kernel`` can run this group's update in place of torch's."""
    return (
        triton is not None
        and bool(group.get("fused"))
        and not group.get("amsgrad", False)
        and not group.get("maximize", False)
        and not isinstance(group["lr"], torch.Tensor)
        and all(
            p.is_cuda
            and not isinstance(p, DTensor)
            and p.is_contiguous()
            and p.grad.is_contiguous()
            and p.grad.dtype == p.dtype
            for p in params
        )
    )


class MasterWeightAdamW(torch.optim.AdamW):
    """AdamW that keeps an fp32 master copy of every non-fp32 parameter.

    A drop-in replacement: it subclasses ``AdamW``, so param groups, weight decay and any
    LR scheduler behave unchanged. Parameters that are already fp32 are updated in place
    with no master copy, so a mixed-dtype model pays memory only where it buys precision.

    The master and both moments live in ``self.state[p]``, which is what ``state_dict()``
    serialises, so HF ``Trainer``'s ``optimizer.pt`` carries them across a resume.
    """

    _grad_scale = None  # set by `clip_grad_norm_` for the next step to apply

    def clip_grad_norm_(self, parameters, max_norm):
        """``torch.nn.utils.clip_grad_norm_``, applied by the next ``step`` as it reads the grads.

        Clipping multiplies every gradient in place, and the update then reads them all again.
        When every group runs the fused update, the update applies the scale instead, with the
        same result to the bit. Returns the gradients' total norm before clipping.
        """
        parameters = list(parameters)
        if not all(
            _triton_update_supported(group, [p for p in group["params"] if p.grad is not None])
            for group in self.param_groups
        ):
            return torch.nn.utils.clip_grad_norm_(parameters, max_norm)
        total_norm = torch.nn.utils.get_total_norm(
            [p.grad for p in parameters if p.grad is not None]
        )
        self._grad_scale = torch.clamp(float(max_norm) / (total_norm + 1e-6), max=1.0)
        return total_norm

    @torch.no_grad()
    def step(self, closure=None):
        """Run one AdamW step in fp32 and write the result back at the parameter's dtype.

        This is ``AdamW.step`` with one substitution: the tensors handed to the functional
        update are the fp32 masters rather than the parameters. Everything else -- the
        group options, the lazy state init, the update itself -- is torch's.

        Swapping ``p.data`` to the master and calling ``super().step()`` would be shorter,
        but it is silently wrong under FSDP2: for a ``DTensor`` parameter the assignment
        updates the wrapper's reported dtype while the local shard stays in the model's, so
        ``zeros_like(p)`` allocates the moments in bf16 after all.

        On CUDA with ``fused=True``, the update runs as one Triton kernel per parameter that
        reads the gradient and writes the parameter directly, bit-identical to torch's.
        """
        loss = None
        if closure is not None:
            # `step(closure)` is documented to re-evaluate the loss, which means calling
            # `backward()`; the `no_grad` above would make any such closure raise instead.
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get("differentiable"):
                raise ValueError(
                    "differentiable AdamW builds a graph through the update, but this "
                    "optimizer applies the update to a master copy and then copies the result "
                    "into the parameter, so the graph would stop at that copy. Accepting the "
                    "option would leave it silently inert."
                )
            amsgrad = group.get("amsgrad", False)
            capturable = group.get("capturable", False)
            # The fused kernel updates the tensors it is handed -- the fp32 masters -- in one
            # pass, and like `capturable` it keeps the step count on the parameter's device.
            fused = bool(group.get("fused"))
            params, targets, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, steps = (
                [],
                [],
                [],
                [],
                [],
                [],
            )
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                # Repair first, so that everything below reads fp32. A restore that never
                # reaches `load_state_dict` -- DeepSpeed replaces the optimizer outright and
                # never calls it -- leaves the base class's cast to the parameter's dtype in
                # place, and a bf16 master reads as present, so it would survive the creation
                # below and then be updated in bf16. Keyed off `_FP32_STATE_KEYS` rather than
                # a list written out here, so it cannot go back out of step with it.
                for key in _FP32_STATE_KEYS:
                    value = state.get(key)
                    if value is not None and value.dtype != torch.float32:
                        state[key] = value.float()
                needs_master = p.dtype != torch.float32
                # Per key rather than `if not state`: a resume restores the moments without a
                # master -- from plain AdamW, or from the fp32-draft implementation this
                # replaces -- and an all-or-nothing guard falls straight through to
                # `state["master"]` below and raises a bare KeyError.
                if needs_master and "master" not in state:
                    state["master"] = p.detach().float().clone()
                reference = state.get("master", p)
                for key in ("exp_avg", "exp_avg_sq", *(("max_exp_avg_sq",) if amsgrad else ())):
                    if key not in state:
                        state[key] = torch.zeros_like(reference)
                # torch keeps this on the parameter's device under `capturable` and `fused`,
                # and those updates assert on it; everywhere else a CPU scalar is the
                # documented fast path. Moved when a resume switches between the two.
                step_device = p.device if capturable or fused else torch.device("cpu")
                if "step" not in state:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=step_device)
                elif state["step"].device != step_device:
                    state["step"] = state["step"].to(step_device)
                params.append(p)
                targets.append(state["master"] if needs_master else p)
                exp_avgs.append(state["exp_avg"])
                exp_avg_sqs.append(state["exp_avg_sq"])
                if amsgrad:
                    max_exp_avg_sqs.append(state["max_exp_avg_sq"])
                steps.append(state["step"])

            if not targets:
                continue

            beta1, beta2 = group["betas"]
            if _triton_update_supported(group, params):
                torch._foreach_add_(steps, 1)  # what torch's fused update does first
                # torch's pow, not Triton's: libdevice's differs from CUDA's in the last bit,
                # and 1 - beta2**step magnifies that into the update.
                bias_corrections = []
                for beta in (beta1, beta2):
                    correction = torch._foreach_pow(beta, steps)
                    torch._foreach_neg_(correction)
                    torch._foreach_add_(correction, 1)
                    bias_corrections.append(correction)
                torch._foreach_sqrt_(bias_corrections[1])
                for p, target, exp_avg, exp_avg_sq, bias_correction1, bias_correction2_sqrt in zip(
                    params, targets, exp_avgs, exp_avg_sqs, *bias_corrections
                ):
                    _master_adamw_kernel[(triton.cdiv(p.numel(), _UPDATE_BLOCK),)](
                        p,
                        p.grad,
                        target,
                        exp_avg,
                        exp_avg_sq,
                        bias_correction1,
                        bias_correction2_sqrt,
                        bias_correction1 if self._grad_scale is None else self._grad_scale,
                        p.numel(),
                        group["lr"],
                        beta1,
                        beta2,
                        group["eps"],
                        group["weight_decay"],
                        has_master=target is not p,
                        has_grad_scale=self._grad_scale is not None,
                        has_weight_decay=group["weight_decay"] != 0,
                        block=_UPDATE_BLOCK,
                        num_warps=8,
                        enable_fp_fusion=False,
                    )
                continue

            if self._grad_scale is not None:
                torch._foreach_mul_([p.grad for p in params], self._grad_scale)
            grads = [p.grad if p.grad.dtype == torch.float32 else p.grad.float() for p in params]
            adamw(
                targets,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_exp_avg_sqs,
                steps,
                amsgrad=amsgrad,
                beta1=beta1,
                beta2=beta2,
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                eps=group["eps"],
                maximize=group.get("maximize", False),
                foreach=group.get("foreach"),
                capturable=capturable,
                fused=fused,
            )
            for param, target in zip(params, targets):
                if target is not param:
                    param.copy_(target)

        self._grad_scale = None
        return loss

    def load_state_dict(self, state_dict):
        """Restore, without letting the base class round the fp32 state to the parameters.

        ``Optimizer.load_state_dict`` casts every restored state tensor except ``step`` to
        its parameter's dtype. For a bf16 model that silently rounds the master copy and both
        moments on every resume -- the exact loss this optimizer exists to avoid, and
        invisible, since training continues and the loss keeps falling. The incoming
        ``state_dict`` still holds the saved tensors, so they are put back afterwards, at
        fp32: a checkpoint written by plain ``AdamW`` saved bf16 moments, and restoring those
        verbatim would leave the feature inert for the whole resumed run.
        """
        # Which kernel runs the update is this run's choice, not state to restore: a
        # checkpoint from a foreach run must not switch a fused run back, nor the reverse.
        kernels = [(group.get("fused"), group.get("foreach")) for group in self.param_groups]
        super().load_state_dict(state_dict)
        for group, (fused, foreach) in zip(self.param_groups, kernels):
            group["fused"], group["foreach"] = fused, foreach
        # The positional id -> parameter map the base class builds, rather than an integer
        # index into a flattened parameter list: FSDP2 restores through torch's distributed
        # checkpoint, which keys the state by module FQN and deliberately does not convert
        # back, so an integer-only lookup skips every entry and leaves the downcast in place.
        id_map = dict(
            zip(
                [ident for group in state_dict["param_groups"] for ident in group["params"]],
                [p for group in self.param_groups for p in group["params"]],
            )
        )
        for param_id, saved in state_dict["state"].items():
            param = id_map.get(param_id)
            if param is None:
                continue
            for key in _FP32_STATE_KEYS:
                value = saved.get(key)
                if isinstance(value, torch.Tensor):
                    self.state[param][key] = value.detach().to(
                        device=param.device, dtype=torch.float32, copy=True
                    )
        for group in self.param_groups:
            for param in group["params"]:
                state = self.state.get(param)
                if state is not None and param.dtype == torch.float32 and "master" in state:
                    # Saved by a run whose draft was bf16. On an fp32 parameter `step()` updates
                    # the parameter directly, so a master left here never advances, is written
                    # back out, and silently rolls the weights back on the next bf16 resume.
                    state.pop("master")


class VerifyMasterWeightsCallback(TrainerCallback):
    """Fail loudly when master weights were asked for but the optimizer does not keep them.

    Wiring the optimizer is the caller's job, so a training loop that builds its own
    ``AdamW`` gets bf16 moments and no error -- the feature is simply absent, and the only
    symptom is a drafter that trains a little worse. Checked after the first step this
    process takes, which is when the moments exist.
    """

    _checked = False

    def on_train_begin(self, args, state, control, **kwargs):
        """Arm the check for this ``train()`` call."""
        self._checked = False
        return control

    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        """Check the optimizer's moment dtypes once, at the end of the first step taken.

        The first step *taken*, not ``global_step == 1``: a resume restores ``global_step``
        from the checkpoint, so an exact step number never matches again and the check is
        dead on precisely the path that can silently lose the fp32 state -- a checkpoint
        restored through anything that does not go through ``MasterWeightAdamW``'s own
        ``load_state_dict`` comes back at the parameter's dtype.
        """
        if self._checked or optimizer is None:
            return control
        inner = getattr(optimizer, "optimizer", optimizer)  # unwrap accelerate
        dtypes = {
            value.dtype
            for param_state in inner.state.values()
            for key, value in param_state.items()
            if key in _FP32_STATE_KEYS and isinstance(value, torch.Tensor)
        }
        if not dtypes:
            # Nothing allocated, so no step landed -- a ``GradScaler`` can skip the first one
            # on a non-finite gradient. Disarming here would pass the run on an empty check.
            return control
        self._checked = True
        if dtypes != {torch.float32}:
            raise RuntimeError(
                f"dflash_fp32_master_weights is set, but the optimizer's Adam moments are "
                f"{dtypes} rather than fp32, so the flag is doing nothing. The training loop "
                f"has to build {MasterWeightAdamW.__name__}; see "
                f"examples/speculative_decoding/eagle_utils.py for how the shipped one does it."
            )
        return control
