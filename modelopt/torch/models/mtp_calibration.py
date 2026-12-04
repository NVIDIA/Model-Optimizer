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

"""Calibrate a multi-token-prediction (MTP) head that the model's forward skips.

Some models keep their MTP head as a submodule of the decoder but run it only on request, so a calibration forward
never reaches it: its input quantizers collect no statistics and activation-based weight searches (AWQ, GPTQ, local
Hessian) see no inputs, so the head cannot be exported quantized. A decoder that exposes
``get_mtp_hidden_states(input_ids, hidden_states, attention_mask)`` runs the head from its own outputs and the token
ids; :func:`install_mtp_calibration_forward` calls it after each decoder forward while the head is being calibrated.
:func:`~modelopt.torch.models.hf.prepare_model_for_calibration` installs it for model types without a calibration
hook of their own.

ModelOpt's default exclusions disable every ``*mtp.*`` quantizer, so a recipe that quantizes the head re-enables its
quantizers after them.
"""

import inspect

import torch
from torch import nn

from modelopt.torch.quantization.model_calib import _WeightInputHook
from modelopt.torch.quantization.nn import TensorQuantizer
from modelopt.torch.quantization.utils.calib_utils import GPTQHelper

__all__ = ["install_mtp_calibration_forward"]

_INSTALLED = "_modelopt_mtp_calibration_forward"


def _find_mtp_decoder(model: nn.Module) -> nn.Module | None:
    """Return the submodule that owns an ``mtp`` head and ``get_mtp_hidden_states``, if any."""
    for module in model.modules():
        if getattr(module, "mtp", None) is not None and callable(
            getattr(module, "get_mtp_hidden_states", None)
        ):
            return module
    return None


def _mtp_is_calibrating(mtp: nn.Module) -> bool:
    """Whether a quantizer of ``mtp`` collects statistics or a weight search caches its inputs.

    Both happen only during calibration, so evaluation and AutoQuantize scoring forwards skip the head.
    """
    for module in mtp.modules():
        if isinstance(module, TensorQuantizer) and module.is_enabled and module._if_calib:
            return True
        # AWQ, GPTQ, local Hessian and imatrix collect inputs with the activation quantizers disabled; for
        # fused experts their collectors hook the (possibly disabled) input quantizers
        hooks = [*module._forward_pre_hooks.values(), *module._forward_hooks.values()]
        if (
            hasattr(module, "_forward_no_awq")
            or hasattr(module, GPTQHelper.CACHE_NAME)
            or any(isinstance(hook, _WeightInputHook) for hook in hooks)
        ):
            return True
    return False


def install_mtp_calibration_forward(model: nn.Module) -> bool:
    """Run the MTP head of ``model`` after each decoder forward that calibrates it; return whether it has one.

    Idempotent. The token ids and attention mask come from the call to ``model`` itself, passed positionally or
    by keyword, because a multimodal wrapper may pass its language model ``inputs_embeds`` only; the hidden states
    are the decoder output (``last_hidden_state`` or the first element of a tuple).
    """
    decoder = _find_mtp_decoder(model)
    if decoder is None:
        return False
    if getattr(decoder, _INSTALLED, False):
        return True
    call: dict = {}

    def record_inputs(module, args, kwargs):
        try:  # name the positional arguments, e.g. ``model(input_ids, attention_mask)``
            named = inspect.signature(module.forward).bind_partial(*args, **kwargs).arguments
        except (TypeError, ValueError):
            named = {}
        # a forward taking ``(*args, **kwargs)`` names neither input: fall back to the keywords and first argument
        input_ids = named.get("input_ids", kwargs.get("input_ids", args[0] if args else None))
        is_ids = torch.is_tensor(input_ids) and not input_ids.is_floating_point()
        call["input_ids"] = input_ids if is_ids else None
        call["attention_mask"] = named.get("attention_mask", kwargs.get("attention_mask"))

    def run_mtp(_module, _args, _kwargs, output):
        input_ids = call.get("input_ids")
        if input_ids is None or not _mtp_is_calibrating(decoder.mtp):
            return
        hidden_states = getattr(output, "last_hidden_state", None)
        if hidden_states is None and isinstance(output, (tuple, list)) and output:
            hidden_states = output[0]
        # e.g. image tokens expanded inside the decoder: the token ids no longer match the positions
        if hidden_states is None or hidden_states.shape[:2] != input_ids.shape[:2]:
            return
        decoder.get_mtp_hidden_states(input_ids, hidden_states, call.get("attention_mask"))

    model.register_forward_pre_hook(record_inputs, with_kwargs=True)
    decoder.register_forward_hook(run_mtp, with_kwargs=True)
    # forget the call's inputs when it returns or raises, so a later direct decoder call cannot reuse them
    model.register_forward_hook(lambda *_: call.clear(), always_call=True)
    setattr(decoder, _INSTALLED, True)
    return True
