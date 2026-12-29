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
ids; :func:`install_mtp_calibration_forward` calls it after each model call that calibrates the head.
:func:`~modelopt.torch.models.hf.prepare_model_for_calibration` installs it for model types without a calibration
hook of their own.

ModelOpt's default exclusions disable every ``*mtp.*`` quantizer, so a recipe that quantizes the head re-enables its
quantizers after them.
"""

import inspect
import threading

import torch
from torch import nn

from modelopt.torch.quantization.model_calib import _calibration_running, _WeightInputHook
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
    """Whether a running calibration has a quantizer of ``mtp`` collecting or a weight search caching its inputs.

    Evaluation and AutoQuantize scoring forwards skip the head, and so does every forward once the calibration
    has ended, even one that failed and left a quantizer collecting, also while another model calibrates. The
    calibration is asked for the collecting module itself: it may be of the head's model, of a part of the head,
    or of a stand-in that holds only quantizers.
    """
    if not _calibration_running():
        return False
    for module in mtp.modules():
        collecting = isinstance(module, TensorQuantizer) and module.is_enabled and module._if_calib
        if not collecting:
            # AWQ, GPTQ, local Hessian and imatrix collect inputs with the activation quantizers disabled; for
            # fused experts their collectors hook the (possibly disabled) input quantizers
            hooks = [*module._forward_pre_hooks.values(), *module._forward_hooks.values()]
            collecting = (
                hasattr(module, "_forward_no_awq")
                or hasattr(module, GPTQHelper.CACHE_NAME)
                or any(isinstance(hook, _WeightInputHook) for hook in hooks)
            )
        if collecting and _calibration_running(module):
            return True
    return False


class _ModelCalls(threading.local):
    """The calls to the model in progress on a thread, innermost last, each with its own inputs."""

    def __init__(self):
        self.stack: list[dict] = []


def install_mtp_calibration_forward(model: nn.Module) -> bool:
    """Run the MTP head of ``model`` after each model call that calibrates it; return whether it has one.

    Idempotent for a given ``model``. The token ids and attention mask come from the call to ``model`` itself, passed
    positionally or by keyword, because a multimodal wrapper may pass its language model ``inputs_embeds`` only; the
    hidden states are the decoder output of that call (``last_hidden_state`` or the first element of a tuple). The
    head runs when the call returns, unless the call ran it already. Its hook goes ahead of the hooks already on
    ``model``, so on an FSDP2 root it runs before FSDP2 shards the root's own parameters again: the head reads them
    as the call left them, and no rank changes what is gathered. Nested calls, and calls on other threads, keep
    their own inputs. Installing on the decoder and on a wrapper of it serves calls to either: a call to the wrapper
    still runs the head once.
    """
    if not isinstance(model, nn.Module):
        return False
    decoder = _find_mtp_decoder(model)
    if decoder is None:
        return False
    # marked on the model that gets the hooks: a decoder may be installed on through several roots
    if getattr(model, _INSTALLED, False):
        return True
    calls = _ModelCalls()

    def enter(module, args, kwargs):
        try:  # name the positional arguments, e.g. ``model(input_ids, attention_mask)``
            named = inspect.signature(module.forward).bind_partial(*args, **kwargs).arguments
        except (TypeError, ValueError):
            named = {}
        # a forward taking ``(*args, **kwargs)`` names neither input: fall back to the keywords and first argument
        input_ids = named.get("input_ids", kwargs.get("input_ids", args[0] if args else None))
        is_ids = torch.is_tensor(input_ids) and not input_ids.is_floating_point()
        calls.stack.append(
            {
                "input_ids": input_ids if is_ids else None,
                "attention_mask": named.get("attention_mask", kwargs.get("attention_mask")),
                "hidden_states": None,
                "ran_mtp": False,
            }
        )

    def record_hidden_states(_module, _args, output):
        if not calls.stack:  # the decoder called on its own, outside a call to the model
            return
        hidden_states = getattr(output, "last_hidden_state", None)
        if hidden_states is None and isinstance(output, (tuple, list)) and output:
            hidden_states = output[0]
        calls.stack[-1]["hidden_states"] = hidden_states

    def mark_mtp_ran(*_):
        if calls.stack:
            calls.stack[-1]["ran_mtp"] = True

    def run_mtp(_module, _args, _output):
        if not calls.stack:
            return
        call = calls.stack[-1]
        input_ids, hidden_states = call["input_ids"], call["hidden_states"]
        if call["ran_mtp"] or input_ids is None or not torch.is_tensor(hidden_states):
            return
        # e.g. image tokens expanded inside the decoder: the token ids no longer match the positions
        if hidden_states.shape[:2] != input_ids.shape[:2] or not _mtp_is_calibrating(decoder.mtp):
            return
        decoder.get_mtp_hidden_states(input_ids, hidden_states, call["attention_mask"])

    def leave(*_):
        if calls.stack:
            calls.stack.pop()

    model.register_forward_pre_hook(enter, with_kwargs=True, prepend=True)
    # a call that runs the head itself, e.g. on request, does not get a second run. A child that the head shares
    # with the rest of the model, such as tied embeddings, runs in every call and says nothing about the head.
    head = set(decoder.mtp.modules())
    shared = {
        child for module in model.modules() if module not in head for child in module.children()
    }
    for module in (decoder.mtp, *decoder.mtp.children()):
        if module is decoder.mtp or module not in shared:
            module.register_forward_pre_hook(mark_mtp_ran)
    # When the call returns, and ahead of FSDP2's own hook on a root: that hook shards the root's parameters again,
    # and the head reads some of them (the embeddings). The head's own group gathers itself when it is called.
    model.register_forward_hook(run_mtp, prepend=True)
    # after ``run_mtp``, to go ahead of it when ``model`` is the decoder itself
    decoder.register_forward_hook(record_hidden_states, prepend=True)
    model.register_forward_hook(leave, always_call=True)  # when it returns or raises
    setattr(model, _INSTALLED, True)
    return True
