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


"""Native FSDP lifecycles for children whose parameters are read by their parent."""

from functools import wraps
from types import MethodType

from torch import nn
from torch.distributed.fsdp import FSDPModule, register_fsdp_forward_method

from .bypass import TransformersBypassAdapter, _model_spec

__all__ = ["install_functional_fsdp_calls"]

_CALL_METHOD = "_modelopt_functional_fsdp_call"
_BINDINGS = "_modelopt_functional_fsdp_children"


def _call_parent(self, forward, *args, **kwargs):
    return forward(*args, **kwargs)


def _wrap_parent(parent, children):
    signature = tuple((name, id(child)) for name, child in children)
    existing = getattr(parent, _BINDINGS, None)
    if existing is not None:
        if existing != signature:
            raise ValueError("Functional FSDP children changed after their forward was prepared.")
        return
    forward = parent.forward
    for _, child in reversed(children):
        if not hasattr(child, _CALL_METHOD):
            setattr(child, _CALL_METHOD, MethodType(_call_parent, child))
            register_fsdp_forward_method(child, _CALL_METHOD)
        inner = forward

        @wraps(inner)
        def forward(*args, _inner=inner, _child=child, **kwargs):
            failure = None

            def call(*args, **kwargs):
                nonlocal failure
                try:
                    return _inner(*args, **kwargs)
                except BaseException as exc:
                    # Let FSDP run its post-forward lifecycle before propagating the failure.
                    failure = exc
                    return None

            result = getattr(_child, _CALL_METHOD)(call, *args, **kwargs)
            if failure is not None:
                raise failure
            return result

    parent.forward = forward
    setattr(parent, _BINDINGS, signature)


def install_functional_fsdp_calls(model, synchronize=None):
    """Enter functional children already separated by native/caller FSDP placement.

    Install after native FSDP setup. Tensor arguments reach FSDP unchanged, so its
    normal input policy, resharding and backward hooks apply during unit replay too.
    Construct/copy reference models before parallelization: installed closures retain
    module references and do not support deepcopy of the parallelized model.
    ``synchronize`` agrees on every rank's existing bindings before any wrapper changes.
    """
    family = _model_spec(model)
    if not family.functional_children:
        return
    parents, error = {}, None
    try:
        layers = TransformersBypassAdapter()._decoder_layers(model)
        for block in layers.values() if isinstance(layers, nn.ModuleDict) else layers:
            for path in family.functional_children:
                owner, _, name = path.rpartition(".")
                try:
                    parent = block.get_submodule(owner)
                except AttributeError:
                    continue
                child = parent._modules.get(name)
                if isinstance(child, FSDPModule):
                    parents.setdefault(parent, []).append((name, child))
        for parent, children in parents.items():
            existing = getattr(parent, _BINDINGS, None)
            if existing is not None and existing != tuple(
                (name, id(child)) for name, child in children
            ):
                raise ValueError(
                    "Functional FSDP children changed after their forward was prepared."
                )
    except Exception as exc:
        if synchronize is None:
            raise
        error = f"{type(exc).__name__}: {exc}"
    if synchronize is not None:
        synchronize(error)
    for parent, children in parents.items():
        _wrap_parent(parent, children)
