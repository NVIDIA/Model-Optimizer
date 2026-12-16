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

"""Opt-in compilation of bounded GDN decode chunks with unchanged native forward values."""

from contextlib import contextmanager
from functools import cache

import torch

from .decode import _compile_recurrent_decode

__all__ = []


@contextmanager
def compiled_gdn_decode():
    """Capture the norm-preserving K128 decode window for this training context."""
    token = _compile_recurrent_decode.set(True)
    try:
        yield
    finally:
        _compile_recurrent_decode.reset(token)


@cache
def compiled_window(device):
    # Triton is an optional dependency outside GPU state-QAD workflows.
    from ...kernels.quantization.linear_attention.decode_window import decode_window

    return torch.compile(
        decode_window,
        fullgraph=True,
        dynamic=True,
        options={"triton.cudagraphs": True, "emulate_precision_casts": True},
    )
