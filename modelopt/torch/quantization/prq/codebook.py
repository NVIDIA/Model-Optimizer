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

"""Implicit PRQ codebooks, regenerated from their pseudo-random seed generators.

A PRQ codeword is the E2M1 reading of a PRNG output: seed ``s`` is expanded by one or more 32-bit
LCG steps, whose outputs are concatenated low first, and the nibbles, least significant first, are
E2M1 codes (bit 3 is the sign). No codebook is stored.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
import torch

__all__ = [
    "PRQ_FORMATS",
    "PRQFormat",
    "codebook",
    "decode_seeds",
    "get_format",
]

# E2M1 value of each 4-bit code; codes 8..15 are the negatives of 0..7, including -0.0.
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_LUT = torch.tensor([*_E2M1_VALUES, *(-v for v in _E2M1_VALUES)], dtype=torch.float32)

# The (multiplier, increment) of each 32-bit step of a seed expander; each step yields 8 codes.
_GENERATORS = {
    # Numerical Recipes LCG.
    "lcg32": ((1664525, 1013904223),),
    # Two independent steps, the Numerical Recipes and C rand() LCGs, so that 16 codes need no
    # 64-bit multiply.
    "dual32": ((1664525, 1013904223), (1103515245, 12345)),
}


@dataclass(frozen=True)
class PRQFormat:
    """One PRQ vector format: ``seed_bits``-bit seeds that each decode to ``vector_size`` codes."""

    name: str
    vector_size: int
    seed_bits: int
    generator: str

    @property
    def num_entries(self) -> int:
        """Number of codewords, one per seed."""
        return 1 << self.seed_bits

    @property
    def bits_per_element(self) -> float:
        """Payload bits per weight, excluding block scales."""
        return self.seed_bits / self.vector_size


PRQ_FORMATS: dict[str, PRQFormat] = {
    fmt.name: fmt
    for fmt in (
        PRQFormat("prq1", vector_size=16, seed_bits=16, generator="dual32"),
        PRQFormat("prq2", vector_size=8, seed_bits=16, generator="lcg32"),
        PRQFormat("prq3", vector_size=4, seed_bits=12, generator="lcg32"),
    )
}


def get_format(fmt: str | PRQFormat) -> PRQFormat:
    """The registered format named by, or equal to, ``fmt``; codebooks exist only for these."""
    name = fmt.name if isinstance(fmt, PRQFormat) else fmt
    if name not in PRQ_FORMATS or (isinstance(fmt, PRQFormat) and fmt != PRQ_FORMATS[name]):
        raise ValueError(f"Unknown PRQ format {fmt!r}; expected one of {sorted(PRQ_FORMATS)}")
    return PRQ_FORMATS[name]


def _codes(fmt: PRQFormat, seeds: np.ndarray) -> np.ndarray:
    """4-bit codes ``[len(seeds), vector_size]`` of the codewords of ``seeds``."""
    steps = _GENERATORS[fmt.generator]
    if fmt.vector_size > 8 * len(steps):
        raise ValueError(f"{fmt.name}: {len(steps)} LCG steps cannot fill {fmt.vector_size} codes")
    s = seeds.astype(np.uint32)
    # uint32 arithmetic wraps modulo 2**32, the LCG modulus.
    with np.errstate(over="ignore"):
        words = [np.uint32(m) * s + np.uint32(c) for m, c in steps]
    shifts = np.arange(8, dtype=np.uint32) * np.uint32(4)
    codes = np.concatenate([(w[:, None] >> shifts) & np.uint32(0xF) for w in words], axis=1)
    return codes[:, : fmt.vector_size].astype(np.int64)


def decode_seeds(seeds: torch.Tensor, fmt: str | PRQFormat) -> torch.Tensor:
    """Decode integer seeds of any shape to float32 codewords of shape ``[*seeds.shape, d]``."""
    fmt = get_format(fmt)
    flat = seeds.detach().reshape(-1).to("cpu", torch.int64).numpy()
    if flat.size and (flat.min() < 0 or flat.max() >= fmt.num_entries):
        raise ValueError(f"{fmt.name} seeds must lie in [0, {fmt.num_entries})")
    codes = torch.from_numpy(_codes(fmt, flat))
    return _E2M1_LUT[codes].reshape(*seeds.shape, fmt.vector_size).to(seeds.device)


@cache
def _codebook_cpu(name: str) -> torch.Tensor:
    fmt = PRQ_FORMATS[name]
    return _E2M1_LUT[torch.from_numpy(_codes(fmt, np.arange(fmt.num_entries)))].contiguous()


@cache
def _codebook_on(name: str, device: torch.device) -> torch.Tensor:
    return _codebook_cpu(name).to(device)


def codebook(fmt: str | PRQFormat, device: torch.device | str = "cpu") -> torch.Tensor:
    """The ``[num_entries, vector_size]`` float32 codebook, row ``s`` being seed ``s``'s codeword.

    Cached per device; callers must not modify it in place.
    """
    return _codebook_on(get_format(fmt).name, torch.device(device))
