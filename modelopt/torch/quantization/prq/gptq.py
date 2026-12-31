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

"""GPTQ for PRQ: vector GPTQ that searches each codeword in GPTQ's compensated-Hessian metric."""

import torch

from ..ggml.gptq import gptq_group_update
from ..utils.calib_utils import GPTQHelper, register_gptq_helper
from .backend import fused_amax, scale_anchor
from .codebook import codebook, get_format
from .packing import check_packable, pack_seeds, weight_scale_2
from .pinning import _sign_scale, pin_encoding, pin_weight, pinned_encoding
from .reference import _e4m3_positive_grid, codebook_dmax

__all__ = ["PRQGPTQHelper"]

# Rows of vectors scored against the whole codebook at a time.
_SEARCH_ROWS = 1024


def _nearest(x, scale, cb, cb_norm):
    """Euclidean nearest ``scale * c`` to each row of ``x [N, vs]``: ``(err [N], seed [N])``.

    One matmul per chunk (``s^2 |c|^2 - 2 s x.c``), then the best 4 re-scored exactly.
    """
    errs, seeds = [], []
    for i in range(0, x.shape[0], _SEARCH_ROWS):
        xs, ss = x[i : i + _SEARCH_ROWS], scale[i : i + _SEARCH_ROWS, None]
        score = (ss * ss) * cb_norm - 2 * ss * (xs @ cb.T)
        cand = score.topk(min(4, len(cb)), dim=1, largest=False).indices
        exact = ((xs[:, None] - ss[..., None] * cb[cand]) ** 2).sum(-1)
        err, j = exact.min(dim=1)
        errs.append(err)
        seeds.append(cand.gather(1, j[:, None])[:, 0])
    return torch.cat(errs), torch.cat(seeds)


def validate_layout(name, quantizer, width, block_size):
    """Validate the full-row layout needed to match GPTQ pins."""
    blocks = quantizer.block_sizes
    if not blocks or blocks.get("type") != "dynamic" or -1 not in blocks:
        raise ValueError(f"[{name}] PRQ GPTQ requires dynamic last-axis blocks")
    nb = blocks[-1]
    if nb % get_format(quantizer.num_bits).vector_size or width % nb:
        raise ValueError(
            f"[{name}] PRQ GPTQ needs whole vectors per scale block and whole blocks per row"
        )
    if block_size % nb:
        raise ValueError(
            f"[{name}] GPTQ block_size must be a multiple of the PRQ scale block ({nb})"
        )
    check_packable(quantizer.num_bits, width, nb)


class PRQGPTQHelper(GPTQHelper):
    """GPTQ for ``prq``-backend weight quantizers, one PRQ vector of columns at a time.

    Columns are taken in groups of the format's vector size through
    :func:`~modelopt.torch.quantization.ggml.gptq.gptq_group_update`, which folds each group's error
    into the later columns. Each scale block's signed E4M3 scale is set when GPTQ reaches the block,
    from the block's amax as GPTQ has compensated it, on the grid of the quantizer's
    :func:`~.backend.scale_anchor`, its sign by the lower plain search error. Each vector's codeword
    minimizes ``||(x - s c) inv(U_gg)||^2``, the cost of fixing the group once later columns
    compensate (``U`` is the inverse Hessian's Cholesky factor): the group and the codebook are
    mapped through ``inv(U_gg)`` and searched in plain distance.

    The weight is left at its decoding and the chosen seeds and scales are pinned to the weight
    quantizer (see :mod:`.pinning`), so forwards and export use GPTQ's codes rather than a fresh
    search. A weight no calibration input reached is pinned as its fake quantizer encodes it.
    """

    def update_scratch(self, weight):
        """The codebook search's scores and its mapped codebook."""
        fmt = get_format(self.weight_quantizer.num_bits)
        seeds = 8 * weight.numel() // fmt.vector_size
        codes = weight.numel() // self.weight_quantizer.block_sizes[-1]
        return seeds + codes + 4 * fmt.num_entries * (_SEARCH_ROWS + 2 * fmt.vector_size)

    def free(self):
        """Also release the chosen codes."""
        self._seeds = self._codes = None
        super().free()

    def _update_weights(self, block_size, perc_damp, weight, device):
        """Run the GPTQ update and pin the codes it chose; see the class docstring."""
        quantizer = self.weight_quantizer
        weight = self.module.weight if weight is None else weight
        if self.n_samples == 0:
            pin_weight(weight.data, quantizer)
            return
        # A configured clipping range must remain the export grid even if GPTQ
        # reduces the largest weight. The block cap below enforces that range.
        if quantizer._constant_amax is not None or quantizer._use_constant_amax:
            anchor = fused_amax(quantizer, weight.device)
        else:
            anchor = scale_anchor(quantizer, weight.data)
        self._gmax = float(
            torch.linalg.vector_norm(weight.detach(), float("inf")) if anchor is None else anchor
        )
        super()._update_weights(block_size, perc_damp, weight, device)

        fmt = get_format(quantizer.num_bits)
        packed = {
            "weight": pack_seeds(self._seeds.to(weight.device), fmt),
            "weight_scale": self._codes.to(weight.device),
            "weight_scale_2": torch.tensor(self._scale_2, device=weight.device),
        }
        pin_encoding(quantizer, weight.data, packed, self._gmax)
        if pinned_encoding(quantizer, weight.data) is None:
            raise RuntimeError(
                f"[{self.name}] the GPTQ weight no longer has the scale anchor its codes were "
                "chosen at, so its pin would be ignored."
            )

    def _blockwise_update(self, block_size):
        quantizer = self.weight_quantizer
        fmt = get_format(quantizer.num_bits)
        vs, nb = fmt.vector_size, quantizer.block_sizes[-1]
        assert self.weight is not None and self.h_inv is not None
        rows, k = self.weight.shape
        device = self.weight.device
        cb = codebook(fmt, device)
        cb_norm = (cb * cb).sum(1)
        dmax = codebook_dmax(fmt.name)
        signed_scales = _sign_scale(quantizer)
        eye = torch.eye(vs, device=device)
        self._scale_2 = scale_2 = weight_scale_2(fmt, self._gmax) if self._gmax > 0 else 0.0
        if scale_2 > 0:
            # The largest code whose block decodes within the anchor, so pins keep matching it.
            grid = _e4m3_positive_grid().to(device)
            cap = grid[grid * scale_2 * dmax <= self._gmax].max()
        self._seeds = torch.empty(rows, k // vs, dtype=torch.long, device=device)
        self._codes = torch.zeros(rows, k // nb, dtype=torch.float8_e4m3fn, device=device)
        scales = torch.zeros(rows, device=device)

        def quantize_group(group, cols):
            nonlocal scales
            if cols.start % nb == 0 and scale_2 > 0:
                block = self.weight[:, cols.start : cols.start + nb]
                code = (block.abs().amax(dim=1) / dmax / scale_2).clamp(max=cap)
                code = code.to(torch.float8_e4m3fn).float()
                if signed_scales:
                    vecs = block.reshape(-1, vs)

                    def error(signed):
                        vec_scales = (signed * scale_2).repeat_interleave(nb // vs)
                        return _nearest(vecs, vec_scales, cb, cb_norm)[0].reshape(rows, -1).sum(1)

                    code = torch.where(error(-code) < error(code), -code, code)
                self._codes[:, cols.start // nb] = code.to(torch.float8_e4m3fn)
                scales = self._codes[:, cols.start // nb].float() * scale_2
            u = self.h_inv[cols, cols]
            t = torch.linalg.solve_triangular(u, eye, upper=True)
            cbt = cb @ t
            _, seed = _nearest(group @ t, scales, cbt, (cbt * cbt).sum(1))
            self._seeds[:, cols.start // vs] = seed
            return cb[seed] * scales[:, None]

        gptq_group_update(self.weight, self.h_inv, block_size, vs, quantize_group)


register_gptq_helper("prq", PRQGPTQHelper)
