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

"""Saved execution policy for GDN/KDA state QAT."""

from typing import Literal

from pydantic import Field, model_validator

from modelopt.torch.opt.config import ModeloptBaseConfig, ModeloptField

__all__ = [
    "LinearAttentionConfig",
    "LinearAttentionPolicyEntry",
    "LinearAttentionSolveConfig",
]


class LinearAttentionSolveConfig(ModeloptBaseConfig):
    """Exact inverse or a guarded experimental Neumann polynomial.

    ``max_tail_bound`` bounds truncation in the matrix infinity norm when
    ``||L||_inf < 1``. It does not include floating-point roundoff. Matrices that
    cannot satisfy the sufficient bound use the exact solve or are rejected.
    """

    method: Literal["exact", "guarded_neumann"] = ModeloptField(default="exact")
    degree: Literal[3, 7, 15, 31] | None = ModeloptField(default=None)
    max_tail_bound: float = Field(default=1e-3, gt=0, allow_inf_nan=False)
    unsafe_action: Literal["exact", "error"] = ModeloptField(default="exact")

    @model_validator(mode="after")
    def _validate_method(self):
        if self.method == "exact" and self.degree is not None:
            raise ValueError("Exact solve does not accept a polynomial degree")
        if self.method == "guarded_neumann" and self.degree is None:
            raise ValueError("Guarded Neumann solve requires an explicit degree")
        return self


class LinearAttentionConfig(ModeloptBaseConfig):
    """One execution policy shared by the chunked prefix and recurrent suffix.

    ``serving`` uses native forward arithmetic with a differentiable adjoint;
    ``fla`` is the disabled/default path. ``gdn_prefill`` is an experimental,
    GDN-only Torch implementation that exposes the eight real GEMM operand
    boundaries for QAT. It does not model KDA's pairwise gated interactions.
    ``vllm`` targets vLLM 0.30.0's
    Triton prefill and single-token, non-speculative decode with BF16 operands and
    FP32 recurrent storage. Deployment must explicitly select Triton prefill
    (``gdn_prefill_backend="triton"``) and enable packed recurrent decode
    (``VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=1``). Mixed prefill/decode
    batches and automatic FlashInfer/CuTe dispatch are outside this profile.
    KDA uses the standalone FLA/Triton API, with no model-level serving guarantee.
    ``vllm_kimi_k3`` explicitly selects
    vLLM's Kimi-K3 Triton kernels (also used by Kimi-Linear in vLLM 0.30),
    raw projections and that model package's dependencies.
    These targets are saved in ModelOpt/Megatron policy metadata, not HF export;
    they do not configure or validate a remote server. Kimi serving must set both
    ``kda_prefill_backend`` and ``kda_decode_backend`` to ``triton``;
    the supported gate is unbounded softplus.
    Fresh prefill has no internal state QDQ; incoming continuation state and
    the handoff to a nonempty suffix use the selected checkpoint encoding.
    TensorQuantizer independently enables QDQ and owns its format and grouping.
    ``state_block_v`` controls grouping only for legacy per-tile quantizers.
    """

    backend: Literal["fla", "serving", "gdn_prefill"] = ModeloptField(default="fla")
    precision: Literal["vllm", "vllm_kimi_k3", "gdn_prefill"] = ModeloptField(default="vllm")
    state_block_v: Literal[16, 32, 64, 128] = ModeloptField(default=64)
    solve: LinearAttentionSolveConfig = ModeloptField(default=LinearAttentionSolveConfig())

    @model_validator(mode="after")
    def _validate_profile(self):
        if self.backend == "gdn_prefill" or self.precision == "gdn_prefill":
            if self.backend != "gdn_prefill" or self.precision != "gdn_prefill":
                raise ValueError(
                    "The experimental GDN operand-QDQ path requires backend=precision='gdn_prefill'"
                )
        elif self.solve.method != "exact":
            raise ValueError("Approximate inverse research is restricted to backend='gdn_prefill'")
        return self


class LinearAttentionPolicyEntry(ModeloptBaseConfig):
    """Assign a complete policy to supported modules matching ``module_name``.

    Rules apply in order: the last match wins, without merging fields.
    Unmatched rules are ignored locally, as with quant_cfg, so a shared recipe
    can be applied independently to pipeline stages and virtual-pipeline chunks.
    """

    module_name: str = Field(...)
    cfg: LinearAttentionConfig = ModeloptField(default=LinearAttentionConfig())
