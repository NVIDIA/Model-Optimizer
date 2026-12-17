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

"""Match prefill values to the serving kernel and differentiate through FLA."""

import torch

from .utils import forward_value


def prefix(
    q, k, v, g, beta, state, scale, beta_dtype, normalize=False, gate_inputs=None, precision="vllm"
):
    # vLLM supplies the forward; the optional FLA dependency supplies the recurrence adjoint.
    from ...kernels.quantization.linear_attention.serving.forward import prefill

    with torch.no_grad():
        out, final = prefill(
            q.to(torch.bfloat16),
            k.to(torch.bfloat16),
            v.to(torch.bfloat16),
            g.float(),
            beta.to(beta_dtype),
            state.float(),
            scale,
            normalize,
            gate_inputs,
            precision=precision,
        )
    if not torch.is_grad_enabled() or not any(x.requires_grad for x in (q, k, v, g, beta, state)):
        return out.float(), final
    # FLA differentiates the same recurrence. Its intermediate rounding is a backward
    # surrogate, not a claim that vLLM inference kernels have an exact backward.
    if g.ndim == 3:
        from fla.ops.kda import chunk_kda as chunk
    else:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as chunk
    adjoint, adjoint_state = chunk(
        *[x.to(torch.bfloat16)[None] for x in (q, k, v)],
        g[None],
        beta[None],
        initial_state=state[None],
        output_final_state=True,
        scale=scale,
        use_qk_l2norm_in_kernel=normalize,
    )
    return forward_value(adjoint[0].float(), out), forward_value(adjoint_state[0], final)
