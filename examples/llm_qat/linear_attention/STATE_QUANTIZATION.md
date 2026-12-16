# State quantization alignment between training and serving

GDN/KDA state QAT must reproduce the state consumed by serving. This requires
matching the quantization boundaries, scale groups, native arithmetic, and output
read timing. The implementation combines a native chunked prefix with a recurrent
suffix. Each stage runs one native forward; prefix backward uses upstream FLA
helpers, and decode uses an explicit recurrence backward.

## Why chunk-only quantization does not match decode

For one head, the recurrent state has shape `[K, V]`: key channels by value
channels. Each token updates this state and reads an output. Quantize/dequantize
(QDQ) rounds the state; the training API retains floating-point values.

Let `F_t` be token `t`'s update and `Q` be QDQ. Quantizing once at a chunk boundary
and quantizing every decode state generally give different results:

$$
Q(F_2(F_1(S))) \ne Q(F_2(Q(F_1(S)))).
$$

The second decode update consumes the first update's rounded state. Chunk-only
QDQ omits that intermediate perturbation. For a toy update `S = S + 0.6`, starting
at zero and rounding to the nearest integer:

| Event | QDQ after two tokens | QDQ between tokens |
| --- | --- | --- |
| First working state | 0.6 | 0.6 |
| State consumed by token 2 | 0.6 | 1.0 |
| Second working state | 1.2 | 1.6 |
| Rounded state for the next token | 1 | 2 |

The integer example illustrates when rounding affects the next read.
A straight-through estimator (STE) changes the backward approximation; it cannot
repair this forward mismatch.

Matching the QDQ schedule alone is insufficient. BF16 casts, reduction order,
normalization, and gate evaluation can change values near quantization thresholds.
An algebraically equivalent FP32 recurrence can follow a different rounded
trajectory. Training therefore imports the selected serving forward kernels.

## Match each training phase to serving

All tokens come from the dataset through teacher forcing. A per-sequence boundary
selects native prefill followed by native recurrence:

```text
prompt tokens                         completion tokens
[native chunked prefill] -> encoded handoff -> [native token updates]
       training prefix                           training suffix
```

| Phase | Training behavior | Serving behavior being reproduced |
| --- | --- | --- |
| Fresh prefix | Native chunked prefill without internal state QDQ | One native prompt-prefill call |
| Continuation prefix | Encode its incoming nonzero state | Quantize the state supplied to a continuation-prefill call |
| Handoff | Encode final prefix state when the suffix is nonempty | Quantize incoming state before the first decode token |
| Suffix | Native updates with state QDQ after every token | The selected decode/cache implementation |

The prefix stays chunked because it represents serving prefill. Adding QDQ after
every 64-token training chunk would introduce boundaries absent from a single
native prefill call. A prompt split across multiple serving prefill calls requires
matching each actual incoming-state boundary; one prefix length alone does not
encode the scheduler's call sequence.

`linear_attention_training_phase(model, prefill_lengths)` supplies the boundary.
Keep it active through forward and backward so activation recomputation sees the
same split. The example masks QAT/QAD loss to the suffix; gradients remain
connected through the handoff into the prefix. An all-prefix sequence has no
suffix handoff QDQ and supplies no suffix training signal.

## Why state QDQ before and after an update can align

For ordinary token-state QDQ, training stores rounded state after each update;
a state-only serving adapter can round its floating cache before the next call.
These placements align when they apply the same deterministic QDQ once to the
same working state. The current output is read before checkpoint rounding.

Let `S_P` be the prefix's final state, `C_t` the training carry, `R_t` the serving
cache, and `U_t` the working state. Training computes:

$$
C_0 = Q(S_P),\qquad
U_t = F_t(C_{t-1}),\qquad
o_t = \operatorname{read}_t(U_t),\qquad
C_t = Q(U_t).
$$

Serving computes:

$$
R_0 = S_P,\qquad
U'_t = F_t(Q(R_{t-1})),\qquad
o'_t = \operatorname{read}_t(U'_t),\qquad
R_t = U'_t.
$$

Initially `C_0 = Q(R_0)`. If the token updates consume equal states, identical
native arithmetic gives `U_t = U'_t`, equal outputs, and `C_t = Q(R_t)`. The
invariant therefore holds for the next token. Raw stored caches need not match;
the states consumed by the recurrence must match.

This argument requires matching inputs, initial states, QDQ format/grouping,
runtime settings, and update/readout arithmetic. It does not justify applying
QDQ twice or comparing different kernel specializations.

## NVFP4 state QDQ and backward

After the prompt, each request and head has a separate state matrix. For each
matrix the outer scale is `max(abs(state)) / (448 * 6)`. Each group of 16
values along the value dimension shares a local E4M3 scale. Divide the group
maximum by six times the outer scale to obtain that local scale, then round it
to E4M3. Divide the values by the product of the two scales and round to E2M1.
Zero groups reconstruct as zero. The simulator dequantizes into FP32 storage.

The current token reads its working state before QDQ. The next token sees the
reconstructed state. Scales are computed again on every active state write.
A scheduler prefill continuation adds another boundary. Match these boundaries
when comparing training with serving.

The prefix uses a native vLLM forward with an FLA backward. Decode differentiates
the recurrence using the state read by the forward. The straight-through estimator
passes gradients across state rounding unchanged.

## Validation

Run `tests/gpu/torch/quantization/test_linear_attention_nvfp4.py` for request
and head isolation and straight-through gradients. The vLLM tests check native
outputs and cache writes. The Bridge examples exercise checkpoint restoration
and student updates. End-to-end accuracy and packed storage require separate
measurements.
