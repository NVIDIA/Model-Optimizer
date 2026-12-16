# Experimental GDN ReplaySSM

## Two-precision GDN profile

The goal is to reduce read precision without feeding the low-precision read
copy back into the recurrence checkpoint. The recurrence and read copy have separate update rules.

ModelOpt implements the GDN replay equations internally in `replayssm.py` and
uses its existing E4M3/E2M1 quantization helpers. The external
[ReplaySSM reference](https://github.com/Johnny-Liou/ReplaySSM/tree/73a9592e9d8a2268620e8883a82f5cec7442ed36/emulation)
was used for numerical comparison; its `emulation` package is not a runtime or
regular-test dependency. Quantized values remain in FP32 tensors, so this is
numerical emulation rather than compressed cache storage.

Select `--recipe general/ptq/gdn_replayssm_fp8_read` or
`--recipe general/ptq/gdn_replayssm_nvfp4_read` in the main QAT/QAD example.
The recipe sets `precision="replayssm_two_precision"`, `replay_window=16`, and:

| Quantizer | Setting | Checkpoint layout |
| --- | --- | --- |
| `gdn_state_quantizer` | Disabled: recurrence stays FP32 | `[H,V,K]` internally |
| `gdn_read_quantizer` (FP8 recipe) | Dynamic E4M3, `block_sizes={-1: 128}`, identity STE | One scale per 128 key channels of each value row |
| `gdn_read_quantizer` (NVFP4 recipe) | Dynamic E2M1, block16 E4M3 scales, identity STE | Groups of 16 key channels; one FP32 global scale per request and head at each refresh |

NVFP4 uses the existing TensorQuantizer configuration and ModelOpt rounding helpers.
A second kernel reduces each head's state amax independently and refreshes the read
copy at initialization and each 16-token flush. Training and the vLLM cache
adapter use the same mode. The FP32 recurrence anchor never uses the quantized read copy.

Disabling the read quantizer retains the same replay schedule with FP32 reads
inside an explicit training phase. The initial profile requires GDN, normalized
Q/K, K=128, and `scale=K**-0.5`. It accepts `output_final_state=False`
(the default); exporting a dense state from an incomplete window is not supported.
KDA and lower-precision recurrence anchors remain follow-ups.

### Backend installation

Install the main example's dependencies for QAT/QAD and public vLLM 0.30 for the
chunked prefix and serving worker. Decode-only calls require PyTorch and Triton;
they need no external ReplaySSM checkout or additional `PYTHONPATH` entry.

Maintain two checkpoints formed from the same refreshed, unrounded state `S`:

```text
anchor = Q_recurrence(S)
read_copy = Q_read(S)
```

Never form `read_copy` from the rounded anchor, or overwrite the anchor with the
read copy. This implementation uses an FP32 anchor and an FP8 or NVFP4 read copy.
Lower-precision anchors require their own upstream grouping and rounding schedule.

The forward schedule is:

```text
S = native_chunked_prefill(prefix)
for each suffix token:
    save raw key/value and gate/beta for this window
    if this is the first decode token:
        output, update = read_and_update(S, token)
        anchor, read_copy = encode_independently(S)
    elif this token closes the replay window:
        S_new, output = solve_window(anchor, raw_window_inputs)
        anchor, read_copy = encode_independently(S_new)
        clear_window()
        continue
    else:
        output, update = read_with_cached_updates(read_copy, update_ring, token)
    save_update(update)
```

The window solve must recompute residual updates from raw inputs and the anchor;
it must not refresh the anchor using updates derived from the read copy. Retain
both raw inputs and cached updates because they serve different purposes. Match
the reference's first-token behavior and flush-output arithmetic explicitly.
Initially use its fixed 16-token window. KDA channel-wise decay is a separate
extension requiring its own reference and validation; upstream GDN evidence does
not qualify KDA.

## Forward, backward and checkpoint ownership

The chunked prefix runs once through the existing native vLLM adapter; FLA
supplies its backward. For the suffix, `_two_precision.py` creates one native
replay cache and calls the shared ModelOpt replay kernel once per token. It saves immutable
anchor/read snapshots at window boundaries. Backward reconstructs one window
at a time, differentiating both the read path and the raw-input triangular solve.
It does not build a second Torch forward graph during the native forward.
Quantization and BF16/FP16 rounding use identity straight-through gradients.

Complete 16-token backward windows automatically use CUDA graphs through
PyTorch's `make_graphed_callables`. It captures the original Torch forward and
backward operators without compiler rewrites, preserving their rounding. Capture warms up on first
use and is shared across layers with matching shapes. Partial windows remain
eager, and packed-sequence boundaries can change between batches. If a surrounding
training CUDA graph is capturing, it records the window operators directly.
This captures the window adjoint, not the complete training iteration; MLP graph
capture is configured separately through Megatron's training settings.

Policy and named quantizers use ModelOpt's existing save/restore lifecycle.
The native backend owns rounding and runtime rings; these per-batch tensors are
not model checkpoint metadata. HF weights alone do not describe replay policy.

## Experimental vLLM serving

Select `general/ptq/gdn_replayssm_nvfp4_read` as `RECIPE_PATH` for NVFP4 reads.
`RECIPE_PATH` is mandatory: the worker never guesses a precision and does not
infer replay policy from HF weights. Use the exact resolved recipe saved with
the training/export artifact.

`examples/vllm_serve/replayssm_worker.py` applies the dynamic recipe immediately
after loading the model, before vLLM plans or allocates cache pages. The ordinary
state-QDQ worker runs its setup later and cannot reserve the additional replay
buffers. This opt-in worker supports GDN with K=128 on vLLM 0.30, one GPU and one
active request. Checkpoint precision is fixed at startup; restart the worker to
change it.

```bash
export PYTHONPATH="$PWD/examples/vllm_serve:${PYTHONPATH:-}"
export RECIPE_PATH=general/ptq/gdn_replayssm_fp8_read
VLLM_GDN_DECODE_KERNEL=triton vllm serve /path/to/hf-checkpoint \
  --worker-cls replayssm_worker.ReplaySSMWorker \
  --dtype bfloat16 --no-async-scheduling \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --max-num-seqs 1 --no-enable-prefix-caching --mamba-cache-mode none \
  --mamba-cache-dtype float32 \
  --additional-config '{"gdn_prefill_backend":"triton"}'
```

The vLLM 0.30 V2 runner supports compiled execution with full decode CUDA
graphs and piecewise prefill graphs. Its scheduler keeps prompt tokens, including
one-token prompt tails, out of the full decode graph. Replay positions and refresh
flags come from GPU counters, so they advance on every graph replay. Warmup records
the ReplaySSM recurrence using dummy slots rather than the ordinary GDN recurrence.
The default attention splitting operations must remain enabled. Use
`--enforce-eager` for debugging or with the older runner; full graphs that include
prefill are not supported. Single-request and synchronous-scheduling restrictions
still apply.

A BF16 checkpoint plus this recipe enables dynamic state PTQ without calibration.
For QAT/QAD, provide the exported HF weights and the exact resolved recipe used
in training; HF weights alone do not carry the replay policy. Automatic
policy-sidecar loading and compatibility with weight-quantized exports are not
qualified here. Omitting `RECIPE_PATH` is an error rather than an implicit FP8
fallback.

The cache specification adds a read checkpoint, raw key/value/gate/beta rings,
a residual-update ring and a per-slot token counter to the existing convolution
and recurrence state. vLLM allocates and releases all of these in its cache pages.
`replayssm_cache.py` calls the internal kernel with request-slot indices;
no recurrent state is kept in a separate Python request cache. Prefill writes the
FP32 anchor and resets the counter. Decode refreshes the read copy only at the
native handoff and flush boundaries, without applying plain per-token state QDQ.

The worker uses the runner's prompt position to identify one-token prompts and
final prompt chunks, which vLLM's GDN metadata otherwise labels as decode.
Request reuse resets the replay window; old ring entries are masked until replaced.
The two checkpoint tensors still contain floating-storage emulation values.
This path consumes extra memory and does not claim packed FP8/NVFP4 storage or a speedup.

Mixed prefill/decode batches, continuation prefill after decode, speculative
decoding, prefix caching, cache transfer and distributed serving remain outside
this initial engine integration. Keep ordinary state-QDQ serving separate.
