# QAD evidence behind the defaults

These are results from NVFP4 W4A4 QAD on four models with Megatron Bridge `distill.py` (logit KD, BF16 or original
teacher):

- **MiMo-V2.6-Flash:** 309B MoE whose original checkpoint has MXFP4 experts.
- **Qwen3.8-27B:** dense, hybrid GatedDeltaNet (GDN) and attention.
- **Qwen3.5-122B-A10B:** MoE with GDN.
- **Gemma-4-31B-IT:** dense, sliding-window and global attention.

Each result is measured against the run's own PTQ on GPQA-D, SciCode, IFBench and AA-LCR (plus MMMU-Pro and
Terminal-Bench on MiMo and Qwen3.8), with paired reasoning length.

## What QAD recovered

| Model | Outcome |
| --- | --- |
| Qwen3.5-122B | Recovered accuracy and length. Shared experts in NVFP4 came back within noise of BF16, and a verbose base shortened from SciCode 1.52x to 0.98x BF16 |
| Qwen3.8-27B | Recovered SciCode, MMMU-Pro and Terminal-Bench, but AA-LCR reasoning grew from 0.70x to about 1.45x BF16 with either loss mask |
| MiMo-V2.6-Flash | Small gain. The PTQ in the same formats already passed all six benchmarks |
| Gemma-4-31B | No checkpoint beat its own PTQ beyond noise, across 12 runs varying mask, batch, LR, data and freezing |

## Knobs

| Knob | Evidence | Default |
| --- | --- | --- |
| Peak LR | 1e-4 broke MiMo AA-LCR (-5 to -15 pp). 3e-5 broke Gemma AA-LCR (-14 pp, 8x length) and Qwen3.5 IFBench (-6 pp vs PTQ). 3e-6 gave no gain on MiMo or Qwen3.8 | 1e-5 -> 1e-6 cosine |
| Horizon and tokens | MiMo's knee came at 50 updates of 16x16K (13M tokens). On Qwen3.8, 191M and 836M tokens gave the same AA-LCR score and length. Training past the knee never helped | 200 updates, ~50M tokens |
| Batch | Gemma global batch 64 vs 128: no difference | 0.25-1M tokens per update |
| Sequence length | MiMo all-token at 32K: AA-LCR -3.5 pp at 1.7x length vs the original, worse than 16K; equal to 16K under the generated-token mask. Qwen3.8: 8K = 16K | 16K |
| Loss mask | MiMo: the generated-token mask halved AA-LCR drift (+40% -> +16%). Qwen3.5: all-token better (IFBench +4 pp); the generated-token mask ran away on SciCode (2x) and degraded template tokens. Qwen3.8: no difference | Model-dependent knob |
| Freezing | MiMo needed o_proj frozen (AA-LCR length +12.6% trained vs +0.9% frozen). Training only quantized modules: Gemma best AA-LCR but no overall gain; Qwen3.5 SciCode length 1.24x vs 1.03x | Knob |
| Data | Up-weighting code and IF data or using self-distilled answers brought no gain on Gemma; self-distilled data looped AA-LCR to 1.9x. 60% teacher-generated data failed three benchmarks on Qwen3.8. A code blend lifted MiMo Terminal-Bench within noise | Default blend |
| Learned block scales | Diverged on MiMo: power-of-two scales sit equidistant from their FP8 rounding thresholds and flip together | Not recommended |

## Diagnostics

- **NVFP4 code flips after 200 updates at 1e-5:** 1.6-3.8% from BF16 masters, but only about 0.0002% from masters
  that already sit on a quantization grid (MiMo's MXFP4 experts). In the second case QAD trains only the FP8 and BF16
  modules.
- **Logged KD did not rank evals** across 43 Qwen3.8 and 21 MiMo checkpoints.
- **Early warning of a length runaway:** a generated-token KL that rises more than 40% after warmup and has not
  recovered by iteration 50.
- **Length is decoupled from accuracy at benchmark level.** Length failed about 3x as often as accuracy. Per question,
  the answers a checkpoint loses are 2-3x longer.

## Silent failures seen

- Hidden dropout left on in the student.
- A training template with an empty `<think></think>` before every real thinking block.
- All-token KD on packed prompts: 83-95% of the loss sat on prompt and document tokens.
- FLA 0.4.2 was wrong on packed GDN input and non-deterministic unpacked.
- A bridge `DistillationProvider` copied Gemma-4 student config onto the teacher. Teacher-vs-teacher KD read 17.8.
- `adjust_distillation_model_for_mcore` bypassed Gemma's embedding scaling.
- Learnable per-expert scales were not tagged expert-parallel.
- Pipeline-parallel distillation crashed on variable-length packs.
- `distill.py` rotated checkpoints by default.
