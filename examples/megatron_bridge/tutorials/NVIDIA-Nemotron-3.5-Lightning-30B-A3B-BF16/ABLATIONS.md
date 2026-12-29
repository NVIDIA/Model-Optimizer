# Ablations: Nemotron-3.5-Lightning-30B-A3B-BF16

Eval set for ablations: MMLU-Pro, GPQA Diamond, AA-LCR, SciCode.

## Teacher baseline and eval recipe

NeMo Evaluator (nemo-skills tasks), vLLM, reasoning on, T=1.0, top_p=0.95.

| Benchmark | Ours (mean ± SE) | Model card |
|---|---|---|
| MMLU-Pro (full, ×2) | 81.64 ± 0.07 | 81.94 |
| GPQA Diamond (×16) | 74.27 ± 0.52 | 75.44 |
| AA-LCR (×4) | 56.75 ± 1.93 | 52.00 |
| SciCode, test split (×4) | 34.81 ± 1.07 | 32.60 |

- **Repeats** (from SE vs number of repeats on the teacher): MMLU-Pro 1, GPQA 8 (4 for screening), SciCode 8 (min 4), AA-LCR 4.
- **SciCode split:** the default nemo-skills split adds the 15 easier validation problems (80 problems in all) and gives 38.4. The card uses the 65-problem test split only.
- **Pruned and short-KD students:** these need `--moe-backend triton` (the default flashinfer MoE kernel crashes on pruned expert shapes) and a 98,304-token output cap. Pruned models without KD loop on about a third of samples. The cap and backend do not move the teacher's scores (MMLU-Pro 2000-question subset 81.95, GPQA ×4 74.50).
- **Ablation runs** use the MMLU-Pro fixed 2000-question subset ×1, GPQA ×8, SciCode test ×4 and AA-LCR ×8 (×4 for early pre-KD screening).

## Pruning calibration (dataset, samples, seq length)

- **Architecture:** every arm picked the same architecture: 52 layers, hidden 2304, mamba 64×64, 104 experts, ffn 1856, shared 3072 (22.3B total / 3.0B active).
- **What the calibration changes:** only which channels, heads and experts are kept.
- **How we compared arms:** a 2B-token KD run on 8 nodes at 8K, gbs 256, lr 1e-4→1e-5, full-vocab KL. Each run takes about 1.2 h of wall time (about 40 GPU-h), followed by the four evals.

| Calibration (samples × seq) | Prune-log MMLU 10% | Pre-KD MMLU-Pro | Pre-KD GPQA | Pre-KD capped % (MMLU-Pro / GPQA) | Iter-0 KD loss | Final KD loss | Post-KD MMLU-Pro | Post-KD GPQA ×8 | Post-KD SciCode | Post-KD AA-LCR ×8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Teacher | – | 81.95 | 74.50 | 0.6 / 0.8 | – | – | 81.95 | 74.50 (×4) | 34.81 | 56.75 (×4) |
| ds2 512×2048 | **0.602** | 43.35 | 18.69 | 28 / 53 | 0.454 | – | – | – | – | – |
| ds2 512×4096 | 0.592 | **46.80** | **25.88** | 19 / 31 | 0.460 | 0.0629 | 76.50 | 65.91 | 27.17 | 26.62 |
| ds2 1024×4096 | 0.594 | 45.90 | 22.85 | 21 / 35 | 0.462 | – | – | – | – | – |
| ds2 2048×4096 | 0.592 | 46.65 | 25.63 | 21 / 37 | 0.456 | – | – | – | – | – |
| ds2 1024×8192 | 0.563 | 42.55 | 23.23 | 24 / 38 | 0.477 | – | – | – | – | – |
| mixdiverse_short 1024×4096 | 0.587 | 42.85 | 18.43 | 26 / 49 | 0.414 | 0.0590 | 76.20 | 64.71 | 26.91 | **33.50** |
| mixdiverse_long 1024×4096 | 0.560 | 41.05 | 19.07 | 26 / 49 | 0.415 | – | – | – | – | – |
| mixpretrain_heavy 1024×4096 | 0.578 | 42.15 | 18.81 | 27 / 53 | 0.408 | – | – | – | – | – |
| mixblend_like 1024×4096 | 0.580 | 42.30 | 18.81 | 27 / 51 | **0.406** | **0.0589** | 75.80 | **67.99** | **28.82** | 32.00 |
| ds2 1024×4096, current loader (today's default) | 0.581 | – | – | – | 0.443 | 0.0621 | 76.30 | 67.17 | 26.74 | 30.25 |
| `nemotron-prune-calib-v1` (streamed combo) 1024×4096 | 0.565 | – | – | – | 0.411 | 0.0591 | **76.55** | 65.91 | 28.56 | 31.12 |

Standard errors:
- **Pre-KD:** MMLU-Pro ≈ 1.1. GPQA is ≈ 0.4–2.2 across repeats, which is at or below chance (25%).
- **Post-KD:** MMLU-Pro ≈ 0.95, GPQA ×8 ≈ 0.6–1.0, SciCode ×4 ≈ 0.3–1.8, AA-LCR ×8 ≈ 1.2–1.6.
- With only 4 repeats, `mixblend_like` looked about 3–5 points ahead of the combo on GPQA and AA-LCR. Most of that lead was noise: from ×4 to ×8 its AA-LCR fell from 34.50 to 32.00 and the combo's rose from 29.75 to 31.12. Use at least 8 AA-LCR repeats to compare arms.
- ds2 is `nemotron-post-training-dataset-v2`, the default calibration dataset.
- The mixes add newer SFT data (math, science, code, tool use, instruction following) and long documents.

**Result.** After short KD, every diverse mix beats ds2 on AA-LCR (31–34 vs 26.6, ds2 about 2.7 SE behind `mixblend_like`). MMLU-Pro does not separate the arms (all within one SE). `mixblend_like` is best on GPQA and SciCode, but its leads over the other mixes are 1–2 SE at most.

The streamed, shareable combo `nemotron-prune-calib-v1` is within noise of `mixblend_like` on every benchmark and on both KD losses (iteration 0: 0.411 vs 0.406; after 2B tokens: 0.0591 vs 0.0589). Gaps at ×8 are GPQA −2.1 ± 1.4 and AA-LCR −0.9 ± 2.2. It uses equal rows per dataset from Math-v4, Science-v2, OpenCode-v1, Post-Training-v2 and Agentic-v4, and no pretraining data.

The current default (`nemotron-post-training-dataset-v2`) at 1024×4096 with the current loader (seeded shuffle, 16K doc cap) is also tied with the mixes. Its gaps to `mixblend_like` are:

| Benchmark | Gap (± SE) |
|---|---|
| MMLU-Pro | +0.5 ± 1.3 |
| GPQA | −0.8 ± 1.2 |
| SciCode | −2.1 ± 1.3 |
| AA-LCR | −1.8 ± 1.8 |

It is 3.6 points better on AA-LCR than the old 512-sample ds2 arm, which was unshuffled with no doc cap. Once calibration uses 1024 shuffled samples, the choice of dataset makes no significant difference after KD. The old arm's AA-LCR deficit comes from the sample count or the old loader; this study does not separate the two.

**Choice:** the tutorial keeps the default calibration dataset, `nemotron-post-training-dataset-v2` with 1024×4096 samples, loaded with a seeded shuffle and a 16K-token doc cap (`get_dataset_dataloader` defaults). These runs skipped longer documents; the loader now truncates them to 16K tokens instead.

### How well do the cheap signals predict the post-KD result?

**Prune-log MMLU 10% (the score `prune_minitron.py` prints): misleading for picking calibration data.**
- It ranks ds2 512×2048 first and the old-loader 4096-token ds2 arms above every mix, which is the opposite of post-KD AA-LCR.
- It also ranks the streamed combo low (0.565), even though its KD loss matches the best arm.
- It is a 0-shot, single-token-answer score on a heavily damaged model. It rewards keeping short-answer knowledge, not long-context or reasoning ability.
- Use it only for what it is built for: choosing the architecture among candidates within one calibration run.

**Pre-KD real evals (MMLU-Pro, GPQA): misleading, and expensive.**
- Like the prune-log score, they prefer ds2 (MMLU-Pro 46–47 vs 41–43).
- GPQA sits at or below chance for every arm, so it carries no signal.
- About 20–50% of generations hit the 98K cap, so these scores mostly measure how often the model loops, not what it knows.
- Each arm costs about 4–6 GPU-h, and SciCode and AA-LCR are too slow to run without KD.

**Iteration-0 KD loss (`distill.py --validate_only` on held-out data, about 0.5 GPU-h per arm): the most useful cheap proxy.**
- Every mix (0.406–0.415) is clearly below every ds2 arm (0.454–0.477).
- That split matches the post-KD AA-LCR, GPQA and SciCode ranking.
- Within each group, its order matches the final KD loss.
- It cannot rank arms that differ by less than about 0.01, so use it to shortlist, not to pick the winner.

**Final KD loss after a short (2B-token) KD: consistent, but low resolution.**
- It separates ds2 (0.0629) from the mixes (0.0589–0.0591), but cannot rank the mixes against each other.
- The mixes differ only on GPQA and SciCode, by 2–4 points.
- A short KD followed by evals stays the decision step. It costs about 40 GPU-h of KD plus about 8.5 GPU-h of evals per arm.

**Recommendation for new models:**
1. Shortlist calibration sets by iteration-0 KD loss.
2. Short-KD the top 2–3 arms.
3. Decide on AA-LCR and GPQA.

Do not select on the prune-log MMLU score or on pre-KD evals.

## Distillation studies: common setup

- **Student:** the pruned model from the chosen calibration (default dataset, 1024×4096). Teacher: the BF16 model.
- **Hardware:** 8 GB300 nodes (32 GPUs) per arm, `distill.py` called directly.
- **Parallelism:** 8K uses TP1 EP4 mbs2 (about 16.2K tok/s/GPU). 32K uses CP2 EP4 mbs1 (about 12.5K tok/s/GPU).
- **Defaults** unless the arm changes them: full-vocab KL, gbs 256 at 8K, lr 1e-4→1e-5 with cosine decay.
- **Evals:** MMLU-Pro 2000-question subset ×1, GPQA ×8, SciCode test ×4, AA-LCR ×8.
  - Standard errors are about 0.95 / 0.6–1.2 / 0.1–2.8 / 1.5–1.8 points.
  - Treat gaps under about 1.5 SE as ties.
- **Order of the studies:** KD loss and sequence length ran first, on the old blend. Data blend and LR × batch size ran next, at 5B tokens on 8K.

## KD loss (full-vocab vs top-k / top-p)

Setup: 2B tokens at 8K on the old blend.

| Loss | MMLU-Pro | GPQA ×8 | SciCode | AA-LCR ×8 | Val KD loss (full-KL equivalent) | Time per iteration |
|---|---|---|---|---|---|---|
| Full-vocab KL | 76.30 | **67.17** | 26.74 | 30.25 | 0.0621 | 1.00× |
| Top-k 4096 | 76.65 | 65.66 | 26.39 | 29.00 | 0.0621 | 0.94× |
| Top-k 4096 + top-p 0.95 | 76.25 | 65.15 | 25.89 | 30.12 | not comparable (loss only over the nucleus) | 0.96× |

- Top-k matches full-vocab KL in validation loss to four digits and is about 6% faster.
- Both top-k arms are 1.5–2 points lower on GPQA, about 1.5 SE. No other benchmark moves.
- **Choice:** full-vocab KL (the default; leave out `--logit_kl_top_k`). The 6% speed-up does not justify a likely GPQA loss.
- Top-k remains an option when memory, not speed, is the limit. At 64K, chunked KL (`--logit_kl_chunk_size 4096`) was enough to fit, with no top-k.

## Sequence length (direct 32K vs 8K→32K, 64K phase)

Setup: equal 3B tokens on the old blend, full-vocab KL.

| Schedule | MMLU-Pro | GPQA ×8 | SciCode | AA-LCR ×8 | Final 32K val LM / KD loss |
|---|---|---|---|---|---|
| 8K only, 2B (reference) | 76.30 | 67.17 | 26.74 | 30.25 | – |
| 8K 2B → 32K 1B (lr 2e-5→1e-5) | **77.60** | 67.99 | **28.30** | **43.88** | 0.7808 / 0.0552 |
| 32K 3B from the pruned model | 75.95 | 68.62 | 25.52 | 42.38 | 0.7754 / 0.0538 |

- **Adding a 32K phase restores long context.** Training only at 8K leaves AA-LCR at 25–30; 1B tokens at 32K raises it to about 43.
- **8K→32K ties or wins against direct 32K.** It is ahead on SciCode (+2.8) and MMLU-Pro (+1.7), tied on GPQA and AA-LCR, and 8K training is about 30% faster per token.
- The direct-32K arm has a slightly lower final validation loss, but that does not show up in the evals.
- **Choice:** 8K first, then a 32K phase.

**64K phase:** both arms below are 1B extra tokens from the direct-32K model, lr 2e-5→1e-5. The 32K control isolates the effect of the extra tokens.

| Arm | MMLU-Pro | GPQA ×8 | SciCode | AA-LCR ×8 | Time per token |
|---|---|---|---|---|---|
| +1B at 32K (control) | 76.85 | 68.31 | 27.08 | 42.00 | 1.00× |
| +1B at 64K (CP4, chunked KL) | 77.85 | 67.42 | 28.91 | 42.38 | 1.19× |

- Every gap is under about 1.5 SE, and AA-LCR does not improve.
- The 64K run also crashed in its end-of-training validation (NCCL peer-memory errors and host OOM), so it had to be exported separately.
- More 32K tokens did not raise AA-LCR either: 43.9 after 1B and 42.0–42.4 after 3–4B.
- **Choice:** no 64K phase.

## Data blend

Setup: 5B tokens at 8K, gbs 256, lr 1e-4→1e-5, full-vocab KL. The category weights are the same in both blends:

| Category | Weight |
|---|---|
| Pretraining-style SFT | 30 |
| Math | 27 |
| Competitive programming | 20 |
| Science | 13 |
| Instruction following and chat | 5 |
| Tool calling | 5 |

| Blend | MMLU-Pro | GPQA ×8 | SciCode | AA-LCR ×8 |
|---|---|---|---|---|
| Old (Math-v2/v3, Post-Training-v1 STEM, Agentic-v1) | 76.30 | 65.53 | 26.30 | 25.12 |
| v2 (Math-v4, Science-v2, IF-Chat-v4, Agentic-v4) | **77.00** | **67.05** | **27.52** | **27.12** |

- v2 wins all four benchmarks. Each gap is about 1 SE, but they all point the same way.
- **Choice:** blend v2.
- The old blend at 5B is no better than at 2B (MMLU-Pro 76.30 both, GPQA 65.53 vs 67.17, AA-LCR 25.12 vs 30.25). More tokens at 8K alone do not help the short-run evals.

**Scaling the blend to 100B:** the 5B-study weights would repeat some sources many times. Several newer sources have fewer unique tokens than the weights ask for: Math-v4 6.7B, Science-v2 so 3.8B, syn_mcq 0.13B, Agentic-v4 3.1B. The final blend therefore:
- sets each weight to the billions of tokens the source gets in a 100B run;
- caps each source at about 3 epochs;
- has about 70B unique tokens in all.

| Category | Final weight | 5B-study weight |
|---|---|---|
| Math | 30 | 32 |
| Code | 26.7 | 25 |
| General | 20 | 20 |
| Science | 11.4 | 13 |
| Instruction following | 7 | 5 |
| Tool calling | 6 | 5 |

## Learning rate and batch size

Setup: blend v2, 5B tokens at 8K, full-vocab KL, min lr = peak / 10. The 64–96-node final run needs gbs ≥ 768, so the grid is gbs {768, 3072} × peak lr {1e-4, 2e-4}, with gbs 256 as the reference.

| gbs | Peak lr | Steps | Val KD loss | MMLU-Pro | GPQA ×8 | SciCode | AA-LCR ×8 |
|---|---|---|---|---|---|---|---|
| 256 | 1e-4 | 2384 | **0.0556** | 77.00 | 67.05 | 27.52 | 27.12 |
| 768 | 1e-4 | 795 | 0.0594 | **78.15** | 68.62 | 28.30 | **40.88** |
| 768 | 2e-4 | 795 | 0.0590 | 77.00 | 67.93 | **29.08** | 26.62 |
| 3072 | 1e-4 | 199 | 0.0712 | 77.55 | 67.61 | 27.95 | 40.00 |
| 3072 | 2e-4 | 199 | 0.0666 | 77.20 | **69.00** | 27.34 | 39.50 |

- **MMLU-Pro, GPQA and SciCode do not separate the arms.** Every gap is within about 1.5 SE.
- **AA-LCR after 8K-only training splits in two.**
  - Arms with less total update keep about 40: gbs 768 at lr 1e-4, and gbs 3072.
  - Arms with more updates or larger steps drop to about 27: gbs 256, and gbs 768 at lr 2e-4.
  - In these 5B-token runs, more 8K-only updating wore away the teacher's long-context skill. The final run shows this is temporary: AA-LCR comes back with longer 8K training as the lr decays (see the learning curve below). Judge AA-LCR at the end of training, not mid-run.
- **Validation KD loss did not predict the evals here.** gbs 256 has the lowest loss but ties or trails on every benchmark.
- **Choice:** gbs 768 at lr 1e-4. It is best or tied on all four. Doubling the lr at gbs 768 costs AA-LCR, and gbs 3072 is no better while leaving a much higher loss.

## Final recipe

| Phase | Tokens | Starts from | Parallelism | gbs | lr |
|---|---|---|---|---|---|
| 1 | 80B at 8K | Pruned model | TP1 EP4 mbs2 | 768 | 1e-4→1e-5, 50 warmup steps |
| 2 | 20B at 32K | Phase 1 HF export | CP2 EP4 mbs1 | 192 | 2e-5→1e-5, 10 warmup steps |

- Both phases use blend v2 at final weights and full-vocab KL, on 96 GB300 nodes.

**Learning curve.** Every checkpoint is evaluated with the ablation setup (MMLU-Pro 2000-question subset, GPQA ×8, SciCode ×4, AA-LCR ×8).

| Tokens | Phase | MMLU-Pro | GPQA ×8 | SciCode | AA-LCR ×8 | Val KD loss |
|---|---|---|---|---|---|---|
| 0 (pruned) | – | 45.85 | 21.59 | – | – | – |
| 10B | 1 (8K) | 77.25 | 67.68 | 26.74 | 27.50 | 0.0601 |
| 20B | 1 | 78.80 | 69.95 | 30.04 | 27.62 | |
| 30B | 1 | 77.80 | 71.59 | 30.12 | 27.38 | |
| 40B | 1 | 79.05 | 70.90 | 31.60 | 31.62 | |
| 50B | 1 | 77.35 | 71.59 | 31.60 | 33.88 | |
| 60B | 1 | 78.95 | 71.97 | 33.59 | 37.38 | |
| 70B | 1 | 79.30 | 70.96 | 33.16 | 41.50 | 0.0359 |
| 80B | 1 | 78.70 | 71.91 | 31.16 | 43.88 | 0.0346 |
| 90B | 2 (32K) | 79.55 | **73.04** | 32.81 | **54.12** | 0.0312 (32K) |
| 100B | 2 | 79.45 | 71.28 | **33.94** | 54.00 | 0.0304 (32K) |
| Teacher | – | 81.95 | 74.50 | 34.81 | 56.75 (×4) | – |

- **MMLU-Pro** is flat at about 79 from 20B tokens on.
- **GPQA** reaches about 72 by 30B tokens and then stays within noise.
- **SciCode** climbs to about 33–34 by 60B tokens. The 80B dip to 31.2 is within about 1.5 SE.
- **AA-LCR** is the only benchmark that needs the whole schedule.
  - At 8K it is flat at about 27.5 up to 30B tokens.
  - It then climbs to 43.9 by 80B tokens as the lr decays.
  - The 32K phase adds about 10 more points in its first 10B tokens, to 54 (the teacher is at 56.75).
  - The second 10B tokens of phase 2 change nothing.
- **A cheaper schedule** looks possible: about 40–60B tokens at 8K plus about 10B at 32K. This was not tested end to end.

**Final model**, compared with the teacher (both on the same eval setup):

| Benchmark | Teacher | Distilled 22.3B/A3.0B | Gap |
|---|---|---|---|
| MMLU-Pro (full, ×2 / ×1) | 81.64 | 79.81 | −1.8 |
| GPQA Diamond ×16 | 74.27 | 72.13 | −2.1 |
| SciCode test ×4 | 34.81 | 33.94 | −0.9 |
| AA-LCR (×4 / ×8) | 56.75 | 54.00 | −2.8 |
| IFBench ×8 (prompt-loose) | 70.42 | 68.71 | −1.7 |
| AA-Omniscience ×10 (accuracy) | 17.88 | 14.68 | −3.2 |
| τ³-bench Banking ×16 | 9.99 | 7.22 | −2.8 |

The two largest relative drops are on τ³-bench Banking (−28%) and AA-Omniscience (−18%).
- **τ³-bench Banking:** 20 of 97 tasks are ever solved (teacher: 22), with slightly more `too_many_errors` endings (2.1% vs 1.5%). Agentic tool use is only 6% of the blend and is the weakest-recovered skill. A larger agentic share is the first thing to try.
- **AA-Omniscience** tests knowledge recall, and the student has 30% fewer parameters.
