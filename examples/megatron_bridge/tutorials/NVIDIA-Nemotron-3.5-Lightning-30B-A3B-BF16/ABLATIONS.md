# Ablations: Nemotron-3.5-Lightning-30B-A3B-BF16

The studies behind the [tutorial](README.md)'s recipe. The key takeaways come first, then the final run and the evaluation method. The studies follow in the order they ran, each as question, setup, result and decision.

## Key takeaways

- **Result:** pruning the 31.6B/A3.6B teacher to 22.3B/A3.0B (30% fewer total and 17% fewer active parameters) and distilling it on 100B tokens recovers most of the teacher's accuracy ([final model](#final-model-vs-teacher)).
  - Within about 2 points on MMLU-Pro and GPQA Diamond, and level with the teacher on SciCode.
  - About 3 points behind on IFBench and AA-LCR (long context).
  - The largest relative gaps are on tau3-bench Banking (−23%) and AA-Omniscience (−20%).
- **Why it matters:** 1.5–2.0× higher serving throughput with 80 GB of GPU memory, where the smaller model leaves 2.7× more memory for the KV cache and Mamba state. On a full GB300 the gain is up to 1.17× ([throughput](README.md#6-deploy-and-measure-throughput)).
- **Cost:** pruning takes about 20 minutes on one node. Distillation takes about 2,700 GB300 GPU-hours, about 7 hours on 96 nodes.
- **Recipe choices**, each from a controlled short run:
  - The calibration dataset barely matters once 1024 shuffled samples are used, so the default is kept.
  - Full-vocab KL over top-k: top-k is 6% faster but about 1.5 points lower on GPQA.
  - 80B tokens at 8K, then 20B at 32K. The 32K phase adds about 8 points of AA-LCR (long context). A 64K phase added nothing in short runs, nor as 5B extra tokens on the 100B-token models of blends A and B (not repeated for the final blend C).
  - The newer Nemotron post-training datasets beat the older ones on all four ablation benchmarks.
  - The final blend is 30% pretraining-style and 70% post-training data, with two extra agentic sources. Three full 100B-token runs with different blends landed within noise of each other on all seven benchmarks, so the tutorial keeps the simplest one that includes the agentic data.
  - Global batch 768 at lr 1e-4.
- **Lessons for future pruning projects:**
  - Cheap checks before distillation (the pruning script's MMLU score, evals of the undistilled model) pick the wrong calibration data. The KD loss at iteration 0 is the most useful cheap proxy.
  - Long context recovers last. It needs the whole schedule plus the long-sequence phase, so judge it only at the end.
  - MMLU-Pro, IFBench, AA-Omniscience and tau3-bench change little after about 50B tokens; GPQA and SciCode gain about 2 more points. A cheaper schedule of about 60B tokens (50B at 8K, 10B at 32K) looks possible but was not tested end to end.
  - Blend changes that help in a 5B-token probe can fade by 100B: blend B (extra agentic and Fact-Seeking data) beat blend A on tau3-bench by 2.3 points at 5B tokens but by only 0.8 at 100B.
  - Small benchmarks need many repeats. AA-LCR needs 16 to separate final models, and 3–5-point gaps seen with 4 repeats were noise.

## Final run

| Phase | Tokens | Starts from | Parallelism | gbs | lr |
|---|---|---|---|---|---|
| 1 | 80B at 8K | Pruned model | TP1 EP4 mbs2 | 768 | 1e-4→1e-5, 50 warmup steps |
| 2 | 20B at 32K | Phase 1 HF export | CP2 EP4 mbs1 | 192 | 2e-5→1e-5, 10 warmup steps |

Both phases use the final blend (C) and full-vocab KL, on 96 GB300 nodes.

### Learning curve

The 80B and 100B checkpoints use the full datasets and repeat counts of [the README](README.md#5-evaluate): MMLU-Pro (all 12,032 questions) ×1 and GPQA ×16. The other checkpoints use a lighter profile: MMLU-Pro on a fixed random 2,000-question subset ×1, GPQA ×8 and tau3-bench ×8. SciCode ×8, AA-LCR ×16, IFBench ×8 and AA-Omniscience ×10 are the same at every checkpoint.

| Tokens | Phase | MMLU-Pro | GPQA | SciCode | AA-LCR | IFBench | AA-Omniscience | tau3-bench | Val KD loss |
|---|---|---|---|---|---|---|---|---|---|
| 0 (pruned) | – | 45.85 | 21.59 | 4.65 | – | – | – | – | – |
| 5B | 1 (8K) | 75.40 | 65.40 | 27.91 | 29.75 | 64.21 | 11.48 | 7.09 | – |
| 10B | 1 | 76.65 | 67.55 | 28.04 | 33.19 | 63.25 | 13.12 | 7.22 | 0.0617 |
| 20B | 1 | 77.35 | 69.32 | 29.38 | 33.25 | 61.21 | 13.00 | 8.25 | 0.0532 |
| 50B | 1 | 78.80 | 70.20 | 31.99 | 37.56 | 68.04 | 13.78 | 7.86 | 0.0424 |
| **80B** (full) | 1 | 79.33 | 70.74 | 32.86 | 46.62 | 66.75 | 13.78 | 7.35 | 0.0355 |
| 90B | 2 (32K) | 79.15 | 72.03 | 34.07 | 54.31 | 66.88 | 14.10 | 8.38 | 0.0319 (32K) |
| **100B** (full) | 2 | 79.43 | 72.29 | 34.33 | 54.75 | 67.38 | 14.25 | 7.73 | 0.0317 (32K) |
| Teacher (full) | – | 81.64 | 74.27 | 33.77 | 58.19 | 70.42 | 17.88 | 9.99 | – |

- **MMLU-Pro and GPQA** climb quickly over the first 20B tokens and then slowly; most of the recovery is done by 50B.
- **SciCode** climbs steadily and reaches the teacher's level in phase 2.
- **AA-LCR** is the only benchmark that needs the whole schedule.
  - At 8K it sits at 30–33 up to 20B tokens, then climbs to 46.6 by 80B tokens as the lr decays.
  - The 32K phase adds about 8 points, to 54.8 (the teacher is at 58.2). Nearly all of it comes in the first 10B tokens at 32K (54.3 at 90B).
- **IFBench, AA-Omniscience and tau3-bench** are mostly in place early. IFBench is noisy (61–64 up to 20B tokens, 66.8–68.0 from 50B), AA-Omniscience reaches 13.8 by 50B, and tau3-bench stays at 7–8.4 from 5B tokens on, within noise.
- **A cheaper schedule** looks possible: about 50B tokens at 8K plus about 10B at 32K. This was not tested end to end.

### Final model vs teacher

Both on the same eval setup:

| Benchmark | Teacher | Distilled 22.3B/A3.0B | Gap |
|---|---|---|---|
| MMLU-Pro (full, ×2 / ×1) | 81.64 | 79.43 | −2.2 |
| GPQA Diamond ×16 | 74.27 | 72.29 | −2.0 |
| SciCode test ×8 | 33.77 | 34.33 | +0.6 |
| AA-LCR ×16 | 58.19 | 54.75 | −3.4 |
| IFBench ×8 (prompt-loose) | 70.42 | 67.38 | −3.0 |
| AA-Omniscience ×10 (accuracy) | 17.88 | 14.25 | −3.6 |
| tau3-bench Banking ×16 | 9.99 | 7.73 | −2.3 |

The two largest relative drops are on tau3-bench Banking (−23%) and AA-Omniscience (−20%).
- **tau3-bench Banking:** 19 of 97 tasks ever solved, against the teacher's 22. More agentic data helped it only within noise at 100B ([blends A, B and C](#blends-a-b-and-c-at-100b-tokens)). On-policy distillation is the next thing to try.
- **AA-Omniscience** tests knowledge recall, and the student has 30% fewer parameters. No blend change moved it; a less aggressive prune is the lever.

### Blends A, B and C at 100B tokens

**Question:** does more agentic data close the tau3-bench gap?

**Setup:** three full 100B-token runs with the recipe above, only the blend changed. Blend A is the first 100B blend, from the [data blend study](#data-blend). It left tau3-bench Banking as the weakest-recovered skill (−28% vs the teacher), with tool calling only 6% of the blend.

| Blend | Pretraining-style / post-training | Change from A |
|---|---|---|
| A | 36 / 64 | – |
| B | 38 / 62 | Adds Agentic-v4 knowledge_agent (6), Agentic-v2 interactive_agent (5) and Pretraining-Specialized-v1.2 Fact-Seeking (10) on top of A's weights, so every source of A shrinks by 17% |
| C (final) | 30 / 70 | Weights sum to 100. Adds knowledge_agent (5) and interactive_agent (4), no Fact-Seeking. Pretraining-style 36.7 → 30 (General 20 → 15, Code 6.67 → 5), Math-v4 20 → 18, competitive programming 20 → 18, Science so 7 → 6.5, syn_mcq 0.4 → 0.5, instruction-following chat 4 → 5 |

Final models (full datasets, README repeat counts):

| Benchmark | A | B | C (final) | Teacher |
|---|---|---|---|---|
| MMLU-Pro (full) | 79.81 | 79.86 | 79.43 | 81.64 |
| GPQA Diamond ×16 | 72.13 | 71.59 | 72.29 | 74.27 |
| SciCode ×8 | 33.55 | 33.55 | 34.33 | 33.77 |
| AA-LCR ×16 | 53.19 | 53.81 | 54.75 | 58.19 |
| IFBench ×8 | 68.71 | 67.79 | 67.38 | 70.42 |
| AA-Omniscience ×10 | 14.68 | 14.53 | 14.25 | 17.88 |
| tau3-bench Banking ×16 | 7.22 | 7.99 | 7.73 | 9.99 |

Standard errors are about 0.5 (GPQA), 0.6–0.9 (SciCode, IFBench), 0.8–1.3 (AA-LCR), 0.3 (AA-Omniscience) and 0.4–0.6 (tau3-bench). At the end of phase 1 (80B tokens), IFBench is 67.67 / 66.75 / 66.75, AA-Omniscience 14.13 / 14.53 / 13.78 and tau3-bench 6.70 / 8.12 / 7.35 for A / B / C.

**Result:**
- **Every gap between the three blends is within noise** (under about 2 SE) on all seven benchmarks.
- **Blend B helps tau3-bench early, much less at 100B.** In a 5B-token probe from the pruned model, B scored 7.67 on tau3-bench against A's 5.41. The probe changes the whole blend, so it does not isolate the agentic sources. At 100B, B and C are only 0.8 and 0.5 above A (under 1.5 SE), and the number of tasks ever solved does not grow (19–20 of 97; teacher 22).
- **Fact-Seeking barely moved AA-Omniscience:** at most +0.6 (about 2 SE) with blend B in the 5B probe, and nothing in a 5B continuation of A's final model on the new sources alone or at 100B.
- **Diluting instruction-following data costs a little IFBench:** B and C are 0.9–1.3 below A, within noise.

**Decision:** blend C. It is not worse than A or B beyond noise on any benchmark, includes the agentic data, drops Fact-Seeking, and has simple weights with the 30/70 split that worked in earlier Nemotron distillation runs.

## Evaluation method

- **Harness:** NeMo Evaluator (nemo-skills tasks; tau3-bench through NeMo Gym), vLLM, reasoning on, T=1.0, top_p=0.95 (AA-LCR top_p=1.0). The settings and launch commands are in [the README](README.md#5-evaluate), and the teacher's scores against the model card in [its results](README.md#results).
- **Repeats** (from SE vs number of repeats on the teacher): MMLU-Pro 1, GPQA 16 (8 for ablations, 4 for screening), SciCode 8, AA-LCR 16, IFBench 8, AA-Omniscience 10, tau3-bench 16. At ×8, AA-LCR's SE reaches about 1.8, too coarse to separate final models. The teacher's MMLU-Pro uses 2 repeats.
- **Ablation runs** use the MMLU-Pro fixed 2000-question subset ×1, GPQA ×8, SciCode test ×4 and AA-LCR ×8 (×4 for early pre-KD screening). Their standard errors across repeats (binomial for MMLU-Pro ×1) are about 0.95 / 0.6–1.2 / 0.1–2.8 / 0.6–1.7 points; treat gaps under about 1.5 SE as ties.
- **SciCode split:** the default nemo-skills split adds the 15 easier validation problems (80 problems in all) and gives 38.4 (34.9 on the test split of the same run). The card uses the 65-problem test split only.
- **Pruned and short-KD students:** these need `--moe-backend triton` (the default flashinfer MoE kernel crashes on pruned expert shapes) and a 98,304-token output cap. Pruned models without KD loop on about a third of samples. The cap and backend do not move the teacher's scores (MMLU-Pro 2000-question subset 81.95, GPQA ×4 74.50).

## Pruning calibration

**Question:** does the calibration data (dataset, number of samples, sequence length) change the student after distillation, and which cheap signal predicts that?

**Setup:**
- **Architecture:** every arm picked the same architecture: 52 layers, hidden 2304, mamba 64×64, 104 experts, ffn 1856, shared 3072 (22.3B total / 3.0B active).
- **What the calibration changes:** only which channels, heads and experts are kept.
- **How we compared arms:** a 2B-token KD run on 8 nodes at 8K, gbs 256, lr 1e-4→1e-5, full-vocab KL. Each run takes about 1.2 h of wall time (about 40 GPU-h), followed by the four ablation evals.

| Calibration (samples × seq) | Prune-log MMLU 10% | Pre-KD MMLU-Pro | Pre-KD GPQA | Pre-KD capped % (MMLU-Pro / GPQA) | Iter-0 KD loss | Final KD loss | Post-KD MMLU-Pro | Post-KD GPQA ×8 | Post-KD SciCode | Post-KD AA-LCR ×8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Teacher | – | 81.95 | 74.50 | 0.6 / 0.8 | – | – | 81.95 | 74.50 (×4) | 33.77 (×8) | 58.19 (×16) |
| ds2 512×2048 | **0.602** | 43.35 | 18.69 | 28 / 53 | 0.454 | – | – | – | – | – |
| ds2 512×4096 | 0.592 | **46.80** | **25.88** | 19 / 31 | 0.460 | 0.0629 | 76.50 | 65.91 | 27.17 | 26.62 |
| ds2 1024×4096 | 0.594 | 45.90 | 22.85 | 21 / 35 | 0.462 | – | – | – | – | – |
| ds2 2048×4096 | 0.592 | 46.65 | 25.63 | 21 / 37 | 0.456 | – | – | – | – | – |
| ds2 1024×8192 | 0.563 | 42.55 | 23.23 | 24 / 38 | 0.477 | – | – | – | – | – |
| mixdiverse_short 1024×4096 | 0.587 | 42.85 | 18.43 | 26 / 49 | 0.414 | 0.0590 | 76.20 | 64.71 | 26.91 | **33.50** |
| mixdiverse_long 1024×4096 | 0.560 | 41.05 | 19.07 | 26 / 49 | 0.415 | – | – | – | – | – |
| mixpretrain_heavy 1024×4096 | 0.578 | 42.15 | 18.81 | 27 / 53 | 0.408 | – | – | – | – | – |
| mixblend_like 1024×4096 | 0.580 | 42.30 | 18.81 | 27 / 51 | **0.406** | **0.0589** | 75.80 | **67.99** | **28.82** | 32.00 |
| ds2 1024×4096, seeded shuffle (default dataset) | 0.581 | 45.85 | 21.59 (×8) | 24 / 46 | 0.443 | 0.0621 | 76.30 | 67.17 | 26.74 | 30.25 |
| `nemotron-prune-calib-v1` (streamed combo) 1024×4096 | 0.565 | – | – | – | 0.411 | 0.0591 | **76.55** | 65.91 | 28.56 | 31.12 |

Standard errors:
- **Pre-KD:** MMLU-Pro ≈ 1.1. GPQA is ≈ 0.4–2.2 across repeats, which is at or below chance (25%).
- **Post-KD:** MMLU-Pro ≈ 0.95, GPQA ×8 ≈ 0.6–1.0, SciCode ×4 ≈ 0.3–1.8, AA-LCR ×8 ≈ 1.0–1.6.
- With only 4 repeats, `mixblend_like` looked about 3–5 points ahead of the combo on GPQA and AA-LCR. Most of that lead was noise: from ×4 to ×8 its AA-LCR fell from 34.50 to 32.00 and the combo's rose from 29.75 to 31.12. Use at least 8 AA-LCR repeats to compare arms.
- ds2 is `nemotron-post-training-dataset-v2`, the default calibration dataset.
- The mixes add newer SFT data (math, science, code, tool use, instruction following) and long documents.

**Result:**
- After short KD, every diverse mix beats the old 512-sample ds2 arm on AA-LCR (31–34 vs 26.6; that arm is about 2.7 SE behind `mixblend_like`). MMLU-Pro does not separate the arms (all within one SE). `mixblend_like` is best on GPQA and SciCode, but its leads over the other mixes are 1–3 SE (largest: GPQA over `mixdiverse_short`, 3.3 ± 1.2).
- The streamed, shareable combo `nemotron-prune-calib-v1` is within noise of `mixblend_like` on every benchmark and on both KD losses (iteration 0: 0.411 vs 0.406; after 2B tokens: 0.0591 vs 0.0589). Gaps at ×8 are GPQA −2.1 ± 1.4 and AA-LCR −0.9 ± 2.2. It uses equal rows per dataset from Math-v4, Science-v2, OpenCode-v1, Post-Training-v2 and Agentic-v4, and no pretraining data.
- The current default (`nemotron-post-training-dataset-v2`) at 1024×4096 with a seeded shuffle (documents over 16K tokens skipped) is also tied with the mixes. Its gaps to `mixblend_like` are MMLU-Pro +0.5 ± 1.3, GPQA −0.8 ± 1.2, SciCode −2.1 ± 1.3 and AA-LCR −1.8 ± 1.8.
- It is 3.6 points better on AA-LCR than the old 512-sample ds2 arm, which was unshuffled with no doc cap. Once calibration uses 1024 shuffled samples, the choice of dataset makes no significant difference after KD. The old arm's AA-LCR deficit comes from the sample count or the old loader; this study does not separate the two.

**Decision:** keep the default calibration dataset, `nemotron-post-training-dataset-v2` with 1024×4096 samples, loaded with a seeded shuffle and a 16K-token doc cap (`get_dataset_dataloader` defaults). These runs skipped longer documents; the loader now truncates them to 16K tokens instead.

### How well do the cheap signals predict the post-KD result?

**Prune-log MMLU 10% (the score `prune_minitron.py` prints): misleading for picking calibration data.**
- It ranks ds2 512×2048 first and the old-loader 4096-token ds2 arms above every mix, which is the opposite of post-KD AA-LCR.
- It also ranks the streamed combo low (0.565), even though its KD loss matches the best arm.
- It is a 0-shot, single-token-answer score on a heavily damaged model. It rewards keeping short-answer knowledge, not long-context or reasoning ability.
- Use it only for what it is built for: choosing the architecture among candidates within one calibration run.

**Pre-KD real evals (MMLU-Pro, GPQA): misleading, and expensive.**
- Like the prune-log score, they prefer the 4096-token ds2 arms (MMLU-Pro 46–47 vs 41–43 for the mixes).
- GPQA sits at or below chance for every arm, so it carries no signal.
- About 20–50% of generations hit the 98K cap, so these scores mostly measure how often the model loops, not what it knows.
- Each arm costs about 4–6 GPU-h for these two. SciCode and AA-LCR, slower still, ran only on the final pruned model, and AA-LCR gave no score.

**Iteration-0 KD loss (`distill.py --validate_only` on held-out data, about 0.5 GPU-h per arm): the most useful cheap proxy.**
- Every mix (0.406–0.415) is clearly below every ds2 arm (0.443–0.477).
- That split matches the post-KD AA-LCR ranking; GPQA and SciCode do not split by group.
- It cannot rank arms that differ by less than about 0.01, so use it to shortlist, not to pick the winner.

**Final KD loss after a short (2B-token) KD: consistent, but low resolution.**
- It separates ds2 (0.0621–0.0629) from the mixes (0.0589–0.0591), but cannot rank the mixes against each other.
- The mixes differ by about 2–3 points on GPQA, SciCode and AA-LCR.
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
- **Evals:** the ablation profile in [Evaluation method](#evaluation-method).
- **Order of the studies:** KD loss and sequence length ran first, on the old-datasets blend. Data blend and LR × batch size ran next, at 5B tokens on 8K.

## KD loss

**Question:** does top-k logit KL match full-vocabulary KL, and is its speed-up worth it?

**Setup:** 2B tokens at 8K on the old-datasets blend.

| Loss | MMLU-Pro | GPQA ×8 | SciCode | AA-LCR ×8 | Val KD loss (full-KL equivalent) | Time per iteration |
|---|---|---|---|---|---|---|
| Full-vocab KL | 76.30 | **67.17** | 26.74 | 30.25 | 0.0621 | 1.00× |
| Top-k 4096 | 76.65 | 65.66 | 26.39 | 29.00 | 0.0621 | 0.94× |
| Top-k 4096 + top-p 0.95 | 76.25 | 65.15 | 25.89 | 30.12 | not comparable (loss only over the nucleus) | 0.96× |

**Result:**
- Top-k matches full-vocab KL in validation loss to four digits and is about 6% faster.
- Both top-k arms are 1.5–2 points lower on GPQA, about 1.5 SE. No other benchmark moves.

**Decision:** full-vocab KL (the default; leave out `--logit_kl_top_k`). The 6% speed-up does not justify a likely GPQA loss. Top-k remains an option when memory, not speed, is the limit. At 64K, chunked KL (`--logit_kl_chunk_size 4096`) was enough to fit, with no top-k.

## Sequence length

**Question:** is a short 32K phase after 8K better than training at 32K throughout, and does a 64K phase add anything?

**Setup:** equal 3B tokens on the old-datasets blend, full-vocab KL.

| Schedule | MMLU-Pro | GPQA ×8 | SciCode | AA-LCR ×8 | Final 32K val LM / KD loss |
|---|---|---|---|---|---|
| 8K only, 2B (reference) | 76.30 | 67.17 | 26.74 | 30.25 | – |
| 8K 2B → 32K 1B (lr 2e-5→1e-5) | **77.60** | 67.99 | **28.30** | **43.88** | 0.7808 / 0.0552 |
| 32K 3B from the pruned model | 75.95 | 68.62 | 25.52 | 42.38 | 0.7754 / 0.0538 |

**Result:**
- **Adding a 32K phase restores long context.** In these short gbs-256 runs, training only at 8K leaves AA-LCR at 25–30; 1B tokens at 32K raises it to about 43.
- **8K→32K ties or wins against direct 32K.** It is ahead on SciCode (+2.8) and MMLU-Pro (+1.7), tied on GPQA and AA-LCR, and 8K training is about 30% faster per token.
- The direct-32K arm has a slightly lower final validation loss, but that does not show up in the evals.

**64K phase, short runs:** both arms below are 1B extra tokens from the direct-32K model, lr 2e-5→1e-5. The 32K control isolates the effect of the extra tokens.

| Arm | MMLU-Pro | GPQA ×8 | SciCode | AA-LCR ×8 | Time per token |
|---|---|---|---|---|---|
| +1B at 32K (control) | 76.85 | 68.31 | 27.08 | 42.00 | 1.00× |
| +1B at 64K (CP4, chunked KL) | 77.85 | 67.42 | 28.91 | 42.38 | 1.19× |

- Every gap is under about 1.5 SE, and AA-LCR does not improve.
- The 64K run also crashed in its end-of-training validation (NCCL peer-memory errors and host OOM), so it had to be exported separately.
- More 32K tokens did not raise AA-LCR either: 43.9 after 1B and 42.0–42.4 after 3–4B.

**64K phase on the 100B-token models:** 5B extra tokens (lr 2e-5→1e-5, 32 nodes) from the final checkpoints of [blends A and B](#blends-a-b-and-c-at-100b-tokens), with a 32K control from blend A. About 26–29% of training tokens come from documents longer than 32K and 12–14% from documents longer than 64K, mostly math, code and science reasoning traces. So a 64K phase does train on long-range dependencies that 32K training splits.

| Start | Extra 5B tokens | AA-LCR ×16 | IFBench ×8 | tau3-bench ×16 |
|---|---|---|---|---|
| Blend A, 100B | – | 53.19 | 68.71 | 7.22 |
| Blend A, 100B | 32K (control) | 53.25 | 67.58 | 6.77 |
| Blend A, 100B | 64K (CP4) | 52.06 | 68.96 | 7.22 |
| Blend B, 100B | – | 53.81 | 67.79 | 7.99 |
| Blend B, 100B | 64K (CP4) | 53.50 | 67.50 | 7.99 |

- AA-LCR does not move, and neither do MMLU-Pro, GPQA, SciCode and AA-Omniscience (all gaps under about 1.5 SE).
- In these 32-node runs, 64K took about 1.3× the time per token of 32K (1.19× in the 8-node short runs above). With `distill.py`'s default dataloader workers it also ran out of host memory (each worker process grew to 80–97 GB), so the blend B run was resumed with no worker processes.

**Decision:** 8K first, then a 32K phase; no 64K phase.

## Data blend

**Question:** do the newer Nemotron post-training datasets beat the older ones, and how should the weights scale to a 100B-token run?

**Setup:** 5B tokens at 8K, gbs 256, lr 1e-4→1e-5, full-vocab KL. The category weights are the same in both blends:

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
| Old datasets (Math-v2/v3, Post-Training-v1 STEM, Agentic-v1) | 76.30 | 65.53 | 26.30 | 25.12 |
| New datasets (Math-v4, Science-v2, IF-Chat-v4, Agentic-v4) | **77.00** | **67.05** | **27.52** | **27.12** |

**Result:**
- The new datasets win all four benchmarks. Each gap is about 1 SE, but they all point the same way.
- The old-datasets blend at 5B is no better than at 2B (MMLU-Pro 76.30 both, GPQA 65.53 vs 67.17, AA-LCR 25.12 vs 30.25). More tokens at 8K alone do not help the short-run evals.

**Scaling to 100B:** the 5B-study weights would repeat some sources many times. Several newer sources have fewer unique tokens than the weights ask for: Math-v4 6.7B, Science-v2 so 3.8B, syn_mcq 0.13B, Agentic-v4 3.1B. The 100B blend therefore:
- sets each weight to the billions of tokens the source gets in a 100B run;
- caps each source at about 3 epochs;
- has about 71B unique tokens in all.

| Category | 100B weight | 5B-study weight |
|---|---|---|
| Math | 30 | 32 |
| Code | 26.7 | 25 |
| General | 20 | 20 |
| Science | 11.4 | 13 |
| Instruction following | 7 | 5 |
| Tool calling | 6 | 5 |

**Decision:** the new datasets, with weights sized this way. This is blend A; the final blend C adds agentic data to it ([blends A, B and C](#blends-a-b-and-c-at-100b-tokens)).

## Learning rate and batch size

**Question:** which global batch size and peak learning rate to use at the scale of the final run?

**Setup:** the new-datasets blend, 5B tokens at 8K, full-vocab KL, min lr = peak / 10. A 96-node final run needs gbs to be a multiple of 768 (3072 also fits 64 nodes), so the grid is gbs {768, 3072} × peak lr {1e-4, 2e-4}, with gbs 256 as the reference.

| gbs | Peak lr | Steps | Val KD loss | MMLU-Pro | GPQA ×8 | SciCode | AA-LCR ×8 |
|---|---|---|---|---|---|---|---|
| 256 | 1e-4 | 2384 | **0.0556** | 77.00 | 67.05 | 27.52 | 27.12 |
| 768 | 1e-4 | 795 | 0.0594 | **78.15** | 68.62 | 28.30 | **40.88** |
| 768 | 2e-4 | 795 | 0.0590 | 77.00 | 67.93 | **29.08** | 26.62 |
| 3072 | 1e-4 | 199 | 0.0712 | 77.55 | 67.61 | 27.95 | 40.00 |
| 3072 | 2e-4 | 199 | 0.0666 | 77.20 | **69.00** | 27.34 | 39.50 |

**Result:**
- **MMLU-Pro, GPQA and SciCode do not separate the arms.** Every gap is within about 1.5 SE.
- **AA-LCR after 8K-only training splits in two.**
  - Arms with less total update keep about 40: gbs 768 at lr 1e-4, and gbs 3072.
  - Arms with more updates or larger steps drop to about 27: gbs 256, and gbs 768 at lr 2e-4.
  - In these 5B-token runs, more 8K-only updating wore away the teacher's long-context skill. The final run shows this is temporary: AA-LCR comes back with longer 8K training as the lr decays (see the [learning curve](#learning-curve)). Judge AA-LCR at the end of training, not mid-run.
- **Validation KD loss did not predict the evals here.** gbs 256 has the lowest loss but ties or trails on every benchmark.

**Decision:** gbs 768 at lr 1e-4. It is best or tied on all four. Doubling the lr at gbs 768 costs AA-LCR, and gbs 3072 is no better while leaving a much higher loss.
