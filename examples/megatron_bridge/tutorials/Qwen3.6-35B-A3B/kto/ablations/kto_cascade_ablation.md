# Cascade-KTO significantly reduces IFBench and MMLU-Pro cap hits

We compare the KTO (QAKTO) model from the [main KTO tutorial](../README.md) with Cascade-KTO, both trained from the same QAD baseline. KTO uses correct responses and doomed reasoning loop prefixes from SciCode; Cascade-KTO uses Cascade data. Cascade-KTO significantly reduced observed cap-hit rates from 5.75% to 0.85% on IFBench (−4.90 pp) and from 0.154% to 0.008% on MMLU-Pro (−0.145 pp), both p < 0.001.

## Training setup

The data size and training dose differ, so this comparison does not isolate the effect of the data source.

| Setting | KTO | Cascade-KTO |
| --- | --- | --- |
| Starting checkpoint | QAD baseline | QAD baseline |
| Training data for doomed reasoning loops | SciCode | Cascade |
| Correct responses | 104 | 197 |
| Confirmed-loop prefixes | 104 | 197 |
| Total labels | 208 | 394 |
| Training updates | 13 | 25 |

## Experiments and results

We use the same results analysis as the [main KTO tutorial](../README.md#experiments-and-results). Both checkpoints were evaluated again. All differences are Cascade-KTO − KTO.

### Benchmark accuracy

Cascade-KTO averaged 65.94% accuracy versus 65.80% for KTO, with gains and losses across benchmarks.

| Benchmark | KTO | Cascade-KTO | Difference [95% CI], pp | Cascade-KTO higher, p |
| --- | --- | --- | --- | --- |
| SciCode, 294 subtasks | 43.45% | 42.77% | −0.68 [−2.14, +0.78] | 0.819 |
| AA-Omniscience | 20.98% | 21.22% | +0.23 [−0.71, +1.18] | 0.314 |
| GPQA Diamond | 84.22% | 83.62% | −0.60 [−1.88, +0.68] | 0.821 |
| IFBench | 60.42% | 60.60% | +0.18 [−1.06, +1.42] | 0.388 |
| AA-LCR | 63.50% | 64.75% | +1.25 [−2.12, +4.62] | 0.232 |
| MMMU-Pro | 73.28% | 73.20% | −0.08 [−0.48, +0.32] | 0.653 |
| MMLU-Pro | 84.90% | 84.87% | −0.04 [−0.36, +0.28] | 0.591 |
| tau2-bench Telecom | 95.61% | 96.49% | +0.88 [−0.82, +2.57] | 0.154 |
| Average (unweighted) | 65.80% | 65.94% | +0.14 | — |

### Check for regressions

At p < 0.05 per comparison, all eight benchmarks in the accuracy table pass the 2.0 pp non-inferiority check; five pass at 1.0 pp.

| Benchmark | 2.0 pp | 1.0 pp | 0.5 pp | 0.1 pp |
| --- | --- | --- | --- | --- |
| SciCode, 294 subtasks | 0.039 | 0.334 | 0.596 | 0.782 |
| AA-Omniscience | <0.001 | 0.005 | 0.064 | 0.245 |
| GPQA Diamond | 0.016 | 0.270 | 0.561 | 0.778 |
| IFBench | <0.001 | 0.031 | 0.140 | 0.328 |
| AA-LCR | 0.029 | 0.094 | 0.153 | 0.214 |
| MMMU-Pro | <0.001 | <0.001 | 0.019 | 0.460 |
| MMLU-Pro | <0.001 | <0.001 | 0.002 | 0.351 |
| tau2-bench Telecom | <0.001 | 0.015 | 0.055 | 0.128 |
| tau2-bench Telecom, [custom runner](../README.md#cap-hit-rates) | 0.335 | 0.535 | 0.634 | 0.708 |

### Assess model reliability

#### Cap-hit rates

Cascade-KTO reduced observed cap-hit rates from 5.75% to 0.85% on IFBench (−4.90 pp) and from 0.154% to 0.008% on MMLU-Pro (−0.145 pp); both p < 0.001.

| Benchmark | KTO | Cascade-KTO | Difference [95% CI], pp | Cascade-KTO lower, p |
| --- | --- | --- | --- | --- |
| SciCode, 294 subtasks | 0.04% (1/2,352) | 0.04% (1/2,352) | 0.00 [0.00, 0.00] | 1.000 |
| SciCode, held-out error-prone (11 subtasks) | 0.00% (0/88) | 0.00% (0/88) | No observed events | 1.000 |
| AA-Omniscience | 0.17% (10/6,000) | 0.02% (1/6,000) | −0.15 [−0.27, −0.05] | 0.006 |
| GPQA Diamond | 0.09% (3/3,168) | 0.03% (1/3,168) | −0.06 [−0.22, +0.06] | 0.375 |
| IFBench | 5.75% (276/4,800) | 0.85% (41/4,800) | −4.90 [−6.42, −3.50] | <0.001 |
| AA-LCR | 0.00% (0/800) | 0.12% (1/800) | +0.12 [0.00, +0.38] | 1.000 |
| MMMU-Pro | 0.123% (34/27,680) | 0.004% (1/27,680) | −0.119 [−0.184, −0.065] | <0.001 |
| MMLU-Pro | 0.154% (37/24,064) | 0.008% (2/24,064) | −0.145 [−0.199, −0.096] | <0.001 |
| tau2-bench Telecom, [custom runner](../README.md#cap-hit-rates) | 1.66% (17/1,026) | 0.19% (2/1,026) | −1.46 [−2.34, −0.68] | <0.001 |
| Average (unweighted; excludes 11-subtask subset) | 1.00% | 0.16% | −0.84 | — |

#### Missing final answers

Cascade-KTO reduced missing final answers on six of seven benchmarks, with SciCode unchanged.

| Benchmark | KTO | Cascade-KTO | Difference [95% CI], pp | Cascade-KTO lower, p |
| --- | --- | --- | --- | --- |
| SciCode, 294 subtasks | 0.04% (1/2,352) | 0.04% (1/2,352) | 0.00 [0.00, 0.00] | 1.000 |
| AA-Omniscience | 0.15% (9/6,000) | 0.03% (2/6,000) | −0.12 [−0.23, −0.02] | 0.033 |
| GPQA Diamond | 0.13% (4/3,168) | 0.03% (1/3,168) | −0.09 [−0.28, +0.03] | 0.250 |
| IFBench | 5.79% (278/4,800) | 1.23% (59/4,800) | −4.56 [−6.02, −3.25] | <0.001 |
| AA-LCR | 0.38% (3/800) | 0.25% (2/800) | −0.12 [−0.62, +0.38] | 0.500 |
| MMMU-Pro | 0.12% (34/27,680) | 0.03% (9/27,680) | −0.09 [−0.16, −0.03] | 0.003 |
| MMLU-Pro | 0.150% (36/24,064) | 0.012% (3/24,064) | −0.137 [−0.191, −0.087] | <0.001 |
| Average (unweighted) | 0.97% | 0.23% | −0.73 | — |

#### AA-Omniscience abstention rate

The abstention rate increased from 38.87% to 44.26% (+5.38 pp) with Cascade-KTO.

| Measure | KTO | Cascade-KTO | Difference [95% CI], pp | Cascade-KTO higher, p |
| --- | --- | --- | --- | --- |
| Abstention rate (among non-correct responses) | 38.87% (1,843/4,741) | 44.26% (2,092/4,727) | +5.38 [+3.72, +7.08] | <0.001 |

### Inference efficiency

Values count completion tokens. Single-response benchmarks use tokens per response; Telecom uses agent tokens per conversation.

| Benchmark | KTO mean / median | Cascade-KTO mean / median | Mean difference [95% CI], tokens | Cascade-KTO shorter, p |
| --- | --- | --- | --- | --- |
| SciCode, 294 subtasks | 2,758 / 1,340.5 | 2,862 / 1,265.5 | +104 [−74, +282] | 0.874 |
| AA-Omniscience | 2,410 / 1,901 | 1,934 / 1,692 | −476 [−624, −328] | <0.001 |
| GPQA Diamond | 12,822 / 6,285.5 | 10,659 / 5,270 | −2,163 [−2,778, −1,547] | <0.001 |
| IFBench | 13,181 / 4,464.5 | 7,319 / 4,189 | −5,862 [−7,461, −4,263] | <0.001 |
| AA-LCR | 2,684 / 2,343.5 | 2,511 / 2,076 | −174 [−504, +157] | 0.150 |
| MMMU-Pro | 7,917 / 4,637.5 | 7,347 / 4,280 | −570 [−662, −477] | <0.001 |
| MMLU-Pro | 3,467 / 1,970 | 2,727 / 1,688 | −740 [−813, −667] | <0.001 |
| tau2-bench Telecom | 4,058 / 3,664.5 | 4,252 / 3,827.5 | +194 [+93, +294] | 1.000 |
| Average (unweighted means / medians) | 6,162 / 3,325.9 | 4,951 / 3,036 | −1,211 | — |

## Conclusions

Cascade-KTO significantly reduced observed cap-hit rates compared with the main KTO tutorial's model: from 5.75% to 0.85% on IFBench (−4.90 pp) and from 0.154% to 0.008% on MMLU-Pro (−0.145 pp), both p < 0.001.
Average accuracy was 65.94% for Cascade-KTO and 65.80% for KTO.
