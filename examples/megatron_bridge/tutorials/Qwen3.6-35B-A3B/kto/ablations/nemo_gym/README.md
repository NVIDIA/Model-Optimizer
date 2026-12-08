# NeMo Gym evaluation configs

These configs record the NeMo Gym evaluation used for the [Cascade-KTO comparison](../kto_cascade_ablation.md#experiments-and-results). Use the same config for KTO and Cascade-KTO, changing the served checkpoint and output directory.

Use NeMo Gym revision [`a96de6e157a3adbecea4d97502581f16b8447ff4`](https://github.com/NVIDIA-NeMo/Gym/tree/a96de6e157a3adbecea4d97502581f16b8447ff4) (`0.7.0rc0`). The study served each NVFP4 checkpoint with vLLM `0.28.0`, tensor parallelism 4, expert parallelism and a 262,144-token context window. vLLM's [qwen3 parser](https://docs.vllm.ai/en/v0.28.0/features/reasoning_outputs/#quickstart) separated the model's generated reasoning from its final answer for evaluation.

Each benchmark has one YAML file in this folder, with shared policy and rollout settings in [common.yaml](common.yaml).

All policy requests use top-p 0.95, presence penalty zero and thinking enabled. The checkpoint's generation configuration supplies other sampling defaults, including top-k. The serving command used was equivalent to:

```bash
vllm serve "$CHECKPOINT_PATH" \
    --served-model-name "$POLICY_MODEL_NAME" \
    --tensor-parallel-size 4 \
    --enable-expert-parallel \
    --max-model-len 262144 \
    --reasoning-parser qwen3 \
    --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 128}' \
    --max-num-batched-tokens 8192 \
    --enable-chunked-prefill \
    --max-num-seqs 32 \
    --generation-config auto
```

For Telecom, set `--max-num-seqs 16` and add `--enable-auto-tool-choice --tool-call-parser qwen3_coder`.

## Inputs and endpoints

The saved study inputs, checkpoints and raw responses are stored outside this repository, as described in the [main KTO tutorial's reproducibility limits](../../reproducibility/README.md#reproducibility-limits). For the four configs below, set `GYM_DATA_DIR` to the directory containing the saved prepared input files. Their preparation scripts are disabled so a new download cannot silently replace the study cohort.

For SciCode, GPQA Diamond and MMMU-Pro, we converted the saved evaluation inputs from the [main KTO tutorial](../../README.md#evaluation-data) to Gym's format. Telecom uses 114 tasks with nine trials each, as in the main KTO tutorial.

| Prepared input | Why it was prepared |
| --- | --- |
| `scicode.jsonl` | Retain the main KTO tutorial's 80 problems and 338 evaluated subtasks. Gym's default covers 65 problems and 288 subtasks. |
| `gpqa_frozen_v2.jsonl` | Keep the tutorial's 198 questions and answer-choice order, and add the explicit `options` required by Gym's grader. |
| `mmmu_pro_v3.jsonl` | Package the tutorial's 1,730 questions, images and answer keys in Gym's required format, including explicit `options` and image `detail: auto`. |
| `tau2_telecom.jsonl` | Each of the 1,026 rows represents one trial, so the config runs each row once. |

SciCode also needs `SCICODE_TEST_DATA` pointing to `test_data.h5`; see the [upstream staging instructions](https://github.com/NVIDIA-NeMo/Gym/blob/a96de6e157a3adbecea4d97502581f16b8447ff4/benchmarks/scicode/README.md#test-data-required-manual-download). Collect all 338 subtasks, then use the [tutorial split](../../reproducibility/data/subtask_split.yaml) for the 294-subtask and 11-subtask analysis views.

Telecom used tau2-bench revision `ce4013b0afe03c873488878b72851414f92f458b`. Set both `NEMO_GYM_TAU2_BENCH_REF` and `NEMO_GYM_TAU2_BENCH_DATA_REF` to that revision. The config preserves the trial seeds in the prepared rows instead of replacing them with repeat indices.

Set `POLICY_BASE_URL`, `POLICY_MODEL_NAME` and, when required, `POLICY_API_KEY` for the served checkpoint. Set `HF_TOKEN` in the environment for gated benchmark downloads. For AA-Omniscience, IFBench, AA-LCR and MMLU-Pro, run `gym eval prepare` before the first evaluation.

Judge-scored and interactive benchmarks also need these environment variables:

| Benchmark | Endpoint and model variables | Model named in the study |
| --- | --- | --- |
| AA-LCR | `LCR_JUDGE_URL`, `LCR_JUDGE_MODEL_ID` | Qwen-235B |
| AA-Omniscience | `OMNI_JUDGE_URL`, `OMNI_JUDGE_MODEL_ID` | Gemini 3.5 Flash |
| Telecom user simulator | `TAU2_USER_URL`, `TAU2_USER_MODEL_ID` | Qwen-235B |

`INFERENCE_API_KEY` supplies the auxiliary endpoint credential. Set these variables through your environment or credential manager. The saved records identify the model names, but not the exact checkpoint versions used.

The AA-LCR config deliberately preserves the reported rerun's empty judge-parameter override: judge temperature, top-p and seed were not explicitly pinned. The [evaluation discrepancy section](../kto_cascade_ablation.md#differences-between-nel-and-nemo-gym-evaluations) explains how this differs from the main tutorial. The Telecom config covers the native Gym protocol; see the [main KTO tutorial](../../README.md#cap-hit-rates) for the separate custom runner.

## Use a config

Run from the pinned Gym checkout root. Set `KTO_GYM_CONFIG_DIR` to this folder's absolute path and `RESULTS_DIR` to the checkpoint's output directory. Pass `--search-dir` so Gym can find the YAML files. The endpoint and input paths must be visible to the process running Gym.

```bash
# Static configuration validation; does not start services or evaluate a model.
gym env validate --config aa_lcr.yaml --search-dir "$KTO_GYM_CONFIG_DIR" \
    --server-types resources_servers,responses_api_agents,responses_api_models,environment_servers

# Prepare AA-LCR data before the first run.
gym eval prepare --config aa_lcr.yaml --search-dir "$KTO_GYM_CONFIG_DIR"

# Evaluation command for a separately authorized run.
gym eval run --config aa_lcr.yaml --search-dir "$KTO_GYM_CONFIG_DIR" \
    --output "$RESULTS_DIR/aa_lcr.jsonl"
```

Use a separate output directory for each checkpoint. Retain the raw rollouts, native metrics, resolved configs and judge responses for the paired analysis.
