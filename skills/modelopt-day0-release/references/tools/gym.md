# NeMo Gym in the Day 0 release gates

- **Serving failure recovery:** there is no `deployment.command`; carry the working settings back into the serving
  record (`modelopt-deployment`, step 5c) and the model profile, and resume with the tool's recovery guidance.
- **Config parity:** diff the submitted configs before launch, and afterwards the resolved configs
  (`resolved-config.yaml` at each Gym job root, or the `global_config.json` artifact of each MLflow run). Besides
  checkpoint path and served model name, the quantized side may differ only in the serving fields its serving record
  takes from the checkpoint (quantization and KV-cache flags; see
  [running with Gym](../../../modelopt-eval-guidance/references/running-with-gym.md)); the evaluation protocol is
  identical. Do not change the evaluation's timeouts at all; its recovery guidance says what may be raised.
- **Run summary:** the tool's own run summary has the fields `gate_run.py` reads; pass it through. Its `score` is
  `<agent>/mean/reward`, so do not pass it to `gate_compare.py`: give that gate `{task: score}` built from each
  benchmark's headline in [interpreting results](../../../modelopt-eval-guidance/references/interpreting-results.md).
  The signed AA-Omniscience index is outside the gate's 0–100 range; assess it with compare-results only.
- **`UNVERIFIED`:** the run finished but some grading was not recorded (gate class `EVAL_UNVERIFIED`).
- **Re-running:** a run is checked for replay by its run id and output directory.
- **Verbosity** (adapter `scripts/gym_adapter.py`): from MLflow, or from the Gym job directories on disk when MLflow
  is off. Put each side's job directories under one root (any run labels) and point the gate at the two roots:

  ```bash
  python "$SKILL_DIR/scripts/gate_verbosity.py" \
      --baseline <baseline_jobs_root> --candidate <candidate_jobs_root> --threshold 0.05
  ```

  It reads each benchmark's `artifacts/rollouts_aggregate_metrics.json`: `agent_metrics["mean/output_tokens"]` over
  the summed `repeat_level_metrics[].sample_count`. Keep only the matched full runs under the roots (no smokes or
  other reasoning tiers), or name the ones to skip with `--exclude`.
