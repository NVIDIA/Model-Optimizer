# Offline cross-layer mask-reuse calibration

This workflow builds a **candidate** policy from dense-reference statistics.
It does not promote a serving policy or establish task accuracy. The capture
provider is a separate runtime package; install and validate that provider
before collecting real-model data. Decode remains dense.

Install the optional MILP solver from the repository root:

```bash
pip install -e '.[mask-reuse]'
```

Run the following commands from `examples/vllm_serve`. First calibrate vanilla
skip-softmax through `calibrate_sparse_attn.py`, as described in the main
README. Its exported fit must include observed sparsity bounds. Mask-reuse
trials must stay within those bounds.

## Bind the checkpoint and capture provider

```bash
python create_checkpoint_manifest.py <CHECKPOINT> --model-id <MODEL-ID> \
  --checkpoint-manifest checkpoint-manifest.json
python create_fa4_source_witness.py <PROVIDER-CHECKOUT> \
  --source-kind mask-reuse-reference --expected-commit <COMMIT> \
  --archive-output provider.tar --manifest-output provider-manifest.json
mkdir provider
tar -xf provider.tar -C provider
```

Keep the printed hashes separately. The reference provider archive contains
`src/attention_backend/`; its package is under `src/attention_backend/src/`.
Checkpoint files and provider source must remain unchanged throughout capture.
An existing checkpoint manifest should be reused, rather than replaced.

## Capture the entire prefill

```bash
python collect_mask_reuse.py <CHECKPOINT> --model-id <MODEL-ID> \
  --checkpoint-manifest checkpoint-manifest.json \
  --checkpoint-manifest-sha256 <CHECKPOINT-MANIFEST-SHA256> \
  --plan <CAPTURE-PLAN> \
  --capture-provider reference --capture-scope whole-prefill \
  --provider-source provider --provider-source-manifest provider-manifest.json \
  --provider-source-manifest-sha256 <PROVIDER-MANIFEST-SHA256> \
  --provider-commit <COMMIT> \
  --prompts-jsonl prompts.jsonl --vanilla-config sparse_attention_config.json \
  --target-sparsities 0.5 0.6 0.7 --tensor-parallel-size 8 \
  --max-model-len <MAXIMUM-PROMPT-LENGTH-PLUS-ONE> --output captures.jsonl
```

Each prompt JSONL record has `split`, `partition`, `inner_fold`, `prompt_id`,
`source`, `source_group_sha256`, `prompt`, `min_kv_tokens`, and `max_kv_tokens`.
Use `calibration` / `development` with a nonnegative fold, or `heldout` /
`outer_test` with a null fold. A source group cannot cross folds or partitions.
Context ranges are inclusive and cannot overlap, including at their endpoints.

The collector tokenizes and validates the plan before loading vLLM. It forces
batch-one eager execution and BF16 KV, preserving checkpoint weight precision.
Engine overrides are restricted to an explicit runtime allowlist. Raw counts
and dropped masses are merged across tensor-parallel ranks; ratios are not
averaged across unequal shards.

Whole-prefill capture is the default. Every chunk is accounted for, including
explicit dense exclusions when a threshold disables sparsity or a chunk is too
short. These exclusions contribute to workload accounting but are not measured
sparse observations. A target met within each calibrated range does not imply
the same saving over an arbitrary request mixture.

Progress is journaled. Resume into a new output directory with
`--resume-from <PREVIOUS-DIRECTORY>`; source, model, prompt, and runtime identities
must match. Completed chunks are retained when a later request fails.

The FA4 provider's final-chunk capture remains diagnostic. Calibrators reject
it unless `--diagnostic-final-chunk` is supplied. That flag does not make the
data representative of the entire prefill. `--validate-dense-output` is a
FA4-only bitwise shadow check; the reference provider needs its own accuracy
validation.

## Discover anchors, then freeze the topology

For discovery, collect with a `*_topology_discovery` plan and an explicit
`--max-reuse-span`. The span bounds the number of consecutive consumers between
anchors; it does not change the objective within that search space.

```bash
python calibrate_mask_reuse_topology.py --checkpoint <CHECKPOINT> \
  --checkpoint-manifest checkpoint-manifest.json \
  --captures discovery.jsonl --capture-manifest discovery.jsonl.manifest.json \
  --vanilla-config sparse_attention_config.json --prompt-plan prompts.jsonl \
  --reuse-dropped-mass-report-threshold 0.02 --target-bmm1-skip-ratio 0.50 \
  --output topology.json
```

Discovery enforces the BMM1 target in **every context range**, rather than only
over pooled prompts. It rejects duplicate full prompt sources and inconsistent
layer sets or spans. It uses the same risk objective and two-pass selection rule
as refitting. A pooled maximum-saving diagnostic is not a per-range guarantee.
Both calibrators verify each whole-prefill observation against its parent plan.
Different-length prompts may share prefixes within one source group; all planned
observations retain their original multiplicities. Each planned range needs
observations in both splits. If a range contains only native-dense short queries,
include longer prompts in that range before calibration.

Freeze the exported `anchors` and `nearest` assignments. Pass the discovery
capture file and its manifest to the refit command below, with the complete
discovery artifact as `--topology`. Refit streams only the chosen anchor and
consumer matrices from those captures; no second GPU capture is required.
The candidate records both source and topology hashes. Checkpoint identity,
head count, layer coverage, captured span, and target status are checked before
refitting. Discovery never selects using held-out data.

## Refit a fixed topology

```bash
python calibrate_mask_reuse.py --checkpoint <CHECKPOINT> \
  --checkpoint-manifest checkpoint-manifest.json \
  --compact-captures discovery.jsonl --capture-manifest discovery.jsonl.manifest.json \
  --vanilla-config sparse_attention_config.json --topology topology.json \
  --anchor-dropped-mass-report-threshold 0.02 \
  --reuse-dropped-mass-report-threshold 0.02 --target-bmm1-skip-ratio 0.50 \
  --output-policy candidate.json --output-report report.json
```

The topology must cover exactly the checkpoint's full-attention layers and
query heads. Context ranges need finite maximum lengths. Optional
`--topology-sha256` pins the topology bytes. Capture, checkpoint, fit, and
topology identities are mandatory. The four additional provenance JSON flags
are optional; supplying them records their hashes without certifying their
contents or benchmark quality.

The refit searches each context range independently. Every exported candidate must
meet the requested model-wide BMM1 skip ratio in each range. For each target
sparsity it first minimizes the largest calibration-prompt dropped mass, summed
over anchor and consumer heads and normalized by the number of attention heads
across all full-attention layers. The second pass minimizes combined tile cost
under one ceiling shared by the targets: the smallest observed risk plus
`1e-7` in normalized units. Equal tile cost favors the smaller target.
Discovery applies the same rule to target tuples sharing one anchor layout.
The optional legacy anchor cap keeps its consumer-only risk definition.

With HiGHS, discovery first prices the two things that couple the layers: the
worst-prompt maximum and each range's work target. The priced value is a lower
bound on the risk of every policy. It also yields an exactly replayed starting
policy, and the integer program omits every anchor edge and donor option that
no policy at or below that policy's risk can use. A target tuple whose bound
exceeds the ceiling is not solved. The cost pass prices the risk rows the same
way. When the solver cannot prove the smallest risk within its budget but the
bound is within `1e-7` of the best replayed policy, the ceiling is the bound
plus `1e-7`, and the report records `risk_certificate: lower_bound` instead of
`optimum`. The refit does the same for its one layout, per range and target, so
a refit that times out still reports a lower bound next to its policy.

The pricing LP and the integer solver each configure HiGHS to use one thread. The solver checks the objective against its returned
assignment, and the calibrator replays the exported policy against the capture.
The default refit budget is 1,600 seconds per range. Discovery shares a
600-second budget across all target tuples. `--solver-time-limit-seconds`
overrides the corresponding budget. `--previous-candidate` can supply an initial
assignment for a matching compact capture. Omit it to measure a fresh refit.

Pricing passes the remaining budget to SciPy in the calibration process.
Where the platform can fork, each PuLP HiGHS solve runs in a child process. A solve
still running 300 seconds after its time limit is stopped. Its stage is reported
unfinished with `native_time_limit_ignored: true`, and the search continues from
the policy it already held. HiGHS 1.16.0 can loop like this in presolve; the
`mask-reuse` extra requires 1.16.1, which does not.

The report records available primal and dual bounds, completed stages, and
the policy's recounted risk and work. A feasible policy can be exported on a
timeout. A within-tolerance result requires bounds supporting both the risk
ceiling and the cost comparison across qualifying targets. An unresolved run
without a verified candidate returns exit 3. An established unmet work target
returns exit 2 with a report. `--allow-unmet-target` permits diagnostic output.

For qualification, evaluate the pinned policy against dense attention on the
same checkpoint with the same benchmark configuration. The accuracy gate
requires every designated benchmark to regress by at most one percentage point,
as well as whole-prefill replay and the requested work saving in every range.
Use the schema-v3 refit for this check. Discovery proposals require refitting.
The collection and refit commands bind the policy to the capture manifest,
whole-prefill plan and planned context ranges. Direct Python callers must
verify those inputs and pass the same provenance to both calibrators.

Held-out observations evaluate the frozen choices without retuning them.
Outputs retain `promotion_status="candidate_only"` and
`deployment_geometry_validated=false`. Serving must reject these candidates
until the independent quality and runtime-validation gates pass. Production-size
discovery completion remains unqualified.

## Diagnose accuracy loss with a fixed layout

For a schema-v3 refit produced from whole-prefill **discovery** captures, try a
separate head map when the original work target costs too much accuracy. The full
discovery file contains the consumer's own dropped mass. A compact capture omits
that measurement. Use the exact file hashed in the original candidate.

```python
import json
from pathlib import Path

from modelopt.torch.sparsity.attention_sparsity.calibration import refit_mask_reuse_for_accuracy

replacement = refit_mask_reuse_for_accuracy(
    Path("candidate.json").read_bytes(), "discovery.jsonl",
    through=32768, max_loss=0.10, max_excess=0.01,
)
with Path("replacement.json").open("x") as stream:
    json.dump(replacement, stream, allow_nan=False)
```

Each donor must satisfy both limits on **every calibration chunk** in its
original range. It may drop at most 10% of the head's mass and at most one
percentage point more than that head's own mask with these settings. Among
eligible donors, maximize skipped QK tiles, then prefer the lower mean loss
and the smaller donor index. A head with no eligible saving keeps every tile.
Held-out chunks never select a map or a limit.

For an accuracy experiment, verify the parent SHA-256 and replace only the
listed context intervals. Keep exact attention where the threshold is at
least one. Use the original layout, thresholds, other intervals and dense
decode. In each 8,192-token KV band, `skip_limits` records the maximum
calibration skip fraction for each selected head, rounded up to parts per
million. An unobserved band permits zero skips.

This output is a diagnostic for a reference implementation. It has no serving
approval or inherited work target. Replay the new decisions and compare
accuracy per task before drawing conclusions about an accuracy or work budget.

### Protect trailing queries during replay

Use `protect_mask_reuse` with a reference backend that accepts a per-head
keep mask. It returns a private copy. Keep the anchor's original decisions
available for head remapping, even when the anchor protects its own output.
Select the context and skip band by the ending KV length of each prefill
chunk. Build the limit tensors once per layer and band on the mask device.

```python
import torch

from modelopt.torch.sparsity.attention_sparsity.calibration import protect_mask_reuse

# raw is the original anchor mask. mapped includes the consumer's static fallbacks.
limits = torch.tensor(band["ppm"][str(layer)], dtype=torch.int64, device=raw.device)
anchor_keep = protect_mask_reuse(raw, q_tokens=q, kv_tokens=kv)
consumer_keep = protect_mask_reuse(mapped, q_tokens=q, kv_tokens=kv, skip_limit_ppm=limits)
```

A consumer head switches to all causal tiles if its raw skip fraction exceeds
the fitted limit. Both calls then keep the tiles intersecting the last 256
queries of the chunk. Pass `protect_query_tokens=0` for a guard-only control.
Apply the masks to each layer's own attention scores. Preserve the kernel's
token-level causal mask inside diagonal tiles. The helper covers single-sequence
prefill with 128-token tiles and all heads on one device. Leave decode unchanged.

### Compare scored generations

Keep the checkpoint revision, prompt tokens, generation settings, scoring
function and output budget fixed. Use one JSONL file per arm. Include the
following fields in every scored result.

| Fields | Meaning |
| --- | --- |
| `model`, `arm`, `dataset`, `record_id` | Pinned model revision, configuration name, task and globally unique item ID |
| `prompt_hash`, `prompt_tokens`, `budget` | SHA-256 of the serialized input token IDs, input length and generation limit |
| `score`, `finish_reason` | Task score on a 0–100 scale and either `stop` or `length` |

```python
import json
from pathlib import Path

from modelopt.torch.sparsity.attention_sparsity.calibration import summarize_mask_reuse_accuracy


def read_rows(filename):
    with Path(filename).open() as stream:
        yield from map(json.loads, stream)


report = summarize_mask_reuse_accuracy(
    read_rows("dense.jsonl"),
    read_rows("guarded.jsonl"),
    expected_ids=(row["record_id"] for row in read_rows("evaluation.jsonl")),
)
print(json.dumps(report, indent=2))
```

Supply the IDs from the evaluation plan. Both arms must cover them exactly
once. Include blank and capped answers in the scores. The summary reports
improvements and regressions by task and a 95% interval for the equally
weighted mean change. It uses 5,000 paired bootstrap samples stratified by task.
This interval describes one fixed pair of runs. Repeat runs separately to
measure variation in generation. Check every task against the accuracy gate
even when the average change is small.
