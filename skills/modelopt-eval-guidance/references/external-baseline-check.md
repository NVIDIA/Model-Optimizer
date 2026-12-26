# External Baseline Check

Perform this check on a BF16 evaluation and on the baseline of a
baseline-vs-candidate comparison, after run validation and before issuing a
success verdict or applying the candidate-delta gate. For a comparison it is
additional to, not a replacement for, the apples-to-apples and baseline
precision checks in `modelopt-compare-results`.

For each task of the BF16 run or baseline:

1. Search for a published score for the exact model in its Hugging Face model
   card and on Artificial Analysis (<https://artificialanalysis.ai/>); use
   either credible source. A score for a sibling size, release, or precision is
   not an exact-model reference.
2. Check that the published score measures the same thing as the run, with the
   tool's comparability checklist (its reference names the skill). Record the
   external score, source URL, and every known protocol difference. Do not
   treat a mismatched result as directly comparable; find a closer source or
   mark the task externally unverified.
3. Put both scores on a 0-100 scale (a signed index, such as -100 to 100,
   stays on its own scale), then calculate, for higher-is-better metrics:

   ```text
   difference (pp) = abs(measured baseline - external)
   ```

   Treat a credible comparable result as verified only when the absolute
   difference is approximately 5 percentage points or less. A difference
   greater than approximately 5 points fails the check even if the candidate is
   within its normal delta gate (for example, `<1pp`). For an external score of
   60, the approximate range is 55-65; a baseline of 54 is 6 points away and
   fails.

Report each task as `verified`, `failed`, or `externally unverified`. A large
upward difference also does not establish a clean match; investigate protocol
differences before marking it verified. If no credible comparable score exists,
state `externally unverified` and do not invent a reference or claim the sanity
check passed. This status does not block comparison or publication: use the
validated measured baseline, apply the candidate-delta gate, and report that no
external corroboration was available. Only a `failed` external check blocks the
comparison.

If any task fails, do not report the BF16 or quantized evaluation as successful
and do not apply the candidate-delta gate to that baseline. Investigate with the tool's
results-analysis skill (its reference names it); this check only decides whether
the baseline is credible. Rerun a corrected baseline, validate it, and repeat
this check before comparing the candidate.

Take the baseline score from the score field the evaluation tool defines for the
benchmark (its reference says which, and how it maps to the published metric),
or from the run's MLflow metrics (see
[run-validity.md](run-validity.md#reading-results-from-mlflow)).
