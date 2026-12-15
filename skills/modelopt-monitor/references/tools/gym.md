# NeMo Gym evaluation jobs (`type: gym`)

- **Recent runs when no ID is given:** `gym job list` (read-only, no scheduler call) prints the `gym-job-...` ids
  this machine submitted. A run submitted from another machine is not listed: ask the user for its id.
- **Register** the Gym run id (the invocation id the Gym skill prints, `gym-job-<timestamp>-<hash>`)
  as one `type: gym` entry, and each Slurm job id of its chain as a `type: slurm` entry so the
  terminal check below applies.
- **Check a `type: gym` entry** with the Gym evaluation skill's read-only inspect
  (`nemo-gym-run-and-babysit-eval`, `run-and-babysit-eval` in older Gym checkouts). Gym's chain can submit
  successor jobs after one ends: register each new Slurm job the inspect reports. The entry is terminal when the
  inspect reports a final verdict (accept, `UNVERIFIED` or failed) and no job of the chain is pending or running;
  report that verdict, then remove the entry. Run-level health, coverage and recovery decisions stay with the Gym
  skill; this skill does not re-derive them.
- **Do not** poll a Gym run with `nel` commands, and do not cancel jobs of a run that is not yours.
