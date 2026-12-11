# Evaluation Tools

Use the tool the user or task names. When none is named, use the default.

| Tool | Default | This guidance | Skills that run it |
|---|---|---|---|
| NeMo Gym | yes | used; read [gym.md](gym.md) first | `nemo-gym-run-and-babysit-eval` (it holds `add-model-eval-config`), `nemo-gym-analyzing-results` |

## Getting the Gym skills

The Gym skills are not in this repository. They come from the NVIDIA-NeMo/Gym repository
(<https://github.com/NVIDIA-NeMo/Gym>): its `skills/` directory holds the evaluation skills above (older checkouts keep
them in `.agents/skills`). Copy or link those skill directories into the agent's skills directory, from the Gym
commit the evaluation runs. If they are missing and cannot be installed, say so instead of improvising a run.
