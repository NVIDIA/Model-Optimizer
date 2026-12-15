# Native Megatron-LM regression

The native Megatron-LM workflow uses a separate checkout of Megatron-LM for
`megatron.bridge`, `megatron.core`, and `megatron.training`. Set the
`NATIVE_MEGATRON_LM_PIN_SHA` repository variable to a full public commit SHA
that contains the native online QAD forward step. The workflow checks for the
forward step before installing the GPU dependencies. To read checkpoints
written with Python 3.13, use a Megatron-LM revision whose DCP reader supports
the Python 3.13 path metadata.

Run the workflow manually with no overrides to test the pin. Set `nemo_tag`
to qualify the next NeMo container before changing its tag, or set
`megatron_lm_sha` to test a candidate commit with the same smoke test.

Set `RUN_NATIVE_MEGATRON_LM_NIGHTLY` to `true` after qualifying the pin.
The pin runs the smoke test and collects two 100-step held-out LM loss
observations. To also run the smoke against a newer Megatron-LM revision in
the same schedule, set `NATIVE_MEGATRON_LM_NIGHTLY_CANDIDATE_SHA` to a different
full public commit SHA. Both jobs record their checked-out ModelOpt and
Megatron-LM SHAs and NeMo container tag in separate artifacts.

Inside the supported NeMo container, point `PYTHONPATH` at the Megatron-LM
checkout and install both repositories in editable mode. Run the test from ModelOpt.

```bash
python -m pytest -s tests/examples/megatron_lm/test_ptq_qad.py -k 'not held_out'
```

The smoke uses separate `torchrun` invocations to test HF import to disk,
fixed PTQ, then native input to AutoQuant and QAD. Models, calibration text
and training data are synthetic. The workflow publishes the tiny AutoQuant
student and floating-point teacher with their tokenizer assets and a checksum
manifest. Promote a successful workflow's `autoquant-fixture` directory for the
Megatron-LM restore test.

For manual runs, select `collect_qad_loss` to collect the same two observations.
Each run loads the original AutoQuant checkpoint and uses a distinct output
directory. Establish a reference loss and tolerance from repeated GPU results
before making it an accuracy gate.
