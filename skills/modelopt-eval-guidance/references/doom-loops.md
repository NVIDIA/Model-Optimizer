# Doom Loops: Stop Repeating Reasoning Early

Damaged (often quantized) reasoning models can repeat one block verbatim until the output-token limit, burning
the whole budget on a sample that scores wrong anyway. vLLM 0.17.0 and later can end such a request through a
per-request `repetition_detection` field. Turning it on changes the evaluation protocol, so it is a decision, not
a default.

- **The user asks** to avoid doom loops or looping reasoning: turn it on for every task.
- **Suspected** (under a long output limit a canary runs far longer than its sample count implies, a few
  requests stay `Running` after the rest finish, or `finish_reason: length` responses end in one block repeated
  verbatim): show the evidence and ask first. Long but varied reasoning, for example from a high reasoning
  effort, is not a loop.

**The setting and where it goes belong to the tool.** Its values and the place in its config (and what its client
needs) are in [running-with-gym.md](running-with-gym.md); if the tool cannot pass the field, say so instead of editing
the evaluation.

## Guards

- **Backend.** vLLM older than 0.17.0 silently ignores the field: check the serving image's version (it is part of
  the serving record). For an external endpoint run this probe, where `logit_bias` forces one token every step.
  `$API_KEY` is the endpoint's key, if it has one: curl reads it from stdin, not its command line; send it only to
  an `https://` URL or a local or tunnelled port, never plain `http://` across a network.
  `"stop":"repetition_detected"` means the field works; `"finish":"length"` with `"stop":null` (the field present
  and null) means it was ignored. Anything else is no verdict: `"stop":"absent"` means the response has no
  `stop_reason`, so the probe cannot tell; an `error` (such as a rejected key) means fix the request and rerun;
  `"finish":"stop"` with `"stop":null` means token 1000 is this model's EOS, so pick another id. With speculative
  decoding vLLM rejects `logit_bias`, so the probe cannot decide: ask the endpoint owner for the vLLM version.

  ```bash
  printf 'Authorization: Bearer %s\n' "$API_KEY" | curl -s -H @- "$BASE_URL/v1/completions" \
    -H 'Content-Type: application/json' -d '{
    "model": "<served_model_name>", "prompt": "Hi", "max_tokens": 16,
    "temperature": 0, "logit_bias": {"1000": 100}, "repetition_detection":
      {"max_pattern_size": 4, "min_pattern_size": 1, "min_count": 2}}' \
    | jq -c '{finish: .choices[0].finish_reason, error, stop: (.choices[0] // {}
        | if has("stop_reason") then .stop_reason else "absent" end)}'
  ```

  SGLang and TRT-LLM do not support it: tell the user and do not add the field.
- **Matched and recorded.** Identical values for the baseline and the candidate, recorded in the run description.
- **Report scores as detector-on**, a different protocol from published scores (which ran without it): ending the
  request also cuts loops a damaged model would have escaped.
- Ending only the reasoning (an unmerged vLLM PR) lets the model still answer but can inflate damaged-model
  scores: use it only when the user asks, matched on both sides.
