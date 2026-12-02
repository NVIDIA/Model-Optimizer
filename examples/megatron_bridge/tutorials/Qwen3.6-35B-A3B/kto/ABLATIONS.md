# Ablations

## Can KTO method escape doomed reasoning loops?

This ablation tests whether QAKTO reduces cap hits and doomed reasoning loops when continuing a response where the QAD baseline has started looping.

We selected SciCode subtask 2.1 because QAD produced doomed reasoning loops on it.
It does not require outputs from other subtasks, so we can study the loop in isolation.
The question asks for Python code to simulate a Gaussian light beam passing through a lens and return a 2D array of light intensities.
The question is in the KTO training split, but the QAD baseline response replayed in this ablation and its prefixes were not used for training.

We used a QAD response (seed 40012) that reached the 131,072-token limit without a final answer.
It kept returning to the grid setup. These sentences each appeared 346 times in that response (excerpts; intervening text omitted):

> But the output is described as a 2D array, so we need to convert from polar to Cartesian coordinates.
>
> […]
>
> Actually, I think the problem might be using a specific numerical method for the Fresnel diffraction integral.

The phrase “let me think” appeared 383 times. This sentence appeared 112 times:

> Let me think about the grid setup more carefully.

We compared the QAD baseline and QAKTO from 11 starting points: the original question alone and 10 prefixes of this response.
Each starting point used 50 matched generation seeds, giving 550 continuations per checkpoint.
The “Before first repeat” starting point keeps the first 4,868 tokens of the QAD response.
Every “+” label is measured from this point: “+2,048” supplies 6,916 response tokens before the model continues.
The 131,072-token cap includes the prefix and newly generated tokens, excluding the question, so longer prefixes leave fewer tokens for new output.

<img src="figures/kto-qad-loop-continuations.png" alt="QAD baseline and QAKTO cap-hit rates across prefix cutoffs" width="600">

The second plot shows doomed reasoning loops. For this ablation, we define a doomed reasoning loop as a continuation that meets all three conditions:

- Hit the token cap.
- Produced no final answer.
- Repeated “Let me try to implement the simulation step by step” at least three times in the newly generated reasoning.

<img src="figures/kto-qad-loop-original-passage.png" alt="QAD baseline and QAKTO doomed reasoning loop rates, defined as hitting the cap without a final answer and with the original phrase repeated at least three times" width="600">

For this response, QAKTO reduced both cap hits and doomed loops up to the +2,048-token cutoff, but showed little benefit at +4,096.
At +8,192 and later cutoffs, most continuations from both checkpoints still met the doomed-loop definition.

## Cascade-only KTO from the initial QAD checkpoint

This planned study compares official QAKTO with Cascade-only KTO initialized from the original QAD checkpoint.
Results and paired uncertainty analysis are pending.
