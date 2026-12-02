# Ablations

## Can KTO method escape doomed reasoning loops?

This ablation tests whether QAKTO can escape a doomed reasoning loop that the QAD baseline has already entered.

SciCode subtask 2.1 asks for Python code to simulate a Gaussian light beam passing through a lens and return a 2D array of light intensities.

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

<img src="figures/kto-qad-loop-continuations.png" alt="QAD baseline and QAKTO cap-hit rates across prefix cutoffs" width="600">

In this case, QAKTO reduced cap hits from 40% to 12% at the +2,048-token cutoff.
At +16,384 and later cutoffs, both checkpoints almost always hit the cap (92% to 100% of continuations).
For this response, QAKTO could escape after a short stretch of repeated text, but rarely escaped after 16,384 or more repeated tokens.

### How do QAD and QAKTO score the same tokens?

For a separate QAD response to SciCode subtask 2.1 (seed 61001), we compared the probability each checkpoint assigned to each token.
The figure shows a histogram of QAKTO − QAD token probability in each 1,024-token window.
The gap narrows after the sustained 843-token loop begins at token 31,744.
This is consistent with the continuation results: QAKTO can escape early repetitions, but struggles once the loop is established.

<img src="figures/kto-qad-loop-probability-gap.png" alt="Histogram of the token-probability gap between QAKTO and QAD across the saved response" width="600">
