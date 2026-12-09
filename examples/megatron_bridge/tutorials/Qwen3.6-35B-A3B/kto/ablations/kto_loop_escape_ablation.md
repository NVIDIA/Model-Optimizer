# QAKTO avoids doomed loops after short QAD loop prefixes, but not long ones

This ablation tests whether QAKTO reduces doomed reasoning loops when continuing a response where the QAD baseline has started looping.

We compared the QAD baseline and QAKTO on 11 SciCode questions held out from KTO training. We selected at most two looping QAD responses per question, before examining QAKTO results. Seven questions contributed two responses each; four had only one qualifying response among those checked. This gave 18 selected source responses. Each source response had 11 starting points and 25 matched generation seeds: 4,950 continuations per checkpoint, 9,900 total.

For example, subtask 32.2 asks for code to model the coupled motion of laser-trapped nanoparticles. One QAD response hit the token cap without a final answer and repeated this paragraph 5,475 times:

> OK, I think I should just implement the solution with `k_i = 0`.

Generation starts from either the original question alone or a prefix of its QAD response. “Before repeat” stops just before the second copy of the repeated paragraph used to mark the loop's start. “+2,048” keeps another 2,048 tokens from that response before the model continues. The 131,072-token cap includes the forced response prefix and new output, excluding the question. The “Before repeat” prefixes contain 1,234–7,206 response tokens. At +32,768, at least 91,098 tokens remain for new output; at +65,536, at least 58,330 remain. Each paired QAD and QAKTO continuation uses the same prefix and generation budget.

We use the [original KTO tutorial's loop definition](../reproducibility/README.md#collect-kto-training-responses). We count a doomed reasoning loop when a continuation:

- Hits the token cap.
- Produces no final answer.
- Repeats the same paragraph at least three times in its newly generated reasoning, ignoring whitespace.

Across all starting points, 99.4% of QAD cap hits (2,738/2,755) and 100% of QAKTO cap hits (1,296/1,296) were doomed reasoning loops.

<img src="../figures/kto-qad-loop-validation-doomed-loops.png" alt="QAD baseline and QAKTO doomed reasoning loop rates across 11 held-out SciCode questions and continuation starting points" width="600">

Each question has equal weight. Shading shows pointwise 95% intervals from 20,000 question-bootstrap draws; checkpoint comparisons use matched draws.

QAKTO reduced the mean doomed-loop rate from 50.7% to 4.2% at +2,048 and from 77.3% to 34.5% at +8,192. At +65,536, both rates exceeded 94%, with no clear advantage for QAKTO (−2.5 percentage points; paired 95% interval −8.2 to +3.3). Within the fixed total response budget, QAKTO reduces doomed loops after shorter prefixes, while long prefixes still often produce them.
