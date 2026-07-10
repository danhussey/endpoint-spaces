# Verbal-target geometry article brief

## Intended message

- A gradient is an arrow through a model's hidden-state space: the local change
  that would increase a preselected answer score.
- “Target” means chosen by the experimenter, not the model's most likely answer.
- Eight examples fit the directions; four different examples test them.
- In GPT-2, one direction captures an average of 19.3% of each new
  verbal-target gradient. Eight directions capture 23.5%. Direction one already
  contains 82% of the eight-direction total.
- An arbitrary-word-pair family scores 0.5% with one direction and 28.4% with
  eight. Different examples align with different directions; no single arrow
  summarizes them well.
- The exact score matters. Scoring a target word alone gives 19.3% at one
  direction; scoring it relative to an alternative gives 7.6%.
- Verbal targets are not uniquely concentrated. Qwen's translation choices
  score 59.0% with one direction and 78.2% with eight.
- Final claim: recurring answer-score directions are common. GPT-2's direct
  verbal-target setup has a notably concentrated first direction.

## Suggested narrative

1. **Opening image:** nudging a model's hidden state to make one answer more
   likely. Ask whether different prompts call for the same nudge.
2. **Define the object:** an answer-score gradient is an arrow, not a neuron or
   concept. Eight arrows fit a line or higher-dimensional space.
3. **Explain rank:** rank one is a line; rank two is a plane; rank eight keeps
   eight independent directions. The result is concentrated when rank one
   already captures most of the rank-eight total.
4. **Explain the score:** split a new arrow into the part along the fitted
   directions and the part outside. The percentage captured compares their
   squared lengths.
5. **Explain the comparisons:** the first checks remove chance and scoring
   artifacts. The broader family and model comparisons test whether recurring
   answer-score directions are common.
6. **Give the GPT-2 result:** the direct verbal-target score gets most of its
   eight-direction total from direction one. Arbitrary word pairs and
   certainty/correctness choices get most of theirs from later directions.
7. **Complicate the result:** Qwen translation is stronger and equally
   concentrated. Verbal targets are not the sole one-direction pattern.
8. **Land the claim:** the interesting result is narrower than “a privileged
   workspace” and stronger than “any word endpoint does this.”
9. **Close with the next test:** more prompts, layer sweeps, and causal
   interventions.

## Figure sequence

1. `endpoint-gradient-explainer`: use a 2D answer-score contour map to measure
   one gradient, fit a shared direction from eight examples, then project a new
   test gradient.
2. `control-logic`: the question, comparison, and observed result for each
   experimental check.
3. `gpt2-compression`: direction-one contribution versus the extra contribution
   from directions two through eight.
4. `cross-model-compression`: one-direction and eight-direction scores in GPT-2
   and Qwen; the right column states the share already in direction one.

## Claims to avoid

- “J-space is one-dimensional.” The measured gradients still have substantial
  components outside the first fitted direction.
- “J-space is unique.” Translation in Qwen is a direct counterexample here.
- “Rank eight is better than rank one.” A larger space captures more by
  construction; the rank sweep is about where the added capture appears.
- “The gradient is what the model actually does.” It is a local sensitivity
  measure. Causal interventions remain to be run.
- “The result generalises across models or layers.” We tested one layer in two
  small models with four new test examples per family.

## Plain-language terms

- **Target:** a word selected by the experimenter before the model runs.
- **Answer-score gradient:** the direction that locally increases the chosen
  score.
- **Fitted directions:** lines that summarize gradients from eight examples.
- **Rank:** the number of independent directions retained.
- **Percentage captured:** how much of a new gradient falls along those fitted
  directions; technically, projection energy.
- **Concentrated in one direction:** the one-direction score is a large share of
  the eight-direction score.
