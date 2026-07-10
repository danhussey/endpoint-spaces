# J-space article brief

## Intended message

- A gradient gives us a direction in a model's hidden-state space: the local
  direction that would increase a chosen answer score.
- Gradients from related prompts can align. SVD turns their shared geometry into
  a fitted endpoint space.
- In GPT-2, J gradients have a strong first direction. Rank one captures 19.3%
  of held-out J-gradient energy; rank eight captures 23.5%. Most of what the
  eight-direction space captures is already in the first direction.
- That result survives a random-word control in GPT-2. Random words score 0.5%
  at rank one and 28.4% at rank eight: coherent, but not concentrated in one
  direction.
- It does not survive as a claim that J is uniquely low-dimensional. Qwen's
  translation space is much stronger and similarly compressed.
- The exact endpoint definition matters. A raw J target score and a
  target-minus-foil margin produce different rank profiles.
- Final claim: endpoint spaces are common; GPT-2 J has a notably compressed
  first direction under this particular probe.

## Suggested narrative

1. **Opening image:** nudging a model's hidden state to make one answer more
   likely. Ask whether different prompts call for the same nudge.
2. **Define the object:** an endpoint gradient is an arrow, not a neuron or a
   concept. Related arrows define a line or higher-dimensional space.
3. **Explain rank:** rank one is a line; rank two is a plane; rank eight keeps
   eight independent directions. Low rank means the endpoint geometry is
   compressed.
4. **Explain the score:** projection energy is the fraction of a new gradient
   captured by a space fitted on different prompts.
5. **Explain the controls:** each comparison removes a simpler explanation for
   the J result. Use the control figure rather than a paragraph-long list.
6. **Give the GPT-2 result:** J gets most of its rank-eight score from direction
   one. Random words and uncertainty get most of theirs from later directions.
7. **Complicate the result:** Qwen translation is stronger and just as
   compressed. J is not the sole low-dimensional endpoint.
8. **Land the claim:** the interesting result is narrower than “a privileged
   workspace” and stronger than “any word endpoint does this.”
9. **Close with the next test:** more prompts, layer sweeps, and causal
   interventions.

## Figure sequence

1. `endpoint-gradient-explainer`: measure one gradient, fit a shared direction,
   then project a held-out gradient.
2. `control-logic`: the alternative explanation removed by each control and the
   observed answer.
3. `gpt2-compression`: rank-one contribution versus the extra contribution from
   directions two through eight.
4. `cross-model-compression`: rank-one and rank-eight scores in GPT-2 and Qwen;
   the right column makes compression visible as a ratio.

## Claims to avoid

- “J-space is one-dimensional.” The measured gradients still have substantial
  energy outside the fitted rank-one space.
- “J-space is unique.” Translation in Qwen is a direct counterexample in these
  runs.
- “Rank eight is better than rank one.” A larger space captures more by
  construction; the rank sweep is about where the added capture appears.
- “The gradient is what the model actually does.” It is a local sensitivity
  measure. Causal interventions remain to be run.
- “The result generalises across models or layers.” We tested one layer in two
  small models with four held-out prompts per family.

## Plain-language terms

- **Endpoint:** the answer score we choose to inspect.
- **Endpoint gradient:** the direction that locally increases that score.
- **Space:** a set of directions shared across prompts.
- **Rank:** the number of independent directions retained.
- **Projection energy:** how much of a new gradient falls inside the fitted
  space.
- **Compressed:** most of the captured energy appears at low rank.
