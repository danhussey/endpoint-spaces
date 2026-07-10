# Is J-space special?

*A small experiment on the geometry behind a language model's answers*

Suppose you could reach into a language model halfway through a response and
nudge its hidden state. Which way would you push to make a particular answer
more likely?

That direction can be calculated. Do it for many prompts and the directions may
line up. When they do, they define a small region of the model's much larger
hidden-state space. In this project, **J-space** is the region found from verbal
targets: directions that make selected next words more likely.

Is this geometry peculiar to verbal output? Would factual recall, translation,
uncertainty, syntax, or refusal produce their own spaces if measured in exactly
the same way?

We tested that question in GPT-2 small and Qwen2.5-0.5B. We recovered a coherent,
unusually compressed J-space in GPT-2. We also found strong low-dimensional
spaces for other endpoints.

## From a prompt to a direction

An **endpoint** is just a number calculated from the model's output. For the
prompt `The capital of France is`, one endpoint could be the score for `Paris`.
A stricter endpoint would be the score for `Paris` minus the score for `London`.

We took the gradient of that number with respect to the model's hidden state at
one layer. The gradient is an arrow: locally, it shows the change to the hidden
state that would increase the endpoint fastest. It is sometimes called an
endpoint gradient.

```mermaid
flowchart LR
    A[Prompt] --> B[Hidden state]
    B --> C[Score an answer]
    C --> D[Calculate its gradient]
    D --> E[Find directions shared across prompts]
    E --> F[Test on new prompts]
```

We collected these arrows for 13 families, including verbal targets, random
words, reasoning, factual recall, translation, sentiment, safety, uncertainty,
planning, code, and syntax. The examples used to test a space were kept separate
from the examples used to construct it.

To construct a space, we used singular value decomposition to find the
directions most often shared by the training gradients. **Rank one** means
keeping a single line through the hidden-state space. Rank two gives a plane.
Rank eight keeps eight independent directions. Rank here describes the size of
the fitted space, not the number of neurons involved.

## How the spaces were scored

For each held-out gradient, we measured the fraction of its squared length that
fell inside a fitted space. A score of 20% means that the space captured 20% of
that gradient's squared magnitude. This is **projection energy**.

The diagonal comparison is the important one: J gradients tested on J-space,
translation gradients tested on translation-space, and so on. We also tested
every gradient against the other fitted spaces and against random spaces of the
same rank. Matching the rank matters because an eight-dimensional space will
catch more of any vector by chance than a one-dimensional space.

Projection energy measures local linear geometry. It does not measure task
accuracy, and it is not a substitute for changing the model and observing its
behaviour.

## What happened

These are the comparisons that mattered. Each value is mean self-space
projection energy on held-out prompts.

| Model | Endpoint family | Rank 1 | Rank 8 | Rank 1 as share of rank 8 |
|---|---|---:|---:|---:|
| GPT-2 small | J / verbal target | 19.3% | 23.5% | 82% |
| GPT-2 small | J target-vs-foil margin | 7.6% | 26.1% | 29% |
| GPT-2 small | Random words | 0.5% | 28.4% | 2% |
| GPT-2 small | Uncertainty | 9.6% | 59.6% | 16% |
| Qwen2.5-0.5B | J / verbal target | 13.8% | 18.5% | 75% |
| Qwen2.5-0.5B | Random words | 8.2% | 32.9% | 25% |
| Qwen2.5-0.5B | Translation | 59.0% | 78.2% | 75% |

In GPT-2, one J direction captured 19.3% of held-out J-gradient energy on
average. Expanding the space from one direction to eight raised the score only
to 23.5%. The first direction therefore accounted for 82% of the energy
captured by the rank-eight J-space.

Random word endpoints behaved very differently. Their rank-one score was close
to zero, although their rank-eight space was strong. Random lexical targets do
have shared geometry, but in this run it took several directions to describe
it. That control makes the GPT-2 J result more interesting: the first J
direction was not merely a generic property of scoring words.

![Projection energy across ranks for the GPT-2 endpoint families](assets/controlled-rank-sweep.png)

Two results prevent a broader claim. First, uncertainty produced a much
stronger rank-eight space than J in GPT-2. Second, translation in Qwen was both
strong and highly compressed: one direction captured 59.0%, compared with
13.8% for J. Low-dimensional endpoint geometry is therefore not exclusive to
verbal targets.

The definition of the endpoint also mattered. Replacing the raw score for a J
target with a target-minus-foil margin cut the GPT-2 rank-one score from 19.3%
to 7.6%, even though its rank-eight score rose. A raw word score and a choice
between two words probe different geometry. Any claim about J-space needs to
say which one it means.

## The claim that survives

Endpoint-defined spaces appear to be common. J-space is one member of that
larger class.

Under the GPT-2 setup, verbal target gradients shared a strong first direction;
the same effect was much weaker for the matched random-word control. The data do
not establish a universal direction or a privileged internal workspace. They
do establish a compact, reproducible feature of this particular probe.

This was a pilot: eight training examples and four held-out examples per family,
at one layer in each of two small open models. The confidence intervals are
wide. Larger datasets, layer sweeps, and direct interventions are the next
tests. This pilot gives future J-space claims a better baseline: build
comparable spaces for other endpoints, then see how distinctive J remains.

The [technical rundown](endpoint-spaces-technical-rundown.md) contains the full
tables, bootstrap intervals, endpoint definitions, run commands, and
limitations. The code and saved run artifacts in this repository make each
number auditable.
