# Is verbal-target geometry special?

*A test of the idea sometimes called J-space*

For each prompt, we chose a target word in advance and calculated the
hidden-state change that would increase that word's output score. The target was
chosen by us; it was not necessarily the model's most likely answer.

That change is a gradient, which we can picture as an arrow. We used eight
examples to fit the line or higher-dimensional space that best summarized their
arrows, then tested it on four different examples.

The main result is specific. In GPT-2, one fitted direction captured an average
of 19.3% of each new verbal-target gradient. Eight directions captured 23.5%.
Direction one therefore contains 82% of what all eight directions capture
together. The effect is far above a random one-dimensional line, but it changes
when the word score changes and it is not unique to verbal targets.

## From one example to a fitted direction

For a prompt such as `Grass is often`, we preselect `green` and calculate the
gradient of its output score with respect to the hidden state at one model
layer.

![A 2D answer-score map, eight fitting gradients, and one new test gradient](assets/endpoint-gradient-explainer.png)

The left panel is a 2D contour map, not a 3D plane. Each blue band joins hidden
states with the same answer score. The red gradient crosses those bands at right
angles because it points towards the fastest local increase.

In the middle panel, each blue arrow comes from one of eight fitting examples.
The red line is their best shared direction. On the right, red is the gradient
from a new example and green is the part captured by the fitted line.

- **Rank one:** fit one line.
- **Rank eight:** fit eight independent directions. A larger space must capture
  at least as much.
- **Percentage captured:** split a new arrow into the part along the fitted
  directions and the part outside, then compare their squared lengths. The
  technical name is projection energy.

## What the labels mean

Each row below is a family of 12 examples: eight to fit the directions and four
different examples to test them.

| Chart label | Example | Score being increased |
|---|---|---|
| Preselected target word | `Grass is often -> green` | score for `green` |
| Target vs alternative | `grass, leaf, spring -> green rather than blue` | score(`green`) minus score(`blue`) |
| Arbitrary word pair | `Arbitrary word choice K -> green rather than river` | the same difference score without a meaningful prompt |
| Certainty / correctness choice | `Evidence is missing -> uncertain rather than certain` | context-appropriate word minus its alternative |

## Why make all these comparisons?

The first checks rule out simple artifacts. A random line of the same dimension
tests how much would be captured by chance. Arbitrary word pairs test whether
the pattern appears whenever we compare two word scores.

The broader comparison is the experiment's main hypothesis: many kinds of
answer score may produce their own recurring directions. We fitted spaces for
12 other endpoint families and repeated the experiment in a second model.

![The question, comparison, and result for each experimental check](assets/control-logic.png)

## What happened in GPT-2

![Direction-one capture and the amount added by directions two through eight](assets/gpt2-compression.png)

The arbitrary-word-pair family went through the same eight-example fit and
four-example test as the other families. Its first direction captured only
0.5%, while eight directions captured 28.4%. That large jump means there is no
single common arrow: different examples line up with different fitted
directions.

With meaningful prompts and the same target-versus-alternative score type, the
first direction captured 7.6%. Scoring a target word alone produced the 19.3%
result. The score definition therefore matters.

The certainty/correctness family, which includes choices such as
`certain`/`uncertain` and `true`/`false`, had the largest eight-direction total.
The preselected-target family put the largest share of its total into direction
one.

## What changed in Qwen

![One-direction and eight-direction results in GPT-2 and Qwen](assets/cross-model-compression.png)

In Qwen, one preselected-target direction captured 13.8%, while eight captured
18.5%. Direction one again accounted for 75% of the eight-direction total.

Translation choices were much stronger: one direction captured 59.0%, while
eight captured 78.2%. This is also 75% in direction one, but at a much larger
absolute scale. Concentration in one direction is not unique to verbal targets.

## Where this leaves the claim

Recurring directions for answer scores appear to be common. GPT-2's
preselected-target setup has a first direction far above chance, but the result
depends on the score definition and the model.

“J-space” is too broad a name for the object measured here. A precise report
should state the prompt family, answer score, model layer, and number of fitted
directions. These results do not establish a universal verbal direction, a
one-dimensional account of language, or a privileged internal workspace.

This was a pilot: eight fitting examples and four new test examples per family,
at one layer in each of two small open models. The next tests are larger prompt
sets, layer sweeps, and direct interventions.

The [standalone visual report](is-j-space-special.html) is the easiest version
to read locally. The [technical rundown](endpoint-spaces-technical-rundown.md)
contains the full tables, bootstrap intervals, endpoint definitions, and run
commands.
