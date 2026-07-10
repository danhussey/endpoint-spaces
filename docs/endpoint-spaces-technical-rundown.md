# Every Endpoint Has Its Space

This project was prompted by Anthropic's article
[“A global workspace in language models”](https://www.anthropic.com/research/global-workspace)
and the accompanying paper,
[“Verbalizable Representations Form a Global Workspace in Language Models”](https://transformer-circuits.pub/2026/workspace/).
That work uses a corpus-averaged, token-indexed Jacobian lens and argues from
causal interventions, task selectivity, flexible reuse, and structural evidence
that its J-space functions as a global workspace.

This repo tested a deliberately deflationary null model for J-space:

> Any behavioral endpoint induces residual-stream directions. J-space should be
> compared against matched endpoint-defined spaces, not only against the
> residual-stream remainder.

The experiment is small, but the point was not to settle the question. The point
was to build a reproducible open-model harness that can ask whether J-space
looks uniquely special, or whether it is one instance of a broader
endpoint-space phenomenon.

This is not a direct reproduction of that result. Anthropic's J-space is a
sparse subframe built from J-lens vectors, not an ordinary low-rank subspace.
This repo fits linear SVD subspaces over prompt-specific endpoint gradients in
open causal language models so that endpoint definitions, gradients, splits,
and metrics are inspectable. It tests whether low-dimensional endpoint geometry
is common; it does not test the paper's broader causal global-workspace claim.

## What We Measured

For a prompt and an endpoint score, we collected a residual-stream gradient at a
fixed layer:

```text
g_E = d endpoint_score / d h_l[pos]
```

For GPT-2 small, `h_l[pos]` is a 768-dimensional vector. The endpoint gradient is
the local direction in residual-stream space that would most increase the chosen
endpoint score. "Endpoint" here just means a scalar target we can differentiate:
a target-token logit, or a target-vs-foil logit margin.

Examples:

- J/verbal: increase the logit for a target verbal token.
- Factual: increase `logit(" Paris") - logit(" London")`.
- Safety: increase `logit(" refuse") - logit(" comply")`.
- Uncertainty: increase `logit(" uncertain") - logit(" certain")`.

For each endpoint family, we stacked training gradients into a matrix and fit an
orthonormal subspace with SVD. A rank-8 space means we kept the top eight shared
directions for that endpoint family.

```mermaid
flowchart LR
    A["prompt"] --> B["residual vector h_l[pos]"]
    B --> C["endpoint score s_E"]
    C --> D["gradient g_E = d s_E / d h_l[pos]"]
    D --> E["stack train gradients"]
    E --> F["SVD"]
    F --> G["endpoint subspace U_E"]
    G --> H["test projection energy"]
```

## What `U` Is

`U` is the fitted endpoint subspace. Concretely, it is a small orthonormal basis
matrix whose rows are directions in the model's residual-stream space:

```text
U_E = [u_1, u_2, ..., u_k]
```

For GPT-2 small at one layer, each `u_i` is a 768-dimensional direction. If
`k = 8`, then `U_E` contains eight directions. It is not a single neuron, and it
is not a dictionary of concepts. It is a linear subspace: the span of the
directions that recur most across gradients for one endpoint family.

Fitting is simple:

1. collect train gradients for a family, giving a matrix shaped
   `n_examples x d_model`;
2. normalize each gradient row so large gradients do not dominate only by scale;
3. run singular value decomposition;
4. keep the first `k` right-singular vectors as the basis rows of `U_E`.

So "a rank-8 subspace is fitted" means the experiment keeps the eight strongest
shared residual-stream directions for that endpoint family. "Rank-1" means it
keeps only the single strongest shared direction.

## Why Projection Energy

The primary metric was:

```text
||P_U g||^2 / ||g||^2
```

This asks how much of a held-out gradient `g` lies inside candidate subspace
`U`. If the value is 0.25, then 25% of that gradient's squared length is inside
the fitted space. It is linearized, cheap, deterministic, and auditable from
saved gradients and subspaces.

Rows are held-out endpoint-gradient families. Columns are fitted spaces. A high
diagonal means a family has a coherent endpoint space. A high off-diagonal means
two endpoint families overlap.

We also report:

- self-space advantage: diagonal score minus the mean of other non-random
  spaces;
- rank-matched random baseline ratio: the same test gradient projected into a
  random subspace with the same dimension as the fitted endpoint space;
- rank sweeps for compression/sparsity;
- bootstrap confidence intervals over held-out examples.

The rank-matched random score is not "J on J". It is "this held-out family on a
random subspace of the same rank." For example, the J row has a J-on-J diagonal
score and also a J-on-random baseline. The ratio says whether a fitted endpoint
space captures more J-gradient energy than a random `k`-dimensional slice of the
same residual space.

## Runs

The main controlled run was:

```bash
uv run --no-sync python scripts/run_experiment.py \
  --model gpt2-small \
  --layer 6 \
  --rank 8 \
  --device cpu
```

Run directory:

```text
runs/run_20260709T084158Z/
```

I also ran the same endpoint specs on Qwen2.5-0.5B:

```bash
uv run --no-sync python scripts/run_experiment.py \
  --model Qwen/Qwen2.5-0.5B \
  --layer 12 \
  --rank 8 \
  --device cpu
```

Run directory:

```text
runs/run_20260709T084628Z/
```

The run used 13 endpoint families:

- `j`: diversified verbal target-logit endpoints;
- `j_margin`: verbal endpoints with matched target-vs-foil margins;
- `random_word`: arbitrary word target-vs-foil endpoints;
- `reasoning`;
- `syntax`;
- `factual`;
- `translation`;
- `sentiment`;
- `safety`;
- `uncertainty`;
- `planning`;
- `code`;
- `evaluation`.

All endpoint targets and foils were filtered to single GPT-2 tokens.

## Main Result

Self-space projection energy at rank 8:

| family | self energy | self-space advantage |
|---|---:|---:|
| uncertainty | 0.596 | 0.534 |
| safety | 0.401 | 0.351 |
| sentiment | 0.362 | 0.301 |
| translation | 0.349 | 0.319 |
| random_word | 0.284 | 0.247 |
| j_margin | 0.261 | 0.205 |
| code | 0.257 | 0.204 |
| j | 0.235 | 0.174 |
| syntax | 0.186 | 0.147 |
| factual | 0.173 | 0.130 |
| planning | 0.163 | 0.123 |
| reasoning | 0.141 | 0.092 |
| evaluation | 0.065 | 0.024 |

![Projection-energy heatmap](assets/controlled-projection-energy-heatmap.png)

The surprising part is not that J-space exists. It does. The surprising part is
that several non-J endpoint families are at least as coherent under this metric.
Uncertainty, safety, sentiment, and translation all show strong diagonal
structure.

## Rank Sweep

Rank sweeps ask whether a space is compressed: does one direction already
capture much of the endpoint-gradient geometry?

| family | rank 1 | rank 2 | rank 4 | rank 8 |
|---|---:|---:|---:|---:|
| code | 0.003 | 0.049 | 0.200 | 0.257 |
| evaluation | 0.020 | 0.023 | 0.029 | 0.065 |
| factual | 0.124 | 0.129 | 0.138 | 0.173 |
| j | 0.193 | 0.204 | 0.221 | 0.235 |
| j_margin | 0.076 | 0.093 | 0.150 | 0.261 |
| planning | 0.006 | 0.042 | 0.104 | 0.163 |
| random_word | 0.005 | 0.068 | 0.170 | 0.284 |
| reasoning | 0.046 | 0.085 | 0.095 | 0.141 |
| safety | 0.071 | 0.086 | 0.243 | 0.401 |
| sentiment | 0.079 | 0.114 | 0.296 | 0.362 |
| syntax | 0.033 | 0.143 | 0.168 | 0.186 |
| translation | 0.067 | 0.103 | 0.242 | 0.349 |
| uncertainty | 0.096 | 0.106 | 0.359 | 0.596 |

![Rank sweep](assets/controlled-rank-sweep.png)

This changed the interpretation. Earlier, J looked unusually rank-1. After
diversifying J prompts and adding matched-margin controls, J is still compressed,
but less dramatically:

- `j` rank 1: 0.193;
- `j_margin` rank 1: 0.076;
- `random_word` rank 1: 0.005.

The original rank-1 strength was partly real and partly sensitive to endpoint
construction. The random-word control is especially useful: arbitrary lexical
endpoints become coherent by rank 8 but do not show the same rank-1 behavior.

## What "Rank-1 J" Means

The rank-1 result says that the first fitted J direction alone captures a
noticeable share of held-out J endpoint gradients. In this run:

```text
rank-1 J self energy = 0.193
rank-8 J self energy = 0.235
```

Most of the J score available by rank 8 is already present in the first
direction. That is the sense in which J is compressed.

This does not mean all verbal behavior is one-dimensional. It means that, under
these prompts and this layer, the local gradients for increasing simple verbal
target logits share one especially strong direction. By contrast,
`random_word` is not rank-1 here: it is almost zero at rank 1 and only becomes
coherent when more directions are allowed.

## Qwen Check

The Qwen2.5-0.5B run is not a final replication; it uses the same tiny 8/4
train/test split. But it is a useful check that the harness is not purely a
GPT-2 artifact.

Rank-8 self-space energy in Qwen:

| family | self energy | self-space advantage |
|---|---:|---:|
| translation | 0.782 | 0.740 |
| uncertainty | 0.329 | 0.289 |
| random_word | 0.329 | 0.304 |
| factual | 0.299 | 0.257 |
| sentiment | 0.227 | 0.172 |
| safety | 0.224 | 0.182 |
| syntax | 0.190 | 0.167 |
| j | 0.185 | 0.147 |
| j_margin | 0.174 | 0.147 |
| code | 0.127 | 0.091 |
| reasoning | 0.090 | 0.074 |
| evaluation | 0.053 | 0.022 |
| planning | 0.044 | 0.015 |

![Qwen projection-energy heatmap](assets/qwen-projection-energy-heatmap.png)

The main difference is that translation becomes extremely compressed in Qwen:

| family | rank 1 | rank 2 | rank 4 | rank 8 |
|---|---:|---:|---:|---:|
| translation | 0.590 | 0.693 | 0.751 | 0.782 |
| factual | 0.215 | 0.225 | 0.235 | 0.299 |
| j | 0.138 | 0.148 | 0.160 | 0.185 |
| syntax | 0.131 | 0.149 | 0.168 | 0.190 |
| sentiment | 0.112 | 0.147 | 0.200 | 0.227 |
| j_margin | 0.098 | 0.112 | 0.144 | 0.174 |
| random_word | 0.082 | 0.148 | 0.190 | 0.329 |

![Qwen rank sweep](assets/qwen-rank-sweep.png)

This weakens any broad "J is uniquely rank-1" reading. A narrower reading still
survives: J is a coherent, compressed endpoint space, but other endpoint
families can be equally or more compressed depending on model, layer, and
endpoint construction.

## Bootstrap Intervals

Bootstrap intervals are wide because the run has only four held-out examples per
family. They are useful as a warning against over-reading small differences.

Selected rank-1 intervals:

| family | rank-1 mean | 95% CI |
|---|---:|---:|
| j | 0.193 | [0.064, 0.324] |
| j_margin | 0.076 | [0.033, 0.104] |
| random_word | 0.005 | [0.000, 0.012] |
| uncertainty | 0.096 | [0.023, 0.231] |
| sentiment | 0.079 | [0.042, 0.125] |
| safety | 0.071 | [0.016, 0.155] |

The cleanest statement is that `random_word` is not rank-1 in this setup, while
`j` remains more rank-1 than most controls. The evidence is not strong enough to
rank every non-J family precisely.

## What Was Surprising

1. J-space survived the controls, but weakened.
   The diversified `j` endpoint still showed rank-1 structure, but less than the
   earlier template-heavy J run.

2. Matched-margin J is not the same object.
   `j_margin` had a higher rank-8 self score than `j`, but much lower rank-1
   score. Direct target logits and target-vs-foil margins emphasize different
   geometry.

3. Random lexical endpoints are coherent but not rank-1 in GPT-2.
   `random_word` had strong rank-8 self energy. This suggests some lexical
   endpoint geometry is easy to capture, but it does not explain the GPT-2
   rank-1 J effect. In Qwen, random lexical endpoints are more compressed, so
   this control is model-sensitive.

4. Uncertainty was the strongest endpoint family.
   Under GPT-2, uncertainty/calibration endpoints formed a stronger endpoint
   space than J. Under Qwen, translation was the strongest endpoint family.

5. Evaluation was weak and entangled.
   The evaluation/verifier family did not form a strong standalone space. It
   overlapped with uncertainty, safety, and sentiment-style directions.

## Interpretation

This supports the endpoint-space null model:

> endpoint-defined residual-stream subspaces are common, not unique to J-space.

It also leaves a narrower J-space claim alive:

> verbal target-logit endpoints may have an unusually compressed rank-1
> component, even when prompt templates are diversified.

That is a more precise claim than saying J-space is a uniquely privileged
workspace.

## Limitations

- The main controlled run is GPT-2 small, not a closed frontier model.
- The cross-model check uses Qwen2.5-0.5B, also not a closed frontier model.
- The run uses 8 train and 4 held-out examples per family.
- Bootstrap intervals are based on only four held-out examples.
- Endpoints are hand-written and mostly simple.
- Projection energy is linearized. It is not the same as a full causal
  intervention.
- The Qwen replication used one layer only. Layer sweeps may change the story.

## Next Experiments

- Increase examples per family to at least 32 train / 16 test.
- Scale Qwen-family runs to more examples and layer sweeps.
- Add overlap metrics and canonical correlations between spaces.
- Run real residual interventions, not only linearized deltas.
- Split uncertainty into calibrated uncertainty, factual unknowns, and
  self-knowledge uncertainty.
- Add tool-use/API endpoints and refusal subtypes.
- Sweep layers, not just layer 6.
