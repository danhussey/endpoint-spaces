# Experiment

Anthropic-style J-space is defined through verbal-output Jacobian or gradient
directions in the residual stream. The central null model in this repo is that
any behavioral endpoint score also induces residual-stream directions.

For a residual stream activation `h_l` at layer `l`, and endpoint score `s_E`,
we collect:

```text
g_E = d s_E / d h_l[pos]
```

For each endpoint family, we collect many such gradients, row-normalize them,
and fit a rank-k subspace with singular value decomposition. We then evaluate
held-out gradients from every endpoint family against every fitted space.

The key empirical question is whether J-space is unusually sparse, unusually
causal, or unusually cross-task-general compared with matched endpoint spaces.
The initial endpoint families are verbal token endpoints, reasoning endpoints,
syntax endpoints, factual recall endpoints, translation endpoints, and random
rank-matched controls. The expanded endpoint set also includes sentiment,
safety/refusal, uncertainty/calibration, planning/control, code/debugging, and
evaluation/verifier endpoints.

This design is deflationary. A positive result for one space is evidence about
linearized residual-stream endpoint directions under a specific configuration,
not a broad claim about minds or consciousness.
