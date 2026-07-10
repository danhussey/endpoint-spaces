# J-Space Background

Primary sources:

- Anthropic, [“A global workspace in language models”](https://www.anthropic.com/research/global-workspace),
  July 2026.
- Gurnee et al., [“Verbalizable Representations Form a Global Workspace in
  Language Models”](https://transformer-circuits.pub/2026/workspace/), 2026.

In this repo, J-space means directions in residual-stream space defined by
future verbal token logits or their Jacobian/gradient directions. The
experiment treats this as one endpoint-defined space among several matched
endpoint families.

This shorthand is not mathematically identical to the paper's J-space. The
paper constructs a corpus-averaged, token-indexed Jacobian lens and describes
J-space as a sparse subframe: a union of cones formed from sparse non-negative
combinations of J-lens vectors. The endpoint spaces in this repository are
ordinary low-rank linear subspaces fitted by SVD over prompt-specific gradients.

The repository therefore tests a limited null hypothesis for the geometric
part of the J-space story: whether endpoint-defined directions are common. It
does not reproduce the paper's causal swaps, ablations, task selectivity,
broadcast analyses, or global-workspace claim.
