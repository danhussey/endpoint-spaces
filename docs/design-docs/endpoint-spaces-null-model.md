# Endpoint-Spaces Null Model

## Definitions

For endpoint family `E`, define endpoint score `s_E` on final-position
next-token logits. At layer `l`, collect residual-gradient vectors:

```text
g_E = d s_E / d h_l[pos]
```

The endpoint space `U_E` is the rank-k subspace fit from training gradients for
family `E`.

## Metrics

Primary metric:

```text
fraction captured = ||P_U g||^2 / ||g||^2
```

Secondary metrics:

- diagonal self-space advantage;
- ratio against a rank-matched random control;
- optional intervention-relative delta.

## Expected Outcomes

A. J-space wins broadly: J-space captures held-out gradients across many endpoint
families more strongly than matched spaces.

B. Each space wins mostly on its own task: endpoint-defined spaces are mostly
family-specific, supporting the endpoint-space null model.

C. Spaces heavily overlap: the interesting object may be a common control
manifold rather than a uniquely verbal space.

D. J-space mainly wins on verbal/report endpoints: the modest interpretation is
that J-space is a verbalization or scratchpad interface under this setup.

