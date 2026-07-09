# Design Notes

The repo is intentionally small. The primary implementation target is a
one-day experiment that produces auditable splits, subspaces, metrics, plots,
and a cautious report.

The first metric is linearized projection energy. This avoids making the first
pass depend on noisy activation interventions while still testing whether
endpoint-defined gradient directions cluster by family.

Smoke runs use deterministic synthetic gradients so tests and documentation
generation can run without model downloads. Full runs use an open causal
transformer and save the same artifacts.

