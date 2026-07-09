# Quality Score

Use this checklist before treating a run as interpretable.

- Reproducibility: config, data split, gradients, subspaces, and metrics are
  saved in the run directory.
- Test coverage: unit tests cover data, endpoints, spaces, metrics, and reports.
- Small-run usability: `python scripts/run_smoke.py` completes quickly.
- Result interpretability: projection matrix, diagonal advantage, and random
  ratios are written as CSV or Markdown.
- Claim discipline: reports use cautious language and separate smoke results
  from model-backed evidence.

