# Architecture

## Data Flow

1. Endpoint specs live in `data/endpoint_specs/*.jsonl`.
2. `endpoint_spaces.data` validates specs, filters optional single-token
   targets, and creates deterministic train/test splits.
3. `endpoint_spaces.gradients` collects residual-stream endpoint gradients in
   model-backed runs, or deterministic synthetic gradients in smoke runs.
4. `endpoint_spaces.spaces` fits rank-k orthonormal subspaces from training
   gradients.
5. `endpoint_spaces.metrics` evaluates held-out projection energy across all
   endpoint families and candidate spaces.
6. `endpoint_spaces.plotting` writes heatmaps and small diagnostic figures.
7. `endpoint_spaces.reporting` writes run summaries and the latest generated
   result note.

## Package Modules

- `config.py`: dataclasses for experiment, model, endpoint, subspace,
  evaluation, and run paths.
- `data.py`: JSONL loading, schema validation, splitting, filtering, and split
  persistence.
- `endpoints.py`: endpoint score functions for target logits and logit margins.
- `models.py`: TransformerLens-first model loading and tokenizer helpers.
- `gradients.py`: residual-gradient extraction and deterministic smoke
  gradients.
- `spaces.py`: SVD subspace fitting, projection, random controls, and
  subspace persistence.
- `metrics.py`: projection-energy matrix, diagonal advantage, random ratios, and
  CSV writing.
- `interventions.py`: optional linearized and model-backed intervention
  utilities.
- `plotting.py`: heatmap and bar-chart output.
- `reporting.py`: Markdown summaries and one-page report generation.
- `utils.py`: deterministic seeds, JSON helpers, IDs, filesystem helpers.
- `cli.py`: `endpoint-spaces` command-line interface.

## Outputs

Every run writes to `runs/<run_id>/`:

```text
config.json
data/
gradients/
subspaces/
metrics/
figures/
summary.md
one_page_blog.md
```

`docs/generated/latest-results.md` mirrors the latest completed summary for easy
review.

## Adding an Endpoint Family

1. Add a JSONL file under `data/endpoint_specs/`.
2. Use fields `id`, `family`, `prompt`, `target`, `foil`, and `score_type`.
3. Use `target_logit` for a single target or `logit_margin` for target versus
   foil.
4. Add enough examples for the configured train/test split.
5. Re-run `endpoint-spaces run-all` or `python scripts/run_smoke.py`.

