# Endpoint Spaces

Endpoint Spaces is a small mechanistic-interpretability repo for testing whether
J-space should be compared against matched endpoint-defined residual-stream
subspaces rather than only against the residual-stream remainder. It builds
J-space and other endpoint spaces from residual-stream endpoint gradients, then
evaluates cross-family projection energy against random rank-matched controls.
The experiment was developed in response to Anthropic's
[J-space/global-workspace research](https://www.anthropic.com/research/global-workspace),
as a limited null-model test of the geometry rather than a reproduction of its
causal global-workspace evidence.

Start with the accessible report,
[`Is verbal-target geometry special?`](docs/is-j-space-special.md). The
standalone [`HTML version`](docs/is-j-space-special.html) displays the figures
when opened locally. The
[`technical rundown`](docs/endpoint-spaces-technical-rundown.md) contains the
methods, full tables, bootstrap intervals, and run details.

## Quickstart

```bash
uv sync --extra dev
uv run endpoint-spaces generate-data
uv run python scripts/run_smoke.py
```

The smoke run is synthetic by default. It exercises data loading, deterministic
splits, subspace fitting, metrics, plotting, and report generation without a
model download.

## Full Run

```bash
uv sync --extra dev --extra model --extra plots
uv run python scripts/run_experiment.py --model gpt2-small --layer 6 --rank 16
```

The full run attempts to use TransformerLens first. If that is unavailable, the
model loader tries a Hugging Face causal-LM fallback with a clear error message
when dependencies or model files are missing.

## Result Matrix

Rows are held-out endpoint-gradient families. Columns are candidate subspaces
fit on training gradients. Each entry is:

```text
||P_U g||^2 / ||g||^2
```

Higher values mean the candidate subspace captures more of the held-out
endpoint-gradient energy. Diagonal entries show each space evaluated on its own
endpoint family. Random columns provide a rank-matched baseline.

The controlled GPT-2 small run compares 13 endpoint families: diversified
J/verbal targets, matched-margin J endpoints, random lexical endpoints,
reasoning, syntax, factual recall, translation, sentiment, safety/refusal,
uncertainty, planning, code, and evaluation/verifier endpoints.

## Limitations

- The default smoke run uses deterministic synthetic gradients for speed and
  reproducibility.
- The full run is small by default and should be treated as a pilot, not a
  decisive model result.
- Tokenization filtering can shrink endpoint families.
- Low endpoint accuracy does not invalidate the gradient measurement, but it
  changes how causal intervention results should be interpreted.
- The generated report uses cautious language and does not claim to settle
  broader workspace or consciousness questions.
