# AGENTS.md

## Purpose

This repo implements a small mechanistic-interpretability experiment comparing
endpoint-defined residual-stream subspaces.

## Source of Truth

- Read `ARCHITECTURE.md` for package layout.
- Read `docs/EXPERIMENT.md` for the scientific question.
- Read `docs/PLANS.md` and `docs/exec-plans/active/` before changing code.
- Put generated results only in `runs/` and summaries in `docs/generated/`.

## Commands

- Install: `uv sync` or `pip install -e ".[dev]"`
- Format: `ruff format .`
- Lint: `ruff check .`
- Type check: `mypy src`
- Unit tests: `pytest`
- Smoke experiment: `python scripts/run_smoke.py`
- Full experiment: `python scripts/run_experiment.py --model gpt2-small --layer 6 --rank 16`

## Engineering Rules

- Prefer small pure functions.
- Unit tests must not download models.
- Keep model-dependent code behind integration scripts.
- Save every experiment config and output.
- Use explicit seeds.
- Avoid hidden global state.
- Avoid vague research claims.
- Keep generated artifacts out of Git unless they are small documentation summaries.
- Make failures explicit and actionable.
- Preserve deterministic ordering in saved CSV, JSONL, and Markdown outputs.

## Scientific Rules

- Treat every endpoint score as capable of inducing a residual-stream direction.
- Compare J-space against matched endpoint-defined spaces and random controls.
- Use projection-energy fractions as the primary first-pass metric.
- Treat residual interventions as a secondary sanity check.
- Do not overclaim workspace, mind, or consciousness interpretations.
- Name caveats when data are synthetic, tiny, filtered, or model-dependent.

## Output Rules

- Save configs to `runs/<run_id>/config.json`.
- Save exact data splits to `runs/<run_id>/data/`.
- Save gradients to `runs/<run_id>/gradients/`.
- Save fitted subspaces to `runs/<run_id>/subspaces/`.
- Save metrics to `runs/<run_id>/metrics/`.
- Save plots to `runs/<run_id>/figures/`.
- Save run summaries to `runs/<run_id>/summary.md`.
- Update `docs/generated/latest-results.md` after a completed smoke or full run.

## Done Means

Before declaring a task complete:

1. Run formatting.
2. Run linting.
3. Run unit tests.
4. Run the smoke experiment.
5. Update `docs/generated/` or the active execution plan with results/status.

