# 0001 Implement Endpoint Spaces

## Status

Completed.

## Milestones

1. Scaffold repo and package.
   - Validation: `find . -maxdepth 3 -type f | sort`
   - Status: completed
2. Implement data specs and validation.
   - Validation: `pytest tests/test_data.py`
   - Status: completed
3. Implement endpoint scoring.
   - Validation: `pytest tests/test_endpoints.py`
   - Status: completed
4. Implement subspace fitting and metrics with unit tests.
   - Validation: `pytest tests/test_spaces.py tests/test_metrics.py`
   - Status: completed
5. Implement model gradient extraction.
   - Validation: `endpoint-spaces collect-gradients --help`
   - Status: completed
6. Implement smoke experiment.
   - Validation: `python scripts/run_smoke.py`
   - Status: completed with `uv run --extra dev python scripts/run_smoke.py`
7. Implement full run script.
   - Validation: `python scripts/run_experiment.py --help`
   - Status: completed
8. Implement plots and report generation.
   - Validation: `pytest tests/test_reporting.py`
   - Status: completed
9. Run all checks and update docs.
   - Validation: `ruff format --check . && ruff check . && mypy src && pytest`
   - Status: completed with `uv run --extra dev ...`

## Notes

- Keep the smoke path independent of model downloads.
- Keep the full model path available for integration use.
- Update this file with the final validation status before closing the task.

## Final Validation

- `uv sync --extra dev --extra model --extra plots`: passed.
- `uv run --extra dev --extra model --extra plots ruff format --check .`: passed.
- `uv run --extra dev --extra model --extra plots ruff check .`: passed.
- `uv run --extra dev --extra model --extra plots mypy src`: passed.
- `uv run --extra dev --extra model --extra plots pytest`: 17 passed.
- `uv run --extra dev --extra model --extra plots python scripts/run_smoke.py`: passed.
- `uv run --extra dev --extra model --extra plots python scripts/run_experiment.py --model gpt2-small --layer 6 --rank 16 --device cpu`: passed.
- Latest model-backed run: `runs/run_20260708T145448Z`.
- Note: this shell does not provide a `python` executable on PATH, so the smoke
  command was run through uv's project-managed Python.
- Integration note: the original translation endpoint specs filtered out under
  GPT-2 tokenization. They were replaced with translation target/foil pairs that
  are single GPT-2 tokens, and the final run includes J, reasoning, syntax,
  factual, translation, and random spaces.
