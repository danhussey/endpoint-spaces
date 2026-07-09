# Reliability

## CPU and GPU Expectations

The smoke run is CPU-only and synthetic. Full runs can run on CPU with tiny
defaults but are faster on GPU. Set `--device cpu`, `--device cuda`, or
`--device mps` explicitly when needed.

## Model Download Caveats

Full runs may download model weights and tokenizer files. Unit tests and smoke
runs do not require downloads.

## Deterministic Seeds

Splits, random control spaces, and synthetic gradients use explicit seeds saved
in `config.json`.

## Tokenization Filtering

If filtering removes too many examples, reduce train/test counts, add cleaner
single-token targets, or inspect the saved split. The experiment is easier to
audit when targets and foils are single next-token strings.

## Low Model Accuracy

The experiment measures endpoint-gradient geometry, not benchmark accuracy. Low
accuracy makes causal intervention deltas harder to interpret, but projection
energy can still be informative as a linearized diagnostic.

