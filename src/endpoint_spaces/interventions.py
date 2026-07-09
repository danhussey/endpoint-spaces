from __future__ import annotations

from typing import Any

import numpy as np

from endpoint_spaces.spaces import Subspace, project, to_numpy


def normalized_direction(vector: Any) -> np.ndarray:
    array = to_numpy(vector)
    norm = float(np.linalg.norm(array))
    if norm <= 1e-12:
        return np.zeros_like(array)
    return array / norm


def linearized_intervention_delta(
    gradient: Any,
    direction: Any,
    *,
    alpha: float,
) -> float:
    grad = to_numpy(gradient)
    unit = normalized_direction(direction)
    return float(alpha * (grad @ unit))


def evaluate_linearized_interventions(
    test_gradients_by_family: dict[str, Any],
    subspaces: dict[str, Subspace],
    *,
    alpha: float,
) -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    for family in sorted(test_gradients_by_family):
        gradients = to_numpy(test_gradients_by_family[family])
        for subspace_name in sorted(subspaces):
            subspace = subspaces[subspace_name]
            relative_deltas: list[float] = []
            for gradient in gradients:
                subspace_direction = project(gradient, subspace)
                delta_subspace = linearized_intervention_delta(
                    gradient,
                    subspace_direction,
                    alpha=alpha,
                )
                delta_full = linearized_intervention_delta(gradient, gradient, alpha=alpha)
                relative_deltas.append(
                    delta_subspace / delta_full if abs(delta_full) > 1e-12 else 0.0
                )
            rows.append(
                {
                    "test_family": family,
                    "subspace": subspace_name,
                    "subspace_family": subspace.source_family,
                    "mean_relative_delta": float(np.mean(relative_deltas))
                    if relative_deltas
                    else 0.0,
                    "n_examples": len(relative_deltas),
                }
            )
    return rows


def measure_intervention_delta(
    model: Any,
    tokens: Any,
    hook_name: str,
    score_fn: Any,
    direction: Any,
    *,
    alpha: float,
    position: int = -1,
) -> float:
    """Apply a residual-stream hook and return endpoint score change.

    This utility is intentionally small and only supports TransformerLens-style
    `run_with_hooks` models. The full experiment can extend this for additional
    backends without changing the primary projection-energy metric.
    """

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - integration-only path
        raise RuntimeError("model-backed interventions require torch") from exc

    if not hasattr(model, "run_with_hooks"):
        raise RuntimeError("model-backed interventions require TransformerLens run_with_hooks")

    direction_tensor = torch.as_tensor(direction, dtype=torch.float32, device=tokens.device)

    with torch.no_grad():
        baseline_logits = model(tokens)
        baseline_score = score_fn(baseline_logits)

    def hook_fn(resid: Any, _hook: Any) -> Any:
        actual_position = position if position >= 0 else resid.shape[1] + position
        resid[:, actual_position, :] = resid[:, actual_position, :] + alpha * direction_tensor
        return resid

    with torch.no_grad():
        changed_logits = model.run_with_hooks(tokens, fwd_hooks=[(hook_name, hook_fn)])
        changed_score = score_fn(changed_logits)
    return float((changed_score - baseline_score).detach().cpu().item())
