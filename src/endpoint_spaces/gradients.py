from __future__ import annotations

import json
import pickle
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from endpoint_spaces.data import EndpointExample, split_by_family
from endpoint_spaces.endpoints import build_score_fn
from endpoint_spaces.models import single_token_id
from endpoint_spaces.utils import deterministic_rng, ensure_dir

FloatArray = NDArray[np.float64]


def compute_residual_gradient(
    model: Any,
    tokens: Any,
    hook_name: str,
    score_fn: Callable[[Any], Any],
    position: int = -1,
) -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - integration-only path
        raise RuntimeError("model-backed gradient extraction requires torch") from exc

    captured: dict[str, Any] = {}
    if hasattr(model, "zero_grad"):
        model.zero_grad(set_to_none=True)

    if hasattr(model, "run_with_hooks"):

        def tl_hook(resid: Any, hook: Any) -> Any:
            del hook
            resid.retain_grad()
            captured["activation"] = resid
            return resid

        logits = model.run_with_hooks(tokens, fwd_hooks=[(hook_name, tl_hook)])
    elif hasattr(model, "register_residual_hook"):
        handle = model.register_residual_hook(captured)
        try:
            logits = model(tokens)
        finally:
            handle.remove()
    else:
        raise RuntimeError("model must expose run_with_hooks or register_residual_hook")

    score = score_fn(logits)
    if hasattr(score, "sum"):
        score = score.sum()
    score.backward()
    activation = captured.get("activation")
    if activation is None or activation.grad is None:
        raise RuntimeError("residual activation gradient was not captured")
    actual_position = position if position >= 0 else activation.grad.shape[1] + position
    gradient = activation.grad[0, actual_position, :].detach().cpu()
    if hasattr(model, "zero_grad"):
        model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return gradient


def collect_gradients_for_family(
    model: Any,
    examples: Sequence[EndpointExample],
    *,
    hook_name: str,
    position: int = -1,
    output_dir: Path | None = None,
    split_name: str = "train",
) -> FloatArray:
    gradients: list[Any] = []
    metadata: list[dict[str, str | int]] = []
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        tokenizer = getattr(model, "tokenizer", None) or getattr(model, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("model does not expose a tokenizer")

    for row_index, example in enumerate(examples):
        target_id = single_token_id(tokenizer, example.target)
        foil_id = single_token_id(tokenizer, example.foil) if example.foil is not None else None
        score_fn = build_score_fn(example, target_id, foil_id, position=position)
        tokens = model.to_tokens(example.prompt)
        gradients.append(compute_residual_gradient(model, tokens, hook_name, score_fn, position))
        metadata.append(
            {"row_index": row_index, "example_id": example.id, "family": example.family}
        )

    array = np.vstack([gradient.detach().cpu().numpy() for gradient in gradients]).astype(
        np.float64
    )
    if output_dir is not None and examples:
        family = examples[0].family
        save_gradient_array(output_dir / f"{family}_{split_name}.pt", array)
        save_gradient_metadata(output_dir / f"{family}_{split_name}.jsonl", metadata)
    return array


def _unit_vector(seed: int, d_model: int, *parts: str) -> FloatArray:
    rng = deterministic_rng(seed, *parts)
    vector = rng.normal(size=d_model)
    norm = float(np.linalg.norm(vector))
    return (vector / max(norm, 1e-12)).astype(np.float64)


def _family_basis(seed: int, family: str, d_model: int, width: int) -> FloatArray:
    rng = deterministic_rng(seed, "family", family)
    matrix = rng.normal(size=(d_model, width))
    q, _ = np.linalg.qr(matrix)
    return q[:, :width].T.astype(np.float64)


def synthetic_gradient_for_example(
    example: EndpointExample,
    *,
    d_model: int,
    seed: int,
    family_width: int = 4,
) -> FloatArray:
    basis = _family_basis(seed, example.family, d_model, min(family_width, d_model))
    example_rng = deterministic_rng(seed, "example-weights", example.id)
    weights = example_rng.normal(size=basis.shape[0])
    weights = weights / max(float(np.linalg.norm(weights)), 1e-12)
    within_family = weights @ basis
    common = _unit_vector(seed, d_model, "common")
    noise = _unit_vector(seed, d_model, "noise", example.id, example.prompt, example.target)
    gradient = 0.72 * basis[0] + 0.18 * within_family + 0.06 * common + 0.04 * noise
    norm = float(np.linalg.norm(gradient))
    return (gradient / max(norm, 1e-12)).astype(np.float64)


def synthetic_gradients(
    examples: Sequence[EndpointExample],
    *,
    d_model: int,
    seed: int,
) -> FloatArray:
    if not examples:
        return np.zeros((0, d_model), dtype=np.float64)
    return np.vstack(
        [
            synthetic_gradient_for_example(example, d_model=d_model, seed=seed)
            for example in examples
        ]
    ).astype(np.float64)


def synthetic_gradients_by_family(
    examples: Sequence[EndpointExample],
    *,
    d_model: int,
    seed: int,
) -> dict[str, FloatArray]:
    return {
        family: synthetic_gradients(items, d_model=d_model, seed=seed)
        for family, items in sorted(split_by_family(examples).items())
    }


def save_gradient_array(path: Path, array: Any) -> None:
    ensure_dir(path.parent)
    with path.open("wb") as handle:
        pickle.dump(np.asarray(array, dtype=np.float64), handle)


def load_gradient_array(path: Path) -> FloatArray:
    with path.open("rb") as handle:
        value = pickle.load(handle)
    return np.asarray(value, dtype=np.float64)


def save_gradient_metadata(path: Path, rows: Sequence[dict[str, str | int]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def save_gradients_by_family(
    directory: Path,
    gradients_by_family: dict[str, Any],
    examples_by_family: dict[str, list[EndpointExample]],
    *,
    split_name: str,
) -> None:
    ensure_dir(directory)
    for family, gradients in sorted(gradients_by_family.items()):
        save_gradient_array(directory / f"{family}_{split_name}.pt", gradients)
        metadata: list[dict[str, str | int]] = [
            {"row_index": index, "example_id": example.id, "family": family}
            for index, example in enumerate(examples_by_family.get(family, []))
        ]
        save_gradient_metadata(directory / f"{family}_{split_name}.jsonl", metadata)
