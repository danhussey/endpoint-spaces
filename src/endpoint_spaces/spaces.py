from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from endpoint_spaces.utils import ensure_dir

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Subspace:
    name: str
    basis: FloatArray
    singular_values: FloatArray
    source_family: str
    rank: int
    layer: int
    model_name: str


def to_numpy(value: Any) -> FloatArray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _row_normalize(gradients: FloatArray) -> FloatArray:
    norms = np.linalg.norm(gradients, axis=1, keepdims=True)
    return gradients / np.clip(norms, 1e-12, None)


def _complete_orthonormal_rows(basis: FloatArray, rank: int, d_model: int) -> FloatArray:
    rows = [row.astype(np.float64) for row in basis]
    for index in range(d_model):
        if len(rows) >= rank:
            break
        candidate = np.zeros(d_model, dtype=np.float64)
        candidate[index] = 1.0
        for row in rows:
            candidate = candidate - float(candidate @ row) * row
        norm = float(np.linalg.norm(candidate))
        if norm > 1e-9:
            rows.append(candidate / norm)
    if len(rows) < rank:
        raise ValueError("could not complete orthonormal basis")
    return np.vstack(rows[:rank])


def fit_subspace(
    gradients: Any,
    rank: int,
    *,
    normalize_rows: bool = True,
    name: str = "subspace",
    source_family: str = "unknown",
    layer: int = 0,
    model_name: str = "unknown",
) -> Subspace:
    matrix = to_numpy(gradients)
    if matrix.ndim != 2:
        raise ValueError("gradients must have shape [n_examples, d_model]")
    if rank <= 0:
        raise ValueError("rank must be positive")
    if rank > matrix.shape[1]:
        raise ValueError("rank cannot exceed d_model")

    fit_matrix = _row_normalize(matrix) if normalize_rows else matrix
    _, singular_values, vh = np.linalg.svd(fit_matrix, full_matrices=False)
    basis = _complete_orthonormal_rows(vh[: min(rank, vh.shape[0])], rank, matrix.shape[1])
    padded_singular_values = np.zeros(rank, dtype=np.float64)
    kept = min(rank, singular_values.shape[0])
    padded_singular_values[:kept] = singular_values[:kept]
    return Subspace(
        name=name,
        basis=basis,
        singular_values=padded_singular_values,
        source_family=source_family,
        rank=rank,
        layer=layer,
        model_name=model_name,
    )


def project(vector: Any, subspace: Subspace) -> FloatArray:
    array = to_numpy(vector)
    if array.ndim == 1:
        return (array @ subspace.basis.T) @ subspace.basis
    if array.ndim == 2:
        return (array @ subspace.basis.T) @ subspace.basis
    raise ValueError("vector must have shape [d_model] or [n_examples, d_model]")


def projection_energy_fraction(vector: Any, subspace: Subspace) -> float:
    array = to_numpy(vector)
    projected = project(array, subspace)
    denom = float(np.sum(array * array))
    if denom <= 1e-12:
        return 0.0
    value = float(np.sum(projected * projected) / denom)
    return max(0.0, min(1.0, value))


def random_subspace(
    d_model: int,
    rank: int,
    seed: int,
    *,
    name: str = "random",
    layer: int = 0,
    model_name: str = "random",
) -> Subspace:
    if rank <= 0 or rank > d_model:
        raise ValueError("rank must be in [1, d_model]")
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(d_model, rank))
    q, _ = np.linalg.qr(matrix)
    return Subspace(
        name=name,
        basis=q[:, :rank].T.astype(np.float64),
        singular_values=np.zeros(rank, dtype=np.float64),
        source_family="random",
        rank=rank,
        layer=layer,
        model_name=model_name,
    )


def save_subspace(subspace: Subspace, directory: Path) -> None:
    ensure_dir(directory)
    payload = {
        "name": subspace.name,
        "basis": subspace.basis,
        "singular_values": subspace.singular_values,
        "source_family": subspace.source_family,
        "rank": subspace.rank,
        "layer": subspace.layer,
        "model_name": subspace.model_name,
    }
    with (directory / f"{subspace.name}.pt").open("wb") as handle:
        pickle.dump(payload, handle)
    metadata = {
        "name": subspace.name,
        "source_family": subspace.source_family,
        "rank": subspace.rank,
        "layer": subspace.layer,
        "model_name": subspace.model_name,
        "singular_values": subspace.singular_values.tolist(),
    }
    (directory / f"{subspace.name}.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_subspace(path: Path) -> Subspace:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"invalid subspace payload in {path}")
    return Subspace(
        name=str(payload["name"]),
        basis=to_numpy(payload["basis"]),
        singular_values=to_numpy(payload["singular_values"]),
        source_family=str(payload["source_family"]),
        rank=int(payload["rank"]),
        layer=int(payload["layer"]),
        model_name=str(payload["model_name"]),
    )
