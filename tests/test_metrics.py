from __future__ import annotations

import numpy as np
import pytest

from endpoint_spaces.metrics import (
    compute_diagonal_advantage,
    compute_projection_energy_matrix,
    standard_error,
)
from endpoint_spaces.spaces import fit_subspace, random_subspace


def test_cross_task_matrix_has_expected_rows_and_columns() -> None:
    gradients = {
        "a": np.array([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]]),
        "b": np.array([[0.0, 1.0, 0.0], [0.1, 0.9, 0.0]]),
    }
    subspaces = {
        "a": fit_subspace(gradients["a"], rank=1, name="a", source_family="a"),
        "b": fit_subspace(gradients["b"], rank=1, name="b", source_family="b"),
        "random": random_subspace(3, 1, seed=0),
    }

    rows = compute_projection_energy_matrix(gradients, subspaces)

    assert len(rows) == 6
    assert {row["test_family"] for row in rows} == {"a", "b"}
    assert {row["subspace"] for row in rows} == {"a", "b", "random"}


def test_diagonal_advantage_is_computed() -> None:
    rows = [
        {"test_family": "a", "subspace_family": "a", "mean_projection_energy": 0.8},
        {"test_family": "a", "subspace_family": "b", "mean_projection_energy": 0.2},
        {"test_family": "a", "subspace_family": "random", "mean_projection_energy": 0.1},
    ]

    advantage = compute_diagonal_advantage(rows)

    assert advantage[0]["family"] == "a"
    assert advantage[0]["self_space_advantage"] == pytest.approx(0.6)


def test_standard_error_handles_one_example() -> None:
    assert standard_error([0.5]) == 0.0
