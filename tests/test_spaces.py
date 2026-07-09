from __future__ import annotations

import numpy as np

from endpoint_spaces.spaces import (
    fit_subspace,
    project,
    projection_energy_fraction,
    random_subspace,
)


def test_fitted_basis_is_orthonormal() -> None:
    rng = np.random.default_rng(0)
    gradients = rng.normal(size=(10, 6))

    subspace = fit_subspace(gradients, rank=3)

    assert subspace.basis.shape == (3, 6)
    assert np.allclose(subspace.basis @ subspace.basis.T, np.eye(3), atol=1e-7)


def test_projection_shape_and_energy_range() -> None:
    rng = np.random.default_rng(1)
    gradients = rng.normal(size=(8, 5))
    subspace = fit_subspace(gradients, rank=2)
    vector = rng.normal(size=5)

    projected = project(vector, subspace)
    energy = projection_energy_fraction(vector, subspace)

    assert projected.shape == vector.shape
    assert 0.0 <= energy <= 1.0


def test_random_subspace_is_deterministic() -> None:
    first = random_subspace(8, 3, seed=42)
    second = random_subspace(8, 3, seed=42)

    assert np.allclose(first.basis, second.basis)
    assert np.allclose(first.basis @ first.basis.T, np.eye(3), atol=1e-7)


def test_fit_completes_basis_when_rank_exceeds_examples() -> None:
    gradients = np.eye(5)[:2]

    subspace = fit_subspace(gradients, rank=4)

    assert subspace.basis.shape == (4, 5)
    assert np.allclose(subspace.basis @ subspace.basis.T, np.eye(4), atol=1e-7)
