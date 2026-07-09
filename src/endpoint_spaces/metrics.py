from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from endpoint_spaces.spaces import Subspace, projection_energy_fraction, to_numpy
from endpoint_spaces.utils import ensure_dir

MetricRow = dict[str, str | int | float]


def standard_error(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def compute_projection_energy_matrix(
    test_gradients_by_family: dict[str, Any],
    subspaces: dict[str, Subspace],
) -> list[MetricRow]:
    rows: list[MetricRow] = []
    for test_family in sorted(test_gradients_by_family):
        gradients = to_numpy(test_gradients_by_family[test_family])
        for subspace_name in sorted(subspaces):
            subspace = subspaces[subspace_name]
            values = [projection_energy_fraction(row, subspace) for row in gradients]
            rows.append(
                {
                    "test_family": test_family,
                    "subspace": subspace_name,
                    "subspace_family": subspace.source_family,
                    "mean_projection_energy": float(np.mean(values)) if values else 0.0,
                    "median_projection_energy": float(np.median(values)) if values else 0.0,
                    "standard_error": standard_error(values),
                    "n_examples": len(values),
                    "random_baseline_ratio": 0.0,
                }
            )
    return add_random_baseline_ratios(rows)


def add_random_baseline_ratios(rows: list[MetricRow]) -> list[MetricRow]:
    random_by_family: dict[str, float] = {}
    for row in rows:
        if row["subspace_family"] == "random":
            random_by_family[str(row["test_family"])] = float(row["mean_projection_energy"])
    updated: list[MetricRow] = []
    for row in rows:
        copied = dict(row)
        random_value = random_by_family.get(str(row["test_family"]), 0.0)
        if random_value > 1e-12:
            copied["random_baseline_ratio"] = float(row["mean_projection_energy"]) / random_value
        updated.append(copied)
    return updated


def compute_diagonal_advantage(rows: list[MetricRow]) -> list[MetricRow]:
    families = sorted({str(row["test_family"]) for row in rows})
    advantages: list[MetricRow] = []
    for family in families:
        family_rows = [
            row
            for row in rows
            if row["test_family"] == family and row["subspace_family"] != "random"
        ]
        self_values = [
            float(row["mean_projection_energy"])
            for row in family_rows
            if row["subspace_family"] == family
        ]
        other_values = [
            float(row["mean_projection_energy"])
            for row in family_rows
            if row["subspace_family"] != family
        ]
        self_value = self_values[0] if self_values else 0.0
        other_mean = float(np.mean(other_values)) if other_values else 0.0
        advantages.append(
            {
                "family": family,
                "self_projection_energy": self_value,
                "other_non_random_mean": other_mean,
                "self_space_advantage": self_value - other_mean,
            }
        )
    return advantages


def write_csv(path: Path, rows: list[MetricRow]) -> None:
    ensure_dir(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[MetricRow]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows: list[MetricRow] = []
        for row in reader:
            parsed: MetricRow = {}
            for key, value in row.items():
                if value is None:
                    parsed[key] = ""
                    continue
                try:
                    parsed[key] = int(value)
                    continue
                except ValueError:
                    pass
                try:
                    parsed[key] = float(value)
                    continue
                except ValueError:
                    parsed[key] = value
            rows.append(parsed)
        return rows
