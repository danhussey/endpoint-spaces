from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from endpoint_spaces.gradients import load_gradient_array  # noqa: E402
from endpoint_spaces.metrics import write_csv  # noqa: E402
from endpoint_spaces.spaces import fit_subspace, projection_energy_fraction  # noqa: E402
from endpoint_spaces.utils import ensure_dir  # noqa: E402


def parse_ranks(raw: str) -> list[int]:
    ranks = sorted({int(item.strip()) for item in raw.split(",") if item.strip()})
    if not ranks or any(rank <= 0 for rank in ranks):
        raise argparse.ArgumentTypeError("ranks must be positive integers")
    return ranks


def load_gradients(run_dir: Path, split: str) -> dict[str, np.ndarray]:
    suffix = f"_{split}.pt"
    paths = sorted((run_dir / "gradients").glob(f"*{suffix}"))
    if not paths:
        raise RuntimeError(f"no {split} gradient files found under {run_dir / 'gradients'}")
    return {path.name.removesuffix(suffix): load_gradient_array(path) for path in paths}


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float, float]:
    if values.ndim != 1 or values.size == 0:
        raise ValueError("values must be a non-empty 1D array")
    rng = np.random.default_rng(seed)
    means = np.empty(n_bootstrap, dtype=np.float64)
    for index in range(n_bootstrap):
        sample = rng.choice(values, size=values.size, replace=True)
        means[index] = float(np.mean(sample))
    return (
        float(np.mean(values)),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def bootstrap_rows(
    train_gradients: dict[str, np.ndarray],
    test_gradients: dict[str, np.ndarray],
    *,
    ranks: list[int],
    n_bootstrap: int,
    seed: int,
) -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    for rank in ranks:
        for family in sorted(train_gradients):
            subspace = fit_subspace(
                train_gradients[family],
                rank,
                name=family,
                source_family=family,
            )
            values = np.array(
                [
                    projection_energy_fraction(gradient, subspace)
                    for gradient in test_gradients[family]
                ],
                dtype=np.float64,
            )
            mean, lower, upper = bootstrap_mean_ci(
                values,
                n_bootstrap=n_bootstrap,
                seed=seed + rank * 10_000 + sum(ord(char) for char in family),
            )
            rows.append(
                {
                    "rank": rank,
                    "family": family,
                    "mean_self_projection_energy": mean,
                    "ci_lower_95": lower,
                    "ci_upper_95": upper,
                    "n_examples": int(values.size),
                    "n_bootstrap": n_bootstrap,
                }
            )
    return rows


def write_markdown(rows: list[dict[str, str | int | float]], path: Path) -> None:
    lines = [
        "# Bootstrap Confidence Intervals",
        "",
        "Bootstrap intervals for self-space projection-energy means over held-out examples.",
        "",
        "| rank | family | mean | 95% CI | n |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["rank"]),
                    str(row["family"]),
                    f"{float(row['mean_self_projection_energy']):.3f}",
                    f"[{float(row['ci_lower_95']):.3f}, {float(row['ci_upper_95']):.3f}]",
                    str(row["n_examples"]),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bootstrap self-space projection-energy confidence intervals."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--ranks", type=parse_ranks, default=parse_ranks("1,8"))
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    train_gradients = load_gradients(run_dir, "train")
    test_gradients = load_gradients(run_dir, "test")
    rows = bootstrap_rows(
        train_gradients,
        test_gradients,
        ranks=args.ranks,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    metrics_dir = ensure_dir(run_dir / "metrics")
    write_csv(metrics_dir / "bootstrap_self_energy.csv", rows)
    write_markdown(rows, run_dir / "bootstrap_self_energy.md")
    print(metrics_dir / "bootstrap_self_energy.csv")


if __name__ == "__main__":
    main()
