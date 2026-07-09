from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from endpoint_spaces.gradients import load_gradient_array  # noqa: E402
from endpoint_spaces.metrics import (  # noqa: E402
    compute_diagonal_advantage,
    compute_projection_energy_matrix,
    write_csv,
)
from endpoint_spaces.plotting import write_png_rgb  # noqa: E402
from endpoint_spaces.spaces import Subspace, fit_subspace, random_subspace  # noqa: E402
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


def fit_subspaces_for_rank(
    train_gradients: dict[str, np.ndarray],
    *,
    rank: int,
    d_model: int,
    seed: int,
) -> dict[str, Subspace]:
    subspaces: dict[str, Subspace] = {}
    for family, gradients in sorted(train_gradients.items()):
        subspaces[family] = fit_subspace(
            gradients,
            rank,
            name=family,
            source_family=family,
            layer=6,
            model_name="gpt2-small",
        )
    subspaces["random"] = random_subspace(d_model, rank, seed + rank, name="random")
    return subspaces


def rank_sweep_rows(
    train_gradients: dict[str, np.ndarray],
    test_gradients: dict[str, np.ndarray],
    *,
    ranks: list[int],
    seed: int,
) -> list[dict[str, str | int | float]]:
    d_model = int(next(iter(train_gradients.values())).shape[1])
    rows: list[dict[str, str | int | float]] = []
    for rank in ranks:
        subspaces = fit_subspaces_for_rank(
            train_gradients,
            rank=rank,
            d_model=d_model,
            seed=seed,
        )
        projection_rows = compute_projection_energy_matrix(test_gradients, subspaces)
        advantage_rows = compute_diagonal_advantage(projection_rows)
        by_family = {str(row["family"]): row for row in advantage_rows}
        random_by_family = {
            str(row["test_family"]): float(row["mean_projection_energy"])
            for row in projection_rows
            if row["subspace_family"] == "random"
        }
        for family in sorted(by_family):
            advantage = by_family[family]
            self_energy = float(advantage["self_projection_energy"])
            random_energy = random_by_family.get(family, 0.0)
            rows.append(
                {
                    "rank": rank,
                    "family": family,
                    "self_projection_energy": self_energy,
                    "other_non_random_mean": float(advantage["other_non_random_mean"]),
                    "self_space_advantage": float(advantage["self_space_advantage"]),
                    "random_projection_energy": random_energy,
                    "random_baseline_ratio": self_energy / random_energy
                    if random_energy > 1e-12
                    else 0.0,
                }
            )
    return rows


def save_rank_sweep_plot(rows: list[dict[str, str | int | float]], path: Path) -> None:
    try:
        import matplotlib.pyplot as plt

        families = sorted({str(row["family"]) for row in rows})
        fig, ax = plt.subplots(figsize=(8, 5))
        for family in families:
            family_rows = [row for row in rows if row["family"] == family]
            ax.plot(
                [int(row["rank"]) for row in family_rows],
                [float(row["self_projection_energy"]) for row in family_rows],
                marker="o",
                label=family,
            )
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Rank")
        ax.set_ylabel("Self projection energy")
        ax.set_title("Endpoint-space rank sweep")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        ensure_dir(path.parent)
        fig.savefig(path)
        plt.close(fig)
        return
    except ImportError:
        width, height = 1, 1
        write_png_rgb(path, width, height, b"\xff\xff\xff")


def write_markdown_summary(rows: list[dict[str, str | int | float]], path: Path) -> None:
    ranks = sorted({int(row["rank"]) for row in rows})
    families = sorted({str(row["family"]) for row in rows})
    lookup = {
        (int(row["rank"]), str(row["family"])): float(row["self_projection_energy"]) for row in rows
    }
    lines = [
        "# Rank Sweep",
        "",
        "Self-space projection energy by fitted subspace rank.",
        "",
        "| family | " + " | ".join(str(rank) for rank in ranks) + " |",
        "|" + "|".join(["---"] * (len(ranks) + 1)) + "|",
    ]
    for family in families:
        values = [f"{lookup.get((rank, family), 0.0):.3f}" for rank in ranks]
        lines.append("| " + " | ".join([family, *values]) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit rank-k subspaces from an existing run and measure compression curves."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--ranks", type=parse_ranks, default=parse_ranks("1,2,4,8,16,32"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    train_gradients = load_gradients(run_dir, "train")
    test_gradients = load_gradients(run_dir, "test")
    rows = rank_sweep_rows(train_gradients, test_gradients, ranks=args.ranks, seed=args.seed)

    metrics_dir = ensure_dir(run_dir / "metrics")
    figures_dir = ensure_dir(run_dir / "figures")
    write_csv(metrics_dir / "rank_sweep.csv", rows)
    write_markdown_summary(rows, run_dir / "rank_sweep.md")
    save_rank_sweep_plot(rows, figures_dir / "rank_sweep.png")
    print(run_dir / "metrics" / "rank_sweep.csv")


if __name__ == "__main__":
    main()
