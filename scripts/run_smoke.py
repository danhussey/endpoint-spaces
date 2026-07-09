from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from endpoint_spaces.cli import run_pipeline  # noqa: E402
from endpoint_spaces.config import make_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a tiny synthetic endpoint-spaces smoke test.")
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-per-family", type=int, default=3)
    parser.add_argument("--test-per-family", type=int, default=2)
    parser.add_argument("--synthetic-d-model", type=int, default=32)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    config = make_config(
        rank=args.rank,
        seed=args.seed,
        output_dir="runs",
        train_examples_per_family=args.train_per_family,
        test_examples_per_family=args.test_per_family,
        synthetic_smoke=True,
        synthetic_d_model=args.synthetic_d_model,
        run_id=args.run_id,
    )
    run_dir = run_pipeline(config, repo_root=ROOT)
    print(run_dir)


if __name__ == "__main__":
    main()
