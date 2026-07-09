from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from endpoint_spaces.cli import run_pipeline  # noqa: E402
from endpoint_spaces.config import make_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the model-backed endpoint-spaces experiment.")
    parser.add_argument("--model", default="gpt2-small")
    parser.add_argument("--layer", type=int, default=6)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-per-family", type=int, default=8)
    parser.add_argument("--test-per-family", type=int, default=4)
    args = parser.parse_args()

    config = make_config(
        model_name=args.model,
        layer=args.layer,
        rank=args.rank,
        seed=args.seed,
        device=args.device,
        train_examples_per_family=args.train_per_family,
        test_examples_per_family=args.test_per_family,
    )
    run_dir = run_pipeline(config, repo_root=ROOT)
    print(run_dir)


if __name__ == "__main__":
    main()
