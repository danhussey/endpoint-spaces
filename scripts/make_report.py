from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from endpoint_spaces.cli import report_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate reports for an existing run.")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    report_run(Path(args.run_dir))


if __name__ == "__main__":
    main()
