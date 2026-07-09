from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from endpoint_spaces.specs import write_default_endpoint_specs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the default endpoint spec JSONL files.")
    parser.add_argument("--spec-dir", default=str(ROOT / "data" / "endpoint_specs"))
    args = parser.parse_args()
    for path in write_default_endpoint_specs(Path(args.spec_dir)):
        print(path)


if __name__ == "__main__":
    main()
