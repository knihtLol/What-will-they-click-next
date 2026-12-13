"""Dataset acquisition instructions; downloads are deliberately user initiated."""
from __future__ import annotations
import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["retailrocket", "movielens-1m"], required=True)
    parser.add_argument("--destination", type=Path, default=Path("data/raw"))
    parser.parse_args()
    raise SystemExit("No automatic large download is performed. See data/README.md for verified acquisition steps.")


if __name__ == "__main__":
    main()
