from __future__ import annotations

import argparse

from stat_paper_3.alignment import run_alignment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run paper 3 alignment diagnostics.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_alignment(args.config)


if __name__ == "__main__":
    main()
