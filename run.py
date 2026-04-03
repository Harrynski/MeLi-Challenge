from __future__ import annotations

import argparse

from src.pipeline import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run personalized 5-slot recommender pipeline")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    args = parser.parse_args()

    run(args.config)


if __name__ == "__main__":
    main()
