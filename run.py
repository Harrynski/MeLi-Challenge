from __future__ import annotations

import argparse

from src.pipeline import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run personalized 5-slot recommender pipeline")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument(
        "--slot1-model",
        choices=["heuristic", "logistic", "catboost"],
        default=None,
        help="Optional override for slot1.model from the config file",
    )
    args = parser.parse_args()

    run(args.config, slot1_model_override=args.slot1_model)


if __name__ == "__main__":
    main()
