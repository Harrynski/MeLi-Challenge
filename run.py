from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.pipeline import run


def _parse_dotenv_line(line: str) -> tuple[str, str] | None:
    """Parse a simple KEY=VALUE line from a dotenv-style file."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export "):
        stripped = stripped[len("export ") :].strip()
    if "=" not in stripped:
        return None

    key, value = stripped.split("=", 1)
    key = key.strip()
    value = value.strip()
    if not key:
        return None

    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    return key, value


def load_local_env(dotenv_path: str | Path = ".env") -> int:
    """
    Load local env vars from `.env` if present.

    Existing environment variables win over `.env`, so CI/user shell exports are not overwritten.
    Returns the number of variables loaded from the file.
    """
    path = Path(dotenv_path)
    if not path.exists() or not path.is_file():
        return 0

    loaded = 0
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        parsed = _parse_dotenv_line(raw_line)
        if parsed is None:
            continue
        key, value = parsed
        if key in os.environ:
            continue
        os.environ[key] = value
        loaded += 1
    return loaded


def main() -> None:
    load_local_env()

    parser = argparse.ArgumentParser(description="Run personalized 5-slot recommender pipeline")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument(
        "--slot1-model",
        choices=["heuristic", "logistic", "catboost"],
        default=None,
        help="Optional override for slot1.model from the config file",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print timestamped progress logs while the pipeline runs",
    )
    args = parser.parse_args()

    run(args.config, slot1_model_override=args.slot1_model, verbose=bool(args.verbose))


if __name__ == "__main__":
    main()
