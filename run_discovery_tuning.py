from __future__ import annotations

import argparse

from run import load_local_env
from src.discovery_tuning import tune_discovery_weights


def main() -> None:
    load_local_env()

    parser = argparse.ArgumentParser(description="Tune discovery weights using temporal forward-chaining validation")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--run-id", default=None, help="Optional explicit run_id for tuning artifacts")
    args = parser.parse_args()

    result = tune_discovery_weights(cfg_path=args.config, run_id=args.run_id)
    print(f"Discovery weight tuning complete. run_id={result['run_id']}")
    print(f"weights={result['weights_path']}")
    print(f"weights_report={result['weights_report_path']}")
    print(f"horizon_report={result['horizon_report_path']}")


if __name__ == "__main__":
    main()
