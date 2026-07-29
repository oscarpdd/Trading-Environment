"""Command-line out-of-sample evaluation."""

from __future__ import annotations

import argparse

from evaluation.evaluator import Evaluator
from train import load_config


def main() -> None:
    """Evaluate the trained policy and print model/baseline metrics."""
    parser = argparse.ArgumentParser(description="Evaluate PPO out of sample.")
    parser.add_argument("--config", default="config/trading_config.json")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    result = Evaluator(
        config=load_config(args.config),
        model_path=args.model,
    ).evaluate()
    print(f"Split: {result.split}")
    print(f"Agent: {result.metrics}")
    print(f"Buy & Hold: {result.baseline_metrics}")
    print(f"Comparison: {result.comparison}")


if __name__ == "__main__":
    main()