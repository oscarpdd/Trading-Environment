"""Training entry point for the modular PPO pipeline."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from data.fetcher import (
    FEATURE_COLUMNS,
    fetch_market_data,
    normalize_features,
    split_by_date,
)
from training.ppo_trainer import PPOTrainer


def load_config(path: str) -> Dict[str, Any]:
    """Load the shared JSON configuration."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def build_datasets(
    config: Dict[str, Any],
) -> Tuple[Any, Any]:
    """Download data and normalize splits using train-only statistics."""
    data_config = config["data"]
    full_data = fetch_market_data(
        data_config["ticker"],
        data_config["start"],
        data_config["end"],
        interval=data_config.get("interval", "1d"),
    )
    train_raw = split_by_date(
        full_data,
        data_config["train_start"],
        data_config["train_end"],
    )
    train_data, normalizer = normalize_features(train_raw, FEATURE_COLUMNS)
    validation_data = None
    if data_config.get("validation_start") and data_config.get("validation_end"):
        validation_raw = split_by_date(
            full_data,
            data_config["validation_start"],
            data_config["validation_end"],
        )
        validation_data, _ = normalize_features(
            validation_raw,
            FEATURE_COLUMNS,
            normalizer=normalizer,
        )
    return train_data, validation_data


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(config: Dict[str, Any]) -> Path:
    """Build the modular trainer and execute the configured PPO run."""
    set_seed(int(config["training"].get("seed", 42)))
    train_data, validation_data = build_datasets(config)
    trainer = PPOTrainer(config, train_data, validation_data)
    return trainer.train()


def main() -> None:
    """Run training from the command line."""
    parser = argparse.ArgumentParser(description="Train a PPO trading agent.")
    parser.add_argument("--config", default="config/trading_config.json")
    args = parser.parse_args()
    print(f"Best model saved to {train(load_config(args.config))}")


if __name__ == "__main__":
    main()