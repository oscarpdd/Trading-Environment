from pathlib import Path

import numpy as np
import pandas as pd
import torch

from agents.mlp_policy import MLPActorCritic
from data.fetcher import add_technical_features
from evaluation import Evaluator, Validator


def test_validator_and_evaluator_return_split_outputs() -> None:
    dates = pd.date_range("2020-01-01", periods=120, freq="D")
    prices = 100.0 + np.arange(120, dtype=float) + np.sin(np.arange(120))
    data = add_technical_features(pd.DataFrame({"Close": prices}, index=dates))
    model = MLPActorCritic(8, 3)
    model_path = Path("runs") / "test_runner_model.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "obs_dim": 8,
                "action_dim": 3,
                "hidden_sizes": [128, 128],
                "activation": "leaky_relu",
                "dropout": 0.0,
                "normalization": "layer_norm",
            },
            model_path,
        )
        config = {
            "data": {
                "train_start": "2020-02-20",
                "train_end": "2020-03-20",
                "validation_start": "2020-03-21",
                "validation_end": "2020-04-10",
                "test_start": "2020-04-11",
                "test_end": "2020-04-25",
            },
            "environment": {"initial_cash": 1_000.0},
            "output": {"model_path": str(model_path)},
        }

        validation = Validator(
            config=config,
            model_path=str(model_path),
            data=data,
        ).validate()
        evaluation = Evaluator(
            config=config,
            model_path=str(model_path),
            data=data,
        ).evaluate()

        assert validation.split == "validation"
        assert evaluation.split == "test"
        assert set(validation.metrics) >= {
            "total_return",
            "sharpe_ratio",
            "max_drawdown",
        }
        assert len(validation.equity_curve) == len(validation.steps) + 1
        assert len(evaluation.actions) == len(evaluation.rewards)
        assert "return_delta" in evaluation.comparison
    finally:
        if model_path.exists():
            model_path.unlink()