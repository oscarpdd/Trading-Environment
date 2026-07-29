# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**TradeStockAgent** is a reinforcement learning framework for training trading agents on multi-company stock data. The system implements a two-phase training pipeline:

1. **Encoding Phase**: Pretrain a shared asset encoder (tokenizer) that learns to predict latent states across multiple stocks
2. **RL Phase**: Train an asset-agnostic actor-critic policy that scales dynamically with the number of companies

The core innovation is that the RL policy's parameter count does not grow with the number of stocks—actions and observations are normalized across a configurable asset universe.

## Architecture

### Core Modules

- **`core/environment.py`** — Gymnasium-compatible trading environment with multi-asset portfolio simulation, position management, transaction fees, and reward computation
- **`core/bank_account.py`** — Wallet state management (cash, inventory tracking per company)
- **`core/datasets.py`** — Yahoo Finance data loading, normalization, and train/val/test split management
- **`agents/deep_agent.py`** — DeepAgent wraps the actor-critic model, manages history buffers, optimizer config with selective weight decay
- **`agents/base_agent.py`** — Abstract base class for agent interface
- **`models/architectures.py`** — Core neural network building blocks:
  - `AssetTokenBackbone` — Shared feature extractor (asset encoder, temporal transformer, context layer)
  - `AssetEncoderPretrainer` — Wrapper for encoding phase; adds reconstruction decoder
  - `ActorCritic` — Policy & value network for RL phase; uses shared backbone + heads
  - `build_mlp()` — Standard MLP factory with layer norm, dropout, configurable activation

- **`training/autoencoder_trainer.py`** — Handles encoding phase: tokenized latent prediction + auxiliary reconstruction loss
- **`training/rl_trainer.py`** — Handles RL phase: PPO training with vectorized environments, encoder checkpoint loading, TensorBoard logging

### Data Flow

```
Yahoo Finance Data
    ↓
EnvDataset (load, normalize, split)
    ↓
TradingEnv (step-by-step interaction)
    ↓
AssetTokenBackbone (shared encoder)
    ├─ [Encoding Phase] → AssetEncoderPretrainer → checkpoint
    └─ [RL Phase] → ActorCritic → DeepAgent → RLTrainer
```

## RL Policy Layout

The action space is **`(2 * num_companies + 1,)`** with structure:
```
[sell_signal_1, ..., sell_signal_N, buy_score_1, ..., buy_score_N, buy_budget]
```

Execution order in environment:
1. **Sell**: Positions where `sell_signal > policy.sell_threshold` are liquidated
2. **Hold**: Companies without sell or buy signals are skipped
3. **Buy**: Remaining cash is distributed top-p ranked by `buy_score`, executed highest-score-first

This layout enables the policy to remain agnostic to portfolio size.

## Configuration

Two JSON config files control the pipeline:

- **`config/encoding_config.json`** — Encoding phase hyperparameters, dataset config, model architecture (decoder + auxiliary losses)
- **`config/reinforcement_config.json`** — RL phase hyperparameters, environment params, policy thresholds, vectorized env setup

Key sections:
- `dataset.companies` — List of stock symbols to trade (e.g., `["TSLA", "AAPL", "MSFT"]`)
- `dataset.dates` — Train/val/test date ranges
- `models.le_world_model` — Shared backbone architecture (embed_dim, num_heads, num_layers, history_len)
- `environment` — Portfolio settings (initial_money, transaction_fee, reward scaling, penalties)
- `policy` — Execution thresholds (sell_threshold, top_buy_fraction, buy_temperature)
- `training` — Optimizer config (learning_rate, weight_decay), episode counts, checkpoint paths

## Development Workflow

### Setup

```powershell
# Activate virtual environment (isolated from global Python)
.\.venv\Scripts\Activate.ps1

# Install dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Training

```powershell
# Encoding phase (pretrain asset encoder)
.\.venv\Scripts\python.exe main.py --mode encoding

# RL phase (train policy with pretrained encoder)
.\.venv\Scripts\python.exe main.py --mode rl

# With custom config
.\.venv\Scripts\python.exe main.py --mode rl --config config/custom_config.json
```

### Testing

```powershell
# Run all tests
.\.venv\Scripts\python.exe -m pytest tests/

# Run single test file
.\.venv\Scripts\python.exe -m pytest tests/test_asset_agnostic_policy.py

# Run with verbose output
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

### Monitoring Training

RL training logs to TensorBoard (see config `training.rl.save_path/logs`):

```powershell
# Launch TensorBoard
tensorboard --logdir=checkpoints/rl/logs

# Visit http://localhost:6006
```

## Checkpoints

- **Encoding**: `checkpoints/autoencoder/best_encoder.pt` — Pretrained shared backbone
- **RL**: `checkpoints/rl/ppo_agent_<step>.pt` — Policy checkpoints (step-indexed)
- **Data Cache**: `checkpoints/data/` — Yahoo Finance pickle caches

The RL trainer auto-detects a compatible encoder checkpoint and loads it if available; set `training.rl.require_pretrained_encoder: true` to enforce it.

## Key Design Patterns

### Asset-Agnostic Scaling

The policy outputs are indexed by company (action_dim = 2N+1). Shared parameters (backbone, heads) remain constant as companies vary. Test with different company lists to verify compositionality—the test suite includes configs with 2, 5, and 10 companies.

### Selective Weight Decay

Both `DeepAgent` and `AutoEncoderTrainer` apply weight decay only to main weights, excluding biases and LayerNorm parameters. This follows modern ML practice (AdamW-style).

### History Buffers

`DeepAgent.history_buffer` and `action_history` maintain recent observations/actions per environment. Cleared at episode resets. Adjust `history_len` in config to trade memory vs. temporal receptive field.

### Vectorized Environments

`RLTrainer` uses `SubprocVecEnv` to parallelize episode rollouts. Number of parallel envs set in config under `training.rl.n_envs`. Each subprocess runs an independent environment instance.

## Common Issues & Debugging

- **Encoder checkpoint mismatch**: If the RL config's architecture differs from the saved encoder (e.g., embed_dim, num_layers), the loader will raise an error. Verify config values match the checkpoint's training config.
- **CUDA OOM**: Reduce `n_envs`, `history_len`, or `embed_dim` if memory-constrained.
- **Data loading slow**: Yahoo Finance downloads cache in `checkpoints/data/`. Delete pickles to force refresh.
- **Test failures on environment reset**: Ensure config dataset dates cover train/val/test splits; short date ranges cause "insufficient data" exceptions.

## Tech Stack

- **Framework**: PyTorch (models) + Gymnasium (RL environment) + Stable-Baselines3 (utilities)
- **Data**: yfinance (Yahoo Finance), pandas, numpy
- **Logging**: TensorBoard
- **Testing**: pytest
- **Environment**: Local `.venv` (no global Python dependencies)
