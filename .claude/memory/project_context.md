---
name: TradeStockAgent Project Context
description: ML/RL trading system overview, architecture, and training pipeline
type: project
---

# TradeStockAgent: Project Context

## Mission

Train asset-agnostic RL agents to trade multiple stocks simultaneously, using a two-phase pipeline:
1. **Encoding**: Pretrain shared feature encoder (asset tokens, temporal context)
2. **RL**: PPO-based policy training with actor-critic heads

The policy scales with company count (parameter-efficient) while maintaining domain-specific market knowledge.

## Architecture

### Core Modules

- **Environment (`core/environment.py`)**: Gymnasium-compatible trading simulator with multi-asset portfolio, transaction fees, position inventory, reward shaping
- **Agent (`agents/deep_agent.py`)**: DeepAgent wraps PyTorch ActorCritic model, manages history buffers, optimizer with selective weight decay
- **Models (`models/architectures.py`)**: 
  - `AssetTokenBackbone`: Shared asset encoder + temporal transformer
  - `AssetEncoderPretrainer`: Encoding phase (latent prediction + aux reconstruction)
  - `ActorCritic`: RL policy (shared backbone + asset-specific heads + global critic)

- **Trainers**: `AutoEncoderTrainer` (encoding) and `RLTrainer` (RL with PPO, vectorized envs)

### Data Flow

```
Yahoo Finance → Dataset (normalize, split) → Env (step) → Backbone (encode) 
  ├─ [Encoding Phase] → Pretrainer → checkpoint (best_encoder.pt)
  └─ [RL Phase] → ActorCritic → DeepAgent → RLTrainer
```

## Key Design Decisions

### Asset-Agnostic Policy

Action space: `[sell_signal_1..N, buy_score_1..N, buy_budget]`

Execution order:
1. Sell positions where `sell_signal > threshold`
2. Hold others
3. Buy top-ranked by `buy_score`, highest-to-lowest

The policy parameters remain constant as company count varies—only output dimensions scale.

### Two-Phase Training

**Why**: Pre-training the encoder on next-latent prediction ensures market-aware embeddings before RL. Auxiliary reconstruction loss preserves OHLCV information that RL alone might ignore.

**Checkpoint Format**: Saved as `rl_compatible_asset_encoder` (shared backbone only, no decoder), directly loadable by `ActorCritic`.

### Selective Weight Decay

- Applies to main weights only; biases and LayerNorm excluded
- Implemented in both `DeepAgent` and `AutoEncoderTrainer`
- Follows modern ML practice (AdamW-style)

## Configuration & Hyperparameters

Two JSON configs in `config/`:
- **encoding_config.json**: Encoder architecture, aux loss weights, dataset dates, training epochs
- **reinforcement_config.json**: Environment rewards, policy thresholds (sell_threshold, buy_temperature), vectorized env count, RL hyperparams

Key sections:
- `dataset.companies`: Stock symbols to trade
- `models.le_world_model.history_len`: Temporal receptive field (default 32 steps)
- `environment.initial_money`: Portfolio starting cash
- `policy`: Execution thresholds (sell_threshold=0.1, etc.)
- `training.rl.n_envs`: Parallel environments (default 4)

## Development Practices

- **Entry point**: `main.py --mode [encoding|rl] --config [path]`
- **Testing**: `pytest tests/` — includes asset-agnostic policy tests (2, 5, 10 company configs)
- **Checkpoints**: `checkpoints/autoencoder/` (encoder) + `checkpoints/rl/` (policy)
- **Logging**: TensorBoard in `checkpoints/rl/logs/`
- **Virtual env**: Always use `.venv` (isolated from global Python)

## Common Pitfalls & Resolutions

- **Encoder mismatch**: RL config architecture must match saved checkpoint (embed_dim, num_layers, etc.)
- **CUDA OOM**: Reduce `n_envs`, `history_len`, or `embed_dim`
- **Slow data loading**: Yahoo Finance pickles cached in `checkpoints/data/`; delete to force refresh
- **Test failures**: Date ranges must cover train/val/test splits in config

## Tech Stack

- **ML Framework**: PyTorch + Gymnasium + Stable-Baselines3 (utilities only)
- **Data**: yfinance, pandas, numpy
- **Logging**: TensorBoard
- **Testing**: pytest
- **Environment**: Python 3.11+, .venv