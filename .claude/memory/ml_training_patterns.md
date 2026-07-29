---
name: ML Training Patterns & Best Practices
description: Debugging, checkpoint management, and long-training workflows specific to TradeStockAgent
type: feedback
---

# ML Training Patterns for TradeStockAgent

## Checkpoint Workflow

**Why**: Checkpoints prevent loss-of-work and enable incremental improvement. Both phases depend on explicit save locations.

**How to apply**:
- Always specify `save_path` in config (defaults to `checkpoints/encoding/` and `checkpoints/rl/`)
- Best encoder checkpoints saved as `best_encoder.pt` (monitored metric: validation loss)
- RL checkpoints saved step-indexed: `ppo_agent_<step>.pt` for restart capability
- When loading encoder for RL, verify config matches (embed_dim, num_heads, num_layers)

## Long Training Monitoring

**Why**: RL training can run for hours/days; need visibility without blocking.

**How to apply**:
- Launch TensorBoard in a separate terminal: `tensorboard --logdir=checkpoints/rl/logs`
- Monitor key metrics: episode reward, actor/critic loss, entropy, value estimate
- If training diverges (loss → inf, reward → -inf), pause and inspect:
  - Check environment reward scaling (reward_gain, game_over_penalty)
  - Verify policy thresholds (sell_threshold may be too aggressive)
  - Inspect learning rate (may need reduction mid-training)
- Use TensorBoard's scalars plugin to spot overfitting (val reward drops while train reward rises)

## Dataset & Data Caching

**Why**: Yahoo Finance I/O dominates early training. Caching prevents redundant downloads.

**How to apply**:
- First run with `config` downloads and caches to `checkpoints/data/*.pkl`
- Subsequent runs reuse cache unless dates change
- To refresh data: `rm checkpoints/data/Yahoo_*.pkl` (keeps processed cache)
- Verify date ranges in config cover desired periods: 
  - train: 2013-01-01 to 2022-04-21 (long window for encoder)
  - validation: 2022-04-22 to 2025-04-22 (2 years out-of-sample)
  - test: 2025-04-23 to 2026-04-23 (forward-looking, untouched by training)

## Testing During Development

**Why**: Unit tests catch architectural bugs before expensive training runs.

**How to apply**:
- Run `pytest tests/test_asset_agnostic_policy.py` before any config change
- This test validates policy across multiple company counts (2, 5, 10) and ensures:
  - Model parameter count is stable (independent of N companies)
  - Action/observation spaces scale correctly
  - Encoder checkpoint loading works
- If adding new architecture (e.g., attention layers), extend test config with minimal sizes
- Run with `-v` flag to see per-test output

## Hyperparameter Tuning Strategy

**Why**: RL is sensitive to learning rate, entropy decay, advantage scaling. Avoid random search without structure.

**How to apply**:
- Start with defaults in config (lr=1e-4 for RL, weight_decay=1e-4)
- One-variable-at-a-time: change only LR first, measure convergence over 5K steps
- Policy thresholds (sell_threshold, buy_temperature) tune last; they control exploration
- Use TensorBoard to compare runs side-by-side (logdir with multiple subdirs)
- Log best-performing config; update for next phase

## Memory Buffer Management

**Why**: History buffers (`DeepAgent.history_buffer`) accumulate across episodes if not reset properly.

**How to apply**:
- `history_buffer` and `action_history` are allocated once at start, reused per environment
- At episode reset (env.reset()), buffers are zeroed via `DeepAgent.reset_history()`
- If training has intermittent NaN loss, check:
  - Are history buffers being reset between episodes?
  - Is initial buffer state (zeros) causing gradient issues? (unlikely, but check scaling)
  - Are CUDA tensors on correct device after reset?

## Debugging Training Divergence

**Why**: Loss → NaN or policy collapse are common in RL; need systematic diagnosis.

**How to apply**:
1. **Check environment reward**: Manually step env, verify rewards are finite and in expected range
2. **Inspect model outputs**: Run inference on sample batch, check for NaN/Inf in logits
3. **Verify optimizer**: Ensure selective weight decay is applied (params_w_decay includes main weights, params_no_decay excludes bias/norm)
4. **Reduce learning rate** by 10x and retrain 100 steps; if loss stabilizes, LR was too high
5. **Check action scaling**: Policy outputs tanh-scaled to [-1, 1]; ensure environment correctly interprets (sell_signal, buy_score ranges)
6. **Gradient clipping**: Not currently in code; add `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` if loss still diverges

## Encoder Pre-training Tips

**Why**: Encoder quality directly impacts RL performance; poor pre-training wastes RL budget.

**How to apply**:
- Monitor encoding loss over epochs (should decline steadily, then plateau)
- Validation loss should decrease slower than training (normal overfitting)
- If validation loss increases while training loss decreases, raise dropout_rate in config
- Auxiliary reconstruction loss (lambda_reconstruction=0.1) prevents encoder collapse; don't set to 0
- Save `best_encoder.pt` at epoch with lowest validation loss; use that checkpoint for RL

## Troubleshooting Vectorized Environments

**Why**: SubprocVecEnv runs N independent environment copies; subtle issues can arise (state leaks, synchronization).

**How to apply**:
- If one environment crashes, the entire VecEnv hangs (subprocess exception not surfaced)
  - Add try/except in environment step loop with informative logging
  - Kill process and inspect last printed state
- Ensure config environment params are identical across all copies (no hardcoded per-env tweaks)
- If training is slow despite parallelization, check CPU utilization (may be I/O-bound on data loading)
  - Profile with `torch.utils.bottleneck` to identify bottleneck
