# TradeStockAgent

Pipeline de Deep Reinforcement Learning para trading de un activo con datos historicos de Yahoo Finance.

## Dependencias

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Entrenamiento

Edita `config/trading_config.json` con ticker, fechas y parametros. Luego ejecuta:

```powershell
.\.venv\Scripts\python.exe train.py --config config/trading_config.json
```

`main.py` es un alias compatible del mismo comando. El mejor checkpoint se guarda en la ruta configurada, por defecto `checkpoints/best_model.pt`.

## Evaluacion

```powershell
.\.venv\Scripts\python.exe evaluate.py --config config/trading_config.json
```

La evaluacion usa el tramo temporal `test_*`, normalizado con estadisticas del entrenamiento, y muestra retorno total, Sharpe anualizado y max drawdown frente a Buy & Hold.

## Arquitectura

- `data/fetcher.py`: descarga Yahoo Finance, genera retornos, SMA 20/50, RSI 14 y volatilidad rolling; normaliza sin leakage.
- `envs/trading_env.py`: entorno Gymnasium long-only con acciones discretas Hold/Buy/Sell, costos, slippage y reward penalizado por drawdown/varianza.
- `agents/mlp_policy.py`: MLP actor-critic PyTorch para PPO.
- `train.py`: PPO compacto, con GAE y clipping.
- `evaluate.py`: inferencia out-of-sample y baseline Buy & Hold.
## Validacion y evaluacion

Las ejecuciones deterministas se centralizan en `evaluation/runner.py`:

```python
from evaluation import Evaluator, Validator

validator_result = Validator(config_path="config/trading_config.json").validate()
evaluator_result = Evaluator(config_path="config/trading_config.json").evaluate()
```

`Validator` usa el split `validation`; `Evaluator` usa `test`. Ambos ajustan la normalizacion con train, calculan retorno total, Sharpe, max drawdown y entregan `equity_curve`, `actions`, `rewards` y `steps`. `Evaluator` incluye ademas la comparacion contra Buy & Hold.
## Training modular

`train.py` solo orquesta configuración, descarga y splits. La lógica de aprendizaje está separada en:

- `training/replay_memory.py`: `ReplayMemory` on-policy para rollouts PPO y cálculo GAE.
- `training/parallel_env.py`: `ParallelTradingEnvs` con backend `sync` o `async`.
- `training/ppo_trainer.py`: `PPOTrainer` para recolección, minibatches, pérdidas, validación y checkpoints.

La configuración usa cuatro entornos vectorizados con backend síncrono por defecto:

```json
"num_envs": 4,
"parallel_backend": "sync"
```

`async` puede activarse en sistemas con permisos para crear procesos worker.
## Graficos en tiempo real

El trainer publica solo una fila agregada por update a un proceso de graficos independiente. Se muestran reward medio, perdida PPO, retorno de validacion y distribucion de acciones sin dibujar dentro del loop de los entornos.

```json
"live_plot": {
  "enabled": true,
  "refresh_seconds": 0.25,
  "output_path": "runs/training/live_training.png"
}
```

La imagen final se guarda al terminar el entrenamiento. Usa `"enabled": false` en servidores sin interfaz grafica.