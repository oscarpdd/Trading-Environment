"""Non-blocking live plots for PPO training metrics."""

from __future__ import annotations

import multiprocessing as mp
import queue
from pathlib import Path
from typing import Any, Dict, Optional


class LiveTrainingPlotter:
    """Publish compact update metrics to a plotting process."""

    def __init__(
        self,
        enabled: bool = False,
        refresh_seconds: float = 0.25,
        output_path: str = "runs/training/live_training.png",
    ) -> None:
        self.enabled = bool(enabled)
        self.output_path = output_path
        self.process: Optional[mp.Process] = None
        self.queue = None
        self.stop_event = None
        if not self.enabled:
            return

        context = mp.get_context("spawn")
        self.queue = context.Queue(maxsize=64)
        self.stop_event = context.Event()
        self.process = context.Process(
            target=_plot_worker,
            args=(
                self.queue,
                self.stop_event,
                float(refresh_seconds),
                output_path,
            ),
            daemon=True,
        )
        self.process.start()

    def publish(self, metrics: Dict[str, Any]) -> None:
        """Send one aggregated update without blocking the trainer."""
        if not self.enabled or self.queue is None:
            return
        try:
            self.queue.put_nowait(dict(metrics))
        except queue.Full:
            # Dropping an old frame is preferable to slowing PPO updates.
            pass

    def close(self) -> None:
        """Stop the plotting process and wait briefly for the final image."""
        if not self.enabled or self.process is None:
            return
        self.stop_event.set()
        self.process.join(timeout=5.0)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.0)


def _plot_worker(
    metrics_queue,
    stop_event,
    refresh_seconds: float,
    output_path: str,
) -> None:
    """Render metrics in an isolated process so PPO remains responsive."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    steps = []
    rewards = []
    losses = []
    validation_returns = []
    action_history = {"hold": [], "buy": [], "sell": []}
    figure, axes = plt.subplots(2, 2, figsize=(12, 7))
    figure.canvas.manager.set_window_title("PPO Training Monitor")
    plt.ion()
    plt.show(block=False)

    while not stop_event.is_set():
        latest = _latest_metric(metrics_queue, refresh_seconds)
        if latest is not None:
            steps.append(latest["steps"])
            rewards.append(latest["reward_mean"])
            losses.append(latest["loss"])
            validation_returns.append(latest["validation_return"])
            for name in action_history:
                action_history[name].append(latest[f"actions_{name}"])
            _render(
                axes,
                steps,
                rewards,
                losses,
                validation_returns,
                action_history,
            )
            figure.canvas.draw_idle()
            figure.canvas.flush_events()
        plt.pause(refresh_seconds)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(figure)


def _latest_metric(metrics_queue, timeout: float) -> Optional[Dict[str, Any]]:
    """Return the newest queued frame and discard stale intermediate frames."""
    try:
        latest = metrics_queue.get(timeout=timeout)
    except queue.Empty:
        return None
    while True:
        try:
            latest = metrics_queue.get_nowait()
        except queue.Empty:
            return latest


def _render(
    axes,
    steps,
    rewards,
    losses,
    validation_returns,
    action_history,
) -> None:
    """Update the four low-cost training charts."""
    reward_axis, loss_axis, validation_axis, action_axis = axes.flat
    reward_axis.clear()
    reward_axis.plot(steps, rewards, color="tab:blue")
    reward_axis.set_title("Mean reward")
    reward_axis.set_xlabel("Environment steps")
    reward_axis.grid(alpha=0.25)

    loss_axis.clear()
    loss_axis.plot(steps, losses, color="tab:red")
    loss_axis.set_title("PPO loss")
    loss_axis.set_xlabel("Environment steps")
    loss_axis.grid(alpha=0.25)

    validation_axis.clear()
    validation_axis.plot(steps, validation_returns, color="tab:green")
    validation_axis.set_title("Validation return")
    validation_axis.set_xlabel("Environment steps")
    validation_axis.grid(alpha=0.25)

    action_axis.clear()
    for name, values in action_history.items():
        action_axis.plot(steps, values, label=name)
    action_axis.set_title("Actions per rollout")
    action_axis.set_xlabel("Environment steps")
    action_axis.legend()
    action_axis.grid(alpha=0.25)