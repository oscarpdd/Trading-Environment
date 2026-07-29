"""Out-of-sample evaluation runner for the temporal test split."""

from __future__ import annotations

from .runner import Runner, RunnerResult


class Evaluator(Runner):
    """Run deterministic out-of-sample evaluation on the test dates."""

    def evaluate(self) -> RunnerResult:
        """Evaluate the trained policy on the configured test dates."""
        return self.run("test")