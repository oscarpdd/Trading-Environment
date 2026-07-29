"""Validation runner for the temporal validation split."""

from __future__ import annotations

from .runner import Runner, RunnerResult


class Validator(Runner):
    """Run deterministic validation and report model-versus-baseline metrics."""

    def validate(self) -> RunnerResult:
        """Evaluate the trained policy on the configured validation dates."""
        return self.run("validation")