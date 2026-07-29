"""Logging helpers for reproducible training runs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def get_logger(
    name: str = "trade_stock_agent",
    log_dir: Optional[str] = None,
) -> logging.Logger:
    """Create a console logger and optionally persist logs to a file."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_dir:
        output_dir = Path(log_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(
            output_dir / "training.log",
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def now() -> str:
    """Return a timestamp compatible with legacy callers."""
    import datetime

    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_price(amount: float, decimals: bool = True) -> str:
    """Format a numeric amount as a currency string."""
    return f"${amount:,.2f}" if decimals else f"${int(amount):,}"