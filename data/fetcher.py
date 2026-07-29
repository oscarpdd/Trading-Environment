"""Yahoo Finance ingestion and leakage-safe technical feature engineering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yfinance as yf


FEATURE_COLUMNS: Tuple[str, ...] = (
    "return_1d",
    "sma_20",
    "sma_50",
    "rsi_14",
    "volatility_20",
)


@dataclass(frozen=True)
class FeatureNormalizer:
    """Mean and standard deviation fitted exclusively on training features."""

    columns: Tuple[str, ...]
    mean: pd.Series
    std: pd.Series


def fetch_market_data(
    ticker: str,
    start: str,
    end: str,
    *,
    interval: str = "1d",
) -> pd.DataFrame:
    """Download OHLCV history and append technical features."""

    # Request adjusted prices and disable parallel downloads for reproducibility.
    raw = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw.empty:
        raise ValueError(
            f"Yahoo Finance returned no data for {ticker!r} between {start} and {end}."
        )

    # Yahoo may return a two-level column index for one-ticker downloads.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw = raw.loc[~raw.index.duplicated(keep="last")].sort_index()
    if "Close" not in raw.columns:
        raise ValueError("Yahoo Finance response is missing the Close column.")
    return add_technical_features(raw)


def add_technical_features(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate returns, moving averages, RSI, and rolling volatility."""
    if "Close" not in data.columns:
        raise ValueError("Technical features require a 'Close' column.")

    frame = data.copy()
    close = frame["Close"].astype(float)
    returns = close.pct_change()
    delta = close.diff()
    gains = delta.clip(lower=0.0).rolling(14, min_periods=14).mean()
    losses = (-delta.clip(upper=0.0)).rolling(14, min_periods=14).mean()
    relative_strength = gains / losses.replace(0.0, np.nan)

    # Fit indicators before dropping the rolling warm-up rows.
    frame["return_1d"] = returns
    frame["sma_20"] = close.rolling(20, min_periods=20).mean() / close - 1.0
    frame["sma_50"] = close.rolling(50, min_periods=50).mean() / close - 1.0
    frame["rsi_14"] = 100.0 - (100.0 / (1.0 + relative_strength))
    frame["volatility_20"] = returns.rolling(20, min_periods=20).std()

    # Use neutral RSI values for flat windows and directional extremes.
    fallback_rsi = pd.Series(
        np.select(
            [
                losses.eq(0.0) & gains.gt(0.0),
                gains.eq(0.0) & losses.gt(0.0),
                gains.eq(0.0) & losses.eq(0.0),
            ],
            [100.0, 0.0, 50.0],
            default=np.nan,
        ),
        index=frame.index,
    )
    frame["rsi_14"] = frame["rsi_14"].fillna(fallback_rsi)

    # Remove warm-up rows created by rolling indicators.
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=list(FEATURE_COLUMNS))
    if len(frame) < 2:
        raise ValueError("Not enough valid rows after feature engineering.")
    return frame


def normalize_features(
    data: pd.DataFrame,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    *,
    normalizer: Optional[FeatureNormalizer] = None,
) -> Tuple[pd.DataFrame, FeatureNormalizer]:
    """Z-score features, fitting only when no normalizer is supplied."""
    columns = tuple(feature_columns)
    missing = set(columns).difference(data.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {sorted(missing)}")

    frame = data.copy()
    if normalizer is None:
        mean = frame.loc[:, columns].mean()
        std = frame.loc[:, columns].std(ddof=0).replace(0.0, 1.0)
        normalizer = FeatureNormalizer(columns=columns, mean=mean, std=std)
    elif normalizer.columns != columns:
        raise ValueError("Feature columns differ from the supplied normalizer.")

    # Reuse training statistics to prevent validation and test leakage.
    frame.loc[:, columns] = (
        frame.loc[:, columns] - normalizer.mean
    ) / normalizer.std
    if not np.isfinite(frame.loc[:, columns].to_numpy(dtype=np.float64)).all():
        raise ValueError("Feature normalization produced non-finite values.")
    return frame, normalizer


def split_by_date(data: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Return an inclusive date slice and validate its minimum length."""
    # Use inclusive slicing for configured date boundaries.
    split = data.loc[pd.Timestamp(start): pd.Timestamp(end)].copy()
    if len(split) < 2:
        raise ValueError(
            f"Date range {start} to {end} contains fewer than two valid rows."
        )
    return split
