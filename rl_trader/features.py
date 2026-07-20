"""Feature engineering: turn raw OHLCV bars into stationary model inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_1",
    "ret_5",
    "ret_20",
    "rsi_14",
    "macd",
    "macd_signal",
    "bb_pct",
    "atr_14",
    "vol_z",
]


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return (100 - 100 / (1 + rs)) / 100.0  # scaled to [0, 1]


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return (tr.rolling(period).mean() / close).fillna(0.0)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a stationary feature matrix aligned with the price series.

    Returns a frame containing the raw ``close`` (for the environment's P&L)
    plus the columns in :data:`FEATURE_COLUMNS`. Warm-up rows are dropped.
    """
    close = df["close"]
    out = pd.DataFrame(index=df.index)
    out["close"] = close

    out["ret_1"] = close.pct_change(1)
    out["ret_5"] = close.pct_change(5)
    out["ret_20"] = close.pct_change(20)

    out["rsi_14"] = _rsi(close, 14)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = (ema12 - ema26) / close
    out["macd"] = macd
    out["macd_signal"] = macd.ewm(span=9, adjust=False).mean()

    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    out["bb_pct"] = (close - ma20) / (2 * std20 + 1e-9)

    out["atr_14"] = _atr(df, 14)

    vol = df["volume"]
    vol_mean = vol.rolling(20).mean()
    vol_std = vol.rolling(20).std()
    out["vol_z"] = ((vol - vol_mean) / (vol_std + 1e-9)).clip(-5, 5)

    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    return out
