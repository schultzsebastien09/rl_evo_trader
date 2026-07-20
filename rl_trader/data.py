"""Historical market data.

Pulls OHLCV bars from Alpaca's Market Data API. If no credentials are
available (e.g. first-time setup or CI), it falls back to a deterministic
geometric-Brownian-motion series so the rest of the pipeline stays runnable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Credentials

_TIMEFRAME_MINUTES = {
    "1Min": 1,
    "5Min": 5,
    "15Min": 15,
    "1Hour": 60,
    "1Day": 60 * 24,
}


def _cache_path(cache_dir: str, symbol: str, timeframe: str, start: str, end: str) -> Path:
    safe = f"{symbol}_{timeframe}_{start}_{end}".replace("/", "-")
    return Path(cache_dir) / f"{safe}.csv"


def _to_alpaca_timeframe(timeframe: str):
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

    mapping = {
        "1Min": TimeFrame(1, TimeFrameUnit.Minute),
        "5Min": TimeFrame(5, TimeFrameUnit.Minute),
        "15Min": TimeFrame(15, TimeFrameUnit.Minute),
        "1Hour": TimeFrame(1, TimeFrameUnit.Hour),
        "1Day": TimeFrame(1, TimeFrameUnit.Day),
    }
    if timeframe not in mapping:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    return mapping[timeframe]


def fetch_alpaca_bars(
    creds: Credentials,
    symbol: str,
    timeframe: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Fetch historical bars from Alpaca and return an OHLCV DataFrame."""
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest

    client = StockHistoricalDataClient(creds.api_key, creds.secret_key)
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=_to_alpaca_timeframe(timeframe),
        start=pd.Timestamp(start, tz="UTC"),
        end=pd.Timestamp(end, tz="UTC"),
    )
    bars = client.get_stock_bars(request).df
    if bars.empty:
        raise RuntimeError(f"Alpaca returned no bars for {symbol}.")
    # Multi-index (symbol, timestamp) -> single symbol frame.
    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.xs(symbol, level="symbol")
    bars = bars[["open", "high", "low", "close", "volume"]].copy()
    bars.index.name = "timestamp"
    return bars


def _synthetic_bars(symbol: str, timeframe: str, start: str, end: str) -> pd.DataFrame:
    """Deterministic GBM price series, used when Alpaca keys are absent."""
    minutes = _TIMEFRAME_MINUTES.get(timeframe, 60)
    idx = pd.date_range(start=start, end=end, freq=f"{minutes}min", tz="UTC")
    # Trading-hours-ish subsample so the series is not gigantic on 1Min bars.
    if len(idx) > 20000:
        idx = idx[:: max(1, len(idx) // 20000)]
    n = len(idx)

    rng = np.random.default_rng(abs(hash(symbol)) % (2**32))
    dt = minutes / (60 * 24 * 252)  # crude annualized step
    mu, sigma = 0.08, 0.2
    shocks = rng.normal((mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), n)
    close = 100.0 * np.exp(np.cumsum(shocks))

    high = close * (1 + np.abs(rng.normal(0, 0.002, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.002, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    volume = rng.integers(1_000, 100_000, n).astype(float)

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=pd.Index(idx, name="timestamp"),
    )


def get_bars(cfg: dict, creds: Credentials, use_cache: bool = True) -> pd.DataFrame:
    """Main entry point: return an OHLCV DataFrame, using cache when possible."""
    d = cfg["data"]
    symbol, timeframe = d["symbol"], d["timeframe"]
    start, end = str(d["start"]), str(d["end"])
    cache = _cache_path(d["cache_dir"], symbol, timeframe, start, end)

    if use_cache and cache.exists():
        return pd.read_csv(cache, index_col="timestamp", parse_dates=["timestamp"])

    if creds.is_set:
        bars = fetch_alpaca_bars(creds, symbol, timeframe, start, end)
    else:
        print(
            "[data] No Alpaca credentials found — generating synthetic prices.\n"
            "       Add keys to .env to train on real market data."
        )
        bars = _synthetic_bars(symbol, timeframe, start, end)

    cache.parent.mkdir(parents=True, exist_ok=True)
    bars.to_csv(cache)
    return bars
