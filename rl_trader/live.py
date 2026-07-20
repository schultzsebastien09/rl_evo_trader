"""Live / paper trading loop against the Alpaca broker API.

Each cycle: pull the latest bars, rebuild the observation the agent was
trained on, ask the policy for a target allocation, and rebalance the real
position to match. Defaults to Alpaca's paper account.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .agent import load_agent, predict_position
from .config import Credentials, load_credentials
from .env import TradingEnv
from .features import build_features


def _trading_client(creds: Credentials, paper: bool):
    from alpaca.trading.client import TradingClient

    return TradingClient(creds.api_key, creds.secret_key, paper=paper)


def _data_client(creds: Credentials):
    from alpaca.data.historical import StockHistoricalDataClient

    return StockHistoricalDataClient(creds.api_key, creds.secret_key)


def _recent_bars(data_client, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    from alpaca.data.requests import StockBarsRequest

    from .data import _to_alpaca_timeframe

    # Pull a generous lookback so feature warm-up + window are satisfied.
    start = pd.Timestamp.utcnow() - pd.Timedelta(days=90)
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=_to_alpaca_timeframe(timeframe),
        start=start,
    )
    bars = data_client.get_stock_bars(request).df
    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.xs(symbol, level="symbol")
    return bars[["open", "high", "low", "close", "volume"]].tail(limit + 400)


def _current_allocation(trading_client, symbol: str, price: float) -> float:
    """Current position as a fraction of account equity, signed."""
    account = trading_client.get_account()
    equity = float(account.equity)
    try:
        pos = trading_client.get_open_position(symbol)
        market_value = float(pos.market_value)
    except Exception:
        market_value = 0.0
    return market_value / equity if equity > 0 else 0.0


def _rebalance(trading_client, symbol: str, target_alloc: float, price: float) -> None:
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest

    account = trading_client.get_account()
    equity = float(account.equity)
    target_value = target_alloc * equity

    try:
        pos = trading_client.get_open_position(symbol)
        current_value = float(pos.market_value)
    except Exception:
        current_value = 0.0

    delta_value = target_value - current_value
    qty = round(abs(delta_value) / price, 4)
    if qty < 1e-3:
        print("[live] Target reached — no order needed.")
        return

    side = OrderSide.BUY if delta_value > 0 else OrderSide.SELL
    order = MarketOrderRequest(
        symbol=symbol,
        qty=qty,
        side=side,
        time_in_force=TimeInForce.DAY,
    )
    trading_client.submit_order(order)
    print(f"[live] Submitted {side.value} {qty} {symbol} (~${delta_value:,.0f}).")


def run_live(cfg: dict) -> None:
    creds = load_credentials()
    if not creds.is_set:
        raise SystemExit(
            "No Alpaca credentials found. Copy .env.example to .env and add your keys."
        )

    live_cfg = cfg["live"]
    symbol = cfg["data"]["symbol"]
    timeframe = cfg["data"]["timeframe"]
    window = cfg["env"]["window_size"]
    max_position = cfg["env"]["max_position"]

    model = load_agent(cfg["agent"]["model_path"])
    trading_client = _trading_client(creds, paper=live_cfg["paper"])
    data_client = _data_client(creds)

    mode = "PAPER" if live_cfg["paper"] else "LIVE (real money)"
    print(f"[live] Starting {mode} trading of {symbol} on {timeframe} bars.")
    print(f"[live] Polling every {live_cfg['poll_seconds']}s. Ctrl-C to stop.")

    while True:
        try:
            bars = _recent_bars(data_client, symbol, timeframe, window)
            feats = build_features(bars)
            if len(feats) < window:
                print("[live] Not enough data yet, waiting...")
                time.sleep(live_cfg["poll_seconds"])
                continue

            # Reconstruct the exact observation the env produces at the last bar.
            env = TradingEnv(feats, cfg)
            env.reset()
            env.t = len(feats) - 1
            price = float(feats["close"].iloc[-1])
            env.position = _current_allocation(trading_client, symbol, price)
            obs = env._observation()

            target = predict_position(model, obs) * max_position
            print(
                f"[live] {pd.Timestamp.utcnow():%Y-%m-%d %H:%M} "
                f"price={price:.2f} target_alloc={target:+.2f}"
            )
            _rebalance(trading_client, symbol, target, price)

        except KeyboardInterrupt:
            print("\n[live] Stopped by user.")
            break
        except Exception as exc:  # keep the loop alive on transient errors
            print(f"[live] Error: {exc}")

        time.sleep(live_cfg["poll_seconds"])
