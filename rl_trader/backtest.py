"""Backtesting and performance metrics for a trained agent."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .agent import predict_position
from .env import TradingEnv


def run_backtest(model, features: pd.DataFrame, cfg: dict) -> dict:
    """Roll the agent through the data deterministically and collect equity."""
    env = TradingEnv(features, cfg)
    obs, _ = env.reset()

    equity_curve, positions = [env.equity], []
    done = False
    while not done:
        action = np.array([predict_position(model, obs)], dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        equity_curve.append(info["equity"])
        positions.append(info["position"])
        done = terminated or truncated

    equity = np.array(equity_curve)
    return {
        "equity_curve": equity,
        "positions": np.array(positions),
        "metrics": compute_metrics(equity, cfg),
    }


def compute_metrics(equity: np.ndarray, cfg: dict) -> dict:
    """Standard trading metrics from an equity curve."""
    rets = np.diff(equity) / equity[:-1]
    total_return = equity[-1] / equity[0] - 1.0

    # Annualization factor from the configured timeframe.
    bars_per_year = {
        "1Min": 252 * 390,
        "5Min": 252 * 78,
        "15Min": 252 * 26,
        "1Hour": 252 * 7,
        "1Day": 252,
    }.get(cfg["data"]["timeframe"], 252)

    vol = rets.std() * np.sqrt(bars_per_year) if rets.std() > 0 else 0.0
    sharpe = (rets.mean() / (rets.std() + 1e-9)) * np.sqrt(bars_per_year)

    running_max = np.maximum.accumulate(equity)
    max_dd = float((equity / running_max - 1.0).min())

    return {
        "total_return": float(total_return),
        "annual_volatility": float(vol),
        "sharpe": float(sharpe),
        "max_drawdown": max_dd,
        "final_equity": float(equity[-1]),
    }


def format_metrics(metrics: dict) -> str:
    return (
        f"  Total return   : {metrics['total_return'] * 100:8.2f} %\n"
        f"  Sharpe ratio   : {metrics['sharpe']:8.2f}\n"
        f"  Annual vol     : {metrics['annual_volatility'] * 100:8.2f} %\n"
        f"  Max drawdown   : {metrics['max_drawdown'] * 100:8.2f} %\n"
        f"  Final equity   : {metrics['final_equity']:12.2f}"
    )
