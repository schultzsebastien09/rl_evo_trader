"""High-level train / backtest orchestration shared by the CLI."""

from __future__ import annotations

import pandas as pd

from .agent import build_agent, load_agent, save_agent
from .backtest import format_metrics, run_backtest
from .config import load_config, load_credentials
from .data import get_bars
from .features import build_features


def load_datasets(cfg: dict):
    """Fetch bars, engineer features, and split into train / test frames."""
    creds = load_credentials()
    bars = get_bars(cfg, creds)
    feats = build_features(bars)
    split = int(len(feats) * cfg["data"]["train_split"])
    return feats.iloc[:split].copy(), feats.iloc[split:].copy()


def train(cfg: dict) -> None:
    train_feats, test_feats = load_datasets(cfg)
    print(f"[train] {len(train_feats)} training bars, {len(test_feats)} test bars.")

    model = build_agent(train_feats, cfg)
    model.learn(total_timesteps=cfg["agent"]["total_timesteps"], progress_bar=True)
    save_agent(model, cfg["agent"]["model_path"])
    print(f"[train] Saved model to {cfg['agent']['model_path']}")

    print("[train] Out-of-sample backtest:")
    result = run_backtest(model, test_feats, cfg)
    print(format_metrics(result["metrics"]))


def backtest(cfg: dict) -> None:
    _, test_feats = load_datasets(cfg)
    model = load_agent(cfg["agent"]["model_path"])
    result = run_backtest(model, test_feats, cfg)
    print("[backtest] Out-of-sample performance:")
    print(format_metrics(result["metrics"]))
