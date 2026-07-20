"""Command-line entry point for the RL trading bot.

Usage:
    python main.py train       # train the PPO agent + out-of-sample backtest
    python main.py backtest    # backtest a previously trained model
    python main.py trade       # live/paper trade on Alpaca with the trained model
"""

from __future__ import annotations

import argparse

from rl_trader.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="RL trading bot on the Alpaca API.")
    parser.add_argument(
        "command", choices=["train", "backtest", "trade"], help="action to run"
    )
    parser.add_argument(
        "-c", "--config", default="config.yaml", help="path to config YAML"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "train":
        from rl_trader.pipeline import train

        train(cfg)
    elif args.command == "backtest":
        from rl_trader.pipeline import backtest

        backtest(cfg)
    elif args.command == "trade":
        from rl_trader.live import run_live

        run_live(cfg)


if __name__ == "__main__":
    main()
