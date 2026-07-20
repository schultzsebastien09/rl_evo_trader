# RL Trading Bot (Alpaca)

A reinforcement-learning trading bot that learns to trade a US equity on the
[Alpaca](https://alpaca.markets) brokerage API. A **PPO** agent
(Stable-Baselines3) is trained in a custom Gymnasium environment on historical
OHLCV bars, evaluated out-of-sample, and can then paper- or live-trade through
Alpaca.

> ⚠️ **Not financial advice.** Markets are hard and this is a learning project.
> Start on a **paper** account. Only risk money you can afford to lose.

## How it works

```
Alpaca bars ──▶ feature engineering ──▶ Gymnasium env ──▶ PPO agent
                (returns, RSI, MACD,     (reward = log      (learns a target
                 Bollinger, ATR, vol)     equity change)     allocation policy)
                                                                    │
                                          backtest ◀────────────────┤
                                          live/paper trading ◀───────┘
```

- **State** — a rolling window of 9 stationary technical features plus the
  current position.
- **Action** — a continuous target allocation in `[-1, 1]` (long/short a
  fraction of equity), scaled by `max_position`.
- **Reward** — the change in log-equity each bar, net of transaction fees.

Core components live in `rl_trader/`: `data.py` (Alpaca history + synthetic
fallback), `features.py`, `env.py`, `agent.py` (PPO), `backtest.py`,
`live.py`, and `pipeline.py`.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # then paste your Alpaca paper-trading keys
```

Get free paper-trading API keys at <https://app.alpaca.markets>.
Without keys, the pipeline still runs on a deterministic synthetic price
series so you can try the full loop offline.

## Usage

Everything is configured in `config.yaml` (symbol, timeframe, dates, env and
PPO hyperparameters).

```bash
python main.py train       # train PPO, then out-of-sample backtest
python main.py backtest    # re-evaluate the saved model
python main.py trade       # paper/live trade on Alpaca (paper by default)
```

Set `live.paper: false` in `config.yaml` only when you are ready to trade real
money — and you understand the risk.

## Metrics

The backtest reports total return, Sharpe ratio, annualized volatility, and
maximum drawdown on the held-out test split.
