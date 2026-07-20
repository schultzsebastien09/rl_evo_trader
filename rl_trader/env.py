"""A Gymnasium trading environment for a single asset.

State  : a rolling window of engineered features + the current position.
Action : a continuous target allocation in [-1, 1] (fraction of equity).
         Positive = long, negative = short, 0 = flat. Scaled by ``max_position``.
Reward : change in log-equity each step, minus transaction costs, scaled.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from .features import FEATURE_COLUMNS


class TradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, features: pd.DataFrame, cfg: dict):
        super().__init__()
        env_cfg = cfg["env"]
        self.window_size = int(env_cfg["window_size"])
        self.initial_balance = float(env_cfg["initial_balance"])
        self.fee = float(env_cfg["fee"])
        self.max_position = float(env_cfg["max_position"])
        self.reward_scaling = float(env_cfg["reward_scaling"])

        self.prices = features["close"].to_numpy(dtype=np.float64)
        self.feats = features[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        self.n_steps = len(self.prices)
        if self.n_steps <= self.window_size + 1:
            raise ValueError("Not enough data for the requested window size.")

        n_features = len(FEATURE_COLUMNS)
        obs_dim = self.window_size * n_features + 1  # +1 for current position
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self._reset_state()

    def _reset_state(self) -> None:
        self.t = self.window_size
        self.position = 0.0          # current target allocation in [-1, 1]
        self.equity = self.initial_balance
        self.peak_equity = self.initial_balance
        self.history: list[float] = [self.equity]

    def _observation(self) -> np.ndarray:
        window = self.feats[self.t - self.window_size : self.t].flatten()
        return np.concatenate([window, [np.float32(self.position)]]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_state()
        return self._observation(), {}

    def step(self, action):
        target = float(np.clip(action[0], -1.0, 1.0)) * self.max_position

        # Price move from this bar to the next drives the P&L of our position.
        price_now = self.prices[self.t]
        price_next = self.prices[self.t + 1]
        bar_return = (price_next - price_now) / price_now

        # Cost of rebalancing from the old position to the new target.
        turnover = abs(target - self.position)
        cost = turnover * self.fee

        # Equity update: exposure earns the bar return, minus trading cost.
        gross = self.position * bar_return
        net = gross - cost
        prev_equity = self.equity
        self.equity *= 1.0 + net
        self.equity = max(self.equity, 1e-6)

        self.position = target
        self.t += 1

        # Reward = scaled log-return of equity this step.
        reward = np.log(self.equity / prev_equity) * self.reward_scaling

        self.peak_equity = max(self.peak_equity, self.equity)
        self.history.append(self.equity)

        terminated = self.equity <= 0.2 * self.initial_balance  # blow-up guard
        truncated = self.t >= self.n_steps - 1
        info = {
            "equity": self.equity,
            "position": self.position,
            "drawdown": self.equity / self.peak_equity - 1.0,
        }
        return self._observation(), float(reward), terminated, truncated, info
