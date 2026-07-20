"""Thin wrapper around a Stable-Baselines3 PPO agent."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from .env import TradingEnv


def make_env(features, cfg):
    return DummyVecEnv([lambda: TradingEnv(features, cfg)])


def _tensorboard_log(path):
    """Return the log dir only if tensorboard is importable, else None."""
    if not path:
        return None
    try:
        import tensorboard  # noqa: F401
    except ImportError:
        return None
    return path


def build_agent(features, cfg) -> PPO:
    a = cfg["agent"]
    env = make_env(features, cfg)
    return PPO(
        a["policy"],
        env,
        learning_rate=a["learning_rate"],
        n_steps=a["n_steps"],
        batch_size=a["batch_size"],
        gamma=a["gamma"],
        gae_lambda=a["gae_lambda"],
        ent_coef=a["ent_coef"],
        seed=a["seed"],
        tensorboard_log=_tensorboard_log(a.get("tensorboard_log")),
        verbose=1,
    )


def save_agent(model: PPO, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    model.save(path)


def load_agent(path: str) -> PPO:
    return PPO.load(path)


def predict_position(model: PPO, observation: np.ndarray) -> float:
    """Return the agent's target allocation in [-1, 1] for one observation."""
    action, _ = model.predict(observation, deterministic=True)
    return float(np.clip(action[0], -1.0, 1.0))
