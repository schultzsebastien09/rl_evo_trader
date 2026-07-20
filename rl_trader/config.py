"""Configuration loading: YAML file + Alpaca credentials from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"


@dataclass
class Credentials:
    api_key: str
    secret_key: str

    @property
    def is_set(self) -> bool:
        return bool(self.api_key) and bool(self.secret_key)


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load the YAML config as a plain dict."""
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


def load_credentials() -> Credentials:
    """Read Alpaca keys from a .env file / environment variables."""
    load_dotenv(ROOT / ".env")
    return Credentials(
        api_key=os.getenv("ALPACA_API_KEY", ""),
        secret_key=os.getenv("ALPACA_SECRET_KEY", ""),
    )
