import yaml
import ccxt
import pandas as pd
import time

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def binance_ohlcv(symbol, tf, limit=2000):
    ex = ccxt.binance()
    while True:
        try:
            data = ex.fetch_ohlcv(symbol, tf, limit=limit)
            df = pd.DataFrame(data, columns=["ts","open","high","low","close","volume"])
            return df
        except Exception:
            time.sleep(1)
