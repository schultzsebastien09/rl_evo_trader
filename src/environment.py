import numpy as np

class TradingEnv:
    def __init__(self, df):
        self.df = df
        self.n = len(df)
        self.reset()

    def reset(self):
        self.i = 50
        self.position = 0  # 0 flat, 1 long
        self.entry = 0
        return self._obs()

    def step(self, action):
        price = self.df.close.iloc[self.i]

        reward = 0
        done = False

        if self.position == 0:
            if action == 1:  # enter long
                self.position = 1
                self.entry = price
        else:
            if action == 0:  # close
                reward = price - self.entry
                self.position = 0

        self.i += 1
        if self.i >= self.n:
            done = True

        return self._obs(), reward, done, {}

    def _obs(self):
        window = self.df.iloc[self.i-50:self.i]
        return window[["open","high","low","close","volume"]].values
