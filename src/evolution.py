import numpy as np
import torch
from src.environment import TradingEnv
from src.model import TransformerQRDQN
from src.replay_buffer import PrioritizedReplayBuffer
from src.trainer import Trainer
from src.utils import binance_ohlcv

class EvolutionManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.styles_per_asset = cfg["styles_per_asset"]
        self.evolve_steps = cfg["evolution_steps"]
        self.assets = cfg["assets"]

        self.population = {a: [] for a in self.assets}
        self.buffers = {a: [] for a in self.assets}

        self._init_population()

    def _init_population(self):
        for a in self.assets:
            df = binance_ohlcv(a, self.cfg["timeframe"], limit=2000)
            env = TradingEnv(df)

            for _ in range(self.styles_per_asset):
                style = {
                    "model": self._create_model(),
                    "trainer": None,
                    "fitness": 0,
                    "steps": 0
                }
                style["trainer"] = Trainer(style["model"], self.cfg)
                self.population[a].append(style)
                self.buffers[a].append(PrioritizedReplayBuffer(
                    self.cfg["replay_buffer"]["capacity"],
                    self.cfg["replay_buffer"]["alpha"]
                ))

    def _create_model(self):
        return TransformerQRDQN(
            input_dim=5, 
            hidden_dim=self.cfg["model"]["hidden_dim"],
            n_heads=self.cfg["model"]["n_heads"],
            n_layers=self.cfg["model"]["n_layers"],
            quantiles=self.cfg["model"]["quantiles"]
        )

    def _mutate(self, style):
        if np.random.rand() < 0.2:
            for p in style["model"].parameters():
                p.data += torch.randn_like(p) * 0.01

    def evolve(self, asset):
        pop = self.population[asset]

        ranked = sorted(pop, key=lambda s: s["fitness"], reverse=True)

        elites = ranked[:int(len(pop)*0.15)]
        cull = ranked[int(len(pop)*0.75):]

        for s in cull:
            parent = np.random.choice(elites)
            child = {
                "model": self._create_model(),
                "trainer": Trainer(self._create_model(), self.cfg),
                "fitness": 0,
                "steps": 0
            }
            self._mutate(child)
            idx = pop.index(s)
            pop[idx] = child

    def train_style(self, asset, idx):
        style = self.population[asset][idx]
        buffer = self.buffers[asset][idx]

        df = binance_ohlcv(asset, self.cfg["timeframe"], limit=2000)
        env = TradingEnv(df)

        obs = env.reset()

        for _ in range(self.evolve_steps):
            state = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            q = style["model"](state).mean(dim=2).detach().numpy()
            action = np.argmax(q)

            next_obs, reward, done, _ = env.step(action)

            buffer.push((obs, action, reward, next_obs, done))
            obs = next_obs

            if len(buffer.buffer) > 100:
                batch, idxs, weights = buffer.sample(self.cfg["training"]["batch_size"], 0.4)
                loss = style["trainer"].train_step(list(zip(*batch)), weights)

            if done:
                obs = env.reset()

        style["fitness"] = env.df.close.iloc[-1] - env.df.close.iloc[0]

    def run_training_loop(self):
        while True:
            for a in self.assets:
                for i in range(self.styles_per_asset):
                    print(f"[{a}] Training style {i}")
                    self.train_style(a, i)

                print(f"[{a}] Evolving population")
                self.evolve(a)
