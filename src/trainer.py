import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class Trainer:
    def __init__(self, model, cfg):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device)

        self.lr = cfg["training"]["lr"]
        self.gamma = cfg["training"]["gamma"]
        self.quantiles = cfg["model"]["quantiles"]

        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        # base quantile indexes: [0, 1, ..., N-1] used to form tau
        self.n = torch.arange(self.quantiles, dtype=torch.float32).view(1, -1)

    def quantile_loss(self, pred, target, weights):
        """
        pred:   [B, N]  predicted quantiles for chosen action
        target: [B, N]  target quantiles
        weights: [B]    importance weights from PER
        """
        # ensure tau on same device
        tau = ((self.n.to(pred.device) + 0.5) / self.quantiles)  # [1, N]

        diff = target - pred  # [B, N]

        # indicator for whether diff < 0
        indicator = (diff.detach() < 0).float()  # [B, N]

        # QR-DQN pinball loss
        loss = torch.abs(tau - indicator) * diff  # [B, N]

        # mean over quantile dimension -> [B]
        per_sample_loss = loss.mean(dim=1)

        # apply importance weights and mean over batch
        return (weights * per_sample_loss).mean()

    def train_step(self, batch, weights):
        """
        batch is a tuple/list: (obs, action, reward, next_obs, done)
        obs:       list/array of shape [B, T, F]
        action:    list/array of shape [B]
        reward:    list/array of shape [B]
        next_obs:  list/array of shape [B, T, F]
        done:      list/array of shape [B]
        """
        obs, action, reward, next_obs, done = batch

        # to numpy
        obs = np.array(obs, dtype=np.float32)
        next_obs = np.array(next_obs, dtype=np.float32)
        action = np.array(action, dtype=np.int64)
        reward = np.array(reward, dtype=np.float32)
        done = np.array(done, dtype=np.float32)

        # to tensors
        obs = torch.tensor(obs, dtype=torch.float32, device=self.device)          # [B, T, F]
        next_obs = torch.tensor(next_obs, dtype=torch.float32, device=self.device)
        action = torch.tensor(action, dtype=torch.long, device=self.device)       # [B]
        reward = torch.tensor(reward, dtype=torch.float32, device=self.device)    # [B]
        done = torch.tensor(done, dtype=torch.float32, device=self.device)        # [B]
        weights = torch.tensor(weights, dtype=torch.float32, device=self.device)  # [B]

        # -----------------------------
        # Q(s, a) for chosen action
        # -----------------------------
        # model output: [B, 2, N] (2 actions: FLAT, LONG)
        q_all = self.model(obs)  # [B, 2, N]

        # index by action -> [B, N]
        q = q_all[torch.arange(len(action), device=self.device), action]

        # -----------------------------
        # Target distribution
        # -----------------------------
        with torch.no_grad():
            # next_q_all: [B, 2, N]
            next_q_all = self.model(next_obs)

            # greedy action by expectation over quantiles
            next_q_mean = next_q_all.mean(dim=2)  # [B, 2]
            next_action = next_q_mean.argmax(dim=1)  # [B]

            # choose quantiles for that action -> [B, N]
            next_q = next_q_all[torch.arange(len(next_action), device=self.device), next_action]

            # Bellman target: r + gamma * (1 - done) * next_quantiles
            target = reward.unsqueeze(1) + (1.0 - done.unsqueeze(1)) * self.gamma * next_q  # [B, N]

        # -----------------------------
        # Quantile regression loss
        # -----------------------------
        loss = self.quantile_loss(q, target, weights)

        # -----------------------------
        # Backprop
        # -----------------------------
        self.optimizer.zero_grad()
        loss.backward()
        # optional: clip grads
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
        self.optimizer.step()

        return float(loss.item())
