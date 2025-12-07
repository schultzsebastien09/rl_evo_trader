import numpy as np
import random

class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha):
        self.cap = capacity
        self.alpha = alpha
        self.pos = 0
        self.full = False
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.buffer = []

    def push(self, sample):
        max_prio = self.priorities.max() if self.buffer else 1.0

        if self.full:
            self.buffer[self.pos] = sample
        else:
            self.buffer.append(sample)

        self.priorities[self.pos] = max_prio

        self.pos = (self.pos + 1) % self.cap
        self.full = self.full or (self.pos == 0)

    def sample(self, batch_size, beta):
        if self.full:
            prios = self.priorities
        else:
            prios = self.priorities[:self.pos]

        probs = prios ** self.alpha
        probs /= probs.sum()

        idx = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[i] for i in idx]

        weights = (len(self.buffer) * probs[idx]) ** -beta
        weights /= weights.max()

        return samples, idx, weights.astype(np.float32)

    def update(self, idx, prios):
        self.priorities[idx] = prios
