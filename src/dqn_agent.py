"""Deep Q-Network for product recommendation."""

from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buffer.append((s, a, r, s2, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (
            np.array(s, dtype=np.float32),
            np.array(a, dtype=np.int64),
            np.array(r, dtype=np.float32),
            np.array(s2, dtype=np.float32),
            np.array(d, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        lr: float = 1e-3,
        gamma: float = 0.95,
        hidden_dim: int = 128,
        buffer_size: int = 10000,
        device: str | None = None,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.policy = QNetwork(state_dim, n_actions, hidden_dim).to(self.device)
        self.target = QNetwork(state_dim, n_actions, hidden_dim).to(self.device)
        self.target.load_state_dict(self.policy.state_dict())
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)

    def q_values(self, state: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return self.policy(x).cpu().numpy().flatten()

    def select_action(
        self,
        state: np.ndarray,
        epsilon: float,
        allowed: np.ndarray | None = None,
    ) -> int:
        if allowed is None:
            allowed = np.arange(self.n_actions)
        if len(allowed) == 0:
            allowed = np.arange(self.n_actions)

        if random.random() < epsilon:
            return int(random.choice(allowed))

        q = self.q_values(state)
        mask = np.full(self.n_actions, -np.inf)
        mask[allowed] = q[allowed]
        return int(np.argmax(mask))

    def select_slate(
        self,
        state: np.ndarray,
        epsilon: float,
        allowed: np.ndarray | None,
        k: int = 5,
    ) -> list[int]:
        """Top-k products by Q among allowed (explore: k random distinct)."""
        if allowed is None:
            allowed = np.arange(self.n_actions)
        allowed = np.asarray(allowed, dtype=int)
        if len(allowed) == 0:
            allowed = np.arange(self.n_actions)
        k = min(max(1, int(k)), len(allowed))

        if random.random() < epsilon and len(allowed) >= k:
            return [int(x) for x in np.random.choice(allowed, size=k, replace=False)]

        q = self.q_values(state)
        order = np.argsort(-q[allowed])
        return [int(allowed[i]) for i in order[:k]]

    def push_slate_transitions(
        self,
        state: np.ndarray,
        slate: list[int],
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """One shared reward split across k replay tuples."""
        k = max(len(slate), 1)
        r_share = float(reward) / k
        d = float(done)
        for action in slate:
            self.buffer.push(state, int(action), r_share, next_state, d)

    def learn(self, batch_size: int) -> float | None:
        if len(self.buffer) < batch_size:
            return None

        s, a, r, s2, d = self.buffer.sample(batch_size)
        s = torch.tensor(s, device=self.device)
        a = torch.tensor(a, device=self.device).long()
        r = torch.tensor(r, device=self.device)
        s2 = torch.tensor(s2, device=self.device)
        d = torch.tensor(d, device=self.device)

        q_sa = self.policy(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.target(s2).max(1)[0]
            target = r + self.gamma * q_next * (1 - d)

        loss = nn.functional.mse_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def update_target(self):
        self.target.load_state_dict(self.policy.state_dict())
