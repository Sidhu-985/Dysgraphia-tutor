"""Double DQN (van Hasselt, Guez & Silver, AAAI 2016: target uses online argmax, target-net evaluation) with proportional PER.
Architecture unchanged from the project design: 12 -> 128 -> 64 -> 10. Changes vs the original agent are listed in docs/INTERFACE_AND_CODE_CHANGES.md.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .replay import PrioritizedReplay


class QNet(nn.Module):
    def __init__(self, d=12, k=10):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, k))

    def forward(self, x):
        return self.net(x)


class DDQN:
    def __init__(self, seed_rngs: dict, d=12, k=10, lr=1e-3, gamma=0.95, capacity=100_000, target_sync=200, alpha=0.6, zeta=0.0,
                 per=True, double=True, huber=True):
        torch.manual_seed(int(seed_rngs["init"].integers(0, 2**31 - 1)))
        self.k, self.gamma, self.sync, self.double, self.huber = k, gamma, target_sync, double, huber
        self.explore_rng = seed_rngs["explore"]
        self.on, self.tg = QNet(d, k), QNet(d, k)
        self.tg.load_state_dict(self.on.state_dict()); self.tg.eval()
        self.opt = torch.optim.Adam(self.on.parameters(), lr=lr)
        self.buf = PrioritizedReplay(capacity, d, alpha=alpha, zeta=zeta, rng=seed_rngs["buffer"], uniform=not per)
        self.steps = 0

    def act(self, obs: np.ndarray, eps: float) -> np.ndarray:
        with torch.no_grad():
            a = self.on(torch.as_tensor(obs, dtype=torch.float32)).argmax(1).numpy()
        rnd = self.explore_rng.random(len(obs)) < eps
        a[rnd] = self.explore_rng.integers(0, self.k, int(rnd.sum()))
        return a

    def train_step(self, batch=64, beta=0.4):
        if len(self.buf) < batch:
            return None
        (s, a, r, s2, d), idx, w = self.buf.sample(batch, beta)
        s, s2 = torch.as_tensor(s), torch.as_tensor(s2)
        a, r, d, w = (torch.as_tensor(x) for x in (a, r, d, w))
        q = self.on(s).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            if self.double:
                na = self.on(s2).argmax(1, keepdim=True)
                q2 = self.tg(s2).gather(1, na).squeeze(1)
            else:
                q2 = self.tg(s2).max(1).values
            y = r + self.gamma * q2 * (1 - d)
        td = y - q
        el = nn.functional.smooth_l1_loss(q, y, reduction="none") if self.huber else td.pow(2)
        loss = (w * el).mean()
        self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.on.parameters(), 10.0)
        self.opt.step()
        self.buf.update(idx, td.detach().numpy())
        self.steps += 1
        if self.steps % self.sync == 0:
            self.tg.load_state_dict(self.on.state_dict())
        return float(loss.detach())
