"""LinUCB contextual bandit baseline (ridge per arm on the 12-d observation + bias). Same observation and per-step reward as the DQN agents."""
from __future__ import annotations

import numpy as np

from ..sim.families import N_ACTIONS, OBS_DIM
from .env import ChildSource, RewardCfg, VecTutorEnv
from .train import make_rngs


class LinUCB:
    def __init__(self, d=OBS_DIM + 1, k=N_ACTIONS, alpha=1.0, lam=1.0):
        self.alpha, self.k = alpha, k
        self.A = np.stack([lam * np.eye(d) for _ in range(k)])
        self.b = np.zeros((k, d))

    @staticmethod
    def _x(obs):
        return np.hstack([obs.astype(float), np.ones((len(obs), 1))])

    def scores(self, obs, alpha):
        X = self._x(obs)
        Ainv = np.linalg.inv(self.A)
        theta = np.einsum("kij,kj->ki", Ainv, self.b)
        mean = X @ theta.T
        bonus = np.sqrt(np.maximum(np.einsum("ni,kij,nj->nk", X, Ainv, X), 0.0))
        return mean + alpha * bonus

    def act(self, obs, eps=0.0):
        return np.argmax(self.scores(obs, self.alpha if eps > 0 else 0.0), axis=1)

    def update(self, obs, a, r):
        X = self._x(obs)
        for k in range(self.k):
            m = a == k
            if m.any():
                self.A[k] += X[m].T @ X[m]
                self.b[k] += X[m].T @ r[m]


def train_linucb(source: ChildSource, run_seed: int, theta_ids, total_steps=150_000, n_env=16, T=40, reward: RewardCfg | None = None, alpha=1.0):
    rngs = make_rngs("train", run_seed, "linucb/")
    env = VecTutorEnv(source, n_env, rngs, T, reward, theta_ids)
    bd = LinUCB(alpha=alpha)
    steps = 0
    while steps < total_steps:
        obs = env.reset()
        for t in range(T):
            a = bd.act(obs, 1.0)
            obs2, r, term, trunc, info = env.step(a)
            v = info["valid"]
            bd.update(obs[v], a[v], r[v])
            steps += int(v.sum())
            obs = obs2
    return bd
