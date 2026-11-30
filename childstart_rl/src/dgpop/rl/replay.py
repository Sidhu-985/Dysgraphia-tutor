"""Proportional prioritized replay (Schaul et al., arXiv:1511.05952, Sec. 3.3-3.4; alpha=0.6, beta0=0.4 for DDQN as reported there).

Fixes vs the original buffer (audit P6): sampling is WITH replacement (the IS weights assume it), array-backed circular storage
(O(1) append/index, no deque scans), its own RNG (no global numpy state), max-priority insertion tracked incrementally, weights
normalised by the true max weight over the buffer.

priority  p_i = |delta_i| + eps + zeta * importance_i       (importance_i in [0,1], 'pedagogical importance', defined by the trainer)
P(i)      = p_i^alpha / sum_k p_k^alpha
w_i       = (N * P(i))^(-beta) / max_k (N * P(k))^(-beta)
zeta = 0 gives plain proportional PER. The bias from zeta is corrected by the IS weights like any other priority.
"""
from __future__ import annotations

import numpy as np


class PrioritizedReplay:
    def __init__(self, capacity, state_dim, alpha=0.6, eps=1e-3, zeta=0.0, rng=None, uniform=False):
        self.cap, self.alpha, self.eps, self.zeta, self.uniform = capacity, alpha, eps, zeta, uniform
        self.rng = rng or np.random.default_rng(0)
        self.s = np.zeros((capacity, state_dim), np.float32); self.s2 = np.zeros_like(self.s)
        self.a = np.zeros(capacity, np.int64); self.r = np.zeros(capacity, np.float32); self.d = np.zeros(capacity, np.float32)
        self.imp = np.zeros(capacity, np.float32)
        self.p = np.zeros(capacity, np.float64)
        self.n = 0; self.ptr = 0; self.max_p = 1.0

    def __len__(self):
        return self.n

    def add_batch(self, s, a, r, s2, d, imp=None):
        k = len(s)
        imp = np.zeros(k, np.float32) if imp is None else np.asarray(imp, np.float32)
        for i in range(k):
            j = self.ptr
            self.s[j], self.a[j], self.r[j], self.s2[j], self.d[j], self.imp[j] = s[i], a[i], r[i], s2[i], d[i], imp[i]
            self.p[j] = self.max_p + self.zeta * imp[i]                  # new transitions get the current max priority
            self.ptr = (self.ptr + 1) % self.cap
            self.n = min(self.n + 1, self.cap)

    def probs(self):
        pa = self.p[: self.n] ** self.alpha
        return pa / pa.sum()

    def sample(self, batch, beta):
        n = self.n
        P = np.full(n, 1.0 / n) if self.uniform else self.probs()
        idx = self.rng.choice(n, size=batch, replace=True, p=P)
        w_all = (n * P[idx]) ** (-beta)
        w_max = (n * P.min()) ** (-beta)                                  # = max_k w_k
        w = (w_all / w_max).astype(np.float32)
        return (self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx]), idx, w

    def update(self, idx, td):
        if self.uniform:
            return
        newp = np.abs(td) + self.eps + self.zeta * self.imp[idx]
        self.p[idx] = newp
        self.max_p = max(self.max_p, float(newp.max()))
