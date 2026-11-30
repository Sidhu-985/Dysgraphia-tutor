"""Vectorised population tutor environment (replaces the 5-profile DysgraphiaTutorEnv for the population study).

Each env slot is one virtual child drawn from a ChildSource (traits) with dynamics parameters theta drawn from an accepted
calibration set. The 12-d observation / 10-action interface is unchanged; latents are hidden (see sim/families.py).
Reward (audit P3-P5, docs/PREREG_phase3_dynamics.md): potential-based gain in the difficulty-matched reference skill s_ref plus small,
config-driven terms. Engagement and consistency terms default to weight 0 (gameable without learning).
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from ..sim import params as P
from ..sim.families import FAMILIES, N_ACTIONS, OBS_DIM


@dataclass
class RewardCfg:
    version: str = "sref"          # "sref" (fixed) | "quality_legacy" (hackable; ablation only) | "probe" (observables only; Amendment 1a)
    w1: float = 1.0                # learning (largest)
    scale: float = 10.0            # s_ref gain units -> reward units
    w2: float = 0.02               # attempted a writing trial
    w3: float = 0.0                # engagement (latent) - default off
    w4: float = 0.1                # frustration harm above frus_thresh
    w5: float = 0.0                # consistency - default off
    w6: float = 0.05               # unnecessary break
    w7: float = 0.1                # fatigue above fat_thresh
    frus_thresh: float = 0.6
    fat_thresh: float = 0.8
    break_thresh: float = 0.4
    probe_every: int = 5           # probe version: free standardised probe trial every k-th step (+ one at reset)
    probe_sd: float = 0.08         # ASSUMPTION: measurement noise of a probe trial
    # "kalman" version (Amendment 2, item 5): probe = reference-condition no-learning trial occupying a session slot
    kal_period: int = 8            # probes at slots 0, 8, 16, 24, 32
    kal_x0: float = 0.5
    kal_P0: float = 0.25
    kal_Q: float = 4e-4
    kal_R: float = 0.15 ** 2


class ChildSource:
    """Pool of virtual children (trait arrays) + table of accepted dynamics parameter sets."""

    def __init__(self, pool: dict, theta: pd.DataFrame, family: str, name: str = "pool", jitter: float = 0.0):
        self.pool, self.family, self.name = pool, family, name
        self.jitter = float(jitter)                           # Amendment 3 R-jit ablation: training-time N(0, jitter^2) on the six traits
        names = [n for n, *_ in P.table(family)]
        self.theta = {n: theta[n].to_numpy(float) for n in names}
        self.n_pool, self.n_theta = len(pool["MC"]), len(theta)

    def sample(self, n, rng_children, rng_theta, theta_idx_range=None):
        ci = rng_children.integers(0, self.n_pool, n)
        lo, hi = theta_idx_range if theta_idx_range else (0, self.n_theta)
        ti = rng_theta.integers(lo, hi, n)
        return {k: v[ci] for k, v in self.pool.items()}, {k: v[ti] for k, v in self.theta.items()}

    def subset(self, k, rng, name=None):
        idx = rng.choice(self.n_pool, size=k, replace=False)
        return ChildSource({a: b[idx] for a, b in self.pool.items()}, pd.DataFrame(self.theta), self.family, name or f"{self.name}[{k}]")


def split_theta(n_theta: int, seed: int = 12345, frac_train: float = 0.5):
    perm = np.random.default_rng(seed).permutation(n_theta)
    k = int(round(frac_train * n_theta))
    return np.sort(perm[:k]), np.sort(perm[k:])


class VecTutorEnv:
    def __init__(self, source: ChildSource, n_env: int, rngs: dict, T: int = 40, reward: RewardCfg | None = None, theta_ids=None, fixed=None):
        """fixed=(child_idx, theta_idx): explicit per-episode arrays (evaluation); otherwise sampled from rngs."""
        self.src, self.n, self.rngs, self.T = source, n_env, rngs, T
        self.fixed = fixed
        self.rw = reward or RewardCfg()
        self.theta_ids = theta_ids
        self.family = source.family

    def reset(self):
        if self.fixed is not None:
            ci, ti = (np.asarray(x) for x in self.fixed)
            traits = {k: v[ci] for k, v in self.src.pool.items()}
            par = {k: v[ti] for k, v in self.src.theta.items()}
        elif self.theta_ids is not None:
            ti = self.rngs["theta"].choice(self.theta_ids, self.n)
            ci = self.rngs["children"].integers(0, self.src.n_pool, self.n)
            traits = {k: v[ci] for k, v in self.src.pool.items()}
            par = {k: v[ti] for k, v in self.src.theta.items()}
        else:
            traits, par = self.src.sample(self.n, self.rngs["children"], self.rngs["theta"])
        if getattr(self.src, "jitter", 0.0) > 0 and self.fixed is None:
            traits = dict(traits)
            for k in ("MC", "MS", "PA", "VS", "PH", "AT"):
                traits[k] = traits[k] + self.src.jitter * self.rngs["jitter"].normal(size=self.n)
        self.sim = FAMILIES[self.family](traits, par, self.rngs["env"], T=self.T)
        self.obs = self.sim.reset()
        self.s_prev = self.sim.s_ref().copy()
        self.s0 = self.s_prev.copy()
        self.q0 = self.sim.q_last.copy()
        self.alive = np.ones(self.n, bool)
        self.s_fin = self.s0.copy()                            # D3: s_ref frozen at the safety stop
        if self.rw.version == "probe":
            self.probe_prev = self._probe(self.s0)
        self.slot = 0
        if self.rw.version == "kalman":
            self.kx = np.full(self.n, self.rw.kal_x0); self.kP = np.full(self.n, self.rw.kal_P0)
            self._kal_probe(np.ones(self.n, bool))
            self.slot = 1
            self.obs = self.sim._obs_vec()
            self.alive = self.alive & ~self.sim.terminated()
        self.t = 0
        return self.obs

    def _probe(self, s_ref):
        """Noisy observed outcome of a free probe trial at the fixed reference setting (observable by a deployed tutor)."""
        g = self.rngs["probe"]
        hit = (g.random(self.n) < s_ref).astype(float)
        return np.clip(0.1 + 0.85 * (0.5 * hit + 0.5 * s_ref) + g.normal(0.0, self.rw.probe_sd, self.n), 0.0, 1.0)

    def _kal_probe(self, active):
        """Run a probe slot and update the Kalman skill estimate from the OBSERVED probe quality only."""
        rw = self.rw
        q = self.sim.probe_step(active)
        z = (q - 0.1) / 0.85
        self.kP = self.kP + rw.kal_Q
        K = self.kP / (self.kP + rw.kal_R)
        self.kx = np.where(active, self.kx + K * (z - self.kx), self.kx)
        self.kP = np.where(active, (1.0 - K) * self.kP, self.kP)

    def step(self, a):
        if self.rw.version == "kalman" and self.slot >= self.T:           # session over: nothing to simulate
            z0 = np.zeros(self.n, np.float32)
            out = dict(self._last_info, ds=np.zeros(self.n), valid=np.zeros(self.n, bool), importance=z0)
            return self.obs, z0, np.zeros(self.n, bool), True, out
        valid = self.alive.copy()
        prev_fp = self.obs[:, 7].copy()                         # fatigue proxy before acting (observable)
        obs2, info, term = self.sim.step(np.asarray(a))
        rw = self.rw
        ds = info["s_ref"] - self.s_prev
        write = ~info["break_taken"]
        if rw.version == "kalman":
            x_old = self.kx.copy()
            self.slot += 1
            term = term.copy()
            if self.slot % rw.kal_period == 0 and self.slot < self.T:
                self._kal_probe(self.alive & ~term)
                self.slot += 1
                obs2 = self.sim._obs_vec()
                term = term | self.sim.terminated()
                info = dict(info, s_ref=self.sim.s_ref())
            learn = rw.w1 * rw.scale * (self.kx - x_old)
            r = (learn + rw.w2 * write - rw.w4 * np.maximum(0.0, obs2[:, 10] - rw.frus_thresh)
                 - rw.w6 * (info["break_taken"] & (prev_fp < rw.break_thresh)) - rw.w7 * (obs2[:, 7] > rw.fat_thresh))
        elif rw.version == "probe":
            if (self.t + 1) % rw.probe_every == 0:
                pq = self._probe(info["s_ref"])
                learn = rw.w1 * rw.scale * (pq - self.probe_prev)
                self.probe_prev = pq
            else:
                learn = 0.0
            r = (learn + rw.w2 * write - rw.w4 * np.maximum(0.0, obs2[:, 10] - rw.frus_thresh)
                 - rw.w6 * (info["break_taken"] & (prev_fp < rw.break_thresh)) - rw.w7 * (obs2[:, 7] > rw.fat_thresh))
        elif rw.version == "sref":
            r = rw.w1 * rw.scale * ds + rw.w2 * write
        else:                                                  # legacy: quality gain relative to the start (gameable by easier tasks)
            r = rw.w1 * (info["q"] - self.q0) + rw.w2 * write
        if rw.version not in ("probe", "kalman"):
            r = (r - rw.w4 * np.maximum(0.0, info["Fr"] - rw.frus_thresh) + rw.w3 * info["E"] + rw.w5 * obs2[:, 11]
                 - rw.w6 * (info["break_taken"] & (info["fatigue_before"] < rw.break_thresh)) - rw.w7 * (info["F"] > rw.fat_thresh))
        imp = ((term | (info["Fr"] > 0.8) | (np.abs(ds) > 0.03))).astype(np.float32)
        self.t += 1
        trunc = (self.slot >= self.T) if rw.version == "kalman" else (self.t >= self.T)
        out = dict(info, ds=ds, valid=valid, importance=imp)
        self._last_info = info
        self.s_prev = info["s_ref"].copy()
        self.s_fin = np.where(self.alive, info["s_ref"], self.s_fin)
        self.alive = self.alive & ~term
        self.obs = obs2
        return obs2, np.where(valid, r, 0.0).astype(np.float32), term & valid, trunc, out


class PopulationTutorEnv(gym.Env):
    """Single-child Gymnasium wrapper (API completeness / tests). Training uses VecTutorEnv."""
    metadata = {"render_modes": []}

    def __init__(self, source: ChildSource, rngs: dict, T=40, reward=None):
        self.v = VecTutorEnv(source, 1, rngs, T, reward)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(-1.0, 2.0, (OBS_DIM,), np.float32)

    def reset(self, *, seed=None, options=None):
        return self.v.reset()[0], {}

    def step(self, a):
        o, r, term, trunc, info = self.v.step([int(a)])
        return o[0], float(r[0]), bool(term[0]), bool(trunc), {k: (v[0] if hasattr(v, "__len__") else v) for k, v in info.items()}
