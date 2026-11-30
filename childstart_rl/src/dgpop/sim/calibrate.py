"""DEVIATION D2: T2 is applied to the INCREMENT G_motor - G_static (see docs/PREREG_phase3_dynamics.md, Deviations).
ABC (rejection) calibration of the simulator priors to the pre-registered targets (docs/PREREG_phase3_dynamics.md)."""
from __future__ import annotations

import numpy as np

from . import params as P
from .families import FAMILIES
from .policies import POLICIES


def expand(par_sets: dict, n_kids: int) -> dict:
    return {k: np.repeat(v, n_kids) for k, v in par_sets.items()}


def run_batch(family: str, traits: dict, par: dict, policy: str, T: int, seed: int, reward_trace: bool = False):
    rng = np.random.default_rng(seed)
    sim = FAMILIES[family](traits, par, rng, T=T)
    obs = sim.reset()
    s0 = sim.s_ref().copy()
    s_mid = None
    s_fin = s0.copy()
    alive = np.ones(sim.N, bool)
    pol = POLICIES[policy]
    for t in range(T):
        a = pol(obs, t, rng)
        obs, info, term = sim.step(a)
        s_fin = np.where(alive, info["s_ref"], s_fin)       # D3: skill is frozen at the safety stop (state at the terminating step counts)
        if t == T // 2 - 1:
            s_mid = s_fin.copy()
        alive &= ~term
    return s0, s_fin, s_mid


def gains(s0, sT, s_mid, n_sets, n_kids):
    S0, ST, SM = (x.reshape(n_sets, n_kids) for x in (s0, sT, s_mid))
    sd0 = S0.std(axis=1, ddof=1)
    sd0 = np.where(sd0 > 1e-6, sd0, np.nan)          # degenerate baseline spread -> NaN -> never accepted
    G = (ST - S0).mean(1) / sd0
    G1 = (SM - S0).mean(1) / sd0
    G2 = (ST - SM).mean(1) / sd0
    return G, G1, G2


def draw_traits(pool: dict, n_sets: int, n_kids: int, rng):
    idx = rng.integers(0, len(pool["MC"]), n_sets * n_kids)
    return {k: v[idx] for k, v in pool.items()}


def abc(family: str, pool: dict, n_sets: int, n_kids: int, T: int, seed: int, tol: dict | None = None, chunk: int = 1500):
    tol = tol or {"static_center": 0.55, "static_tol": 0.15, "motor_lo": -0.05, "motor_hi": 0.20, "rule_hi": 1.00}
    rng = np.random.default_rng(seed)
    prior = P.sample_priors(family, n_sets, rng)
    res = {k: np.zeros(n_sets) for k in ("G_static", "G_motor", "G_rule", "G_random", "G1_static", "G2_static")}
    for lo in range(0, n_sets, chunk):
        hi = min(n_sets, lo + chunk)
        ns = hi - lo
        par = expand({k: v[lo:hi] for k, v in prior.items()}, n_kids)
        traits = draw_traits(pool, ns, n_kids, rng)
        for pol in ("static", "motor", "rule", "random"):
            s0, sT, sm = run_batch(family, traits, par, pol, T, seed + 17 + lo)
            G, G1, G2 = gains(s0, sT, sm, ns, n_kids)
            res["G_" + pol][lo:hi] = G
            if pol == "static":
                res["G1_static"][lo:hi], res["G2_static"][lo:hi] = G1, G2
    acc = ((np.abs(res["G_static"] - tol["static_center"]) <= tol["static_tol"]) & ((res["G_motor"] - res["G_static"]) >= tol["motor_lo"])
           & ((res["G_motor"] - res["G_static"]) <= tol["motor_hi"]) & (res["G_rule"] <= tol["rule_hi"]) & (res["G1_static"] > res["G2_static"]))
    return prior, res, acc
