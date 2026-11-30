"""Headroom analysis (Amendment 2, item 2): privileged oracle planner and best fixed action plan.
Both are reference policies, not learners. The oracle clones the TRUE simulator state and parameters."""
from __future__ import annotations

import copy

import numpy as np

from ..sim.policies import rule
from .env import ChildSource, RewardCfg, VecTutorEnv, split_theta
from .phase5 import EVAL_ID, World, five_pool
from .seeds import stream
from .train import make_rngs

N_ACT = 10


def oracle_dS(world: World, name: str, H: int = 8, K: int = 3, T: int = 40):
    """Receding-horizon privileged planner on the exact episodes of test set `name` (common random numbers with all other policies)."""
    S = world.sets[name]
    n = len(S["ci"])
    env = VecTutorEnv(S["source"], n, make_rngs("eval", EVAL_ID, name), T, RewardCfg(), fixed=(S["ci"], S["ti"]))
    obs = env.reset()
    prng = stream("eval", EVAL_ID, name + "/oracle_policy")
    for t in range(T):
        h = min(H, T - t)
        score = np.zeros((n, N_ACT))
        for a0 in range(N_ACT):
            for k in range(K):
                sim = copy.deepcopy(env.sim)
                sim.rng = np.random.default_rng(1_000_003 * (k + 1) + 17 * t)          # same K noise streams for every candidate action
                alive = env.alive.copy()
                s_fin = env.s_fin.copy()
                o = obs
                for j in range(h):
                    a = np.full(n, a0) if j == 0 else rule(o, t + j, prng)
                    o, info, term = sim.step(a)
                    s_fin = np.where(alive, info["s_ref"], s_fin)
                    alive = alive & ~term
                score[:, a0] += s_fin
        obs, r, term, trunc, info = env.step(score.argmax(1))
    return (env.s_fin - env.s0).astype(np.float32)


def plan_dS(world: World, source: ChildSource, ci, ti, plan, seed_tag: str, T: int = 40, subset_mask=None):
    n = len(ci)
    env = VecTutorEnv(source, n, make_rngs("train", 9000, seed_tag), T, RewardCfg(), fixed=(ci, ti))
    env.reset()
    for t in range(T):
        env.step(np.full(n, int(plan[t])))
    return env.s_fin - env.s0


def search_fixed_plan(world: World, source: ChildSource, ci, ti, tag: str, sweeps: int = 2, T: int = 40):
    """Coordinate ascent over a 40-step open-loop plan, maximising mean dS on the given TRAINING learners (fixed noise stream)."""
    plan = np.full(T, 9)                                           # start: do-nothing (CONTINUE)
    best = plan_dS(world, source, ci, ti, plan, tag).mean()
    for _ in range(sweeps):
        for t in range(T):
            for a in range(N_ACT):
                if a == plan[t]:
                    continue
                cand = plan.copy(); cand[t] = a
                v = plan_dS(world, source, ci, ti, cand, tag).mean()
                if v > best + 1e-9:
                    best, plan = v, cand
    return plan, float(best)


def training_learners(world: World, family: str, kind: str, n: int = 600):
    """Training learners for the plan search. A-family: train-half theta; B-family: first half of a seeded split of accepted B sets."""
    r = stream("train", 9000, f"search/{family}/{kind}")
    if family == "A":
        th_ids = world.th_train
        theta = world.theta["A"]
    else:
        th_ids, _ = split_theta(len(world.theta["B"]), 12345, 0.5)
        theta = world.theta["B"]
    if kind == "pool":
        src = ChildSource(world.gen_pool(), theta, family, "search")
        ci = r.integers(0, src.n_pool, n)
    else:
        src = ChildSource(five_pool(), theta, family, "search")
        ci = np.repeat(np.arange(5), n // 5)
    ti = r.choice(th_ids, len(ci))
    return src, ci, ti
