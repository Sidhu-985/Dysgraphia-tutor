import numpy as np
import pandas as pd
import pytest

from dgpop.rl.agent import DDQN
from dgpop.rl.env import ChildSource, PopulationTutorEnv, RewardCfg, VecTutorEnv, split_theta
from dgpop.rl.replay import PrioritizedReplay
from dgpop.rl.seeds import stream
from dgpop.rl.train import evaluate, make_rngs, train_agent
from dgpop.sim import params as P
from dgpop.sim.families import CONT, DECR, HINT


def _source(fam="A", n_pool=500, n_theta=40, seed=0, **over):
    rng = np.random.default_rng(seed)
    pool = {k: rng.normal(size=n_pool) for k in ("MC", "MS", "PA", "VS", "PH", "AT")}
    pool["age"] = rng.uniform(8.2, 11.9, n_pool); pool["group"] = rng.integers(0, 2, n_pool)
    th = pd.DataFrame(P.sample_priors(fam, n_theta, rng))
    for k, v in over.items():
        th[k] = v
    return ChildSource(pool, th, fam)


def test_per_sampling_follows_priorities_with_replacement():
    rng = np.random.default_rng(0)
    b = PrioritizedReplay(100, 2, alpha=0.6, rng=rng)
    b.add_batch(np.zeros((50, 2)), np.zeros(50), np.zeros(50), np.zeros((50, 2)), np.zeros(50))
    pr = np.linspace(0.1, 5, 50)
    b.update(np.arange(50), pr - b.eps)
    counts = np.zeros(50)
    for _ in range(4000):
        _, idx, w = b.sample(32, 0.4)
        np.add.at(counts, idx, 1)
    expect = pr ** 0.6 / (pr ** 0.6).sum()
    assert abs(np.corrcoef(counts / counts.sum(), expect)[0, 1]) > 0.99
    assert np.abs(counts / counts.sum() - expect).max() < 0.01
    _, idx, w = b.sample(5000, 0.4)
    assert len(set(idx)) < 5000 and w.max() <= 1.0 + 1e-6          # duplicates occur (with replacement); weights normalised by true max


def test_per_importance_weights_are_unbiasing():
    """E_P[w * f] / E_P[w] with beta=1 must equal the uniform mean of f (the point of IS correction)."""
    rng = np.random.default_rng(1)
    b = PrioritizedReplay(200, 2, alpha=0.7, rng=rng)
    b.add_batch(np.zeros((200, 2)), np.zeros(200), np.zeros(200), np.zeros((200, 2)), np.zeros(200))
    b.update(np.arange(200), rng.uniform(0, 3, 200))
    f = np.linspace(0, 1, 200)
    (_, _, _, _, _), idx, w = b.sample(200_000, 1.0)
    assert abs((w * f[idx]).sum() / w.sum() - f.mean()) < 0.01


def test_per_circular_overwrite_and_max_priority():
    b = PrioritizedReplay(10, 1, rng=np.random.default_rng(0))
    for i in range(25):
        b.add_batch(np.full((1, 1), i), [0], [0.0], np.zeros((1, 1)), [0.0])
    assert len(b) == 10 and set(b.s[:, 0].astype(int)) == set(range(15, 25))
    b.update(np.array([3]), np.array([9.0]))
    b.add_batch(np.zeros((1, 1)), [0], [0.0], np.zeros((1, 1)), [0.0])
    assert b.p[b.ptr - 1] >= 9.0


def test_seed_streams_disjoint():
    draws = {(ns, run, name): stream(ns, run, name).random(4).tobytes() for ns in ("train", "eval") for run in range(12) for name in ("init", "env", "children")}
    assert len(set(draws.values())) == len(draws)                  # no two (namespace, run, stream) share a sequence
    assert stream("train", 3, "env").random() == stream("train", 3, "env").random()


def test_observation_hides_latents_and_reward_is_not_gameable_by_easier_tasks():
    src = _source("A", n_theta=30, alpha0=0.0, consol=0.0)         # learning off
    ids = np.arange(30)
    res = {}
    for name, act in (("static", CONT), ("decr", DECR), ("hint", HINT)):
        # isolate the LEARNING term: harm/safety terms (frustration, fatigue, break) are intended to reward easier, calmer practice
        env = VecTutorEnv(src, 600, make_rngs("eval", 1, "x"), reward=RewardCfg(w4=0.0, w6=0.0, w7=0.0), theta_ids=ids)
        env.reset(); tot = np.zeros(600)
        for t in range(40):
            _, r, term, tr, info = env.step(np.full(600, act)); tot += r
        res[name] = (tot.mean(), info["q"].mean())
    assert res["decr"][1] > res["static"][1] + 0.03               # observed quality inflated ...
    assert abs(res["decr"][0] - res["static"][0]) < 0.05          # ... learning reward not (no learning happened): only the 0.02/step attempt term differs (earlier fatigue stops)
    assert abs(res["hint"][0] - res["static"][0]) < 0.05
    legacy = {}
    for name, act in (("static", CONT), ("decr", DECR)):
        env = VecTutorEnv(src, 600, make_rngs("eval", 1, "x"), reward=RewardCfg(version="quality_legacy"), theta_ids=ids)
        env.reset(); tot = np.zeros(600)
        for t in range(40):
            _, r, *_ = env.step(np.full(600, act)); tot += r
        legacy[name] = tot.mean()
    assert legacy["decr"] > legacy["static"]                      # the legacy reward IS hackable: demonstrates what was fixed


def test_gym_wrapper_and_truncation_flag():
    env = PopulationTutorEnv(_source("A"), make_rngs("train", 0))
    o, _ = env.reset()
    assert o.shape == (12,)
    for t in range(40):
        o, r, term, trunc, info = env.step(CONT)
        if term:
            break
    assert term or trunc


@pytest.mark.parametrize("fam", ["A", "B"])
def test_training_smoke_and_determinism(fam):
    src = _source(fam)
    tr_ids, te_ids = split_theta(src.n_theta)
    runs = []
    for _ in range(2):
        ag, logs = train_agent(src, 7, tr_ids, total_steps=2500, n_env=8, warmup=500)
        runs.append((logs[-1], ag.on.net[0].weight.detach().numpy().copy()))
    assert np.allclose(runs[0][1], runs[1][1]) and runs[0][0] == runs[1][0]
    assert np.isfinite(runs[0][0][1])
    ev1 = evaluate(ag, src, te_ids, 99, "T", n_episodes=100)
    ev2 = evaluate(ag, src, te_ids, 99, "T", n_episodes=100)
    assert np.allclose(ev1["dS"], ev2["dS"])
