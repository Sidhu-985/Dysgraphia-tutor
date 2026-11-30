from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dgpop.rl.env import ChildSource, RewardCfg, VecTutorEnv
from dgpop.rl.train import make_rngs
from dgpop.sim import params as P

BASE = Path(__file__).resolve().parents[1]


def _src(fam="A", n=64, seed=0, tend=False, jitter=0.0):
    rng = np.random.default_rng(seed)
    pool = {k: rng.normal(size=n) for k in ("MC", "MS", "PA", "VS", "PH", "AT")}
    pool["age"] = rng.uniform(8.2, 11.9, n); pool["group"] = rng.integers(0, 2, n)
    if tend:
        pool["tend"] = np.where(np.arange(n) % 2 == 0, 1, -1)
    return ChildSource(pool, pd.DataFrame(P.sample_priors(fam, 30, rng)), fam, jitter=jitter)


def test_subtype_params_stay_within_prior_ranges_and_move_in_the_right_direction():
    rng = np.random.default_rng(1)
    par = P.sample_priors("A", 500, rng)
    tend = np.where(np.arange(500) % 2 == 0, 1, -1)
    out = P.apply_subtype_A(par, tend)
    bounds = {n: (lo, hi) for n, lo, hi, *_ in P.FAMILY_A}
    for n in P.SUBTYPE_MOTOR_HELPS + P.SUBTYPE_SPATIAL_HELPS:
        lo, hi = bounds[n]
        assert out[n].min() >= lo - 1e-12 and out[n].max() <= hi + 1e-12
    for n in P.SUBTYPE_MOTOR_HELPS:
        assert np.all(out[n][tend == 1] >= par[n][tend == 1] - 1e-12) and np.all(out[n][tend == -1] <= par[n][tend == -1] + 1e-12)
    for n in P.SUBTYPE_SPATIAL_HELPS:
        assert np.all(out[n][tend == -1] >= par[n][tend == -1] - 1e-12) and np.all(out[n][tend == 1] <= par[n][tend == 1] + 1e-12)
    assert np.array_equal(out["alpha0"], par["alpha0"])               # nothing else is touched


def test_subtype_off_when_no_tendency_label():
    a = VecTutorEnv(_src(), 16, make_rngs("train", 3), 40, RewardCfg(), np.arange(30)); a.reset()
    b = VecTutorEnv(_src(tend=True), 16, make_rngs("train", 3), 40, RewardCfg(), np.arange(30)); b.reset()
    assert "tend" not in a.sim.tr and "tend" in b.sim.tr
    assert not np.array_equal(a.sim.p["rho"], b.sim.p["rho"])        # labelled children have modified parameters
    assert np.array_equal(a.sim.p["alpha0"], b.sim.p["alpha0"])


def test_tendency_hidden_from_observation_size():
    env = VecTutorEnv(_src(tend=True), 8, make_rngs("train", 4), 40, RewardCfg(), np.arange(30))
    assert env.reset().shape == (8, 12)


def test_jitter_only_in_training_and_deterministic():
    s0, s1 = _src(jitter=0.0), _src(jitter=0.25)
    e0 = VecTutorEnv(s0, 32, make_rngs("train", 5), 40, RewardCfg(), np.arange(30)); e0.reset()
    e1 = VecTutorEnv(s1, 32, make_rngs("train", 5), 40, RewardCfg(), np.arange(30)); e1.reset()
    assert not np.allclose(e0.sim.tr["MC"], e1.sim.tr["MC"])
    e1b = VecTutorEnv(s1, 32, make_rngs("train", 5), 40, RewardCfg(), np.arange(30)); e1b.reset()
    np.testing.assert_allclose(e1.sim.tr["MC"], e1b.sim.tr["MC"])
    ci, ti = np.arange(32) % 64, np.arange(32) % 30
    ef = VecTutorEnv(s1, 32, make_rngs("eval", 1), 40, RewardCfg(), fixed=(ci, ti)); ef.reset()
    np.testing.assert_allclose(ef.sim.tr["MC"], s1.pool["MC"][ci])    # evaluation is never jittered


@pytest.mark.skipif(not (BASE / "outputs/phase1/splits.csv").exists(), reason="needs Phase 1-3 outputs (not in git)")
def test_real_pool_is_fit_split_only_and_tendency_balanced():
    import yaml
    from dgpop.rl.amend3 import add_amend3_sets, real_pool
    from dgpop.rl.phase5 import World
    W = World(BASE, yaml.safe_load((BASE / "configs/phase5.yaml").read_text()))
    fit = W.tab[(W.tab.split == "fit") & W.tab.complete]
    p, thr = real_pool(W, with_tend=True)
    assert len(p["MC"]) == len(fit) == 185
    assert 0.4 < (p["tend"] == -1).mean() < 0.6
    add_amend3_sets(W)
    held = W.tab[W.tab.split.isin(["val", "test"]) & W.tab.complete]
    assert set(fit.child_id).isdisjoint(set(held.child_id))
    assert len(W.sets["T2_sub"]["ci"]) == len(W.sets["T2_twins"]["ci"]) == 400
    assert np.array_equal(W.sets["T2_sub"]["ti"], W.sets["T2_twins"]["ti"])
