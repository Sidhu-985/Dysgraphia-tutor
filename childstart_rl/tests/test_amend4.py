from pathlib import Path

import numpy as np
import pytest

from dgpop.rl.train import HistStack
from dgpop.sim import params as P

BASE = Path(__file__).resolve().parents[1]


def test_hist_stack_zero_padded_newest_last():
    h = HistStack(3, 2, d=2)
    x0 = h.reset(np.array([[1, 1], [2, 2]], np.float32))
    assert x0.shape == (2, 6) and np.allclose(x0[0], [0, 0, 0, 0, 1, 1])
    x1 = h.push(np.array([[3, 3], [4, 4]], np.float32))
    assert np.allclose(x1[0], [0, 0, 1, 1, 3, 3]) and np.allclose(x1[1], [0, 0, 2, 2, 4, 4])
    x1[0, 0] = 99.0                                                   # returned arrays are copies
    assert h.buf[0, 0, 0] == 0.0


def test_moderate_heterogeneity_equals_amendment3_and_strong_is_stronger():
    rng = np.random.default_rng(2)
    par = P.sample_priors("A", 400, rng); tend = np.where(np.arange(400) % 2 == 0, 1, -1)
    a3, mod, st = P.apply_subtype_A(par, tend), P.apply_het_A(par, tend, np.ones(400, int)), P.apply_het_A(par, tend, np.full(400, 2))
    for k in par:
        np.testing.assert_allclose(a3[k], mod[k])
    for k in P.SUBTYPE_MOTOR_HELPS + P.SUBTYPE_SPATIAL_HELPS:
        gap_mod = abs(mod[k][tend == 1].mean() - mod[k][tend == -1].mean())
        gap_st = abs(st[k][tend == 1].mean() - st[k][tend == -1].mean())
        assert gap_st > gap_mod and st[k].min() >= 0.0
    assert st["rho"].max() <= 0.95 + 1e-12 and st["kappa_trace"].max() <= 1.0 + 1e-12


def test_history_agent_trains_and_acts():
    import pandas as pd
    from dgpop.rl.env import ChildSource, RewardCfg
    from dgpop.rl.train import hist_policy, train_agent
    rng = np.random.default_rng(0)
    pool = {k: rng.normal(size=32) for k in ("MC", "MS", "PA", "VS", "PH", "AT")}
    pool.update(age=np.full(32, 10.0), group=np.ones(32, int), tend=np.where(np.arange(32) % 2 == 0, 1, -1), het=np.full(32, 2))
    src = ChildSource(pool, pd.DataFrame(P.sample_priors("A", 20, rng)), "A")
    ag, logs = train_agent(src, 0, np.arange(20), total_steps=1500, warmup=300, reward=RewardCfg(), hist=8)
    assert ag.on.net[0].in_features == 96
    pol = hist_policy(ag, 8)
    a0 = pol(np.zeros((5, 12), np.float32), 0, None); a1 = pol(np.ones((5, 12), np.float32), 1, None)
    assert a0.shape == (5,) and a1.shape == (5,)


@pytest.mark.skipif(not (BASE / "outputs/phase1/splits.csv").exists(), reason="needs Phase 1-3 outputs (not in git)")
def test_shift_set_rule_and_no_selection_leak():
    import yaml
    from dgpop.rl.amend3 import add_amend3_sets
    from dgpop.rl.amend4 import N_SHIFT, add_amend4_sets, shift_children
    from dgpop.rl.phase5 import World
    W = World(BASE, yaml.safe_load((BASE / "configs/phase5.yaml").read_text())); add_amend3_sets(W); add_amend4_sets(W)
    idx, d = shift_children(W)
    assert len(idx) == N_SHIFT and d[idx].min() >= np.sort(d)[-N_SHIFT]
    for e in ("mod", "str"):
        assert set(np.unique(W.sets[f"SHIFT_het_{e}"]["ci"])) == set(idx)
        assert np.isin(W.sets[f"SHIFT_het_{e}"]["ti"], W.th_test).all()
        assert np.isin(W.sets[f"VAL_A_{e}"]["ti"], W.th_train).all() and np.isin(W.sets[f"VAL_R_{e}"]["ti"], W.th_train).all()
        # validation pools are training children only (five learners / FIT), never held-out
        assert len(W.sets[f"VAL_R_{e}"]["source"].pool["MC"]) == 185 and len(W.sets[f"VAL_A_{e}"]["source"].pool["MC"]) == 5
