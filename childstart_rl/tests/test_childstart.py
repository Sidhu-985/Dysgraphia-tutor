from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dgpop.rl.env import ChildSource, RewardCfg, VecTutorEnv
from dgpop.rl.train import make_rngs
from dgpop.sim import params as P

BASE = Path(__file__).resolve().parents[1]


def _pool(n=16, seed=0, real=True):
    rng = np.random.default_rng(seed)
    p = {k: rng.normal(size=n) for k in ("MC", "MS", "PA", "VS", "PH", "AT")}
    p["age"] = np.full(n, 10.0)
    if real:
        p.update(s12_prev_score=np.linspace(0.05, 0.95, n), s12_stroke_similarity=np.linspace(0.1, 0.9, n), s12_writing_speed=np.linspace(0.5, 1.5, n),
                 s12_pressure_variance=np.linspace(0.2, 0.8, n), s12_consistency=np.linspace(0.9, 0.1, n))
    return p, pd.DataFrame(P.sample_priors("A", 20, rng))


def test_first_observation_shows_real_slots_and_assumed_slots_are_simulated():
    p, th = _pool()
    env = VecTutorEnv(ChildSource(p, th, "A"), 16, make_rngs("eval", 1), 40, RewardCfg(), fixed=(np.arange(16), np.arange(16) % 20))
    o = env.reset()
    np.testing.assert_allclose(o[:, 0], p["s12_prev_score"], atol=1e-6)
    np.testing.assert_allclose(o[:, 1], p["s12_stroke_similarity"], atol=1e-6)
    np.testing.assert_allclose(o[:, 4], p["s12_writing_speed"], atol=1e-6)
    np.testing.assert_allclose(o[:, 5], p["s12_pressure_variance"], atol=1e-6)
    np.testing.assert_allclose(o[:, 11], p["s12_consistency"], atol=1e-6)
    assert np.all(o[:, 2] == 0.5) and np.all((o[:, 6] >= 0) & (o[:, 6] <= 0.2))   # ASSUMED slots: simulated by the environment (initial trial)
    o2, *_ = env.step(np.full(16, 9))                                # after t = 0 the simulator produces every slot itself
    assert not np.allclose(o2[:, 1], p["s12_stroke_similarity"])


def test_skill_mapping_initial_reference_skill():
    p, th = _pool()
    env = VecTutorEnv(ChildSource(p, th, "A"), 16, make_rngs("eval", 2), 40, RewardCfg(), fixed=(np.arange(16), np.arange(16) % 20))
    env.reset()
    expect = np.clip((p["s12_prev_score"] - 0.1) / 0.85, 0.02, 0.98)
    np.testing.assert_allclose(env.s0, expect, atol=1e-6)            # s_ref at reset = mapped prev_score (ASSUMPTION)
    assert np.all(np.diff(env.s0) >= 0)


def test_without_real_slots_environment_is_unchanged():
    p, th = _pool(real=False)
    a = VecTutorEnv(ChildSource(p, th, "A"), 16, make_rngs("eval", 3), 40, RewardCfg(), fixed=(np.arange(16), np.arange(16) % 20)); oa = a.reset()
    p2 = dict(p); p2["unused_key"] = np.zeros(16)
    b = VecTutorEnv(ChildSource(p2, th, "A"), 16, make_rngs("eval", 3), 40, RewardCfg(), fixed=(np.arange(16), np.arange(16) % 20)); ob = b.reset()
    np.testing.assert_array_equal(oa, ob)


def test_table_loader_rejects_group_column(tmp_path):
    from dgpop.rl.childstart import load_table
    pd.DataFrame({"anon_id": ["C001"], "group": [1]}).to_csv(tmp_path / "t.csv", index=False)
    with pytest.raises(AssertionError):
        load_table(tmp_path / "t.csv")


@pytest.mark.skipif(not (BASE / "outputs/childstart/state12_table.csv").exists(), reason="needs the private per-child table")
def test_state_table_fit_only_normalisation_and_world():
    from dgpop.rl.childstart import build_world, default_paths
    t = pd.read_csv(BASE / "outputs/childstart/state12_table.csv")
    assert set(t.split) == {"fit", "val", "test"} and not any(c.lower().startswith("group") for c in t.columns)
    fit = t[t.split == "fit"]
    for s in ("prev_score", "pressure_variance"):                    # ECDF of FIT values: FIT mean is 0.5 by construction
        assert abs(fit[s].mean() - 0.5) < 0.02
    assert t.anon_id.is_unique and t.anon_id.str.match(r"^C\d{3}$").all()
    W = build_world(*default_paths(BASE))
    assert W.meta["n_fit"] == (t.split == "fit").sum() and len(W.sets["T2_s12"]["ci"]) == 5 * W.meta["n_heldout"]
    assert np.isin(W.sets["T2_s12"]["ti"], W.th_test).all() and np.isin(W.sets["TRAIN_R12"]["ti"], W.th_train).all()
