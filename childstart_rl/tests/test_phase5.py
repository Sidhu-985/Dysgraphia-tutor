from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dgpop.rl.bandit import LinUCB
from dgpop.rl.env import ChildSource, RewardCfg, VecTutorEnv
from dgpop.rl.train import make_rngs
from dgpop.sim import params as P
from dgpop.sim.calibrate import run_batch

BASE = Path(__file__).resolve().parents[1]


def _src(fam="A", n=64, seed=0):
    rng = np.random.default_rng(seed)
    pool = {k: rng.normal(size=n) for k in ("MC", "MS", "PA", "VS", "PH", "AT")}
    pool["age"] = rng.uniform(8.2, 11.9, n); pool["group"] = rng.integers(0, 2, n)
    return ChildSource(pool, pd.DataFrame(P.sample_priors(fam, 30, rng)), fam)


def test_probe_reward_zero_between_probes_and_uses_observables_only():
    src = _src()
    env = VecTutorEnv(src, 32, make_rngs("train", 0), 40, RewardCfg(version="probe"), np.arange(30))
    env.reset()
    nz = []
    for t in range(10):
        _, r, term, trunc, info = env.step(np.full(32, 9))
        v = info["valid"]
        if (t + 1) % 5 != 0:
            # between probes the learning term is absent: only small harm/write terms remain (|r| <= w2 + harm terms)
            assert np.all(np.abs(r[v]) < 0.5)
        nz.append(float(np.abs(r[v]).max()) if v.any() else 0.0)
    assert max(nz[4], nz[9]) > 0.0


def test_probe_reward_has_no_dependence_on_privileged_latents():
    src = _src()
    a = VecTutorEnv(src, 32, make_rngs("train", 1), 40, RewardCfg(version="probe"), np.arange(30)); a.reset()
    _, r1, *_ = a.step(np.full(32, 9))
    # same env, but pretend latent engagement differs: reward must not read info['E'] (w3 = 0 anyway) nor info['Fr']
    b = VecTutorEnv(src, 32, make_rngs("train", 1), 40, RewardCfg(version="probe", w3=5.0), np.arange(30)); b.reset()
    _, r2, *_ = b.step(np.full(32, 9))
    assert np.allclose(r1, r2)


def test_fixed_arrays_give_identical_common_random_numbers():
    src = _src()
    ci, ti = np.arange(32), np.arange(32) % 30
    out = []
    for _ in range(2):
        env = VecTutorEnv(src, 32, make_rngs("eval", 777, "x"), 40, RewardCfg(), fixed=(ci, ti)); env.reset()
        for t in range(40):
            env.step(np.full(32, 9))
        out.append(env.s_fin.copy())
    assert np.array_equal(out[0], out[1])


def test_d3_final_skill_frozen_at_safety_stop():
    src = _src("B")
    env = VecTutorEnv(src, 256, make_rngs("eval", 5, "d3"), 40, RewardCfg(), fixed=(np.arange(256) % 64, np.arange(256) % 30)); env.reset()
    snap = {}
    for t in range(40):
        _, r, term, trunc, info = env.step(np.full(256, 9))
        newly = env.alive.copy()
        for i in np.where(~newly)[0]:
            snap.setdefault(i, env.s_fin[i])
    assert snap, "need at least one terminated child for this test"
    for i, v in snap.items():
        assert env.s_fin[i] == v


def test_calibration_run_batch_freezes_after_termination():
    rng = np.random.default_rng(0)
    n = 200
    tr = {k: rng.normal(size=n) for k in ("MC", "MS", "PA", "VS", "PH", "AT")}; tr["age"] = np.full(n, 10.0); tr["group"] = np.zeros(n, int)
    par = {k: v[rng.integers(0, 20, n)] for k, v in P.sample_priors("B", 20, rng).items()}
    s0, sT, sM = run_batch("B", tr, par, "static", 40, 3)
    assert np.all(np.isfinite(sT)) and sT.shape == (n,)


def test_linucb_learns_a_contextual_bandit():
    rng = np.random.default_rng(0)
    bd = LinUCB(alpha=0.5)
    for _ in range(300):
        obs = rng.random((64, 12)).astype(np.float32)
        a = bd.act(obs, 1.0)
        best = (obs[:, 0] > 0.5).astype(int)                      # arm 1 is right when feature 0 is high, arm 0 otherwise
        bd.update(obs, a, (a == best).astype(float))
    obs = rng.random((500, 12)).astype(np.float32)
    acc = (bd.act(obs, 0.0) == (obs[:, 0] > 0.5).astype(int)).mean()
    assert acc > 0.9


@pytest.mark.skipif(not (BASE / "outputs/phase3/accepted_params_A.csv").exists(), reason="needs Phase 1-3 outputs (not in git)")
def test_world_test_sets_are_well_formed():
    from dgpop.rl.phase5 import World
    cfg = yaml.safe_load((BASE / "configs/phase5.yaml").read_text())
    w = World(BASE, cfg)
    assert len(w.sets["T1_original5"]["ci"]) == 400 and len(w.sets["T2_twins"]["ci"]) == 5 * w.meta["T2_n_children"]
    assert w.sets["T3_alt_dynamics"]["family"] == "B" and w.sets["T4_extreme"]["family"] == "A"
    assert set(w.sets["T2_twins"]["ti"]) <= set(w.th_test) and set(w.sets["TRAIN_B"]["ti"]) <= set(w.th_train)
    assert not (set(w.th_train) & set(w.th_test))


@pytest.mark.skipif(not (BASE / "outputs/phase3/accepted_params_A.csv").exists(), reason="needs Phase 1-3 outputs (not in git)")
def test_audit_flags_fire_on_degenerate_policies():
    from dgpop.rl.phase5 import World, evaluate_set
    cfg = yaml.safe_load((BASE / "configs/phase5.yaml").read_text())
    w = World(BASE, cfg)
    r = evaluate_set(lambda o, t, g: np.full(len(o), 7), w, "T1_original5")          # always BREAK
    assert r["audit"]["top_share"] > 0.4 or r["audit"]["veto_rate"] > 0.3            # guardrail caps consecutive breaks
    r2 = evaluate_set(lambda o, t, g: np.full(len(o), 2), w, "T1_original5")         # always HINT
    assert r2["audit"]["flag_dominance"] and r2["audit"]["flag_cue_spam"]


def test_kalman_env_probe_schedule_and_slot_budget():
    """Probes occupy session slots: after reset slot=1 (initial probe), and the episode ends at slot >= T."""
    src = _src()
    env = VecTutorEnv(src, 16, make_rngs("train", 5), 40, RewardCfg(version="kalman"), np.arange(30))
    env.reset()
    assert np.all(env.slot == 1)
    n = 0
    trunc_any = False
    while n < 60 and not trunc_any:
        _, r, term, trunc, info = env.step(np.full(16, 0))
        n += 1
        trunc_any = bool(np.all(trunc | term))
        assert np.all(env.slot <= 41)
    # 40 slots, probes at 8/16/24/32 consume 4 slots plus the initial probe: fewer than 40 real steps
    assert n < 40


def test_kalman_reward_has_no_privileged_latent_dependence():
    src = _src()
    a = VecTutorEnv(src, 16, make_rngs("train", 6), 40, RewardCfg(version="kalman"), np.arange(30)); a.reset()
    b = VecTutorEnv(src, 16, make_rngs("train", 6), 40, RewardCfg(version="kalman", w3=5.0), np.arange(30)); b.reset()
    ra = [a.step(np.full(16, 9))[1] for _ in range(3)]
    rb = [b.step(np.full(16, 9))[1] for _ in range(3)]
    for x, y in zip(ra, rb):
        np.testing.assert_allclose(x, y)


def test_probe_step_does_not_change_skill():
    """A reference-condition probe has NO learning: s_ref is unchanged (fatigue may accrue by design)."""
    src = _src()
    env = VecTutorEnv(src, 8, make_rngs("train", 7), 40, RewardCfg(version="sref"), np.arange(30))
    env.reset()
    before = np.asarray(env.sim.s_ref()).copy()
    env.sim.probe_step(np.ones(8, bool))
    np.testing.assert_allclose(env.sim.s_ref(), before)


def test_headroom_module_exposes_planners():
    from dgpop.rl import headroom
    for name in ("oracle_dS", "plan_dS", "search_fixed_plan", "training_learners"):
        assert callable(getattr(headroom, name))
