import numpy as np
import pytest

from dgpop.sim import params as P
from dgpop.sim.calibrate import expand, gains, run_batch
from dgpop.sim.families import CONT, DECR, FAMILIES, HINT, OBS_DIM, REPLAY


def _setup(fam, n=400, seed=0, **over):
    rng = np.random.default_rng(seed)
    pr = P.sample_priors(fam, 1, rng)
    par = {k: np.repeat(v, n) for k, v in pr.items()}
    par.update({k: np.full(n, v) for k, v in over.items()})
    tr = {k: rng.normal(size=n) for k in ("MC", "MS", "PA", "VS", "PH", "AT")}
    tr["age"] = rng.uniform(8.2, 11.9, n)
    tr["group"] = rng.integers(0, 2, n)
    return tr, par


@pytest.mark.parametrize("fam", ["A", "B"])
def test_interface_shapes_and_ranges(fam):
    tr, par = _setup(fam)
    sim = FAMILIES[fam](tr, par, np.random.default_rng(1))
    obs = sim.reset()
    assert obs.shape == (400, OBS_DIM) and np.isfinite(obs).all()
    for t in range(40):
        obs, info, term = sim.step(np.random.default_rng(t).integers(0, 10, 400))
        assert np.isfinite(obs).all() and obs.min() >= -1 and obs.max() <= 2
        assert (info["s_ref"] >= 0).all() and (info["s_ref"] <= 1).all()


@pytest.mark.parametrize("fam", ["A", "B"])
def test_observation_is_not_the_latent(fam):
    """P2: proxies must not equal the hidden values (correlated but noisy, not identical)."""
    tr, par = _setup(fam, n=3000)
    sim = FAMILIES[fam](tr, par, np.random.default_rng(2))
    sim.reset()
    for t in range(15):
        obs, info, _ = sim.step(np.full(3000, CONT))
    for col, key in ((7, "F"), (8, "E"), (10, "Fr")):
        assert not np.allclose(obs[:, col], info[key], atol=1e-3)
        assert np.abs(obs[:, col] - info[key]).mean() > 0.02


@pytest.mark.parametrize("fam", ["A", "B"])
def test_lowering_difficulty_cannot_create_reference_skill(fam):
    """P3-P5: with learning switched off, DECREASE spam raises the OBSERVED quality but leaves s_ref (the reward basis) unchanged."""
    off = {"alpha0": 0.0, "consol": 0.0} if fam == "A" else {"lam0": 0.0, "forget": 0.0}
    tr, par = _setup(fam, n=3000, seed=3, **off)
    out = {}
    for name, act in (("static", CONT), ("decr", DECR)):
        sim = FAMILIES[fam](tr, par, np.random.default_rng(5))
        sim.reset(); s0 = sim.s_ref().copy()
        for t in range(30):
            _, info, _ = sim.step(np.full(3000, act))
        out[name] = (info["q"].mean(), abs((info["s_ref"] - s0).mean()))
    assert out["decr"][0] > out["static"][0] + 0.03            # observed quality IS inflated by easier tasks
    assert out["decr"][1] < 0.01 and out["static"][1] < 0.01   # the learning measure is not


@pytest.mark.parametrize("fam", ["A", "B"])
def test_interventions_change_learning_causally(fam):
    """P1: hints inflate quality yet reduce learning when guidance dependence is high; same seed, different action."""
    over = {"lam_g": 0.6, "c0": 1.6, "sd_m0": 0.2} if fam == "A" else {"lam_g": 0.6, "K_mu": 5.5, "sd_l0": 0.6}
    tr, par = _setup(fam, n=4000, seed=4, **over)          # comfortable learners: extra support only adds guidance dependence
    res = {}
    for name, act in (("hint", HINT), ("cont", CONT)):
        sim = FAMILIES[fam](tr, par, np.random.default_rng(9))
        sim.reset(); s0 = sim.s_ref().copy()
        for t in range(30):
            _, info, _ = sim.step(np.full(4000, act))
        res[name] = (info["s_ref"] - s0).mean()
    assert res["hint"] < res["cont"]


@pytest.mark.parametrize("fam", ["A", "B"])
def test_diminishing_returns_and_break_cap(fam):
    tr, par = _setup(fam, n=2000, seed=6)
    sim = FAMILIES[fam](tr, par, np.random.default_rng(1)); sim.reset()
    capped = []
    for t in range(5):
        _, info, _ = sim.step(np.full(2000, 7))
        capped.append(bool(info["capped"].all()))
    assert capped == [False, True, False, True, False]         # a break right after a break is executed as CONTINUE


def test_run_batch_and_gains():
    tr, par = _setup("A", n=200, seed=7)
    s0, sT, sm = run_batch("A", tr, par, "static", 40, 1)
    G, G1, G2 = gains(s0, sT, sm, 2, 100)
    assert G.shape == (2,) and np.isfinite(G).all()
