import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

B = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(B / "src"))
from dgpop.startstates import affect_offsets, build_context_table, load_contexts, n_prior_trials, validation_summary  # noqa: E402

T, TH = B / "data/state12_table.csv", B / "data/accepted_params_A.csv"
pytestmark = pytest.mark.skipif(not T.exists(), reason="data not present")


@pytest.fixture(scope="module")
def parts():
    cfg = load_contexts(B / "configs/start_contexts.yaml"); t = pd.read_csv(T).iloc[:40]; th = pd.read_csv(TH)
    return cfg, t, th, build_context_table(t, th, cfg)


def test_n_prior_trials():
    assert n_prior_trials(10, 40) == 15 and n_prior_trials(5, 40) == 8 and n_prior_trials(0, 40) == 0 and n_prior_trials(10, 40, 2.0) == 30


def test_fresh_keeps_original_fatigue_and_unchanged_slots(parts):
    cfg, t, th, ctx = parts
    v = validation_summary(ctx, t, th)
    assert v["fresh_fatigue_equals_original_constant"] and v["unchanged_slots_identical"]
    assert v["fresh_affect_max_abs_deviation_from_constants"]["frustration"] < 0.15      # offsets stay small by design


def test_fatigue_monotone_in_load_and_capped(parts):
    cfg, t, th, ctx = parts
    m = ctx.groupby("context", sort=False).lat_F0.mean()
    assert m["fresh"] < m["moderate_load"] < m["heavy_load"]
    assert ctx.lat_F0.max() <= cfg["fatigue_cap_latent"] + 1e-9


def test_deterministic(parts):
    cfg, t, th, ctx = parts
    pd.testing.assert_frame_equal(ctx, build_context_table(t, th, cfg))


def test_no_diagnosis_and_no_test_theta_use(parts):
    cfg, t, th, ctx = parts
    assert not any(c.lower().startswith("group") for c in ctx.columns)
    # changing the TEST half of the dynamics sets must not change anything (only the training half is used)
    from dgpop.rl.env import split_theta
    _, te = split_theta(len(th), 12345, 0.5); th2 = th.copy(); th2.loc[te, "obs_sd"] *= 3
    pd.testing.assert_frame_equal(ctx, build_context_table(t, th2, cfg))


def test_affect_offsets_direction_and_disable(parts):
    cfg, t, th, ctx = parts
    o = affect_offsets(t, th, cfg)
    lo, hi = np.argmin(t.prev_score.to_numpy()), np.argmax(t.prev_score.to_numpy())
    assert o["lat_Fr0"][lo] > o["lat_Fr0"][hi] and o["lat_E0"][lo] < o["lat_E0"][hi]
    cfg2 = {**cfg, "affect_offsets": {**cfg["affect_offsets"], "enabled": False}}
    o2 = affect_offsets(t, th, cfg2)
    assert np.allclose(o2["lat_Fr0"], 0.05) and np.allclose(o2["lat_E0"], 0.70)
