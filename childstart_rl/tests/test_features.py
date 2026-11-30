import numpy as np
import pytest

from dgpop.features import circ_sd_deg, clean_signal, split_strokes, task_features

DT = 0.005


def _sig(x, y, t=None, pen=None, p=None):
    n = len(x)
    t = np.arange(n) * DT if t is None else t
    return {"x": np.asarray(x, float), "y": np.asarray(y, float), "time": np.asarray(t, float),
            "pen_status": np.ones(n) if pen is None else np.asarray(pen, float),
            "azimuth": np.full(n, 100.0), "tilt": np.full(n, 55.0),
            "pressure": np.full(n, 3000.0) if p is None else np.asarray(p, float)}


def test_constant_speed_circle(cfg):
    w, R = 2 * np.pi * 0.5, 40.0                       # 0.5 rev/s, 40 mm radius -> speed = wR = 125.7 mm/s
    t = np.arange(0, 3, DT)
    f = task_features(_sig(R * np.cos(w * t), R * np.sin(w * t), t), "spiral", cfg)
    assert f["speed_mean_mm_s"] == pytest.approx(w * R, rel=0.01)
    assert f["pause_ratio_air"] == pytest.approx(0, abs=1e-6)
    assert f["pause_ratio_total"] == pytest.approx(0, abs=0.01)
    assert f["n_strokes"] == 1
    assert f["ncv_per_cm"] < 0.1                       # a constant-speed circle has no speed peaks of note


def test_in_air_gap_gives_pause_ratio(cfg):
    t1 = np.arange(0, 1.5, DT); t2 = np.arange(2.5, 4.0, DT)    # 1 s gap inside a 4 s recording
    x = np.concatenate([np.linspace(0, 30, len(t1)), np.linspace(30, 60, len(t2))])
    f = task_features(_sig(x, np.zeros_like(x), np.concatenate([t1, t2])), "spiral", cfg)
    assert f["n_strokes"] == 2
    assert f["pause_ratio_air"] == pytest.approx(1.0 / 4.0, abs=0.01)
    assert f["air_pause_mean_s"] == pytest.approx(1.0, abs=0.05)


def test_explicit_pen_up_samples_count_as_air(cfg):
    n = 800
    pen = np.ones(n); pen[300:500] = 0                           # 200 samples = 1 s in the air
    x = np.linspace(0, 100, n)
    f = task_features(_sig(x, np.zeros(n), pen=pen), "spiral", cfg)
    assert f["n_strokes"] == 2
    assert f["pause_ratio_air"] == pytest.approx(200 / 800, abs=0.02)


def test_dwell_counts_in_total_but_not_air_pause(cfg):
    x = np.concatenate([np.linspace(0, 50, 400), np.full(400, 50.0), np.linspace(50, 100, 400)])   # pen-down stationary middle
    f = task_features(_sig(x, np.zeros_like(x)), "spiral", cfg)
    assert f["pause_ratio_air"] == pytest.approx(0, abs=1e-6)
    assert f["pause_ratio_total"] == pytest.approx(1 / 3, abs=0.06)


def test_pressure_stats(cfg):
    rng = np.random.default_rng(0)
    p = rng.normal(3000, 300, 1000)
    f = task_features(_sig(np.linspace(0, 100, 1000), np.zeros(1000), p=p), "spiral", cfg)
    assert f["pressure_mean"] == pytest.approx(p.mean(), rel=1e-6)
    assert f["pressure_cv"] == pytest.approx(p.std(ddof=1) / p.mean(), rel=1e-6)
    f0 = task_features(_sig(np.linspace(0, 100, 1000), np.zeros(1000), p=np.full(1000, 2500.0)), "spiral", cfg)
    assert f0["pressure_cv"] == pytest.approx(0, abs=1e-9)


def test_zero_pressure_excluded(cfg):
    p = np.concatenate([np.zeros(100), np.full(900, 2000.0)])
    f = task_features(_sig(np.linspace(0, 100, 1000), np.zeros(1000), p=p), "spiral", cfg)
    assert f["pressure_mean"] == pytest.approx(2000.0)


def _tri(n_cycles, jitter_amp, rng):
    u = np.linspace(0, n_cycles, 150 * n_cycles)
    amps = rng.normal(1.0, jitter_amp, n_cycles + 1)[np.minimum(u.astype(int), n_cycles)]
    y = 15 * (2 * np.abs(u % 1 - 0.5) - 0.5) * amps
    return 30 * u, y


def test_oscillation_regularity_orders_correctly(cfg):
    rng = np.random.default_rng(3)
    xs, ys = _tri(8, 0.0, rng)
    reg = task_features(_sig(xs, ys), "saw", cfg)
    xs2, ys2 = _tri(8, 0.35, rng)
    irr = task_features(_sig(xs2, ys2), "saw", cfg)
    assert reg["n_osc_peaks"] >= 7
    assert reg["peak_height_cv"] < 0.08
    assert reg["peak_spacing_cv"] < 0.08
    assert irr["peak_height_cv"] > reg["peak_height_cv"] + 0.1
    assert irr["line_dev_norm"] > reg["line_dev_norm"]


def test_njerk_larger_for_shaky_movement(cfg):
    t = np.arange(0, 2, DT)
    x = 100 * (10 * (t / 2) ** 3 - 15 * (t / 2) ** 4 + 6 * (t / 2) ** 5)   # minimum-jerk reach
    smooth = task_features(_sig(x, np.zeros_like(x), t), "spiral", cfg)
    rng = np.random.default_rng(0)
    shaky = task_features(_sig(x + 0.15 * np.sin(2 * np.pi * 9 * t) + rng.normal(0, 0.03, len(t)), np.zeros_like(x), t), "spiral", cfg)
    assert shaky["njerk"] > smooth["njerk"] * 2
    assert shaky["ncv_per_cm"] > smooth["ncv_per_cm"]


def test_azimuth_circular_sd_handles_wraparound():
    a = np.array([355, 358, 0, 2, 5, 357, 1, 3], float)
    assert circ_sd_deg(a) < 6                                   # naive std would be ~170
    assert circ_sd_deg(np.array([0, 90, 180, 270] * 5, float)) > 60


def test_clean_signal_removes_duplicates_and_sorts():
    a = _sig([0, 1, 2, 3, 4], [0] * 5, t=[0.0, 0.01, 0.01, 0.005, 0.02])
    s = clean_signal(a)
    assert np.all(np.diff(s["time"]) > 0)
    assert len(s["time"]) == 4


def test_degenerate_inputs_do_not_crash(cfg):
    assert "duration_s" not in task_features(_sig([0, 1], [0, 0]), "spiral", cfg)       # < 3 samples
    f = task_features(_sig(np.zeros(50), np.zeros(50), pen=np.zeros(50)), "spiral", cfg)   # never pen-down
    assert f.get("n_strokes", 0) == 0
    f = task_features(_sig(np.full(60, np.nan), np.zeros(60)), "spiral", cfg)
    assert "speed_mean_mm_s" not in f


def test_stroke_gap_splits_pen_down_run():
    t = np.concatenate([np.arange(0, 1, DT), np.arange(1.5, 2.5, DT)])
    s = split_strokes(t, np.ones(len(t)), 1.0, 0.05)
    assert len(s) == 2


def _text(rng, jit, n_lines=4, k=14):
    xs, ys, ts = [], [], []
    t = 0.0
    for li in range(n_lines):
        x0 = 30.0
        for _ in range(k):
            u = np.linspace(0, 1, 40)
            xs.append(x0 + 3 * u); ys.append(40 + 18 * li + 6 * np.sin(np.pi * u) + rng.normal(0, 0.1) + rng.normal(0, jit))
            ts.append(t + np.arange(40) * DT); t += 0.3 + 40 * DT
            x0 += 3 + rng.choice([rng.uniform(0.6, 1.4), rng.uniform(5, 7)], p=[0.8, 0.2])
    x, y, tt = np.concatenate(xs), np.concatenate(ys), np.concatenate(ts)
    pen = np.ones(len(x))
    return _sig(x, y, tt, pen)


def test_text_baseline_proxy_increases_with_wobble(cfg):
    rng = np.random.default_rng(1)
    clean = task_features(_text(rng, 0.0), "dictation", cfg)
    wobbly = task_features(_text(rng, 2.0), "dictation", cfg)
    assert clean["n_text_lines"] == 4
    assert wobbly["baseline_dev_norm"] > clean["baseline_dev_norm"]
    assert 0 < clean["gap_rcv"] < 5
