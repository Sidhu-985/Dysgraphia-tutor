"""Synthetic stand-in for the DiaGraMo folder layout, used ONLY by the tests.
Same file names, JSON structure and CSV dialect (';' separated, cp1250, decimal comma) as the real
download, so the full pipeline can be exercised without the restricted data. The signals are
toy generators; nothing about them is claimed to resemble real children beyond a crude group effect.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = [  # (task_no, name)
    (5, "big-spiral-fast"), (6, "small-spiral-fast"), (7, "saw-fast"), (8, "upper-loops-fast"),
    (9, "lower-loops-fast"), (10, "rainbow-fast"), (11, "combined-loops-fast"),
    (12, "small-spiral-precise"), (13, "lower-loops-precise"), (14, "combined-loops-precise"),
]
DT = 0.005


def _arrays(x, y, t, pen, rng, press_mean, press_cv):
    n = len(t)
    p = np.where(pen > 0, np.clip(rng.normal(press_mean, press_mean * press_cv, n), 100, None), 0.0)
    az = np.clip(rng.normal(100, 8, n), 0, 359)
    tl = np.clip(rng.normal(55, 4, n), 0, 90)
    return {"x": x, "y": y, "time": t, "pen_status": pen.astype(float), "azimuth": az, "tilt": tl, "pressure": p}


def spiral(rng, speed, jitter, press_mean, press_cv):
    L = 700.0
    th = np.linspace(0, 6 * np.pi, int(L / (speed * DT)))
    r = 2 + 4.5 * th / (2 * np.pi)
    x, y = 150 + r * np.cos(th), 100 + r * np.sin(th)
    x += rng.normal(0, jitter, len(x)); y += rng.normal(0, jitter, len(y))
    return _arrays(x, y, np.arange(len(x)) * DT, np.ones(len(x)), rng, press_mean, press_cv)


def wave(rng, speed, jitter, press_mean, press_cv, kind="saw", n_cycles=6):
    L = n_cycles * 80.0
    n = int(L / (speed * DT))
    u = np.linspace(0, n_cycles, n)
    if kind == "saw":
        y = 100 + 15 * (2 * np.abs(u % 1 - 0.5) - 0.5)
        x = 60 + 30 * u
    else:
        y = 100 + 15 * np.cos(2 * np.pi * u)
        x = 60 + 30 * u + 8 * np.sin(2 * np.pi * u)
    amp_j = rng.normal(1.0, 0.3 * jitter, n_cycles + 1)[np.minimum(u.astype(int), n_cycles)]
    y = 100 + (y - 100) * amp_j + rng.normal(0, 0.15 * jitter, n)
    x = x + rng.normal(0, 0.15 * jitter, n)
    return _arrays(x, y, np.arange(n) * DT, np.ones(n), rng, press_mean, press_cv)


def text(rng, speed, jitter, press_mean, press_cv, n_lines=4, strokes_per_line=14, pause_s=0.6):
    xs, ys, ts, ps = [], [], [], []
    t = 0.0
    for li in range(n_lines):
        x0 = 30.0
        y_line = 40 + li * 18
        for _ in range(strokes_per_line):
            w, h = rng.uniform(2, 5), rng.uniform(4, 9)
            ns = max(30, int(np.hypot(w, h) * 2 / (speed * DT)))
            u = np.linspace(0, 1, ns)
            sx = x0 + w * u; sy = y_line + h * np.sin(np.pi * u) + rng.normal(0, 0.3 * jitter)
            xs.append(sx); ys.append(sy); ts.append(t + np.arange(ns) * DT); ps.append(np.ones(ns))
            t += ns * DT
            gap = rng.exponential(pause_s)
            x0 += w + rng.choice([0.8, 1.2, 6.0])
            t += gap
    return _arrays(np.concatenate(xs), np.concatenate(ys), np.concatenate(ts), np.concatenate(ps), rng, press_mean, press_cv)


def write_task(path: Path, a: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {"meta_data": {"samples_count": len(a["x"]), "written_on": "synthetic", "created_on": "synthetic"},
           "data": {k: [float(v) for v in a[k]] for k in ("x", "y", "time", "pen_status", "azimuth", "tilt", "pressure")}}
    path.write_text(json.dumps(obj))


def write_svc(path: Path, a: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["x", "y", "time", "pen_status", "azimuth", "tilt", "pressure"]
    with open(path, "w") as f:
        f.write(f"{len(a['x'])}\n")
        for i in range(len(a["x"])):
            f.write(" ".join(f"{a[c][i]:.6f}" for c in cols) + "\n")


def build_dataset(root: Path, n_children: int = 80, seed: int = 0, write_svcs: bool = False,
                  rename_pressure: str | None = None) -> pd.DataFrame:
    """Create root/{info,data/...} and return the cohort frame. ~half the children are group 1."""
    rng = np.random.default_rng(seed)
    (root / "info").mkdir(parents=True, exist_ok=True)
    rows = []
    sites = ["BR", "HK", "RK", "TU"]
    for i in range(n_children):
        cid = f"{sites[i % 4]}{1000 + i}"
        grade = 3 + (i % 2)
        age = float(np.clip(rng.normal(9.8, 0.7) + 0.3 * (grade - 3.5), 8.2, 11.9))
        g = int(i % 2 == 0 and True) if i % 3 else int(rng.random() < 0.5)
        # group effect: slower, more jittery, more pressure variability, more pausing
        sp_mult = (0.75 if g else 1.0) * (1 + 0.04 * (age - 10))
        jit = 1.8 if g else 1.0
        pm, pcv = 4200 + 300 * g, 0.10 + 0.07 * g
        base = 190 * sp_mult
        flag = 1 if i % 37 == 36 else 0
        rows.append(dict(id_participant=cid, age=age, group=float(g), sex_female=int(rng.random() < 0.3), **{"class": grade},
                         special_care_type="Dysgraphia" if g else "Typical development", flag_to_omit_total=flag,
                         hls_dictat_sum=float(np.clip(rng.normal(12 - 3 * g, 2.5), 0, 20)),
                         element_speed_zz_sum=float(np.clip(rng.normal(5 - 1.5 * g, 1), 0, 8)),
                         bach_dictation_sum=float(np.clip(rng.normal(20 - 5 * g, 4), 0, 30)),
                         hpsqc_sum=float(np.clip(rng.normal(12 + 6 * g, 3), 0, 40))))
        jd = root / "data/processed_data/handwriting_data/data_JSON" / cid
        sd = root / "data/raw_data/handwriting_data/data_SVC" / cid
        for no, name in TASKS:
            s = base * rng.uniform(0.8, 1.2)
            if "spiral" in name:
                a = spiral(rng, s * (0.6 if "precise" in name else 1.0), 0.05 * jit, pm, pcv)
            elif "saw" in name:
                a = wave(rng, s, jit, pm, pcv, "saw")
            else:
                a = wave(rng, s * (0.6 if "precise" in name else 1.0), jit, pm, pcv, "loops")
            fn = f"{cid}_TSK{no}(TA)-{name}_1"
            _w(jd / (fn + ".json"), a, rename_pressure)
            if write_svcs:
                write_svc(sd / (fn + ".svc"), a)
        for no, name in ((3 + (grade - 3), f"dictation-{grade}"), (15 + (grade - 3), f"copy-{grade}")):
            a = text(rng, base * 0.2, jit, pm, pcv, pause_s=0.5 + 0.5 * g)
            _w(jd / f"{cid}_TSK{no}(TA)-{name}_1.json", a, rename_pressure)
            if write_svcs:
                write_svc(sd / f"{cid}_TSK{no}(TA)-{name}_1.svc", a)
    df = pd.DataFrame(rows)
    cog = root / "data/processed_data/cognitive_test_data"
    cog.mkdir(parents=True, exist_ok=True)
    df.to_csv(cog / "cognitiveTestCSV2data_cleaned.csv", sep=";", decimal=",", index=False, encoding="cp1250")
    return df


def _w(path, a, rename_pressure):
    if rename_pressure:
        path.parent.mkdir(parents=True, exist_ok=True)
        obj = {"meta_data": {}, "data": {("press" if k == "pressure" else k): [float(v) for v in a[k]] for k in a}}
        path.write_text(json.dumps(obj))
    else:
        write_task(path, a)
