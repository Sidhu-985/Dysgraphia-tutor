"""Amendment 3: real-children learner source (R, R-jit), exploratory subtype (tendency) dynamics, extra evaluation sets and learners for
reference-policy search. Protocol: docs/PREREG_phase5_evaluation.md, Amendment 3. Aggregate use only; per-child arrays never leave memory."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..sim.traits import compute_traits
from .env import ChildSource
from .phase5 import EVAL_ID, FIVE, World, five_pool
from .seeds import stream

JITTER_SD = 0.25                                                    # ASSUMPTION fixed in Amendment 3
MOTOR_FEATS = [("speed_gm", -1), ("speed_gm_precise", -1), ("speed_text", -1), ("pause_total_copy", 1), ("pause_air_copy", 1),
               ("air_pause_mean_copy", 1), ("njerk_gm", 1), ("ncv_gm", 1)]
SPATIAL_FEATS = [("line_dev_gm", 1), ("peak_height_cv_gm", 1), ("peak_spacing_cv_gm", 1)]
# ASSUMPTION by name (Amendment 3, 3.3): +1 motor-leaning, -1 spatial-leaning
FIVE_TEND = {"fast_improver": 1, "slow_improver": 1, "fatigue_prone": 1, "spacing_struggler": -1, "unstable_stroke": -1}


def tendency_score(tab: pd.DataFrame) -> np.ndarray:
    """d = spatial_dev - motor_dev (mean FIT-TD-referenced z of the listed features; higher d = more spatial-leaning)."""
    mot = np.mean([sg * tab[f].to_numpy(float) for f, sg in MOTOR_FEATS], axis=0)
    spa = np.mean([sg * tab[f].to_numpy(float) for f, sg in SPATIAL_FEATS], axis=0)
    return spa - mot


def _fit_children(world: World) -> pd.DataFrame:
    return world.tab[(world.tab.split == "fit") & world.tab.complete].copy()


def _heldout_children(world: World) -> pd.DataFrame:
    h = world.tab[world.tab.split.isin(["val", "test"]) & world.tab.complete].copy()
    h["age"] = h.groupby(["group", "grade"])["age"].transform(lambda x: x.fillna(x.median())).fillna(10.0)
    return h


def real_pool(world: World, with_tend: bool = False):
    """Traits of the FIT complete-case children (n = 185); optionally with the tendency label (+1 motor, -1 spatial)."""
    fit = _fit_children(world)
    p = compute_traits(fit, world.ref)
    p["grade"] = fit["grade"].to_numpy(int)
    d = tendency_score(fit)
    thr = float(np.median(d))
    if with_tend:
        p["tend"] = np.where(d > thr, -1, 1).astype(int)
    return p, thr


def five_pool_tend():
    p = five_pool()
    p["tend"] = np.array([FIVE_TEND[k] for k in FIVE], int)
    return p


def add_amend3_sets(world: World):
    """Register TRAIN_R, TRAIN_R_sub, T1_sub, T2_sub, TRAIN_A_sub in world.sets (same children/theta/noise indices as the base sets)."""
    S, thA = world.sets, world.theta["A"]
    rp, thr = real_pool(world, with_tend=True)
    rp_plain = {k: v for k, v in rp.items() if k != "tend"}
    r = lambda nm: stream("eval", EVAL_ID, nm)                      # noqa: E731
    n_fit = len(rp["MC"])
    ci = r("TR/children").integers(0, n_fit, 400)
    ti = r("TR/theta").choice(world.th_train, 400)
    S["TRAIN_R"] = dict(name="TRAIN_R", source=ChildSource(rp_plain, thA, "A", "TRAIN_R"), ci=ci, ti=ti, family="A")
    S["TRAIN_R_sub"] = dict(name="TRAIN_R_sub", source=ChildSource(rp, thA, "A", "TRAIN_R_sub"), ci=ci, ti=ti, family="A")
    f5 = five_pool_tend()
    S["TRAIN_A_sub"] = dict(name="TRAIN_A_sub", source=ChildSource(f5, thA, "A", "TRAIN_A_sub"), ci=S["TRAIN_A"]["ci"], ti=S["TRAIN_A"]["ti"], family="A")
    S["T1_sub"] = dict(name="T1_sub", source=ChildSource(f5, thA, "A", "T1_sub"), ci=S["T1_original5"]["ci"], ti=S["T1_original5"]["ti"], family="A")
    h = _heldout_children(world)
    p2 = S["T2_twins"]["source"].pool
    assert len(h) == len(p2["MC"]) and np.allclose(compute_traits(h, world.ref)["MC"], p2["MC"]), "held-out child order mismatch"
    p2t = dict(p2); p2t["tend"] = np.where(tendency_score(h) > thr, -1, 1).astype(int)
    S["T2_sub"] = dict(name="T2_sub", source=ChildSource(p2t, thA, "A", "T2_sub"), ci=S["T2_twins"]["ci"], ti=S["T2_twins"]["ti"], family="A")
    world.meta.update(real_pool_n=n_fit, tend_threshold=thr, tend_frac_spatial_fit=float((rp["tend"] == -1).mean()),
                      tend_frac_spatial_T2=float((p2t["tend"] == -1).mean()))
    return world


def train_source_a3(world: World, arm: str):
    thA = world.theta["A"]
    if arm == "R":
        return ChildSource(real_pool(world)[0], thA, "A", "R")
    if arm == "Rjit":
        return ChildSource(real_pool(world)[0], thA, "A", "Rjit", jitter=JITTER_SD)
    if arm == "A_sub":
        return ChildSource(five_pool_tend(), thA, "A", "A_sub")
    if arm == "R_sub":
        return ChildSource(real_pool(world, True)[0], thA, "A", "R_sub")
    raise KeyError(arm)


def learners_a3(world: World, kind: str, tend=None, n: int = 600):
    """Training learners for plan search (train-half theta). kind: real | real_sub | five_sub; tend in {+1,-1} restricts to one tendency."""
    r = stream("train", 9000, f"search/A/{kind}/{tend}")
    thA = world.theta["A"]
    pool = {"real": lambda: real_pool(world)[0], "real_sub": lambda: real_pool(world, True)[0], "five_sub": five_pool_tend}[kind]()
    src = ChildSource(pool, thA, "A", f"search_{kind}")
    idx = np.arange(src.n_pool) if tend is None else np.where(pool["tend"] == tend)[0]
    ci = r.choice(idx, n) if kind != "five_sub" else r.choice(idx, n)
    ti = r.choice(world.th_train, n)
    return src, ci, ti
