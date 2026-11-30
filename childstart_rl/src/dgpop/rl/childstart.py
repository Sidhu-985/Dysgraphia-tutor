"""Child-start study: learner source "real_state12" built ONLY from the per-child 12-D table (no raw DiaGraMo files needed).
Each episode starts from one child's real 12-D vector: REAL/PROXY slots (0, 1, 4, 5, 11) are shown at t = 0 and the hidden skill is set
from slot 0 (ASSUMPTION: initial reference skill s_ref = (prev_score - 0.1) / 0.85, clipped to [0.02, 0.98]); fatigue, frustration and
engagement start at the environment's neutral values (ASSUMED slots). Dynamics (family A) are unchanged; the diagnosis group is never used.
Protocol: docs/PREREG_R12_vs_A.md."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .env import ChildSource, split_theta
from .phase5 import EVAL_ID, five_pool
from .seeds import stream

TRAITS = ("MC", "MS", "PA", "VS", "PH", "AT")
S12_KEYS = ("prev_score", "stroke_similarity", "writing_speed", "pressure_variance", "consistency")


def load_table(path) -> pd.DataFrame:
    t = pd.read_csv(path)
    assert not any(c.lower().startswith("group") for c in t.columns), "the diagnosis group must not be in the state table"
    return t


def pool_from_table(t: pd.DataFrame) -> dict:
    p = {k: t[f"trait_{k}"].to_numpy(float) for k in TRAITS}
    p["age"] = t["age"].to_numpy(float)
    for k in S12_KEYS:
        p[f"s12_{k}"] = t[k].to_numpy(float)
    if "lat_F0" in t.columns:                                       # R12E: evidence-based hidden-latent starts (dgpop/startstates.py)
        p["s12_F0"], p["s12_Fr0"], p["s12_E0"] = (t[c].to_numpy(float) for c in ("lat_F0", "lat_Fr0", "lat_E0"))
    return p


def load_theta(path) -> pd.DataFrame:
    return pd.read_csv(path).drop(columns="accepted", errors="ignore")


def build_world(table_path, theta_path, theta_split_seed=12345, frac_train=0.5, ctx_table=None):
    """Minimal world: sources and evaluation sets for the R12-vs-A comparison (compatible with phase5.evaluate_set)."""
    t = load_table(table_path); th = load_theta(theta_path)
    th_train, th_test = split_theta(len(th), theta_split_seed, frac_train)
    fit, held = t[t.split == "fit"].reset_index(drop=True), t[t.split.isin(["val", "test"])].reset_index(drop=True)
    pf, ph = pool_from_table(fit), pool_from_table(held)
    r = lambda nm: stream("eval", EVAL_ID, nm)                      # noqa: E731
    S = {"T2_s12": dict(name="T2_s12", source=ChildSource(ph, th, "A", "T2_s12"), ci=np.repeat(np.arange(len(held)), 5),
                        ti=r("A5/T2/theta").choice(th_test, 5 * len(held)), family="A"),
         "TRAIN_R12": dict(name="TRAIN_R12", source=ChildSource(pf, th, "A", "TRAIN_R12"), ci=r("A5/TR/children").integers(0, len(fit), 400),
                           ti=r("A5/TR/theta").choice(th_train, 400), family="A"),
         "TRAIN_A": dict(name="TRAIN_A5", source=ChildSource(five_pool(), th, "A", "TRAIN_A5"), ci=np.repeat(np.arange(5), 80),
                         ti=r("A5/TA/theta").choice(th_train, 400), family="A")}
    src = {"A": ChildSource(five_pool(), th, "A", "A5"), "R12": ChildSource(pf, th, "A", "real_state12")}
    # validation sets (checkpoint selection / monitoring ONLY: validation children, never the test children)
    val = t[t.split == "val"].reset_index(drop=True)
    S["VAL_s12"] = dict(name="VAL_s12", source=ChildSource(pool_from_table(val), th, "A", "VAL_s12"), ci=np.repeat(np.arange(len(val)), 5),
                        ti=r("CS/VAL/theta").choice(th_train, 5 * len(val)), family="A")
    if ctx_table is not None:                                     # R12E arm and context-varied evaluation sets (exploratory, docs/PREREG_R12E_context_starts.md)
        c = ctx_table; assert not any(x.lower().startswith("group") for x in c.columns)
        cfit, cheld, cval = (c[c.split == "fit"].reset_index(drop=True), c[c.split.isin(["val", "test"])].reset_index(drop=True),
                             c[c.split == "val"].reset_index(drop=True))
        src["R12E"] = ChildSource(pool_from_table(cfit), th, "A", "real_state12_contexts")
        S["T2_s12E"] = dict(name="T2_s12E", source=ChildSource(pool_from_table(cheld), th, "A", "T2_s12E"), ci=np.repeat(np.arange(len(cheld)), 5),
                            ti=r("CS/T2E/theta").choice(th_test, 5 * len(cheld)), family="A")
        S["VAL_s12E"] = dict(name="VAL_s12E", source=ChildSource(pool_from_table(cval), th, "A", "VAL_s12E"), ci=np.repeat(np.arange(len(cval)), 5),
                             ti=r("CS/VALE/theta").choice(th_train, 5 * len(cval)), family="A")
        S["TRAIN_R12E"] = dict(name="TRAIN_R12E", source=src["R12E"], ci=r("CS/TRE/children").integers(0, len(cfit), 400),
                               ti=r("CS/TRE/theta").choice(th_train, 400), family="A")
        for nm in c.context.unique():                              # per-context held-out sets (same children and dynamics draws across contexts)
            sub = cheld[cheld.context == nm].reset_index(drop=True)
            S[f"T2_s12E_{nm}"] = dict(name=f"T2_s12E_{nm}", source=ChildSource(pool_from_table(sub), th, "A", f"T2_s12E_{nm}"),
                                      ci=np.repeat(np.arange(len(sub)), 5), ti=r("CS/T2E/ctxtheta").choice(th_test, 5 * len(sub)), family="A")
    return SimpleNamespace(sets=S, sources=src, th_train=th_train, th_test=th_test,
                           meta=dict(n_fit=len(fit), n_heldout=len(held), n_val=int((t.split == "val").sum()), n_test=int((t.split == "test").sum())))


def default_paths(base: Path):
    """Package layout first (data/), then repository layout (outputs/)."""
    base = Path(base)
    tp = base / "data/state12_table.csv" if (base / "data/state12_table.csv").exists() else base / "outputs/childstart/state12_table.csv"
    hp = base / "data/accepted_params_A.csv" if (base / "data/accepted_params_A.csv").exists() else base / "outputs/phase3/accepted_params_A.csv"
    return tp, hp
