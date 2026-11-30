"""Phase 2 data assembly: one row per child with the generator feature vector.

Feature vector = kinematic z-scores that passed the pre-registered screens (Phase 1) +
3 cognitive composites (ASSUMPTION A-LAT) age-referenced on typical FIT-split children only.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .normalize import apply_reference, fit_reference

log = logging.getLogger("dgpop")


def generator_features(phase1_dir: Path) -> list[str]:
    """Mechanical selection: outcome-blind screen survivors minus proxies that DROPPED."""
    scr = pd.read_csv(phase1_dir / "generator_feature_screen.csv")
    keep = scr.loc[scr["keep"].astype(bool), "feature"].tolist()
    pdn = pd.read_csv(phase1_dir / "proxy_decision.csv")
    dropped = set(pdn.loc[pdn["decision"] == "DROP", "feature"])
    out = [f for f in keep if f not in dropped]
    log.info("generator kinematic features: %d (screen kept %d, proxies dropped %s)", len(out), len(keep), sorted(dropped))
    return out


def _cognitive_composites(df: pd.DataFrame, cog: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    comps = cfg["cognitive_composites"]
    parts = sorted({c for v in comps.values() for c in v})
    missing = [c for c in parts if c not in cog.columns]
    if missing:
        raise KeyError(f"cognitive columns missing from child_cognitive.csv: {missing}")
    m = df[["child_id", "age", "group", "split"]].merge(cog[["child_id"] + parts], on="child_id", how="left")
    ref = fit_reference(m, parts, cfg, split_col="split")           # TD children of the FIT split only
    z = apply_reference(m, ref, cfg)
    out = pd.DataFrame({"child_id": m["child_id"]})
    for name, cols in comps.items():
        zc = z[["z_" + c for c in cols]]
        n_ok = zc.notna().sum(axis=1)
        raw = zc.mean(axis=1).where(n_ok >= cfg["min_component_fraction"] * len(cols))
        out[name] = raw.to_numpy()
    # re-standardise composites on TD-FIT so that they are on the same footing as the kinematic z
    td_fit = ((m["group"] == 0) & (m["split"] == "fit")).to_numpy()
    for name in comps:
        mu, sd = out.loc[td_fit, name].mean(), out.loc[td_fit, name].std()
        out[name] = (out[name] - mu) / sd
    return out


def build_profile_table(phase1_dir: Path, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    z = pd.read_csv(phase1_dir / "child_features_z.csv")
    sp = pd.read_csv(phase1_dir / "splits.csv")[["child_id", "split"]]
    cog = pd.read_csv(phase1_dir / "child_cognitive.csv")
    feats = generator_features(phase1_dir)
    df = z.drop(columns=[c for c in ("split",) if c in z]).merge(sp, on="child_id")
    comp = _cognitive_composites(df, cog, cfg)
    tab = pd.DataFrame({"child_id": df["child_id"], "split": df["split"], "group": df["group"].astype(int),
                        "grade": df["class"].astype(int), "age": df["age"]})
    for f in feats:
        tab[f] = df["z_" + f].to_numpy()
    tab = tab.merge(comp, on="child_id")
    names = feats + list(cfg["cognitive_composites"])
    tab["complete"] = tab[names + ["age"]].notna().all(axis=1)
    log.info("profile table: %d children, %d complete cases", len(tab), int(tab["complete"].sum()))
    return tab, names


def split_counts(tab: pd.DataFrame) -> pd.DataFrame:
    return (tab.groupby(["split", "group", "grade"]).agg(n=("child_id", "size"), n_complete=("complete", "sum")).reset_index())
