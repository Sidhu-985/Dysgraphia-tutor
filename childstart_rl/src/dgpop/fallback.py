"""FALLBACK MODE: use published summary statistics instead of raw data.

No number is shipped here. `write_template` creates a YAML with every statistic set to null and a
mandatory `source` field per age band; `load_summary_stats` refuses statistics without a source,
drops features with missing values (with a log line), repairs non-PSD correlation matrices, and
tags everything it produces with data_mode='fallback'.

Limits (also stated in the README): a Gaussian/copula built from published means, SDs and
correlations cannot support the real-vs-synthetic classifier, the train-on-synthetic/test-on-real
check, or the nearest-neighbour memorisation test of Phase 2: there are no individual children.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger("dgpop")
GROUPS = ("typical", "handwriting_difficulty")


def write_template(path: Path, features: list[str]) -> None:
    tpl = {
        "meta": {
            "instructions": ("Copy statistics ONLY from sources you have read and can cite. Leave a value null if unknown; "
                             "features with any null mean/SD are dropped. Every age band needs a non-empty `source`. "
                             "Set verified: true only after a second team member re-checked each number against the paper."),
            "verified": False,
            "stats_scale": "raw",   # statistics are on the raw feature scale; no transform is applied in fallback mode
        },
        "features": list(features),
        "groups": {
            g: {"age_bands": [
                {"age_min": 8.0, "age_max": 9.0, "n": None, "source": "", "mean": {f: None for f in features},
                 "sd": {f: None for f in features}},
                {"age_min": 9.0, "age_max": 10.0, "n": None, "source": "", "mean": {f: None for f in features},
                 "sd": {f: None for f in features}},
                {"age_min": 10.0, "age_max": 12.0, "n": None, "source": "", "mean": {f: None for f in features},
                 "sd": {f: None for f in features}},
            ]} for g in GROUPS
        },
        "correlations": {g: {"source": "", "matrix": None} for g in GROUPS},   # matrix: list of lists in `features` order
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(tpl, f, sort_keys=False, allow_unicode=True)
    log.info("wrote fallback template %s (all statistics null - nothing invented)", path)


def nearest_psd_corr(R: np.ndarray) -> tuple[np.ndarray, bool]:
    R = (R + R.T) / 2
    w, V = np.linalg.eigh(R)
    if w.min() >= 1e-8:
        return R, False
    w = np.clip(w, 1e-6, None)
    R2 = (V * w) @ V.T
    d = np.sqrt(np.diag(R2))
    R2 = R2 / np.outer(d, d)
    np.fill_diagonal(R2, 1.0)
    return R2, True


def load_summary_stats(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    feats_all = list(raw["features"])
    if not raw.get("meta", {}).get("verified", False):
        log.warning("FALLBACK statistics are marked verified=false -> every downstream result is UNVERIFIED")
    usable = set(feats_all)
    for g in GROUPS:
        bands = raw["groups"].get(g, {}).get("age_bands", [])
        if not bands:
            raise ValueError(f"group '{g}' has no age_bands")
        for b in bands:
            if not str(b.get("source", "")).strip():
                raise ValueError(f"group '{g}' band {b.get('age_min')}-{b.get('age_max')}: empty `source` - cite where the numbers come from")
            for f in feats_all:
                m, s = b["mean"].get(f), b["sd"].get(f)
                if m is None or s is None or not np.isfinite(m) or not np.isfinite(s):
                    usable.discard(f)
                elif s <= 0:
                    raise ValueError(f"non-positive SD for {f} in group '{g}' band {b['age_min']}-{b['age_max']}")
    feats = [f for f in feats_all if f in usable]
    dropped = [f for f in feats_all if f not in usable]
    if dropped:
        log.warning("fallback: dropped %d features with missing statistics: %s", len(dropped), dropped)
    if len(feats) < 2:
        raise ValueError("fewer than 2 features have complete statistics in every band; fill in the YAML")
    out = {"mode": "fallback", "features": feats, "dropped": dropped, "groups": {}, "corr": {},
           "verified": bool(raw["meta"].get("verified", False))}
    for g in GROUPS:
        bands = sorted(raw["groups"][g]["age_bands"], key=lambda b: b["age_min"])
        out["groups"][g] = bands
        c = raw.get("correlations", {}).get(g, {})
        if c.get("matrix") is None:
            log.warning("fallback: no correlation matrix for '%s' -> identity (independent features). This UNDERSTATES "
                        "real dependence; Phase 2 results using it must say so.", g)
            out["corr"][g] = {"R": np.eye(len(feats)), "source": "none (identity)", "repaired": False}
            continue
        M = np.asarray(c["matrix"], float)
        idx = [feats_all.index(f) for f in feats]
        M = M[np.ix_(idx, idx)]
        if not np.allclose(M, M.T, atol=1e-6) or not np.allclose(np.diag(M), 1.0, atol=1e-6) or np.abs(M).max() > 1 + 1e-9:
            raise ValueError(f"correlation matrix for '{g}' is not symmetric / unit-diagonal / within [-1, 1]")
        R, repaired = nearest_psd_corr(M)
        if repaired:
            log.warning("fallback: correlation matrix for '%s' was not positive semi-definite; repaired to nearest PSD", g)
        out["corr"][g] = {"R": R, "source": c.get("source", ""), "repaired": repaired}
    return out


def _interp(bands: list[dict], feat: str, key: str, age: np.ndarray) -> np.ndarray:
    mid = np.array([(b["age_min"] + b["age_max"]) / 2 for b in bands])
    val = np.array([b[key][feat] for b in bands], float)
    return np.interp(age, mid, val)       # linear between band mid-points, flat outside


def reference_from_stats(stats: dict) -> dict:
    """Normalisation reference built from the TD age bands (same z-score definition as raw mode)."""
    return {"type": "bands", "features": stats["features"], "bands": stats["groups"]["typical"]}


def apply_reference_bands(df: pd.DataFrame, ref: dict) -> pd.DataFrame:
    age = df["age"].to_numpy(float)
    z = {}
    for f in ref["features"]:
        mu = _interp(ref["bands"], f, "mean", age)
        sd = _interp(ref["bands"], f, "sd", age)
        z["z_" + f] = (df[f].to_numpy(float) - mu) / sd
    return pd.DataFrame(z, index=df.index)


def sample_pseudo_children(stats: dict, group: str, n: int, age_range: tuple[float, float], rng: np.random.Generator) -> pd.DataFrame:
    """Draw n pseudo-children from the published statistics (multivariate normal on raw scale).
    Marked is_synthetic=1; intended only as a parametric sampler for Phase 2 fallback mode."""
    feats = stats["features"]
    age = rng.uniform(*age_range, size=n)
    mu = np.column_stack([_interp(stats["groups"][group], f, "mean", age) for f in feats])
    sd = np.column_stack([_interp(stats["groups"][group], f, "sd", age) for f in feats])
    R = stats["corr"][group]["R"]
    zs = rng.multivariate_normal(np.zeros(len(feats)), R, size=n)
    df = pd.DataFrame(mu + sd * zs, columns=feats)
    df.insert(0, "age", age)
    df.insert(1, "group", 0 if group == "typical" else 1)
    df["is_synthetic"] = 1
    return df
