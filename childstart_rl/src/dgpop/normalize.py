"""Age-referenced z-scores from typically developing (TD) children.

The reference (mean-vs-age line and SD) is fitted ONLY on TD children of the 'fit' split, so
validation/test children never influence it. Applied to everyone afterwards.
Optional power transforms (log/logit) are applied before age-referencing for skewed features.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger("dgpop")


class InsufficientReference(ValueError):
    """Too few typical fit-split children to build the age reference."""
AGE_CENTER = 10.0


def apply_transform(v: np.ndarray, kind: str, eps: float = 1e-3) -> np.ndarray:
    v = np.asarray(v, float)
    if kind == "log":
        return np.where(v > 0, np.log(np.where(v > 0, v, 1.0)), np.nan)
    if kind == "logit":
        c = np.clip(v, eps, 1 - eps)
        return np.where(np.isfinite(v), np.log(c / (1 - c)), np.nan)
    if kind in ("none", None):
        return v
    raise ValueError(f"unknown transform '{kind}'")


def _design(age: np.ndarray, deg: int) -> np.ndarray:
    a = np.asarray(age, float) - AGE_CENTER
    return np.vstack([a ** k for k in range(deg + 1)]).T


def fit_reference(df: pd.DataFrame, features: list[str], cfg: dict, split_col: str = "split") -> dict:
    ncfg = cfg["normalization"]
    ref_mask = (df["group"] == 0) & (df[split_col] == "fit")
    ref = df[ref_mask]
    if len(ref) < 20:
        raise InsufficientReference(f"only {len(ref)} TD fit-split children available for the reference; need >= 20")
    deg, eps = ncfg["age_poly_degree"], ncfg["logit_eps"]
    out = {"type": "regression", "n_ref_children": int(len(ref)),
           "age_range": [float(ref["age"].min()), float(ref["age"].max())],
           "age_center": AGE_CENTER, "age_poly_degree": deg, "features": {}}
    for f in features:
        kind = ncfg["transforms"].get(f, "none")
        y = apply_transform(ref[f].to_numpy(), kind, eps)
        a = ref["age"].to_numpy()
        ok = np.isfinite(y) & np.isfinite(a)
        if ok.sum() < 20:
            log.warning("feature %s: only %d usable TD reference values - skipped", f, int(ok.sum()))
            continue
        X = _design(a[ok], deg)
        coef, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
        resid = y[ok] - X @ coef
        sd_const = float(np.std(resid, ddof=X.shape[1]))
        if not np.isfinite(sd_const) or sd_const < 1e-9:
            log.warning("feature %s: zero/undefined spread in the TD reference (SD=%s) - skipped (z-score undefined)", f, sd_const)
            continue
        lr = stats.linregress(a[ok], np.abs(resid))
        entry = {"transform": kind, "coef": coef.tolist(), "sd_model": ncfg["sd_model"], "sd_const": sd_const,
                 "sd_linear": [float(lr.intercept * np.sqrt(np.pi / 2)), float(lr.slope * np.sqrt(np.pi / 2))],
                 "sd_slope_p": float(lr.pvalue), "n": int(ok.sum()),
                 "age_slope_p": float(stats.linregress(a[ok], y[ok]).pvalue),
                 "skew_after_transform": float(stats.skew(y[ok]))}
        out["features"][f] = entry
    return out


def _mu_sd(entry: dict, age: np.ndarray, ref: dict) -> tuple[np.ndarray, np.ndarray]:
    X = _design(age, ref["age_poly_degree"])
    mu = X @ np.asarray(entry["coef"])
    if entry["sd_model"] == "linear":
        b0, b1 = entry["sd_linear"]
        sd = np.maximum(b0 + b1 * np.asarray(age, float), 0.5 * entry["sd_const"])
    else:
        sd = np.full(len(age), entry["sd_const"])
    return mu, sd


def apply_reference(df: pd.DataFrame, ref: dict, cfg: dict) -> pd.DataFrame:
    """Return a frame of z-scores (one column per fitted feature, named z_<feature>)."""
    ncfg = cfg["normalization"]
    age = df["age"].to_numpy(float)
    lo, hi = ref["age_range"]
    n_out = int(((age < lo - 0.5) | (age > hi + 0.5)).sum())
    if n_out:
        log.warning("%d children are >0.5 y outside the reference age range [%.2f, %.2f]: z-scores extrapolate", n_out, lo, hi)
    z = {}
    for f, entry in ref["features"].items():
        y = apply_transform(df[f].to_numpy(), entry["transform"], ncfg["logit_eps"])
        mu, sd = _mu_sd(entry, age, ref)
        zz = (y - mu) / sd
        z["z_" + f] = np.clip(zz, -ncfg["winsor_z"], ncfg["winsor_z"])
    return pd.DataFrame(z, index=df.index)


def normalization_diagnostics(df: pd.DataFrame, z: pd.DataFrame, ref: dict) -> pd.DataFrame:
    rows = []
    fit_td = (df["group"] == 0) & (df["split"] == "fit")
    for f, e in ref["features"].items():
        col = z["z_" + f]
        rows.append({
            "feature": f, "transform": e["transform"], "n_ref": e["n"],
            "age_slope_p": e["age_slope_p"], "sd_slope_p": e["sd_slope_p"],
            "skew_after_transform": e["skew_after_transform"],
            "z_mean_TD_fit": float(col[fit_td].mean()), "z_sd_TD_fit": float(col[fit_td].std()),
            "z_mean_TD_test": float(col[(df["group"] == 0) & (df["split"] == "test")].mean()),
            "z_mean_difficulty_all": float(col[df["group"] == 1].mean()),
            "pct_missing": float(col.isna().mean() * 100),
        })
    return pd.DataFrame(rows)
