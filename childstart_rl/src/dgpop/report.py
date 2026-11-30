"""Feature-validity report: does each extracted feature behave sensibly?

Computed on the FIT split only (so nothing here is tuned on validation/test children):
 - Cohen's d between handwriting-disability and typical children (raw and age-referenced z)
 - Spearman rho with age among typical children
 - Spearman rho with the dataset's own expert/rubric scores (proxy validity for the spacing,
   baseline, fluency and regularity features)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# name -> regex over cognitive-table columns; the target is the row-mean of all matching columns.
# Direction (from Codebook.xlsx): HLS 1 = good ... 5 = poor (higher = WORSE); element_*_sum 0-7 (higher = BETTER).
# Targets used in the pre-registered proxy decision: layout, hls_total (text proxies) and osc_elements (oscillation proxies).
RUBRIC_TARGETS = {
    "layout": r"^hls_(dictat|transcript)_c_page_layout$",
    "hls_total": r"^hls_(dictat|transcript)_sum$",
    "osc_elements": r"^element_(speed|precision)_(zz|ul|ll|r|cl)_sum$",
    # descriptive only (not part of any decision): direction of BACH/HPSQ-C not verified (UNVERIFIED)
    "rubric_gm_mean": r"^element_(speed|precision)_[a-z]+_sum$",
    "bach_dictation_sum": r"^bach_dictation_sum$",
    "hpsqc_sum": r"^hpsqc_sum$",
}


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else np.nan


def _rubric_frame(cog: pd.DataFrame) -> pd.DataFrame:
    import re
    out = pd.DataFrame({"child_id": cog["child_id"]})
    for name, pat in RUBRIC_TARGETS.items():
        cols = [c for c in cog.columns if re.match(pat, c)]
        if cols:
            out[name] = cog[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1) if len(cols) > 1 else pd.to_numeric(cog[cols[0]], errors="coerce")
    return out


def validity_table(child: pd.DataFrame, z: pd.DataFrame, cog: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    fit = child["split"] == "fit"
    rub = _rubric_frame(cog).set_index("child_id")
    rows = []
    for f in features:
        v = child.loc[fit, f]
        zf = z.loc[fit, "z_" + f] if "z_" + f in z else pd.Series(np.nan, index=v.index)
        g = child.loc[fit, "group"]
        row = {"feature": f, "n_fit": int(v.notna().sum()), "pct_missing_all": float(child[f].isna().mean() * 100),
               "pct_zero_all": float((child[f].dropna() == 0).mean() * 100) if child[f].notna().any() else np.nan,
               "d_raw": cohen_d(v[g == 1].to_numpy(), v[g == 0].to_numpy()),
               "d_z": cohen_d(zf[g == 1].to_numpy(), zf[g == 0].to_numpy())}
        td = fit & (child["group"] == 0)
        ok = child.loc[td, f].notna() & child.loc[td, "age"].notna()      # BUGFIX 2026-11-07: children without age made rho NaN
        row["rho_age_TD"] = float(stats.spearmanr(child.loc[td, "age"][ok], child.loc[td, f][ok])[0]) if ok.sum() > 10 else np.nan
        for rname in rub.columns:
            r = rub.reindex(child.loc[fit, "child_id"])[rname].to_numpy()
            x = v.to_numpy()
            m = np.isfinite(r) & np.isfinite(x)
            row[f"rho_{rname}"] = float(stats.spearmanr(x[m], r[m])[0]) if m.sum() > 10 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Pre-registered, mechanical decisions (thresholds live in configs/phase1.yaml: validity_rules)
# ---------------------------------------------------------------------------------------------
def _boot_ci(x: np.ndarray, y: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    rs = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        rs[b] = stats.spearmanr(x[i], y[i])[0]
    return float(np.nanpercentile(rs, 2.5)), float(np.nanpercentile(rs, 97.5))


def _holm(p: np.ndarray) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def proxy_decision(child: pd.DataFrame, cog: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Apply the pre-registered survive/drop rule to each proxy feature (FIT split only)."""
    fit = child["split"] == "fit"
    rub = _rubric_frame(cog).set_index("child_id")
    ids = child.loc[fit, "child_id"]
    rows = []
    for f, spec in rules["proxies"].items():
        x_all = child.loc[fit, f].to_numpy(float)
        row = {"feature": f, "primary_target": spec["primary"], "expected_sign": spec["sign"],
               "pct_missing_all": float(child[f].isna().mean() * 100),
               "pct_zero_all": float((child[f].dropna() == 0).mean() * 100) if child[f].notna().any() else np.nan}
        def pair(tname):
            if tname not in rub.columns:
                return None, None
            y = rub.reindex(ids)[tname].to_numpy(float)
            m = np.isfinite(x_all) & np.isfinite(y)
            return x_all[m], y[m]
        x, y = pair(spec["primary"])
        if x is None or len(x) < rules["min_n"]:
            row.update(n=0 if x is None else len(x), rho=np.nan, p=np.nan, ci_lo=np.nan, ci_hi=np.nan)
        else:
            rho, p = stats.spearmanr(x, y)
            lo, hi = _boot_ci(x, y, rules["bootstrap"], rules["seed"])
            row.update(n=len(x), rho=float(rho), p=float(p), ci_lo=lo, ci_hi=hi)
        sx, sy = pair(spec["secondary"]) if spec.get("secondary") else (None, None)
        row["secondary_rho"] = float(stats.spearmanr(sx, sy)[0]) if sx is not None and len(sx) >= rules["min_n"] else np.nan
        rows.append(row)
    d = pd.DataFrame(rows)
    d["p_holm"] = _holm(d["p"].fillna(1.0).to_numpy())
    out = []
    for _, r in d.iterrows():
        sgn = 1.0 if r["expected_sign"] == "+" else -1.0
        why = []
        if not np.isfinite(r["rho"]):
            why.append("not computable (n too small / target missing)")
        else:
            if sgn * r["rho"] < rules["min_abs_rho"]:
                why.append(f"(a) signed rho {sgn * r['rho']:.2f} < {rules['min_abs_rho']}")
            if not (sgn * r["ci_lo"] > 0 if sgn > 0 else sgn * r["ci_hi"] > 0):
                why.append("(b) bootstrap CI includes 0 or wrong side")
            if r["p_holm"] >= rules["alpha"]:
                why.append(f"(c) Holm p {r['p_holm']:.3f} >= {rules['alpha']}")
        if np.isfinite(r["secondary_rho"]) and -sgn * r["secondary_rho"] >= rules["secondary_opposite_rho"]:
            why.append("(d) secondary target has opposite sign")
        if r["pct_missing_all"] > rules["max_pct_missing"]:
            why.append(f"(e) missing {r['pct_missing_all']:.0f}%")
        if r["pct_zero_all"] > rules["max_pct_zero_proxy"]:
            why.append(f"(e) zeros {r['pct_zero_all']:.0f}%")
        out.append(("SURVIVE" if not why else "DROP", "; ".join(why)))
    d["decision"] = [o[0] for o in out]
    d["reasons"] = [o[1] for o in out]
    return d


def generator_feature_screen(child: pd.DataFrame, features: list[str], rules: dict) -> pd.DataFrame:
    """Outcome-blind screen for features entering the profile generator: missingness, zero-inflation,
    near-duplicates (|Spearman| > cutoff on the FIT split; keep the one with less missingness).
    Group effect sizes are deliberately NOT used for selection."""
    fit = child[child["split"] == "fit"]
    rows = {f: {"feature": f, "pct_missing": float(child[f].isna().mean() * 100),
                "pct_zero": float((child[f].dropna() == 0).mean() * 100) if child[f].notna().any() else np.nan,
                "keep": True, "reason": ""} for f in features}
    for f, r in rows.items():
        if r["pct_missing"] > rules["max_pct_missing"]:
            r["keep"], r["reason"] = False, f"missing {r['pct_missing']:.0f}% > {rules['max_pct_missing']}"
        elif r["pct_zero"] > rules["max_pct_zero_generator"]:
            r["keep"], r["reason"] = False, f"zero-inflated {r['pct_zero']:.0f}% > {rules['max_pct_zero_generator']}"
        elif fit[f].nunique() < 5:
            r["keep"], r["reason"] = False, "almost constant"
    kept = [f for f in features if rows[f]["keep"]]
    cm = fit[kept].corr(method="spearman").abs()
    for i, a in enumerate(kept):
        if not rows[a]["keep"]:
            continue
        for b in kept[i + 1:]:
            if rows[b]["keep"] and cm.loc[a, b] > rules["max_abs_rho_dup"]:
                drop = a if rows[a]["pct_missing"] > rows[b]["pct_missing"] else b
                rows[drop]["keep"], rows[drop]["reason"] = False, f"near-duplicate (|rho|={cm.loc[a, b]:.2f}) of {b if drop == a else a}"
                if drop == a:
                    break
    return pd.DataFrame(rows.values())
