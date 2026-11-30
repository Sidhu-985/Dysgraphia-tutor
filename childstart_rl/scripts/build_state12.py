"""Child-start study: build the real-child 12-D initial-state table from Phase 1 outputs (needs the restricted DiaGraMo-derived files).
Rules: docs/STATE12_SOURCE_TABLE.md. All normalisation parameters come from the FIT split only and are applied unchanged to val/test.
Writes (all PRIVATE, git-ignored under outputs/):
  outputs/childstart/state12_table.csv              anonymous id, split, 12 slots, missing flags, dynamics traits (no diagnosis group)
  outputs/childstart/group_labels_analysis_only.csv anonymous id + diagnosis group (analysis only; never packaged, never given to the agent)
  outputs/childstart/state12_summary.json           aggregate counts only
Usage: python scripts/build_state12.py [--base .]"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dgpop.profiles import build_profile_table  # noqa: E402
from dgpop.sim.traits import compute_traits, fit_trait_reference  # noqa: E402

SLOTS = ["prev_score", "stroke_similarity", "spacing_accuracy", "baseline_alignment", "writing_speed", "pressure_variance",
         "retry_count", "fatigue_proxy", "engagement", "improvement_trend", "frustration", "consistency"]
SOURCE = {0: "REAL", 1: "PROXY", 2: "ASSUMED", 3: "ASSUMED", 4: "REAL", 5: "REAL", 6: "ASSUMED", 7: "ASSUMED", 8: "ASSUMED",
          9: "ASSUMED", 10: "ASSUMED", 11: "PROXY"}
# environment neutral start values (pre-trial): F0 = 0.05, E0 = 0.7, Fr0 = 0.05, no retries, no trend; spacing constant 0.5
NEUTRAL = {"spacing_accuracy": 0.5, "retry_count": 0.0, "fatigue_proxy": 0.6 * 0.05, "engagement": 0.7, "improvement_trend": 0.0, "frustration": 0.05}
TRAITS = ["MC", "MS", "PA", "VS", "PH", "AT"]
OSC = r"^element_(speed|precision)_(zz|ul|ll|r|cl)_sum$"          # Phase 1 target `osc_elements` (report.RUBRIC_TARGETS)


def ecdf(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Mid-rank empirical CDF of the FIT reference values, evaluated at x; NaN stays NaN."""
    r = np.sort(ref[np.isfinite(ref)]); n = len(r)
    lo, hi = np.searchsorted(r, x, "left"), np.searchsorted(r, x, "right")
    v = (lo + hi) / 2.0 / n
    return np.where(np.isfinite(x), np.clip(v, 0.5 / n, 1 - 0.5 / n), np.nan)


def build(base: Path):
    tab, _ = build_profile_table(base / "outputs/phase1", yaml.safe_load((base / "configs/phase2.yaml").read_text()))
    raw = pd.read_csv(base / "outputs/phase1/child_features_raw.csv")[["child_id", "speed_gm"]].rename(columns={"speed_gm": "speed_gm_raw"})
    cog = pd.read_csv(base / "outputs/phase1/child_cognitive.csv")
    osc_cols = [c for c in cog.columns if re.match(OSC, c)]
    cog = cog.assign(osc_elements=cog[osc_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1))[["child_id", "osc_elements"]]
    d = tab.merge(raw, on="child_id", how="left").merge(cog, on="child_id", how="left")
    fit = (d.split == "fit").to_numpy()
    out = pd.DataFrame(index=d.index)
    # REAL / PROXY slots (FIT-only parameters)
    out["prev_score"] = ecdf(d.loc[fit, "osc_elements"].to_numpy(float), d["osc_elements"].to_numpy(float))
    out["stroke_similarity"] = 1.0 - ecdf(d.loc[fit, "line_dev_gm"].to_numpy(float), d["line_dev_gm"].to_numpy(float))
    td_fit = d[fit & (d.group == 0)]
    med = td_fit.groupby("grade")["speed_gm_raw"].median()
    out["writing_speed"] = np.clip(d["speed_gm_raw"].to_numpy(float) / d["grade"].map(med).to_numpy(float), 0.0, 2.0)
    out["pressure_variance"] = ecdf(d.loc[fit, "pressure_cv_gm"].to_numpy(float), d["pressure_cv_gm"].to_numpy(float))
    cv = d[["peak_height_cv_gm", "peak_spacing_cv_gm"]].mean(axis=1, skipna=False).to_numpy(float)
    out["consistency"] = 1.0 - ecdf(cv[fit], cv)
    # missing rule: FIT median of the slot + flag (flags are never given to the agent)
    miss = {}
    for s in ("prev_score", "stroke_similarity", "writing_speed", "pressure_variance", "consistency"):
        m = out[s].isna().to_numpy(); miss[s] = m
        out[f"missing_{s}"] = m.astype(int)
        out.loc[m, s] = float(np.nanmedian(out.loc[fit, s]))
    # ASSUMED slots: environment neutral start values (reference only; the environment simulates them itself)
    for s, v in NEUTRAL.items():
        out[s] = v
    out["baseline_alignment"] = out["prev_score"]          # environment rule: baseline_alignment = observed quality + noise (mean 0)
    # dynamics traits (never observed by the agent); incomplete children: FIT median per trait + flag
    ref = fit_trait_reference(d[fit & (d.group == 0) & d.complete])
    tr = compute_traits(d.assign(age=d.age.fillna(d.loc[fit, "age"].median())), ref)
    for t in TRAITS:
        v = tr[t].astype(float); m = ~np.isfinite(v)
        out[f"trait_{t}"] = np.where(m, np.nanmedian(v[fit]), v)
        out[f"missing_trait_{t}"] = m.astype(int)
    out["age"] = np.round(d["age"].fillna(d.loc[fit, "age"].median()).to_numpy(float), 1)
    out["split"] = d["split"].to_numpy()
    # anonymous ids: seeded random permutation, no link to original identifiers is stored anywhere
    perm = np.random.default_rng(20261108).permutation(len(out))
    out["anon_id"] = [f"C{i:03d}" for i in np.argsort(perm) + 1]
    grp = pd.DataFrame({"anon_id": out["anon_id"], "split": out["split"], "group_handwriting_disability": d["group"].to_numpy(int)})
    cols = ["anon_id", "split"] + SLOTS + [c for c in out.columns if c.startswith("missing_")] + [f"trait_{t}" for t in TRAITS] + ["age"]
    out = out[cols].sort_values("anon_id").reset_index(drop=True)
    grp = grp.sort_values("anon_id").reset_index(drop=True)
    summ = dict(n_children=int(len(out)), per_split=out.split.value_counts().to_dict(), source=dict(zip(SLOTS, [SOURCE[i] for i in range(12)])),
                n_real=sum(v == "REAL" for v in SOURCE.values()), n_proxy=sum(v == "PROXY" for v in SOURCE.values()), n_assumed=sum(v == "ASSUMED" for v in SOURCE.values()),
                missing_slot_counts={k: int(v.sum()) for k, v in miss.items()}, missing_trait_counts={t: int(out[f"missing_trait_{t}"].sum()) for t in TRAITS},
                children_with_any_missing=int((out.filter(like="missing_").sum(axis=1) > 0).sum()),
                children_with_any_missing_per_split=out[out.filter(like="missing_").sum(axis=1) > 0].split.value_counts().to_dict(),
                slot_means_per_split={s: out.groupby("split")[s].mean().round(3).to_dict() for s in ("prev_score", "stroke_similarity", "writing_speed", "pressure_variance", "consistency")})
    return out, grp, summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default=str(Path(__file__).resolve().parents[1])); b = Path(ap.parse_args().base)
    o = b / "outputs/childstart"; o.mkdir(parents=True, exist_ok=True)
    out, grp, summ = build(b)
    out.to_csv(o / "state12_table.csv", index=False); grp.to_csv(o / "group_labels_analysis_only.csv", index=False)
    (o / "state12_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("n_children", "per_split", "n_real", "n_proxy", "n_assumed", "missing_slot_counts", "missing_trait_counts", "children_with_any_missing", "children_with_any_missing_per_split")}, indent=1))
