"""Task-level table -> one row per child (compact feature CSV), plus cohort assembly."""
from __future__ import annotations

import gc
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_cognitive, parse_task_filename, site_code, write_csv
from .features import task_features
from .readers import SchemaError, read_task

log = logging.getLogger("dgpop")


def find_child_files(data_root: Path, source: str) -> tuple[dict[str, list[Path]], str]:
    """Map child id -> list of task files. source: auto|json|svc."""
    json_dir = data_root / "data/processed_data/handwriting_data/data_JSON"
    svc_dir = data_root / "data/raw_data/handwriting_data/data_SVC"
    if source == "auto":
        source = "json" if json_dir.is_dir() and any(json_dir.iterdir()) else "svc"
    d, ext = (json_dir, "*.json") if source == "json" else (svc_dir, "*.svc")
    if not d.is_dir():
        raise FileNotFoundError(f"{source} handwriting folder not found: {d}")
    out = {}
    for child in sorted(p for p in d.iterdir() if p.is_dir()):
        files = sorted(child.glob(ext))
        if files:
            out[child.name] = files
    return out, source


def extract_task_table(files_by_child: dict[str, list[Path]], cfg: dict, out_dir: Path,
                       force: bool = False, limit: int | None = None,
                       only: list[str] | None = None) -> pd.DataFrame:
    """One child at a time, one file at a time. Per-child results are cached as small CSVs so an
    interrupted run resumes where it stopped (use --force to recompute)."""
    cache = out_dir / "cache" / "task_features"
    cache.mkdir(parents=True, exist_ok=True)
    ids = [c for c in files_by_child if (not only or c in only)]
    if limit:
        ids = ids[:limit]
    frames = []
    for i, cid in enumerate(ids, 1):
        cpath = cache / f"{cid}.csv"
        if cpath.exists() and not force:
            frames.append(pd.read_csv(cpath))
            continue
        rows = []
        for f in files_by_child[cid]:
            meta = parse_task_filename(f.name, cfg)
            if meta is None:
                log.warning("skip (unrecognised file name): %s", f.name)
                continue
            try:
                arr = read_task(f, cfg["signal"]["columns"])
                feat = task_features(arr, meta["family"], cfg)
            except SchemaError as e:
                log.error("SCHEMA problem in %s: %s", f.name, e)
                raise
            except Exception as e:   # one bad file must not kill a 6-hour run
                log.warning("feature extraction failed for %s: %s", f.name, e)
                feat = {"error": str(e)[:120]}
            rows.append({**{k: meta[k] for k in ("child_id", "task_no", "task_name", "family", "mode", "element")}, **feat})
            del arr
        gc.collect()
        df = pd.DataFrame(rows)
        df.to_csv(cpath, index=False)
        frames.append(df)
        if i % 10 == 0 or i == len(ids):
            log.info("extracted %d/%d children (last: %s, %d task files)", i, len(ids), cid, len(rows))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _task_filter(df: pd.DataFrame, task_set: str, mode: str, cfg: dict) -> pd.DataFrame:
    fams = [f for f in cfg["task_families"] if f != "rcft"] if task_set == "all" else \
        cfg["task_sets"].get(task_set, [task_set])
    sub = df[df["family"].isin(fams)]
    if mode != "any":
        sub = sub[sub["mode"] == mode]
    return sub


def aggregate_children(task_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    spec = cfg["child_features"]
    rows = []
    for cid, g in task_df.groupby("child_id"):
        row = {"child_id": cid, "n_task_files": len(g),
               "n_tasks_with_signal": int(g["duration_s"].notna().sum()) if "duration_s" in g else 0}
        for name, (tset, col, agg, mode) in spec.items():
            sub = _task_filter(g, tset, mode, cfg)
            vals = pd.to_numeric(sub[col], errors="coerce").dropna() if col in sub else pd.Series(dtype=float)
            row[name] = float(getattr(np, agg)(vals)) if len(vals) else np.nan
        # speed-accuracy trade-off: precise/fast speed ratio on matched elements (ss, ll, cl)
        ratios = []
        for el in ("ss", "ll", "cl"):
            f = g[(g["element"] == el) & (g["mode"] == "fast")]["speed_mean_mm_s"].dropna()
            p = g[(g["element"] == el) & (g["mode"] == "precise")]["speed_mean_mm_s"].dropna()
            if len(f) and len(p) and f.iloc[0] > 0:
                ratios.append(p.iloc[0] / f.iloc[0])
        row["sat_ratio"] = float(np.median(ratios)) if ratios else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


COG_PATTERNS = (
    r"^(wj_.*_sum_hs|rcft_task00[12]_sum_hs|bach_.*_sum_hs|hpsqc_(sum|average|legibility_sum|performance_time_sum|wellbeing_sum)"
    r"|hls_dictat_.*|hls_transcript_.*|bach_dictation_sum|dib_transription_sum|element_(speed|precision)_[a-z]+_(sum|count|fluency_l|fluency_s|shape|gaps))$"
)


def merge_duplicate_rows(d: pd.DataFrame, ignore: tuple[str, ...] = ()) -> pd.DataFrame:
    """Rows sharing a child_id are merged column-wise (first non-null value wins). If two rows hold
    DIFFERENT non-null values in the same column the data are contradictory and we stop instead of
    guessing. In the real v2 download one child appears twice: one row carries the HLS ratings, the
    other has them empty (plus a different participant_count)."""
    dup = d["child_id"].duplicated(keep=False)
    if not dup.any():
        return d
    cols = [c for c in d.columns if c not in ignore and c != "child_id"]
    conflicts = []
    for cid, g in d[dup].groupby("child_id"):
        for c in cols:
            vals = g[c].dropna().unique()
            if len(vals) > 1:
                conflicts.append((cid, c, list(vals)[:3]))
    if conflicts:
        raise SchemaError(f"duplicate child IDs with CONFLICTING non-null values: {conflicts[:5]}")
    ids = sorted(d.loc[dup, "child_id"].unique())
    merged = d[dup].groupby("child_id", sort=False).first().reset_index()
    out = pd.concat([d[~dup], merged], ignore_index=True)[d.columns]
    log.warning("cognitive table: %d duplicated child ID(s) %s merged column-wise (complementary, non-conflicting rows)", len(ids), ids)
    return out


def build_cohort(data_root: Path, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (cohort demographics+diagnosis, cognitive/rubric scores, load info)."""
    raw, info = load_cognitive(data_root, cfg)
    need = ["id_participant", "age", "group"]
    miss = [c for c in need if c not in raw.columns]
    if miss:
        raise SchemaError(f"cognitive CSV lacks required columns {miss}; columns start with {list(raw.columns)[:15]}")
    d = raw.copy()
    d["child_id"] = d["id_participant"].astype(str)
    flag = d["flag_to_omit_total"] if "flag_to_omit_total" in d else pd.Series(0, index=d.index)
    d["flagged_omit"] = flag.fillna(0).astype(int)
    info["n_flagged"] = int(d["flagged_omit"].sum())
    if not cfg["io"]["include_flagged_children"]:
        d = d[d["flagged_omit"] == 0]
    d = d[d["group"].isin([0, 1])].copy()
    d = merge_duplicate_rows(d, ignore=("participant_count",))
    no_age = d["age"].isna()
    if no_age.any():
        log.warning("%d children have NO age (%s): kept, but excluded from the normalisation reference and their z-scores are NaN",
                    int(no_age.sum()), sorted(d.loc[no_age, "child_id"])[:10])
    info["n_missing_age"] = int(no_age.sum())
    d["diagnosis"] = d["group"].map({0: "typical", 1: "handwriting_disability"})
    d["site"] = d["child_id"].map(site_code)
    demo_cols = [c for c in ("child_id", "site", "age", "sex_female", "class", "group", "diagnosis",
                             "special_care_type", "special_care_type_dysgraphia", "special_care_type_dyslexia",
                             "special_care_type_dyscalculia", "special_care_type_dysortographia",
                             "special_care_type_dyspraxia", "flagged_omit") if c in d.columns]
    import re
    cog_cols = [c for c in d.columns if re.match(COG_PATTERNS, c)]
    return d[demo_cols].reset_index(drop=True), d[["child_id"] + cog_cols].reset_index(drop=True), info


def assemble_child_table(task_df, cfg, data_root: Path):
    """Join per-child kinematic features to demographics/diagnosis. Reports every exclusion."""
    cohort, cog, info = build_cohort(data_root, cfg)
    feats = aggregate_children(task_df, cfg)
    have_hw = set(feats["child_id"])
    in_cohort = set(cohort["child_id"])
    log.info("cohort rows after exclusions: %d | children with handwriting features: %d | in both: %d",
             len(in_cohort), len(have_hw), len(in_cohort & have_hw))
    for label, ids in (("in cohort CSV but no handwriting features", sorted(in_cohort - have_hw)),
                       ("handwriting features but not in analysed cohort (flagged/unlabelled/absent)", sorted(have_hw - in_cohort))):
        if ids:
            log.warning("%d children %s: %s%s", len(ids), label, ids[:12], " ..." if len(ids) > 12 else "")
    m = cohort.merge(feats, on="child_id", how="inner")
    m["low_task_count"] = (m["n_tasks_with_signal"] < cfg["min_tasks_per_child"]).astype(int)
    if m["low_task_count"].sum():
        log.warning("%d children have < %d usable task files (kept, flagged low_task_count=1)",
                    int(m["low_task_count"].sum()), cfg["min_tasks_per_child"])
    cog = cog[cog["child_id"].isin(m["child_id"])]
    return m, cog, info
