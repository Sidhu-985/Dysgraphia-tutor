"""STEP 1 of every run: look at the folder and print what is ACTUALLY there.

Nothing is assumed: file/column names, delimiter, encoding, units and sampling rate are all
measured. The result gates the rest of the pipeline (schema_ok). Reads at most a handful of
handwriting files (default 8) so it finishes in seconds even on the full 10+ GB download.
"""
from __future__ import annotations

import collections
import logging
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_cognitive, parse_task_filename, site_code, write_json
from .readers import SchemaError, SVC_COLUMNS, read_json_task, read_svc_task, resolve_columns

log = logging.getLogger("dgpop")
KEY_COG_COLS = ["id_participant", "age", "group", "sex_female", "class", "special_care_type", "flag_to_omit_total"]


class _Out:
    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, s: str = ""):
        self.lines.append(s)
        log.info(s)


def _inventory(root: Path) -> dict:
    inv = {}
    for top in sorted(p for p in root.iterdir() if p.is_dir()):
        ext = collections.Counter()
        size = 0
        for dp, _, fn in os.walk(top):
            for f in fn:
                ext[Path(f).suffix.lower() or "(none)"] += 1
                try:
                    size += os.path.getsize(os.path.join(dp, f))
                except OSError:
                    pass
        inv[top.name] = {"extensions": dict(ext), "size_gb": round(size / 1e9, 3)}
    return inv


def _child_dirs(d: Path, ext: str) -> dict[str, list[str]]:
    if not d.is_dir():
        return {}
    return {c.name: sorted(f.name for f in c.glob(ext)) for c in sorted(d.iterdir()) if c.is_dir()}


def _signal_summary(a: dict, tablet_mm: list[float]) -> dict:
    t = a["time"]
    dt = np.diff(t)
    ps = a["pen_status"]
    s = {
        "n": int(len(t)), "duration_s": float(t[-1] - t[0]) if len(t) else None,
        "time_monotonic": bool(np.all(dt >= 0)), "n_nonincreasing_t": int((dt <= 0).sum()),
        "dt_median_ms": float(np.median(dt) * 1000) if len(dt) else None,
        "dt_max_ms": float(dt.max() * 1000) if len(dt) else None,
        "rate_median_hz": float(1 / np.median(dt)) if len(dt) and np.median(dt) > 0 else None,
        "rate_mean_hz": float(len(t) / (t[-1] - t[0])) if len(t) > 1 and t[-1] > t[0] else None,
        "pen_status_values": {str(k): int(v) for k, v in zip(*np.unique(ps[np.isfinite(ps)], return_counts=True))},
        "x_range": [float(np.nanmin(a["x"])), float(np.nanmax(a["x"]))],
        "y_range": [float(np.nanmin(a["y"])), float(np.nanmax(a["y"]))],
        "pressure_range": [float(np.nanmin(a["pressure"])), float(np.nanmax(a["pressure"]))],
        "tilt_range": [float(np.nanmin(a["tilt"])), float(np.nanmax(a["tilt"]))] if np.isfinite(a["tilt"]).any() else None,
        "azimuth_range": [float(np.nanmin(a["azimuth"])), float(np.nanmax(a["azimuth"]))] if np.isfinite(a["azimuth"]).any() else None,
        "nan_fraction": float(np.mean([np.isnan(v).mean() for v in a.values()])),
    }
    W, H = tablet_mm
    s["xy_within_nominal_tablet_area"] = bool(s["x_range"][1] <= W * 1.05 and s["y_range"][1] <= H * 1.05 and
                                              s["x_range"][0] >= -1 and s["y_range"][0] >= -1)
    return s


def inspect_dataset(data_root: Path, cfg: dict, out_dir: Path, n_samples: int = 8) -> dict:
    o = _Out()
    rep: dict = {"data_root": str(data_root), "problems": [], "warnings": []}
    o("=" * 78)
    o(f"SCHEMA INSPECTION  -  {data_root}")
    o("=" * 78)

    # 1 ---- folder inventory
    inv = _inventory(data_root)
    rep["inventory"] = inv
    o("\n[1] Top-level folders (extension counts, size)")
    for k, v in inv.items():
        o(f"   {k:<10} {v['size_gb']:>8.2f} GB   {v['extensions']}")

    # 2 ---- handwriting file catalogue
    jdir = data_root / "data/processed_data/handwriting_data/data_JSON"
    sdir = data_root / "data/raw_data/handwriting_data/data_SVC"
    jc, sc = _child_dirs(jdir, "*.json"), _child_dirs(sdir, "*.svc")
    rep["n_children_json"], rep["n_children_svc"] = len(jc), len(sc)
    o(f"\n[2] Handwriting folders\n   processed JSON: {len(jc)} child folders, {sum(map(len, jc.values()))} files   ({jdir})")
    o(f"   raw SVC       : {len(sc)} child folders, {sum(map(len, sc.values()))} files   ({sdir})")
    if not jc and not sc:
        rep["problems"].append("no handwriting files found in data_JSON or data_SVC")
    if jc and sc and set(jc) != set(sc):
        rep["warnings"].append(f"JSON/SVC child sets differ: only-JSON={sorted(set(jc)-set(sc))[:8]} only-SVC={sorted(set(sc)-set(jc))[:8]}")
    ref = jc or sc
    cat = collections.defaultdict(int)
    unparsed = []
    per_child = []
    for cid, files in ref.items():
        per_child.append(len(files))
        for f in files:
            m = parse_task_filename(f, cfg)
            if m is None:
                unparsed.append(f)
                continue
            cat[(m["task_no"], m["task_name"], m["family"], m["mode"])] += 1
    o("   task catalogue (task_no, name, family, mode -> number of children):")
    for (no, name, fam, mode), n in sorted(cat.items()):
        o(f"     TSK{no:<3} {name:<28} {fam:<9} {mode:<8} {n:>4}")
    pc = np.array(per_child) if per_child else np.array([0])
    o(f"   files per child: min {pc.min()}  median {int(np.median(pc))}  max {pc.max()}   |   unparsed file names: {len(unparsed)}")
    if unparsed:
        rep["warnings"].append(f"{len(unparsed)} files do not match the expected naming pattern, e.g. {unparsed[:3]}")
    rep["task_catalogue"] = {f"TSK{k[0]}|{k[1]}|{k[2]}|{k[3]}": v for k, v in cat.items()}
    rep["files_per_child"] = {"min": int(pc.min()), "median": float(np.median(pc)), "max": int(pc.max())}

    # 3 ---- sample files: real schema, units, sampling
    o(f"\n[3] Sampling up to {n_samples} handwriting files (schema, units, sampling rate)")
    sample_children = list(ref)[:: max(1, len(ref) // max(1, n_samples))][:n_samples]
    aliases = cfg["signal"]["columns"]
    samples = []
    twin_checked = False
    for cid in sample_children:
        files = ref[cid]
        if not files:
            continue
        base = jdir if jc else sdir
        smallest = min(files, key=lambda f: (base / cid / f).stat().st_size)   # cheapest file to parse
        path = base / cid / smallest
        try:
            if path.suffix.lower() == ".json":
                import json
                with open(path, "r", encoding="utf-8") as fh:
                    obj = json.load(fh)
                top_keys = list(obj.keys())
                data_keys = list(obj.get("data", {}).keys())
                if not twin_checked:
                    o(f"   JSON top-level keys: {top_keys} | meta_data keys: {list(obj.get('meta_data', {}).keys())} | data keys: {data_keys}")
                res = resolve_columns(data_keys, aliases)
                if not twin_checked:
                    o(f"   resolved columns: {res}")
                a = read_json_task(path, aliases)
            else:
                a = read_svc_task(path)
            s = _signal_summary(a, cfg["signal"]["tablet_area_mm"])
            s["file"] = f"{cid}/{smallest}"
            samples.append(s)
            o(f"   {cid}/{smallest[:44]:<44} n={s['n']:>6} dur={s['duration_s']:.1f}s dt~{s['dt_median_ms']:.2f}ms "
              f"({s['rate_median_hz']:.0f} Hz median, {s['rate_mean_hz']:.0f} Hz mean)")
            o(f"      pen_status={s['pen_status_values']} x={np.round(s['x_range'],1).tolist()} y={np.round(s['y_range'],1).tolist()} "
              f"pressure={np.round(s['pressure_range'],0).tolist()} tilt={s['tilt_range']} azimuth={s['azimuth_range']} NaN={s['nan_fraction']:.3f}")
            # SVC twin check (column order)
            if not twin_checked and jc and sc and cid in sc and smallest.replace(".json", ".svc") in sc[cid]:
                svc = read_svc_task(sdir / cid / smallest.replace(".json", ".svc"))
                same = all(np.allclose(svc[c], a[c], atol=1e-6, equal_nan=True) for c in SVC_COLUMNS if c in a)
                o(f"   SVC<->JSON twin check on {smallest}: columns {SVC_COLUMNS} identical = {same}")
                if not same:
                    rep["problems"].append("SVC column order does not match JSON twin")
                twin_checked = True
        except (SchemaError, Exception) as e:
            rep["problems"].append(f"cannot read sample {path.name}: {e}")
            o(f"   !! cannot read {path.name}: {e}")
    rep["samples"] = samples
    if samples:
        rates = [s["rate_median_hz"] for s in samples if s["rate_median_hz"]]
        o(f"   -> median sampling rate across samples: {np.median(rates):.0f} Hz "
          f"(project description says ~167 Hz average; gaps while the pen is out of range lower the mean)")
        if not all(s["xy_within_nominal_tablet_area"] for s in samples):
            rep["warnings"].append("some x/y values fall outside the nominal tablet area -> check cfg.signal.xy_unit (mm assumed)")
        if not all(s["time_monotonic"] for s in samples):
            rep["warnings"].append("non-monotonic time stamps in some samples (cleaning step removes them)")
        if not any("1.0" in s["pen_status_values"] for s in samples):
            rep["problems"].append("no pen_status==1 found; cfg.signal.pen_down_value may be wrong")
        if not any("0.0" in s["pen_status_values"] for s in samples):
            rep["warnings"].append("no in-air (pen_status==0) samples in the sampled files; pause features depend on them")

    # 4 ---- cognitive / demographic table
    o("\n[4] Cognitive / demographic table")
    try:
        cog, info = load_cognitive(data_root, cfg)
        rep["cognitive"] = info
        o(f"   {info['path']}\n   encoding={info['encoding']} delimiter='{info['delimiter']}' decimal='{info['decimal']}' rows={info['n_rows']} cols={info['n_cols']}")
        miss = [c for c in KEY_COG_COLS if c not in cog.columns]
        o(f"   key columns present: {[c for c in KEY_COG_COLS if c in cog.columns]}   MISSING: {miss}")
        if any(c in miss for c in ("id_participant", "age", "group")):
            rep["problems"].append(f"cognitive table lacks required columns {miss}")
        prefixes = collections.Counter(re.split(r"[_]", c)[0] for c in cog.columns)
        o(f"   column families (prefix: count): {dict(prefixes.most_common(12))}")
        if "group" in cog:
            o(f"   group value counts (all rows): {cog['group'].value_counts(dropna=False).to_dict()}   (codebook: 1 = handwriting disabilities, 0 = typical)")
        if "flag_to_omit_total" in cog:
            o(f"   flag_to_omit_total: {cog['flag_to_omit_total'].value_counts(dropna=False).to_dict()}")
            kept = cog[cog["flag_to_omit_total"].fillna(0) == 0]
        else:
            kept = cog
        o(f"   rows after dropping flagged: {len(kept)}")
        if {"group", "class"} <= set(kept.columns):
            o("   group x grade (class) after exclusions:\n" + "      " + kept.groupby(["group", "class"]).size().to_string().replace("\n", "\n      "))
        if "age" in kept:
            o(f"   age (years): min {kept['age'].min():.2f}  median {kept['age'].median():.2f}  max {kept['age'].max():.2f}  missing {kept['age'].isna().sum()}")
        n_dup = int(kept["id_participant"].duplicated().sum())
        n_noage = int(kept["age"].isna().sum()) if "age" in kept else 0
        n_nogrp = int(kept["group"].isna().sum()) if "group" in kept else 0
        o(f"   data-quality checks on kept rows: duplicate IDs={n_dup}  missing age={n_noage}  missing group={n_nogrp}")
        if n_dup:
            rep["warnings"].append(f"{n_dup} duplicate participant row(s) (identical duplicates are dropped; conflicting ones stop the run)")
        if n_noage:
            rep["warnings"].append(f"{n_noage} children lack age -> excluded from age-referencing (z = NaN)")
        rep["cohort_after_exclusions"] = int(len(kept))
        rep["group_counts_after_exclusions"] = {str(k): int(v) for k, v in kept["group"].value_counts().items()} if "group" in kept else {}
        ids_cog = set(kept["id_participant"].astype(str))   # set(): duplicates collapse
        ids_hw = set(ref)
        o(f"   IDs: cohort={len(ids_cog)}  with handwriting={len(ids_hw)}  both={len(ids_cog & ids_hw)}  "
          f"cohort-without-handwriting={len(ids_cog - ids_hw)}  handwriting-not-in-cohort={len(ids_hw - ids_cog)}")
        o(f"   site codes (ID prefix) in cohort: {dict(collections.Counter(map(site_code, ids_cog)).most_common(20))}")
        rep["id_overlap"] = {"both": len(ids_cog & ids_hw), "cohort_only": sorted(ids_cog - ids_hw)[:30], "hw_only": sorted(ids_hw - ids_cog)[:30]}
        if len(ids_cog & ids_hw) < 30:
            rep["problems"].append("fewer than 30 children have both handwriting and cognitive data")
    except Exception as e:
        rep["problems"].append(f"cognitive table: {e}")
        o(f"   !! {e}")

    rep["schema_ok"] = not rep["problems"]
    o("\n[5] VERDICT")
    for p in rep["problems"]:
        o(f"   PROBLEM : {p}")
    for w in rep["warnings"]:
        o(f"   warning : {w}")
    o("   schema_ok = " + str(rep["schema_ok"]) + ("   -> continuing" if rep["schema_ok"] else "   -> STOPPING (fix the above or use fallback mode)"))
    write_json(out_dir / "schema_report.json", rep)
    (out_dir / "schema_report.txt").write_text("\n".join(o.lines), encoding="utf-8")
    return rep
