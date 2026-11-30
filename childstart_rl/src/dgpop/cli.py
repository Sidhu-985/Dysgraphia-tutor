"""Command line entry point.   python run_phase1.py <command> [options]

Commands
  inspect            print the real folder/file/column schema (ALWAYS run first; `all` does it for you)
  all                inspect -> (gate) -> extract -> splits -> normalise -> validity report -> manifest
  extract|splits|normalize|report   individual steps (resume-friendly)
  fallback-template  write an empty published-statistics YAML (no numbers invented)
  fallback           build reference + pseudo-children from a filled YAML (data_mode=fallback)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from . import fallback as fb
from .aggregate import assemble_child_table, extract_task_table, find_child_files
from .common import load_config, resolve_data_root, setup_logging, write_csv, write_json
from .inspect_schema import inspect_dataset
from .normalize import apply_reference, fit_reference, normalization_diagnostics
from .normalize import InsufficientReference
from .report import generator_feature_screen, proxy_decision, validity_table
from .splits import check_no_leakage, make_splits
import logging

log = logging.getLogger("dgpop")


def _paths(cfg, args):
    root = Path(args.data_root or cfg["paths"]["data_root"])
    out = Path(args.out_dir or cfg["paths"]["out_dir"]).resolve()
    return root, out


def _manifest(out: Path, cfg: dict, args, mode: str, extra: dict):
    m = {"pipeline_version": __version__, "data_mode": mode, "command": args.command, "argv": sys.argv,
         "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version(),
         "numpy": np.__version__, "pandas": pd.__version__, "seed": cfg["seed"],
         "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16],
         "config": cfg, **extra}
    write_json(out / "run_manifest.json", m)


def cmd_inspect(cfg, args):
    root, out = _paths(cfg, args)
    root = resolve_data_root(root)
    return inspect_dataset(root, cfg, out, n_samples=args.n_samples)


def _load_child_table(out: Path) -> pd.DataFrame:
    return pd.read_csv(out / "child_features_raw.csv")


def cmd_extract(cfg, args, root, out):
    files, source = find_child_files(root, cfg["io"]["source"])
    log.info("extracting from %s files: %d child folders (one child at a time; per-child cache in %s)",
             source.upper(), len(files), out / "cache/task_features")
    only = args.children.split(",") if args.children else None
    task_df = extract_task_table(files, cfg, out, force=args.force, limit=args.limit, only=only)
    write_csv(task_df, out / "task_features.csv", "raw")
    child, cog, info = assemble_child_table(task_df, cfg, root)
    write_csv(child, out / "child_features_raw.csv", "raw")
    write_csv(cog, out / "child_cognitive.csv", "raw")
    return child


def cmd_splits(cfg, args, out, child=None):
    child = _load_child_table(out) if child is None else child
    sp = make_splits(child, cfg, cfg["seed"])
    check_no_leakage(sp)
    write_csv(sp, out / "splits.csv", "raw")
    return sp


def cmd_normalize(cfg, args, out, child=None, sp=None):
    child = _load_child_table(out) if child is None else child
    sp = pd.read_csv(out / "splits.csv") if sp is None else sp
    child = child.drop(columns=[c for c in ("split", "data_mode") if c in child]).merge(sp[["child_id", "split"]], on="child_id")
    feats = list(cfg["child_features"]) + ["sat_ratio"]
    ref = fit_reference(child, feats, cfg)
    z = apply_reference(child, ref, cfg)
    diag = normalization_diagnostics(child, z, ref)
    out_df = pd.concat([child[["child_id", "split", "age", "sex_female", "class", "group", "diagnosis", "site"]
                              + [c for c in ("low_task_count",) if c in child]], z], axis=1)
    write_csv(out_df, out / "child_features_z.csv", "raw")
    write_csv(diag, out / "normalization_diagnostics.csv", "raw")
    write_json(out / "normalization_reference.json", {**ref, "data_mode": "raw",
               "note": "fitted on typical-development children of the FIT split only"})
    log.info("normalisation reference: %d TD fit-split children, %d features", ref["n_ref_children"], len(ref["features"]))
    bad = diag[(diag["z_mean_TD_fit"].abs() > 0.05) | ((diag["z_sd_TD_fit"] - 1).abs() > 0.1)]
    if len(bad):
        log.warning("features whose TD-fit z mean/SD deviate from 0/1 (check missingness/winsorising): %s", bad["feature"].tolist())
    return child, ref, z


def cmd_report(cfg, args, out, child=None, z=None):
    child = _load_child_table(out) if child is None else child
    if "split" not in child:
        child = child.merge(pd.read_csv(out / "splits.csv")[["child_id", "split"]], on="child_id")
    if z is None:
        zdf = pd.read_csv(out / "child_features_z.csv")
        z = zdf.set_index(zdf["child_id"]).reindex(child["child_id"]).reset_index(drop=True)
    cog = pd.read_csv(out / "child_cognitive.csv")
    feats = list(cfg["child_features"]) + ["sat_ratio"]
    vt = validity_table(child.reset_index(drop=True), z.reset_index(drop=True), cog, feats)
    write_csv(vt, out / "feature_validity.csv", "raw")
    rules = cfg["validity_rules"]
    pdn = proxy_decision(child.reset_index(drop=True), cog, rules)
    write_csv(pdn, out / "proxy_decision.csv", "raw")
    scr = generator_feature_screen(child.reset_index(drop=True), list(cfg["child_features"]) + ["sat_ratio"], rules)
    write_csv(scr, out / "generator_feature_screen.csv", "raw")
    log.info("\nPRE-REGISTERED PROXY DECISIONS:\n%s", pdn.round(3).to_string(index=False))
    log.info("\nGENERATOR FEATURE SCREEN:\n%s", scr.round(1).to_string(index=False))
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.float_format", "{:.2f}".format):
        log.info("\nFEATURE VALIDITY (fit split):\n%s", vt.round(2).to_string(index=False))
    return vt


def cmd_all(cfg, args):
    root, out = _paths(cfg, args)
    mode = "raw"
    try:
        root = resolve_data_root(root)
        rep = inspect_dataset(root, cfg, out, n_samples=args.n_samples)
        if not rep["schema_ok"]:
            raise RuntimeError("schema inspection failed; see schema_report.txt")
    except Exception as e:
        if args.fallback_yaml:
            log.warning("RAW MODE UNAVAILABLE (%s) -> switching to FALLBACK MODE using %s", e, args.fallback_yaml)
            return cmd_fallback(cfg, args)
        log.error("raw data unusable (%s). Fix the path/schema, or rerun with --fallback-yaml published_stats.yaml", e)
        return 2
    log.info("\n" + "#" * 78 + "\n# DATA MODE: RAW (individual children from DiaGraMo)\n" + "#" * 78)
    child = cmd_extract(cfg, args, root, out)
    sp = cmd_splits(cfg, args, out, child)
    try:
        child2, ref, z = cmd_normalize(cfg, args, out, child, sp)
    except InsufficientReference as e:
        if args.limit:     # dry run on a handful of children: extraction/aggregation/splits verified, normalisation impossible by design
            log.warning("DRY RUN (--limit %s): %s. Stopping after splits; this is expected, not a failure.", args.limit, e)
            _manifest(out, cfg, args, mode, {"n_children": int(len(child)), "dry_run": True})
            return 0
        raise
    cmd_report(cfg, args, out, child2, z)
    _manifest(out, cfg, args, mode, {"n_children": int(len(child)), "split_counts": sp["split"].value_counts().to_dict(),
                                      "group_counts": child["group"].value_counts().to_dict()})
    log.info("DONE. Outputs in %s", out)
    return 0


def cmd_fallback_template(cfg, args):
    _, out = _paths(cfg, args)
    feats = list(cfg["child_features"])
    fb.write_template(Path(args.yaml or out / "published_stats_template.yaml"), feats)
    return 0


def cmd_fallback(cfg, args):
    _, out = _paths(cfg, args)
    log.info("\n" + "#" * 78 + "\n# DATA MODE: FALLBACK (published summary statistics - NO individual children)\n" + "#" * 78)
    stats = fb.load_summary_stats(Path(args.fallback_yaml or args.yaml))
    ref = fb.reference_from_stats(stats)
    rng = np.random.default_rng(cfg["seed"])
    frames = []
    for g in fb.GROUPS:
        frames.append(fb.sample_pseudo_children(stats, g, args.n_pseudo, (8.0, 12.0), rng))
    pseudo = pd.concat(frames, ignore_index=True)
    z = fb.apply_reference_bands(pseudo, ref)
    write_csv(pd.concat([pseudo, z], axis=1), out / "fallback_pseudo_children.csv", "fallback")
    for g in fb.GROUPS:
        feats = stats["features"]
        write_csv(pd.DataFrame(stats["corr"][g]["R"], index=feats, columns=feats).reset_index().rename(columns={"index": "feature"}),
                  out / f"fallback_corr_{g}.csv", "fallback")
    write_json(out / "fallback_reference.json", {"data_mode": "fallback", "features": stats["features"],
               "dropped_features": stats["dropped"], "verified": stats["verified"],
               "corr_sources": {g: stats["corr"][g]["source"] for g in fb.GROUPS},
               "corr_repaired": {g: stats["corr"][g]["repaired"] for g in fb.GROUPS},
               "bands_typical": stats["groups"]["typical"]})
    _manifest(out, cfg, args, "fallback", {"features": stats["features"], "n_pseudo_per_group": args.n_pseudo,
                                           "verified": stats["verified"]})
    log.warning("FALLBACK outputs are parametric draws, not children: Phase 2 validations that need real individuals "
                "(real-vs-synthetic classifier, TSTR, nearest-neighbour memorisation) will be skipped/flagged.")
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="run_phase1.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["inspect", "all", "extract", "splits", "normalize", "report",
                                       "fallback-template", "fallback"])
    p.add_argument("--config", default=str(Path(__file__).resolve().parents[2] / "configs/phase1.yaml"))
    p.add_argument("--data-root")
    p.add_argument("--out-dir")
    p.add_argument("--limit", type=int, help="process only the first N children (dry run)")
    p.add_argument("--children", help="comma-separated child IDs to process")
    p.add_argument("--force", action="store_true", help="ignore the per-child cache")
    p.add_argument("--n-samples", type=int, default=8, help="handwriting files read by `inspect`")
    p.add_argument("--fallback-yaml", help="published-statistics YAML; used by `fallback` and as automatic fallback in `all`")
    p.add_argument("--yaml", help="path for fallback-template output / fallback input")
    p.add_argument("--n-pseudo", type=int, default=500, help="pseudo-children per group in fallback mode")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    _, out = _paths(cfg, args)
    logfile = setup_logging(out, args.command)
    log.info("dgpop %s | command=%s | log: %s", __version__, args.command, logfile)
    try:
        if args.command == "inspect":
            rep = cmd_inspect(cfg, args)
            return 0 if rep["schema_ok"] else 2
        if args.command == "all":
            return cmd_all(cfg, args)
        if args.command == "fallback-template":
            return cmd_fallback_template(cfg, args)
        if args.command == "fallback":
            return cmd_fallback(cfg, args)
        root, out = _paths(cfg, args)
        if args.command == "extract":
            cmd_extract(cfg, args, resolve_data_root(root), out)
        elif args.command == "splits":
            cmd_splits(cfg, args, out)
        elif args.command == "normalize":
            cmd_normalize(cfg, args, out)
        elif args.command == "report":
            cmd_report(cfg, args, out)
        return 0
    except Exception:
        log.exception("FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())
