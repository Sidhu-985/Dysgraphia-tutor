"""End-to-end tests on the synthetic DiaGraMo-shaped folder."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dgpop import fallback as fb
from dgpop.cli import main
from synth import build_dataset

CFG = str(Path(__file__).resolve().parents[1] / "configs/phase1.yaml")


def _run(args):
    return main(args)


def test_inspect_reports_real_structure(synth_root, tmp_path):
    root, df = synth_root
    rc = _run(["inspect", "--config", CFG, "--data-root", str(root), "--out-dir", str(tmp_path)])
    assert rc == 0
    rep = json.loads((tmp_path / "schema_report.json").read_text())
    assert rep["schema_ok"] and rep["n_children_json"] == 80
    assert rep["cognitive"]["delimiter"] == ";" and rep["cognitive"]["encoding"] in ("cp1250", "utf-8-sig", "latin-1")
    assert rep["samples"] and rep["samples"][0]["pen_status_values"]
    assert (tmp_path / "schema_report.txt").read_text().count("TSK") > 5


def test_inspect_gates_on_broken_schema(tmp_path):
    root = tmp_path / "bad" / "DiaGraMo-project"
    build_dataset(root, n_children=40, seed=2, rename_pressure=True)
    rc = _run(["inspect", "--config", CFG, "--data-root", str(root), "--out-dir", str(tmp_path / "o")])
    assert rc == 2
    rep = json.loads((tmp_path / "o" / "schema_report.json").read_text())
    assert not rep["schema_ok"] and any("pressure" in p for p in rep["problems"])
    assert _run(["all", "--config", CFG, "--data-root", str(root), "--out-dir", str(tmp_path / "o2")]) == 2   # gate blocks extraction


def test_inspect_missing_folder_gives_clear_error(tmp_path):
    rc = _run(["all", "--config", CFG, "--data-root", str(tmp_path / "nope"), "--out-dir", str(tmp_path / "o")])
    assert rc == 2


def test_full_pipeline_raw_mode(synth_root, tmp_path):
    root, df = synth_root
    out = tmp_path / "out"
    assert _run(["all", "--config", CFG, "--data-root", str(root), "--out-dir", str(out)]) == 0
    tf = pd.read_csv(out / "task_features.csv")
    ch = pd.read_csv(out / "child_features_raw.csv")
    z = pd.read_csv(out / "child_features_z.csv")
    sp = pd.read_csv(out / "splits.csv")
    man = json.loads((out / "run_manifest.json").read_text())
    # mode is logged everywhere
    assert man["data_mode"] == "raw"
    for d in (tf, ch, z, sp):
        assert (d["data_mode"] == "raw").all()
    # exclusions: flagged children (i % 37 == 36 -> 2 of 80) removed
    assert len(ch) == 80 - int(df["flag_to_omit_total"].sum())
    assert set(ch["child_id"]).isdisjoint(set(df.loc[df["flag_to_omit_total"] == 1, "id_participant"]))
    # per-child memory-light: 12 task files per child
    assert tf.groupby("child_id").size().eq(12).all()
    # splits: disjoint, cover cohort, stratified
    assert sp["child_id"].is_unique and set(sp["child_id"]) == set(ch["child_id"])
    assert {"fit", "val", "test"} == set(sp["split"])
    # z-scores: TD fit children centred; difficulty group slower (negative z on speed) in synthetic data
    td = (z["group"] == 0) & (z["split"] == "fit")
    assert abs(z.loc[td, "z_speed_gm"].mean()) < 0.1
    assert z.loc[z["group"] == 1, "z_speed_gm"].mean() < z.loc[z["group"] == 0, "z_speed_gm"].mean()
    # normalisation reference uses fit-split TD only
    ref = json.loads((out / "normalization_reference.json").read_text())
    assert ref["n_ref_children"] == int(td.sum())
    # validity table + diagnostics exist and are sane
    vt = pd.read_csv(out / "feature_validity.csv")
    assert vt.loc[vt["feature"] == "speed_gm", "d_raw"].iloc[0] < -0.5
    assert vt.loc[vt["feature"] == "pressure_cv_gm", "d_raw"].iloc[0] > 0.5
    assert (out / "normalization_diagnostics.csv").exists() and (out / "child_cognitive.csv").exists()
    assert list((out / "logs").glob("*.log"))


def test_resume_uses_cache_and_force_recomputes(synth_root, tmp_path):
    root, _ = synth_root
    out = tmp_path / "out"
    assert _run(["extract", "--config", CFG, "--data-root", str(root), "--out-dir", str(out), "--limit", "6"]) == 0
    c0 = out / "cache/task_features"
    first = sorted(c0.glob("*.csv"))
    assert len(first) == 6
    m0 = {p.name: p.stat().st_mtime_ns for p in first}
    time.sleep(0.05)
    assert _run(["extract", "--config", CFG, "--data-root", str(root), "--out-dir", str(out), "--limit", "6"]) == 0
    assert {p.name: p.stat().st_mtime_ns for p in c0.glob("*.csv")} == m0            # untouched = resumed
    assert _run(["extract", "--config", CFG, "--data-root", str(root), "--out-dir", str(out), "--limit", "6", "--force"]) == 0
    assert any(p.stat().st_mtime_ns != m0[p.name] for p in c0.glob("*.csv"))


def test_svc_source_gives_same_features_as_json(tmp_path):
    root = tmp_path / "d" / "DiaGraMo-project"
    build_dataset(root, n_children=6, seed=5, write_svcs=True)
    cfgd = yaml.safe_load(Path(CFG).read_text())
    outs = {}
    for src in ("json", "svc"):
        cfgd["io"]["source"] = src
        cp = tmp_path / f"cfg_{src}.yaml"
        cp.write_text(yaml.safe_dump(cfgd))
        out = tmp_path / f"o_{src}"
        assert _run(["extract", "--config", str(cp), "--data-root", str(root), "--out-dir", str(out), "--limit", "3"]) == 0
        outs[src] = pd.read_csv(out / "task_features.csv").sort_values(["child_id", "task_no"]).reset_index(drop=True)
    a, b = outs["json"], outs["svc"]
    for col in ("speed_mean_mm_s", "pressure_mean", "pause_ratio_air", "n_strokes"):
        assert np.allclose(a[col], b[col], rtol=1e-3, equal_nan=True), col


def test_auto_fallback_when_raw_missing(tmp_path):
    fb.write_template(tmp_path / "t.yaml", ["speed_gm", "pressure_cv_gm"])
    d = yaml.safe_load((tmp_path / "t.yaml").read_text())
    for g in fb.GROUPS:
        for b in d["groups"][g]["age_bands"]:
            b["source"] = "UNIT TEST"
            b["mean"] = {"speed_gm": 150.0, "pressure_cv_gm": 0.12}
            b["sd"] = {"speed_gm": 25.0, "pressure_cv_gm": 0.03}
    (tmp_path / "f.yaml").write_text(yaml.safe_dump(d))
    out = tmp_path / "out"
    rc = _run(["all", "--config", CFG, "--data-root", str(tmp_path / "missing"), "--out-dir", str(out),
               "--fallback-yaml", str(tmp_path / "f.yaml"), "--n-pseudo", "50"])
    assert rc == 0
    man = json.loads((out / "run_manifest.json").read_text())
    assert man["data_mode"] == "fallback" and man["verified"] is False
    ps = pd.read_csv(out / "fallback_pseudo_children.csv")
    assert (ps["data_mode"] == "fallback").all() and (ps["is_synthetic"] == 1).all() and len(ps) == 100
    assert not (out / "child_features_raw.csv").exists()          # no raw-mode artefacts mixed in


def test_duplicate_rows_and_missing_age_handled(tmp_path):
    root = tmp_path / "dq" / "DiaGraMo-project"
    df = build_dataset(root, n_children=110, seed=4)
    p = root / "data/processed_data/cognitive_test_data/cognitiveTestCSV2data_cleaned.csv"
    full = pd.read_csv(p, sep=";", decimal=",", encoding="cp1250")
    keep_id = full.loc[full["flag_to_omit_total"] == 0, "id_participant"].iloc[3]
    noage_id = full.loc[full["flag_to_omit_total"] == 0, "id_participant"].iloc[5]
    full.loc[full["id_participant"] == noage_id, "age"] = np.nan
    dup_row = full[full["id_participant"] == keep_id].copy()
    dup_row["hls_dictat_sum"] = np.nan                                                          # complementary duplicate (as for one real child)
    dup_row["participant_count"] = 999
    full["participant_count"] = 1
    full = pd.concat([full, dup_row], ignore_index=True)
    full.to_csv(p, sep=";", decimal=",", index=False, encoding="cp1250")
    out = tmp_path / "o"
    assert _run(["all", "--config", CFG, "--data-root", str(root), "--out-dir", str(out)]) == 0
    ch = pd.read_csv(out / "child_features_raw.csv")
    assert ch["child_id"].is_unique and keep_id in set(ch["child_id"]) and noage_id in set(ch["child_id"])
    cog = pd.read_csv(out / "child_cognitive.csv")
    assert cog.loc[cog["child_id"] == keep_id, "hls_dictat_sum"].notna().all()                  # the non-null value survived
    z = pd.read_csv(out / "child_features_z.csv")
    assert z.loc[z["child_id"] == noage_id, "z_speed_gm"].isna().all()


def test_conflicting_duplicate_rows_stop_the_run(tmp_path):
    root = tmp_path / "cd" / "DiaGraMo-project"
    build_dataset(root, n_children=30, seed=4)
    p = root / "data/processed_data/cognitive_test_data/cognitiveTestCSV2data_cleaned.csv"
    full = pd.read_csv(p, sep=";", decimal=",", encoding="cp1250")
    row = full[full["flag_to_omit_total"] == 0].iloc[[2]].copy()
    row["age"] = row["age"] + 1.0
    pd.concat([full, row], ignore_index=True).to_csv(p, sep=";", decimal=",", index=False, encoding="cp1250")
    assert _run(["all", "--config", CFG, "--data-root", str(root), "--out-dir", str(tmp_path / "o")]) == 1
