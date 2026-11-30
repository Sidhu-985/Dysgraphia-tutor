import json

import numpy as np
import pandas as pd
import pytest

from dgpop.normalize import apply_reference, apply_transform, fit_reference
from dgpop.readers import SchemaError, read_json_task, read_svc_task, resolve_columns
from dgpop.splits import check_no_leakage, make_splits
from synth import spiral, write_svc, write_task


# ------------------------------------------------------------------ readers
def test_json_svc_roundtrip_identical(tmp_path, cfg):
    a = spiral(np.random.default_rng(0), 150, 0.05, 4000, 0.1)
    write_task(tmp_path / "a.json", a)
    write_svc(tmp_path / "a.svc", a)
    j, s = read_json_task(tmp_path / "a.json", cfg["signal"]["columns"]), read_svc_task(tmp_path / "a.svc")
    for k in ("x", "y", "time", "pen_status", "azimuth", "tilt", "pressure"):
        assert np.allclose(j[k], s[k], atol=1e-5), k


def test_missing_required_key_raises_with_found_keys(tmp_path, cfg):
    (tmp_path / "b.json").write_text(json.dumps({"data": {"x": [1, 2], "y": [1, 2], "time": [0, 1]}}))
    with pytest.raises(SchemaError) as e:
        read_json_task(tmp_path / "b.json", cfg["signal"]["columns"])
    assert "pen_status" in str(e.value) and "pressure" in str(e.value)


def test_alias_resolution():
    res = resolve_columns(["X", "Y", "t", "pen_status", "press"], {"x": ["x"], "y": ["y"], "time": ["time", "t"],
                                                                  "pen_status": ["pen_status"], "pressure": ["pressure", "press"]})
    assert res["time"] == "t" and res["pressure"] == "press" and res["tilt"] is None


def test_svc_wrong_column_count(tmp_path):
    (tmp_path / "c.svc").write_text("2\n1 2 3\n4 5 6\n")
    with pytest.raises(SchemaError):
        read_svc_task(tmp_path / "c.svc")


# ------------------------------------------------------------------ splits
def _cohort(n=276, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"child_id": [f"C{i:03d}" for i in range(n)], "group": rng.integers(0, 2, n),
                         "class": rng.integers(3, 5, n), "site": rng.choice(list("ABCDEFGH"), n),
                         "age": rng.uniform(8.2, 11.9, n)})


def test_splits_disjoint_complete_deterministic(cfg):
    c = _cohort()
    s1, s2 = make_splits(c, cfg, 7), make_splits(c, cfg, 7)
    check_no_leakage(s1)
    assert s1.equals(s2)
    assert set(s1["child_id"]) == set(c["child_id"])
    cnt = s1["split"].value_counts()
    assert abs(cnt["fit"] / len(c) - 0.7) < 0.03 and abs(cnt["val"] / len(c) - 0.1) < 0.03 and abs(cnt["test"] / len(c) - 0.2) < 0.03
    assert not s1.equals(make_splits(c, cfg, 8))


def test_splits_are_stratified(cfg):
    c = _cohort()
    s = make_splits(c, cfg, 1).merge(c[["child_id", "group", "class"]], on="child_id", suffixes=("", "_c"))
    for k in ("fit", "val", "test"):
        sub = s[s["split"] == k]
        assert abs(sub["group"].mean() - c["group"].mean()) < 0.1, k


def test_site_holdout_has_no_shared_site(cfg):
    import copy
    c2 = copy.deepcopy(cfg); c2["splits"]["group_by_site"] = True
    c = _cohort()
    s = make_splits(c, c2, 3).merge(c[["child_id", "site"]], on="child_id", suffixes=("", "_c"))
    per_site = s.groupby("site_c")["split"].nunique()
    assert (per_site == 1).all()


# ------------------------------------------------------------------ normalisation
def _feat_df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.uniform(8.2, 11.9, n)
    group = rng.integers(0, 2, n)
    f_lin = 2.0 + 0.5 * (age - 10) + rng.normal(0, 0.4, n) - 0.8 * group           # age trend + group shift
    f_pos = np.exp(1.0 + 0.2 * (age - 10) + rng.normal(0, 0.3, n))                    # log-normal, needs log
    ratio = 1 / (1 + np.exp(-(rng.normal(-1, 0.6, n))))                               # (0,1), needs logit
    split = rng.choice(["fit", "val", "test"], n, p=[0.7, 0.1, 0.2])
    return pd.DataFrame({"child_id": range(n), "age": age, "group": group, "split": split,
                         "f_lin": f_lin, "f_pos": f_pos, "f_ratio": ratio})


def _ncfg(cfg):
    import copy
    c = copy.deepcopy(cfg)
    c["normalization"]["transforms"] = {"f_pos": "log", "f_ratio": "logit"}
    return c


def test_reference_ignores_val_test_and_dysgraphia(cfg):
    c = _ncfg(cfg)
    df = _feat_df()
    ref1 = fit_reference(df, ["f_lin", "f_pos", "f_ratio"], c)
    df2 = df.copy()
    mask = (df2["split"] != "fit") | (df2["group"] == 1)
    for f in ("f_lin", "f_pos", "f_ratio"):
        df2.loc[mask, f] = df2.loc[mask, f] * 50 + 999                                # wreck everything that must not matter
    ref2 = fit_reference(df2, ["f_lin", "f_pos", "f_ratio"], c)
    for f in ref1["features"]:
        assert ref1["features"][f]["coef"] == ref2["features"][f]["coef"]
        assert ref1["features"][f]["sd_const"] == ref2["features"][f]["sd_const"]
    df3 = df.copy()
    df3.loc[(df3["split"] == "fit") & (df3["group"] == 0), "f_lin"] += 5               # but changing the reference group must matter
    assert fit_reference(df3, ["f_lin"], c)["features"]["f_lin"]["coef"] != ref1["features"]["f_lin"]["coef"]


def test_z_scores_standardise_td_and_remove_age_trend(cfg):
    c = _ncfg(cfg)
    df = _feat_df(1500, seed=2)
    ref = fit_reference(df, ["f_lin", "f_pos", "f_ratio"], c)
    z = apply_reference(df, ref, c)
    td_fit = (df["group"] == 0) & (df["split"] == "fit")
    for f in ("f_lin", "f_pos", "f_ratio"):
        assert abs(z.loc[td_fit, "z_" + f].mean()) < 0.05
        assert abs(z.loc[td_fit, "z_" + f].std() - 1) < 0.08
        rho = np.corrcoef(z.loc[td_fit, "z_" + f], df.loc[td_fit, "age"])[0, 1]
        assert abs(rho) < 0.1, f
    # group shift shows up as negative z in group 1 (-0.8 / 0.4 sd = about -2)
    assert z.loc[df["group"] == 1, "z_f_lin"].mean() < -1.5


def test_transforms():
    assert np.allclose(apply_transform(np.array([1, np.e]), "log"), [0, 1])
    assert np.isnan(apply_transform(np.array([0.0, -1.0]), "log")).all()
    lg = apply_transform(np.array([0.0, 0.5, 1.0]), "logit", 1e-3)
    assert np.isfinite(lg).all() and lg[1] == pytest.approx(0)
    with pytest.raises(ValueError):
        apply_transform(np.array([1.0]), "sqrt")


def test_reference_requires_enough_td_children(cfg):
    df = _feat_df(60)
    df["group"] = 1
    with pytest.raises(ValueError):
        fit_reference(df, ["f_lin"], cfg)


def test_winsorising(cfg):
    c = _ncfg(cfg)
    df = _feat_df(500)
    ref = fit_reference(df, ["f_lin"], c)
    df.loc[0, "f_lin"] = 1e6
    assert apply_reference(df, ref, c).loc[0, "z_f_lin"] == c["normalization"]["winsor_z"]
