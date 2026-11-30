import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from dgpop import fallback as fb

FEATS = ["speed_gm", "pressure_cv_gm", "pause_air_copy"]


def _filled(tmp_path, source="TEST ONLY - made-up numbers for a unit test", corr=True, null_feature=None, verified=False):
    fb.write_template(tmp_path / "t.yaml", FEATS)
    d = yaml.safe_load((tmp_path / "t.yaml").read_text())
    base = {"typical": (200.0, 0.10, 0.5), "handwriting_difficulty": (150.0, 0.16, 0.6)}
    for g in fb.GROUPS:
        for i, b in enumerate(d["groups"][g]["age_bands"]):
            b["source"] = source
            for f, m, s in zip(FEATS, base[g], (30.0, 0.03, 0.1)):
                b["mean"][f] = m * (1 + 0.03 * i)
                b["sd"][f] = s
            if null_feature:
                b["mean"][null_feature] = None
        if corr:
            d["correlations"][g] = {"source": source, "matrix": [[1, .3, .1], [.3, 1, .2], [.1, .2, 1]]}
    d["meta"]["verified"] = verified
    p = tmp_path / "filled.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


def test_template_contains_no_numbers(tmp_path):
    fb.write_template(tmp_path / "t.yaml", FEATS)
    d = yaml.safe_load((tmp_path / "t.yaml").read_text())
    for g in fb.GROUPS:
        for b in d["groups"][g]["age_bands"]:
            assert all(v is None for v in b["mean"].values()) and all(v is None for v in b["sd"].values())
            assert b["source"] == ""
    with pytest.raises(ValueError):                       # empty template must be rejected (no source)
        fb.load_summary_stats(tmp_path / "t.yaml")


def test_load_filled_and_mode_tag(tmp_path):
    s = fb.load_summary_stats(_filled(tmp_path))
    assert s["mode"] == "fallback" and s["features"] == FEATS and s["verified"] is False
    assert s["corr"]["typical"]["R"].shape == (3, 3)


def test_missing_source_rejected(tmp_path):
    with pytest.raises(ValueError, match="source"):
        fb.load_summary_stats(_filled(tmp_path, source=""))


def test_feature_with_null_is_dropped_not_guessed(tmp_path):
    s = fb.load_summary_stats(_filled(tmp_path, null_feature="pressure_cv_gm"))
    assert "pressure_cv_gm" not in s["features"] and s["dropped"] == ["pressure_cv_gm"]
    assert s["corr"]["typical"]["R"].shape == (2, 2)


def test_missing_correlation_defaults_to_identity_with_warning(tmp_path, caplog):
    import logging
    with caplog.at_level(logging.WARNING, logger="dgpop"):
        s = fb.load_summary_stats(_filled(tmp_path, corr=False))
    assert np.allclose(s["corr"]["typical"]["R"], np.eye(3))
    assert any("identity" in r.message for r in caplog.records)


def test_non_psd_correlation_repaired(tmp_path):
    p = _filled(tmp_path)
    d = yaml.safe_load(p.read_text())
    d["correlations"]["typical"]["matrix"] = [[1, .9, -.9], [.9, 1, .9], [-.9, .9, 1]]     # not PSD
    p.write_text(yaml.safe_dump(d))
    s = fb.load_summary_stats(p)
    R = s["corr"]["typical"]["R"]
    assert s["corr"]["typical"]["repaired"] and np.linalg.eigvalsh(R).min() > 0 and np.allclose(np.diag(R), 1)


def test_bad_correlation_values_rejected(tmp_path):
    p = _filled(tmp_path)
    d = yaml.safe_load(p.read_text())
    d["correlations"]["typical"]["matrix"] = [[1, 1.4, 0], [1.4, 1, 0], [0, 0, 1]]
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        fb.load_summary_stats(p)


def test_nonpositive_sd_rejected(tmp_path):
    p = _filled(tmp_path)
    d = yaml.safe_load(p.read_text())
    d["groups"]["typical"]["age_bands"][0]["sd"]["speed_gm"] = 0
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError):
        fb.load_summary_stats(p)


def test_pseudo_children_follow_stats_and_are_flagged_synthetic(tmp_path):
    s = fb.load_summary_stats(_filled(tmp_path))
    rng = np.random.default_rng(0)
    df = fb.sample_pseudo_children(s, "typical", 4000, (9.0, 10.0), rng)
    assert (df["is_synthetic"] == 1).all() and (df["group"] == 0).all()
    band = s["groups"]["typical"][1]                                  # 9-10 y band
    assert df["speed_gm"].mean() == pytest.approx(band["mean"]["speed_gm"], rel=0.02)
    assert df["speed_gm"].std() == pytest.approx(band["sd"]["speed_gm"], rel=0.05)
    assert np.corrcoef(df["speed_gm"], df["pressure_cv_gm"])[0, 1] == pytest.approx(0.3, abs=0.05)


def test_reference_z_is_zero_at_band_mean(tmp_path):
    s = fb.load_summary_stats(_filled(tmp_path))
    ref = fb.reference_from_stats(s)
    mid = [(b["age_min"] + b["age_max"]) / 2 for b in s["groups"]["typical"]]
    df = pd.DataFrame({"age": mid, **{f: [b["mean"][f] for b in s["groups"]["typical"]] for f in FEATS}})
    z = fb.apply_reference_bands(df, ref)
    assert np.allclose(z.to_numpy(), 0, atol=1e-9)
