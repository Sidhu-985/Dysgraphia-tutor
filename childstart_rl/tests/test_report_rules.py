import numpy as np
import pandas as pd
import yaml
from pathlib import Path

from dgpop.report import generator_feature_screen, proxy_decision

RULES = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/phase1.yaml").read_text())["validity_rules"]


def _frames(n=300, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=n)                                  # latent quality
    child = pd.DataFrame({"child_id": [f"c{i}" for i in range(n)], "split": "fit", "group": rng.integers(0, 2, n)})
    child["baseline_dev_text"] = -q + rng.normal(size=n)    # true proxy for layout (worse layout = higher rating)
    child["gap_rcv_text"] = rng.normal(size=n)              # unrelated noise
    child["line_dev_gm"] = q + rng.normal(size=n)           # WRONG sign relative to expectation (-)
    child["peak_height_cv_gm"] = -q + rng.normal(size=n)
    child["peak_spacing_cv_gm"] = np.where(rng.random(n) < 0.7, 0.0, 1.0)   # zero-inflated
    cog = pd.DataFrame({"child_id": child["child_id"],
                        "hls_dictat_c_page_layout": -(-q) * 0 + (-q) + rng.normal(size=n) * 0.5,
                        "hls_transcript_c_page_layout": -q + rng.normal(size=n) * 0.5,
                        "hls_dictat_sum": -q + rng.normal(size=n), "hls_transcript_sum": -q + rng.normal(size=n)})
    for e in ("zz", "ul"):
        cog[f"element_speed_{e}_sum"] = q + rng.normal(size=n) * 0.5
    return child, cog


def test_decision_is_mechanical_and_catches_failures():
    child, cog = _frames()
    # make baseline_dev_text positively related to a worse (higher) layout rating:
    child["baseline_dev_text"] = -child["baseline_dev_text"]
    cog["hls_dictat_c_page_layout"] = -cog["hls_dictat_c_page_layout"]
    cog["hls_transcript_c_page_layout"] = -cog["hls_transcript_c_page_layout"]
    cog["hls_dictat_sum"] = -cog["hls_dictat_sum"]
    cog["hls_transcript_sum"] = -cog["hls_transcript_sum"]
    d = proxy_decision(child, cog, {**RULES, "bootstrap": 200}).set_index("feature")
    assert d.loc["baseline_dev_text", "decision"] == "SURVIVE"
    assert d.loc["gap_rcv_text", "decision"] == "DROP"                  # noise
    assert d.loc["line_dev_gm", "decision"] == "DROP"                   # wrong sign
    assert d.loc["peak_height_cv_gm", "decision"] == "SURVIVE"
    assert d.loc["peak_spacing_cv_gm", "decision"] == "DROP"            # zero-inflated / unrelated


def test_unavailable_target_is_not_silently_passed():
    child, cog = _frames()
    d = proxy_decision(child, cog[["child_id"]], {**RULES, "bootstrap": 50})
    assert (d["decision"] == "DROP").all()


def test_generator_screen_rules():
    rng = np.random.default_rng(1)
    n = 200
    a = rng.normal(size=n)
    df = pd.DataFrame({"split": "fit", "a": a, "a_dup": a * 2 + 1e-3 * rng.normal(size=n), "ok": rng.normal(size=n),
                       "zero": np.where(rng.random(n) < 0.5, 0.0, rng.random(n)), "const": 1.0, "miss": np.where(rng.random(n) < 0.4, np.nan, 1.0) * rng.normal(size=n)})
    s = generator_feature_screen(df, ["a", "a_dup", "ok", "zero", "const", "miss"], RULES).set_index("feature")
    assert s.loc["ok", "keep"] and s.loc["zero", "keep"] is np.False_ and not s.loc["const", "keep"] and not s.loc["miss", "keep"]
    assert s.loc[["a", "a_dup"], "keep"].sum() == 1


def test_rho_age_is_computed_despite_missing_age():
    from dgpop.report import validity_table
    rng = np.random.default_rng(3)
    n = 120
    child = pd.DataFrame({"child_id": [f"c{i}" for i in range(n)], "split": "fit", "group": 0, "age": rng.uniform(8, 12, n)})
    child.loc[:2, "age"] = np.nan
    child["f"] = child["age"].fillna(10) + rng.normal(size=n)
    vt = validity_table(child, pd.DataFrame(index=child.index), pd.DataFrame({"child_id": child["child_id"]}), ["f"])
    assert vt["rho_age_TD"].iloc[0] > 0.2
