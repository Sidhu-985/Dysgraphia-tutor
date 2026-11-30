import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dgpop import generators as G
from dgpop import validate_gen as V
from dgpop.phase2 import run

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/phase2.yaml").read_text())


def _mixture_data(n=300, d=6, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) * 0.5 + np.eye(d)
    X = rng.normal(size=(n, d)) @ A.T
    X[:, 0] = np.exp(X[:, 0] * 0.5)                              # skewed margin
    return (X - X.mean(0)) / X.std(0)


@pytest.mark.parametrize("make", [lambda: G.IndependentMarginals(), G.ShrunkGaussian, lambda: G.GMMGenerator(2, "full", 0.05),
                                  lambda: G.GaussianCopula(0.1, 1.0)])
def test_generators_fit_sample_logpdf(make):
    X = _mixture_data()
    m = make().fit(X)
    S = m.sample(500, np.random.default_rng(1))
    assert S.shape == (500, X.shape[1]) and np.isfinite(S).all() and np.abs(S).max() <= 5.0
    assert np.isfinite(m.logpdf(X)).all()


def test_copula_recovers_correlation_and_skewed_marginal():
    X = _mixture_data(n=1500)
    m = G.GaussianCopula(0.0, 1.0).fit(X)
    S = m.sample(4000, np.random.default_rng(2))
    r_real, r_syn = np.corrcoef(X, rowvar=False), np.corrcoef(S, rowvar=False)
    assert np.abs(r_real - r_syn).max() < 0.12
    assert abs(pd.Series(X[:, 0]).skew() - pd.Series(S[:, 0]).skew()) < 0.5


def test_independent_marginals_destroy_correlation():
    X = _mixture_data(n=1500)
    S = G.IndependentMarginals().fit(X).sample(3000, np.random.default_rng(3))
    off = np.corrcoef(S, rowvar=False)
    np.fill_diagonal(off, 0)
    assert np.abs(off).max() < 0.1


def test_c2st_positive_vs_negative_control():
    X = _mixture_data(n=200, seed=4)
    H, F = X[:80], X[80:]
    ind = G.IndependentMarginals().fit(F)
    pos = V.c2st(H, lambda r: ind.sample(80, r), repeats=3, n_perm=0, seed=0)
    neg = V.c2st(H, lambda r: F[r.choice(len(F), 80, replace=False)], repeats=3, n_perm=0, seed=0)
    assert pos["auc_rf"] > neg["auc_rf"] + 0.05 and abs(neg["auc_lr"] - 0.5) < 0.12


def test_memorisation_flags_bootstrap_copy():
    X = _mixture_data(n=200, seed=5)
    F, H = X[:120], X[120:]
    boot = F[np.random.default_rng(0).integers(0, len(F), 500)]
    assert V.memorisation(boot, F, H, CFG)["flag"] and V.memorisation(boot, F, H, CFG)["exact_copies"] == 500
    sm = G.GaussianCopula(0.2, 1.0).fit(F).sample(500, np.random.default_rng(1))
    assert V.memorisation(sm, F, H, CFG)["exact_copies"] == 0


def test_vae_runs_small():
    X = _mixture_data(n=120)
    S = G.VAEGenerator(epochs=60).fit(X).sample(100, np.random.default_rng(0))
    assert S.shape == (100, 6) and np.isfinite(S).all()


def _fake_phase1(root: Path, n=260, seed=0):
    rng = np.random.default_rng(seed)
    d = root / "p1"; d.mkdir(parents=True)
    ids = [f"c{i}" for i in range(n)]
    group = (rng.random(n) < 0.55).astype(int)
    split = np.where(rng.random(n) < 0.7, "fit", np.where(rng.random(n) < 0.33, "val", "test"))
    feats = ["f1", "f2", "f3", "f4", "f_drop", "f_zero"]
    latent = rng.normal(size=(n, 2))
    z = pd.DataFrame({"child_id": ids, "group": group, "class": rng.integers(3, 5, n), "age": rng.uniform(8.2, 11.9, n)})
    for i, f in enumerate(feats):
        z["z_" + f] = latent[:, i % 2] * 0.8 + rng.normal(size=n) * 0.6 + 0.6 * group
    z.to_csv(d / "child_features_z.csv", index=False)
    pd.DataFrame({"child_id": ids, "split": split}).to_csv(d / "splits.csv", index=False)
    comps = sorted({c for v in CFG["cognitive_composites"].values() for c in v})
    cog = pd.DataFrame({"child_id": ids})
    for c in comps:
        cog[c] = 10 + latent[:, 0] * 2 + rng.normal(size=n) * 2 - group
    cog.to_csv(d / "child_cognitive.csv", index=False)
    pd.DataFrame({"feature": feats, "keep": [True, True, True, True, True, False], "reason": ""}).to_csv(d / "generator_feature_screen.csv", index=False)
    pd.DataFrame({"feature": ["f_drop"], "decision": ["DROP"]}).to_csv(d / "proxy_decision.csv", index=False)
    return d


def test_end_to_end_small(tmp_path):
    _fake_phase1(tmp_path)
    cfg = yaml.safe_load(yaml.safe_dump(CFG))
    cfg["paths"] = {"phase1_dir": "p1", "out_dir": "out2"}
    cfg["grids"].update({"gmm_k": [1, 2], "copula_shrink": [0.1, 0.3], "copula_bw_factor": [1.0]})
    cfg["cv"] = {"folds": 3, "repeats": 1}
    cfg["vae"]["epochs"] = 40
    cfg["n_synthetic"] = 300
    cfg["validation"]["c2st_repeats"] = 2
    cfg["validation"]["c2st_perm"] = 5
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    s = run(tmp_path / "c.yaml", tmp_path)
    out = tmp_path / "out2"
    fz = json.loads((out / "generator_frozen.json").read_text())
    names = fz["feature_names"]
    assert "f_drop" not in names and "f_zero" not in names and "VS" in names and len(names) == 4 + 3
    vd = pd.read_csv(out / "val_verdict.csv")
    assert set(vd["model"]) == {"G0_independent", "G1_shrunk_gaussian", "G2_gmm", "G3_gaussian_copula", "G4_vae"}
    assert s["n_fit_complete"] > 100 and (out / "val_c2st_controls.csv").exists()
    # held-out data must not influence the frozen generator: refit with held-out rows scrambled -> identical frozen summary
    z = pd.read_csv(tmp_path / "p1/child_features_z.csv")
    sp = pd.read_csv(tmp_path / "p1/splits.csv")
    ho = z["child_id"].isin(sp.loc[sp["split"] != "fit", "child_id"])
    rng = np.random.default_rng(9)
    for c in [c for c in z.columns if c.startswith("z_")]:
        z.loc[ho, c] = rng.normal(size=int(ho.sum())) * 3
    z.to_csv(tmp_path / "p1/child_features_z.csv", index=False)
    cfg2 = yaml.safe_load(yaml.safe_dump(cfg)); cfg2["paths"]["out_dir"] = "out3"
    (tmp_path / "c2.yaml").write_text(yaml.safe_dump(cfg2))
    run(tmp_path / "c2.yaml", tmp_path)
    fz2 = json.loads((tmp_path / "out3/generator_frozen.json").read_text())
    rnd = lambda o: json.loads(json.dumps(o), parse_float=lambda x: round(float(x), 8))   # noqa: E731
    assert rnd(fz["cv_summary"]) == rnd(fz2["cv_summary"]) and rnd(fz["chosen"]) == rnd(fz2["chosen"])
