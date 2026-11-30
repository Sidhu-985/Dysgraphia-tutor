"""Phase 2 validation suite (pre-registered in docs/PREREG_phase2_generator.md).

Inputs are arrays; the caller decides which children are 'fit' and which are 'held-out' (H).
Every function reports numbers; thresholds are applied in `verdicts` only, from config.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

log = logging.getLogger("dgpop")


def _lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))


def _rf(seed=0):
    return RandomForestClassifier(200, min_samples_leaf=3, random_state=seed, n_jobs=1)


# ---------------------------------------------------------------- 1. marginals
def marginal_table(Xs: np.ndarray, XH: np.ndarray, Xfit: np.ndarray, names: list[str], cfg: dict) -> pd.DataFrame:
    v = cfg["validation"]
    rows = []
    for j, n in enumerate(names):
        sdH = XH[:, j].std(ddof=1)
        smd = (Xs[:, j].mean() - XH[:, j].mean()) / sdH
        ratio = Xs[:, j].std(ddof=1) / sdH
        smd_fit = (Xfit[:, j].mean() - XH[:, j].mean()) / sdH               # sampling-noise reference: real FIT vs real H
        ratio_fit = Xfit[:, j].std(ddof=1) / sdH
        rows.append({"feature": n, "smd": smd, "sd_ratio": ratio, "ks_p": stats.ks_2samp(Xs[:, j], XH[:, j]).pvalue,
                     "smd_fit_ref": smd_fit, "sd_ratio_fit_ref": ratio_fit,
                     "pass": bool(abs(smd) <= v["marginal_smd"] and v["sd_ratio"][0] <= ratio <= v["sd_ratio"][1]),
                     "pass_fit_ref": bool(abs(smd_fit) <= v["marginal_smd"] and v["sd_ratio"][0] <= ratio_fit <= v["sd_ratio"][1])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. correlation structure
def _spearman(X):
    return stats.spearmanr(X)[0] if X.shape[1] > 2 else np.corrcoef(X, rowvar=False)


def corr_distance(Xs, Xfit, XH) -> dict:
    Rs, Rf, Rh = _spearman(Xs), _spearman(Xfit), _spearman(XH)
    iu = np.triu_indices_from(Rs, 1)
    d_syn = float(np.linalg.norm((Rs - Rh)[iu]))
    d_fit = float(np.linalg.norm((Rf - Rh)[iu]))
    return {"D_syn_vs_H": d_syn, "D_fit_vs_H": d_fit, "ratio": d_syn / d_fit, "D_syn_vs_fit": float(np.linalg.norm((Rs - Rf)[iu]))}


# ---------------------------------------------------------------- 3. classifier two-sample test
def _cv_auc(X, y, make, seed):
    aucs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = make().fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs))


def c2st(XH: np.ndarray, draw, repeats: int, n_perm: int, seed: int) -> dict:
    """draw(rng) -> synthetic matrix with the same row count (and group mix) as XH."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(len(XH)), np.zeros(len(XH))].astype(int)
    out = {"lr": [], "rf": []}
    perm_p = np.nan
    for r in range(repeats):
        S = draw(rng)
        X = np.vstack([XH, S])
        out["lr"].append(_cv_auc(X, y, _lr, seed + r))
        out["rf"].append(_cv_auc(X, y, lambda: _rf(seed + r), seed + r))
        if r == 0 and n_perm:
            obs = out["lr"][0]
            null = [_cv_auc(X, rng.permutation(y), _lr, seed + 1000 + b) for b in range(n_perm)]
            perm_p = float((1 + np.sum(np.array(null) >= obs)) / (1 + n_perm))
    return {"auc_lr": float(np.mean(out["lr"])), "auc_lr_sd": float(np.std(out["lr"])), "auc_rf": float(np.mean(out["rf"])),
            "auc_rf_sd": float(np.std(out["rf"])), "perm_p_lr": perm_p, "n_real": int(len(XH)), "repeats": repeats}


# ---------------------------------------------------------------- 4. train-on-synthetic / test-on-real
def _boot_auc_ci(y, p, seed, n=1000):
    rng = np.random.default_rng(seed)
    a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        a.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def tstr(Xtrain, ytrain, XH, yH, seed=0) -> dict:
    out = {}
    for name, make in (("lr", _lr), ("rf", lambda: _rf(seed))):
        m = make().fit(Xtrain, ytrain)
        p = m.predict_proba(XH)[:, 1]
        lo, hi = _boot_auc_ci(yH, p, seed)
        out[f"auc_{name}"], out[f"auc_{name}_lo"], out[f"auc_{name}_hi"] = float(roc_auc_score(yH, p)), lo, hi
    return out


# ---------------------------------------------------------------- 5. memorisation
def _nn_dist(A, B, exclude_self=False):
    d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    if exclude_self:
        np.fill_diagonal(d, np.inf)
    return d.min(1)


def memorisation(Xs, Xfit, XH, cfg) -> dict:
    v = cfg["validation"]
    dH = _nn_dist(XH, Xfit)
    thr = float(np.quantile(dH, v["nn_quantile"]))
    dS = _nn_dist(Xs, Xfit)
    return {"nn_thresh_H_to_fit_q": thr, "median_nn_syn_to_fit": float(np.median(dS)), "median_nn_H_to_fit": float(np.median(dH)),
            "frac_syn_below_thresh": float((dS < thr).mean()), "exact_copies": int((dS < 1e-6).sum()), "n_syn": int(len(Xs)),
            "flag": bool((dS < thr).mean() > v["nn_flag_fraction"] or (dS < 1e-6).any())}


# ---------------------------------------------------------------- 6. coverage
def coverage(Xs, Xfit, XH, meta_H: pd.DataFrame, cfg) -> tuple[pd.DataFrame, dict]:
    v = cfg["validation"]
    r = float(np.quantile(_nn_dist(Xfit, Xfit, exclude_self=True), v["coverage_quantile"]))
    dHS = _nn_dist(XH, Xs)                                  # each H child -> nearest synthetic
    rows = []
    for (g, gr), idx in meta_H.reset_index(drop=True).groupby(["group", "grade"]).groups.items():
        idx = np.asarray(list(idx))
        rows.append({"group": int(g), "grade": int(gr), "n_H": int(len(idx)), "coverage": float((dHS[idx] <= r).mean())})
    cov = pd.DataFrame(rows)
    cov["pass"] = cov["coverage"] >= v["coverage_target"]
    tail = lambda X: float(((np.abs(X) > 2).sum(1) >= 3).mean())          # noqa: E731
    return cov, {"radius": r, "overall_coverage": float((dHS <= r).mean()), "tail_share_syn": tail(Xs), "tail_share_fit": tail(Xfit), "tail_share_H": tail(XH)}
