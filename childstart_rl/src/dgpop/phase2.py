"""Phase 2 driver: select (FIT-only CV) -> fit -> FREEZE -> evaluate once on held-out children."""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from . import generators as G
from . import validate_gen as V
from .profiles import build_profile_table, split_counts

log = logging.getLogger("dgpop")


def _demo(df: pd.DataFrame, grp: int):
    d = df[df["group"] == grp]
    return d["grade"].to_numpy(int), d["age"].to_numpy(float)


def cronbach_alpha(X: np.ndarray) -> float:
    X = X[~np.isnan(X).any(1)]
    k = X.shape[1]
    if k < 2 or len(X) < 10:
        return float("nan")
    return float(k / (k - 1) * (1 - X.var(0, ddof=1).sum() / X.sum(1).var(ddof=1)))


def fit_only_diagnostics(fit: pd.DataFrame, names: list[str], cfg: dict) -> dict:
    """Checks on FIT children only (no look at held-out data)."""
    out = {}
    rho = {}
    for g in (0, 1):
        d = fit[fit["group"] == g]
        rho[g] = np.array([stats.spearmanr(d["age"], d[n])[0] for n in names])
    out["age_independence"] = {"max_abs_rho_age_TD": float(np.nanmax(np.abs(rho[0]))), "max_abs_rho_age_HD": float(np.nanmax(np.abs(rho[1]))),
                               "n_features_abs_rho_gt_0.2_TD": int((np.abs(rho[0]) > 0.2).sum()), "n_features_abs_rho_gt_0.2_HD": int((np.abs(rho[1]) > 0.2).sum())}
    out["note"] = "z-scores are age-referenced; residual age dependence is reported, the generator assumes independence of age given group (ASSUMPTION)"
    return out


def run(cfg_path: Path, base: Path):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    out = base / cfg["paths"]["out_dir"]
    (out / "logs").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    tab, names = build_profile_table(base / cfg["paths"]["phase1_dir"], cfg)
    sc = split_counts(tab)
    sc.to_csv(out / "profile_split_counts.csv", index=False)
    cc = tab[tab["complete"]]
    fit, held = cc[cc["split"] == "fit"], cc[cc["split"] != "fit"]
    log.info("complete cases: fit %d | held-out (val+test) %d | dropped incomplete: %d", len(fit), len(held), int((~tab["complete"]).sum()))
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------- FIT-only selection
    diag = fit_only_diagnostics(fit, names, cfg)
    log.info("FIT-only diagnostics: %s", diag["age_independence"])
    sel_rows, chosen, cv_summary = [], {}, {}
    models = {"G0_independent": {}, "G1_shrunk_gaussian": {}, "G2_gmm": {}, "G3_gaussian_copula": {}, "G4_vae": {}}
    for grp in (0, 1):
        X = fit.loc[fit["group"] == grp, names].to_numpy(float)
        log.info("group %d: n_fit=%d d=%d", grp, *X.shape)
        m2, rows2, best2 = G.select_gmm(X, cfg, seed)
        m3, rows3, best3 = G.select_copula(X, cfg, seed)
        cv0 = G.cv_logpdf(lambda: G.IndependentMarginals(1.0), X, cfg["cv"]["folds"], cfg["cv"]["repeats"], seed)
        cv1 = G.cv_logpdf(G.ShrunkGaussian, X, cfg["cv"]["folds"], cfg["cv"]["repeats"], seed)
        for r in rows2 + rows3:
            sel_rows.append({"group": grp, **r})
        sel_rows += [{"group": grp, "model": "G0_independent", "cv_logpdf": cv0}, {"group": grp, "model": "G1_shrunk_gaussian", "cv_logpdf": cv1}]
        chosen[grp] = {"G2": best2, "G3": best3}
        cv_summary[grp] = {"G0": cv0, "G1": cv1, "G2": best2["cv_logpdf"], "G3": best3["cv_logpdf"]}
        models["G0_independent"][grp] = G.IndependentMarginals(1.0).fit(X)
        models["G1_shrunk_gaussian"][grp] = G.ShrunkGaussian().fit(X)
        models["G2_gmm"][grp] = m2.fit(X)
        models["G3_gaussian_copula"][grp] = m3.fit(X)
        models["G4_vae"][grp] = G.VAEGenerator(**{k: cfg["vae"][k] for k in ("hidden", "latent", "epochs", "lr", "beta")}, seed=seed).fit(X)
    pd.DataFrame(sel_rows).to_csv(out / "cv_model_selection.csv", index=False)
    tot2 = sum(cv_summary[g]["G2"] for g in (0, 1))
    tot3 = sum(cv_summary[g]["G3"] for g in (0, 1))
    default = "G3_gaussian_copula" if tot3 >= tot2 else "G2_gmm"
    log.info("FIT-CV total log-density: G2=%.2f G3=%.2f -> default generator %s", tot2, tot3, default)

    p_hd = float((fit["group"] == 1).mean())
    pops = {nm: G.PopulationGenerator(m, {0: _demo(fit, 0), 1: _demo(fit, 1)}, names, p_hd,
                                      (cfg["age_jitter_sd"], tuple(cfg["age_bounds"]))) for nm, m in models.items()}

    # ------------------------------------------------------------- FREEZE (before any held-out look)
    frozen = {"config_sha256": hashlib.sha256(Path(cfg_path).read_bytes()).hexdigest(), "default_generator": default,
              "cv_summary": cv_summary, "chosen": {str(k): v for k, v in chosen.items()}, "n_fit_complete": int(len(fit)),
              "p_hd_fit": p_hd, "feature_names": names, "cv_total": {"G2": tot2, "G3": tot3}}
    (out / "generator_frozen.json").write_text(json.dumps(frozen, indent=1, default=float))
    with open(out / "generators.pkl", "wb") as fh:          # contains smoothed FIT data: NOT for git / sharing
        pickle.dump({"pops": pops, "names": names, "default": default}, fh)

    # ------------------------------------------------------------- held-out evaluation (once)
    H = held.reset_index(drop=True)
    XH = H[names].to_numpy(float)
    yH = H["group"].to_numpy(int)
    Xfit_all = fit[names].to_numpy(float)
    yfit = fit["group"].to_numpy(int)
    nH = {g: int((yH == g).sum()) for g in (0, 1)}
    log.info("held-out n: %s (val=%d test=%d)", nH, int((H["split"] == "val").sum()), int((H["split"] == "test").sum()))

    def draw_like_H(pop, shift=0.0):
        def f(r):
            parts = [pop.models[g].sample(nH[g], r) for g in (0, 1)]
            return np.vstack(parts) + shift
        return f

    v = cfg["validation"]
    marg_rows, corr_rows, c2_rows, tstr_rows, mem_rows, cov_rows, cov_extra = [], [], [], [], [], [], []
    n_syn = cfg["n_synthetic"]
    for nm, pop in pops.items():
        r = np.random.default_rng(seed + 7)
        for grp in (0, 1):
            Xs = pop.models[grp].sample(n_syn, r)
            Xh, Xf = XH[yH == grp], Xfit_all[yfit == grp]
            mt = V.marginal_table(Xs, Xh, Xf, names, cfg)
            mt.insert(0, "group", grp); mt.insert(0, "model", nm)
            marg_rows.append(mt)
            cd = V.corr_distance(Xs, Xf, Xh)
            corr_rows.append({"model": nm, "group": grp, **cd, "pass": cd["ratio"] <= v["corr_ratio"]})
        c = V.c2st(XH, draw_like_H(pop), v["c2st_repeats"], v["c2st_perm"] if nm in ("G2_gmm", "G3_gaussian_copula") else 0, seed)
        c2_rows.append({"model": nm, **c})
        # TSTR: synthetic training set with FIT group mix
        syn = pop.sample(2000, np.random.default_rng(seed + 11))
        t = V.tstr(syn[names].to_numpy(float), syn["group"].to_numpy(int), XH, yH, seed)
        tstr_rows.append({"model": nm, **t})
        Xs_all = syn[names].to_numpy(float)
        mem_rows.append({"model": nm, **V.memorisation(Xs_all, Xfit_all, XH, cfg)})
        cv_, ex = V.coverage(Xs_all, Xfit_all, XH, H[["group", "grade"]], cfg)
        cv_.insert(0, "model", nm); cov_rows.append(cv_); cov_extra.append({"model": nm, **ex})
        log.info("%s: C2ST AUC LR %.3f RF %.3f | TSTR LR %.3f | mem frac %.3f", nm, c["auc_lr"], c["auc_rf"], t["auc_lr"], mem_rows[-1]["frac_syn_below_thresh"])

    # controls
    best = pops[default]
    ctrl = []
    ctrl.append({"control": "positive: independent marginals", **V.c2st(XH, draw_like_H(pops["G0_independent"]), v["c2st_repeats"], 0, seed)})
    ctrl.append({"control": "positive: default generator shifted +0.3 SD", **V.c2st(XH, draw_like_H(best, 0.3), v["c2st_repeats"], 0, seed)})
    def draw_fit_real(r):
        idx = np.concatenate([r.choice(np.where(yfit == g)[0], nH[g], replace=False) for g in (0, 1)])
        return Xfit_all[idx]
    ctrl.append({"control": "negative: real FIT children vs real held-out", **V.c2st(XH, draw_fit_real, v["c2st_repeats"], 0, seed)})
    # TRTR reference and bootstrap-memorisation positive control
    trtr = V.tstr(Xfit_all, yfit, XH, yH, seed)
    boot = Xfit_all[np.random.default_rng(seed).integers(0, len(Xfit_all), 2000)]
    mem_boot = V.memorisation(boot, Xfit_all, XH, cfg)

    marg = pd.concat(marg_rows, ignore_index=True)
    marg.to_csv(out / "val_marginals.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(out / "val_correlation.csv", index=False)
    pd.DataFrame(c2_rows).to_csv(out / "val_c2st.csv", index=False)
    pd.DataFrame(ctrl).to_csv(out / "val_c2st_controls.csv", index=False)
    tt = pd.DataFrame(tstr_rows)
    tt["trtr_auc_lr"], tt["trtr_auc_rf"] = trtr["auc_lr"], trtr["auc_rf"]
    tt.to_csv(out / "val_tstr.csv", index=False)
    pd.DataFrame(mem_rows + [{"model": "CONTROL_bootstrap_of_FIT", **mem_boot}]).to_csv(out / "val_memorisation.csv", index=False)
    pd.concat(cov_rows).to_csv(out / "val_coverage_subgroups.csv", index=False)
    pd.DataFrame(cov_extra).to_csv(out / "val_coverage_overall.csv", index=False)

    # verdict table (thresholds from config, applied mechanically)
    verdict = []
    for nm in pops:
        m = marg[marg["model"] == nm]
        c2 = next(r for r in c2_rows if r["model"] == nm)
        tr = next(r for r in tstr_rows if r["model"] == nm)
        me = next(r for r in mem_rows if r["model"] == nm)
        cr = [r for r in corr_rows if r["model"] == nm]
        cvg = pd.concat(cov_rows)
        cvg = cvg[cvg["model"] == nm]
        verdict.append({"model": nm, "marginals_pass_frac": float(m["pass"].mean()), "marginals_pass_frac_FITref": float(m["pass_fit_ref"].mean()),
                        "corr_ratio_TD": cr[0]["ratio"], "corr_ratio_HD": cr[1]["ratio"],
                        "corr_pass": bool(all(x["pass"] for x in cr)),
                        "c2st_auc_lr": c2["auc_lr"], "c2st_auc_rf": c2["auc_rf"], "c2st_perm_p": c2["perm_p_lr"],
                        "c2st_pass": bool(max(c2["auc_lr"], c2["auc_rf"]) <= v["c2st_auc"] and (np.isnan(c2["perm_p_lr"]) or c2["perm_p_lr"] > 0.05)),
                        "tstr_auc_lr": tr["auc_lr"], "tstr_auc_rf": tr["auc_rf"], "trtr_auc_lr": trtr["auc_lr"], "trtr_auc_rf": trtr["auc_rf"],
                        "tstr_pass": bool(max(tr["auc_lr"], tr["auc_rf"]) >= max(trtr["auc_lr"], trtr["auc_rf"]) - v["tstr_margin"]),
                        "memorisation_flag": me["flag"], "coverage_min": float(cvg["coverage"].min()), "coverage_pass": bool(cvg["pass"].all())})
    vd = pd.DataFrame(verdict)
    vd.to_csv(out / "val_verdict.csv", index=False)
    pos_ok = all(r["auc_lr"] > v["c2st_positive_control"] or r["auc_rf"] > v["c2st_positive_control"] for r in ctrl[:2])
    summary = {"default_generator": default, "n_fit_complete": int(len(fit)), "n_heldout_complete": int(len(H)),
               "heldout_by_group": nH, "positive_controls_detected": bool(pos_ok), "controls": ctrl,
               "trtr": trtr, "mem_bootstrap_control": mem_boot, "diagnostics_fit_only": diag}
    (out / "phase2_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        log.info("\nVERDICT TABLE\n%s", vd.round(3).to_string(index=False))
        log.info("\nCONTROLS\n%s", pd.DataFrame(ctrl).round(3).to_string(index=False))
    return summary
