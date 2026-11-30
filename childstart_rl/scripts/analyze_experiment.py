"""Child-start study analysis (aggregate-only): H9 = R12 > A on held-out children (T2_s12), exact one-sided Mann-Whitney U, 10 vs 10 runs,
bootstrap 95% CI, Hedges g, MDE; learning checks; baselines. Usage: python scripts/analyze_experiment.py [--base .] [--smoke]"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

rng = np.random.default_rng(20261508)


def main(b: Path, smoke: bool):
    d = b / "outputs/childstart" / ("smoke" if smoke else "jobs"); out = b / "outputs/childstart" / ("tables_smoke" if smoke else "tables"); out.mkdir(exist_ok=True)
    pre = "smoke_" if smoke else ""
    seeds = sorted(int(p.stem.split("_")[-1]) for p in d.glob(f"{pre}A_*.json"))
    ld = lambda j, s: np.load(d / f"{j}.npz")[f"{j}|{s}|dS"]                     # noqa: E731
    A = {s: np.array([ld(f"{pre}A_{k}", s).mean() for k in seeds]) for s in ("T2_s12", "TRAIN_A", "TRAIN_R12")}
    R = {s: np.array([ld(f"{pre}R12_{k}", s).mean() for k in seeds]) for s in ("T2_s12", "TRAIN_A", "TRAIN_R12")}
    bl = np.load(d / f"{pre}baselines.npz")
    a, r = A["T2_s12"], R["T2_s12"]; n = len(a)
    boot = rng.choice(r, (10000, n)).mean(1) - rng.choice(a, (10000, n)).mean(1)
    row = dict(hypothesis="H9: R12 > A on held-out children (T2_s12)", n_runs_per_arm=n, mean_A=a.mean(), mean_R12=r.mean(), diff=r.mean() - a.mean(),
               ci_lo=float(np.percentile(boot, 2.5)), ci_hi=float(np.percentile(boot, 97.5)))
    if n >= 2:
        sp = np.sqrt(((n - 1) * a.var(ddof=1) + (n - 1) * r.var(ddof=1)) / (2 * n - 2))
        se = np.sqrt(a.var(ddof=1) / n + r.var(ddof=1) / n)
        dfw = se ** 4 / ((a.var(ddof=1) / n) ** 2 / (n - 1) + (r.var(ddof=1) / n) ** 2 / (n - 1)) if se > 0 else 2 * n - 2
        row.update(hedges_g=float((r.mean() - a.mean()) / sp * (1 - 3 / (8 * n - 9))) if sp > 0 else np.nan,
                   p_exact_one_sided=float(stats.mannwhitneyu(r, a, alternative="greater", method="exact").pvalue),
                   MDE=float((stats.t.ppf(0.95, dfw) + stats.t.ppf(0.80, dfw)) * se))
        row["supported"] = bool(row["p_exact_one_sided"] < 0.05)
    pd.DataFrame([row]).to_csv(out / "h9.csv", index=False)
    lc = []
    for arm, D, s in (("A", A, "TRAIN_A"), ("R12", R, "TRAIN_R12")):
        dn = bl[f"do_nothing|{s}|dS"].mean(); rd = np.mean([bl[f"random#{k}|{s}|dS"].mean() for k in range(20)])
        nb = int(((D[s] > dn) & (D[s] > rd)).sum()); lc.append(dict(arm=arm, set=s, mean=D[s].mean(), do_nothing=dn, random=rd, runs_beating_both=nb, runs=n, PASS=nb >= 0.8 * n))
    pd.DataFrame(lc).to_csv(out / "learning_check.csv", index=False)
    base_rows = [dict(policy=p, mean_T2_s12=float(bl[f"{p}|T2_s12|dS"].mean())) for p in ("do_nothing", "static_curriculum", "rule")]
    base_rows.append(dict(policy="random (20 draws)", mean_T2_s12=float(np.mean([bl[f"random#{k}|T2_s12|dS"].mean() for k in range(20)]))))
    pd.DataFrame(base_rows).to_csv(out / "baselines.csv", index=False)
    print(json.dumps({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}, indent=1, default=float))


def r12e_section(b: Path, smoke: bool):
    """Exploratory R12E analysis (docs/PREREG_R12E_context_starts.md): cross-evaluation of all arms on constant-start (T2_s12) and
    varied-start (T2_s12E and the three contexts) held-out children. Aggregates only. No hypothesis test is run on the smoke data."""
    d = b / "outputs/childstart" / ("smoke" if smoke else "jobs"); out = b / "outputs/childstart" / ("tables_smoke" if smoke else "tables"); out.mkdir(exist_ok=True)
    pre = "smoke_" if smoke else ""
    seeds = sorted(int(p.stem.split("_")[-1]) for p in d.glob(f"{pre}R12E_*.json"))
    if not seeds:
        return None
    sets = ["T2_s12", "T2_s12E", "T2_s12E_fresh", "T2_s12E_moderate_load", "T2_s12E_heavy_load"]
    rows, per = [], {}
    for arm in ("A", "R12", "R12E"):
        for st in sets:
            v = np.array([np.load(d / f"{pre}{arm}_{k}.npz")[f"{pre}{arm}_{k}|{st}|dS"].mean() for k in seeds]); per[(arm, st)] = v
            rows.append(dict(arm=arm, set=st, n_runs=len(v), mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan))
    bl = np.load(d / f"{pre}baselines.npz")
    for p_ in ("do_nothing", "static_curriculum", "rule"):
        for st in sets:
            rows.append(dict(arm=f"baseline:{p_}", set=st, n_runs=1, mean=float(bl[f"{p_}|{st}|dS"].mean()), sd=np.nan))
    pd.DataFrame(rows).to_csv(out / "cross_evaluation.csv", index=False)
    tests = []
    if len(seeds) >= 3:
        for st in sets:
            for (x, y) in (("R12E", "R12"), ("R12E", "A")):
                u, v = per[(x, st)], per[(y, st)]
                tests.append(dict(set=st, contrast=f"{x} > {y}", diff=float(u.mean() - v.mean()),
                                  p_exact_one_sided=float(stats.mannwhitneyu(u, v, alternative="greater", method="exact").pvalue) if len(u) <= 10 else np.nan,
                                  note="exploratory, not multiplicity-corrected"))
        u, v = per[("R12E", "T2_s12")], per[("R12", "T2_s12")]; n = len(u)
        bt = rng.choice(u, (10000, n)).mean(axis=1) - rng.choice(v, (10000, n)).mean(axis=1); lo = float(np.percentile(bt, 5))
        tests.append(dict(set="T2_s12", contrast="E2 non-inferiority: R12E - R12 lower 90% bound > -0.02", diff=float(u.mean() - v.mean()), p_exact_one_sided=np.nan,
                          note=f"bootstrap 5th percentile = {lo:.4f}; non-inferior = {lo > -0.02}"))
        pd.DataFrame(tests).to_csv(out / "r12e_contrasts.csv", index=False)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default=str(Path(__file__).resolve().parents[1])); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); main(Path(a.base), a.smoke); r12e_section(Path(a.base), a.smoke)
