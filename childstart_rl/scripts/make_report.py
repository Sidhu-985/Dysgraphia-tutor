"""Aggregate training logs into outputs/childstart/REPORT.md + learning_curves.png (aggregate-only; safe to share).
  python scripts/make_report.py [--base .] [--smoke]"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COL = {"A": "#7a7a7a", "R12": "#1f6fb2", "R12E": "#c2551d"}


def main(b: Path, smoke: bool):
    root = b / "outputs/childstart"; runs = root / "runs"; pre = "smoke_" if smoke else ""
    dirs = sorted(d for d in runs.glob(f"{pre}*_*") if (d / "summary.json").exists() and (smoke or not d.name.startswith("smoke_")))
    ev = []
    for d in dirs:
        m = json.loads((d / "summary.json").read_text()); e = pd.read_csv(d / "eval_log.csv"); e["arm"], e["seed"] = m["arm"], m["seed"]; ev.append(e)
    if not ev:
        print("no completed runs"); return
    ev = pd.concat(ev)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for arm, g in ev[ev.set == "VAL_s12"].groupby("arm"):
        piv = g.pivot_table(index="steps", columns="seed", values="dS_mean"); m, s = piv.mean(axis=1), piv.std(axis=1)
        ax[0].plot(m.index, m, color=COL[arm], label=f"{arm} (n={piv.shape[1]})"); ax[0].fill_between(m.index, m - s.fillna(0), m + s.fillna(0), color=COL[arm], alpha=.15)
    ax[0].set(title="Validation skill gain (constant start)", xlabel="training transitions", ylabel="mean dS"); ax[0].legend()
    for arm, g in ev[ev.set == "VAL_s12E"].groupby("arm"):
        piv = g.pivot_table(index="steps", columns="seed", values="dS_mean"); ax[1].plot(piv.index, piv.mean(axis=1), color=COL[arm], label=arm)
    ax[1].set(title="Validation skill gain (varied start contexts)", xlabel="training transitions"); ax[1].legend()
    for arm, g in ev[ev.set == "VAL_s12"].groupby("arm"):
        piv = g.pivot_table(index="steps", columns="seed", values="max_action_share"); ax[2].plot(piv.index, piv.mean(axis=1), color=COL[arm], label=arm)
    ax[2].axhline(0.6, ls="--", color="k", lw=.8); ax[2].set(title="Largest single-action share (collapse flag at 0.6)", xlabel="training transitions"); ax[2].legend()
    fig.tight_layout(); fig.savefig(root / ("learning_curves_smoke.png" if smoke else "learning_curves.png"), dpi=130)
    last = ev[ev.steps == ev.groupby(["arm", "seed", "set"]).steps.transform("max")]
    tab = last.groupby(["arm", "set"]).agg(n=("seed", "nunique"), dS=("dS_mean", "mean"), break_rate=("break_rate", "mean"), veto=("veto_rate", "mean"),
                                         terminated=("terminated", "mean"), max_share=("max_action_share", "mean"),
                                         dominance_flags=("flag_dominance", "sum")).round(4).reset_index()
    lines = ["# Training report (aggregates only)", "", "Last monitor tick of each run; validation children only. NOT a test result.", "", tab.to_markdown(index=False), ""]
    tt = root / ("tables_smoke" if smoke else "tables")
    for f, h in (("h9.csv", "H9 (pre-registered): R12 > A on held-out children"), ("cross_evaluation.csv", "Cross-evaluation (held-out children)"),
                 ("r12e_contrasts.csv", "R12E contrasts (exploratory)")):
        if (tt / f).exists():
            lines += [f"## {h}", "", pd.read_csv(tt / f).round(4).to_markdown(index=False), ""]
    if smoke:
        lines.insert(2, "**SMOKE RUN: pipeline check only (a few thousand transitions). These numbers are not evidence.**")
    (root / ("REPORT_smoke.md" if smoke else "REPORT.md")).write_text("\n".join(lines))
    print("wrote", root / ("REPORT_smoke.md" if smoke else "REPORT.md"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default=str(Path(__file__).resolve().parents[1])); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); main(Path(a.base), a.smoke)
