"""One command to train everything, resumable, parallel, with progress. Windows/Linux/macOS, CPU only.
  python scripts/train_all.py --preset smoke      # ~1 min: pipeline check, NOT a result
  python scripts/train_all.py --preset quick      # 3 seeds x 3 arms x 50k transitions: a first look (not the pre-registered protocol)
  python scripts/train_all.py --preset full       # 10 seeds x 3 arms x 150k transitions (the pre-registered protocol for A vs R12, plus R12E)
Options: --workers N (default: CPU count - 1), --arms A,R12,R12E. Re-running continues where it stopped (finished jobs are skipped).
After training it runs the analysis, the report, exports the best-validation checkpoint of every learning run to exports/ and gate-checks it."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRESETS = {"smoke": dict(extra=["--smoke", "--smoke_steps", "3000"], seeds=1), "quick": dict(extra=["--steps", "50000", "--seeds", "0,1,2"], seeds=3),
           "full": dict(extra=[], seeds=10)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--preset", required=True, choices=list(PRESETS)); ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--arms", default="A,R12,R12E"); a = ap.parse_args()
    pr = PRESETS[a.preset]; smoke = a.preset == "smoke"; arms = a.arms.split(",")
    n_jobs = len(arms) * pr["seeds"] + 1
    nw = max(1, min(a.workers or max(1, (os.cpu_count() or 2) - 1), n_jobs))
    if not (ROOT / "data/state12_table_contexts.csv").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts/build_start_contexts.py")], check=True)
    jobdir = ROOT / "outputs/childstart" / ("smoke" if smoke else "jobs"); jobdir.mkdir(parents=True, exist_ok=True)
    cmd = lambda w: [sys.executable, str(ROOT / "run_experiment.py"), "--arms", a.arms, "--worker", str(w), "--nworkers", str(nw), *pr["extra"]]   # noqa: E731
    print(f"preset={a.preset} arms={arms} jobs={n_jobs} workers={nw}", flush=True)
    t0 = time.time(); procs = [subprocess.Popen(cmd(w), stdout=subprocess.DEVNULL, stderr=open(ROOT / f"outputs/worker{w}.log", "w")) for w in range(nw)]
    while any(p.poll() is None for p in procs):
        done = len(list(jobdir.glob("*.json"))); el = time.time() - t0
        print(f"\r[{time.strftime('%H:%M:%S')}] {done}/{n_jobs} jobs done, {el / 60:.1f} min elapsed" + (f", ~{el / done * (n_jobs - done) / 60:.0f} min left" if done else ""), end="", flush=True)
        time.sleep(15)
    print()
    if any(p.returncode for p in procs):
        sys.exit("a worker failed: see outputs/worker*.log (completed jobs are kept; re-run the same command to resume)")
    flag = ["--smoke"] if smoke else []
    for s in ("analyze_experiment.py", "make_report.py"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / s), *flag], check=True)
    rows = []
    for d in sorted((ROOT / "outputs/childstart/runs").glob("smoke_*" if smoke else "[AR]*")):
        if not (d / "summary.json").exists():
            continue
        m = json.loads((d / "summary.json").read_text()); out = ROOT / "exports" / f"childstart_{d.name}_best.pt"
        subprocess.run([sys.executable, str(ROOT / "tutor_integration/export_checkpoint.py"), "--run", str(d), "--which", "best", "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
        g = subprocess.run([sys.executable, str(ROOT / "tutor_integration/gate_check.py"), "--checkpoint", str(out)], capture_output=True, text=True)
        gd = json.loads(g.stdout)
        rows.append(dict(run=d.name, arm=m["arm"], seed=m["seed"], best_val_score=round(m["best_val_score"], 4), best_val_steps=m["best_val_steps"],
                         gate_passed=gd["vendored_gate_passed"], gate_failures=" | ".join(gd["failures"]), low_fatigue_break_rate=gd["details"].get("low_fatigue_break_rate")))
    with open(ROOT / "outputs/childstart" / ("deploy_candidates_smoke.csv" if smoke else "deploy_candidates.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"done in {(time.time() - t0) / 60:.1f} min. Gate-passing runs: {sum(r['gate_passed'] for r in rows)}/{len(rows)}. See outputs/childstart/REPORT*.md")


if __name__ == "__main__":
    main()
