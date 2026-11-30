"""Child-start study runner. Arms: A (five hand-picked learners), R12 (real children's 12-D start states), R12E (R12 + evidence-based
start contexts, exploratory). Pre-registrations: docs/PREREG_R12_vs_A.md (A vs R12), docs/PREREG_R12E_context_starts.md (R12E). Resumable: each job writes outputs/childstart/jobs/<id>.npz/.json and is skipped if present.
  python run_experiment.py --smoke                       # a few thousand steps, 1 seed per arm (checks the pipeline; NOT a result)
  python run_experiment.py --worker 0 --nworkers 1       # the pre-registered comparison (10 + 10 runs, 150k transitions each)
  python run_experiment.py --arms A,R12,R12E ...         # also train the exploratory R12E arm (recommended: scripts/train_all.py does all of it)
  python scripts/analyze_experiment.py                   # H9 test and summary tables (after all jobs)"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from dgpop.rl.childstart import build_world, default_paths  # noqa: E402
from dgpop.rl.env import RewardCfg  # noqa: E402
from dgpop.rl.phase5 import BASELINES, _agent_policy, evaluate_set  # noqa: E402
from dgpop.rl.train import train_agent  # noqa: E402
from dgpop.startstates import build_context_table, config_hash, load_contexts  # noqa: E402
from dgpop.tracking import Tracker  # noqa: E402
import pandas as pd  # noqa: E402

log = logging.getLogger("dgpop")
SETS_BASE = ["T2_s12", "TRAIN_R12", "TRAIN_A"]
SETS_CTX = ["T2_s12E", "TRAIN_R12E", "T2_s12E_fresh", "T2_s12E_moderate_load", "T2_s12E_heavy_load"]
VAL = {"A": ["VAL_s12"], "R12": ["VAL_s12"], "R12E": ["VAL_s12", "VAL_s12E"]}      # checkpoint selection uses validation children only


def jobs(cfg, smoke, arms, seeds=None):
    seeds = seeds if seeds is not None else ([0] if smoke else cfg["seeds"]["train_run_seeds"])
    J = [dict(id=f"{'smoke_' if smoke else ''}{arm}_{sd}", arm=arm, seed=sd) for arm in arms for sd in seeds]
    J.append(dict(id=f"{'smoke_' if smoke else ''}baselines", arm="-", seed=0))
    return J


def run(job, W, cfg, out, steps, sets, cfg_hash, monitor_every):
    t0 = time.time(); tr, ag_cfg = cfg["train"], cfg["agent"]; arrays, audits = {}, {}
    SETS = sets
    if job["arm"] == "-":
        pols = dict(BASELINES)
        for k in range(20):
            for s in SETS:
                arrays[f"random#{k}|{s}|dS"] = evaluate_set(BASELINES["random"], W, s, policy_seed=k)["dS"]
    else:
        trk = Tracker(out.parent / "runs", job["id"], job["arm"], job["seed"], W, VAL[job["arm"]], cfg_hash, RewardCfg(**cfg["reward"]),
                      extra=dict(total_steps=steps, n_env=tr["n_env"], T=tr["T"], utd=tr["utd"], lr=ag_cfg["lr"], gamma=ag_cfg["gamma"]))
        ag, logs = train_agent(W.sources[job["arm"]], job["seed"], W.th_train, monitor=trk, monitor_every=monitor_every, total_steps=steps, n_env=tr["n_env"], T=tr["T"], utd=tr["utd"],
                               warmup=min(tr["warmup"], steps // 2), batch=ag_cfg["batch"], eps=tuple(tr["eps"]), beta=tuple(ag_cfg["beta"]),
                               reward=RewardCfg(**cfg["reward"]), per=ag_cfg["per"], double=ag_cfg["double"], zeta=ag_cfg["zeta"], lr=ag_cfg["lr"], gamma=ag_cfg["gamma"])
        pols = {job["id"]: _agent_policy(ag)}
        (out.parent / "agents").mkdir(exist_ok=True); torch.save(ag.on.state_dict(), out.parent / "agents" / f"{job['id']}.pt")
    for p, pol in pols.items():
        for s in SETS:
            r = evaluate_set(pol, W, s, ext=True)
            arrays[f"{p}|{s}|dS"] = r["dS"]; audits[f"{p}|{s}"] = r["audit"]
    if job["arm"] != "-":
        trk.finish(ag, final_scores={k.split("|")[1]: float(v.mean()) for k, v in arrays.items() if k.endswith("|dS")})
    np.savez_compressed(out / f"{job['id']}.npz", **arrays)
    (out / f"{job['id']}.json").write_text(json.dumps(dict(job=job, steps=steps, seconds=time.time() - t0, audit=audits), default=float))
    log.info("done %s in %.0fs", job["id"], time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0); ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="short pipeline check (3000 transitions); results are NOT evidence")
    ap.add_argument("--smoke_steps", type=int, default=3000)
    ap.add_argument("--base", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--arms", default="A,R12", help="comma list from A,R12,R12E (A,R12 = the pre-registered comparison)")
    ap.add_argument("--seeds", default="", help="comma list overriding the 10 pre-registered training seeds (e.g. 0,1,2)")
    ap.add_argument("--steps", type=int, default=0, help="override transitions per run (default 150000); non-default runs are NOT the pre-registered protocol")
    ap.add_argument("--monitor_every", type=int, default=10000)
    ap.add_argument("--threads", type=int, default=1, help="torch threads per worker (1 is best when running several workers)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S"); torch.set_num_threads(a.threads)
    base = Path(a.base); cfg = yaml.safe_load((base / "configs/phase5.yaml").read_text())
    arms = [x for x in a.arms.split(",") if x]; assert set(arms) <= {"A", "R12", "R12E"}, arms
    tp, hp = default_paths(base); scfg = load_contexts(base / "configs/start_contexts.yaml")
    cpath = base / "data/state12_table_contexts.csv"
    ctx = pd.read_csv(cpath) if cpath.exists() else build_context_table(pd.read_csv(tp), pd.read_csv(hp), scfg)
    W = build_world(tp, hp, cfg["dynamics_train"]["theta_split_seed"], cfg["dynamics_train"]["frac_train_theta"], ctx_table=ctx)
    sets = SETS_BASE + SETS_CTX
    cfg_hash = config_hash({"phase5": cfg, "start": scfg})
    log.info("children: fit %d, held-out %d (val %d, test %d)", W.meta["n_fit"], W.meta["n_heldout"], W.meta["n_val"], W.meta["n_test"])
    out = base / "outputs/childstart" / ("smoke" if a.smoke else "jobs"); out.mkdir(parents=True, exist_ok=True)
    steps = a.smoke_steps if a.smoke else (a.steps or cfg["train"]["total_steps"])
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None
    mon = max(500, a.smoke_steps // 3) if a.smoke else a.monitor_every
    mine = [j for i, j in enumerate(jobs(cfg, a.smoke, arms, seeds)) if i % a.nworkers == a.worker]
    for j in mine:
        if not (out / f"{j['id']}.json").exists():
            run(j, W, cfg, out, steps, sets, cfg_hash, mon)
    log.info("worker %d finished (%d jobs)", a.worker, len(mine))
