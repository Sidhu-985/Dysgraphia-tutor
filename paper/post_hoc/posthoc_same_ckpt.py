"""POST HOC (review response): gate AND held-out skill gain for the SAME checkpoints.
For every run, both the final and the best-validation checkpoint are (a) run through the vendored
behavioural gate and (b) evaluated on the held-out sets with the study's own common-random-number
evaluation. Also records the fatigue distribution of states visited on each arm's training set.
Run with the child-start venv:  python posthoc_same_ckpt.py <childstart_root> <out.json>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml

base = Path(sys.argv[1]); out = Path(sys.argv[2])
sys.path[:0] = [str(base / "src"), str(base / "tutor_integration")]
from dgpop.rl.childstart import build_world, default_paths
from dgpop.rl.phase5 import evaluate_set
from dgpop.rl.agent import QNet
from dgpop.startstates import load_contexts
from gate_check import gate, load_q

torch.set_num_threads(1)
cfg = yaml.safe_load((base / "configs/phase5.yaml").read_text())
tp, hp = default_paths(base)
ctx = pd.read_csv(base / "data/state12_table_contexts.csv")
W = build_world(tp, hp, cfg["dynamics_train"]["theta_split_seed"], cfg["dynamics_train"]["frac_train_theta"], ctx_table=ctx)

SETS = ["T2_s12", "T2_s12E", "T2_s12E_fresh", "T2_s12E_moderate_load", "T2_s12E_heavy_load"]
TRAIN = {"A": "TRAIN_A", "R12": "TRAIN_R12", "R12E": "TRAIN_R12E"}

def policy(path):
    net = QNet(); net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)); net.eval()
    def act(obs, t, rng):
        with torch.no_grad():
            return net(torch.as_tensor(np.asarray(obs, np.float32))).argmax(1).numpy()
    return act

res = {}
for arm in ("A", "R12", "R12E"):
    for sd in range(10):
        rid = f"{arm}_{sd}"; rdir = base / "outputs/childstart/runs" / rid
        for kind in ("final", "best"):
            p = rdir / f"{kind}.pt"
            ok, fails, det = gate(load_q(p))
            pol = policy(p)
            sc = {s: float(evaluate_set(pol, W, s)["dS"].mean()) for s in SETS}
            tr = evaluate_set(pol, W, TRAIN[arm], ext=True)["audit"]
            res[f"{rid}|{kind}"] = dict(arm=arm, seed=sd, kind=kind, gate_passed=bool(ok), failures=fails,
                                        break_rate_lowF=det.get("low_fatigue_break_rate"), scores=sc,
                                        train_fatigue_bins=tr.get("bin_steps"), train_req_breaks=tr.get("bin_requested_breaks"))
            print(rid, kind, ok, round(sc["T2_s12"], 4), round(sc["T2_s12E"], 4), flush=True)
out.write_text(json.dumps(res, indent=1))
