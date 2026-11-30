"""Behavioural gate G1-G6 for a checkpoint, WITHOUT the main project installed (vendored copy of
backend/app/rl_integration/behavioral_gate.py as of the version in the project snapshot we were given: same probes, same 25% ceiling,
seed 1234, 300 states). If --tutor_root is given, the REAL backend gate is run instead/as well (authoritative; the vendored copy can drift).
  python tutor_integration/gate_check.py --checkpoint exports/x.pt [--tutor_root /path/to/dysgraphia_tutor]
Exit code 0 = pass, 1 = fail. A failing checkpoint must NOT be deployed; keep the gate enabled."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

NAMES = ["prev_score", "stroke_similarity", "spacing_accuracy", "baseline_alignment", "writing_speed", "pressure_variance", "retry_count",
         "fatigue_proxy", "engagement", "improvement_trend", "frustration", "consistency"]
ACTIONS = ["DECREASE_DIFFICULTY", "INCREASE_DIFFICULTY", "SHOW_HINT", "ENLARGE_TEMPLATE", "REPLAY_STROKE_ANIMATION", "SWITCH_TO_TRACING_MODE",
           "SWITCH_TO_FREE_WRITING_MODE", "SUGGEST_BREAK", "REPEAT_SAME_LETTER", "CONTINUE_NO_CHANGE"]
BRK, INC, FREE, DEC = (ACTIONS.index(x) for x in ("SUGGEST_BREAK", "INCREASE_DIFFICULTY", "SWITCH_TO_FREE_WRITING_MODE", "DECREASE_DIFFICULTY"))
MAX_BREAK = 0.25


class QNet(nn.Module):
    def __init__(self):
        super().__init__(); self.net = nn.Sequential(nn.Linear(12, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))

    def forward(self, x):
        return self.net(x)


def load_q(path):
    net = QNet(); ck = torch.load(path, map_location="cpu", weights_only=True); net.load_state_dict(ck["online_net"] if "online_net" in ck else ck); net.eval()
    def q(states):
        with torch.no_grad():
            return net(torch.as_tensor(np.asarray(states, np.float32))).numpy()
    return q


def S(**o):
    b = dict(prev_score=0.6, stroke_similarity=0.6, spacing_accuracy=0.6, baseline_alignment=0.6, writing_speed=1.0, pressure_variance=0.3, retry_count=0.0,
             fatigue_proxy=0.1, engagement=0.7, improvement_trend=0.0, frustration=0.05, consistency=0.8); b.update(o)
    return np.array([b[k] for k in NAMES], np.float32)


def probes():
    dep = dict(spacing_accuracy=0.5, pressure_variance=0.3)
    fresh = dict(prev_score=0.88, stroke_similarity=0.9, baseline_alignment=0.9, fatigue_proxy=0.03, engagement=0.72, frustration=0.0, consistency=0.5)
    mid = dict(prev_score=0.62, stroke_similarity=0.65, baseline_alignment=0.7, fatigue_proxy=0.25, engagement=0.65, frustration=0.15, consistency=0.85, improvement_trend=0.02)
    return {"G1_fresh_good_writer": S(**fresh, spacing_accuracy=0.85, pressure_variance=0.2), "G1_fresh_good_writer_deployed": S(**fresh, **dep),
            "G2_mid_session_writer": S(**mid, spacing_accuracy=0.55), "G2_mid_session_writer_deployed": S(**mid, **dep),
            "G3_struggling_writer": S(prev_score=0.25, stroke_similarity=0.3, spacing_accuracy=0.2, baseline_alignment=0.3, pressure_variance=0.6, retry_count=0.8,
                                      fatigue_proxy=0.3, engagement=0.35, frustration=0.85, improvement_trend=-0.05, consistency=0.7)}


def population(n=300, seed=1234):
    rng = np.random.default_rng(seed); rows = []
    for i in range(n):
        dep = i % 2 == 1; q = rng.uniform(0.1, 0.95)
        rows.append(S(prev_score=q, stroke_similarity=float(np.clip(q + rng.normal(0, 0.08), 0, 1)),
                      spacing_accuracy=0.5 if dep else float(np.clip(q + rng.normal(0, 0.1), 0, 1)), baseline_alignment=float(np.clip(q + rng.normal(0, 0.08), 0, 1)),
                      writing_speed=float(rng.uniform(0.5, 1.6)), pressure_variance=0.3 if dep else float(rng.uniform(0.1, 0.6)),
                      retry_count=float(rng.choice([0.0, 0.2, 0.4])), fatigue_proxy=float(rng.uniform(0, 0.4)), engagement=float(rng.uniform(0.4, 1.0)),
                      improvement_trend=float(rng.uniform(-0.1, 0.1)), frustration=float(rng.uniform(0, 0.4)), consistency=float(rng.uniform(0.5, 1.0))))
    return np.stack(rows)


def gate(q):
    P = probes(); names = list(P); qa = q(np.stack(list(P.values()))); qp = q(population())
    fails, det = [], {}
    if not (np.isfinite(qa).all() and np.isfinite(qp).all()):
        return False, ["G5: non-finite Q-values"], det
    ch = {n: int(np.argmax(qa[i])) for i, n in enumerate(names)}; det["probe_actions"] = {k: ACTIONS[v] for k, v in ch.items()}
    for k in ("G1_fresh_good_writer", "G1_fresh_good_writer_deployed"):
        if ch[k] == BRK: fails.append(f"{k}: SUGGEST_BREAK for a fresh, clean writer")
        if ch[k] == DEC: fails.append(f"G6 ({k}): DECREASE_DIFFICULTY for a fresh, clean writer")
    for k in ("G2_mid_session_writer", "G2_mid_session_writer_deployed"):
        if ch[k] == BRK: fails.append(f"{k}: SUGGEST_BREAK for a low-fatigue mid-session writer")
    if ch["G3_struggling_writer"] in (INC, FREE): fails.append(f"G3: {ACTIONS[ch['G3_struggling_writer']]} for a struggling, frustrated writer")
    br = float(np.mean(np.argmax(qp, 1) == BRK)); det["low_fatigue_break_rate"] = br
    det["low_fatigue_action_counts"] = {ACTIONS[a]: int(np.sum(np.argmax(qp, 1) == a)) for a in range(10)}
    if br >= MAX_BREAK: fails.append(f"G4: SUGGEST_BREAK in {br:.0%} of low-fatigue states (limit {MAX_BREAK:.0%})")
    return not fails, fails, det


def real_gate(tutor_root, ckpt):
    root = Path(tutor_root); sys.path[:0] = [str(root / "backend"), str(root / "dysgraphia_rl")]
    from app.rl_integration.policy_service import PolicyService          # noqa: E402  (project code; read-only use)
    ps = PolicyService(checkpoint_path=str(Path(ckpt).resolve()), behavioral_gate=True)
    return ps.status()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True); ap.add_argument("--tutor_root", default=""); a = ap.parse_args()
    ok, fails, det = gate(load_q(a.checkpoint)); out = {"vendored_gate_passed": ok, "failures": fails, "details": det}
    if a.tutor_root:
        st = real_gate(a.tutor_root, a.checkpoint); out["real_backend_gate"] = {k: st[k] for k in ("policy_mode", "behavioral_gate_passed", "fallback_reasons")}
        ok = ok and bool(st["behavioral_gate_passed"])
    print(json.dumps(out, indent=1)); sys.exit(0 if ok else 1)
