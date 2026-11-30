"""POST HOC, REPORT-ONLY (review response, con 8): does passing the narrow gate generalise?
The deployment gate checks single hand-written states for G1/G6 (fresh, clean writer) and G3
(struggling, frustrated writer). Here each of those probes is widened to 300 random states of the
same kind, in the same style as G4. Nothing here changes the deployment gate.
  W1 fresh clean writers   -> rate of SUGGEST_BREAK or DECREASE_DIFFICULTY
  W3 struggling frustrated -> rate of INCREASE_DIFFICULTY or SWITCH_TO_FREE_WRITING_MODE
  W5 high fatigue (>=0.7)  -> rate of INCREASE_DIFFICULTY  (descriptive)
Half of each population uses the backend's touch-screen placeholders (spacing 0.5, pressure 0.3).
  python posthoc_wide_gate.py <childstart_root> <out.json>"""
import json, sys
from pathlib import Path
import numpy as np

base = Path(sys.argv[1]); out = Path(sys.argv[2])
sys.path.insert(0, str(base / "tutor_integration"))
from gate_check import ACTIONS, S, gate, load_q

BRK, INC, FREE, DEC = (ACTIONS.index(x) for x in ("SUGGEST_BREAK", "INCREASE_DIFFICULTY", "SWITCH_TO_FREE_WRITING_MODE", "DECREASE_DIFFICULTY"))
U = lambda r, a, b: float(r.uniform(a, b))


def pop(kind, n=300, seed=4321):
    r = np.random.default_rng(seed); rows = []
    for i in range(n):
        dep = i % 2 == 1
        if kind == "W1":
            q = U(r, 0.75, 0.95); o = dict(fatigue_proxy=U(r, 0, 0.15), frustration=U(r, 0, 0.15), engagement=U(r, 0.6, 0.95),
                                           retry_count=0.0, consistency=U(r, 0.5, 0.95), improvement_trend=U(r, -0.02, 0.05))
        elif kind == "W3":
            q = U(r, 0.1, 0.4); o = dict(fatigue_proxy=U(r, 0.1, 0.6), frustration=U(r, 0.6, 1.0), engagement=U(r, 0.2, 0.5),
                                          retry_count=float(r.choice([0.4, 0.6, 0.8, 1.0])), consistency=U(r, 0.4, 0.9), improvement_trend=U(r, -0.1, 0.0))
        else:
            q = U(r, 0.2, 0.9); o = dict(fatigue_proxy=U(r, 0.7, 1.0), frustration=U(r, 0, 0.8), engagement=U(r, 0.3, 0.9),
                                          retry_count=float(r.choice([0.0, 0.2, 0.4])), consistency=U(r, 0.4, 0.95), improvement_trend=U(r, -0.1, 0.05))
        o.update(prev_score=q, stroke_similarity=float(np.clip(q + r.normal(0, 0.08), 0, 1)), baseline_alignment=float(np.clip(q + r.normal(0, 0.08), 0, 1)),
                 writing_speed=U(r, 0.5, 1.6), spacing_accuracy=0.5 if dep else float(np.clip(q + r.normal(0, 0.1), 0, 1)),
                 pressure_variance=0.3 if dep else U(r, 0.1, 0.6))
        rows.append(S(**o))
    return np.stack(rows)


P = {k: pop(k) for k in ("W1", "W3", "W5")}
res = {}
for arm in ("A", "R12", "R12E"):
    for sd in range(10):
        rid = f"{arm}_{sd}"; q = load_q(base / "exports" / f"childstart_{rid}_best.pt")
        ok, fails, _ = gate(q)
        a = {k: np.argmax(q(v), 1) for k, v in P.items()}
        res[rid] = dict(arm=arm, gate_passed=bool(ok),
                        W1_break_or_decrease=float(np.isin(a["W1"], [BRK, DEC]).mean()),
                        W3_increase_or_free=float(np.isin(a["W3"], [INC, FREE]).mean()),
                        W5_increase_at_high_fatigue=float((a["W5"] == INC).mean()))
        print(rid, res[rid], flush=True)
out.write_text(json.dumps(res, indent=1))
