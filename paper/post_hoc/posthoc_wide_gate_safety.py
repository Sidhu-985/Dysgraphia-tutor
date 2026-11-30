"""POST HOC, REPORT-ONLY: the W3 (struggling, frustrated) and W5 (high fatigue) populations of
posthoc_wide_gate.py, after the backend's real safety layer. Each state gets a fresh session whose
consecutive-failure count matches its retry slot (retry_count * 5); no other history.
  python posthoc_wide_gate_safety.py <tutor_source_root> <childstart_root> <out.json>"""
import json, sys
from pathlib import Path
import numpy as np

root, base, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path[:0] = [str(root / "backend"), str(base / "tutor_integration"), str(Path(__file__).resolve().parent)]
from app.safety.safety_layer import apply_safety_layer
from app.state.session_context import SessionContext
from gate_check import ACTIONS, NAMES, load_q
from posthoc_wide_gate_pops import pop

INC, FREE = ACTIONS.index("INCREASE_DIFFICULTY"), ACTIONS.index("SWITCH_TO_FREE_WRITING_MODE")
P = {k: pop(k) for k in ("W3", "W5")}
gated = json.loads((Path(__file__).resolve().parent / "wide_gate_results.json").read_text())
res = {}
for rid, g in gated.items():
    if not g["gate_passed"]:
        continue
    q = load_q(base / "exports" / f"childstart_{rid}_best.pt"); row = {}
    for k, X in P.items():
        raw = np.argmax(q(X), 1); safe = []
        for s, a in zip(X, raw):
            fd = {n: float(v) for n, v in zip(NAMES, s)}
            n_fail = int(round(fd["retry_count"] * 5))
            sess = SessionContext(session_id="w", child_id="sim", consecutive_fails=n_fail, retries_on_current_exercise=n_fail)
            safe.append(apply_safety_layer(int(a), sess, fd).safe_action_id)
        safe = np.array(safe); bad = [INC, FREE] if k == "W3" else [INC]
        row[f"{k}_raw"] = float(np.isin(raw, bad).mean()); row[f"{k}_after_safety"] = float(np.isin(safe, bad).mean())
    res[rid] = row; print(rid, row, flush=True)
out.write_text(json.dumps(res, indent=1))
