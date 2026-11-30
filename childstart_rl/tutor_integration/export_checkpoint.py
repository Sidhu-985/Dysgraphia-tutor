"""Export a trained run to the exact checkpoint format of the main project (dysgraphia_rl/agents/double_dqn_agent.py::save):
    {"online_net": state_dict, "target_net": state_dict, "train_steps": int}   (key names net.0 / net.2 / net.4 are identical).
The file is a NEW file; it never overwrites the main project's checkpoint. Placing it is the other developer's decision (see INTEGRATION.md).
  python tutor_integration/export_checkpoint.py --run outputs/childstart/runs/R12E_0 --which best --out exports/childstart_R12E_0_best.pt
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

EXPECT = {"net.0.weight": (128, 12), "net.0.bias": (128,), "net.2.weight": (64, 128), "net.2.bias": (64,), "net.4.weight": (10, 64), "net.4.bias": (10,)}


def export(run: Path, which: str, out: Path) -> dict:
    sd = torch.load(run / f"{which}.pt", map_location="cpu", weights_only=True)
    bad = {k: (tuple(v.shape), EXPECT.get(k)) for k, v in sd.items() if k not in EXPECT or tuple(v.shape) != EXPECT[k]}
    assert not bad and set(sd) == set(EXPECT), f"state dict does not match the 12-128-64-10 network: {bad}"
    steps = json.loads((run / "summary.json").read_text()).get("best_val_steps" if which == "best" else "total_steps") or 0
    out.parent.mkdir(parents=True, exist_ok=True)
    clone = {k: v.clone() for k, v in sd.items()}
    torch.save({"online_net": sd, "target_net": clone, "train_steps": int(steps)}, out)   # target = online (sync point), as after a target update
    man = {"source_run": str(run.name), "which": which, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "format": "main-project double_dqn_agent.save()",
           "note": "SIMULATION-trained policy; not validated on real children. Must pass the backend behavioural gate before it makes live decisions."}
    (out.with_suffix(".manifest.json")).write_text(json.dumps(man, indent=1))
    return man


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--which", default="best", choices=["best", "final"])
    ap.add_argument("--out", required=True); a = ap.parse_args()
    print(json.dumps(export(Path(a.run), a.which, Path(a.out)), indent=1))
