"""Build the context-varied start table (data/state12_table_contexts.csv, PRIVATE, per-child) and an aggregate-only validation JSON
(outputs/start_contexts_validation.json, safe to share). Deterministic: same inputs + config -> same bytes.
  python scripts/build_start_contexts.py [--base .]"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dgpop.startstates import build_context_table, config_hash, load_contexts, validation_summary  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default=str(Path(__file__).resolve().parents[1])); a = ap.parse_args()
    base = Path(a.base)
    cfg = load_contexts(base / "configs/start_contexts.yaml")
    t = pd.read_csv(base / "data/state12_table.csv"); th = pd.read_csv(base / "data/accepted_params_A.csv")
    ctx = build_context_table(t, th, cfg)
    assert not any(c.lower().startswith("group") for c in ctx.columns)
    ctx.to_csv(base / "data/state12_table_contexts.csv", index=False)
    v = validation_summary(ctx, t, th)
    sens = {}
    for ls in cfg["sensitivity"]["load_scale"]:
        c2 = build_context_table(t, th, cfg, load_scale=ls)
        sens[f"load_scale={ls}"] = c2.groupby("context", sort=False)["fatigue_proxy"].mean().round(4).to_dict()
    for ts in cfg["sensitivity"]["trial_seconds"]:
        c2 = build_context_table(t, th, cfg, trial_seconds=ts)
        sens[f"trial_seconds={ts}"] = c2.groupby("context", sort=False)["fatigue_proxy"].mean().round(4).to_dict()
    v["sensitivity_mean_fatigue_proxy_by_context"] = sens
    v["config_hash"] = config_hash(cfg)
    (base / "outputs").mkdir(exist_ok=True)
    (base / "outputs/start_contexts_validation.json").write_text(json.dumps(v, indent=1, default=float))
    print("wrote data/state12_table_contexts.csv (PRIVATE) and outputs/start_contexts_validation.json; config", v["config_hash"])
