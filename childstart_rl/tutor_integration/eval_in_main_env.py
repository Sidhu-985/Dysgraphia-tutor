"""Evaluate a checkpoint INSIDE the main project's own simulator (DysgraphiaTutorEnv), next to its rule-based and do-nothing baselines,
on identical episode seeds. This is the cross-simulator check: a policy trained in the child-start simulator that only works there has
learned that simulator, not the task. SIMULATED results only.
  python tutor_integration/eval_in_main_env.py --checkpoint exports/x.pt --tutor_root /path/to/dysgraphia_tutor --episodes 200"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_check import load_q  # noqa: E402


def main(a):
    root = Path(a.tutor_root); sys.path[:0] = [str(root / "dysgraphia_rl")]
    from envs.dysgraphia_tutor_env import DysgraphiaTutorEnv  # noqa: E402
    from agents.baselines import DoNothingAgent, RuleBasedAgent  # noqa: E402
    kw = dict(reward_version="v3", max_consecutive_breaks=1, break_fatigue_threshold=0.5, observation_version="v2")
    q = load_q(a.checkpoint); torch.set_num_threads(1)
    pols = {"checkpoint": lambda s: int(np.argmax(q(s[None])[0])), "rule_based": RuleBasedAgent().act, "do_nothing": DoNothingAgent().act}
    out = {}
    for name, act in pols.items():
        gain, ret, brk, term, n = [], [], 0, 0, 0
        for ep in range(a.episodes):
            env = DysgraphiaTutorEnv(seed=100_000 + ep, **kw); s, _ = env.reset(seed=100_000 + ep); R, done, info = 0.0, False, {}
            while not done:
                s, r, te, tr, info = env.step(act(s)); R += r; done = te or tr; n += 1; brk += int(info.get("break_taken", False)); term += int(te)
            gain.append(info["quality_improvement"]); ret.append(R)
        out[name] = dict(episodes=a.episodes, quality_gain_mean=float(np.mean(gain)), quality_gain_se=float(np.std(gain, ddof=1) / np.sqrt(len(gain))),
                         return_mean=float(np.mean(ret)), break_rate=brk / max(n, 1), terminated_share=term / a.episodes)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True); ap.add_argument("--tutor_root", required=True)
    ap.add_argument("--episodes", type=int, default=200); main(ap.parse_args())
