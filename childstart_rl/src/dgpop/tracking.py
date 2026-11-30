"""Training-time metrics tracking (read-only with respect to training: never touches the training RNG streams).

Per run it writes, under <outdir>/<run_id>/ :
  train_log.csv   every monitor tick: steps, wall seconds, episode, epsilon, beta, running TD loss, buffer size, #updates, train return, train dS
  eval_log.csv    every monitor tick x validation set: mean/SE skill gain (dS), break rate, veto rate, termination share, action-use entropy,
                  largest single-action share (a collapsed policy shows share ~ 1), share of breaks taken at low fatigue, and the policy-collapse flags
  best.pt         checkpoint with the best validation score (selection uses VALIDATION children only, never the test children)
  final.pt        last checkpoint (this is what the pre-registered H9 test uses)
  summary.json    run manifest: seed, arm, config hash, package versions, best/final scores, seconds
Greedy evaluation here uses its own argmax (the agent's act() would consume the exploration RNG even at epsilon 0)."""
from __future__ import annotations

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .rl.env import RewardCfg
from .rl.phase5 import evaluate_set


def greedy(agent):
    def pol(obs, t, rng):
        with torch.no_grad():
            return agent.on(torch.as_tensor(obs, dtype=torch.float32)).argmax(1).numpy()
    return pol


def _entropy(p):
    p = np.asarray(p, float); p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(10))             # normalised to [0, 1] over the 10 actions


class Tracker:
    def __init__(self, outdir: Path, run_id: str, arm: str, seed: int, world, val_sets: list, cfg_hash: str, reward: RewardCfg, extra: dict | None = None):
        self.dir = Path(outdir) / run_id; self.dir.mkdir(parents=True, exist_ok=True)
        self.run_id, self.arm, self.seed, self.world, self.val_sets, self.reward = run_id, arm, seed, world, val_sets, reward
        self.t0 = time.time(); self.best = (-np.inf, None); self.last = None; self.cfg_hash = cfg_hash; self.extra = extra or {}
        self._tf = open(self.dir / "train_log.csv", "w", newline=""); self._ef = open(self.dir / "eval_log.csv", "w", newline="")
        self._tw = csv.writer(self._tf); self._ew = csv.writer(self._ef)
        self._tw.writerow(["steps", "seconds", "episode", "eps", "beta", "loss", "buffer", "n_updates", "train_return", "train_dS"])
        self._ew.writerow(["steps", "set", "n", "dS_mean", "dS_se", "break_rate", "veto_rate", "terminated", "action_entropy", "max_action_share",
                           "break_at_low_fatigue_share", "flag_dominance", "flag_cue_spam"])

    def __call__(self, steps, agent, st):
        sec = time.time() - self.t0
        self._tw.writerow([steps, f"{sec:.1f}", st["episode"], f"{st['eps']:.4f}", f"{st['beta']:.4f}", f"{st['loss']:.5f}", st["buffer"],
                           st["n_updates"], f"{st['ret']:.4f}", f"{st['dS_train']:.5f}"]); self._tf.flush()
        scores = []
        for nm in self.val_sets:
            r = evaluate_set(greedy(agent), self.world, nm, reward=self.reward, ext=False)
            d = r["dS"]; a = r["audit"]
            self._ew.writerow([steps, nm, len(d), f"{d.mean():.5f}", f"{d.std(ddof=1) / np.sqrt(len(d)):.5f}", f"{a['break_rate']:.4f}", f"{a['veto_rate']:.4f}",
                               f"{np.asarray(r['terminated'], float).mean():.4f}", f"{_entropy(a['freq']):.4f}", f"{max(a['freq']):.4f}",
                               f"{a['break_lowF_share']:.4f}", int(a["flag_dominance"]), int(a["flag_cue_spam"])])
            scores.append(float(d.mean()))
        self._ef.flush()
        score = float(np.mean(scores)); self.last = dict(steps=steps, score=score)
        if score > self.best[0]:
            self.best = (score, steps); torch.save(agent.on.state_dict(), self.dir / "best.pt")

    def finish(self, agent, final_scores: dict | None = None):
        torch.save(agent.on.state_dict(), self.dir / "final.pt")
        self._tf.close(); self._ef.close()
        man = dict(run_id=self.run_id, arm=self.arm, seed=self.seed, seconds=time.time() - self.t0, config_hash=self.cfg_hash,
                   selection_sets=self.val_sets, best_val_score=self.best[0], best_val_steps=self.best[1], last=self.last, final_scores=final_scores or {},
                   torch=torch.__version__, numpy=np.__version__, python=platform.python_version(), platform=platform.platform(), **self.extra)
        (self.dir / "summary.json").write_text(json.dumps(man, indent=1, default=float))
        return man
