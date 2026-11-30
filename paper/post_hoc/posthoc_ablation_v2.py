"""POST HOC (review response): contribution of the pedagogical and safety layers.
Runs each policy in the tutor's own simulator (DysgraphiaTutorEnv, same settings and episode seeds
100000+ep as tutor_integration/eval_in_main_env.py) either RAW or through the backend's real
apply_pedagogical_layer -> apply_safety_layer code, with a SessionContext updated after every
attempt the way api/routes.py does. Exercise identity is approximated by the difficulty level.
  python posthoc_ablation.py <tutor_source_root> <exports_dir> <out.json> [episodes]"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn

root = Path(sys.argv[1]); exports = Path(sys.argv[2]); out = Path(sys.argv[3])
EPIS = int(sys.argv[4]) if len(sys.argv) > 4 else 200
sys.path[:0] = [str(root / "backend"), str(root / "dysgraphia_rl")]
from envs.dysgraphia_tutor_env import DysgraphiaTutorEnv
from agents.baselines import DoNothingAgent, RuleBasedAgent
from app.rl_integration.pedagogical_layer import apply_pedagogical_layer
from app.safety.safety_layer import apply_safety_layer
from app.state.session_context import SessionContext
from app.mastery.mastery_tracker import record_attempt

NAMES = ["prev_score", "stroke_similarity", "spacing_accuracy", "baseline_alignment", "writing_speed", "pressure_variance", "retry_count",
         "fatigue_proxy", "engagement", "improvement_trend", "frustration", "consistency"]
KW = dict(reward_version="v3", max_consecutive_breaks=1, break_fatigue_threshold=0.5, observation_version="v2")
torch.set_num_threads(1)


def load_q(path):
    net = nn.Sequential(nn.Linear(12, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
    ck = torch.load(path, map_location="cpu", weights_only=True); ck = ck.get("online_net", ck)
    net.load_state_dict({k.replace("net.", ""): v for k, v in ck.items()}); net.eval()
    return lambda s: int(net(torch.as_tensor(np.asarray(s, np.float32)[None])).argmax(1)[0])


def run(act, layers, label):
    gain, ret, overr_p, overr_s, n, brk = [], [], 0, 0, 0, 0
    acts = np.zeros(10); rules = {}
    rng = np.random.default_rng(7)
    for ep in range(EPIS):
        env = DysgraphiaTutorEnv(seed=100_000 + ep, **KW); s, _ = env.reset(seed=100_000 + ep)
        sess = SessionContext(session_id=f"abl{ep}", child_id="sim")
        sess.current_exercise_id = f"L{env.difficulty}"; sess.difficulty_level = int(env.difficulty)
        R, done, info = 0.0, False, {}
        while not done:
            raw = act(s, rng)
            a = raw
            if layers:
                fd = {k: float(v) for k, v in zip(NAMES, s)}
                if layers == "full":
                    pd_ = apply_pedagogical_layer(raw, sess, fd); a = pd_.shaped_action_id; overr_p += int(a != raw); rules[pd_.rule] = rules.get(pd_.rule, 0) + int(a != raw)
                sd = apply_safety_layer(a, sess, fd); overr_s += int(sd.safe_action_id != a); a = sd.safe_action_id
                sess.action_log.append(a)
            s, r, te, tr, info = env.step(a); R += r; done = te or tr; n += 1
            acts[a] += 1; brk += int(info.get("break_taken", False))
            # session bookkeeping after the observed attempt (mirrors api/routes.py)
            q = float(info["quality"]); ok = q >= 0.55
            sess.score_history.append(q); sess.attempt_count += 1
            sess.consecutive_fails = 0 if ok else sess.consecutive_fails + 1
            sess.retries_on_current_exercise = 0 if ok else sess.retries_on_current_exercise + 1
            record_attempt(sess, sess.current_exercise_id, q)
            sess.difficulty_level = int(env.difficulty)
            new_eid = f"L{env.difficulty}"
            if new_eid != sess.current_exercise_id:
                sess.current_exercise_id = new_eid; sess.retries_on_current_exercise = 0
        gain.append(info["quality_improvement"]); ret.append(R)
    f = acts / acts.sum()
    return dict(policy=label, layers=layers or "raw", quality_gain=float(np.mean(gain)), qg_se=float(np.std(gain, ddof=1) / np.sqrt(EPIS)),
                ret=float(np.mean(ret)), ret_se=float(np.std(ret, ddof=1) / np.sqrt(EPIS)), break_rate=brk / n,
                ped_override_rate=overr_p / n, safety_override_rate=overr_s / n, top_share=float(f.max()), distinct_actions=int((f > 0.01).sum()), ped_rules={str(k): v / n for k, v in rules.items()})


rule = RuleBasedAgent(); nothing = DoNothingAgent()
pols = {"rule_based": lambda s, g: int(rule.act(s)), "random": lambda s, g: int(g.integers(10)), "do_nothing": lambda s, g: int(nothing.act(s))}
runs = ["R12_4", "R12_7", "A_8", "R12E_0", "A_6", "R12_3", "R12E_5", "A_7", "R12_9", "A_4", "R12_1", "A_2", "A_3", "A_9", "R12_8", "A_1", "A_0"]
for r in runs:
    q = load_q(exports / f"childstart_{r}_best.pt"); pols[r] = (lambda q: lambda s, g: q(s))(q)
res = []
for name, act in pols.items():
    for layers in (None, "safety", "full"):
        row = run(act, layers, name); res.append(row)
        print(json.dumps(row), flush=True)
out.write_text(json.dumps(res, indent=1))
