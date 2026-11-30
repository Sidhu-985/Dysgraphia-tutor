"""Where does the de-escalation rule fire in the tutor simulator? Counts overrides by difficulty level."""
import sys, runpy
sys.argv = ["x", sys.argv[1], sys.argv[2], sys.argv[3], "60"]
src = open(sys.argv[0].replace("x", "") or "", "r") if False else None
ns = {}
code = open(r"C:\Users\sidha\AppData\Local\Temp\claude\9bae7dd5ccde72d1\519b6299-6048-444e-a012-b9679b36eb80\scratchpad\posthoc_ablation.py").read()
code = code.split("rule = RuleBasedAgent()")[0]
exec(code, ns)
import numpy as np
env_cls = ns["DysgraphiaTutorEnv"]; KW = ns["KW"]; NAMES = ns["NAMES"]
q = ns["load_q"](ns["exports"] / "childstart_R12_4_best.pt")
by_level = {}; steps_level = {}
for ep in range(60):
    env = env_cls(seed=100_000 + ep, **KW); s, _ = env.reset(seed=100_000 + ep)
    sess = ns["SessionContext"](session_id=f"d{ep}", child_id="sim"); sess.current_exercise_id = f"L{env.difficulty}"
    done = False
    while not done:
        raw = q(s); fd = {k: float(v) for k, v in zip(NAMES, s)}
        pd_ = ns["apply_pedagogical_layer"](raw, sess, fd)
        lvl = env.difficulty; steps_level[lvl] = steps_level.get(lvl, 0) + 1
        if pd_.rule == "deescalation" and pd_.shaped_action_id != raw:
            by_level[lvl] = by_level.get(lvl, 0) + 1
        a = ns["apply_safety_layer"](pd_.shaped_action_id, sess, fd).safe_action_id; sess.action_log.append(a)
        s, r, te, tr, info = env.step(a); done = te or tr
        qv = float(info["quality"]); ok = qv >= 0.55
        sess.score_history.append(qv); sess.attempt_count += 1
        sess.retries_on_current_exercise = 0 if ok else sess.retries_on_current_exercise + 1
        ns["record_attempt"](sess, sess.current_exercise_id, qv)
        e = f"L{env.difficulty}"
        if e != sess.current_exercise_id:
            sess.current_exercise_id = e; sess.retries_on_current_exercise = 0
print("steps by level", dict(sorted(steps_level.items())))
print("de-escalation overrides by level", dict(sorted(by_level.items())))
