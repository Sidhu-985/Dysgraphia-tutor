"""Training and (locked-protocol) evaluation helpers."""
from __future__ import annotations

import numpy as np

from ..sim.policies import POLICIES
from .agent import DDQN
from .env import ChildSource, RewardCfg, VecTutorEnv
from .seeds import stream


def make_rngs(namespace, run_seed, tag=""):
    return {k: stream(namespace, run_seed, tag + k) for k in ("init", "explore", "buffer", "children", "theta", "env", "probe", "jitter")}


class HistStack:
    """Amendment 4: stack the last H observations (zero-padded at episode start, newest last) -> H*12 inputs."""

    def __init__(self, H: int, n: int, d: int = 12):
        self.H, self.buf = H, np.zeros((n, H, d), np.float32)

    def reset(self, obs):
        self.buf[:] = 0.0; self.buf[:, -1] = obs
        return self.buf.reshape(len(obs), -1).copy()

    def push(self, obs):
        self.buf[:, :-1] = self.buf[:, 1:]; self.buf[:, -1] = obs
        return self.buf.reshape(len(obs), -1).copy()


def hist_policy(agent, H: int):
    """Greedy evaluation policy for a history agent; its stack is reset at t == 0 of each evaluation episode batch."""
    st = {}

    def pol(obs, t, rng):
        if t == 0 or "h" not in st or st["h"].buf.shape[0] != len(obs):
            st["h"] = HistStack(H, len(obs)); x = st["h"].reset(obs)
        else:
            x = st["h"].push(obs)
        return agent.act(x, 0.0)
    return pol


def train_agent(source: ChildSource, run_seed: int, theta_ids, total_steps=100_000, n_env=16, T=40, utd=0.25, warmup=2000, batch=64,
                eps=(1.0, 0.05, 0.6), beta=(0.4, 1.0), reward: RewardCfg | None = None, per=True, double=True, zeta=0.0, lr=1e-3,
                gamma=0.95, log_every=50, verbose=False, hist: int = 1, monitor=None, monitor_every=10_000):
    rngs = make_rngs("train", run_seed)
    env = VecTutorEnv(source, n_env, rngs, T, reward, theta_ids)
    ag = DDQN(rngs, d=12 * hist, lr=lr, gamma=gamma, per=per, double=double, zeta=zeta)
    hs = HistStack(hist, n_env) if hist > 1 else None
    steps, ep, acc, logs = 0, 0, 0.0, []
    next_mon, losses, n_upd = monitor_every, [], 0          # monitor(steps, agent, stats) is read-only: it must not touch training RNG streams
    n_ep = max(1, total_steps // (n_env * T))
    while steps < total_steps:
        obs = env.reset()
        if hs is not None:
            obs = hs.reset(obs)
        frac = steps / total_steps
        e = eps[0] + (eps[1] - eps[0]) * min(1.0, frac / eps[2])
        b = beta[0] + (beta[1] - beta[0]) * frac
        ret = np.zeros(n_env)
        for t in range(T):
            a = ag.act(obs, e)
            obs2, r, term, trunc, info = env.step(a)
            if hs is not None:
                obs2 = hs.push(obs2)
            v = info["valid"]
            ag.buf.add_batch(obs[v], a[v], r[v], obs2[v], term[v].astype(np.float32), info["importance"][v])   # done = terminated only (truncation bootstraps)
            obs = obs2
            ret += r
            steps += int(v.sum())
            if steps > warmup:
                for _ in range(int(round(utd * v.sum()))):
                    l = ag.train_step(batch, b)
                    if l is not None:
                        losses.append(l); n_upd += 1
        ep += 1
        logs.append((steps, float(ret.mean()), float((env.s_fin - env.s0).mean())))
        if monitor is not None and steps >= next_mon:
            monitor(steps, ag, dict(episode=ep, eps=e, beta=b, ret=logs[-1][1], dS_train=logs[-1][2], n_updates=n_upd, buffer=len(ag.buf),
                                    loss=float(np.mean(losses[-500:])) if losses else float("nan")))
            next_mon += monitor_every
        if verbose and ep % log_every == 0:
            print(f"ep {ep} steps {steps} eps {e:.2f} ret {logs[-1][1]:.3f} dS {logs[-1][2]:.3f}")
    return ag, logs


def evaluate(policy, source: ChildSource, theta_ids, eval_id: int, set_name: str, n_episodes=300, T=40, reward=None, chunk=300):
    """Locked protocol: children / theta / simulator noise come from the 'eval' namespace keyed by (eval_id, set_name), so every
    policy is evaluated on exactly the same children, parameter sets and noise (common random numbers)."""
    rngs = make_rngs("eval", eval_id, set_name)
    env = VecTutorEnv(source, n_episodes, rngs, T, reward, theta_ids)
    obs = env.reset()
    pol_rng = stream("eval", eval_id, set_name + "/policy")
    fat_steps = np.zeros(n_episodes); n_break = np.zeros(n_episodes); acts = np.zeros(10)
    alive_steps = np.zeros(n_episodes); R = np.zeros(n_episodes); frus = np.zeros(n_episodes)
    for t in range(T):
        a = policy(obs, t, pol_rng) if callable(policy) else policy.act(obs, 0.0)
        obs, r, term, trunc, info = env.step(a)
        v = info["valid"]
        R += r; fat_steps += v * (info["F"] > 0.8); frus += v * (info["Fr"] > 0.8); n_break += v * info["break_taken"]
        alive_steps += v
        np.add.at(acts, info["executed"][v], 1)
    sT = env.s_fin                                         # D3: frozen at safety stop
    return {"dS": sT - env.s0, "s0": env.s0, "return": R, "terminated": (~env.alive).astype(float),
            "fatigue_exceed_rate": fat_steps / np.maximum(alive_steps, 1), "frustration_exceed_rate": frus / np.maximum(alive_steps, 1),
            "break_rate": n_break / np.maximum(alive_steps, 1), "action_hist": acts / acts.sum(), "q_end": env.sim.q_last.copy()}
