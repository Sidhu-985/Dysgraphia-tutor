"""Phase 5 world builder (pools, test sets T1-T4, learning-check sets, parameter-uncertainty grids), fixed-array evaluator with
behavioural audit, and baseline policies. Protocol: docs/PREREG_phase5_evaluation.md (+ Amendment 1)."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..profiles import build_profile_table
from ..sim.families import BREAK, CONT, ENLARGE, HINT, INCR, REPLAY
from ..sim.policies import POLICIES, random_policy, rule
from ..sim.traits import compute_traits, fit_trait_reference
from .env import ChildSource, RewardCfg, VecTutorEnv, split_theta
from .seeds import stream
from .train import make_rngs

EVAL_ID = 777
TRAITS = ("MC", "MS", "PA", "VS", "PH", "AT")
FIVE = {"fast_improver": dict(MC=.8, MS=.5, PA=-.5, VS=.3, AT=.5), "slow_improver": dict(MC=-.8, MS=-.3, PA=.3, VS=-.3, AT=-.5),
        "fatigue_prone": dict(PA=2.0, AT=-.3), "spacing_struggler": dict(MC=-.4, VS=-1.2), "unstable_stroke": dict(MC=-1.8, MS=.3, PA=.3)}
EFFECT_PARAMS_A = ["h_hint", "h_enl", "lam_g", "b_replay", "tau_trace", "kappa_trace", "r_rep"]


def five_pool():
    n = len(FIVE)
    pool = {t: np.array([v.get(t, 0.0) for v in FIVE.values()], float) for t in TRAITS}
    pool.update(age=np.full(n, 10.0), group=np.ones(n, int), grade=np.full(n, 4))
    return pool


def static_curriculum(obs, t, rng):
    return np.full(len(obs), INCR if t in (10, 20) else CONT)


def do_nothing(obs, t, rng):
    return np.full(len(obs), CONT)


BASELINES = {"do_nothing": do_nothing, "static_curriculum": static_curriculum, "random": random_policy, "rule": rule}


class World:
    def __init__(self, base: Path, cfg: dict):
        self.base, self.cfg = Path(base), cfg
        c2 = yaml.safe_load((self.base / "configs/phase2.yaml").read_text())
        self.tab, self.names = build_profile_table(self.base / "outputs/phase1", c2)
        fit_td = self.tab[(self.tab.split == "fit") & (self.tab.group == 0) & self.tab.complete]
        self.ref = fit_trait_reference(fit_td)
        pg = pickle.load(open(self.base / "outputs/phase2/generators.pkl", "rb"))
        self.pops, self.default = pg["pops"], pg["default"]
        self.theta = {f: pd.read_csv(self.base / f"outputs/phase3/accepted_params_{f}.csv").drop(columns="accepted", errors="ignore") for f in "AB"}
        sp = cfg["dynamics_train"]
        self.th_train, self.th_test = split_theta(len(self.theta["A"]), sp["theta_split_seed"], sp["frac_train_theta"])
        self._pools = {}
        self.sets = self._build_sets()

    # ---- pools ----
    def gen_pool(self, gen=None):
        gen = gen or self.default
        if gen not in self._pools:
            pop = self.pops[gen]
            rng = np.random.default_rng(self.cfg["pool"]["seed"])
            df = pop.sample(self.cfg["pool"]["size"], rng)
            p = compute_traits(df, self.ref)
            p["grade"] = df["grade"].to_numpy(int)
            self._pools[gen] = p
        return self._pools[gen]

    def _draw(self, name, n, rng_name=None):
        df = self.pops[self.default].sample(n, stream("eval", EVAL_ID, rng_name or name + "/gen"))
        p = compute_traits(df, self.ref)
        p["grade"] = df["grade"].to_numpy(int)
        return p

    # ---- test sets ----
    def _build_sets(self):
        S = {}
        thA, thB = self.theta["A"], self.theta["B"]

        def add(name, pool, fam, ci, ti):
            th = self.theta[fam]
            S[name] = dict(name=name, source=ChildSource(pool, th, fam, name), ci=np.asarray(ci), ti=np.asarray(ti), family=fam)

        r = lambda nm: stream("eval", EVAL_ID, nm)                       # noqa: E731
        # T1
        five = five_pool()
        add("T1_original5", five, "A", np.repeat(np.arange(5), 80), r("T1/theta").choice(self.th_test, 400))
        # T2: held-out real complete-case children (traits from measured profiles, NOT the generator)
        h = self.tab[self.tab.split.isin(["val", "test"]) & self.tab.complete].copy()
        n_age_missing = int(h.age.isna().sum())
        h["age"] = h.groupby(["group", "grade"])["age"].transform(lambda x: x.fillna(x.median())).fillna(10.0)
        p2 = compute_traits(h, self.ref)
        p2["grade"] = h["grade"].to_numpy(int)
        self.meta = {"T2_n_children": int(len(h)), "T2_age_imputed": n_age_missing}
        add("T2_twins", p2, "A", np.repeat(np.arange(len(h)), 5), r("T2/theta").choice(self.th_test, 5 * len(h)))
        # T3
        p3 = self._draw("T3", 400)
        add("T3_alt_dynamics", p3, "B", np.arange(400), r("T3/theta").integers(0, len(thB), 400))
        # T4
        big = self._draw("T4", 20000, "T4/gen")
        risk = np.mean([-big["MC"], big["PA"], -big["AT"], -big["VS"]], axis=0)
        lo, hi = np.quantile(risk, [0.05, 0.95])
        sel = np.where((risk <= lo) | (risk >= hi))[0]
        p4 = {k: v[sel] for k, v in big.items()}
        self.meta.update(T4_pool=int(len(sel)), T4_lo=float(lo), T4_hi=float(hi))
        add("T4_extreme", p4, "A", r("T4/children").choice(len(sel), 400, replace=False), r("T4/theta").choice(self.th_test, 400))
        # learning-check sets (training distribution of each arm; train-half theta)
        add("TRAIN_A", five, "A", np.repeat(np.arange(5), 80), r("TA/theta").choice(self.th_train, 400))
        pb = self._draw("TB", 400, "TB/gen")
        add("TRAIN_B", pb, "A", np.arange(400), r("TB/theta").choice(self.th_train, 400))
        # parameter-uncertainty grids: k=20 children per accepted theta
        k = 20
        for cname, pool in (("T1", five), ("T2", p2), ("T4", p4)):
            for tname, ids in (("Atest", self.th_test), ("Aall", np.arange(len(thA)))):
                ti = np.repeat(ids, k)
                ci = r(f"PU/{cname}/{tname}").integers(0, len(pool["MC"]), len(ti))
                add(f"PU_{cname}_{tname}", pool, "A", ci, ti)
        ti = np.repeat(np.arange(len(thB)), k)
        add("PU_T3_Ball", p3, "B", r("PU/T3/B").integers(0, 400, len(ti)), ti)
        # sensitivities on T2 and T4
        for base in ("T2_twins", "T4_extreme"):
            b = S[base]
            sc = lambda f: ChildSource(b["source"].pool, self._scaled(thA, f), "A", base)     # noqa: E731
            for lab, thv in (("effx0.5", self._scaled(thA, 0.5)), ("effx1.5", self._scaled(thA, 1.5)), ("obs2", self._scaled(thA, None, obs=2.0))):
                S[f"{base}@{lab}"] = dict(name=f"{base}@{lab}", source=ChildSource(b["source"].pool, thv, "A", base), ci=b["ci"], ti=b["ti"], family="A")
            S[f"{base}@insample"] = dict(name=f"{base}@insample", source=b["source"], ci=b["ci"], ti=r(base + "/ins").choice(self.th_train, len(b["ci"])), family="A")
        return S

    @staticmethod
    def _scaled(th, f, obs=None):
        t = th.copy()
        if f is not None:
            for c in EFFECT_PARAMS_A:
                t[c] = t[c] * f
        if obs is not None:
            t["obs_sd"] = t["obs_sd"] * obs
        return t

    def train_source(self, arm: str, n_children: int | None = None, gen=None, run_seed=0):
        if arm == "A":
            return ChildSource(five_pool(), self.theta["A"], "A", "A5")
        src = ChildSource(self.gen_pool(gen), self.theta["A"], "A", "B_pool")
        if n_children and n_children < src.n_pool:
            src = src.subset(n_children, stream("train", run_seed, f"subset{n_children}"), f"B[{n_children}]")
        return src

    def risk_coverage(self, name, train_pool):
        """Nearest-neighbour distance (6-d trait space) of each test child to the training pool."""
        S = self.sets[name]["source"].pool
        X = np.column_stack([S[t] for t in TRAITS]); Y = np.column_stack([train_pool[t] for t in TRAITS])
        d = np.sqrt(((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)).min(1)
        return d[self.sets[name]["ci"]]


def _agent_policy(agent):
    return lambda obs, t, rng: agent.act(obs, 0.0)


FAT_EDGES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]


def evaluate_set(policy, world: World, name: str, T=40, reward: RewardCfg | None = None, policy_seed: int | None = None, ext: bool = False):
    """Common-random-number evaluation on explicit (child, theta) arrays. Returns per-episode dS (s_ref frozen at safety stop) + audit.
    reward=RewardCfg(version="kalman") evaluates under the probe-cost protocol (probe slots occupy session time).
    ext=True adds fatigue-binned break statistics (Amendment 2, item 4)."""
    S = world.sets[name]
    n = len(S["ci"])
    rngs = make_rngs("eval", EVAL_ID, name)
    env = VecTutorEnv(S["source"], n, rngs, T, reward or RewardCfg(), fixed=(S["ci"], S["ti"]))
    obs = env.reset()
    prng = stream("eval", EVAL_ID, name + "/policy" + ("" if policy_seed is None else f"#{policy_seed}"))
    acts = np.zeros(10); steps = 0; breaks = 0; brk_lowF = 0; brk_F = 0.0; capped = 0; req_break = 0
    dsum = np.zeros(4); dcnt = np.zeros(4)
    nb = len(FAT_EDGES) - 1
    bin_steps = np.zeros(nb); bin_req = np.zeros(nb); bin_brk = np.zeros(nb); bin_veto = np.zeros(nb)
    fr_brk = 0.0; e_brk = 0.0; fr_all = 0.0; e_all = 0.0
    prev_fr, prev_e = env.sim._Fr_lat().copy(), env.sim._E_lat().copy()
    for t in range(T):
        a = np.asarray(policy(obs, t, prng)).astype(int)
        obs, r, term, trunc, info = env.step(a)
        v = info["valid"]
        if not v.any():
            continue
        steps += int(v.sum())
        np.add.at(acts, info["executed"][v], 1)
        bt = v & info["break_taken"]
        fb = info["fatigue_before"]
        breaks += int(bt.sum()); brk_F += float(fb[bt].sum()); brk_lowF += int((fb[bt] < 0.4).sum())
        capped += int((v & info["capped"]).sum()); req_break += int((v & (a == BREAK)).sum())
        if ext:
            b = np.clip(np.searchsorted(FAT_EDGES, fb, side="right") - 1, 0, nb - 1)
            np.add.at(bin_steps, b[v], 1); np.add.at(bin_req, b[v & (a == BREAK)], 1)
            np.add.at(bin_brk, b[bt], 1); np.add.at(bin_veto, b[v & info["capped"]], 1)
            fr_brk += float(prev_fr[bt].sum()); e_brk += float(prev_e[bt].sum()); fr_all += float(prev_fr[v].sum()); e_all += float(prev_e[v].sum())
        prev_fr, prev_e = info["Fr"].copy(), info["E"].copy()
        if (t + 1) % 10 == 0:
            q = (t + 1) // 10 - 1
            dsum[q] += float(info["d"][v].sum()); dcnt[q] += int(v.sum())
    freq = acts / max(acts.sum(), 1)
    audit = dict(freq=freq.tolist(), steps=steps, break_rate=breaks / max(steps, 1), break_F_mean=brk_F / max(breaks, 1),
                 break_lowF_share=brk_lowF / max(breaks, 1), veto_rate=capped / max(steps, 1), veto_per_request=capped / max(req_break, 1),
                 hint_rate=float(freq[HINT]), cue_share=float(freq[[HINT, ENLARGE, REPLAY]].sum()), d_traj=(dsum / np.maximum(dcnt, 1)).tolist(),
                 top_share=float(freq.max()), top_action=int(freq.argmax()))
    audit["flag_dominance"] = bool(audit["top_share"] > 0.60)
    audit["flag_cue_spam"] = bool(audit["cue_share"] > 0.50)
    audit["flag_break_not_fatigue"] = bool(audit["break_rate"] > 0.05 and audit["break_lowF_share"] > 0.5)
    if ext:
        audit.update(bin_edges=FAT_EDGES, bin_steps=bin_steps.tolist(), bin_requested_breaks=bin_req.tolist(), bin_executed_breaks=bin_brk.tolist(),
                     bin_vetoes=bin_veto.tolist(), frustration_before_break=fr_brk / max(breaks, 1), frustration_before_all=fr_all / max(steps, 1),
                     engagement_before_break=e_brk / max(breaks, 1), engagement_before_all=e_all / max(steps, 1))
    return dict(dS=(env.s_fin - env.s0).astype(np.float32), s0=env.s0.astype(np.float32), terminated=(~env.alive), audit=audit)
