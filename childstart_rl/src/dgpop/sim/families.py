"""Two structurally different learner-dynamics families with ONE vectorised interface.

Family A: continuous latent skill, logistic performance, power-law diminishing returns, Gaussian match kernel,
          continuous fatigue / frustration / engagement.
Family B: discrete mastery levels (knowledge-tracing-like), piecewise-linear performance with slip/guess, triangular match
          kernel, 3-state Markov fatigue, frustration counter, 2-state engagement chain.
Both: the agent sees ONLY `obs` (12-d, noisy proxies of the latents); latents are exposed only in `info` for diagnostics and
for the (simulator-only) reward / evaluation signal `s_ref`.
s_ref = success probability at the FIXED reference difficulty, free writing, no scaffold, no fatigue: lowering the practice
difficulty or adding scaffolds cannot raise it.
"""
from __future__ import annotations

import numpy as np

from . import params as P

DECR, INCR, HINT, ENLARGE, REPLAY, TRACING, FREE, BREAK, REPEAT, CONT = range(10)
N_ACTIONS, OBS_DIM = 10, 12
OBS_NAMES = ["prev_score", "stroke_similarity", "spacing_accuracy", "baseline_alignment", "writing_speed", "pressure_variance",
             "retry_count", "fatigue_proxy", "engagement_proxy", "improvement_trend", "frustration_proxy", "consistency"]


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _clip01(x):
    return np.clip(x, 0.0, 1.0)


class _Base:
    def __init__(self, traits: dict, par: dict, rng: np.random.Generator, T: int = 40, max_consec_breaks: int = 1):
        self.tr, self.p, self.rng, self.T = traits, par, rng, T
        self.N = len(traits["MC"])
        self.max_cb = max_consec_breaks

    def _noise(self, sd):
        return self.rng.normal(0.0, 1.0, self.N) * sd

    def _obs_vec(self):
        N, t = self.N, self.t
        trend = np.zeros(N)
        cons = np.full(N, 0.5)
        if t >= 2:
            trend = np.mean(np.diff(self.hist[:, max(0, t - 5): t + 1], axis=1), axis=1)
        if t >= 1:
            cons = _clip01(1.0 - np.std(self.hist[:, max(0, t - 4): t + 1], axis=1))
        sd = self.p["obs_sd"]
        Fp = _clip01(0.6 * (self._F_lat() + self.bF + self._noise(sd)) + 0.4 * (self.t / self.T))
        Ep = _clip01(self._E_lat() + self.bE + self._noise(sd * 1.5))
        Frp = _clip01(self._Fr_lat() + self._noise(sd * 1.5))
        o = np.zeros((N, OBS_DIM), np.float32)
        o[:, 0] = self.q_last
        o[:, 1] = _clip01(self.q_last + self._noise(0.05))
        o[:, 2] = 0.5                                              # spacing not measurable on single-stroke exercises (placeholder, as in deployed schema v2)
        o[:, 3] = _clip01(self.q_last + self._noise(0.08))
        o[:, 4] = self.speed_last
        o[:, 5] = self.pv_last
        o[:, 6] = np.minimum(self.cf, 5) / 5.0
        o[:, 7], o[:, 8], o[:, 9], o[:, 10], o[:, 11] = Fp, Ep, np.clip(trend, -1, 1), Frp, cons
        if self.t == 0 and "s12_stroke_similarity" in self.tr:          # Child-start study: real/proxy start values (t = 0 only)
            o[:, 1] = self.tr["s12_stroke_similarity"]
            o[:, 11] = self.tr["s12_consistency"]
        return o

    def probe_step(self, active):
        """Standardised probe trial (reference difficulty, free writing, no scaffold, NO learning). Consumes one session slot;
        fatigue/frustration accrue as for any writing trial (Amendment 2, item 5). Returns the observed quality."""
        S = P.STRUCTURAL_A if self.name == "A" else P.STRUCTURAL_B
        d0, s0, tm0 = self.d.copy(), self.s.copy(), self.tr_mode.copy()
        self.d = np.full(self.N, S["d_ref"]); self.s = np.zeros(self.N); self.tr_mode = np.zeros(self.N, bool)
        q = self._trial(learn=False, write=np.asarray(active, bool))
        self.d, self.s, self.tr_mode = d0, s0, tm0
        self._record(q)
        return q

    def _record(self, q):
        self.t += 1
        self.hist[:, self.t] = q
        self.q_last = q


# ================================================================== Family A
class FamilyA(_Base):
    name = "A"

    def reset(self):
        if "het" in self.tr:                                           # Amendment 4 heterogeneity (moderate / strong; hidden label)
            self.p = P.apply_het_A(self.p, self.tr["tend"], self.tr["het"])
        elif "tend" in self.tr:                                        # Amendment 3 exploratory subtype dynamics (hidden label)
            self.p = P.apply_subtype_A(self.p, self.tr["tend"])
        p, tr, N = self.p, self.tr, self.N
        S = P.STRUCTURAL_A
        self.D0, self.Ds = S["D0"], S["Dstep"]
        self.m = p["c0"] + p["b_mc"] * tr["MC"] + p["b_ms"] * tr["MS"] + p["sd_m0"] * self.rng.normal(size=N)
        if "s12_prev_score" in tr:                                     # Child-start study ASSUMPTION: initial reference skill s_ref = (prev_score - 0.1) / 0.85
            pr0 = np.clip((np.asarray(tr["s12_prev_score"], float) - 0.1) / 0.85, 0.02, 0.98)
            self.m = np.log(pr0 / (1.0 - pr0)) + S["D0"] + S["Dstep"] * S["d_ref"]
        self.d = np.full(N, S["d_start"]); self.tr_mode = np.ones(N, bool)
        self.F = np.full(N, 0.05); self.Fr = np.full(N, 0.05); self.E = np.full(N, 0.7)
        if "s12_F0" in tr:                                             # Child-start study (R12E arm): evidence-based latent start, see dgpop/startstates.py
            self.F = np.asarray(tr["s12_F0"], float).copy(); self.Fr = np.asarray(tr["s12_Fr0"], float).copy()
            self.E = np.asarray(tr["s12_E0"], float).copy()
        self.s = np.zeros(N); self.rb = np.zeros(N); self.n = np.zeros(N); self.cf = np.zeros(N); self.cb = np.zeros(N, int)
        self.rep_streak = np.zeros(N)
        self.alpha_i = p["alpha0"] * np.exp(p["g_at"] * tr["AT"] + p["g_vs"] * tr["VS"] + p["g_age"] * (tr["age"] - 10.0))
        self.bF, self.bE = self._noise(p["obs_sd"] * 0.5), self._noise(p["obs_sd"] * 0.5)
        self.hist = np.full((N, self.T + 2), np.nan); self.t = -1
        self.speed_last = np.ones(N); self.pv_last = np.full(N, 0.3); self.q_last = np.zeros(N)
        q = self._trial(learn=False, write=np.ones(N, bool))
        if "s12_prev_score" in tr:                                     # Child-start study: the first observation shows the child's real values
            q = np.asarray(tr["s12_prev_score"], float).copy()
            self.speed_last = np.asarray(tr["s12_writing_speed"], float).copy()
            self.pv_last = np.asarray(tr["s12_pressure_variance"], float).copy()
        self._record(q)
        self.t = 0
        return self._obs_vec()

    # latents (diagnostics only)
    def _F_lat(self): return self.F
    def _E_lat(self): return self.E
    def _Fr_lat(self): return self.Fr

    def s_ref(self):
        return _sig(self.m - (self.D0 + self.Ds * P.STRUCTURAL_A["d_ref"]))

    def terminated(self):
        return self.F > P.STRUCTURAL_A["fatigue_terminate"]

    def _trial(self, learn: bool, write: np.ndarray, is_rep=None):
        p = self.p
        Deff = self.D0 + self.Ds * self.d + p["tau_trace"] * self.tr_mode - self.s
        meff = self.m - p["phi_f"] * self.F - p["phi_fr"] * self.Fr
        pr = _sig(meff - Deff)
        q = np.clip(0.1 + 0.85 * pr + self._noise(p["sd_q"]), 0, 1)
        succ = self.rng.random(self.N) < pr
        self.speed_last = np.where(write, np.clip(1.2 - 0.4 * pr + 0.3 * self.F + self._noise(0.08), 0.3, 2.0), self.speed_last)
        self.pv_last = np.where(write, _clip01(0.5 - 0.3 * pr + 0.2 * self.F + self._noise(0.05)), self.pv_last)
        if learn:
            match = np.exp(-((pr - p["p_star"]) ** 2) / (2 * p["w_match"] ** 2))
            pf = (1.0 + self.n / P.STRUCTURAL_A["n0"]) ** (-p["b_pl"])
            supp = 1.0 - p["lam_g"] * np.clip(self.s, 0, 1)
            kap = np.where(self.tr_mode, p["kappa_trace"], 1.0)
            fat = (1.0 - self.F) ** p["phi_L"] * (0.5 + 0.5 * self.E)
            boost = (1.0 + self.rb * (1.0 + 0.2 * self.tr["VS"])) * (1.0 + p["r_rep"] * (is_rep if is_rep is not None else 0.0))
            dm = self.alpha_i * pf * match * supp * kap * fat * boost + self._noise(0.005)
            self.m = np.where(write, self.m + dm, self.m)
        # natural dynamics of the writing trial
        Fn = _clip01(self.F + p["f0"] * np.exp(p["g_pa"] * self.tr["PA"]) * (1 + 0.5 * (1 - pr)))
        cfn = np.where(succ, 0.0, self.cf + 1.0)
        Frn = _clip01(np.where(succ, self.Fr - 0.03, self.Fr + p["fs"] * (1 + 0.3 * cfn)))
        En = _clip01(np.where(succ, self.E + 0.02, self.E - 0.04) - 0.03 * (pr > 0.95) - 0.03 * np.maximum(0, Fn - 0.6))
        self.F, self.cf, self.Fr, self.E = (np.where(write, a, b) for a, b in ((Fn, self.F), (cfn, self.cf), (Frn, self.Fr), (En, self.E)))
        self.n = self.n + write
        return np.where(write, q, self.q_last)

    def step(self, a: np.ndarray):
        p, N = self.p, self.N
        a = a.copy()
        capped = (a == BREAK) & (self.cb >= self.max_cb)
        a[capped] = CONT
        Fb = self.F.copy()
        self.d = np.where(a == DECR, np.maximum(0, self.d - 1), self.d)
        self.d = np.where(a == INCR, np.minimum(P.STRUCTURAL_A["levels"] - 1, self.d + 1), self.d)
        self.s = self.s + np.where(a == HINT, p["h_hint"], 0.0) + np.where(a == ENLARGE, p["h_enl"], 0.0)
        self.rb = self.rb + np.where(a == REPLAY, p["b_replay"], 0.0)
        self.tr_mode = np.where(a == TRACING, True, np.where(a == FREE, False, self.tr_mode))
        relief = np.select([a == HINT, a == ENLARGE, a == REPLAY, a == TRACING], [0.10, 0.05, 0.07, 0.05], 0.0)
        self.Fr = _clip01(self.Fr - relief)
        self.E = _clip01(self.E + np.select([a == HINT, a == REPLAY, a == FREE], [0.03, 0.02, p["e_free"]], 0.0))
        brk = a == BREAK
        self.F = np.where(brk, self.F * (1 - p["rho"]), self.F)
        self.Fr = np.where(brk, _clip01(self.Fr - p["rho"] * 0.6), self.Fr)
        self.E = np.where(brk, _clip01(self.E + 0.05), self.E)
        self.m = np.where(brk, self.m + p["consol"], self.m)
        self.cb = np.where(brk, self.cb + 1, 0)
        is_rep = (a == REPEAT).astype(float)
        self.rep_streak = np.where(a == REPEAT, self.rep_streak + 1, 0)
        self.E = _clip01(self.E - 0.03 * (self.rep_streak >= 3))
        q = self._trial(learn=True, write=~brk, is_rep=is_rep)
        self.s *= 0.5; self.rb *= 0.5                               # scaffold fading: support lasts about one extra step
        self._record(q)
        term = self.F > P.STRUCTURAL_A["fatigue_terminate"]
        info = {"s_ref": self.s_ref(), "q": q, "F": self.F.copy(), "Fr": self.Fr.copy(), "E": self.E.copy(), "d": self.d.copy(),
                "break_taken": brk, "fatigue_before": Fb, "executed": a, "capped": capped}
        return self._obs_vec(), info, term


# ================================================================== Family B
class FamilyB(_Base):
    name = "B"

    def reset(self):
        p, tr, N = self.p, self.tr, self.N
        S = P.STRUCTURAL_B
        self.req = np.array(S["req"])
        self.lvl = np.clip(np.round(p["K_mu"] + p["b_mc"] * tr["MC"] + p["sd_l0"] * self.rng.normal(size=N)), 0, S["levels"] - 1)
        self.d = np.full(N, S["d_start"]); self.tr_mode = np.ones(N, bool)
        self.fs = np.zeros(N, int); self.c = np.zeros(N); self.eng = np.ones(N, bool)
        self.s = np.zeros(N); self.rb = np.zeros(N); self.cf = np.zeros(N); self.cb = np.zeros(N, int); self.exh_run = np.zeros(N, int)
        self.rep_streak = np.zeros(N)
        self.bF, self.bE = self._noise(p["obs_sd"] * 0.5), self._noise(p["obs_sd"] * 0.5)
        self.n = np.zeros(N)
        self.hist = np.full((N, self.T + 2), np.nan); self.t = -1
        self.speed_last = np.ones(N); self.pv_last = np.full(N, 0.3); self.q_last = np.zeros(N)
        q = self._trial(learn=False, write=np.ones(N, bool))
        self._record(q); self.t = 0
        return self._obs_vec()

    def _F_lat(self): return self.fs / 2.0
    def _E_lat(self): return np.where(self.eng, 0.8, 0.2)
    def _Fr_lat(self): return self.c / 5.0

    def _psucc(self, lvl, req_eff):
        p = self.p
        base = p["guess"] + (1 - p["guess"] - p["slip"]) * np.clip((lvl + 1.5 - req_eff) / 4.0, 0, 1)      # window 4 levels wide (STRUCTURAL)
        return base

    def s_ref(self):
        return self._psucc(self.lvl, self.req[P.STRUCTURAL_B["d_ref"]])

    def terminated(self):
        return self.exh_run >= 2

    def _trial(self, learn, write, is_rep=None):
        p = self.p
        req_eff = self.req[self.d] - p["trace_lv"] * self.tr_mode - self.s
        pr = self._psucc(self.lvl, req_eff) - 0.10 * (self.fs == 1) - 0.25 * (self.fs == 2) - 0.03 * self.c - 0.10 * (~self.eng)
        pr = np.clip(pr, 0.02, 0.98)
        succ = self.rng.random(self.N) < pr
        q = np.clip(0.1 + 0.85 * (0.5 * succ + 0.5 * pr) + self._noise(p["sd_q"]), 0, 1)
        self.speed_last = np.where(write, np.clip(1.2 - 0.4 * pr + 0.15 * self.fs + self._noise(0.08), 0.3, 2.0), self.speed_last)
        self.pv_last = np.where(write, _clip01(0.5 - 0.3 * pr + 0.1 * self.fs + self._noise(0.05)), self.pv_last)
        if learn:
            tri = np.maximum(0.0, 1.0 - np.abs(pr - p["p_star"]) / p["w_match"])
            odds = np.exp(p["g_at"] * self.tr["AT"] + p["g_vs"] * self.tr["VS"])
            kap = np.where(self.tr_mode, p["kappa_trace"], 1.0)
            supp = 1.0 - p["lam_g"] * np.clip(self.s / np.maximum(p["hint_lv"], 1e-6), 0, 1)
            boost = (1.0 + self.rb) * (1.0 + p["r_rep"] * (is_rep if is_rep is not None else 0.0))
            lam = np.clip(p["lam0"] * tri * odds * p["nu_tired"] ** self.fs * supp * kap * boost * (0.5 + 0.5 * self.eng), 0, 1)
            up = write & (self.rng.random(self.N) < lam) & (self.lvl < P.STRUCTURAL_B["levels"] - 1)
            down = write & (self.rng.random(self.N) < p["forget"]) & (self.lvl > 0)
            self.lvl = self.lvl + up - down
        # fatigue chain
        u = self.rng.random(self.N)
        tire = (self.fs == 0) & (u < p["p_tire"] * np.exp(0.3 * self.tr["PA"]))
        exh = (self.fs == 1) & (u < p["p_exh"])
        fsn = self.fs + tire + exh
        self.fs = np.where(write, fsn, self.fs)
        self.exh_run = np.where(write, np.where(self.fs == 2, self.exh_run + 1, 0), self.exh_run)
        cfn = np.where(succ, 0.0, self.cf + 1.0)
        self.cf = np.where(write, cfn, self.cf)
        self.c = np.where(write, np.clip(np.where(succ, self.c - 1, self.c + 1), 0, 5), self.c)
        u2 = self.rng.random(self.N)
        dis = self.eng & ~succ & (u2 < p["p_disengage"] * (1 + 0.5 * (self.fs > 0))) | (self.eng & (pr > 0.95) & (u2 < 0.05))
        ree = (~self.eng) & succ & (u2 < p["p_reengage"])
        self.eng = np.where(write, np.where(dis, False, np.where(ree, True, self.eng)), self.eng)
        self.n = self.n + write
        return np.where(write, q, self.q_last)

    def step(self, a):
        p, N = self.p, self.N
        a = a.copy()
        capped = (a == BREAK) & (self.cb >= self.max_cb)
        a[capped] = CONT
        Fb = self.fs / 2.0
        self.d = np.where(a == DECR, np.maximum(0, self.d - 1), self.d)
        self.d = np.where(a == INCR, np.minimum(len(self.req) - 1, self.d + 1), self.d)
        self.s = self.s + np.where(a == HINT, p["hint_lv"], 0.0) + np.where(a == ENLARGE, p["enl_lv"], 0.0)
        self.rb = self.rb + np.where(a == REPLAY, p["b_replay"], 0.0)
        self.tr_mode = np.where(a == TRACING, True, np.where(a == FREE, False, self.tr_mode))
        self.c = np.clip(self.c - np.select([a == HINT, a == ENLARGE, a == REPLAY, a == TRACING], [2, 1, 1, 1], 0), 0, 5)
        brk = a == BREAK
        u = self.rng.random(N)
        step1 = brk & (self.fs > 0) & (u < p["brk_reset"])
        step2 = brk & (self.fs == 2) & (self.rng.random(N) < p["brk_reset"])
        self.fs = self.fs - step1 - step2
        self.c = np.where(brk, np.maximum(0, self.c - 2), self.c)
        self.eng = np.where(brk | (a == FREE), self.eng | (self.rng.random(N) < 0.3), self.eng)
        self.exh_run = np.where(brk, 0, self.exh_run)
        self.cb = np.where(brk, self.cb + 1, 0)
        is_rep = (a == REPEAT).astype(float)
        q = self._trial(learn=True, write=~brk, is_rep=is_rep)
        self.s *= 0.5; self.rb *= 0.5
        self._record(q)
        term = self.exh_run >= 2
        info = {"s_ref": self.s_ref(), "q": q, "F": self.fs / 2.0, "Fr": self.c / 5.0, "E": np.where(self.eng, 0.8, 0.2), "d": self.d.copy(),
                "break_taken": brk, "fatigue_before": Fb, "executed": a, "capped": capped}
        return self._obs_vec(), info, term


FAMILIES = {"A": FamilyA, "B": FamilyB}
