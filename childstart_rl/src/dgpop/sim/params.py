"""Parameter table for the learner-dynamics simulators.

DEVIATION D1 (2026-11-07, after a PRIOR-PREDICTIVE check, before conditioning): alpha0 / lam0 upper bounds widened from 0.15 / 0.2 to 0.60
(with the pre-registered bounds the 95th percentile of G_static was ~0.3, so the 0.55 anchor was unreachable).
EVERY intervention effect is an UNCERTAIN parameter with a prior range (uniform). None is estimated from
intervention data (DiaGraMo is single-session: no within-child change). Tags:
  ASSUMPTION   chosen by the author, plausible range, not data-derived
  TARGET       additionally constrained by ABC calibration to published effect sizes (see calibrate.py)
  STRUCTURAL   fixed constant of the model's form (listed so that nothing is hidden)
Motor-training-like scaffolds (tracing, enlarge, replay) get priors centred near zero direct learning effect.
"""
from __future__ import annotations

import numpy as np

# (name, low, high, tag, meaning)
FAMILY_A = [
    ("c0",          -0.2, 0.6,  "ASSUMPTION", "intercept of initial skill m0 (logit units; sets baseline success at starting difficulty)"),
    ("b_mc",         0.3, 0.8,  "ASSUMPTION", "effect of motor-control trait MC on initial skill"),
    ("b_ms",         0.0, 0.3,  "ASSUMPTION", "effect of movement-speed trait MS on initial skill"),
    ("sd_m0",        0.2, 0.5,  "ASSUMPTION", "child-specific unexplained spread of initial skill"),
    ("alpha0",       0.02, 0.60, "TARGET",    "base learning rate per well-matched trial (logit units)"),
    ("b_pl",         0.2, 0.7,  "ASSUMPTION", "power-law exponent of diminishing returns, pf=(1+n/10)^-b"),
    ("p_star",       0.6, 0.85, "ASSUMPTION", "success probability at which gain per trial is largest (challenge-matched practice)"),
    ("w_match",      0.12, 0.35, "ASSUMPTION", "width of the difficulty-match kernel"),
    ("g_at",         0.0, 0.15, "ASSUMPTION", "learning-rate sensitivity to attention/reasoning trait AT"),
    ("g_vs",         0.0, 0.15, "ASSUMPTION", "learning-rate sensitivity to visual-spatial trait VS"),
    ("g_age",        0.0, 0.05, "ASSUMPTION", "learning-rate change per year of age (not identifiable from data; weak cross-sectional age trends)"),
    ("phi_f",        0.3, 1.0,  "ASSUMPTION", "performance loss per unit fatigue (logit units)"),
    ("phi_fr",       0.1, 0.6,  "ASSUMPTION", "performance loss per unit frustration (logit units)"),
    ("phi_L",        0.5, 2.0,  "ASSUMPTION", "learning factor (1-F)^phi_L"),
    ("f0",           0.01, 0.04, "ASSUMPTION", "fatigue gain per writing trial"),
    ("g_pa",         0.0, 0.4,  "ASSUMPTION", "fatigue-rate sensitivity to pause-burden trait PA (log scale)"),
    ("rho",          0.25, 0.6, "ASSUMPTION", "fraction of fatigue removed by a break"),
    ("fs",           0.04, 0.12, "ASSUMPTION", "frustration gain on a failed trial"),
    ("sd_q",         0.04, 0.12, "ASSUMPTION", "measurement noise of the observed quality score"),
    ("obs_sd",       0.05, 0.20, "ASSUMPTION", "noise sd of the fatigue/engagement/frustration PROXIES the agent sees"),
    ("h_hint",       0.2, 0.6,  "ASSUMPTION", "scaffold (difficulty reduction, logit) added by SHOW_HINT; fades by factor 0.5 per step"),
    ("h_enl",        0.05, 0.3, "ASSUMPTION", "scaffold added by ENLARGE_TEMPLATE"),
    ("lam_g",        0.0, 0.6,  "ASSUMPTION", "guidance dependence: learning on a trial reduced by (1 - lam_g*min(scaffold,1))"),
    ("b_replay",     0.0, 0.15, "ASSUMPTION", "direct learning boost after REPLAY_STROKE_ANIMATION (scaled by 1+0.2*VS), fades 0.5/step"),
    ("tau_trace",    0.3, 0.9,  "ASSUMPTION", "difficulty reduction in tracing mode (logit)"),
    ("kappa_trace",  0.3, 0.8,  "ASSUMPTION", "learning transfer of tracing practice relative to free writing"),
    ("e_free",       0.0, 0.1,  "ASSUMPTION", "engagement gain when switching to free writing"),
    ("r_rep",        0.0, 0.15, "ASSUMPTION", "extra learning multiplier for REPEAT_SAME_LETTER (boredom cost via engagement)"),
    ("consol",       0.0, 0.02, "ASSUMPTION", "direct skill gain from a break (consolidation); prior centred near zero"),
]
STRUCTURAL_A = {"D0": -0.8, "Dstep": 0.5, "n0": 10.0, "d_ref": 2, "d_start": 2, "levels": 5, "T": 40, "fatigue_terminate": 0.95}

FAMILY_B = [
    ("K_mu",         2.0, 4.0,  "ASSUMPTION", "mean initial mastery level (0..7)"),
    ("b_mc",         0.3, 0.9,  "ASSUMPTION", "levels gained per SD of motor-control trait MC at start"),
    ("sd_l0",        0.6, 1.4,  "ASSUMPTION", "child spread of initial level"),
    ("lam0",         0.02, 0.60, "TARGET",    "base level-up probability per well-matched trial"),
    ("p_star",       0.6, 0.85, "ASSUMPTION", "success probability with maximal level-up probability"),
    ("w_match",      0.15, 0.4, "ASSUMPTION", "half-width of the triangular match kernel"),
    ("slip",         0.03, 0.15, "ASSUMPTION", "slip probability"),
    ("guess",        0.1, 0.3,  "ASSUMPTION", "guess probability"),
    ("forget",       0.0, 0.02, "ASSUMPTION", "level-down probability per trial"),
    ("g_at",         0.0, 0.3,  "ASSUMPTION", "level-up odds sensitivity to AT (log)"),
    ("g_vs",         0.0, 0.3,  "ASSUMPTION", "level-up odds sensitivity to VS (log)"),
    ("p_tire",       0.03, 0.12, "ASSUMPTION", "per-trial probability fresh->tired (scaled by exp(0.3*PA))"),
    ("p_exh",        0.05, 0.2, "ASSUMPTION", "per-trial probability tired->exhausted"),
    ("nu_tired",     0.5, 0.9,  "ASSUMPTION", "level-up multiplier when tired (exhausted: nu^2)"),
    ("brk_reset",    0.5, 0.95, "ASSUMPTION", "probability a break moves the fatigue state one step toward fresh... both steps if exhausted"),
    ("fr_up",        1.0, 1.0,  "STRUCTURAL", "frustration counter +1 per failure"),
    ("p_disengage",  0.05, 0.2, "ASSUMPTION", "engaged->disengaged probability after a failure (+0.5*after fatigue)"),
    ("p_reengage",   0.1, 0.4,  "ASSUMPTION", "disengaged->engaged probability after a success"),
    ("sd_q",         0.06, 0.16, "ASSUMPTION", "measurement noise of observed quality"),
    ("obs_sd",       0.1, 0.3,  "ASSUMPTION", "noise of fatigue/engagement/frustration proxies"),
    ("hint_lv",      0.4, 1.2,  "ASSUMPTION", "level-equivalent scaffold of SHOW_HINT (fades 0.5/step)"),
    ("enl_lv",       0.1, 0.6,  "ASSUMPTION", "level-equivalent scaffold of ENLARGE_TEMPLATE"),
    ("lam_g",        0.0, 0.6,  "ASSUMPTION", "guidance dependence on level-up probability"),
    ("b_replay",     0.0, 0.2,  "ASSUMPTION", "multiplier boost on level-up odds after REPLAY"),
    ("trace_lv",     0.5, 1.5,  "ASSUMPTION", "level-equivalent support of tracing mode"),
    ("kappa_trace",  0.3, 0.8,  "ASSUMPTION", "transfer of tracing practice"),
    ("r_rep",        0.0, 0.2,  "ASSUMPTION", "extra level-up odds multiplier for REPEAT"),
]
STRUCTURAL_B = {"levels": 8, "req": [1.0, 2.5, 4.0, 5.5, 7.0], "d_ref": 2, "d_start": 2, "T": 40}


def table(family: str):
    return FAMILY_A if family == "A" else FAMILY_B


def sample_priors(family: str, n_sets: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {n: rng.uniform(lo, hi, n_sets) for n, lo, hi, *_ in table(family)}


def to_markdown(family: str) -> str:
    rows = ["| parameter | prior (uniform) | tag | meaning |", "|---|---|---|---|"]
    for n, lo, hi, tag, m in table(family):
        rows.append(f"| {n} | [{lo}, {hi}] | {tag} | {m} |")
    st = STRUCTURAL_A if family == "A" else STRUCTURAL_B
    rows.append("")
    rows.append("Structural constants: " + ", ".join(f"{k}={v}" for k, v in st.items()))
    return "\n".join(rows)


# Amendment 3 (EXPLORATORY, ASSUMPTION): clinical-subtype heterogeneity of intervention effects (family A only).
# tend = +1 motor-leaning, -1 spatial-leaning, absent/0 = no modification. Multiplier (1 + SUBTYPE_DELTA) or (1 - SUBTYPE_DELTA), clipped to the prior ranges.
SUBTYPE_DELTA = 0.4
SUBTYPE_MOTOR_HELPS = ("rho", "consol", "tau_trace", "kappa_trace")     # rest and tracing help the motor tendency more
SUBTYPE_SPATIAL_HELPS = ("h_hint", "h_enl")                             # spacing/enlargement scaffolds help the spatial tendency more


def apply_subtype_A(par: dict, tend):
    """Return a modified copy of the per-episode parameter arrays of family A for children with a tendency label."""
    tend = np.asarray(tend, float)
    out = dict(par)
    bounds = {n: (lo, hi) for n, lo, hi, *_ in FAMILY_A}
    for n in SUBTYPE_MOTOR_HELPS:
        lo, hi = bounds[n]
        out[n] = np.clip(par[n] * (1.0 + SUBTYPE_DELTA * tend), lo, hi)
    for n in SUBTYPE_SPATIAL_HELPS:
        lo, hi = bounds[n]
        out[n] = np.clip(par[n] * (1.0 - SUBTYPE_DELTA * tend), lo, hi)
    return out


# Amendment 4 (ASSUMPTION): heterogeneity effect sizes. het code 1 = moderate (delta 0.4, prior-range clipping, identical to Amendment 3),
# het code 2 = strong (delta 0.8, clipped to [0, 2 x prior upper bound], rho <= 0.95, kappa_trace <= 1.0).
HET_DELTA = {1: 0.4, 2: 0.8}
HET_CAP = {"rho": 0.95, "kappa_trace": 1.0}


def apply_het_A(par: dict, tend, het):
    tend, het = np.asarray(tend, float), np.asarray(het, int)
    delta = np.where(het == 2, HET_DELTA[2], HET_DELTA[1])
    out = dict(par)
    bounds = {n: (lo, hi) for n, lo, hi, *_ in FAMILY_A}
    for names, sign in ((SUBTYPE_MOTOR_HELPS, 1.0), (SUBTYPE_SPATIAL_HELPS, -1.0)):
        for n in names:
            lo, hi = bounds[n]
            v = par[n] * (1.0 + sign * delta * tend)
            strong_hi = min(2.0 * hi, HET_CAP.get(n, np.inf))
            out[n] = np.where(het == 2, np.clip(v, 0.0, strong_hi), np.clip(v, lo, hi))
    return out
