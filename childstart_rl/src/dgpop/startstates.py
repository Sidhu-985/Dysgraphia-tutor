"""Evidence-anchored session-start contexts for the 12-D start table (slots 7 fatigue, 8 engagement, 10 frustration).

IDEA (one mechanism, no randomness in the table). A tutor session does not always start from a rested child: the child may already
have been writing (class, homework). We therefore START each child from the state the simulator's OWN dynamics produce after
`n_prior` writing trials at the child's own level, with skill frozen at the child's REAL slot-0 value (no learning in the prior
trials). `n_prior` comes from a context ("fresh", "moderate_load", "heavy_load"; anchors in configs/start_contexts.yaml).
ONLY FATIGUE is accrued by the prior writing (evidence: Parush et al. 1998, fatigue after 10 minutes of writing). Fatigue accrues from
the model's own f0 x exp(g_pa x PA) x (1 + 0.5 (1 - P(success))) per trial, so children with weaker measured competence or a larger
pause-burden trait start more tired, produced by the model and not by a random-number generator. Frustration and engagement are NOT
burnt in: the simulator's failure -> frustration rule describes failing tutor tasks, and applying it to unaided classroom writing
over-states frustration (checked: it pushes weak writers to frustration ~1.0). They get only a small, slow, trait-like competence
offset (direction: Engel-Yeger 2009; size anchored on the Pekrun et al. correlations, see configs/start_contexts.yaml), which is
switchable and reported as small relative to the proxy noise.

Slots 2, 3, 6 and 9 are deliberately NOT varied (docs/START_STATE_DESIGN.md section 4): 6 and 9 are 0 by definition at the start of a
tutor session (no attempts yet), 2 has no validated measure, 3 duplicates slot 0.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .rl.env import split_theta
from .sim.families import FamilyA

LAT_COLS = ("lat_F0", "lat_Fr0", "lat_E0")
TRAITS = ("MC", "MS", "PA", "VS", "PH", "AT")


def load_contexts(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def n_prior_trials(minutes: float, trial_seconds: float, load_scale: float = 1.0) -> int:
    return int(round(minutes * load_scale * 60.0 / trial_seconds))


def burn_in(table: pd.DataFrame, theta: pd.DataFrame, n_prior: int, base_lat: dict, seed: int) -> dict:
    """Mean latent fatigue per child after `n_prior` no-learning writing trials (frustration/engagement/retries held at baseline),
    averaged over the given dynamics parameter sets. Uses the real FamilyA code (no duplicated dynamics). Deterministic."""
    nc, nt = len(table), len(theta)
    rep = lambda a: np.repeat(np.asarray(a, float), nt)               # noqa: E731  child-major
    tr = {k: rep(table[f"trait_{k}"]) for k in TRAITS}
    tr["age"] = rep(table["age"])
    for k in ("prev_score", "stroke_similarity", "writing_speed", "pressure_variance", "consistency"):
        tr[f"s12_{k}"] = rep(table[k])
    par = {c: np.tile(theta[c].to_numpy(float), nc) for c in theta.columns}
    sim = FamilyA(tr, par, np.random.default_rng(seed), T=40)
    sim.reset()
    sim.F[:], sim.Fr[:], sim.E[:] = base_lat["F"], base_lat["Fr"], base_lat["E"]
    sim.cf[:] = 0.0
    sim.tr_mode[:] = True                                             # same starting mode / difficulty as the first tutor trial
    sim.d[:] = 2
    sim.s[:] = 0.0
    for _ in range(n_prior):
        sim._trial(learn=False, write=np.ones(sim.N, bool))
        sim.Fr[:], sim.E[:], sim.cf[:] = base_lat["Fr"], base_lat["E"], 0.0      # prior CLASS writing accrues fatigue only
    mean = lambda a: np.asarray(a, float).reshape(nc, nt).mean(1)      # noqa: E731
    return {"lat_F0": mean(sim.F)}


def affect_offsets(table: pd.DataFrame, theta_train: pd.DataFrame, cfg: dict) -> dict:
    """Slow, trait-like competence -> affect offsets. z = probit(slot-0 competence ECDF) (slot 0 is already an ECDF, so z ~ N(0,1)).
    E[affect z | competence z] = rho * z for a standardised pair, so offset = rho * sigma * z with sigma = one failed trial's frustration
    jump (mean fs). Only the competence-EXPLAINED part is represented; the rest of the person-to-person spread is left out, not invented."""
    from scipy.stats import norm
    a = cfg["affect_offsets"]; base = cfg["baseline_latents"]
    if not a["enabled"]:
        z = np.zeros(len(table)); sig = 0.0
    else:
        z = norm.ppf(np.clip(table["prev_score"].to_numpy(float), 0.005, 0.995)); sig = float(theta_train["fs"].mean()) * float(a["sigma_scale"])
    Fr = np.clip(base["Fr"] + a["rho_frustration_vs_competence"] * sig * z, 0.0, 1.0)
    E = np.clip(base["E"] + a["rho_engagement_vs_competence"] * sig * z, 0.0, 1.0)
    return {"lat_Fr0": Fr, "lat_E0": E, "competence_z": z}


def build_context_table(table: pd.DataFrame, theta: pd.DataFrame, cfg: dict, load_scale=1.0, trial_seconds=None, seed=20261110,
                        theta_split_seed=12345, frac_train=0.5, sigma_scale=None) -> pd.DataFrame:
    """Long table: one row per (child, context). Child-level columns (slots 0-5, 11, traits, age, split) are copied unchanged; only
    slots 7, 8, 10 (and the hidden-latent columns the environment initialises from) change with the context."""
    th_train, _ = split_theta(len(theta), theta_split_seed, frac_train)         # never use the test half of the dynamics sets
    th = theta.drop(columns="accepted", errors="ignore").iloc[th_train].reset_index(drop=True)
    ts = float(trial_seconds or cfg["trial_seconds"])
    base = cfg["baseline_latents"]
    if sigma_scale is not None:
        cfg = {**cfg, "affect_offsets": {**cfg["affect_offsets"], "sigma_scale": sigma_scale}}
    off = affect_offsets(table, th, cfg)
    cap = float(cfg.get("fatigue_cap_latent", 1.0))
    rows = []
    for name, c in cfg["contexts"].items():
        n = n_prior_trials(c["prior_writing_minutes"], ts, load_scale)
        F0 = np.minimum(burn_in(table, th, n, base, seed)["lat_F0"], cap) if n > 0 else np.full(len(table), base["F"])
        lat = {"lat_F0": F0, "lat_Fr0": off["lat_Fr0"], "lat_E0": off["lat_E0"]}
        d = table.copy()
        d.insert(2, "context", name)
        d.insert(3, "prior_trials", n)
        d.insert(4, "context_weight", float(c["weight"]))
        d["competence_z"] = off["competence_z"]
        d["fatigue_proxy"] = np.clip(0.6 * lat["lat_F0"], 0, 1)             # observation units at t = 0 (obs = 0.6 F + noise)
        d["engagement"] = np.clip(lat["lat_E0"], 0, 1)
        d["frustration"] = np.clip(lat["lat_Fr0"], 0, 1)
        for k, v in lat.items():
            d[k] = v
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["anon_id", "context"], key=lambda s: s if s.name == "anon_id" else s.map({k: i for i, k in enumerate(cfg["contexts"])}),
                           kind="stable").reset_index(drop=True)


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def validation_summary(ctx: pd.DataFrame, orig: pd.DataFrame, theta: pd.DataFrame) -> dict:
    """Aggregate-only checks (no child rows): (1) the fresh context reproduces the original constants, (2) unchanged slots are unchanged,
    (3) the direction of competence-affect relations matches the literature (plausibility check, NOT a fit), (4) signal-to-noise."""
    from scipy import stats
    out = {"n_children": int(ctx.anon_id.nunique()), "contexts": {}}
    fresh = ctx[ctx.context == "fresh"].sort_values("anon_id")
    o = orig.sort_values("anon_id")
    out["fresh_fatigue_equals_original_constant"] = bool(np.allclose(fresh["lat_F0"].to_numpy(), 0.05))
    out["fresh_affect_max_abs_deviation_from_constants"] = {"frustration": float(np.abs(fresh["lat_Fr0"] - 0.05).max()),
                                                           "engagement": float(np.abs(fresh["lat_E0"] - 0.70).max())}
    out["note_competence_affect_rank_is_by_construction"] = ("affect offsets are a monotone function of slot-0 competence, so the rank correlation "
                                                             "is +-1 by design; it checks direction only, not fit")
    same = ["prev_score", "stroke_similarity", "spacing_accuracy", "baseline_alignment", "writing_speed", "pressure_variance",
            "retry_count", "improvement_trend", "consistency"]
    out["unchanged_slots_identical"] = bool(all(np.allclose(ctx.groupby("anon_id")[c].first().sort_index().to_numpy(), o.set_index("anon_id")[c].sort_index().to_numpy()) for c in same))
    obs_sd = float(theta["obs_sd"].mean())
    for name, g in ctx.groupby("context", sort=False):
        d = {}
        for slot, col in (("fatigue_proxy_s7", "fatigue_proxy"), ("engagement_s8", "engagement"), ("frustration_s10", "frustration")):
            x = g[col].to_numpy(float)
            d[slot] = dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), min=float(x.min()), max=float(x.max()))
            if slot != "fatigue_proxy_s7":
                rho = stats.spearmanr(g["prev_score"], x).statistic if np.ptp(x) > 1e-12 else float("nan")
            else:
                rho = stats.spearmanr(g["prev_score"], x).statistic if np.ptp(x) > 1e-12 else float("nan")
            d[slot]["spearman_with_competence_slot0"] = None if np.isnan(rho) else float(rho)
        out["contexts"][name] = d
    out["mean_proxy_noise_sd_obs_sd"] = obs_sd
    out["literature_direction_check"] = {
        "expected": "poorer competence -> more frustration and fatigue, lower engagement (EY09 poorer self-efficacy; PEK17 anxiety r about -.4 with achievement)",
        "magnitude_note": "magnitudes are NOT fitted to the literature; only the sign is checked"}
    return out
