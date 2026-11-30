"""Glue between the tablet/backend feature world and the 12-D policy input. Pure numpy, no torch, no project imports.

1. canonical order (identical to dysgraphia_rl/utils/state_utils.py::STATE_FEATURE_NAMES) and range check;
2. start_context(): a POPULATION-LEVEL starting value for the fatigue slot from how long the child has already been writing today.
   The backend does not know this today; if the tablet app can ask "how many minutes of handwriting did the child do before this
   session?", pass it in. Values come from configs/start_contexts.yaml (burn-in of the simulator's own fatigue dynamics, Parush et al.
   1998 anchor) and are ASSUMPTION-LEVEL averages, never a per-child measurement. Unknown -> use the backend's own default.
3. policy_input(): builds the vector and refuses out-of-range / non-finite input (the backend does the same and falls back)."""
from __future__ import annotations

import numpy as np

NAMES = ["prev_score", "stroke_similarity", "spacing_accuracy", "baseline_alignment", "writing_speed", "pressure_variance", "retry_count",
         "fatigue_proxy", "engagement", "improvement_trend", "frustration", "consistency"]
RANGES = {"writing_speed": (0.0, 2.0), "improvement_trend": (-1.0, 1.0)}
# fatigue_proxy (observation units = 0.6 x latent fatigue) at the three design contexts: rest -> 0 min, 5 min, 10 min of prior writing.
# Re-generate with scripts/build_start_contexts.py (outputs/start_contexts_validation.json, key sensitivity..., load_scale=1.0).
_CONTEXT_MINUTES = np.array([0.0, 5.0, 10.0]); _CONTEXT_FATIGUE = np.array([0.03, 0.201, 0.328])
PLACEHOLDERS = {"spacing_accuracy": 0.5, "pressure_variance": 0.3}     # what the touch-screen backend sends when the signal is not measured


def start_context(prior_writing_minutes: float | None) -> float | None:
    """Mean fatigue_proxy for a child who has already written for this long. None when unknown (caller keeps its default)."""
    if prior_writing_minutes is None:
        return None
    return float(np.interp(prior_writing_minutes, _CONTEXT_MINUTES, _CONTEXT_FATIGUE))     # clamped at the 0 and 10 minute design points


def policy_input(features: dict) -> np.ndarray:
    missing = [k for k in NAMES if k not in features]
    if missing:
        raise ValueError(f"missing features: {missing}")
    v = np.array([features[k] for k in NAMES], np.float32)
    if not np.all(np.isfinite(v)):
        raise ValueError("non-finite feature")
    for k, x in zip(NAMES, v):
        lo, hi = RANGES.get(k, (0.0, 1.0))
        if not lo - 1e-6 <= x <= hi + 1e-6:
            raise ValueError(f"{k}={x:.3f} outside [{lo}, {hi}]")
    return v
