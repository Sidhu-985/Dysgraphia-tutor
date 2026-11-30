"""Map a generated profile (z-score feature vector) to the traits that drive learner dynamics.

ASSUMPTION A-LAT (fixed unit-weight composites, NOT estimated): signs follow the feature definitions.
  MC motor control      = -mean(z njerk_gm, ncv_gm, line_dev_gm, peak_height_cv_gm, peak_spacing_cv_gm)   (validated proxies only)
  MS movement speed     = +mean(z speed_gm, speed_gm_precise, speed_text)
  PA pause burden       = +mean(z pause_total_copy, pause_air_copy, air_pause_mean_copy)   (higher = more hesitation)
  VS, PH, AT            = cognitive composites from Phase 2
Traits are standardised against typical (TD) FIT children, so TD ~ N(0,1) and the handwriting-disability group is shifted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRAIT_DEF = {
    "MC": {"minus": ["njerk_gm", "ncv_gm", "line_dev_gm", "peak_height_cv_gm", "peak_spacing_cv_gm"]},
    "MS": {"plus": ["speed_gm", "speed_gm_precise", "speed_text"]},
    "PA": {"plus": ["pause_total_copy", "pause_air_copy", "air_pause_mean_copy"]},
    "VS": {"plus": ["VS"]}, "PH": {"plus": ["PH"]}, "AT": {"plus": ["AT"]},
}


def _raw(df: pd.DataFrame, spec: dict) -> np.ndarray:
    parts = [df[c].to_numpy(float) for c in spec.get("plus", [])] + [-df[c].to_numpy(float) for c in spec.get("minus", [])]
    return np.mean(parts, axis=0)


def fit_trait_reference(fit_td: pd.DataFrame) -> dict:
    """Mean/SD of each raw composite among TD children of the FIT split."""
    return {k: (float(_raw(fit_td, s).mean()), float(_raw(fit_td, s).std(ddof=1))) for k, s in TRAIT_DEF.items()}


def compute_traits(df: pd.DataFrame, ref: dict) -> dict[str, np.ndarray]:
    out = {k: (_raw(df, s) - ref[k][0]) / ref[k][1] for k, s in TRAIT_DEF.items()}
    out["age"] = df["age"].to_numpy(float)
    out["group"] = df["group"].to_numpy(int)
    return out
