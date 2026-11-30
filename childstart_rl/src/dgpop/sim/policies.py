"""Reference policies used for calibration and baselines. They see ONLY the 12-d observation (never latents)."""
from __future__ import annotations

import numpy as np

from .families import BREAK, CONT, DECR, ENLARGE, INCR, REPLAY, TRACING


def static(obs, t, rng):
    return np.full(len(obs), CONT)


def motor(obs, t, rng):
    if t == 0:
        return np.full(len(obs), TRACING)
    return np.full(len(obs), [REPLAY, ENLARGE, CONT][t % 3])


def rule(obs, t, rng, hi=0.78, lo=0.45, fat=0.7):
    a = np.full(len(obs), CONT)
    a[obs[:, 0] > hi] = INCR
    a[obs[:, 0] < lo] = DECR
    a[obs[:, 7] > fat] = BREAK
    return a


def random_policy(obs, t, rng):
    return rng.integers(0, 10, len(obs))


POLICIES = {"static": static, "motor": motor, "rule": rule, "random": random_policy}
