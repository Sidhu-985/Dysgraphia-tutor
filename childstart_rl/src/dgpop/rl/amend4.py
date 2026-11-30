"""Amendment 4: heterogeneous dynamics (moderate / strong), history agents, equal validation-only HP search, distribution-shift set.
Protocol: docs/PREREG_phase5_evaluation.md, Amendment 4. Aggregate outputs only."""
from __future__ import annotations

import numpy as np

from .amend3 import five_pool_tend, real_pool
from .env import ChildSource
from .phase5 import EVAL_ID, TRAITS, World, five_pool
from .seeds import stream

EFFECTS = {"mod": 1, "str": 2}
HIST = 8
HP_GRID = [dict(lr=1e-3, gamma=0.95), dict(lr=1e-3, gamma=0.99), dict(lr=3e-4, gamma=0.95), dict(lr=3e-4, gamma=0.99)]
HP_SEEDS = [50, 51]
N_SHIFT = 20


def _with_het(pool, code):
    p = dict(pool); p["het"] = np.full(len(p["MC"]), code, int)
    return p


def shift_children(world: World):
    """Indices (into the T2 held-out pool) of the N_SHIFT children farthest from A's five profiles (min Euclidean distance, six traits)."""
    p2 = world.sets["T2_twins"]["source"].pool
    X = np.column_stack([p2[t] for t in TRAITS])
    f = five_pool(); Y = np.column_stack([f[t] for t in TRAITS])
    d = np.sqrt(((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)).min(1)
    order = np.argsort(-d, kind="stable")
    return order[:N_SHIFT], d


def add_amend4_sets(world: World):
    """Requires add_amend3_sets(world) first (T2_sub carries the held-out tendency labels)."""
    S, thA = world.sets, world.theta["A"]
    r = lambda nm: stream("eval", EVAL_ID, nm)                      # noqa: E731
    rp = real_pool(world, with_tend=True)[0]; f5 = five_pool_tend(); p2 = S["T2_sub"]["source"].pool
    idx, d = shift_children(world)
    for e, code in EFFECTS.items():
        S[f"T2_het_{e}"] = dict(name=f"T2_het_{e}", source=ChildSource(_with_het(p2, code), thA, "A", f"T2_het_{e}"), ci=S["T2_twins"]["ci"], ti=S["T2_twins"]["ti"], family="A")
        S[f"SHIFT_het_{e}"] = dict(name=f"SHIFT_het_{e}", source=ChildSource(_with_het(p2, code), thA, "A", f"SHIFT_het_{e}"),
                                   ci=np.repeat(idx, 20), ti=r("A4/SHIFT/theta").choice(world.th_test, 20 * len(idx)), family="A")
        S[f"VAL_A_{e}"] = dict(name=f"VAL_A_{e}", source=ChildSource(_with_het(f5, code), thA, "A", f"VAL_A_{e}"),
                               ci=np.repeat(np.arange(5), 80), ti=r(f"A4/VALA/{e}").choice(world.th_train, 400), family="A")
        S[f"VAL_R_{e}"] = dict(name=f"VAL_R_{e}", source=ChildSource(_with_het(rp, code), thA, "A", f"VAL_R_{e}"),
                               ci=r(f"A4/VALR/{e}/children").integers(0, len(rp["MC"]), 400), ti=r(f"A4/VALR/{e}").choice(world.th_train, 400), family="A")
    world.meta.update(shift_n_children=int(len(idx)), shift_min_distance=float(d[idx].min()), heldout_median_distance=float(np.median(d)),
                      shift_frac_spatial=float((p2["tend"][idx] == -1).mean()))
    return world


def train_source_a4(world: World, arm: str, e: str):
    code = EFFECTS[e]
    pool = five_pool_tend() if arm == "A" else real_pool(world, with_tend=True)[0]
    return ChildSource(_with_het(pool, code), world.theta["A"], "A", f"A4{arm}_{e}")


def learners_a4(world: World, arm: str, e: str, tend=None, n: int = 600):
    r = stream("train", 9000, f"search/A4/{arm}/{e}/{tend}")
    src = train_source_a4(world, arm, e)
    idx = np.arange(src.n_pool) if tend is None else np.where(src.pool["tend"] == tend)[0]
    return src, r.choice(idx, n), r.choice(world.th_train, n)
