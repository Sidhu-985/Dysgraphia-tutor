"""Child-level train/validation/test split, created BEFORE any normalisation or model fitting.

Default: stratified by diagnosis x grade, split by child. Optional: hold out whole sites
(ID prefix) for a stricter test. The same splits.csv is consumed by every later phase, and the
normalisation reference (normalize.py) is fitted on the 'fit' split only.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger("dgpop")


def _allocate(n: int, fr: dict[str, float]) -> dict[str, int]:
    """Largest-remainder allocation; every split gets >=1 child when n >= 3 so no split is empty."""
    names = list(fr)
    raw = np.array([fr[k] * n for k in names])
    base = np.floor(raw).astype(int)
    rem = n - base.sum()
    for i in np.argsort(-(raw - base))[:rem]:
        base[i] += 1
    out = dict(zip(names, base))
    if n >= 3:
        for k in names:
            if out[k] == 0:
                donor = max(out, key=out.get)
                out[donor] -= 1
                out[k] += 1
    return out


def make_splits(df: pd.DataFrame, cfg: dict, seed: int) -> pd.DataFrame:
    fr = cfg["splits"]["fractions"]
    assert abs(sum(fr.values()) - 1.0) < 1e-9, "split fractions must sum to 1"
    strat = [c for c in cfg["splits"]["stratify_by"] if c in df.columns]
    rng = np.random.default_rng(seed)
    d = df[["child_id", "site"] + [c for c in strat if c != "site"]].drop_duplicates("child_id").sort_values("child_id")
    d = d.reset_index(drop=True)
    d["split"] = ""
    if cfg["splits"].get("group_by_site", False):
        sites = sorted(d["site"].unique())
        rng.shuffle(sites)
        alloc = _allocate(len(sites), fr)
        pos = 0
        for k in fr:
            for s in sites[pos:pos + alloc[k]]:
                d.loc[d["site"] == s, "split"] = k
            pos += alloc[k]
    else:
        for _, idx in d.groupby(strat, dropna=False).groups.items():
            idx = np.array(sorted(idx))
            rng.shuffle(idx)
            alloc = _allocate(len(idx), fr)
            pos = 0
            for k in fr:
                d.loc[idx[pos:pos + alloc[k]], "split"] = k
                pos += alloc[k]
    assert (d["split"] != "").all()
    for k in fr:
        sub = d[d["split"] == k]
        log.info("split %-4s: %3d children %s", k, len(sub),
                 {c: sub[c].value_counts().to_dict() for c in strat if c in sub} if strat else "")
    return d[["child_id", "split"] + [c for c in d.columns if c not in ("child_id", "split")]]


def check_no_leakage(splits: pd.DataFrame) -> None:
    assert splits["child_id"].is_unique, "a child appears in more than one split"
