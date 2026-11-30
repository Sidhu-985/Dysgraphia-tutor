"""Seed namespaces (audit P7: no overlap between runs, streams, or train/eval).

Every random stream is a named child of a SeedSequence whose entropy is (namespace_id, run_seed). Training and evaluation use
DIFFERENT namespace ids, so no (run, stream, episode) triple can coincide with an evaluation draw.
"""
from __future__ import annotations

import zlib

import numpy as np

NAMESPACE = {"train": 1, "eval": 2, "calib": 3}


def stream(namespace: str, run_seed: int, name: str, *extra: int) -> np.random.Generator:
    ent = [NAMESPACE[namespace], int(run_seed), zlib.crc32(name.encode()), *map(int, extra)]
    return np.random.default_rng(np.random.SeedSequence(ent))


def int_seed(namespace: str, run_seed: int, name: str, *extra: int) -> int:
    return int(stream(namespace, run_seed, name, *extra).integers(0, 2**31 - 1))
