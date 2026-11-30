"""Readers for one handwriting task file (processed JSON or raw SVC).

Nothing here assumes field names blindly: JSON keys are resolved through the alias table in the
config and a SchemaError is raised (with the keys that WERE found) if a required one is missing.
The SVC column order is the one the dataset's own converter writes; `inspect` cross-checks it
against the JSON twin of a sample file.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

try:  # optional speed-up
    import orjson as _fastjson

    def _loads(b: bytes):
        return _fastjson.loads(b)
except Exception:  # pragma: no cover
    import json as _json

    def _loads(b: bytes):
        return _json.loads(b.decode("utf-8"))

CANON = ["x", "y", "time", "pen_status", "azimuth", "tilt", "pressure"]
REQUIRED = ["x", "y", "time", "pen_status", "pressure"]   # azimuth/tilt are optional
SVC_COLUMNS = ["x", "y", "time", "pen_status", "azimuth", "tilt", "pressure"]  # per dataset converter


class SchemaError(RuntimeError):
    pass


def resolve_columns(available: list[str], aliases: dict[str, list[str]]) -> dict[str, str | None]:
    low = {a.lower(): a for a in available}
    out: dict[str, str | None] = {}
    for canon in CANON:
        hit = next((low[a.lower()] for a in aliases.get(canon, [canon]) if a.lower() in low), None)
        out[canon] = hit
    missing = [c for c in REQUIRED if out[c] is None]
    if missing:
        raise SchemaError(f"required signal(s) {missing} not found; file has keys {sorted(available)}")
    return out


def read_json_task(path: Path, aliases: dict) -> dict[str, np.ndarray]:
    obj = _loads(Path(path).read_bytes())
    if "data" not in obj or not isinstance(obj["data"], dict):
        raise SchemaError(f"{path.name}: expected top-level 'data' dict, found keys {list(obj)[:10]}")
    data = obj["data"]
    cols = resolve_columns(list(data.keys()), aliases)
    n = len(data[cols["x"]])
    out = {}
    for canon, key in cols.items():
        out[canon] = np.asarray(data[key], dtype=float) if key is not None else np.full(n, np.nan)
        if len(out[canon]) != n:
            raise SchemaError(f"{path.name}: column '{key}' has length {len(out[canon])} != {n}")
    return out


def read_svc_task(path: Path) -> dict[str, np.ndarray]:
    """SVC = first line is the sample count, then whitespace-separated rows in SVC_COLUMNS order."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        first = f.readline().strip()
        try:
            n_decl = int(float(first))
        except ValueError:
            raise SchemaError(f"{Path(path).name}: first line '{first[:40]}' is not a sample count")
        arr = np.loadtxt(f, dtype=float, ndmin=2)
    if arr.shape[1] != len(SVC_COLUMNS):
        raise SchemaError(f"{Path(path).name}: {arr.shape[1]} columns, expected {len(SVC_COLUMNS)}")
    if arr.shape[0] != n_decl:
        # not fatal: some exporters declare a slightly different count; the inspector reports it
        pass
    return {c: arr[:, i] for i, c in enumerate(SVC_COLUMNS)}


def read_task(path: Path, aliases: dict) -> dict[str, np.ndarray]:
    return read_json_task(path, aliases) if str(path).lower().endswith(".json") else read_svc_task(path)
