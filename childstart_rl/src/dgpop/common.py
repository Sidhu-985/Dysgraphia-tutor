"""Config loading, logging, file-name parsing and cognitive-CSV loading shared by all steps."""
from __future__ import annotations

import io
import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger("dgpop")

TASK_RE = re.compile(
    r"^(?P<id>[A-Za-z0-9]+)_TSK(?P<no>\d+)\((?P<tag>[^)]*)\)-(?P<name>.+?)_(?P<ver>\d+)\.(?P<ext>json|svc)$",
    re.IGNORECASE,
)


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    return cfg


def setup_logging(out_dir: Path, name: str = "phase1") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(exist_ok=True)
    logfile = out_dir / "logs" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    root = logging.getLogger("dgpop")
    root.setLevel(logging.INFO)
    root.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(logfile, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)
    return logfile


def resolve_data_root(data_root: str | Path) -> Path:
    """Return the folder that directly contains `info/` and `data/`.
    Handles the common case of a doubly nested download (DiaGraMo-project/DiaGraMo-project)."""
    p = Path(data_root).expanduser().resolve()
    for cand in (p, p / "DiaGraMo-project", p.parent / "DiaGraMo-project"):
        if (cand / "data").is_dir() and (cand / "info").is_dir():
            return cand
    raise FileNotFoundError(
        f"Could not find a folder with 'data/' and 'info/' at or just below {p}. "
        "Pass --data-root pointing at the DiaGraMo download."
    )


def parse_task_filename(fname: str, cfg: dict) -> dict | None:
    m = TASK_RE.match(fname)
    if not m:
        return None
    name = m.group("name")
    low = name.lower()
    family = next((fam for fam, sub in cfg["task_families"].items() if sub.lower() in low), "other")
    mode = "fast" if "fast" in low else ("precise" if "precise" in low else "na")
    element = next((code for sub, code in cfg.get("element_codes", {}).items() if sub in low), None)
    return {
        "child_id": m.group("id"), "task_no": int(m.group("no")), "task_name": name,
        "family": family, "mode": mode, "element": element, "ext": m.group("ext").lower(),
    }


def read_text_guess(path: Path) -> tuple[str, str]:
    """Return (text, encoding) trying the encodings the dataset scripts use."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1250", "latin-1"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"cannot decode {path}")


def load_cognitive(data_root: Path, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Load the cleaned cognitive/demographic CSV with delimiter and encoding auto-detected.
    The dataset's own R script writes ';'-separated, Windows-1250 files with decimal commas
    (write.csv2), but we detect rather than assume."""
    for rel in cfg["io"]["cognitive_csv_candidates"]:
        p = data_root / rel
        if not p.exists():
            continue
        text, enc = read_text_guess(p)
        first = text.splitlines()[0]
        delim = ";" if first.count(";") > first.count(",") else ","
        decimal = "," if delim == ";" else "."
        df = pd.read_csv(io.StringIO(text), sep=delim, decimal=decimal, low_memory=False)
        info = {"path": str(p), "encoding": enc, "delimiter": delim, "decimal": decimal,
                "n_rows": len(df), "n_cols": df.shape[1]}
        return df, info
    raise FileNotFoundError("None of io.cognitive_csv_candidates exists under " + str(data_root))


def site_code(child_id: str) -> str:
    m = re.match(r"^([A-Za-z]+)", child_id)
    return m.group(1).upper() if m else "UNK"


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=json_default)


def write_csv(df: pd.DataFrame, path: Path, data_mode: str) -> None:
    """Every CSV this pipeline writes carries a `data_mode` column (raw | fallback)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["data_mode"] = data_mode
    out.to_csv(path, index=False)
    log.info("wrote %s  (%d rows, %d cols, data_mode=%s)", path, len(out), out.shape[1], data_mode)
