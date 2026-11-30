import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import pytest  # noqa: E402

from dgpop.common import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config(ROOT / "configs/phase1.yaml")


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    from synth import build_dataset
    root = tmp_path_factory.mktemp("dgm") / "DiaGraMo-project"
    df = build_dataset(root, n_children=80, seed=1, write_svcs=False)
    return root, df
