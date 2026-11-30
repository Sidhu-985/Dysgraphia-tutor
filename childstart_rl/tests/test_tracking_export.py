import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

B = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(B / "tutor_integration")); sys.path.insert(0, str(B / "src"))
from export_checkpoint import export  # noqa: E402
from gate_check import ACTIONS, gate, load_q, probes, population  # noqa: E402
from tutor_adapter import policy_input, start_context  # noqa: E402
from dgpop.rl.agent import QNet  # noqa: E402


def _run(tmp_path):
    d = tmp_path / "r"; d.mkdir(); torch.manual_seed(0)
    torch.save(QNet().state_dict(), d / "best.pt"); (d / "summary.json").write_text(json.dumps({"best_val_steps": 123}))
    return d


def test_export_matches_main_project_format(tmp_path):
    d = _run(tmp_path); out = tmp_path / "x.pt"; export(d, "best", out)
    ck = torch.load(out, weights_only=True)
    assert set(ck) == {"online_net", "target_net", "train_steps"} and ck["train_steps"] == 123
    assert set(ck["online_net"]) == {"net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "net.4.weight", "net.4.bias"}
    ok, fails, det = gate(load_q(out))                                  # runs, returns a verdict (an untrained net is not expected to pass)
    assert isinstance(ok, bool) and "low_fatigue_break_rate" in det


def test_export_rejects_wrong_shape(tmp_path):
    d = tmp_path / "r"; d.mkdir(); torch.save(torch.nn.Linear(3, 3).state_dict(), d / "best.pt"); (d / "summary.json").write_text("{}")
    with pytest.raises(AssertionError):
        export(d, "best", tmp_path / "y.pt")


def test_gate_probes_valid_and_action_order():
    assert ACTIONS[7] == "SUGGEST_BREAK" and len(ACTIONS) == 10
    assert population().shape == (300, 12) and len(probes()) == 5


def test_adapter():
    assert start_context(None) is None and abs(start_context(0) - 0.03) < 1e-9 and start_context(99) == start_context(10)
    f = dict(prev_score=.5, stroke_similarity=.5, spacing_accuracy=.5, baseline_alignment=.5, writing_speed=1., pressure_variance=.3, retry_count=0.,
             fatigue_proxy=.1, engagement=.7, improvement_trend=0., frustration=.05, consistency=.8)
    assert policy_input(f).shape == (12,)
    with pytest.raises(ValueError):
        policy_input({**f, "engagement": 1.5})


def test_smoke_end_to_end_and_determinism(tmp_path):
    def go(o):
        subprocess.run([sys.executable, str(B / "run_experiment.py"), "--smoke", "--smoke_steps", "1500", "--arms", "R12E", "--base", str(B)], check=True, capture_output=True)
        return json.loads((B / "outputs/childstart/runs/smoke_R12E_0/summary.json").read_text())["best_val_score"], \
            (B / "outputs/childstart/runs/smoke_R12E_0/final.pt").read_bytes()
    a, b = go(0), go(1)
    assert a == b                                                      # same seed -> identical scores and identical weights
