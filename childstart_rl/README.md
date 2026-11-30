# dysgraphia_childstart_rl: training the tutor's Double DQN on real-child start states

**Starting values for REAL/PROXY slots come from real children; all other slots and all learning dynamics are assumed; nothing here is clinical validation.**

## What this package does
Trains and compares three versions of the project's Double DQN (12 -> 128 -> 64 -> 10, prioritized replay) in the simulator:
| arm | trained on | role |
|---|---|---|
| **A** | five hand-picked learner profiles | the old way |
| **R12** | 191 real children's 12-D start vectors (slots 0, 1, 4, 5, 11 from handwriting data) | pre-registered comparison R12 vs A (`docs/PREREG_R12_vs_A.md`) |
| **R12E** | R12 + evidence-based session-start contexts (fatigue after 0 / 5 / 10 min of prior writing, small competence-linked affect offsets) | exploratory (`docs/PREREG_R12E_context_starts.md`, `docs/START_STATE_DESIGN.md`) |

It records training and validation metrics, keeps the best-validation checkpoint, exports it in the main tutor project's checkpoint format, and runs the project's behavioural gate on it.

## PRIVATE DATA
`data/state12_table.csv` and `data/state12_table_contexts.csv` are per-child tables derived from a restricted-access dataset (Zvoncakova et al., Zenodo 10.5281/zenodo.18299326). They use anonymous IDs and carry no diagnosis labels or raw signals, but they are still per-child data. **Do not commit, upload or share them.** `.gitignore` excludes both and `outputs/`. Everything in `outputs/` and `exports/` is aggregate or model weights and is safe to share.

## Quick start (CPU only; Windows PowerShell shown, Linux/macOS identical after the venv line)
```powershell
cd dysgraphia_childstart_rl
py -3.11 -m venv .venv ; .\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process Bypass
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q tests                                   # ~3-4 min; expect 109 passed, 5 skipped
python scripts/train_all.py --preset smoke                  # ~1 min, pipeline check, NOT a result
python scripts/train_all.py --preset full                   # 31 jobs x 150k transitions; see runtime below
```
Resumable: if interrupted, run the same command again. Use `--workers N` (default: CPU count - 1). Single-core estimate: one 150k job about 1.5-3 min (measured 16 s per 30k transitions on a cloud CPU), so about 1-1.5 h on one core for everything, much less in parallel.

## Outputs (all aggregate-only)
`outputs/childstart/REPORT.md` and `learning_curves.png` (summary), `tables/` (h9.csv, cross_evaluation.csv, r12e_contrasts.csv, baselines.csv, learning_check.csv), `runs/<run>/{train_log.csv, eval_log.csv, summary.json, best.pt, final.pt}`, `deploy_candidates.csv` (which exported checkpoint passes the behavioural gate), `exports/*.pt` (main-project format).
The pre-registered H9 test and E1-E3 use the FINAL checkpoint; the exported "best" checkpoint is chosen on validation children only.

## Connecting to the main project
See `tutor_integration/INTEGRATION.md`. Short version: export, run the real gate with `--tutor_root`, run `eval_in_main_env.py`, copy the file only if the gate passes. If it fails the backend serves the rule-based fallback: that is the safe, intended behaviour; do not disable the gate.

## Layout
`run_experiment.py` (engine), `scripts/` (train_all, build_start_contexts, analyze_experiment, make_report, build_state12), `src/dgpop/` (simulator, agent, `startstates.py`, `tracking.py`, `rl/childstart.py`), `configs/` (phase5.yaml locked training settings; start_contexts.yaml), `tutor_integration/`, `docs/`, `tests/`.

## Honest limits
All results are simulated. The simulator's dynamics, the reward, and 7 of 12 start slots are assumptions. The context frequencies in R12E are a coverage design, not prevalence. A policy can pass the gate and still be poor; a failing gate is informative, not a bug. No claim about real-child benefit follows from anything here.
