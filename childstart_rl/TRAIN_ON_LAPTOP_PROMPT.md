# Prompt + checklist for training on the laptop that has the frontend and the 5-sim agent

Use this in two ways: follow the checklist yourself, or paste the box below into an AI coding assistant opened in the unzipped folder.

## Paste-ready prompt
```
You are working in the folder dysgraphia_childstart_rl (already unzipped). Goal: train and evaluate three Double DQN arms (A, R12, R12E) on CPU, then
check whether the best checkpoints can be used by the tutor backend. Follow README.md and tutor_integration/INTEGRATION.md. Rules:
1. Do NOT commit, upload or print rows of data/state12_table.csv or data/state12_table_contexts.csv (per-child, restricted). Report aggregates only.
2. Do NOT edit configs/phase5.yaml (locked protocol), the reward, the simulator or the tests to get a better number. Do NOT disable or loosen the behavioural gate.
3. Setup: create a venv, `pip install torch --index-url https://download.pytorch.org/whl/cpu`, `pip install -r requirements.txt`.
4. Run `python -m pytest -q tests` (expect 109 passed, 5 skipped). If anything else fails, stop and report the exact error.
5. Run `python scripts/train_all.py --preset smoke` and confirm it finishes and writes outputs/childstart/REPORT_smoke.md.
6. Run `python scripts/train_all.py --preset full` (use --workers = CPU cores - 1). If interrupted, rerun the same command: it resumes.
7. When finished, read outputs/childstart/REPORT.md, tables/h9.csv, tables/cross_evaluation.csv, tables/r12e_contrasts.csv, outputs/childstart/deploy_candidates.csv.
   Summarise: H9 result (either way), R12E vs R12 on constant and varied starts, how many exported checkpoints pass the gate, any run with dominance_flags > 0.
8. For gate-passing checkpoints only: `python tutor_integration/gate_check.py --checkpoint exports/<file>.pt --tutor_root <path to dysgraphia_tutor>` and
   `python tutor_integration/eval_in_main_env.py --checkpoint exports/<file>.pt --tutor_root <path> --episodes 200`.
   Do NOT copy any checkpoint into the tutor project; list candidates and wait for the project owner.
9. Wording: results are simulated; never write "clinically validated", "proven", or any claim of benefit to real children.
10. Zip outputs/childstart (without data/) and exports/ and send back. Do not include the data folder.
```

## Checklist (manual)
1. Unzip, create venv, install (README.md).
2. `python -m pytest -q tests`.
3. `python scripts/train_all.py --preset smoke`, then `--preset full`.
4. Open `outputs/childstart/REPORT.md`: look at learning_curves.png (curves should rise and flatten; max_share column far below 0.6; dominance_flags 0).
5. `deploy_candidates.csv`: only `gate_passed = True` rows are candidates; then run the two tutor_integration checks with `--tutor_root`.
6. Send back: `outputs/childstart/` and `exports/`. Never send `data/`.

## If something goes wrong
| symptom | action |
|---|---|
| worker failed | read `outputs/worker<k>.log`, fix, rerun the same command (finished jobs are kept) |
| very slow | lower `--workers` if the laptop overheats; do not change `--preset full` settings if you want the pre-registered result |
| every checkpoint fails the gate | report it as a finding; the backend keeps using the rule-based policy. Do not weaken the gate |
| out of memory | `--workers 1` |
