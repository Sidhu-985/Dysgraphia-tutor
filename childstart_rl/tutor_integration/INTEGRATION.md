# Integrating with the main project (agent + tablet tutor)

Nothing in the main project is modified by this package. You get **one new checkpoint file** and tools to check it. Placing it is a decision for the owner of the main repo.

## 1. What matches already
* Network 12 -> 128 -> 64 -> 10 (`net.0 / net.2 / net.4` keys), 10 actions in the same order, canonical 12-slot state order (`STATE_FEATURE_NAMES`).
* Checkpoint format: `export_checkpoint.py` writes `{"online_net", "target_net", "train_steps"}` exactly like `dysgraphia_rl/agents/double_dqn_agent.py::save()`. Tested.

## 2. Steps
```
python tutor_integration/export_checkpoint.py --run outputs/childstart/runs/R12E_0 --which best --out exports/childstart_R12E_0_best.pt
python tutor_integration/gate_check.py --checkpoint exports/childstart_R12E_0_best.pt                      # stand-alone G1-G6
python tutor_integration/gate_check.py --checkpoint exports/childstart_R12E_0_best.pt --tutor_root <path to dysgraphia_tutor>   # the REAL backend gate (authoritative)
python tutor_integration/eval_in_main_env.py --checkpoint exports/childstart_R12E_0_best.pt --tutor_root <path> --episodes 200   # inside the main simulator vs rule-based/do-nothing
```
Then, only if the real gate passes, copy the file to `dysgraphia_rl/checkpoints/double_dqn.pt` (the backend default, `settings.rl.checkpoint_path`) or point the setting at it.
`train_all.py` already exports and gate-checks the best-validation checkpoint of every run into `exports/` and `outputs/childstart/deploy_candidates.csv`.

## 3. Do not turn the gate off
A checkpoint can load and still behave badly (the project's own earlier checkpoint requested breaks for 75% of clean writers). If a checkpoint fails, the backend serves the rule-based policy: that is the intended safe outcome, not a bug. Do not weaken the gate to make a checkpoint pass.
Passing the gate is necessary, not sufficient: it is a few fixed probes. Also run `eval_in_main_env.py`; a policy that wins only in this package's simulator has learned that simulator.

## 4. Known differences between the two simulators (read before trusting a number)
| item | child-start simulator | main project |
|---|---|---|
| stroke_similarity | line-deviation proxy | DTW similarity |
| spacing_accuracy | constant 0.5 | backend sends 0.5 placeholder on touch screens (the gate tests both) |
| pressure_variance | assumed form | backend sends 0.3 placeholder when no pressure |
| writing_speed | 1.0 = grade-typical | 1.0 = expected speed; confirm the backend's `expected_speed` |
| prior writing today | modelled through the start contexts | backend does not know it |
Use `tutor_adapter.py`: `policy_input()` validates a feature dict; `start_context(minutes)` gives a population-average starting fatigue_proxy if the tablet app can ask how long the child already wrote today (otherwise keep the backend default).

## 5. Wording for any report or demo
"Trained and evaluated in a simulator, using real children's handwriting measurements only for some starting values; not validated on real children; no clinical claim."
