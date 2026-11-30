# Pre-registration: Child-start study (written and committed 2026-11-08 BEFORE any R12-vs-A comparison)
Scope is minimal: build real-child 12-D start states, wire them into the environment, pre-register one comparison, and package it so the team can run it locally. **The comparison below has not been run.** Only a short smoke test (a few thousand transitions, one seed per arm) is run, to show the pipeline works; its numbers are not evidence and will not be reported as results. All earlier code paths and results are unchanged (verified: baseline evaluations on T2, T2_sub and SHIFT_het_str reproduce the saved arrays bit for bit).

**Claim wording.** Starting values for REAL/PROXY slots come from real children; all other slots and all learning dynamics are assumed; nothing here is clinical validation.

## Learners
* **Per-child 12-D table** (`scripts/build_state12.py`; slot sources in `docs/STATE12_SOURCE_TABLE.md`): 273 children with handwriting data (fit 191, val 27, test 55). Slots: 3 REAL (0 prev_score = expert element rating; 4 writing_speed = measured speed / FIT-typical median of the same grade; 5 pressure_variance = measured pressure CV), 2 PROXY (1 stroke_similarity from validated `line_dev_gm`; 11 consistency from validated `peak_height_cv_gm`, `peak_spacing_cv_gm`), 7 ASSUMED (2, 3, 6-10). All normalisation parameters come from the FIT split only and are applied unchanged to val/test. Missing inputs: FIT median of the slot (or trait) plus a missing flag that the agent never sees; 9 children have at least one imputed value (fit 7, val 1, test 1). Anonymous IDs; the diagnosis group is not in the table and never reaches the agent.
* **real_state12 source (arm R12)**: each training episode draws one FIT child uniformly. At reset the agent's first observation shows that child's REAL/PROXY slots; the hidden reference skill is initialised from slot 0 by the **ASSUMPTION** s_ref(0) = clip((prev_score - 0.1) / 0.85, 0.02, 0.98), inverting the simulator's quality formula q = 0.1 + 0.85 P(success). Fatigue, frustration and engagement start at the environment's neutral values (0.05, 0.05, 0.7; ASSUMED). The six dynamics traits (MC, MS, PA, VS, PH, AT) and age come from the same child (FIT-median imputation where missing). Dynamics: family A, unchanged; dynamics parameters theta drawn from the train half of the accepted sets (split seed 12345).
* **Arm A**: the five hand-picked learners, exactly as before (trait-based start, train-half theta).
* Both arms: the main-protocol agent (12-128-64-10 Double DQN + PER, `configs/phase5.yaml`), 150k transitions, run seeds 0-9, privileged s_ref reward (unchanged). No hyperparameter tuning.

## Test set and hypothesis
* **T2_s12**: all 82 held-out children (val + test, including the 2 with imputed values) x 5 test-half theta draws each (stream "A5/T2/theta") = 410 episodes, starting from each child's real 12-D vector; common random numbers for all policies.
* **H9**: R12 > A in mean final reference-skill gain on T2_s12. Unit = training run (10 vs 10). **Exact one-sided Mann-Whitney U**, alpha 0.05, single confirmatory test. Reported with: difference of means and bootstrap 95% CI (10000), Hedges g, MDE (80% power, one-sided 0.05, Welch, observed run SDs). The result is reported whichever way it goes.
* **Learning check** (before interpretation): each arm must beat random (20 draws) and do-nothing on its own training distribution (TRAIN_A5: five learners x train-half theta; TRAIN_R12: FIT children x train-half theta; 400 episodes each) in >= 8 of 10 runs; otherwise H9 is reported as not interpretable.
* Baselines reported descriptively on T2_s12: do-nothing, static curriculum, rule, random.
* Known asymmetry (stated in advance): R12 trains on the same start-state mapping the test children use; A does not. That is the contrast being tested, not a bug.

## Commands (not run here)
```
python run_experiment.py --worker 0 --nworkers 1     # 21 jobs (10 A + 10 R12 + baselines), resumable
python scripts/analyze_experiment.py                 # writes outputs/childstart/tables/h9.csv, learning_check.csv, baselines.csv
```
Smoke test only: `python run_experiment.py --smoke` then `python scripts/analyze_experiment.py --smoke`.
