# Dysgraphia Tutor — RL-Based Adaptive Handwriting Intervention System

**Project:** Reinforcement-Learning-Based Adaptive Handwriting Intervention
System for Children with Dysgraphia

A tablet handwriting tutor for children with dysgraphia. After each attempt, a
Double DQN policy chooses the next tutoring action: change difficulty, show a
hint, enlarge the template, replay the stroke order, switch to tracing or
free-writing mode, suggest a break, repeat, or continue unchanged. A learned
policy may act only after it passes a behavioural gate, and every decision then
goes through a pedagogical layer and a safety layer. If the gate fails, a
rule-based tutor makes the decisions instead.

**All results are simulated. No child has used the system, and nothing here
supports a clinical claim.**

```
Tablet handwriting input (Flutter, source/tablet_app/)
        │  REST (JSON)
        ▼
FastAPI backend (source/backend/)
        │
        ▼
Preprocessing  →  Static + dynamic feature extraction  →  12-D state
        │
        ▼
Double DQN policy (checked by the behavioural gate at startup;
rule-based tutor if the gate fails)
        │
        ▼
Pedagogical layer  →  Safety layer  →  Intervention controller
        │
        ▼
JSON response  →  Tablet renders feedback / next exercise
```

## Current status (version 0.2.1, Nov 2026)

| Area | Status |
|---|---|
| **Live policy** | **Deployed.** Checkpoint R12-s4 (arm R12, seed 4) from the child-start study passed the behavioural gate, and `/health` reports `policy_mode: dqn`. Checkpoint SHA-256 `411b7d07…`. How it was chosen and integrated: [`INTEGRATION_NOTES.md`](INTEGRATION_NOTES.md) |
| **Fallback** | If the gate fails when the backend starts, the rule-based tutor makes every decision and `/health` says so. No setting turns the gate off |
| **Rule layers** | The pedagogical layer (three rules) and the safety layer (forced breaks, limits on escalation and repetition, support under high frustration) run on every decision, learned or rule-based. Version 0.2.1 fixed the de-escalation rule so it no longer fires at the lowest level of a track ([`CHANGELOG.md`](CHANGELOG.md)) |
| **Exercises** | 52 letters (A–Z, a–z) with stroke-order guides, plus shapes and words, with per-letter mastery tracking ([`source/docs/ALPHABET_UPGRADE.md`](source/docs/ALPHABET_UPGRADE.md)) |
| **Tablet app** | Version 0.2.0, redesigned, with golden-image tests and an integration smoke test ([`INSTALL.md`](INSTALL.md)). It has been run in a browser but **not yet built or run on a physical Android tablet** |
| **Backend tests** | After the 0.2.1 fix: 688 passed, 2 failed. Both failures are unrelated to the fix: one needs a legacy checkpoint that is not in this repository, the other is an exercise-catalogue fixture mismatch ([`CHANGELOG.md`](CHANGELOG.md)) |
| **Known gaps** | The quality score is an engineering proxy, and its slant perturbation test misses the 0.80 target (ρ = 0.78). 7 of the 12 state features still differ in distribution between the tutor's simulator and the backend ([`source/docs/STATE_SCHEMA.md`](source/docs/STATE_SCHEMA.md)) |

## What is in this repository

| Path | What it is |
|---|---|
| [`source/backend/`](source/backend/) | FastAPI app: stroke preprocessing, static (DTW/shape) and dynamic (kinematic) features, the 12-D state, the behavioural gate, the policy, the pedagogical and safety layers, the rule-based tutor, the intervention controller, mastery tracking and the REST API |
| [`source/tablet_app/`](source/tablet_app/) | Flutter client: handwriting canvas (x/y/t/pressure/stroke id), exercises, feedback, progress, and an adult-facing "Tutor insights" view of the policy mode, gate result and each decision. **No ML/RL/feature-extraction logic** — it only captures input and renders the backend's response |
| [`source/dysgraphia_rl/`](source/dysgraphia_rl/README.md) | The tutor's own RL package: five-profile simulator (`DysgraphiaTutorEnv`), Double DQN agent with prioritised replay, baselines and scripts. The deployed checkpoint is in its `checkpoints/` folder. Its README describes an earlier build and is marked superseded |
| [`source/docs/`](source/docs/) | Design, audit and protocol documents (listed below) |
| [`childstart_rl/`](childstart_rl/README.md) | The pre-registered child-start study behind the paper (next section) |
| [`paper/post_hoc/`](paper/post_hoc/) | The paper's post hoc analyses (next section) |
| [`docs/`](docs/) | Evaluator guide, evaluator Q&A and accessibility statement |
| [`INSTALL.md`](INSTALL.md) | Setup and run instructions |
| [`INTEGRATION_NOTES.md`](INTEGRATION_NOTES.md) | How R12-s4 was chosen and integrated, the safety net, and rollback |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed in each version |
| `test_integration.py` | End-to-end check against a running backend |

## Paper materials: child-start study and post hoc analyses (Nov 2026)

These two folders hold the code and results behind the paper *Safety-Gated Deep
Reinforcement Learning for Adaptive Handwriting Intervention in Children with
Dysgraphia: A Pre-Registered Simulation Study*. The current state of the tutor
itself is summarised above and in [`CHANGELOG.md`](CHANGELOG.md).

| Folder | What it holds |
|---|---|
| [`childstart_rl/`](childstart_rl/README.md) | The pre-registered child-start study: trains the tutor's Double DQN in three arms (A, R12, R12E; seeds 0–9), gates the exported checkpoints, and produces the paper's main results |
| [`paper/post_hoc/`](paper/post_hoc/) | The post hoc analyses added after review, with their aggregate results as JSON |

### `childstart_rl/`

| Path | Contents |
|---|---|
| `docs/PREREG_R12_vs_A.md` | Protocol for the primary hypothesis, written 8 Nov 2026 before any R12-vs-A comparison (called H9 here, H1 in the paper) |
| `docs/PREREG_R12E_context_starts.md` | Protocol for the exploratory R12E arm, written 10 Nov 2026 before any R12E result |
| `configs/` | `phase5.yaml` (the locked training settings), `start_contexts.yaml` and the earlier phase configs |
| `run_experiment.py`, `scripts/`, `src/dgpop/` | Training, analysis and report code, simulator and agent |
| `tutor_integration/` | `gate_check.py` (the behavioural gate), checkpoint export and evaluation in the tutor's own simulator |
| `exports/` | The 30 best-validation checkpoints in the tutor's format, `childstart_<arm>_<seed>_best.pt` with a manifest each (plus three `smoke_` pipeline checks) |
| `outputs/childstart/REPORT.md`, `tables/`, `deploy_candidates.csv` | Aggregate results: primary hypothesis (`h9.csv`), learning check, held-out scores by arm and set, R12E contrasts, baselines, and the gate result for every exported checkpoint |
| `tests/` | The package's test suite |

The deployed checkpoint `source/dysgraphia_rl/checkpoints/double_dqn.pt` is
byte-identical to `childstart_rl/exports/childstart_R12_4_best.pt` (R12, seed 4;
"R12-s4" in the paper).

**Not included, on purpose:**
- `data/`. It holds the per-child start tables (`state12_table*.csv`), which are
  derived from a restricted-access dataset (Zvoncakova et al., Zenodo,
  doi:10.5281/zenodo.18299326) and must not be shared, and the accepted
  simulator parameter sets. Training the R12 and R12E arms and evaluating on
  held-out children need the per-child tables, so those steps can only be
  re-run with your own access to the dataset (`scripts/build_state12.py`
  builds the table from it).
- The per-run training outputs (`outputs/childstart/runs/`, `agents/`, `jobs/`)
  and logs. Re-running the training produces them.

Setup, tests and training commands are in
[`childstart_rl/README.md`](childstart_rl/README.md).

### `paper/post_hoc/`

All of these were run after the pre-registered results were known and are
labelled post hoc in the paper.

| Script | What it does | Result file |
|---|---|---|
| `posthoc_same_ckpt.py` | Gates the final checkpoints and evaluates the best-validation checkpoints on the held-out sets, so both measures exist for the same networks; also records the fatigue levels each arm visits in training | `same_checkpoint_results.json` |
| `posthoc_ablation.py` | Runs each policy in the tutor's simulator raw, with the safety layer only, and with the pedagogical and safety layers, on the same 200 episode seeds, using the backend's own layer code | `layer_ablation_results.json` |
| `deesc_check.py` | Counts where the pedagogical layer's de-escalation rule fires for R12-s4; showed it fired almost only at the easiest level | (printed) |
| `posthoc_ablation_v2.py` | The same ablation after the de-escalation fix (CHANGELOG 0.2.1) | `layer_ablation_fixed_results.json` |
| `posthoc_wide_gate.py`, `posthoc_wide_gate_pops.py` | Report-only: widens the single-state gate probes G1/G6 and G3, plus a high-fatigue check, to 300 random states each, for all 30 checkpoints. Does not change the deployment gate | `wide_gate_results.json` |
| `posthoc_wide_gate_safety.py` | Re-scores the gate-passing checkpoints on the wide struggling-writer and high-fatigue states after the real safety layer | `wide_gate_after_safety_results.json` |

How to run them (each script's first lines give its exact arguments):

```bash
# child-start environment (childstart_rl/requirements.txt)
python paper/post_hoc/posthoc_same_ckpt.py childstart_rl same_ckpt.json        # needs the private data/ tables
python paper/post_hoc/posthoc_wide_gate.py childstart_rl paper/post_hoc/wide_gate.json

# backend environment (source/backend/requirements.txt)
python paper/post_hoc/posthoc_ablation_v2.py source childstart_rl/exports ablation_fixed.json 200
python paper/post_hoc/posthoc_wide_gate_safety.py source childstart_rl wide_gate_safety.json
```

`posthoc_wide_gate_safety.py` reads the wide-gate output as `wide_gate.json`
from its own folder, so run `posthoc_wide_gate.py` first, as above. The tutor simulator has no letter identity, so the
ablation treats each difficulty level as one exercise.

All results in this repository are simulated or aggregate. No child has used
the system, and nothing here supports a clinical claim.

## Documents in `source/docs/`

Several of these record earlier builds and are kept as they were. Where one
disagrees with [`CHANGELOG.md`](CHANGELOG.md) (for example, the deployment
audit of 8 Nov, written before R12-s4 passed the gate), the changelog is
current.

| Document | What it covers |
|---|---|
| [`ALPHABET_UPGRADE.md`](source/docs/ALPHABET_UPGRADE.md) | The A–Z alphabet upgrade |
| [`EXERCISE_INSTRUCTIONS.md`](source/docs/EXERCISE_INSTRUCTIONS.md) | Child-facing instructions for letters, words and shapes |
| [`DESIGN_SYSTEM.md`](source/docs/DESIGN_SYSTEM.md) | The tablet app's design system |
| [`QUALITY_SCORE.md`](source/docs/QUALITY_SCORE.md) | What the quality score is, and its perturbation and discrimination results |
| [`STATE_SCHEMA.md`](source/docs/STATE_SCHEMA.md) | The 12-D state, simulator versus backend, feature by feature |
| [`DATA_GOVERNANCE.md`](source/docs/DATA_GOVERNANCE.md) | Data provenance labels, pseudonymous IDs, and why real-child data collection is disabled |
| [`DQN_DEPLOYMENT_AUDIT.md`](source/docs/DQN_DEPLOYMENT_AUDIT.md) | The deployment audit of the earlier checkpoints (8 Nov 2026) |
| [`DQN_DEPLOYMENT_CANDIDATE_PROTOCOL.md`](source/docs/DQN_DEPLOYMENT_CANDIDATE_PROTOCOL.md) | The protocol for the earlier deployment candidates |
| [`RL_AUDIT_AND_FIXES.md`](source/docs/RL_AUDIT_AND_FIXES.md) | The RL audit of the October upgrade, its fixes and results |
| [`EVALUATION_PROTOCOL.md`](source/docs/EVALUATION_PROTOCOL.md) | The predeclared evaluation protocol of the October upgrade |
| [`SYNTHETIC_POPULATION_EXPERIMENT.md`](source/docs/SYNTHETIC_POPULATION_EXPERIMENT.md) | Experimental training on a broad synthetic learner population |
| [`ACCEPTANCE_MATRIX.md`](source/docs/ACCEPTANCE_MATRIX.md), [`TASK_LEDGER.md`](source/docs/TASK_LEDGER.md), [`IMPLEMENTATION_SUMMARY.md`](source/docs/IMPLEMENTATION_SUMMARY.md) | Records of the October 2026 final-submission pass |
| [`DEMO.md`](source/docs/DEMO.md) | A reproducible demo script |

## Honesty notes (please read before quoting any number from this repo)

- **Everything is simulated.** Policies are trained and evaluated in
  simulators. The child-start study uses real, anonymised children's
  handwriting measurements only as starting values; the learning dynamics,
  the reward and 7 of the 12 start values are assumptions.
- **The quality score is an engineering proxy**, not a clinical measure. It is
  computed in `source/backend/app/scoring/handwriting_quality.py`
  (`compute_handwriting_score`) from a shape-similarity term multiplied by
  structural checks, and is not validated against therapist ratings.
- **Fatigue, engagement and frustration are heuristics** built from session
  behaviour (retries, pauses, quality changes); no sensor measures a child's
  state directly. The rules are in
  `source/backend/app/config.py::SessionDynamicsConfig`.
- **Passing the behavioural gate does not make a policy safe.** It shows that
  the tested failures are absent. The paper's wider post hoc probes found that
  passing the gate's single struggling-writer state does not generalise
  ([`paper/post_hoc/`](paper/post_hoc/)).
- **Feature-extraction tests check engineering properties** (repeatability,
  robustness to noise, scale and resampling, numerical stability), not clinical
  accuracy.

## Repository layout

```
Dysgraphia-tutor/
├── source/
│   ├── backend/
│   │   ├── app/
│   │   │   ├── config.py                  # all tunable settings, in one place
│   │   │   ├── preprocessing/             # stroke cleaning and resampling
│   │   │   ├── features/                  # static (DTW/shape) and dynamic (kinematic) features
│   │   │   ├── scoring/                   # handwriting quality score
│   │   │   ├── state/                     # 12-D state and per-session context
│   │   │   ├── rl_integration/            # policy service, behavioural gate,
│   │   │   │                              #   pedagogical layer, rule-based tutor
│   │   │   ├── safety/                    # safety layer
│   │   │   ├── interventions/             # action -> next exercise / instruction
│   │   │   ├── mastery/                   # per-letter mastery tracking
│   │   │   ├── synthetic/                 # handwriting perturbations for tests
│   │   │   ├── exercises.py, letter_templates.py
│   │   │   ├── dysgraphia_rl_bridge.py    # connects to source/dysgraphia_rl/
│   │   │   ├── storage.py                 # SQLite attempt log
│   │   │   ├── schemas.py, api/           # REST models and routes
│   │   │   └── main.py                    # FastAPI entry point
│   │   ├── tests/
│   │   └── requirements.txt
│   ├── tablet_app/                        # Flutter client (lib/, test/, integration_test/, android/, web/)
│   ├── dysgraphia_rl/                     # tutor simulator, agent, deployed checkpoint
│   └── docs/
├── childstart_rl/                         # child-start study (paper)
├── paper/post_hoc/                        # post hoc analyses (paper)
├── docs/                                  # evaluator guide, Q&A, accessibility
├── CHANGELOG.md, INSTALL.md, INTEGRATION_NOTES.md
├── test_integration.py
└── README.md
```

## Setup and running

Full instructions, including the Android build and the guided demo, are in
[`INSTALL.md`](INSTALL.md). In short:

```bash
# Backend (Python 3.10-3.12, CPU is enough)
cd source/backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install scikit-learn gymnasium # not yet listed in requirements.txt
uvicorn app.main:app --reload --port 8000
```

Check that the learned policy is live:

```bash
curl http://127.0.0.1:8000/health
```

Look for `"policy_mode": "dqn"` and `"behavioral_gate_passed": true`. If
`policy_mode` is `rule_based_fallback`, the gate failed and the rule-based
tutor is deciding.

```bash
# Tablet app (Flutter 3.27 or later)
cd source/tablet_app
flutter pub get
flutter run --dart-define=BACKEND_URL=http://127.0.0.1:8000
```

Use `http://10.0.2.2:8000` from the Android emulator, or the host's LAN address
from a tablet on the same network.

Endpoints:

| Method | Path | Purpose |
|---|---|---|
| POST | `/session/start` | Start a session for a child (pseudonymous ID), get the first exercise |
| POST | `/attempt/submit` | Submit one handwriting attempt (the main pipeline call) |
| POST | `/session/{id}/break_complete` | Tell the backend a suggested break was taken |
| GET  | `/session/{id}/summary` | Current session state |
| GET  | `/session/{id}/transitions` | The session's logged transitions |
| POST | `/session/{id}/end` | End a session |
| GET  | `/exercises`, `/exercise/{id}` | List or inspect exercises |
| GET  | `/health` | Liveness, policy mode, gate result and checkpoint hash |

Session state is kept in memory. Every attempt's features, state, raw,
pedagogical and final actions, decision source and reward are logged to a local
SQLite file, `source/backend/data/dysgraphia_tutor.db`, created on first run.
It holds only the sessions you create.

## Data

- No dataset is bundled. The child-start study derives its start states from a
  restricted-access dataset; those per-child tables are not in this repository
  (see the `childstart_rl/` notes above).
- Real-child data collection is disabled in the software
  ([`source/docs/DATA_GOVERNANCE.md`](source/docs/DATA_GOVERNANCE.md)).
- Exercise templates and stroke-order guides are defined in
  `source/backend/app/letter_templates.py` and `source/backend/app/exercises.py`.

## Model

- The deployed checkpoint is `source/dysgraphia_rl/checkpoints/double_dqn.pt`
  (R12-s4), with its manifest `double_dqn.json`. The checkpoint it replaced is
  kept in `checkpoints/backup_pre_R12_4/`.
- `RLConfig` in `source/backend/app/config.py` points to it; set
  `RL_CHECKPOINT_PATH` to use another file. The backend re-runs the behavioural
  gate on whatever checkpoint it loads.
- Switching checkpoints and rolling back are described in
  [`INTEGRATION_NOTES.md`](INTEGRATION_NOTES.md).

## Training

- **The paper's policies** (arms A, R12 and R12E) are trained with
  [`childstart_rl/`](childstart_rl/README.md). Its README has the commands.
- **The earlier five-profile training** uses the tutor's own simulator:
  `cd source/dysgraphia_rl` and `python scripts/train_dqn.py --help` for the
  options. Checkpoints from this route all failed the behavioural gate
  (`source/docs/DQN_DEPLOYMENT_AUDIT.md`).

## How one attempt is processed

1. The tablet captures raw strokes and calls `POST /attempt/submit` with a
   time-ordered list of points.
2. `api/deps.py` regroups the points into strokes.
3. `preprocessing/` cleans each stroke (outlier clipping, timestamp
   de-duplication, resampling).
4. `features/static_features.py` computes DTW shape similarity to the
   exercise's template, spacing, baseline alignment and other shape features.
5. `features/dynamic_features.py` computes speed, smoothness, pauses, pressure
   statistics and the retry count.
6. `scoring/handwriting_quality.py` computes the quality score, and
   `state/state_builder.py` combines the features with the session's history
   into the 12-D state.
7. `rl_integration/policy_service.py` picks an action: the Double DQN
   (greedy) if the gate passed at startup, otherwise the rule-based tutor in
   `rl_integration/intelligent_tutor.py`. An invalid state never reaches the
   network; the safe default `CONTINUE_NO_CHANGE` is used instead.
8. `rl_integration/pedagogical_layer.py` may replace the action (repeated-failure
   de-escalation, post-break progression, action diversity).
9. `safety/safety_layer.py` checks it against the session and the safety limits
   and may override it.
10. `interventions/intervention_controller.py` turns the final action into the
    next exercise or instruction, using per-letter mastery from `mastery/`.
11. The raw, pedagogical and final actions, the decision source and the reward
    are logged (`storage.py`) and returned to the tablet in one JSON response.

## Tuning

All settings are in `source/backend/app/config.py` and can also be set with
environment variables:

| Setting class | Prefix | Controls |
|---|---|---|
| `StaticFeatureConfig` | `STATICFEAT_` | DTW band, similarity scale, spacing and baseline settings |
| `DynamicFeatureConfig` | `DYNFEAT_` | Pause threshold, sampling-rate guard, expected speed |
| `QualityScoreConfig`, `HandwritingScoreConfig` | `QUALITY_`, `HWSCORE_` | The quality score |
| `SessionDynamicsConfig` | `SESSDYN_` | Fatigue, engagement and frustration heuristics |
| `RewardConfigOverride` | `REWARD_` | Reward weights at the backend |
| `SafetyConfig` | `SAFETY_` | Break, escalation, repetition and frustration limits |
| `PedagogicalLayerConfig` | `PEDAGOGICAL_` | The three pedagogical rules |
| `RLConfig` | `RL_` | Checkpoint path and policy settings |

Changing a setting does not retrain the policy. Do not weaken the behavioural
gate to let a checkpoint through.

## Testing

```bash
cd source/backend
python -m pytest -q tests

cd ../dysgraphia_rl
python -m pytest -q

cd ../tablet_app
flutter analyze
flutter test
```

```bash
# End-to-end check, with the backend running
python test_integration.py
```

Backend test files include:

| File | Covers |
|---|---|
| `test_preprocessing.py`, `test_static_features.py`, `test_dynamic_features.py` | Preprocessing and feature extraction (robustness, stability, sensitivity) |
| `test_handwriting_quality.py`, `test_quality_perturbation.py` | The quality score and its perturbation targets |
| `test_state_builder.py`, `test_sim_backend_consistency.py` | The 12-D state and its agreement with the simulator |
| `test_behavioral_gate.py`, `test_dqn_deployment.py`, `test_rl_integration.py` | The gate, the deployed checkpoint and policy loading |
| `test_pedagogical_layer.py` | The three pedagogical rules, including the 0.2.1 de-escalation fix |
| `test_safety.py`, `test_safety_rules_v2.py` | The safety layer |
| `test_intelligent_tutor.py` | The rule-based tutor |
| `test_intervention_controller.py`, `test_level4_progression.py` | Intervention mapping and same-level letter rotation |
| `test_alphabet_catalogue.py`, `test_exercise_catalogue.py`, `test_letter_templates.py` | The exercise catalogue and letter templates |
| `test_api.py`, `test_e2e_pipeline.py`, `test_live_scenarios.py`, `test_integration_audit.py` | The REST API and end-to-end scenarios |

## Known limitations

- All learning dynamics, the reward and most start values are simulated
  assumptions; how well the policy transfers to real children is unknown.
- The deployed checkpoint was selected on the same in-tutor evaluation that
  reports its results, so those results are optimistic.
- The quality score is not validated against therapist ratings, slant is below
  its perturbation target, pressure is missing on many touch screens, and
  spacing is undefined for single-stroke letters.
- 7 of the 12 state features still differ between the tutor's simulator and
  the backend.
- The tablet app has not been built or run on a physical Android tablet, and
  decision latency has not been formally benchmarked.
- Session state is in memory plus a local SQLite file: fine for a research
  prototype, not for a multi-instance deployment.

## Next steps

1. Replace each single-state gate probe with a population of states, with
   thresholds fixed in advance.
2. Run a larger, powered confirmatory study of the child-start hypotheses.
3. Replace the simulator-only reward signal with short standardised probe
   tasks that a real tutor can give.
4. Validate the quality score against therapist ratings and calibrate writing
   speed with real timing data.
5. Build and test the app on a stylus tablet, benchmark latency, and consider
   on-device inference.
6. With ethics approval and therapist supervision, pilot the tutor with the
   rule-based policy first, compare real and simulated states, and only then
   consider learned policies.
