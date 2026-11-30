# Pre-registration (exploratory): R12E, context-varied start states
Written 2026-11-10, BEFORE any R12E result exists. Only a pipeline smoke test (3,000 transitions) has been run. **This is an exploratory
extension. It does not replace or modify the pre-registered R12 vs A comparison (H9, `PREREG_R12_vs_A.md`), which is unchanged.**

**Claim wording.** Starting values for REAL/PROXY slots come from real children; the session-start context values (slots 7, 8, 10) come from the
simulator's own dynamics plus a literature-anchored sign check, and are assumptions; all learning dynamics are assumed; nothing here is clinical validation.

## What is new
Arm **R12E** = R12 + evidence-based start contexts (`docs/START_STATE_DESIGN.md`, `configs/start_contexts.yaml`). Each training episode draws one FIT
child AND one of three contexts (fresh / moderate_load / heavy_load, equal weights = coverage design, not prevalence). The hidden fatigue starts from a
burn-in of the simulator's own fatigue dynamics for 0 / 8 / 15 prior trials (0 / 5 / 10 minutes at 40 s per trial, ASSUMED); frustration and engagement
get small slow competence-linked offsets. Everything else (traits, theta split, reward, agent, 150k transitions, seeds 0-9) is identical to R12.

## Evaluation sets (held-out children = val + test, 82 children x 3 contexts x 5 test-half theta draws)
`T2_s12` (constant start, as in H9), `T2_s12E` (all three contexts), `T2_s12E_fresh`, `T2_s12E_moderate_load`, `T2_s12E_heavy_load`.
Checkpoint monitoring uses VALIDATION children only (`VAL_s12`, `VAL_s12E`); the pre-registered statistics use the FINAL checkpoint of each run, not the best one.

## Hypotheses (all exploratory, one-sided, unit = training run, 10 vs 10, exact Mann-Whitney; no multiplicity correction, stated in advance)
* **E1** R12E > R12 on `T2_s12E` (does training on varied starts help on varied starts?)
* **E2** R12E is not worse than R12 on `T2_s12` by more than 0.02 (non-inferiority on the constant start; bootstrap 5th percentile of the difference > -0.02; margin as in the project's T1 non-inferiority rule)
* **E3** R12E > A on `T2_s12E`; per-context contrasts are reported descriptively
* **E4 (descriptive)** how many best-validation checkpoints per arm pass the behavioural gate G1-G6 (`tutor_integration/gate_check.py`)

## Reported whichever way they go. Known limits stated in advance
* The three contexts are a coverage design; their frequency in real sessions is unknown.
* A policy that is better on the varied-start simulator may still fail the gate or do worse in the main project's simulator; both checks are part of the package.
* All evidence is simulated. It says nothing about real-child benefit.
