# 12-D observation: what the code uses, and the source of each slot (child-start study)

## 1. The 12 slots used by the current environment
The environment (`src/dgpop/sim/families.py`, `OBS_NAMES`, `_obs_vec`) uses the **canonical ordering of the original project code** (the original env docstring: "State vector s_t in R^12 -- CANONICAL ORDERING ... shared verbatim with utils/state_utils.py:STATE_FEATURE_NAMES"). The design PDF was not available in the connected folder, so I could not compare it line by line; where it lists a different set, **the code uses the set below**, and so does everything in Child-start study.

| slot | name | original meaning (original code) | how the current simulator computes it each step |
|---|---|---|---|
| 0 | prev_score | previous trial's handwriting-quality score [0,1] | observed quality q = clip(0.1 + 0.85 P(success) + N(0, sd_q)) of the last trial |
| 1 | stroke_similarity | DTW shape similarity to template [0,1] | clip(q + N(0, 0.05)) |
| 2 | spacing_accuracy | letter/word spacing consistency [0,1] | constant 0.5 (the spacing proxy failed Phase 1 validation) |
| 3 | baseline_alignment | strokes on the writing line [0,1] | clip(q + N(0, 0.08)) (the baseline proxy failed validation) |
| 4 | writing_speed | normalised speed, 1.0 = age-appropriate [0,2] | clip(1.2 - 0.4 P(success) + 0.3 F + N(0, 0.08), 0.3, 2.0) (ASSUMED form) |
| 5 | pressure_variance | stylus pressure variability [0,1] | clip(0.5 - 0.3 P(success) + 0.2 F + N(0, 0.05)) (ASSUMED form) |
| 6 | retry_count | retries on the current trial [0,1] | min(consecutive failures, 5) / 5 |
| 7 | fatigue_proxy | accumulated fatigue [0,1] | clip(0.6 (F + child bias + noise) + 0.4 t/T) |
| 8 | engagement | engagement proxy [0,1] | clip(E + child bias + noise) |
| 9 | improvement_trend | rolling improvement [-1,1] | mean of the last 5 differences of q (0 before t = 2) |
| 10 | frustration | frustration proxy [0,1] | clip(Fr + noise) |
| 11 | consistency | cross-attempt consistency [0,1] | 1 - SD of the last 5 q (0.5 at t = 0) |
F, E, Fr = hidden latent fatigue, engagement, frustration; P(success) depends on hidden skill and task difficulty.

## 2. Slot-to-source decision (only features that passed the earlier rules)
Phase 1 rules: five proxies were tested against expert ratings (pre-registered, FIT split). **line_dev_gm, peak_height_cv_gm, peak_spacing_cv_gm SURVIVED** (Spearman with the expert element rating -0.43, -0.56, -0.59; Holm p < 1e-8). **baseline_dev_text and gap_rcv_text were DROPPED** and are not rescued. Speed and pressure features passed the outcome-blind generator screen and are direct measurements; pause features passed the screen but have no rating target ("not validated, only descriptive").

| slot | decision | source and formula (FIT-only normalisation) |
|---|---|---|
| 0 prev_score | **REAL** | expert rating of the graphomotor elements, the Phase 1 target `osc_elements` = mean of `element_{speed,precision}_{zz,ul,ll,r,cl}_sum` (0-7, higher = better). Value = empirical CDF of the FIT children's ratings (mid-rank), so 0-1, higher = better. Caveat: raters scored the same recordings, and the rating scale is not the simulator's quality scale. |
| 1 stroke_similarity | **PROXY** | from `line_dev_gm` (validated, rho -0.43): 1 - FIT-ECDF(z line_dev_gm). z = age-referenced score against FIT typical children (Phase 1/2 reference). Higher = closer to the template line. Not a DTW shape similarity. |
| 2 spacing_accuracy | **ASSUMED** | spacing proxy FAILED; environment value 0.5 kept |
| 3 baseline_alignment | **ASSUMED** | baseline proxy FAILED; simulated by the environment as before |
| 4 writing_speed | **REAL** | `speed_gm` (raw, measured) / median `speed_gm` of FIT typical children in the same grade, clipped to [0, 2]. 1.0 = grade-typical. Caveat: the simulator's own speed signal (used after the first step) is an assumed function in which higher values accompany fatigue and failure; the real value is the measured speed ratio. |
| 5 pressure_variance | **REAL** | `pressure_cv_gm` (measured coefficient of variation of pen pressure): FIT-ECDF(z pressure_cv_gm), 0-1. |
| 6 retry_count | **ASSUMED** | no data; environment start value 0 |
| 7 fatigue_proxy | **ASSUMED** | no validated fatigue measure (pause features are unvalidated and measure hesitation, not accumulated fatigue; they already enter the dynamics through the PA trait); environment start value |
| 8 engagement | **ASSUMED** | no data; environment start value |
| 9 improvement_trend | **ASSUMED** | single-session data; environment start value 0 |
| 10 frustration | **ASSUMED** | no data; environment start value |
| 11 consistency | **PROXY** | from `peak_height_cv_gm` and `peak_spacing_cv_gm` (validated, rho -0.56 / -0.59; repetition-to-repetition variability of repeated elements): 1 - FIT-ECDF(mean of their z-scores). Higher = more consistent. |

**Count: 3 REAL (0, 4, 5), 2 PROXY (1, 11), 7 ASSUMED (2, 3, 6, 7, 8, 9, 10).**

Missing data rule: a child missing an input feature gets the FIT-split median of that slot and a `missing_<slot>` flag in the table (flags are not given to the agent). The diagnosis group is never a column of the state table and is never given to the agent; it is kept only in a separate analysis file that is not packaged.

Starting values for REAL/PROXY slots come from real children; all other slots and all learning dynamics are assumed; nothing here is clinical validation.
