# Evidence-based session-start contexts (slots 7, 8, 10): design, evidence and limits

**Question asked.** The 12-D start table used the same constants for fatigue (0.03 as observed), engagement (0.70) and frustration (0.05) for every child.
Could those be varied in a way that is explainable, not LLM-guessed, so the agent sees a wider range of starts?

**Short answer.** Partly. The idea is sound for *some* slots and *not* for others, and where it is sound the evidence supports only a *small, coarse* variation.

## Slot-by-slot decision
| slot | varied? | why |
|---|---|---|
| 7 fatigue_proxy | **Yes, by context** | The simulator already has a fatigue process (f0 x exp(g_pa PA) x (1 + 0.5 (1 - P(success))) per trial). A child who has already written for N minutes starts with the fatigue that process accumulates, for that child's own traits and measured competence. Anchor: Parush et al. 1998 (fatigue effect after 10 consecutive minutes of writing; poor writers lower in both conditions). |
| 8 engagement | **Yes, small, by competence** | Direction only: better writers report better efficacy/enjoyment (Engel-Yeger 2009; Pekrun et al. 2017 enjoyment-achievement r about +.2 to +.45). Size: rho 0.26 x one failed-trial jump (about 0.08) x z-score of the child's measured competence. Range actually produced: 0.65-0.75. |
| 10 frustration | **Yes, small, by competence** | Same logic; anxiety-achievement r about -0.4 used as the closest measured negative affect. Range actually produced: 0.00-0.13. |
| 2 spacing, 3 baseline | No | Slot 2 has no validated measure; slot 3 duplicates slot 0 in the simulator. |
| 6 retry_count, 9 improvement_trend | No | Structurally 0 at the start of a tutor session (no previous attempts in the session). Varying them would invent history. |
| 0, 1, 4, 5, 11 | Unchanged | Real or proxy values from the children. |

## What was tried and rejected
First prototype: let the simulator's failure-to-frustration rule run during the prior writing. It pushed weak writers to frustration of about 1.0
and made frustration a near-perfect function of competence (Spearman about -0.99), far from the roughly -0.4 in the literature. That rule models failing *tutor tasks*;
applying it to unaided classroom writing over-states it. So prior writing now accrues **fatigue only**; affect gets only the small literature-sized offset.
Time of day was considered and not used: the one child study found in the search (Bettencourt et al. 2024) shows effects on a few tasks only.

## Why this is not "an LLM varied the numbers"
Every value is produced by a deterministic procedure with no random draws: (1) the simulator's own dynamics, (2) the child's measured traits and slot-0 competence,
(3) a small number of literature anchors, each labelled in `configs/start_contexts.yaml`, (4) explicit ASSUMPTIONS with sensitivity ranges
(trial length 20/40/80 s; load scale x0.5/x1/x2; affect size x0.5/x1/x2). Same inputs and config give byte-identical output (tested). Only the training half of the dynamics sets is used.
The method is structured domain randomisation (Tobin et al. 2017): vary the nuisance conditions of the start so the real session looks like one more variation.

## What this does NOT claim
* The context *frequencies* are unknown (equal weights = coverage design).
* The fatigue values are population-average assumptions given a child's traits, not measurements of any child. Nothing here measures a child's real fatigue or mood.
* The affect offsets are by construction a monotone function of competence (Spearman +-1 is not evidence of fit); only the sign is checked against the literature.
* Citation C20 (share of the school day spent handwriting) is from a secondary summary; confirm in the original before formal citation.
* All of it is in-simulator. Use the real session logs from the pilot to replace these assumptions as soon as they exist.

## Reproduce
`python scripts/build_start_contexts.py` writes `data/state12_table_contexts.csv` (per-child, PRIVATE) and `outputs/start_contexts_validation.json` (aggregates only).
Sensitivity (mean fatigue_proxy by context): see the JSON, key `sensitivity_mean_fatigue_proxy_by_context`.
