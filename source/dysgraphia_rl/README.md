# dysgraphia_rl — the tutor's simulator, Double DQN agent and deployed checkpoint

**Project:** Reinforcement-Learning-Based Adaptive Handwriting Intervention
System for Children with Dysgraphia
**Team D9:** Niranjan N S, Shivanand R, Sidharth Panicker, Sidharth Sunil
**Guide:** Neetha Joseph

**All results from this package are simulated. They are not evidence of
benefit to real children.**

> **Updated for version 0.2.1 (Nov 2026).** This package began as the
> code-review build of the offline RL core. Its original results were later
> found to be flawed and are superseded (see [History](#history)). The
> checkpoint the tutor now runs was **not** trained here: it comes from the
> child-start study in [`../../childstart_rl/`](../../childstart_rl/README.md).
> The current state of the whole project is in the top-level
> [`README.md`](../../README.md) and [`CHANGELOG.md`](../../CHANGELOG.md).

## What this package does today

1. **Runtime code for the backend.** The backend imports the Double DQN
   agent (`DoubleDQNAgent`, `QNetwork`) and the 12-D state builder
   (`build_state_vector`) from here through
   `../backend/app/dysgraphia_rl_bridge.py`, so the simulator and the backend
   share one definition of the state.
2. **The deployed checkpoint.** `checkpoints/double_dqn.pt` is the policy the
   backend loads and gates at startup (details below).
3. **The tutor's own simulator.** `DysgraphiaTutorEnv` is the five-profile
   simulator used for the in-tutor evaluation of the 17 gate-passing
   checkpoints and for the paper's post hoc layer ablation
   ([`../../paper/post_hoc/`](../../paper/post_hoc/)).

## The deployed checkpoint

| Item | Value |
|---|---|
| File | `checkpoints/double_dqn.pt` |
| Manifest | `checkpoints/double_dqn.json` (source run, SHA-256, in-tutor evaluation) |
| Source run | R12_4: arm R12, seed 4, best-validation checkpoint ("R12-s4" in the paper) |
| Trained in | the child-start simulator, [`../../childstart_rl/`](../../childstart_rl/README.md); byte-identical to `childstart_rl/exports/childstart_R12_4_best.pt` |
| SHA-256 | `411b7d07da82322d98866c5d912c40d1c856d281856da4cdb05605426fb505cf` |
| Network | 12 → 128 → 64 → 10 ReLU MLP |
| Behavioural gate | passed (the backend re-runs it every time it starts) |
| In-tutor evaluation, raw network (200 episodes, `DysgraphiaTutorEnv`) | quality gain +0.057, return 25.31; rule-based tutor −0.121 / 5.00; do-nothing −0.241 / −8.68 |
| Previous checkpoint | `checkpoints/backup_pre_R12_4/double_dqn_legacy_2026-11-08.pt`, the checkpoint deployed before R12_4, kept for rollback. It failed the gate in the 8 Nov audit, so restoring it puts the backend in rule-based fallback |

R12_4 was selected on this same in-tutor evaluation, so its figures are an
optimistic estimate. How it was chosen, the post hoc ablation of the rule
layers, and rollback are in [`../../INTEGRATION_NOTES.md`](../../INTEGRATION_NOTES.md).

## What is in this package

| Path | What it is |
|---|---|
| `envs/dysgraphia_tutor_env.py` | `DysgraphiaTutorEnv` (Gymnasium): five hand-authored learner profiles, 12-D state, 10 actions, reward versions v1–v3, break cap |
| `agents/double_dqn_agent.py` | `DoubleDQNAgent` and `QNetwork` (12 → 128 → 64 → 10), Double DQN update, save/load |
| `agents/replay_buffer.py` | Proportional prioritised experience replay with importance-sampling weights |
| `agents/baselines.py` | Baselines: random, rule-based, contextual bandit, always-break, do-nothing |
| `utils/state_utils.py` | State normalisation, `build_state_vector`, range validation |
| `utils/reward_utils.py` | `RewardWeights`, `compute_reward`, the unnecessary-break penalty and `audit_action_distribution` (reward-hacking audit) |
| `scripts/train_dqn.py`, `scripts/train_all_seeds.py` | Training in `DysgraphiaTutorEnv` (one run, or one run per seed) |
| `scripts/evaluate_baselines.py` | Multi-seed evaluation against the baselines on paired episode seeds |
| `scripts/action_breakdown.py`, `scripts/analyze_policy_by_profile.py` | Proposed versus executed actions, and actions by learner profile |
| `scripts/deployment/` | Gate checks (`gate_one.py`, `gate_all_checkpoints.py`) and the November deployment-candidate ladder (`train_candidates.py`, `run_ladder.sh`, `train_synthetic_population_candidate.py`). Run these from `source/backend/` so the backend's gate is importable |
| `tests/` | `test_core.py`, `test_extra.py`, `test_reward_v2.py`, `test_synthetic_population.py` |
| `checkpoints/` | The deployed checkpoint, its manifest and the pre-R12_4 backup |

## The simulator

- **Learners.** Five hand-authored profiles: `fast_improver`,
  `slow_improver`, `fatigue_prone`, `spacing_struggler` and `unstable_stroke`.
  Their parameters are not derived from real data (see the `LearnerProfile`
  docstring).
- **State and actions.** The same 12-D state and 10 actions as the backend.
  `observation_version="v2"` uses the encodings fixed to match the backend
  ([`../docs/STATE_SCHEMA.md`](../docs/STATE_SCHEMA.md)); 7 of the 12 features
  still differ in distribution from the backend's.
- **Reward.** `reward_version` selects the formula. `v1` is the original
  per-step formula, kept only to reproduce its defect; `v2` scores quality
  against the learner's starting level and penalises unnecessary breaks; `v3`
  (the constructor default) is `v2` except that a break step earns only the
  break penalty. All three reward *observed* quality, which an easier task can
  raise without any learning; this is why the child-start study used a
  fixed-reference-task reward instead.
- **Break cap.** At most `max_consecutive_breaks` (default 1) breaks run back
  to back; a further requested break runs as `CONTINUE_NO_CHANGE`, and
  `info` records both the requested and the executed action.
- **Settings used for the paper's in-tutor evaluation and ablation:**
  `reward_version="v3"`, `max_consecutive_breaks=1`,
  `break_fatigue_threshold=0.5`, `observation_version="v2"`, episode seeds
  `100000 + episode`.

## Running it

```bash
cd source/dysgraphia_rl
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # Python 3.10-3.12, CPU is enough

python -m pytest -q tests          # this package's tests

python scripts/train_dqn.py --help         # training options
python scripts/evaluate_baselines.py --help
```

**Careful:** by default `scripts/train_dqn.py` saves to
`checkpoints/double_dqn.pt`, which **overwrites the deployed checkpoint**.
Always pass `--checkpoint` with another path, for example
`--checkpoint checkpoints/my_run.pt`. (If it is overwritten, restore it from
`childstart_rl/exports/childstart_R12_4_best.pt`.) Any checkpoint the backend
loads is gated again at startup.

The backend's own environment already includes this package's dependencies,
so one environment can serve both.

## History

- **Code-review build (before the October 2026 upgrade).** The first version of this package
  trained a Double DQN on the five profiles and reported it beating the
  baselines by 2–2.5×. An audit found the result was flawed: the original
  reward let an "always suggest a break" policy score 49.25 per episode with
  zero quality gain, the shipped DQN chose `SUGGEST_BREAK` about 45% of the
  time, and the comparison had left out always-break and do-nothing
  baselines. Those results are superseded. A training-loop bug was also fixed
  then: the fatigue cut-off now sets `terminated` (not `truncated`), so true
  terminal states are no longer bootstrapped.
- **October 2026 upgrade.** Reward versions v2 and v3, the break cap, the
  always-break and do-nothing baselines, the reward-hacking audit and a
  predeclared multi-seed evaluation
  ([`../docs/RL_AUDIT_AND_FIXES.md`](../docs/RL_AUDIT_AND_FIXES.md),
  [`../docs/EVALUATION_PROTOCOL.md`](../docs/EVALUATION_PROTOCOL.md)).
- **November 2026 deployment audit.** None of the 18 checkpoints trained in
  this simulator with the observed-quality reward, and none of the 15
  candidates from the predeclared ladder, passed the behavioural gate
  ([`../docs/DQN_DEPLOYMENT_AUDIT.md`](../docs/DQN_DEPLOYMENT_AUDIT.md),
  [`../docs/DQN_DEPLOYMENT_CANDIDATE_PROTOCOL.md`](../docs/DQN_DEPLOYMENT_CANDIDATE_PROTOCOL.md)).
  The deployed policy therefore comes from the child-start study instead.

The earlier rounds' result files and extra checkpoints (`results/`,
`checkpoints/seeds/`, `checkpoints/deployment_candidates/`) and the
code-review documents the old README referred to (`DESIGN_TO_CODE_MAPPING.md`,
`CODE_REVIEW_GUIDE.md` and others) are not in this repository. Scripts that
write results create `results/` when they run.

## Limitations

- Everything here is simulated, with five hand-authored learner profiles.
- The quality signal in this simulator can be raised by easier tasks, so
  quality gains measured here partly reward easier practice.
- The deployed checkpoint was selected on the in-tutor evaluation that reports
  it.
- Passing the behavioural gate shows that the tested failures are absent, not
  that a policy is safe.
