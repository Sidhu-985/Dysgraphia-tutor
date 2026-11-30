# Evaluator guide

Written for a mixed academic panel that reads the README and screenshots first and may run the app. (The evaluator profile was not specified, so this is the assumption.)

## Five minutes, nothing to install

0. `UI_TRANSFORMATION_EVIDENCE/demo_video.mp4`: about a minute, captioned. The middle section is the app's own guided demo, which uses synthetic data and says so in a bar at the top.
1. `README.md`, first screen: what it is, the diagram, and the verified / not verified table.
2. `UI_TRANSFORMATION_EVIDENCE/montage.png`: the main screens.
3. `UI_TRANSFORMATION_EVIDENCE/screenshots/tablet_landscape_08_feedback.png`: the result state. The child's own ink is replayed against the model, with one thing that went well and one to work on. The number is labelled a practice estimate.
4. `…/tablet_landscape_21_tutor_insights_decisions.png`: the adult view. Each attempt shows what the policy proposed, what the pedagogical and safety layers did, and what the learner saw, in plain language with the raw identifier under it.
5. `UI_TRANSFORMATION_EVIDENCE/logs/protected_files_check.txt`: checksums showing the backend, RL code and checkpoint were not touched.

## Fifteen minutes, running it

1. Start the backend and the app with the four commands in the README.
2. Open `http://127.0.0.1:8000/health`. Check `policy_mode`, `behavioral_gate_passed` and `checkpoint_sha256`.
3. In the app: enter any learner code, press **Start**, choose **a**, press **Show me how**, then **Trace it**.
4. Trace the letter and press **Submit**. Compare the replay with the model.
5. Do three or four attempts. Write one badly on purpose and watch the response change.
6. Scroll to the bottom of the dashboard, **For adults**, and open **Tutor insights**. Select a step in a decision to see what it means. The state panel shows the 12 numbers the policy saw.
7. Stop the backend and press refresh in Tutor insights: the page says the server is unavailable. It does not show stale or invented values.
8. Run the tests: `flutter test` in `source/tablet_app`, `pytest -q` in `source/backend` and `source/dysgraphia_rl`.

## If the backend cannot be started

Build or open the app and choose "For evaluators: guided demo (synthetic data)" on the home screen. It needs no server. Its letter models are real; its scores and decisions are scripted and labelled as such, and the adult screen reads "Demo: no server, no policy".

## What to look for

- The app never shows a number the server did not send. "Mastered" appears only when the server reports it.
- Policy language (DQN, fallback, gate) appears only on adult surfaces.
- Nothing animates on the paper while the child writes. There are no streaks, timers, sounds or leaderboards.
