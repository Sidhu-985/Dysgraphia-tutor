# Likely questions

**Has this been tested with children?**
No. The policy was trained and evaluated in simulation. The checkpoint manifest says so, and the app repeats it at the top of Tutor insights and on the home screen.

**How do you know the learned policy is safe to run?**
Three mechanisms, all in `source/backend`. A behavioural gate (`app/rl_integration/behavioral_gate.py`) probes the checkpoint at start-up with reference learners and refuses it if, for example, it asks a fresh writer to take a break or makes the task harder for a struggling one; the rule-based fallback then decides and `/health` reports why. A pedagogical layer can replace a proposal. A safety layer checks every decision last. Tutor insights shows all three per attempt.

**What does the gate report for this checkpoint?**
See live `/health` under `behavioral_gate_details`. For R12_4 it reports a break rate of 0.15 over 300 low-fatigue states, against a limit of 0.25.

**What is the score?**
A 0 to 100 shape-match estimate from the backend, with a breakdown (shape, stroke count, proportions, curves, direction, baseline, and pressure when the device reports it). It is not a clinical measure, and the app labels it "practice score".

**Does the app use the simulator's "fatigue" as a fact about the child?**
No. Fatigue, engagement and frustration are heuristics. They are shown only to adults and are marked "proxy".

**Did the interface work change the model or the server?**
No. `UI_TRANSFORMATION_EVIDENCE/logs/protected_files_check.txt` compares SHA-256 checksums of every file under `source/backend`, `source/dysgraphia_rl` and `test_integration.py` with the baseline.

**Did the interface work change what the tablet sends?**
One documented fix. Before, a palm resting on the screen that the canvas correctly rejected still set `pointer_kind` to `unknown` and started the attempt clock early. Now it does neither. `test/canvas_characterization_test.dart` records the submitted points for seven scripted input sequences; six are byte-identical before and after, and the seventh differs only in `pointer_kind` and a constant shift of `t`.

**Did the canvas refactor change what is captured?**
No. The refactor changed how ink is drawn and when the canvas repaints. The seven recordings in `test/fixtures/canvas_characterization.json` are identical before and after it. Smoothing and pressure-based width exist only in the drawn path (`lib/widgets/handwriting_painter.dart`); the submitted points are the raw ones.

**Is the demo real?**
The guided demo is not. It is labelled "Demo, synthetic data" on every screen, its scores are a fixed script (72, 88, 93) whatever is drawn, and no policy runs. It exists so the flow can be seen without a server. `test/demo_mode_test.dart` checks that it never calls the real API or touches the learner record. Everything in `UI_TRANSFORMATION_EVIDENCE/screenshots/` was taken against the live server, not the demo.

**Is it faster after the refactor?**
Not measurably in the environment available. A headless-browser probe gives the same frame figures before and after, within noise. The refactor removes work that is known to be wasteful (a widget rebuild and a stroke copy per pointer move), but the benefit on a tablet is unverified.

**Is it accessible?**
See `docs/ACCESSIBILITY.md`. Contrast, target size, text scaling and reduced motion are covered by automated tests. It has not been tested with assistive-technology users.

**Where is the data stored?**
The server keeps sessions in memory. The tablet stores nothing. The app makes no "offline" or "cloud-free" claim: it needs the server.

**What would you do next?**
A supervised pilot with an occupational therapist; a physical-tablet stylus test; canvas rendering optimisation; persistent, consented progress records.
