# Changelog

## 0.2.1 (post-review fix, 2026-11-26)

- Pedagogical layer: the repeated-failure de-escalation rule no longer fires when the learner is already at the lowest level of the current track. There a decrease kept the same exercise, so the rule only replaced the policy's own action (often a hint or tracing mode) with a no-op. Found by a post hoc layer ablation in the tutor simulator, where 1,539 of 1,550 de-escalation overrides for R12_4 happened at the easiest level. New helper `_can_decrease` in `backend/app/rl_integration/pedagogical_layer.py`; three new tests in `backend/tests/test_pedagogical_layer.py`.
- Backend suite after the change: 688 passed, 2 failed. Both failures are unrelated to this change. `test_original_checkpoint_is_rejected_and_fallback_serves` needs `checkpoints/legacy/double_dqn_v1_original.pt`, which is not in this package. `test_flutter_fixture_matches_the_api` is an exercise-catalogue fixture mismatch.

## 0.2.0 (panel-ready round)

Tags: `baseline-final` is the state before this round.

### Phase 1, first minute
- Home hero with a live product preview drawn from bundled stroke data, a four-step "how it works" rail and proof chips.
- Result state fills the instrument: the child's ink replayed against the model, a plain reading of the score, "went well" and "keep working on".
- Clear, Undo and Retry grouped as one tool cluster; Submit is the only primary action.
- Brand mark and a single pen-stroke illustration style; empty states use it.

### Phase 2, depth
- Dashboard: adult status moved to a "For adults" section; a 26-mark practised strip replaces the flat bar; skeleton while loading; visible keyboard focus ring.
- Letter page: eased demonstration with a pen nib and a Slow option.
- Tutor insights rebuilt: provenance banner from the checkpoint note; left-to-right decision pipeline with kept / changed states; plain-language glossary for all 10 actions, the gate probes and the 12 state features, each with its raw identifier; gate probe results and the low-fatigue action spread; offline evaluation labelled as simulation; one scroll view.
- Charts mark the best attempt and state it in a sentence. The session wrap-up follows what happened; a break-heavy session is described as good pacing.

### Phase 3, hardening
- Characterization tests for capture, recorded on the unchanged canvas (`test/canvas_characterization_test.dart`).
- Fix: a rejected palm no longer sets `pointer_kind` to `unknown` or starts the attempt clock.
- Canvas efficiency: `HandwritingPainter` in its own file; ink in an `InkModel` that repaints the canvas layer directly, so a pointer move no longer rebuilds widgets or copies the stroke; `RepaintBoundary`; cached guide fit; precise `shouldRepaint`; hint and demonstration through `repaint:`.
- Ink quality, drawing only: midpoint quadratic Bezier smoothing; width follows pressure when every point of the stroke has real pressure. Submitted points are the raw captured points (recordings identical before and after).
- Android and web folders: `INTERNET` in the main manifest, plain http in debug builds only, app name, original icon, orientations. Not built on a device here.
- One app version (0.2.0; the `client_version` string sent is unchanged). Unused `provider` removed. SDK constraint `>=3.8.0`. `flutter_lints` 6 with strict casts, inference and raw types, `unawaited_futures`, `use_build_context_synchronously`. HTTP client closed on dispose. Finish disabled while an attempt is being sent.
- Uncaught errors: `runZonedGuarded`, `FlutterError.onError` and `PlatformDispatcher.onError` feed a calm notice for the adult; a failed widget shows a plain panel, not a red box.
- Tests: golden images of Home, Tutor insights and My progress at 1280x800 and 800x1280; an `integration_test` smoke journey with a widget-test twin.
- Formatting: raising the SDK constraint moved `dart format` to the current Dart style, so this round's diff includes a mechanical reformat of `lib/` and `test/`.

### Phase 4, proof
- Evaluator demo mode: in-memory scripted backend, separate journal, guided tour, permanent "Demo, synthetic data" bar; adult screens say "Demo: no server, no policy". A test proves it makes no request to the real API and leaves the real journal empty.
- Screenshots regenerated at four sizes; montage; before/after strip; demo video.
- README front page, evaluator guide and Q&A, accessibility statement; older documents carry dated status notes where they are superseded.

### Added after the first panel-ready build
- My progress: "Mastered, by group" with one ring per letter group (small, capital). A ring counts only letters the server reported as mastered in this run; practised counts sit beside it; words and shapes get a count and no ring.
- Tutor insights: a light / dark switch in the app bar, for this adult screen only. Both palettes are contrast-tested. The light view is pixel-identical to before apart from the new button.

### Not done
- A build or run on a physical Android tablet (no Android SDK or device available).
- A measurable frame-pacing gain: see `UI_TRANSFORMATION_EVIDENCE/logs/frame_pacing_ab.txt`. In headless, software-rendered Chromium the before and after figures are the same within noise.
