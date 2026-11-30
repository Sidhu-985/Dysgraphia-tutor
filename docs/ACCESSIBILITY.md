# Accessibility statement

Scope: the Flutter tablet app in `source/tablet_app`. Each line names the test that backs it. Tests are in `source/tablet_app/test/`.

| Commitment | How it is checked |
|---|---|
| Text contrast 4.5:1 or better; graphics 3:1 or better | `product_v3_test.dart`, design-token contrast tests over every pairing in use |
| Touch targets 64 dp for the child's controls | `premium_polish_test.dart`, `redesign_test.dart` size checks |
| State is never shown by colour alone | badges and tiles carry an icon and words; semantics-label tests in `product_v3_test.dart` and `alphabet_test.dart` |
| No overflow at 1.3x and 1.6x text | `premium_polish_test.dart`, "larger text" group |
| Reduced motion makes animation instant | `product_v3_test.dart` and `redesign_test.dart` reduced-motion tests |
| Tutor insights dark view meets the same contrast rules | `product_v3_test.dart`, "Tutor insights dark view" |
| Keyboard focus is visible | `product_v3_test.dart`, "Keyboard focus" |
| Screen-reader labels on the writing area, scores and charts | semantics tests in `alphabet_test.dart` and `product_v3_test.dart` |
| Nothing animates on the paper while writing; no timers, streaks or sound | by construction; see `DESIGN_SYSTEM.md`, Motion |

Not done: testing with screen-reader users or children with motor difficulties; a switch-access review; an independent audit. Lexend is used for child-facing text for its legibility, with no claim that it treats or helps dysgraphia.
