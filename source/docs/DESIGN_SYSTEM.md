# Dysgraphia Tutor design system

Everything here lives in `source/tablet_app/lib/theme/app_theme.dart` (tokens) and `source/tablet_app/lib/widgets/` (components). Screens should use these rather than their own colours, sizes or one-off widgets.

## Identity

- **Structure:** midnight navy.
- **Actions:** royal blue.
- **Learning** (demonstrations, tracing mode): teal.
- **Second accent:** indigo.
- **Page:** warm off-white.
- **Signature surface:** `AppHeroBand`, a navy band with a quiet brand glow and faint four-line writing paper. It is used on header regions only.
- **Letters being taught** are never set in a font. `LetterGlyph` draws them from the backend's own stroke data, so tiles, cards and previews always show the exact model the learner traces.
- **The writing surface** is plain white. Nothing decorative is placed behind or over it.

## Colour (`AppColors`)

| Role | Token | Hex | Use |
|---|---|---|---|
| Structure | `navy` | `#14243A` | app bars, hero, selected tab |
| Action | `primary` | `#4169E1` | primary buttons, selection, charts (white text 4.85:1) |
| Action text on tints | `primaryDeep` | `#2F55D4` | info badges |
| Second accent | `indigo` / `indigoDeep` | `#6B72D9` / `#5158C4` | graphics, stroke 2 |
| Learning fill | `brandTeal` | `#21A99A` | graphics on navy, rings |
| Learning text/controls | `secondary` | `#0D746B` | "Show me how", mode tags, current step |
| Page / paper / well | `bg` / `paper` / `softBlue` | `#F8F9FC` / `#FFFFFF` / `#EFF4FB` | |
| Success | `success` / `successInk` / `successSoft` | `#269B72` / `#1B7556` / `#E3F4EC` | icon / text / tint |
| Warning | `warning` / `warningInk` / `warningSoft` | `#E6A23C` / `#8A5A0B` / `#FDF3E1` | fill / text / tint |
| Error | `coral` / `errorInk` / `errorSoft` | `#E77979` / `#B3373B` / `#FCECEC` | fill / text / tint |
| Text | `ink` / `inkMuted` | `#0F1B2D` / `#4A5A72` | |
| Outline / hairline | `border` / `hairline` | `#7A8AA5` / `#DCE3EE` | controls (3:1 or better) / dividers |

**Accessibility rule.** The palette's teal, success, warning and coral do not reach 4.5:1 with white (2.9, 3.5, 2.2 and 2.8). They are therefore fills and graphics only: on navy, or with dark text. Text and white-on-colour controls use the `Ink` / `Deep` / `secondary` variants. `test/product_v3_test.dart` checks every pairing in use (text at 4.5:1 or better, graphics at 3:1 or better) and guards the "fills only" rule.

State is never shown by colour alone. Every status has an icon and words (`AppBadge`, tile state icons, banners).

## Typography

| Family | Use | Files |
|---|---|---|
| **Lexend** (OFL) | all child-facing text | `assets/fonts/Lexend-{400..800}.ttf` |
| **Inter** (OFL) | adult surfaces (Tutor insights) | `assets/fonts/Inter-{400..700}.ttf` |

Roles (`AppType`, on top of the Material text theme):

| Role | Style |
|---|---|
| `hero(context, wide:)` | 46 wide / 36 narrow, 700 |
| `display` | 32 / 700 |
| `pageTitle` | 28 / 700 |
| `section` | 24 / 600 |
| `subheading` | 20 / 600 |
| `body` | 18 / 1.55 |
| `supporting` | 16, muted |
| `label` | 13 / 600, tracked |
| `metric` | 34 / 700, tabular figures |
| `instruction` | 23 / 700 |
| `adultTitle`, `adultBody`, `adultMuted`, `adultLabel`, `adultMono` | Inter |

Body text is never below 16. Notes for adults only may be 15.

## Tokens

- **Spacing** `AppSpacing`: 4 / 8 / 16 / 24 / 32 / 48. `touchTarget` is 64. `gutter(width)` gives 16 on phones and 24 otherwise.
- **Radius** `AppRadii`: 12 / 16 / 20 / 24 / 28.
- **Elevation** `AppShadows`: three levels, each two navy-tinted layers: `resting` (cards; `card` is an alias), `raised` (hover, the product preview) and `overlay` (dialogs, the result state). Borders are 1 to 1.5 px `hairline`.
- **Icon sizes** `AppIconSize`: 20 / 24 / 32 / 48.
- **Breakpoints** `AppLayout`: `compact` below 600, `wideBreakpoint` 860 (two columns start), `large` 1280. `maxContentWidth` is 1180.
- **Motion** `AppMotion`:
  - `fast` 150 ms, `medium` 250 ms, `slow` 400 ms, `reveal` 700 ms.
  - Curves: `curve` (ease-out cubic) and `emphasized`.
  - Every animation calls `AppMotion.duration(context, d)`, which returns zero when the platform asks for reduced motion.

## Components

| Component | File | Purpose |
|---|---|---|
| Primary / secondary / text buttons | theme | royal filled; neutral-outline with dark text; text |
| `AppBarActionButton` | `app_components.dart` | white actions on navy bars |
| `AppPanel`, `AppSectionHeader`, `AppEyebrow` | `app_components.dart` | cards, section titles, small caps labels |
| `AppStatusBanner`, `AppLoadingState`, `AppEmptyState`, `AppSkeleton` | `app_components.dart`, `app_data_viz.dart` | error / info / success, loading, empty, skeleton |
| `AppTag`, `AppBadge` | `app_components.dart`, `app_data_viz.dart` | mode tags, status badges (icon and words) |
| `AppStatTile`, `AppStatRow` | `app_components.dart` | metric cards |
| `ScoreDial`, `ComponentBar`, `ProgressRing`, `ScoreChart` | `app_data_viz.dart`, `score_chart.dart` | data display (real values only) |
| `AppSuccessCheck` | `app_data_viz.dart` | completion animation |
| `AppStepIndicator` | `app_components.dart` | the five practice steps |
| `AppHeroBand`, `AppPressable` | `app_components.dart` | signature header surface; press feedback |
| `LetterGlyph`, `LetterTile`, `LetterGuide` | `letter_glyph.dart`, `alphabet_section.dart`, `letter_guide.dart` | letters from stroke data; selector tile; demonstration |
| `RecentActivityList`, `JournalHighlights`, `JournalStats` | `journal_widgets.dart` | views over this run's real activity |
| `AppLogoMark`, `AppWordmark`, `AppStrokeMotif`, `ProductPreview` | `brand.dart` | brand mark; the one illustration style (a pen stroke); the home preview, drawn from bundled real stroke data |
| `AttemptReplay` | `attempt_replay.dart` | the learner's ink against the model, with Both / Mine / Model views |
| Tool cluster | `session_controls.dart` | Clear, Undo and Retry as one segmented control; Submit stays the only primary |
| Practised strip | `alphabet_section.dart` | one mark per letter: not yet, practised, mastered (height changes as well as colour) |
| `PolicyGlossary` | `models/policy_glossary.dart` | plain-language readings of actions, gate probes and state features, for adult surfaces |

**Adult dark view.** `InsightsPalette` (in `tutor_insights_screen.dart`) has a `light` set, which is the app's normal tokens, and a `night` set used only when the adult switches Tutor insights to dark. Child-facing screens have no dark mode. Text pairings in both sets are 4.5:1 or better and bars are 3:1 or better against their track (`product_v3_test.dart`, "Tutor insights dark view"). Status badges take the dark tints through `InsightsPalette.badge(tone)`; the "For adults" pill on the navy bar is unchanged.

**Group mastery rings.** `GroupMasteryRings` on My progress: a `ProgressRing` per letter group showing mastered of 26, with the count in the centre and in words beside it.

**Ink.** The canvas draws the learner's strokes as smooth curves (a quadratic Bezier through each captured point, ending on the midpoints). When every point of a stroke has real pressure, width runs from 3.5 px to 8.5 px; otherwise it is 6 px. This is drawing only: the captured points are never changed (`handwriting_painter.dart`, `InkModel`).

**Demo bar.** `DemoShell` puts a warning-tinted bar above every demo screen: "Demo, synthetic data", what that means, and the tour controls. It cannot be dismissed while the demo is open.

**Error notice.** `AppErrorNotice` shows uncaught errors as one line addressed to the adult, with Dismiss. `FriendlyErrorPanel` replaces the framework's red error box.

**Focus.** `AppPressable` draws a 2 px royal ring, offset 4 px, when the control inside has keyboard focus. It does not appear for touch.

**Adult pipeline.** A decision is shown as four steps left to right (top to bottom under 600 px). A step shows the plain reading, the raw identifier in the smaller "technical" line, and Kept or Changed in words with an icon. The technical line is Inter with tabular figures; no monospace face is bundled.

## Motion

- **Page transitions:** one builder on every platform.
- **Shared element:** the letter glyph flies from its tile to the letter page (`Hero`).
- **Press:** `AppPressable` scales tiles and cards to 97%.
- **Data reveals:** the score dial, component bars, chart and rings animate once from zero to the real value.
- **Stroke order:** the demonstration draws strokes in the backend's order and highlights the active stroke.
- **Completion:** the tick draws itself once.
- **While writing:** nothing animates on or around the canvas.
- **Reduced motion:** all of the above become instant. The break screen's breathing circle is static.

## Truthfulness rules for UI code

1. A number on screen is a backend value or a count of backend responses. `LearnerJournal` records only attempts the backend accepted.
2. "Mastered" appears only when the backend reported it (`letter_mastery`). It is never inferred from a score.
3. `ScoreInsights` only selects among the backend's breakdown values: strengths at 0.85 or above, a focus area only below 0.70. A part the backend did not measure is shown as "not measured".
4. Policy labels (DQN, fallback, safety) appear only on adult surfaces and always mirror `/health`, `decision_source`, `pedagogical` and `safety` exactly.
5. Scores are labelled as practice estimates, not test results. Session proxies (fatigue, engagement, frustration) are labelled as heuristics.
