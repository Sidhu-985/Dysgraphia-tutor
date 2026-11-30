// Tests for the product transformation on the R12_4 build: design tokens,
// the real-data layer (LearnerJournal, ScoreInsights), the richer feedback,
// mastery states, the adult Tutor insights screen, My progress, the home
// welcome-back panel, completion, and layouts at tablet / laptop / desktop
// sizes.
//
// Backend traffic is a MockClient (controlled mock), not a live server.
// Payload shapes mirror real responses captured from the R12_4 backend.

import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

import 'package:dysgraphia_tutor_tablet/main.dart';
import 'package:dysgraphia_tutor_tablet/models/attempt_result.dart';
import 'package:dysgraphia_tutor_tablet/models/exercise.dart';
import 'package:dysgraphia_tutor_tablet/models/exercise_instruction.dart';
import 'package:dysgraphia_tutor_tablet/models/learner_journal.dart';
import 'package:dysgraphia_tutor_tablet/models/policy_glossary.dart';
import 'package:dysgraphia_tutor_tablet/models/score_insights.dart';
import 'package:dysgraphia_tutor_tablet/models/session_summary.dart';
import 'package:dysgraphia_tutor_tablet/screens/completion_screen.dart';
import 'package:dysgraphia_tutor_tablet/screens/exercise_selection_screen.dart';
import 'package:dysgraphia_tutor_tablet/screens/learner_progress_screen.dart';
import 'package:dysgraphia_tutor_tablet/screens/tutor_insights_screen.dart';
import 'package:dysgraphia_tutor_tablet/screens/writing_screen.dart';
import 'package:dysgraphia_tutor_tablet/services/api_service.dart';
import 'package:dysgraphia_tutor_tablet/theme/app_theme.dart';
import 'package:dysgraphia_tutor_tablet/widgets/app_components.dart';
import 'package:dysgraphia_tutor_tablet/widgets/app_data_viz.dart';
import 'package:dysgraphia_tutor_tablet/widgets/feedback_overlay.dart';
import 'package:dysgraphia_tutor_tablet/widgets/handwriting_canvas.dart';
import 'package:dysgraphia_tutor_tablet/widgets/score_chart.dart';

String _fixture() => File('test/fixtures/catalogue.json').readAsStringSync();

Map<String, dynamic> _exJson(String id) =>
    (jsonDecode(_fixture()) as List).cast<Map<String, dynamic>>().firstWhere((e) => e['exercise_id'] == id);

Exercise _ex(String id) => Exercise.fromJson(_exJson(id));

Map<String, dynamic> _breakdown({
  double shape = 0.95,
  double strokes = 1.0,
  double aspect = 0.9,
  double curve = 0.8,
  double direction = 0.75,
  double baseline = 0.6,
  double? pressure,
  int expected = 2,
  int actual = 2,
}) => {
  'shape_similarity': shape,
  'stroke_count_match': strokes,
  'aspect_ratio_match': aspect,
  'curvature_similarity': curve,
  'direction_consistency': direction,
  'baseline_alignment': baseline,
  'pressure_stability': pressure,
  'expected_strokes': expected,
  'actual_strokes': actual,
  'pressure_available': pressure != null,
};

/// An attempt response shaped like the R12_4 backend's.
Map<String, dynamic> _attempt({
  String exercise = 'letter_lower_a',
  String next = 'letter_lower_a',
  double score = 93.0,
  Map<String, dynamic>? breakdown,
  bool withScore = true,
  String source = 'dqn',
  bool mastered = false,
  int masteredCount = 0,
  bool pedChanged = false,
  bool safetyChanged = false,
  bool duplicate = false,
  String type = 'continue',
}) => {
  'session_id': 's',
  'attempt_id': 'a',
  'exercise_id': exercise,
  'quality_score': score / 100,
  'static_features': <String, dynamic>{},
  'dynamic_features': <String, dynamic>{},
  'state_vector': List<double>.generate(12, (i) => i / 12),
  'state_feature_names': [
    'prev_score', 'stroke_similarity', 'spacing_accuracy', 'baseline_alignment', 'writing_speed',
    'pressure_variance', 'retry_count', 'fatigue_proxy', 'engagement', 'improvement_trend', 'frustration',
    'consistency', //
  ],
  'safety': {
    'raw_action_id': 9,
    'raw_action_name': 'ENLARGE_TEMPLATE',
    'safe_action_id': safetyChanged ? 2 : 9,
    'safe_action_name': safetyChanged ? 'SHOW_HINT' : 'ENLARGE_TEMPLATE',
    'overridden': safetyChanged,
    'reasons': safetyChanged ? ['template already at maximum scale'] : <String>[],
  },
  'pedagogical': {
    'raw_action_id': 9,
    'raw_action_name': 'CONTINUE_NO_CHANGE',
    'shaped_action_id': 3,
    'shaped_action_name': pedChanged ? 'ENLARGE_TEMPLATE' : 'CONTINUE_NO_CHANGE',
    'overridden': pedChanged,
    'rule': pedChanged ? 'diversity' : null,
    'reason': pedChanged ? 'action diversity safeguard' : null,
  },
  'intervention': {
    'action_id': 9,
    'action_name': 'X',
    'type': type,
    'message': 'Keep going!',
    'params': <String, dynamic>{},
  },
  'reward': 0.0,
  'reward_components': <String, dynamic>{},
  'next_exercise': _exJson(next),
  'session_summary': <String, dynamic>{},
  'presentation': {'difficulty_level': 4, 'template_scale': 1.0, 'mode': 'tracing'},
  'policy_mode': source == 'dqn' ? 'dqn' : 'rule_based_fallback',
  'decision_source': source,
  'safety_overridden': safetyChanged,
  'duplicate_submission': duplicate,
  if (withScore)
    'handwriting_score': {'score': score, 'normalized': score / 100, 'breakdown': breakdown ?? _breakdown()},
  'letter_mastery': {
    'current_exercise_id': exercise,
    'current_letter': 'a',
    'current_difficulty_level': 4,
    'current_letter_mastered': mastered,
    'mastered_count_at_level': masteredCount,
    'total_at_level': 11,
    'remaining_at_level': 11 - masteredCount,
    'next_exercise_id': next,
    'next_letter': 'a',
    'all_at_level_mastered': false,
  },
};

Map<String, dynamic> _health({bool dqn = true}) => {
  'status': 'ok',
  'policy': {
    'policy_mode': dqn ? 'dqn' : 'rule_based_fallback',
    'dqn_making_decisions': dqn,
    'decision_maker': dqn ? 'Double DQN (gated checkpoint)' : 'rule-based fallback (transparent rules)',
    'checkpoint_sha256': '411b7d07da82322d98866c5d912c40d1c856d281856da4cdb05605426fb505cf',
    'checkpoint_metadata': {
      'source_run': 'R12_4',
      'note': 'SIMULATION-trained policy. NOT validated on real children.',
    },
    'architecture': {'algorithm': 'Double DQN', 'network': 'MLP 12-128-64-10 (ReLU)', 'state_dim': 12, 'n_actions': 10},
    'behavioral_gate_enabled': true,
    'behavioral_gate_passed': dqn,
    'behavioral_gate_failures': dqn ? <String>[] : ['G4: requests SUGGEST_BREAK in 34% of low-fatigue states'],
    'behavioral_gate_details': {
      'probe_actions': {'G3_struggling_writer': 'SUGGEST_BREAK'},
      'low_fatigue_break_rate': 0.15,
    },
    'fallback_reasons': dqn ? <String>[] : ['G4: requests SUGGEST_BREAK in 34% of low-fatigue states'],
    'safety_layer_active': true,
  },
};

ApiService _api({bool dqn = true, bool failHealth = false, Map<String, dynamic>? summary}) => ApiService(
  baseUrl: 'http://fake',
  client: MockClient((req) async {
    if (req.url.path == '/exercises') return http.Response(_fixture(), 200);
    if (req.url.path == '/health') {
      return failHealth ? http.Response('boom', 500) : http.Response(jsonEncode(_health(dqn: dqn)), 200);
    }
    if (req.url.path.endsWith('/summary')) return http.Response(jsonEncode(summary), 200);
    if (req.url.path == '/attempt/submit') return http.Response(jsonEncode(_attempt()), 200);
    return http.Response('not found', 404);
  }),
);

void _size(WidgetTester tester, Size size) {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);
}

Widget _app(Widget home, {LearnerJournal? journal}) => JournalScope(
  journal: journal ?? LearnerJournal(),
  child: MaterialApp(debugShowCheckedModeBanner: false, theme: buildAppTheme(), home: home),
);

LearnerJournal _journalWith(List<Map<String, dynamic>> attempts, {String child = 'P-0042'}) {
  final j = LearnerJournal(now: () => DateTime(2026, 11, 16, 15, 30));
  for (final a in attempts) {
    j.record(
      childId: child,
      exercise: _ex(a['exercise_id'] as String),
      mode: 'tracing',
      result: AttemptResult.fromJson(a),
    );
  }
  return j;
}

double _lum(Color c) {
  double ch(double v) => v <= 0.03928 ? v / 12.92 : math.pow((v + 0.055) / 1.055, 2.4).toDouble();
  return 0.2126 * ch(c.r) + 0.7152 * ch(c.g) + 0.0722 * ch(c.b);
}

double _contrast(Color a, Color b) {
  final la = _lum(a), lb = _lum(b);
  return (math.max(la, lb) + 0.05) / (math.min(la, lb) + 0.05);
}

/// Loads the app's real fonts so golden images show real text. Without it
/// the test font draws every glyph as a box.
Future<void> _loadRealFonts() async {
  Future<void> family(String name, List<String> files) async {
    final loader = FontLoader(name);
    for (final f in files) {
      loader.addFont(File(f).readAsBytes().then((b) => ByteData.view(b.buffer)));
    }
    await loader.load();
  }

  await family('Lexend', [
    for (final w in const [400, 500, 600, 700, 800]) 'assets/fonts/Lexend-$w.ttf',
  ]);
  await family('Inter', [
    for (final w in const [400, 500, 600, 700]) 'assets/fonts/Inter-$w.ttf',
  ]);
  final root = Platform.environment['FLUTTER_ROOT'];
  final icons = File('$root/bin/cache/artifacts/material_fonts/MaterialIcons-Regular.otf');
  if (root != null && icons.existsSync()) await family('MaterialIcons', [icons.path]);
}

void main() {
  group('design system v3', () {
    test('the product palette is the one specified', () {
      expect(AppColors.navy, const Color(0xFF14243A));
      expect(AppColors.primary, const Color(0xFF4169E1));
      expect(AppColors.indigo, const Color(0xFF6B72D9));
      expect(AppColors.brandTeal, const Color(0xFF21A99A));
      expect(AppColors.bg, const Color(0xFFF8F9FC));
      expect(AppColors.softBlue, const Color(0xFFEFF4FB));
      expect(AppColors.success, const Color(0xFF269B72));
      expect(AppColors.warning, const Color(0xFFE6A23C));
      expect(AppColors.coral, const Color(0xFFE77979));
    });

    test('every text pairing used in the app meets WCAG AA', () {
      final text = <String, (Color, Color)>{
        'ink on page': (AppColors.ink, AppColors.bg),
        'muted on page': (AppColors.inkMuted, AppColors.bg),
        'muted on soft blue': (AppColors.inkMuted, AppColors.softBlue),
        'white on royal (primary button)': (Colors.white, AppColors.primary),
        'royal text on page (text button)': (AppColors.primary, AppColors.bg),
        'deep royal on its tint (info badge)': (AppColors.primaryDeep, AppColors.primarySoft),
        'white on navy': (Colors.white, AppColors.navy),
        'muted white on navy': (AppColors.onNavyMuted, AppColors.navy),
        'white on deep teal (Show me how, current step)': (Colors.white, AppColors.secondary),
        'deep teal on its tint (learning badge)': (AppColors.secondary, AppColors.secondarySoft),
        'success ink on its tint': (AppColors.successInk, AppColors.successSoft),
        'warning ink on its tint': (AppColors.warningInk, AppColors.warningSoft),
        'error ink on its tint': (AppColors.errorInk, AppColors.errorSoft),
      };
      for (final e in text.entries) {
        final (fg, bg) = e.value;
        expect(
          _contrast(fg, bg),
          greaterThanOrEqualTo(4.5),
          reason: '${e.key}: ${_contrast(fg, bg).toStringAsFixed(2)}',
        );
      }
      final graphics = <String, (Color, Color)>{
        'control outline on paper': (AppColors.border, AppColors.paper),
        'control outline on page': (AppColors.border, AppColors.bg),
        'success icon on paper': (AppColors.success, AppColors.paper),
        'tracing guide on paper': (AppColors.guide, AppColors.paper),
        'brand teal on navy (hero stroke)': (AppColors.brandTeal, AppColors.navy),
        'indigo on paper': (AppColors.indigo, AppColors.paper),
      };
      for (final e in graphics.entries) {
        final (fg, bg) = e.value;
        expect(
          _contrast(fg, bg),
          greaterThanOrEqualTo(3.0),
          reason: '${e.key}: ${_contrast(fg, bg).toStringAsFixed(2)}',
        );
      }
    });

    test('hues that cannot carry white text are documented as fills only', () {
      // Guard: if someone later puts white text on these, this explains why not.
      for (final c in [AppColors.brandTeal, AppColors.success, AppColors.warning, AppColors.coral]) {
        expect(_contrast(Colors.white, c), lessThan(4.5));
      }
    });

    testWidgets('score dial shows the given value at once under reduced motion', (tester) async {
      await tester.pumpWidget(
        const MediaQuery(
          data: MediaQueryData(disableAnimations: true),
          child: MaterialApp(home: Center(child: ScoreDial(score: 93.4))),
        ),
      );
      await tester.pump();
      expect(find.text('93'), findsOneWidget);
      expect(tester.hasRunningAnimations, isFalse);
    });
  });

  group('models (additive parsing)', () {
    test('AttemptResult reads pedagogical and state names; older payloads still parse', () {
      final r = AttemptResult.fromJson(_attempt(pedChanged: true));
      expect(r.pedagogical!['shaped_action_name'], 'ENLARGE_TEMPLATE');
      expect(r.stateFeatureNames, hasLength(12));
      final old = _attempt()
        ..remove('pedagogical')
        ..remove('state_feature_names')
        ..remove('handwriting_score')
        ..remove('letter_mastery');
      final o = AttemptResult.fromJson(old);
      expect(o.pedagogical, isNull);
      expect(o.stateFeatureNames, isEmpty);
    });

    test('SessionSummary reads letter mastery and proxies; older payloads still parse', () {
      final s = SessionSummary.fromJson({
        'session_id': 's',
        'attempt_count': 3,
        'score_history': [0.5, 0.9, 0.97],
        'difficulty_level': 4,
        'break_count': 1,
        'ended': true,
        'fatigue': 0.2,
        'engagement': 0.7,
        'letter_mastery': {
          'letter_lower_a': {
            'exercise_id': 'letter_lower_a',
            'attempts': 3,
            'consecutive_successes': 2,
            'best_score': 0.97,
            'recent_scores': [0.9, 0.97],
            'mastered': true,
          },
        },
        'recent_exercises': ['letter_lower_a'],
      });
      expect(s.letterMastery['letter_lower_a']!.mastered, isTrue);
      expect(s.masteredCount, 1);
      expect(s.bestScore, 0.97);
      expect(s.fatigue, 0.2);
      final old = SessionSummary.fromJson({
        'session_id': 's',
        'attempt_count': 0,
        'score_history': <double>[],
        'difficulty_level': 0,
        'ended': false,
      });
      expect(old.letterMastery, isEmpty);
      expect(old.bestScore, isNull);
      expect(old.fatigue, isNull);
    });

    test('exercise ids read like exercise labels', () {
      expect(exerciseIdLabel('letter_lower_a'), 'Letter a');
      expect(exerciseIdLabel('letter_upper_q'), 'Letter Q');
      expect(exerciseIdLabel('word_sun'), 'Word SUN');
      expect(exerciseIdLabel('loop_medium'), 'Loop medium');
    });
  });

  group('ScoreInsights selects from the backend breakdown, never invents', () {
    HandwritingScoreInfo info(Map<String, dynamic> b) => HandwritingScoreInfo(score: 80, normalized: 0.8, breakdown: b);

    test('strengths are the two best parts at or above 0.85; focus is the lowest below 0.70', () {
      final i = ScoreInsights.from(info(_breakdown()));
      expect(i.strengths.map((c) => c.key), ['stroke_count_match', 'shape_similarity']);
      expect(i.focus!.key, 'baseline_alignment');
      expect(i.strokeNote, isNull);
    });

    test('no focus when nothing is below the threshold; no strengths when nothing is high', () {
      expect(ScoreInsights.from(info(_breakdown(baseline: 0.72))).focus, isNull);
      final low = ScoreInsights.from(
        info(_breakdown(shape: 0.3, strokes: 0.5, aspect: 0.2, curve: 0.4, direction: 0.5, baseline: 0.6)),
      );
      expect(low.strengths, isEmpty);
      expect(low.focus!.key, 'aspect_ratio_match');
    });

    test('a part the backend did not measure is "not measured", not zero', () {
      final i = ScoreInsights.from(info(_breakdown(pressure: null)));
      final pressure = i.components.firstWhere((c) => c.key == 'pressure_stability');
      expect(pressure.value, isNull);
      expect(i.focus!.key, isNot('pressure_stability'));
      expect(i.strengths.any((c) => c.key == 'pressure_stability'), isFalse);
    });

    test('stroke note only when the reported counts differ', () {
      expect(
        ScoreInsights.from(info(_breakdown(expected: 2, actual: 3))).strokeNote,
        'This one has 2 strokes. You used 3.',
      );
      expect(ScoreInsights.from(info(_breakdown())).strokeNote, isNull);
    });

    test('no breakdown means no insights', () {
      expect(ScoreInsights.from(null).hasBreakdown, isFalse);
      expect(ScoreInsights.from(info(const {})).strengths, isEmpty);
    });
  });

  group('LearnerJournal records only what the backend accepted', () {
    test('counts, best, average and mastery come from responses', () {
      final j = _journalWith([
        _attempt(score: 60),
        _attempt(score: 90, mastered: true, masteredCount: 1),
        _attempt(exercise: 'letter_lower_b', next: 'letter_lower_b', score: 30),
      ]);
      expect(j.entries, hasLength(3));
      expect(j.attempts('letter_lower_a'), 2);
      expect(j.best('letter_lower_a'), 90);
      expect(j.best('letter_lower_z'), isNull);
      expect(j.averageScore, 60);
      expect(j.practisedCount, 2);
      expect(j.mastered('letter_lower_a'), isTrue);
      expect(j.mastered('letter_lower_b'), isFalse, reason: 'never inferred from a score');
      expect(j.recent(2).first.exerciseId, 'letter_lower_b');
    });

    test('a replayed duplicate submission is not counted', () {
      final j = _journalWith([_attempt(), _attempt(duplicate: true)]);
      expect(j.entries, hasLength(1));
    });

    test('a finished session is recorded once and carries its mastery', () {
      final j = LearnerJournal();
      final s = SessionSummary.fromJson({
        'session_id': 's1',
        'attempt_count': 2,
        'score_history': [0.5, 0.9],
        'difficulty_level': 4,
        'ended': true,
        'letter_mastery': {
          'letter_lower_c': {'exercise_id': 'letter_lower_c', 'attempts': 2, 'best_score': 0.9, 'mastered': true},
        },
      });
      j.recordSession('P-1', s);
      j.recordSession('P-1', s);
      expect(j.sessions, hasLength(1));
      expect(j.mastered('letter_lower_c'), isTrue);
    });
  });

  group('feedback card on R12_4 responses', () {
    Future<void> pump(WidgetTester tester, Map<String, dynamic> json, {Size size = const Size(1280, 800)}) async {
      _size(tester, size);
      await tester.pumpWidget(
        MaterialApp(
          theme: buildAppTheme(),
          home: Scaffold(
            body: FeedbackOverlay(result: AttemptResult.fromJson(json), onDismiss: () {}),
          ),
        ),
      );
      await tester.pumpAndSettle();
    }

    testWidgets('shows the reported score, strengths, focus tip and mastery count', (tester) async {
      await pump(tester, _attempt(score: 93, masteredCount: 2));
      expect(find.byType(ScoreDial), findsOneWidget);
      expect(find.text('Practice score (shape match): 93%'), findsOneWidget);
      expect(find.textContaining('not a test result'), findsOneWidget);
      final strengths = find.byKey(const Key('feedback-strengths'));
      expect(find.descendant(of: strengths, matching: find.text('Number of strokes')), findsOneWidget);
      expect(find.descendant(of: strengths, matching: find.text('Shape')), findsOneWidget);
      expect(find.text('Keep working on: sitting on the line'), findsOneWidget);
      expect(find.text('2 of 11 mastered at this level.'), findsOneWidget);
      expect(find.byKey(const Key('decision-source')), findsNothing, reason: 'policy labels stay off the learner card');
      expect(find.textContaining('DQN'), findsNothing);
    });

    testWidgets('mastered is announced only when the backend says so', (tester) async {
      await pump(tester, _attempt(mastered: true, masteredCount: 1));
      expect(find.text('Mastered! 1 of 11 at this level.'), findsOneWidget);
      await pump(tester, _attempt(score: 99));
      expect(find.textContaining('Mastered!'), findsNothing);
    });

    testWidgets('without a breakdown nothing is made up', (tester) async {
      await pump(tester, _attempt(withScore: false, score: 82)..remove('letter_mastery'));
      expect(find.text('Practice score (shape match): 82%'), findsOneWidget);
      expect(find.byKey(const Key('feedback-strengths')), findsNothing);
      expect(find.byKey(const Key('feedback-focus')), findsNothing);
      expect(find.byKey(const Key('feedback-mastery')), findsNothing);
    });

    for (final size in const [Size(360, 640), Size(768, 1024), Size(1366, 768)]) {
      testWidgets('fits at $size with the action on screen', (tester) async {
        await pump(tester, _attempt(breakdown: _breakdown(expected: 2, actual: 3)), size: size);
        expect(tester.takeException(), isNull);
        final next = tester.getRect(find.byKey(const Key('feedback-next')));
        expect(next.bottom <= size.height, isTrue, reason: '$next');
      });
    }
  });

  group('writing screen feeds the journal without changing what is sent', () {
    testWidgets('an accepted attempt is recorded with its exercise and mode', (tester) async {
      _size(tester, const Size(1280, 800));
      final journal = LearnerJournal();
      Map<String, dynamic>? sent;
      final api = ApiService(
        baseUrl: 'http://t',
        client: MockClient((req) async {
          sent = jsonDecode(req.body) as Map<String, dynamic>;
          return http.Response(jsonEncode(_attempt(score: 88)), 200);
        }),
      );
      await tester.pumpWidget(
        _app(
          WritingScreen(
            api: api,
            sessionId: 's',
            childId: 'P-0042',
            initialExercise: _ex('letter_lower_a'),
            onSessionEnded: () {},
          ),
          journal: journal,
        ),
      );
      await tester.pump();
      final o = tester.getTopLeft(find.byType(HandwritingCanvas));
      final g = await tester.startGesture(o + const Offset(90, 70), kind: PointerDeviceKind.stylus);
      await g.moveTo(o + const Offset(130, 110), timeStamp: const Duration(milliseconds: 16));
      await g.up(timeStamp: const Duration(milliseconds: 30));
      await tester.pump();
      await tester.tap(find.text('Submit'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 900));

      expect(journal.entries.single.exerciseId, 'letter_lower_a');
      expect(journal.entries.single.childId, 'P-0042');
      expect(journal.entries.single.mode, 'tracing');
      expect(journal.entries.single.score100, 88);
      // The request is exactly what it was before the journal existed.
      expect(sent!.keys.toSet(), {'session_id', 'exercise_id', 'attempt_id', 'points', 'capture'});
      final pts = (sent!['points'] as List).cast<Map<String, dynamic>>();
      expect(pts.first['x'], closeTo(90, 1e-6));
      expect(pts.first['y'], closeTo(70, 1e-6));
      expect(pts.first.keys.toSet(), {'x', 'y', 't', 'pressure', 'stroke_id', 'is_stroke_start', 'is_stroke_end'});
    });
  });

  group('exercise selection mastery states', () {
    testWidgets('tiles show practised, mastered and best score from the journal', (tester) async {
      _size(tester, const Size(1280, 900));
      final handle = tester.ensureSemantics();
      final journal = _journalWith([
        _attempt(score: 97, mastered: true, masteredCount: 1),
        _attempt(exercise: 'letter_lower_b', next: 'letter_lower_b', score: 55),
      ]);
      await tester.pumpWidget(
        _app(
          ExerciseSelectionScreen(api: _api(), childId: 'P-0042'),
          journal: journal,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.bySemanticsLabel(RegExp(r'^small a, .*mastered, best score 97')), findsOneWidget);
      expect(find.bySemanticsLabel(RegExp(r'^small b, .*best score 55')), findsOneWidget);
      expect(find.bySemanticsLabel(RegExp(r'^small b, .*mastered')), findsNothing);
      expect(find.bySemanticsLabel(RegExp(r'^small c, .*(mastered|best score)')), findsNothing);
      handle.dispose();
    });
  });

  group('Tutor insights (adult view)', () {
    Future<void> pump(
      WidgetTester tester,
      ApiService api, {
      LearnerJournal? journal,
      Size size = const Size(1280, 800),
    }) async {
      _size(tester, size);
      await tester.pumpWidget(_app(TutorInsightsScreen(api: api), journal: journal));
      await tester.pumpAndSettle();
    }

    testWidgets('reports the learned policy only when the server says the DQN decides', (tester) async {
      await pump(tester, _api(dqn: true));
      expect(find.byKey(const Key('insights-policy-title')), findsOneWidget);
      expect(find.text('Learned policy (Double DQN)'), findsOneWidget);
      expect(find.text('Gate: passed'), findsOneWidget);
      expect(find.text('Fallback: standing by'), findsOneWidget);
      expect(find.text('Safety layer: on'), findsOneWidget);
      expect(find.text('R12_4'), findsOneWidget);
      expect(find.text('MLP 12-128-64-10 (ReLU)'), findsOneWidget);
      expect(find.textContaining('NOT validated on real children'), findsOneWidget);
    });

    testWidgets('reports the fallback and the server reasons when the gate failed', (tester) async {
      await pump(tester, _api(dqn: false));
      expect(find.text('Rule-based fallback'), findsOneWidget);
      expect(find.text('Learned policy (Double DQN)'), findsNothing);
      expect(find.text('Gate: failed'), findsOneWidget);
      expect(find.text('Fallback: deciding'), findsOneWidget);
      expect(find.textContaining('G4: requests SUGGEST_BREAK'), findsOneWidget);
    });

    testWidgets('decision log shows the real pipeline, changes and overrides', (tester) async {
      final journal = _journalWith([
        _attempt(score: 91),
        _attempt(score: 70, pedChanged: true, safetyChanged: true, source: 'rule_based_fallback'),
      ]);
      await pump(tester, _api(), journal: journal);
      final log = find.byKey(const Key('insights-decisions'));
      expect(find.descendant(of: log, matching: find.text('Learned policy (DQN)')), findsOneWidget);
      expect(find.descendant(of: log, matching: find.text('Rule-based fallback')), findsOneWidget);
      expect(find.text('Pedagogical layer changed it'), findsOneWidget);
      expect(find.text('Safety override'), findsOneWidget);
      expect(find.textContaining('template already at maximum scale'), findsOneWidget);
      expect(find.textContaining('diversity: action diversity safeguard'), findsOneWidget);
      expect(find.text('CONTINUE_NO_CHANGE'), findsNWidgets(2), reason: 'what the policy proposed, both attempts');
      expect(find.textContaining('heuristic proxies, not measurements'), findsOneWidget);
    });

    testWidgets('empty and error states', (tester) async {
      await pump(tester, _api(failHealth: true));
      expect(find.text('No decisions yet'), findsOneWidget);
      expect(find.text('Server status not available'), findsOneWidget);
      expect(find.text('Try again'), findsOneWidget);
    });

    for (final size in const [Size(768, 1024), Size(1024, 768), Size(1366, 768), Size(1440, 900)]) {
      testWidgets('lays out at $size', (tester) async {
        await pump(tester, _api(), journal: _journalWith([_attempt(pedChanged: true), _attempt()]), size: size);
        expect(tester.takeException(), isNull);
      });
    }
  });

  group('My progress', () {
    testWidgets('says so when there is nothing yet (no sample numbers)', (tester) async {
      await tester.pumpWidget(_app(const LearnerProgressScreen()));
      await tester.pumpAndSettle();
      expect(find.text('Nothing to show yet'), findsOneWidget);
      expect(find.byKey(const Key('progress-by-exercise')), findsNothing);
    });

    for (final size in const [Size(768, 1024), Size(1280, 800), Size(1366, 768)]) {
      testWidgets('shows real counts and per-exercise rows at $size', (tester) async {
        _size(tester, size);
        final journal = _journalWith([
          _attempt(score: 60),
          _attempt(score: 96, mastered: true, masteredCount: 1),
          _attempt(exercise: 'letter_lower_b', next: 'letter_lower_b', score: 42),
        ]);
        await tester.pumpWidget(_app(const LearnerProgressScreen(), journal: journal));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.text('Mastered: Letter a'), findsOneWidget);
        expect(find.text('Best score: 96 (Letter a)'), findsOneWidget);
        expect(find.text('66'), findsOneWidget, reason: 'average of 60, 96, 42');
        final rows = find.byKey(const Key('progress-by-exercise'));
        expect(find.descendant(of: rows, matching: find.text('Letter a')), findsOneWidget);
        expect(find.descendant(of: rows, matching: find.text('2 tries')), findsOneWidget);
      });
    }
  });

  group('home', () {
    testWidgets('no welcome-back panel before anything was practised', (tester) async {
      _size(tester, const Size(1280, 800));
      await tester.pumpWidget(DysgraphiaTutorApp(api: _api()));
      await tester.pump(const Duration(seconds: 2));
      expect(find.byKey(const Key('home-this-run')), findsNothing);
      expect(find.text('Start Session'), findsOneWidget);
      expect(find.byKey(const Key('home-insights')), findsOneWidget);
    });

    for (final size in const [Size(768, 1024), Size(1280, 800), Size(1440, 900)]) {
      testWidgets('welcome back with the real learner code and activity at $size', (tester) async {
        _size(tester, size);
        final journal = _journalWith([_attempt(score: 91)], child: 'P-0042');
        await tester.pumpWidget(DysgraphiaTutorApp(api: _api(), journal: journal));
        await tester.pump(const Duration(seconds: 2));
        expect(tester.takeException(), isNull);
        expect(find.text('Welcome back, P-0042'), findsOneWidget);
        expect(find.text('Recent activity'), findsOneWidget);
      });
    }
  });

  group('completion', () {
    testWidgets('shows the mastery update from the summary and records the session', (tester) async {
      _size(tester, const Size(1280, 900));
      final journal = LearnerJournal();
      final api = _api(
        summary: {
          'session_id': 's9',
          'attempt_count': 5,
          'score_history': [0.5, 0.8, 0.9, 0.95, 0.97],
          'difficulty_level': 4,
          'break_count': 1,
          'ended': true,
          'letter_mastery': {
            'letter_lower_a': {'exercise_id': 'letter_lower_a', 'attempts': 4, 'best_score': 0.97, 'mastered': true},
            'letter_lower_c': {'exercise_id': 'letter_lower_c', 'attempts': 1, 'best_score': 0.5, 'mastered': false},
          },
        },
      );
      await tester.pumpWidget(
        _app(
          CompletionScreen(api: api, sessionId: 's9', childId: 'P-0042'),
          journal: journal,
        ),
      );
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      expect(find.byType(AppSuccessCheck), findsOneWidget);
      expect(find.text('You did 5 attempts and took 1 break.'), findsOneWidget);
      final update = find.byKey(const Key('mastery-update'));
      expect(
        find.descendant(of: update, matching: find.text('1 mastered in this session'.toUpperCase())),
        findsOneWidget,
      );
      expect(find.descendant(of: update, matching: find.text('Letter a')), findsOneWidget);
      expect(find.descendant(of: update, matching: find.text('4 tries')), findsOneWidget);
      expect(journal.sessions.single.$3.sessionId, 's9');
      expect(journal.mastered('letter_lower_a'), isTrue);
      expect(find.textContaining('improv'), findsNothing);
    });
  });

  group('responsive: tablet, laptop and desktop', () {
    for (final size in const [Size(768, 1024), Size(1024, 768), Size(1366, 768), Size(1440, 900), Size(1920, 1080)]) {
      testWidgets('dashboard and writing screen at $size', (tester) async {
        _size(tester, size);
        await tester.pumpWidget(_app(ExerciseSelectionScreen(api: _api(), childId: 'P-0042')));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull, reason: 'dashboard $size');

        await tester.pumpWidget(
          _app(
            WritingScreen(
              api: _api(),
              sessionId: 's',
              childId: 'P-1',
              initialExercise: _ex('letter_lower_g'),
              onSessionEnded: () {},
            ),
          ),
        );
        await tester.pump();
        expect(tester.takeException(), isNull, reason: 'writing $size');
        final canvas = tester.getSize(find.byType(HandwritingCanvas));
        expect(canvas.height, greaterThan(size.height * 0.45), reason: 'paper stays dominant: $canvas');
        expect(canvas.width, greaterThan(size.width * 0.6));
      });
    }
  });

  // ---- Phase 2: depth and craft ------------------------------------------

  group('Glossary (adult view)', () {
    test('explains all ten actions and every gate probe code', () {
      const actions = [
        'DECREASE_DIFFICULTY', 'INCREASE_DIFFICULTY', 'SHOW_HINT', 'ENLARGE_TEMPLATE', 'REPLAY_STROKE_ANIMATION',
        'SWITCH_TO_TRACING_MODE', 'SWITCH_TO_FREE_WRITING_MODE', 'SUGGEST_BREAK', 'REPEAT_SAME_LETTER',
        'CONTINUE_NO_CHANGE', //
      ];
      for (final a in actions) {
        expect(PolicyGlossary.action(a), isNotNull, reason: a);
      }
      expect(PolicyGlossary.actions.length, 10);
      for (final k in const ['G1_fresh_good_writer', 'G2_mid_session_writer_deployed', 'G3_struggling_writer']) {
        expect(PolicyGlossary.gateProbe(k), isNotNull, reason: k);
      }
      expect(PolicyGlossary.gateProbes.keys, containsAll(['G1', 'G2', 'G3', 'G4', 'G5', 'G6']));
      expect(PolicyGlossary.isDeployedVariant('G1_fresh_good_writer_deployed'), isTrue);
    });

    test('an unknown identifier is passed through, never renamed or explained', () {
      expect(PolicyGlossary.action('NEW_ACTION'), isNull);
      expect(PolicyGlossary.actionTitle('NEW_ACTION'), 'NEW_ACTION');
      expect(PolicyGlossary.sourceTitle('something_new'), 'something_new');
      expect(PolicyGlossary.gateProbe('unlabelled'), isNull);
    });

    test('state features cover the 12 the backend sends', () {
      final names = (_attempt()['state_feature_names'] as List).cast<String>();
      for (final n in names) {
        expect(PolicyGlossary.stateFeatures[n], isNotNull, reason: n);
      }
      expect(PolicyGlossary.stateFeatures.values.where((f) => f.proxy).length, 3);
    });
  });

  group('Tutor insights: pipeline, glossary and provenance', () {
    Future<void> pump(WidgetTester tester, {required LearnerJournal journal, Size size = const Size(1280, 800)}) async {
      _size(tester, size);
      await tester.pumpWidget(_app(TutorInsightsScreen(api: _api()), journal: journal));
      await tester.pumpAndSettle();
    }

    testWidgets('provenance banner leads the page and quotes the checkpoint note', (tester) async {
      await pump(tester, journal: LearnerJournal());
      final banner = find.byKey(const Key('insights-provenance'));
      expect(
        find.descendant(of: banner, matching: find.text('Simulation-trained, not clinically validated')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: banner, matching: find.textContaining('NOT validated on real children')),
        findsOneWidget,
      );
      expect(tester.getTopLeft(banner).dy, lessThan(tester.getTopLeft(find.byKey(const Key('insights-policy'))).dy));
    });

    testWidgets('the banner still states the limit when the server is unreachable', (tester) async {
      _size(tester, const Size(1280, 800));
      await tester.pumpWidget(_app(TutorInsightsScreen(api: _api(failHealth: true))));
      await tester.pumpAndSettle();
      expect(find.text('Simulation-trained, not clinically validated'), findsOneWidget);
      expect(find.textContaining('FROM THE CHECKPOINT MANIFEST'), findsNothing);
    });

    testWidgets('the whole page is one scroll view (nothing clipped in a nested column)', (tester) async {
      await pump(tester, journal: _journalWith([for (var i = 0; i < 6; i++) _attempt()]));
      expect(find.byKey(const Key('insights-scroll')), findsOneWidget);
      expect(find.byType(SingleChildScrollView), findsOneWidget);
    });

    testWidgets('pipeline is left-to-right when wide and top-to-bottom on a phone', (tester) async {
      await pump(tester, journal: _journalWith([_attempt()]));
      expect(find.byKey(const Key('pipeline-horizontal')), findsOneWidget);
      final a = tester.getTopLeft(find.text('POLICY PROPOSED'));
      final b = tester.getTopLeft(find.text('LEARNER SAW'));
      expect(b.dx, greaterThan(a.dx));
      expect((b.dy - a.dy).abs(), lessThan(2));
    });

    testWidgets('pipeline stacks on a 390 dp phone without overflow', (tester) async {
      await pump(
        tester,
        journal: _journalWith([_attempt(pedChanged: true, safetyChanged: true)]),
        size: const Size(390, 844),
      );
      expect(tester.takeException(), isNull);
      expect(find.byKey(const Key('pipeline-vertical')), findsOneWidget);
    });

    testWidgets('each step shows plain language with the raw value, and kept / changed in words', (tester) async {
      await pump(tester, journal: _journalWith([_attempt(pedChanged: true, safetyChanged: true)]));
      expect(find.text('Carry on, no change'), findsOneWidget); // proposed
      expect(find.text('CONTINUE_NO_CHANGE'), findsOneWidget); // its raw value
      expect(find.text('Make the letter bigger'), findsOneWidget); // pedagogical layer's replacement
      expect(find.text('Show a hint'), findsOneWidget); // safety layer's replacement
      expect(find.text('SHOW_HINT'), findsOneWidget);
      expect(find.text('Changed'), findsNWidgets(2));
      expect(find.text('Kept'), findsNothing);
    });

    testWidgets('selecting a step opens its explanation with the technical line; again closes it', (tester) async {
      await pump(tester, journal: _journalWith([_attempt()]));
      expect(find.byKey(const Key('stage-detail')), findsNothing);
      expect(find.text('Kept'), findsNWidgets(2));
      await tester.ensureVisible(find.text('POLICY PROPOSED'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('POLICY PROPOSED'));
      await tester.pumpAndSettle();
      final detail = find.byKey(const Key('stage-detail'));
      expect(find.descendant(of: detail, matching: find.text('technical: CONTINUE_NO_CHANGE')), findsOneWidget);
      expect(
        find.descendant(of: detail, matching: find.text(PolicyGlossary.action('CONTINUE_NO_CHANGE')!.meaning)),
        findsOneWidget,
      );
      await tester.tap(find.text('POLICY PROPOSED'));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('stage-detail')), findsNothing);
    });

    testWidgets('gate probes read in plain language and keep the raw key and action', (tester) async {
      await pump(tester, journal: LearnerJournal());
      final gate = find.byKey(const Key('insights-gate'));
      expect(find.descendant(of: gate, matching: find.text('Struggling, frustrated writer')), findsOneWidget);
      expect(find.descendant(of: gate, matching: find.text('Chose: Suggest a break')), findsOneWidget);
      expect(find.descendant(of: gate, matching: find.text('G3_struggling_writer = SUGGEST_BREAK')), findsOneWidget);
      expect(find.textContaining('Breaks requested in 15% of these states'), findsOneWidget);
      expect(find.byType(Tooltip), findsWidgets);
    });

    testWidgets('state visual lists all 12 features with raw names and marks the proxies', (tester) async {
      await pump(tester, journal: _journalWith([_attempt()]));
      final state = find.byKey(const Key('insights-state'));
      for (final n in (_attempt()['state_feature_names'] as List).cast<String>()) {
        expect(
          find.descendant(of: state, matching: find.text(n)),
          findsOneWidget,
          reason: n,
        );
      }
      expect(find.descendant(of: state, matching: find.text('Fatigue (proxy)')), findsOneWidget);
      expect(
        find.descendant(of: state, matching: find.text('0.58')),
        findsOneWidget,
        reason: '7/12, as sent',
      );
    });

    testWidgets('offline evaluation appears only when the manifest has one, labelled as simulation', (tester) async {
      await pump(tester, journal: LearnerJournal());
      expect(find.byKey(const Key('insights-evaluation')), findsNothing, reason: 'fixture manifest has none');
      final h = BackendHealth.fromJson({
        'status': 'ok',
        'policy': {
          'checkpoint_metadata': {
            'eval_in_tutor_main_env_200episodes': {
              'checkpoint_quality_gain_mean': 0.057,
              'rule_based_return_mean': 5.0,
            },
          },
        },
      });
      expect(h.offlineEvaluation!.$1, 'eval_in_tutor_main_env_200episodes');
      expect(h.offlineEvaluation!.$2['checkpoint_quality_gain_mean'], 0.057);
      expect(BackendHealth.fromJson({'status': 'ok'}).offlineEvaluation, isNull);
    });
  });

  group('Charts and completion say only what happened', () {
    test('takeaway names the best attempt and never claims improvement', () {
      expect(ScoreChart.takeaway(const []), isNull);
      expect(ScoreChart.takeaway(const [0.4]), 'One attempt so far, with a practice score of 40.');
      expect(ScoreChart.takeaway(const [0.6, 0.96, 0.42]), 'Best practice score so far: 96, on attempt 2 of 3.');
      expect(ScoreChart.bestIndex(const [0.5, 0.9, 0.9]), 1, reason: 'first of a tie');
      expect(ScoreChart.takeaway(const [0.9, 0.2])!.toLowerCase(), isNot(contains('improv')));
    });

    testWidgets('My progress shows the takeaway under the chart', (tester) async {
      _size(tester, const Size(1280, 800));
      final journal = _journalWith([_attempt(score: 60), _attempt(score: 96), _attempt(score: 42)]);
      await tester.pumpWidget(_app(const LearnerProgressScreen(), journal: journal));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('chart-takeaway')), findsOneWidget);
      expect(find.text('Best practice score so far: 96, on attempt 2 of 3.'), findsOneWidget);
    });

    SessionSummary sum({int attempts = 5, int breaks = 0, bool mastered = false}) => SessionSummary.fromJson({
      'session_id': 's',
      'attempt_count': attempts,
      'score_history': [for (var i = 0; i < attempts; i++) 0.5],
      'difficulty_level': 1,
      'break_count': breaks,
      'ended': true,
      if (mastered)
        'letter_mastery': {
          'letter_lower_a': {'exercise_id': 'letter_lower_a', 'attempts': 3, 'best_score': 0.97, 'mastered': true},
        },
    });

    test('wrap-up is scaled to the session', () {
      expect(SessionWrapUp.from(sum()).title, 'Great practising!');
      expect(SessionWrapUp.from(sum(attempts: 1)).title, 'Nice start!');
      expect(SessionWrapUp.from(sum(mastered: true)).title, 'You mastered a letter!');
      final none = SessionWrapUp.from(sum(attempts: 0));
      expect(none.celebrate, isFalse);
      expect(none.title, 'Session finished');
    });

    test('a break-heavy session is described as good pacing, not as failure', () {
      final w = SessionWrapUp.from(sum(attempts: 4, breaks: 3));
      expect(w.title, 'Well paced!');
      expect(w.message, contains('Breaks are part of practising'));
      expect(w.celebrate, isTrue);
      for (final bad in const ['fail', 'too many', 'only', 'try harder']) {
        expect('${w.title} ${w.message}'.toLowerCase(), isNot(contains(bad)));
      }
    });

    testWidgets('completion with no attempts shows no success tick', (tester) async {
      _size(tester, const Size(1280, 800));
      final api = _api(
        summary: {
          'session_id': 's9', 'attempt_count': 0, 'score_history': <double>[], 'difficulty_level': 1,
          'break_count': 0, 'ended': true, //
        },
      );
      await tester.pumpWidget(_app(CompletionScreen(api: api, sessionId: 's9', childId: 'P-0042')));
      await tester.pumpAndSettle();
      expect(find.byType(AppSuccessCheck), findsNothing);
      expect(find.text('Session finished'), findsOneWidget);
      expect(find.text('You did 0 attempts and took 0 breaks.'), findsOneWidget);
    });
  });

  group('Dashboard depth', () {
    testWidgets('adult status sits in a "For adults" section below the letters', (tester) async {
      _size(tester, const Size(1280, 800));
      await tester.pumpWidget(_app(ExerciseSelectionScreen(api: _api(), childId: 'P-0042')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('policy-status')).hitTestable(), findsNothing, reason: 'not in the first view');
      await tester.scrollUntilVisible(
        find.byKey(const Key('for-adults')),
        400,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('policy-status')), findsOneWidget);
    });

    testWidgets('a skeleton stands in while the letters load', (tester) async {
      _size(tester, const Size(1280, 800));
      await tester.pumpWidget(_app(ExerciseSelectionScreen(api: _api(), childId: 'P-0042')));
      expect(find.byKey(const Key('dashboard-skeleton')), findsOneWidget);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('dashboard-skeleton')), findsNothing);
    });

    testWidgets('practised view is a 26-mark strip, not a bar', (tester) async {
      _size(tester, const Size(1280, 800));
      await tester.pumpWidget(
        _app(
          ExerciseSelectionScreen(api: _api(), childId: 'P-0042'),
          journal: _journalWith([_attempt(score: 60)]),
        ),
      );
      await tester.pumpAndSettle();
      final strip = find.byKey(const Key('practised-strip'));
      expect(strip, findsOneWidget);
      expect(find.ancestor(of: strip, matching: find.byType(LinearProgressIndicator)), findsNothing);
    });
  });

  group('Keyboard focus', () {
    testWidgets('AppPressable draws a ring for keyboard focus and none for touch', (tester) async {
      await tester.pumpWidget(
        MaterialApp(
          theme: buildAppTheme(),
          home: Scaffold(
            body: Center(
              child: AppPressable(
                child: TextButton(onPressed: () {}, child: const Text('Go')),
              ),
            ),
          ),
        ),
      );
      expect(find.byKey(const Key('focus-ring')), findsNothing);
      await tester.sendKeyEvent(LogicalKeyboardKey.tab);
      await tester.pumpAndSettle();
      expect(FocusManager.instance.highlightMode, FocusHighlightMode.traditional);
      expect(find.byKey(const Key('focus-ring')), findsOneWidget);
    });
  });

  // ---- Golden images of key screens ---------------------------------------
  // Rendered with the app's real fonts. Recorded on Linux; text rasterisation
  // differs slightly between platforms, so re-record there if they fail:
  //   flutter test --update-goldens test/product_v3_test.dart --plain-name "golden"
  group('golden', () {
    setUpAll(_loadRealFonts);

    LearnerJournal journal() => _journalWith([
      _attempt(score: 60),
      _attempt(score: 96, mastered: true, masteredCount: 1),
      _attempt(score: 70, pedChanged: true, safetyChanged: true),
    ]);

    for (final size in const [Size(1280, 800), Size(800, 1280)]) {
      final tag = '${size.width.round()}x${size.height.round()}';

      testWidgets('golden home $tag', (tester) async {
        _size(tester, size);
        await tester.pumpWidget(DysgraphiaTutorApp(api: _api()));
        await tester.pumpAndSettle();
        await expectLater(find.byType(MaterialApp), matchesGoldenFile('goldens/home_$tag.png'));
      });

      testWidgets('golden tutor insights $tag', (tester) async {
        _size(tester, size);
        await tester.pumpWidget(_app(TutorInsightsScreen(api: _api()), journal: journal()));
        await tester.pumpAndSettle();
        await expectLater(find.byType(MaterialApp), matchesGoldenFile('goldens/tutor_insights_$tag.png'));
      });

      testWidgets('golden my progress $tag', (tester) async {
        _size(tester, size);
        await tester.pumpWidget(_app(const LearnerProgressScreen(), journal: journal()));
        await tester.pumpAndSettle();
        await expectLater(find.byType(MaterialApp), matchesGoldenFile('goldens/my_progress_$tag.png'));
      });
    }
  });

  // ---- Per-group mastery rings and the adult dark view --------------------

  group('Mastered, by group', () {
    testWidgets('rings count only what the server reported as mastered', (tester) async {
      _size(tester, const Size(1280, 800));
      final journal = _journalWith([
        _attempt(score: 96, mastered: true, masteredCount: 1), // small a, mastered
        _attempt(exercise: 'letter_lower_b', next: 'letter_lower_b', score: 99), // high score, NOT reported mastered
        _attempt(exercise: 'letter_upper_a', next: 'letter_upper_a', score: 50),
        _attempt(exercise: 'word_sun', next: 'word_sun', score: 80),
      ]);
      await tester.pumpWidget(_app(const LearnerProgressScreen(), journal: journal));
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      final rings = find.byKey(const Key('group-mastery'));
      expect(find.descendant(of: rings, matching: find.byType(ProgressRing)), findsNWidgets(2));
      expect(find.bySemanticsLabel('Small letters: 1 of 26 mastered, 2 practised'), findsOneWidget);
      expect(find.bySemanticsLabel('Capital letters: 0 of 26 mastered, 1 practised'), findsOneWidget);
      expect(find.text('Words and shapes: 1 practised'), findsOneWidget);
      final small = tester.widgetList<ProgressRing>(find.descendant(of: rings, matching: find.byType(ProgressRing)));
      expect(small.first.fraction, closeTo(1 / 26, 1e-9));
      expect(small.last.fraction, 0);
    });

    testWidgets('fits a 390 dp phone at 1.6x text', (tester) async {
      _size(tester, const Size(390, 844));
      tester.platformDispatcher.textScaleFactorTestValue = 1.6;
      addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
      await tester.pumpWidget(_app(const LearnerProgressScreen(), journal: _journalWith([_attempt(), _attempt()])));
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
    });
  });

  group('Tutor insights dark view', () {
    setUpAll(_loadRealFonts);

    double lum(Color c) {
      double ch(double v) => v <= 0.03928 ? v / 12.92 : math.pow((v + 0.055) / 1.055, 2.4).toDouble();
      return 0.2126 * ch(c.r) + 0.7152 * ch(c.g) + 0.0722 * ch(c.b);
    }

    double ratio(Color a, Color b) {
      final la = lum(a), lb = lum(b);
      return (math.max(la, lb) + 0.05) / (math.min(la, lb) + 0.05);
    }

    test('every text pairing in both palettes is 4.5:1 or better; graphics 3:1', () {
      for (final p in const [InsightsPalette.light, InsightsPalette.night]) {
        final name = p.dark ? 'night' : 'light';
        for (final surface in [p.bg, p.card, p.well]) {
          expect(ratio(p.ink, surface), greaterThanOrEqualTo(4.5), reason: '$name ink');
          expect(ratio(p.muted, surface), greaterThanOrEqualTo(4.5), reason: '$name muted');
          expect(ratio(p.successInk, surface), greaterThanOrEqualTo(4.5), reason: '$name success');
        }
        expect(ratio(p.ink, p.warningSoft), greaterThanOrEqualTo(4.5), reason: '$name ink on warning');
        expect(ratio(p.warningInk, p.warningSoft), greaterThanOrEqualTo(4.5), reason: '$name warning ink');
        expect(ratio(p.primary, p.track), greaterThanOrEqualTo(3.0), reason: '$name bar on track');
        expect(ratio(p.indigo, p.track), greaterThanOrEqualTo(3.0), reason: '$name proxy bar on track');
        expect(ratio(p.border, p.card), greaterThanOrEqualTo(3.0), reason: '$name border');
        for (final tone in BadgeTone.values) {
          final (bg, fg) = p.badge(tone);
          // light info uses primaryDeep in AppBadge itself; the palette pair is only applied in the dark view
          if (p.dark) expect(ratio(fg, bg), greaterThanOrEqualTo(4.5), reason: '$name badge ${tone.name}');
        }
      }
    });

    testWidgets('the toggle switches the page and back, with the same content', (tester) async {
      _size(tester, const Size(1280, 800));
      final journal = _journalWith([_attempt(pedChanged: true, safetyChanged: true)]);
      await tester.pumpWidget(_app(TutorInsightsScreen(api: _api()), journal: journal));
      await tester.pumpAndSettle();
      Color bg() => tester.widget<Scaffold>(find.byType(Scaffold)).backgroundColor!;
      expect(bg(), InsightsPalette.light.bg);
      expect(find.byTooltip('Switch to dark view'), findsOneWidget);

      await tester.tap(find.byKey(const Key('insights-theme')));
      await tester.pumpAndSettle();
      expect(bg(), InsightsPalette.night.bg);
      expect(find.byTooltip('Switch to light view'), findsOneWidget);
      expect(tester.takeException(), isNull);
      // Same facts, same words.
      expect(find.text('Learned policy (Double DQN)'), findsOneWidget);
      expect(find.text('Simulation-trained, not clinically validated'), findsOneWidget);
      expect(find.text('Changed'), findsNWidgets(2));
      final title = tester.widget<Text>(find.byKey(const Key('insights-policy-title')));
      expect(title.style!.color, InsightsPalette.night.ink);
      // Status badges take the dark tints (the "For adults" pill on the navy bar stays as it is).
      final gate = tester.widget<AppBadge>(find.widgetWithText(AppBadge, 'Gate: passed'));
      expect(gate.background, InsightsPalette.night.successSoft);
      expect(gate.foreground, InsightsPalette.night.successInk);
      final changed = tester.widget<AppBadge>(find.widgetWithText(AppBadge, 'Safety override'));
      expect(changed.background, InsightsPalette.night.warningSoft);
      expect(tester.widget<AppBadge>(find.widgetWithText(AppBadge, 'For adults')).background, isNull);
      await expectLater(find.byType(MaterialApp), matchesGoldenFile('goldens/tutor_insights_night_1280x800.png'));

      await tester.tap(find.byKey(const Key('insights-theme')));
      await tester.pumpAndSettle();
      expect(bg(), InsightsPalette.light.bg);
      expect(
        tester.widget<AppBadge>(find.widgetWithText(AppBadge, 'Gate: passed')).background,
        isNull,
        reason: 'light view uses the shared badge unchanged',
      );
    });

    testWidgets('dark view lays out on a phone, including the empty state', (tester) async {
      _size(tester, const Size(390, 844));
      await tester.pumpWidget(_app(TutorInsightsScreen(api: _api())));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('insights-theme')));
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      expect(find.text('No decisions yet'), findsOneWidget);
      await tester.tap(find.byKey(const Key('insights-theme'))); // leave it light for other tests
      await tester.pumpAndSettle();
    });
  });
}
