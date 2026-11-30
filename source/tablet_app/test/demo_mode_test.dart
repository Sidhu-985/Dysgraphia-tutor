// The evaluator demo must be sealed: no network, no real learner state,
// always labelled, and never described as the learned policy or the fallback.

import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

import 'package:dysgraphia_tutor_tablet/demo/demo_backend.dart';
import 'package:dysgraphia_tutor_tablet/demo/demo_shell.dart';
import 'package:dysgraphia_tutor_tablet/main.dart';
import 'package:dysgraphia_tutor_tablet/models/attempt_result.dart';
import 'package:dysgraphia_tutor_tablet/models/bundled_catalogue.dart';
import 'package:dysgraphia_tutor_tablet/models/learner_journal.dart';
import 'package:dysgraphia_tutor_tablet/models/session_summary.dart';
import 'package:dysgraphia_tutor_tablet/screens/tutor_insights_screen.dart';
import 'package:dysgraphia_tutor_tablet/services/api_service.dart';
import 'package:dysgraphia_tutor_tablet/theme/app_theme.dart';
import 'package:dysgraphia_tutor_tablet/widgets/handwriting_canvas.dart';

void main() {
  group('DemoBackend', () {
    test('answers in memory with responses the app can parse, marked as demo', () async {
      TestWidgetsFlutterBinding.ensureInitialized();
      final backend = DemoBackend();
      final api = ApiService(baseUrl: 'http://demo.invalid', client: backend.client());
      final health = await api.health();
      expect(health.isDemo, isTrue);
      expect(health.learnedPolicyActive, isFalse);
      expect(health.gatePassed, isNull, reason: 'no gate ran, so none is reported');
      expect((await api.listExercises()).length, greaterThanOrEqualTo(52));
      final start = await api.startSession('demo_child_1', exerciseId: 'letter_lower_a');
      expect(start['policy_mode'], 'demo');
      final r = await api.submitAttempt(
        sessionId: 'demo-session',
        exerciseId: 'letter_lower_a',
        attemptId: 'x',
        points: const [],
      );
      expect(r.decisionSource, DemoBackend.decisionSource);
      expect(r.handwritingScore!.score, 72, reason: 'scripted, first value');
      final s = await api.sessionSummary('demo-session');
      expect(s.attemptCount, 1);
      expect(backend.requests, hasLength(5));
    });

    test('letter models are the real bundled catalogue, byte for byte', () async {
      TestWidgetsFlutterBinding.ensureInitialized();
      final resp = await DemoBackend().client().get(Uri.parse('http://demo.invalid/exercises'));
      expect(resp.body, File('test/fixtures/catalogue.json').readAsStringSync());
    });
  });

  testWidgets('guided tour: Home to Tutor insights with no network call and no real learner state', (tester) async {
    tester.view.physicalSize = const Size(1280, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);
    // The real app's API: any request at all is a failure of the seal.
    final realCalls = <String>[];
    final realApi = ApiService(
      baseUrl: 'http://real-server',
      client: MockClient((req) async {
        realCalls.add('${req.method} ${req.url}');
        return http.Response(jsonEncode({'detail': 'should not be called'}), 500);
      }),
    );
    final realJournal = LearnerJournal();
    // Large assets decode on another isolate, which the test clock cannot advance: load it first.
    await tester.runAsync(BundledCatalogue.raw);
    await tester.pumpWidget(DysgraphiaTutorApp(api: realApi, journal: realJournal));
    await tester.pumpAndSettle();
    realCalls.clear(); // the home screen may ask the real server for status before the demo opens

    await tester.ensureVisible(find.byKey(const Key('open-demo')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('open-demo')));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 500));
    expect(find.byKey(const Key('demo-bar')), findsOneWidget);
    expect(find.textContaining(DemoBackend.label), findsWidgets);
    expect(find.byKey(const Key('open-demo')).hitTestable(), findsNothing, reason: 'no demo inside the demo');

    // Let the tour play: pump in small steps so its timers and animations run.
    var sawCanvasInk = false, sawFeedback = false;
    for (var i = 0; i < 700; i++) {
      await tester.pump(const Duration(milliseconds: 50));
      // The in-memory client delivers large bodies through a real stream; give it real time.
      if (i % 5 == 0) await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 2)));
      final canvas = find.byType(HandwritingCanvas);
      if (canvas.evaluate().isNotEmpty && tester.state<HandwritingCanvasState>(canvas.last).strokes.isNotEmpty) {
        sawCanvasInk = true;
      }
      if (find.byKey(const Key('feedback-card')).evaluate().isNotEmpty) sawFeedback = true;
      expect(find.byKey(const Key('demo-bar')), findsOneWidget, reason: 'the label never leaves the screen');
      if (find.byType(TutorInsightsScreen).evaluate().isNotEmpty && i > 100) break;
    }
    await tester.pump(const Duration(seconds: 1));
    expect(sawCanvasInk, isTrue, reason: 'synthetic strokes went through the real canvas');
    expect(sawFeedback, isTrue, reason: 'the result state was shown');
    expect(find.byType(TutorInsightsScreen), findsOneWidget);
    expect(find.text('Demo: no server, no policy'), findsOneWidget);
    expect(find.text('Demo script (no policy)'), findsWidgets);
    expect(find.text('SCRIPT PROPOSED'), findsWidgets);
    for (final claim in const [
      'Learned policy (Double DQN)',
      'Rule-based fallback',
      'Gate: passed',
      'Fallback: deciding',
    ]) {
      expect(find.text(claim), findsNothing, reason: 'the demo must not claim "$claim"');
    }

    // The seal.
    expect(realCalls, isEmpty, reason: 'the demo made a request to the real server');
    expect(realJournal.isEmpty, isTrue, reason: 'the demo wrote to the real learner journal');

    await tester.pump(const Duration(seconds: 7)); // tour ends
    await tester.tap(find.byKey(const Key('demo-exit')));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('demo-bar')), findsNothing);
    expect(find.byKey(const Key('start-session')), findsOneWidget);
    expect(realJournal.isEmpty, isTrue);
    expect(realCalls, isEmpty);
  });

  testWidgets('the tour can be stopped, and the demo bar fits a 390 dp phone', (tester) async {
    tester.view.physicalSize = const Size(390, 844);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(MaterialApp(theme: buildAppTheme(), home: const DemoShell(autoTour: true)));
    await tester.pump(const Duration(milliseconds: 600));
    expect(find.byKey(const Key('demo-tour-stop')), findsOneWidget);
    await tester.tap(find.byKey(const Key('demo-tour-stop')));
    await tester.pump(const Duration(seconds: 3));
    expect(find.byKey(const Key('demo-tour')), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  test('a demo response can never be mistaken for a server decision', () {
    final h = BackendHealth.fromJson({
      'status': 'ok',
      'policy': {'policy_mode': 'demo', 'dqn_making_decisions': true},
    });
    expect(h.learnedPolicyActive, isFalse, reason: 'even a contradictory payload is not shown as the DQN');
    expect(AttemptResult, isNotNull);
  });
}
