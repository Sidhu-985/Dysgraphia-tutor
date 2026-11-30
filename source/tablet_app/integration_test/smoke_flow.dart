// The smoke journey, shared by the on-device integration test
// (integration_test/smoke_test.dart) and the widget test that runs it in CI
// (test/smoke_flow_test.dart): Home -> letter -> trace -> submit -> result.
//
// The server is a controlled in-memory mock (DemoBackend's scripted
// responses). The assertions are about the app's flow, not about scoring.

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:dysgraphia_tutor_tablet/demo/demo_backend.dart';
import 'package:dysgraphia_tutor_tablet/main.dart';
import 'package:dysgraphia_tutor_tablet/models/learner_journal.dart';
import 'package:dysgraphia_tutor_tablet/services/api_service.dart';
import 'package:dysgraphia_tutor_tablet/widgets/handwriting_canvas.dart';

/// Pumps until [finder] matches, giving real time to streams and timers.
Future<void> _until(WidgetTester tester, Finder finder, {String? what}) async {
  for (var i = 0; i < 200; i++) {
    await tester.pump(const Duration(milliseconds: 50));
    if (i % 4 == 0) await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 2)));
    if (finder.evaluate().isNotEmpty) return;
  }
  fail('Timed out waiting for ${what ?? finder}');
}

Future<void> runSmokeFlow(WidgetTester tester, {required String catalogueJson}) async {
  final backend = DemoBackend(catalogueJson: catalogueJson);
  final journal = LearnerJournal();
  await tester.pumpWidget(
    DysgraphiaTutorApp(
      api: ApiService(baseUrl: 'http://mock.invalid', client: backend.client()),
      journal: journal,
    ),
  );
  await _until(tester, find.byKey(const Key('start-session')), what: 'home');

  // Home -> dashboard
  await tester.ensureVisible(find.byKey(const Key('start-session')));
  await tester.pump(const Duration(milliseconds: 300));
  await tester.tap(find.byKey(const Key('start-session')));
  await _until(tester, find.byKey(const Key('alphabet-section'), skipOffstage: false), what: 'dashboard');

  // Dashboard -> letter page
  final tile = find.byKey(const Key('letter-tile-a-lower'));
  await tester.scrollUntilVisible(tile, 300, scrollable: find.byType(Scrollable).first, maxScrolls: 40);
  await tester.pump(const Duration(milliseconds: 300));
  await tester.tap(tile);
  await _until(tester, find.byKey(const Key('start-tracing')), what: 'letter page');

  // Letter page -> writing
  await tester.ensureVisible(find.byKey(const Key('start-tracing')));
  await tester.pump(const Duration(milliseconds: 600));
  await tester.tap(find.byKey(const Key('start-tracing')));
  await _until(tester, find.byType(HandwritingCanvas), what: 'writing screen');
  await tester.pump(const Duration(seconds: 1));

  // Write two strokes
  final canvas = tester.getRect(find.byType(HandwritingCanvas));
  for (final dy in const [-30.0, 30.0]) {
    final g = await tester.startGesture(canvas.center + Offset(-60, dy), kind: PointerDeviceKind.touch);
    for (var i = 1; i <= 12; i++) {
      await g.moveBy(const Offset(10, 2));
      await tester.pump(const Duration(milliseconds: 16));
    }
    await g.up();
    await tester.pump(const Duration(milliseconds: 100));
  }
  expect(tester.state<HandwritingCanvasState>(find.byType(HandwritingCanvas)).strokes.length, 2);

  // Submit -> result
  await tester.tap(find.byKey(const Key('submit')));
  await _until(tester, find.byKey(const Key('feedback-card')), what: 'result');
  await tester.pump(const Duration(seconds: 1));
  expect(find.byKey(const Key('feedback-next')), findsOneWidget);
  expect(find.byKey(const Key('score-reading')), findsOneWidget);
  expect(backend.requests.where((r) => r == 'POST /attempt/submit'), hasLength(1));
  expect(journal.entries, hasLength(1), reason: 'the accepted attempt is recorded once');
}
