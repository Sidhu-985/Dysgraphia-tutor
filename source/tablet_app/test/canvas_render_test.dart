// Rendering-side tests for the handwriting canvas: drawing must not rebuild
// widgets, the painter must repaint only when something changed, and the
// smoothed / pressure-weighted ink must never alter the captured points.

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:dysgraphia_tutor_tablet/main.dart';
import 'package:dysgraphia_tutor_tablet/models/stroke_point.dart';
import 'package:dysgraphia_tutor_tablet/services/api_service.dart';
import 'package:dysgraphia_tutor_tablet/widgets/app_error.dart';
import 'package:dysgraphia_tutor_tablet/widgets/handwriting_canvas.dart';

StrokePoint _p(double x, double y, {double? pressure, int i = 0}) =>
    StrokePoint(x: x, y: y, t: i / 100, pressure: pressure, strokeId: 0, isStrokeStart: i == 0);

HandwritingPainter _painter(WidgetTester tester) => tester
    .widgetList<CustomPaint>(find.descendant(of: find.byType(HandwritingCanvas), matching: find.byType(CustomPaint)))
    .map((c) => c.painter)
    .whereType<HandwritingPainter>()
    .single;

void main() {
  const template = [
    [10.0, 10.0],
    [50.0, 90.0],
    [90.0, 10.0],
  ];

  Future<GlobalKey<HandwritingCanvasState>> pump(WidgetTester tester, {ValueChanged<int>? onBuild}) async {
    tester.view.physicalSize = const Size(800, 600);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);
    final key = GlobalKey<HandwritingCanvasState>();
    await tester.pumpWidget(
      Directionality(
        textDirection: TextDirection.ltr,
        child: HandwritingCanvas(key: key, referenceTemplate: template, onStrokesChanged: (_) {}),
      ),
    );
    return key;
  }

  testWidgets('drawing does not rebuild the canvas: same painter object, same guide', (tester) async {
    final key = await pump(tester);
    final before = _painter(tester);
    final guide = before.guideStrokes;
    final g = await tester.startGesture(const Offset(100, 100), kind: PointerDeviceKind.touch);
    for (var i = 1; i <= 30; i++) {
      await g.moveTo(Offset(100 + i * 5, 100 + i * 3));
      await tester.pump();
      expect(identical(_painter(tester), before), isTrue, reason: 'move $i rebuilt the canvas');
    }
    expect(before.currentStroke.length, 31, reason: 'the painter sees the live stroke buffer');
    await g.up();
    await tester.pump();
    expect(identical(_painter(tester), before), isTrue);
    expect(identical(_painter(tester).guideStrokes, guide), isTrue);
    expect(key.currentState!.strokes.single.length, 31);
  });

  testWidgets('the canvas paints in its own layer', (tester) async {
    await pump(tester);
    expect(find.descendant(of: find.byType(HandwritingCanvas), matching: find.byType(RepaintBoundary)), findsOneWidget);
  });

  testWidgets('shouldRepaint is false for the same configuration and true when the guide changes', (tester) async {
    await pump(tester);
    final a = _painter(tester);
    final same = HandwritingPainter(
      ink: a.ink,
      guideStrokes: a.guideStrokes,
      writingLineYs: a.writingLineYs,
      showGuide: a.showGuide,
      hint: a.hint,
      demo: a.demo,
      demoStatic: a.demoStatic,
    );
    expect(same.shouldRepaint(a), isFalse);
    final other = HandwritingPainter(ink: a.ink, guideStrokes: const [], showGuide: a.showGuide);
    expect(other.shouldRepaint(a), isTrue);
    final hidden = HandwritingPainter(ink: a.ink, guideStrokes: a.guideStrokes, showGuide: !a.showGuide);
    expect(hidden.shouldRepaint(a), isTrue);
  });

  testWidgets('a parent rebuild with the same template reuses the fitted guide', (tester) async {
    final key = await pump(tester);
    final guide = _painter(tester).guideStrokes;
    await tester.pumpWidget(
      Directionality(
        textDirection: TextDirection.ltr,
        child: HandwritingCanvas(key: key, referenceTemplate: template, onStrokesChanged: (_) {}),
      ),
    );
    expect(identical(_painter(tester).guideStrokes, guide), isTrue);
  });

  testWidgets('hint and demonstration repaint without rebuilding, and end on their own', (tester) async {
    final key = await pump(tester);
    final before = _painter(tester);
    expect(before.hintProgress, isNull);
    key.currentState!.showHint(seconds: 2);
    await tester.pump();
    await tester.pump(const Duration(seconds: 1));
    expect(identical(_painter(tester), before), isTrue);
    expect(before.hintProgress, closeTo(0.5, 0.05));
    await tester.pump(const Duration(seconds: 2));
    expect(before.hintProgress, isNull);
    key.currentState!.playDemo(reducedMotion: true);
    expect(before.demoProgress, 1.0);
    await tester.pump(const Duration(seconds: 4));
    expect(before.demoProgress, isNull);
  });

  group('drawn ink (render only)', () {
    final raw = [for (var i = 0; i < 6; i++) _p(10.0 + i * 20, i.isEven ? 10 : 40, i: i)];

    test('the smoothed path starts and ends on the captured points and stays inside their bounds', () {
      final b = InkModel.pathFor(raw).getBounds();
      expect(b.left, closeTo(10, 1e-9));
      expect(b.right, closeTo(110, 1e-9));
      expect(b.top, greaterThanOrEqualTo(10 - 1e-9));
      expect(b.bottom, lessThanOrEqualTo(40 + 1e-9));
      final m = InkModel.pathFor(raw).computeMetrics().single;
      expect(m.getTangentForOffset(0)!.position, const Offset(10, 10));
      expect(m.getTangentForOffset(m.length)!.position.dx, closeTo(110, 1e-6));
    });

    test('smoothing rounds the corners: the path is shorter than the raw polyline', () {
      var poly = 0.0;
      for (var i = 1; i < raw.length; i++) {
        poly += (Offset(raw[i].x, raw[i].y) - Offset(raw[i - 1].x, raw[i - 1].y)).distance;
      }
      expect(InkModel.pathFor(raw).computeMetrics().single.length, lessThan(poly));
    });

    test('building a path leaves the captured points untouched', () {
      final copy = [for (final p in raw) p.toJson().toString()];
      InkModel.pathFor(raw);
      InkModel.segmentsFor([for (var i = 0; i < 4; i++) _p(i * 10.0, 0, pressure: 0.5, i: i)]);
      expect([for (final p in raw) p.toJson().toString()], copy);
    });

    test('width follows pressure only when every point has real pressure', () {
      expect(InkModel.hasPressure(raw), isFalse);
      final mixed = [_p(0, 0, pressure: 0.4), _p(10, 0, i: 1), _p(20, 0, pressure: 0.4, i: 2)];
      expect(InkModel.hasPressure(mixed), isFalse, reason: 'no width is invented for a missing value');
      final pen = [_p(0, 0, pressure: 0.0), _p(10, 0, pressure: 0.5, i: 1), _p(20, 0, pressure: 1.0, i: 2)];
      expect(InkModel.hasPressure(pen), isTrue);
      final widths = [for (final (_, w) in InkModel.segmentsFor(pen)) w];
      expect(widths, [3.5, 6.0, 8.5]);
      expect(InkModel.widthFor(0.5), 6.0, reason: 'mid pressure equals the fixed width');
      final steady = [for (var i = 0; i < 50; i++) _p(i * 4.0, 0, pressure: 0.5, i: i)];
      expect(InkModel.segmentsFor(steady), hasLength(1), reason: 'equal widths are drawn as one path');
    });
  });

  group('uncaught errors', () {
    testWidgets('an uncaught error shows a dismissible notice for the adult; the app keeps running', (tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.reset);
      addTearDown(() => AppErrors.last.value = null);
      await tester.pumpWidget(DysgraphiaTutorApp(api: ApiService(baseUrl: 'http://fake')));
      await tester.pump();
      expect(find.byKey(const Key('app-error-notice')), findsNothing);
      AppErrors.record(StateError('boom\nsecond line'));
      await tester.pump();
      await tester.pump();
      expect(find.byKey(const Key('app-error-notice')), findsOneWidget);
      expect(find.textContaining('the app is still running'), findsOneWidget);
      expect(find.textContaining('second line'), findsNothing, reason: 'one line only');
      expect(find.byKey(const Key('start-session')), findsOneWidget, reason: 'the screen underneath is still there');
      await tester.tap(find.byKey(const Key('app-error-dismiss')));
      await tester.pump();
      expect(find.byKey(const Key('app-error-notice')), findsNothing);
    });

    testWidgets('a failed part of the screen is a calm panel, not a red box', (tester) async {
      await tester.pumpWidget(const FriendlyErrorPanel());
      expect(find.textContaining('could not be shown'), findsOneWidget);
    });
  });
}
