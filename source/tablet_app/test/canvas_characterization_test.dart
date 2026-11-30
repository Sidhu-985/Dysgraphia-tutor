// Characterization tests for handwriting capture.
//
// Each script sends a fixed sequence of pointer events to HandwritingCanvas
// and compares everything the canvas would submit (every point's x, y, t,
// pressure, stroke id and flags, plus the capture metadata) with a recording
// in test/fixtures/canvas_characterization.json.
//
// The recording was made on the capture code as delivered at the
// `baseline-final` tag, before any change to the canvas. To re-record:
//   UPDATE_CHARACTERIZATION=1 flutter test test/canvas_characterization_test.dart
//
// One script, `palm_then_stylus`, has an intentionally different recording
// after the pointer-kind / time-origin fix. The old and new values are both
// kept in the fixture (`palm_then_stylus__before_fix`) and asserted below.

import 'dart:convert';
import 'dart:io';

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:dysgraphia_tutor_tablet/models/stroke_point.dart';
import 'package:dysgraphia_tutor_tablet/services/api_service.dart';
import 'package:dysgraphia_tutor_tablet/widgets/handwriting_canvas.dart';

const _fixturePath = 'test/fixtures/canvas_characterization.json';

class _Ev {
  final String type; // down | move | up | cancel
  final int pointer;
  final PointerDeviceKind kind;
  final double x, y;
  final int ms;
  final double? pressure; // null: device reports no pressure range

  const _Ev(this.type, this.pointer, this.kind, this.x, this.y, this.ms, [this.pressure]);
}

const _touch = PointerDeviceKind.touch;
const _stylus = PointerDeviceKind.stylus;

final Map<String, List<_Ev>> _scripts = {
  'touch_single_stroke': const [
    _Ev('down', 1, _touch, 100, 100, 1000),
    _Ev('move', 1, _touch, 120.5, 110.25, 1016),
    _Ev('move', 1, _touch, 150, 140, 1033),
    _Ev('move', 1, _touch, 200, 180, 1050),
    _Ev('up', 1, _touch, 200, 180, 1066),
  ],
  'stylus_with_pressure': const [
    _Ev('down', 1, _stylus, 300, 200, 5000, 0.2),
    _Ev('move', 1, _stylus, 310, 220, 5008, 0.5),
    _Ev('move', 1, _stylus, 330, 260, 5016, 0.9),
    _Ev('up', 1, _stylus, 330, 260, 5024, 0.0),
  ],
  'tap_makes_a_dot': const [_Ev('down', 1, _touch, 400, 300, 2000), _Ev('up', 1, _touch, 400, 300, 2040)],
  'multi_stroke': const [
    _Ev('down', 1, _touch, 100, 100, 1000),
    _Ev('move', 1, _touch, 100, 200, 1100),
    _Ev('up', 1, _touch, 100, 200, 1150),
    _Ev('down', 2, _touch, 60, 150, 1600),
    _Ev('move', 2, _touch, 140, 150, 1700),
    _Ev('up', 2, _touch, 140, 150, 1750),
    _Ev('down', 3, _touch, 300, 300, 2500),
    _Ev('up', 3, _touch, 300, 300, 2520),
  ],
  'second_finger_ignored': const [
    _Ev('down', 1, _touch, 100, 100, 1000),
    _Ev('move', 1, _touch, 150, 150, 1020),
    _Ev('down', 2, _touch, 500, 500, 1030),
    _Ev('move', 2, _touch, 520, 520, 1040),
    _Ev('move', 1, _touch, 200, 200, 1050),
    _Ev('up', 2, _touch, 520, 520, 1060),
    _Ev('up', 1, _touch, 200, 200, 1070),
  ],
  'cancelled_stroke_discarded': const [
    _Ev('down', 1, _touch, 100, 100, 1000),
    _Ev('move', 1, _touch, 150, 150, 1020),
    _Ev('cancel', 1, _touch, 150, 150, 1030),
    _Ev('down', 2, _touch, 200, 200, 1500),
    _Ev('move', 2, _touch, 250, 250, 1520),
    _Ev('up', 2, _touch, 250, 250, 1540),
  ],
  // A resting palm (touch) is down first; the stylus then takes over.
  'palm_then_stylus': const [
    _Ev('down', 1, _touch, 600, 500, 1000),
    _Ev('move', 1, _touch, 602, 501, 1100),
    _Ev('down', 2, _stylus, 200, 200, 1400, 0.3),
    _Ev('move', 2, _stylus, 220, 240, 1410, 0.6),
    _Ev('move', 1, _touch, 603, 502, 1415),
    _Ev('up', 2, _stylus, 220, 240, 1420, 0.0),
    _Ev('up', 1, _touch, 603, 502, 1500),
  ],
};

PointerEvent _event(_Ev e) {
  final pos = Offset(e.x, e.y);
  final ts = Duration(milliseconds: e.ms);
  final hasP = e.pressure != null;
  final pMin = hasP ? 0.0 : 1.0, pMax = 1.0, p = e.pressure ?? 1.0;
  switch (e.type) {
    case 'down':
      return PointerDownEvent(
        timeStamp: ts,
        pointer: e.pointer,
        kind: e.kind,
        position: pos,
        pressure: p,
        pressureMin: pMin,
        pressureMax: pMax,
      );
    case 'move':
      return PointerMoveEvent(
        timeStamp: ts,
        pointer: e.pointer,
        kind: e.kind,
        position: pos,
        pressure: p,
        pressureMin: pMin,
        pressureMax: pMax,
      );
    case 'up':
      return PointerUpEvent(
        timeStamp: ts,
        pointer: e.pointer,
        kind: e.kind,
        position: pos,
        pressure: p,
        pressureMin: pMin,
        pressureMax: pMax,
      );
    default:
      return PointerCancelEvent(timeStamp: ts, pointer: e.pointer, kind: e.kind, position: pos);
  }
}

Future<Map<String, dynamic>> _run(WidgetTester tester, List<_Ev> script) async {
  tester.view.physicalSize = const Size(800, 600);
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);
  final key = GlobalKey<HandwritingCanvasState>();
  List<List<StrokePoint>> reported = const [];
  await tester.pumpWidget(
    Directionality(
      textDirection: TextDirection.ltr,
      child: HandwritingCanvas(key: key, onStrokesChanged: (s) => reported = s),
    ),
  );
  for (final e in script) {
    await tester.sendEventToBinding(_event(e));
    await tester.pump();
  }
  final strokes = key.currentState!.strokes;
  expect(reported.length, strokes.length, reason: 'the callback reports the same strokes');
  return {
    'strokes': [
      for (final s in strokes) [for (final p in s) p.toJson()],
    ],
    'capture': key.currentState!.captureMetadata(),
  };
}

void main() {
  final update = Platform.environment['UPDATE_CHARACTERIZATION'] == '1';
  final file = File(_fixturePath);
  final Map<String, dynamic> recorded = file.existsSync()
      ? jsonDecode(file.readAsStringSync()) as Map<String, dynamic>
      : <String, dynamic>{};
  final fresh = <String, dynamic>{};

  for (final name in _scripts.keys) {
    testWidgets('capture is unchanged: $name', (tester) async {
      final got = jsonDecode(jsonEncode(await _run(tester, _scripts[name]!)));
      fresh[name] = got;
      if (!update) expect(got, recorded[name], reason: 'submitted points for "$name" differ from the recording');
    });
  }

  test('intended change (finding 4): a rejected palm no longer marks the attempt', () {
    if (update) return;
    final before = recorded['palm_then_stylus__before_fix'] as Map<String, dynamic>;
    final after = recorded['palm_then_stylus'] as Map<String, dynamic>;
    // Before: the discarded palm made the device "unknown" and started the clock.
    expect((before['capture'] as Map)['pointer_kind'], 'unknown');
    expect(((before['strokes'] as List).first as List).first['t'], closeTo(0.4, 1e-9));
    // After: only the stylus stroke that was kept counts.
    expect((after['capture'] as Map)['pointer_kind'], 'stylus');
    expect(((after['strokes'] as List).first as List).first['t'], 0.0);
    // Nothing else moved: same points, pressure, ids and flags; t shifted by the same 0.4 s.
    final b = (before['strokes'] as List).first as List, a = (after['strokes'] as List).first as List;
    expect(a.length, b.length);
    for (var i = 0; i < a.length; i++) {
      final pa = Map<String, dynamic>.from(a[i] as Map), pb = Map<String, dynamic>.from(b[i] as Map);
      expect((pb.remove('t') as num) - (pa.remove('t') as num), closeTo(0.4, 1e-9));
      expect(pa, pb);
    }
  });

  test('one app version: pubspec and the client_version constant agree', () {
    final pubspec = File('pubspec.yaml').readAsStringSync();
    expect(RegExp(r'^version:\s*(\S+)', multiLine: true).firstMatch(pubspec)!.group(1), kAppVersion);
    expect(kAppVersion, '0.2.0', reason: 'the string sent as client_version is unchanged');
  });

  tearDownAll(() {
    if (!update) return;
    final keep = recorded['palm_then_stylus__before_fix'];
    if (keep != null) fresh['palm_then_stylus__before_fix'] = keep;
    file.writeAsStringSync('${const JsonEncoder.withIndent(' ').convert(fresh)}\n');
  });
}
