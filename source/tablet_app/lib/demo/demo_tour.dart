import 'dart:async';

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';

import '../screens/tutor_insights_screen.dart';
import '../services/api_service.dart';
import '../widgets/handwriting_canvas.dart';
import '../widgets/template_geometry.dart';

/// Plays the demo by itself: it presses the same buttons a person would
/// (found by their widget keys) and draws on the canvas with synthetic
/// pointer events that follow the letter's model strokes.
///
/// The strokes go through the real canvas and the real submit path, into the
/// demo's own in-memory backend. Nothing here can reach a server or the real
/// learner journal: the tour only acts inside the demo's navigator.
class DemoTour {
  final GlobalKey<NavigatorState> navigator;

  /// The subtree the tour may touch (the demo's navigator).
  final GlobalKey stage;
  final ApiService api;

  /// Caption for the step in progress; null when no tour is running.
  final ValueNotifier<String?> step = ValueNotifier<String?>(null);

  int _run = 0;
  int _pointer = 9000;
  Duration _clock = Duration.zero;

  DemoTour({required this.navigator, required this.stage, required this.api});

  void cancel() {
    _run += 1;
    step.value = null;
  }

  void dispose() => step.dispose();

  Future<void> _wait(int ms) => Future<void>.delayed(Duration(milliseconds: ms));

  Element? _find(bool Function(Element) test) {
    Element? hit;
    void visit(Element e) {
      if (test(e)) hit = e; // keep the last match: the route on top is built last
      e.visitChildElements(visit);
    }

    stage.currentContext?.visitChildElements(visit);
    return hit;
  }

  Future<Element?> _waitFor(bool Function(Element) test, int run, {int tries = 80}) async {
    for (var i = 0; i < tries; i++) {
      if (run != _run) return null;
      final e = _find(test);
      if (e != null && e.renderObject is RenderBox && (e.renderObject! as RenderBox).hasSize) return e;
      await _wait(100);
    }
    return null;
  }

  Future<bool> _tap(String key, int run) async {
    var e = await _waitFor((e) => e.widget.key == Key(key), run, tries: 15);
    // Lists build their children lazily, so a target further down the page
    // does not exist yet: scroll the page until it does.
    for (var i = 0; e == null && i < 30 && run == _run; i++) {
      // The page's own scroll view: the last vertical one that can still move.
      final scrollable = _find((el) {
        if (el is! StatefulElement || el.state is! ScrollableState) return false;
        final p = (el.state as ScrollableState).position;
        return p.axis == Axis.vertical && p.hasContentDimensions && p.pixels < p.maxScrollExtent;
      });
      if (scrollable == null) break;
      final pos = ((scrollable as StatefulElement).state as ScrollableState).position;
      await pos.animateTo(
        (pos.pixels + 320).clamp(0.0, pos.maxScrollExtent),
        duration: const Duration(milliseconds: 220),
        curve: Curves.easeOut,
      );
      e = await _waitFor((e) => e.widget.key == Key(key), run, tries: 2);
    }
    if (e == null || run != _run) return false;
    await Scrollable.ensureVisible(e, alignment: 0.5, duration: const Duration(milliseconds: 250));
    await _wait(350);
    if (run != _run || !e.mounted) return false;
    final box = e.renderObject! as RenderBox;
    final at = box.localToGlobal(box.size.center(Offset.zero));
    final id = _pointer++;
    _clock += const Duration(milliseconds: 500);
    GestureBinding.instance.handlePointerEvent(PointerDownEvent(pointer: id, position: at, timeStamp: _clock));
    _clock += const Duration(milliseconds: 60);
    GestureBinding.instance.handlePointerEvent(PointerUpEvent(pointer: id, position: at, timeStamp: _clock));
    await _wait(250);
    return true;
  }

  /// Traces the model on the canvas, stroke by stroke.
  Future<bool> _draw(int run) async {
    final e = await _waitFor((e) => e.widget is HandwritingCanvas, run);
    if (e == null) return false;
    await _wait(900); // let the page transition finish so positions are final
    if (run != _run || !e.mounted) return false;
    final w = e.widget as HandwritingCanvas;
    final box = e.renderObject! as RenderBox;
    final strokes = guideStrokesFor(w.templateStrokes, w.referenceTemplate);
    final all = [for (final s in strokes) ...s];
    if (all.length < 2) return false;
    final wl = w.writingLines;
    final fit = TemplateFit.compute(
      fitPointsFor(all, wl?.ascender, wl?.baseline, descender: wl?.descender),
      box.size,
      templateScale: w.templateScale,
    );
    for (final s in strokes) {
      final pts = [for (final p in fit.mapAll(s)) box.localToGlobal(p)];
      final id = _pointer++;
      _clock += const Duration(milliseconds: 400);
      GestureBinding.instance.handlePointerEvent(PointerDownEvent(pointer: id, position: pts.first, timeStamp: _clock));
      for (var i = 1; i < pts.length; i++) {
        if (run != _run || !e.mounted) {
          GestureBinding.instance.handlePointerEvent(PointerCancelEvent(pointer: id, position: pts[i - 1]));
          return false;
        }
        _clock += const Duration(milliseconds: 24);
        GestureBinding.instance.handlePointerEvent(
          PointerMoveEvent(pointer: id, position: pts[i], delta: pts[i] - pts[i - 1], timeStamp: _clock),
        );
        await _wait(24);
      }
      _clock += const Duration(milliseconds: 24);
      GestureBinding.instance.handlePointerEvent(PointerUpEvent(pointer: id, position: pts.last, timeStamp: _clock));
      await _wait(300);
    }
    return true;
  }

  /// Home -> letter -> demonstration -> trace -> submit -> result -> Tutor
  /// insights. Stops quietly if a step cannot be done or the tour is cancelled.
  Future<void> run() async {
    final run = ++_run;
    bool live() => run == _run;
    navigator.currentState?.popUntil((r) => r.isFirst);
    step.value = '1 of 6. Home: start a session.';
    await _wait(1200);
    if (!live() || !await _tap('start-session', run)) return _end(run);
    step.value = '2 of 6. Choose a letter.';
    await _wait(1200);
    if (!live() || !await _tap('letter-tile-a-lower', run)) return _end(run);
    step.value = '3 of 6. Watch how the letter is written.';
    await _wait(900);
    if (!live() || !await _tap('show-me', run)) return _end(run);
    await _wait(3200);
    step.value = '4 of 6. Trace it (synthetic strokes follow the model).';
    if (!live() || !await _tap('start-tracing', run)) return _end(run);
    if (!live() || !await _draw(run)) return _end(run);
    step.value = '5 of 6. Submit and read the result (scripted score).';
    await _wait(500);
    if (!live() || !await _tap('submit', run)) return _end(run);
    await _wait(4500);
    if (!live()) return _end(run);
    step.value = '6 of 6. For adults: how the decision was made (demo script, no policy).';
    unawaited(navigator.currentState?.push(MaterialPageRoute<void>(builder: (_) => TutorInsightsScreen(api: api))));
    await _wait(6000);
    _end(run);
  }

  void _end(int run) {
    if (run == _run) step.value = null;
  }
}
