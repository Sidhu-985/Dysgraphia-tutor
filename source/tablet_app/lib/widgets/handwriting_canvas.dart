import 'dart:math' as math;

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';

import '../models/exercise.dart';
import '../models/exercise_instruction.dart';
import '../models/stroke_point.dart';
import 'handwriting_painter.dart';
import 'template_geometry.dart';

export 'handwriting_painter.dart' show HandwritingPainter, InkModel;

/// Captures raw stylus/touch input as strokes of [StrokePoint]s and draws
/// them over the exercise guide.
///
/// Capture rules (Phase B/C data-integrity fixes):
///  * Uses raw [Listener] pointer events, not a pan gesture recogniser. The
///    old GestureDetector dropped the first few pixels of every stroke
///    (pan slop) and ignored taps entirely, so dots and short strokes were lost.
///  * `t` comes from the **device event timestamp** ([PointerEvent.timeStamp]),
///    relative to the first pointer-down of the attempt. It is not taken from
///    a UI-thread stopwatch, which adds frame-scheduling jitter.
///  * `pressure` is normalised to [0, 1] only when the device reports a real
///    range (pressureMax > pressureMin). Otherwise it is null. No value is invented.
///  * Only one pointer draws at a time. If a stylus touches down while a
///    finger or palm is drawing, the touch stroke is dropped and the stylus
///    takes over (simple palm rejection).
///
/// This widget does no scoring and makes no network calls.
class HandwritingCanvas extends StatefulWidget {
  final List<List<double>>? referenceTemplate; // exercise template coords (0-100)

  /// The guide as separate pen strokes (letters and words). When given, it
  /// is drawn instead of [referenceTemplate], one stroke at a time, so no
  /// false connecting lines appear between strokes.
  final List<List<List<double>>>? templateStrokes;

  /// Letters and words: ascender / x-height / baseline drawn as lined paper,
  /// and used to size the guide (see fitPointsFor).
  final WritingLines? writingLines;

  /// Screen-reader label for the writing area (built from the instruction).
  final String semanticLabel;
  final ValueChanged<List<List<StrokePoint>>> onStrokesChanged;
  final double templateScale;

  /// "tracing": guide drawn on the canvas. "free_writing": guide hidden.
  final String mode;
  final bool enabled;

  const HandwritingCanvas({
    super.key,
    this.referenceTemplate,
    this.templateStrokes,
    this.writingLines,
    this.semanticLabel = 'Writing area. Trace the shape with your finger or stylus.',
    required this.onStrokesChanged,
    this.templateScale = 1.0,
    this.mode = 'tracing',
    this.enabled = true,
  });

  @override
  State<HandwritingCanvas> createState() => HandwritingCanvasState();
}

class HandwritingCanvasState extends State<HandwritingCanvas> with TickerProviderStateMixin {
  /// The ink. Pointer events change it and it repaints the canvas layer
  /// directly; the widget is not rebuilt while the child writes.
  final InkModel _ink = InkModel();
  List<List<StrokePoint>> get _strokes => _ink.strokes;
  List<StrokePoint> get _currentStroke => _ink.current;
  set _currentStroke(List<StrokePoint> v) => _ink.current = v;
  int _nextStrokeId = 0;
  int? _activePointer;
  PointerDeviceKind? _activeKind;
  Duration? _attemptOrigin;
  final Set<String> _pointerKindsSeen = {};

  /// Device kinds of strokes that were actually kept (completed), so a
  /// rejected palm can be forgotten without forgetting a real touch stroke.
  final Set<String> _keptKinds = {};
  Size _canvasSize = Size.zero;
  final ValueNotifier<bool> _demoStaticN = ValueNotifier(false);
  bool get _demoStatic => _demoStaticN.value;
  set _demoStatic(bool v) => _demoStaticN.value = v;

  // The painter listens to these directly (CustomPainter `repaint:`), so a
  // hint or demonstration repaints the canvas without rebuilding widgets.
  late final AnimationController _demo = AnimationController(vsync: this, duration: const Duration(seconds: 3));
  late final AnimationController _hint = AnimationController(vsync: this, duration: const Duration(seconds: 8));

  // Guide geometry, recomputed only when its inputs change.
  Object? _fitKey;
  List<List<Offset>>? _guide;
  List<double>? _lineYs;

  @override
  void dispose() {
    _demo.dispose();
    _hint.dispose();
    _demoStaticN.dispose();
    _ink.dispose();
    super.dispose();
  }

  List<List<StrokePoint>> get strokes => List.unmodifiable(_strokes);
  List<StrokePoint> get flattenedPoints => _strokes.expand((s) => s).toList();
  bool get isDemoPlaying => _demo.isAnimating || _demoStatic;
  bool get isHintVisible => _hint.isAnimating;

  /// Facts about how this attempt was captured (sent as `capture` metadata).
  Map<String, dynamic> captureMetadata() {
    final kinds = _pointerKindsSeen;
    final kind = kinds.length == 1 ? kinds.first : 'unknown';
    return {
      'pointer_kind': kind,
      'pressure_supported': _strokes.expand((s) => s).any((p) => p.pressure != null),
      'canvas_width': _canvasSize.width,
      'canvas_height': _canvasSize.height,
    };
  }

  void clear() {
    _strokes.clear();
    _currentStroke = [];
    _activePointer = null;
    _ink.changed(strokesChanged: true);
    widget.onStrokesChanged(strokes);
  }

  void undoLastStroke() {
    if (_currentStroke.isNotEmpty) {
      _currentStroke = [];
      _activePointer = null;
    } else if (_strokes.isNotEmpty) {
      _strokes.removeLast();
    }
    _ink.changed(strokesChanged: true);
    widget.onStrokesChanged(strokes);
  }

  /// Full reset for a new attempt: clears strokes and the time origin, so
  /// `t` restarts at 0 on the next pointer-down.
  void retry() {
    _strokes.clear();
    _currentStroke = [];
    _nextStrokeId = 0;
    _activePointer = null;
    _attemptOrigin = null;
    _pointerKindsSeen.clear();
    _keptKinds.clear();
    _demo.value = 0;
    _hint.value = 0;
    _demoStatic = false;
    _ink.changed(strokesChanged: true);
    widget.onStrokesChanged(strokes);
  }

  /// REPLAY_STROKE_ANIMATION: a dot traces the guide once (3 s).
  void playDemo({bool reducedMotion = false}) {
    if (reducedMotion) {
      // No moving dot: show the whole demonstrated path for 3 s instead.
      _demoStatic = true;
      Future.delayed(const Duration(seconds: 3), () {
        if (mounted) _demoStatic = false;
      });
    } else {
      _demo.forward(from: 0);
    }
  }

  /// SHOW_HINT: start point and direction arrows for [seconds].
  void showHint({int seconds = 8}) {
    _hint.duration = Duration(seconds: seconds);
    _hint.forward(from: 0);
  }

  static String _kindName(PointerDeviceKind k) {
    switch (k) {
      case PointerDeviceKind.stylus:
      case PointerDeviceKind.invertedStylus:
        return 'stylus';
      case PointerDeviceKind.touch:
        return 'touch';
      case PointerDeviceKind.mouse:
        return 'mouse';
      default:
        return 'unknown';
    }
  }

  static bool _isStylus(PointerDeviceKind k) => k == PointerDeviceKind.stylus || k == PointerDeviceKind.invertedStylus;

  /// Normalised pressure, or null when the device reports no pressure range.
  static double? pressureOf(PointerEvent e) {
    if (e.pressureMax <= e.pressureMin) return null;
    return ((e.pressure - e.pressureMin) / (e.pressureMax - e.pressureMin)).clamp(0.0, 1.0).toDouble();
  }

  double _t(PointerEvent e) {
    _attemptOrigin ??= e.timeStamp;
    final us = (e.timeStamp - _attemptOrigin!).inMicroseconds;
    return math.max(0, us) / 1e6;
  }

  StrokePoint _point(PointerEvent e, {bool start = false}) => StrokePoint(
    x: e.localPosition.dx,
    y: e.localPosition.dy,
    t: _t(e),
    pressure: pressureOf(e),
    strokeId: _nextStrokeId,
    isStrokeStart: start,
  );

  void _onDown(PointerDownEvent e) {
    if (!widget.enabled) return;
    if (_activePointer != null) {
      // Palm rejection: a stylus wins over an in-progress touch stroke.
      if (_isStylus(e.kind) && _activeKind != null && !_isStylus(_activeKind!)) {
        _currentStroke = [];
        // The rejected touch contributed no points, so it must not describe
        // the attempt either: forget its device kind unless a kept stroke
        // was drawn with it, and let the stylus start the clock when nothing
        // has been kept yet.
        final rejected = _kindName(_activeKind!);
        if (!_keptKinds.contains(rejected)) _pointerKindsSeen.remove(rejected);
        if (_keptKinds.isEmpty) _attemptOrigin = null;
      } else {
        return; // ignore extra fingers
      }
    }
    _activePointer = e.pointer;
    _activeKind = e.kind;
    _pointerKindsSeen.add(_kindName(e.kind));
    _currentStroke = [_point(e, start: true)];
    _ink.changed();
  }

  void _onMove(PointerMoveEvent e) {
    if (e.pointer != _activePointer) return;
    // Append to the stroke buffer in place: no copy of the stroke per move.
    _currentStroke.add(_point(e));
    _ink.changed();
  }

  void _finishStroke() {
    if (_currentStroke.isEmpty) return;
    final last = _currentStroke.removeLast();
    final closed = StrokePoint(
      x: last.x,
      y: last.y,
      t: last.t,
      pressure: last.pressure,
      strokeId: last.strokeId,
      isStrokeStart: last.isStrokeStart,
      isStrokeEnd: true,
    );
    if (_activeKind != null) _keptKinds.add(_kindName(_activeKind!));
    _strokes.add(_currentStroke..add(closed));
    _currentStroke = [];
    _nextStrokeId += 1;
    _ink.changed(strokesChanged: true);
    widget.onStrokesChanged(strokes);
  }

  void _onUp(PointerUpEvent e) {
    if (e.pointer != _activePointer) return;
    _activePointer = null;
    _finishStroke();
  }

  void _onCancel(PointerCancelEvent e) {
    if (e.pointer != _activePointer) return;
    _activePointer = null;
    _currentStroke = []; // an OS-cancelled stroke is discarded, not completed
    _ink.changed();
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        _canvasSize = Size(constraints.maxWidth, constraints.maxHeight);
        _computeGuide();
        return Semantics(
          label: widget.semanticLabel,
          child: Listener(
            behavior: HitTestBehavior.opaque,
            onPointerDown: _onDown,
            onPointerMove: _onMove,
            onPointerUp: _onUp,
            onPointerCancel: _onCancel,
            // Its own layer: ink repaints do not repaint the rest of the screen.
            child: RepaintBoundary(
              child: CustomPaint(
                size: Size.infinite,
                painter: HandwritingPainter(
                  ink: _ink,
                  guideStrokes: _guide,
                  writingLineYs: _lineYs,
                  showGuide: guideVisibleFor(widget.mode),
                  hint: _hint,
                  demo: _demo,
                  demoStatic: _demoStaticN,
                ),
              ),
            ),
          ),
        );
      },
    );
  }

  /// Fits the guide to the canvas. Cached: the result is reused (same list
  /// objects) until the template, the writing lines, the scale or the canvas
  /// size changes, so the painter can tell that nothing moved.
  void _computeGuide() {
    final wl = widget.writingLines;
    final key = (widget.templateStrokes, widget.referenceTemplate, wl, widget.templateScale, _canvasSize);
    if (key == _fitKey) return;
    _fitKey = key;
    _guide = null;
    _lineYs = null;
    final strokes = guideStrokesFor(widget.templateStrokes, widget.referenceTemplate);
    final all = [for (final s in strokes) ...s];
    if (all.length >= 2 && !_canvasSize.isEmpty) {
      final fit = TemplateFit.compute(
        fitPointsFor(all, wl?.ascender, wl?.baseline, descender: wl?.descender),
        _canvasSize,
        templateScale: widget.templateScale,
      );
      _guide = [for (final s in strokes) fit.mapAll(s)];
      if (wl != null) {
        _lineYs = [
          for (final y in wl.all) fit.map([all.first[0], y]).dy,
        ];
      }
    }
  }
}

/// Strokes to use as the guide: [templateStrokes] when every stroke has at
/// least two points, otherwise the single [referenceTemplate] polyline.
List<List<List<double>>> guideStrokesFor(
  List<List<List<double>>>? templateStrokes,
  List<List<double>>? referenceTemplate,
) {
  if (templateStrokes != null && templateStrokes.isNotEmpty && templateStrokes.every((s) => s.length >= 2)) {
    return templateStrokes;
  }
  if (referenceTemplate != null && referenceTemplate.length >= 2) return [referenceTemplate];
  return const [];
}
