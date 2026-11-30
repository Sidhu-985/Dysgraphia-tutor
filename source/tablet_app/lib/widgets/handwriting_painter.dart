import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../models/stroke_point.dart';
import '../theme/app_theme.dart';
import 'template_geometry.dart';

/// The ink of one attempt, shared between the canvas (which adds points) and
/// the painter (which draws them). Changing it repaints the canvas layer
/// only: no widget rebuilds while the child writes.
///
/// The points held here are the raw captured points, exactly as they are
/// submitted. Smoothing and pressure-based width exist only in the paths
/// built for drawing ([pathFor], [segmentsFor]); they never write back.
class InkModel extends ChangeNotifier {
  /// Completed strokes, in order.
  final List<List<StrokePoint>> strokes = [];

  /// The stroke being drawn (a growable buffer; empty when the pen is up).
  List<StrokePoint> current = [];

  // Drawing caches for completed strokes, dropped whenever strokes change.
  final Map<List<StrokePoint>, Path> _paths = Map.identity();
  final Map<List<StrokePoint>, List<(Path, double)>> _segments = Map.identity();

  /// Call after any change to [strokes] or [current].
  void changed({bool strokesChanged = false}) {
    if (strokesChanged) {
      _paths.removeWhere((k, _) => !strokes.contains(k));
      _segments.removeWhere((k, _) => !strokes.contains(k));
    }
    notifyListeners();
  }

  Path cachedPath(List<StrokePoint> stroke) => _paths[stroke] ??= pathFor(stroke);
  List<(Path, double)> cachedSegments(List<StrokePoint> stroke) => _segments[stroke] ??= segmentsFor(stroke);

  /// Whether the device reported real pressure for every point of [stroke].
  static bool hasPressure(List<StrokePoint> stroke) => stroke.length >= 2 && stroke.every((p) => p.pressure != null);

  /// Ink width for a normalised pressure: 6 px (the fixed width used when
  /// there is no pressure) at 0.5, from 3.5 px to 8.5 px.
  static double widthFor(double pressure) => 3.5 + 5.0 * pressure.clamp(0.0, 1.0);

  /// A smooth path through the raw points: straight to the first midpoint,
  /// then one quadratic Bezier per point (control = the point, end = the
  /// midpoint to the next), then straight to the last point. Start and end
  /// are the exact captured positions.
  static Path pathFor(List<StrokePoint> s) {
    final path = Path()..moveTo(s.first.x, s.first.y);
    if (s.length == 2) return path..lineTo(s[1].x, s[1].y);
    path.lineTo((s[0].x + s[1].x) / 2, (s[0].y + s[1].y) / 2);
    for (var i = 1; i < s.length - 1; i++) {
      path.quadraticBezierTo(s[i].x, s[i].y, (s[i].x + s[i + 1].x) / 2, (s[i].y + s[i + 1].y) / 2);
    }
    return path..lineTo(s.last.x, s.last.y);
  }

  /// The same curve as [pathFor], split wherever the width changes. Each
  /// point's pressure sets the width of its piece (rounded to half a pixel);
  /// neighbouring pieces of equal width share one path, so a steady hand, or
  /// a device that reports a constant pressure, costs a single draw call.
  /// Only used when [hasPressure] is true.
  static List<(Path, double)> segmentsFor(List<StrokePoint> s) {
    Offset mid(int a, int b) => Offset((s[a].x + s[b].x) / 2, (s[a].y + s[b].y) / 2);
    double w(double pressure) => (widthFor(pressure) * 2).round() / 2;
    final out = <(Path, double)>[];
    Path? path;
    double? width;
    void piece(Offset from, double pressure, void Function(Path) draw) {
      final pw = w(pressure);
      if (path == null || pw != width) {
        path = Path()..moveTo(from.dx, from.dy);
        width = pw;
        out.add((path!, pw));
      }
      draw(path!);
    }

    final first = Offset(s[0].x, s[0].y), last = Offset(s.last.x, s.last.y);
    if (s.length == 2) {
      piece(first, (s[0].pressure! + s[1].pressure!) / 2, (p) => p.lineTo(last.dx, last.dy));
      return out;
    }
    final m0 = mid(0, 1);
    piece(first, s[0].pressure!, (p) => p.lineTo(m0.dx, m0.dy));
    for (var i = 1; i < s.length - 1; i++) {
      final a = mid(i - 1, i), b = mid(i, i + 1);
      piece(a, s[i].pressure!, (p) => p.quadraticBezierTo(s[i].x, s[i].y, b.dx, b.dy));
    }
    piece(mid(s.length - 2, s.length - 1), s.last.pressure!, (p) => p.lineTo(last.dx, last.dy));
    return out;
  }
}

/// Draws the paper, the writing lines, the guide, the hint or demonstration
/// when one is running, and the ink.
///
/// It repaints when [ink] changes or when the hint / demonstration animation
/// ticks (the `repaint` listenable), without rebuilding any widget.
class HandwritingPainter extends CustomPainter {
  final InkModel ink;

  /// Guide in canvas pixels, one list per pen stroke, in drawing order.
  final List<List<Offset>>? guideStrokes;

  /// Canvas y of the ascender, x-height and baseline (letters and words).
  /// Drawn in both modes: they are writing lines, not the tracing guide.
  final List<double>? writingLineYs;
  final bool showGuide;

  /// SHOW_HINT animation; the hint is drawn only while it is running.
  final Animation<double>? hint;

  /// REPLAY_STROKE_ANIMATION; drawn only while it is running.
  final Animation<double>? demo;

  /// Reduced motion: the whole demonstrated path is shown, with no moving dot.
  final ValueNotifier<bool>? demoStatic;

  HandwritingPainter({
    required this.ink,
    required this.guideStrokes,
    this.writingLineYs,
    required this.showGuide,
    this.hint,
    this.demo,
    this.demoStatic,
  }) : super(repaint: Listenable.merge([ink, hint, demo, demoStatic]));

  List<List<StrokePoint>> get strokes => ink.strokes;
  List<StrokePoint> get currentStroke => ink.current;

  static bool _running(Animation<double>? a) =>
      a != null && (a.status == AnimationStatus.forward || a.status == AnimationStatus.reverse);

  double? get hintProgress => _running(hint) ? hint!.value : null;
  double? get demoProgress => (demoStatic?.value ?? false) ? 1.0 : (_running(demo) ? demo!.value : null);

  @override
  void paint(Canvas canvas, Size size) {
    final hintProgress = this.hintProgress;
    final demoProgress = this.demoProgress;
    canvas.drawRect(Offset.zero & size, Paint()..color = AppColors.paper);
    final lines = writingLineYs;
    if (lines == null) {
      // Faint ruled lines give a writing-paper feel without competing with the
      // guide (shapes). Letters and words get real writing lines instead.
      final rule = Paint()
        ..color = AppColors.creamDeep
        ..strokeWidth = 1.5;
      for (var y = size.height / 6; y < size.height; y += size.height / 6) {
        canvas.drawLine(Offset(24, y), Offset(size.width - 24, y), rule);
      }
    }
    if (lines != null && lines.length >= 3) {
      // lined paper: solid ascender and baseline, dashed x-height (midline),
      // and a lighter descender line when the backend sends one
      final solid = Paint()
        ..color = AppColors.lavender.withAlpha(110)
        ..strokeWidth = 2.5;
      canvas.drawLine(Offset(16, lines[0]), Offset(size.width - 16, lines[0]), solid);
      canvas.drawLine(Offset(16, lines[2]), Offset(size.width - 16, lines[2]), solid..strokeWidth = 3.5);
      final dash = Paint()
        ..color = AppColors.lavender.withAlpha(110)
        ..strokeWidth = 2;
      for (var x = 16.0; x < size.width - 16; x += 22) {
        canvas.drawLine(Offset(x, lines[1]), Offset(math.min(x + 12, size.width - 16), lines[1]), dash);
      }
      if (lines.length >= 4) {
        final tail = Paint()
          ..color = AppColors.lavender.withAlpha(70)
          ..strokeWidth = 2;
        canvas.drawLine(Offset(16, lines[3]), Offset(size.width - 16, lines[3]), tail);
      }
    }

    final g = guideStrokes?.where((s) => s.length >= 2).toList();
    if (g != null && g.isNotEmpty) {
      if (showGuide || demoProgress != null || hintProgress != null) {
        final guidePaint = Paint()
          ..color = showGuide ? AppColors.guide : AppColors.guide.withAlpha(90)
          ..strokeWidth = 14
          ..style = PaintingStyle.stroke
          ..strokeCap = StrokeCap.round
          ..strokeJoin = StrokeJoin.round;
        for (final s in g) {
          canvas.drawPath(_path(s), guidePaint);
        }
      }
      if (hintProgress != null) _paintHint(canvas, g);
      if (demoProgress != null) _paintDemo(canvas, g, demoProgress);
    }

    final inkPaint = Paint()
      ..color = AppColors.ink
      ..strokeWidth = 6
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;
    void drawStroke(List<StrokePoint> stroke, {required bool cached}) {
      if (stroke.isEmpty) return;
      if (stroke.length == 1) {
        canvas.drawCircle(Offset(stroke[0].x, stroke[0].y), 3.5, Paint()..color = AppColors.ink);
        return;
      }
      if (InkModel.hasPressure(stroke)) {
        for (final (path, width) in cached ? ink.cachedSegments(stroke) : InkModel.segmentsFor(stroke)) {
          canvas.drawPath(path, inkPaint..strokeWidth = width);
        }
        inkPaint.strokeWidth = 6;
      } else {
        canvas.drawPath(cached ? ink.cachedPath(stroke) : InkModel.pathFor(stroke), inkPaint);
      }
    }

    for (final stroke in ink.strokes) {
      drawStroke(stroke, cached: true);
    }
    drawStroke(ink.current, cached: false);
  }

  Path _path(List<Offset> pts) {
    final path = Path()..moveTo(pts.first.dx, pts.first.dy);
    for (final p in pts.skip(1)) {
      path.lineTo(p.dx, p.dy);
    }
    return path;
  }

  /// SHOW_HINT: a start dot on every stroke (numbered in drawing order when
  /// there is more than one stroke) and direction arrows along each stroke.
  void _paintHint(Canvas canvas, List<List<Offset>> g) {
    final arrow = Paint()
      ..color = AppColors.lavender
      ..strokeWidth = 4
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round;
    final fractions = g.length == 1 ? const [0.2, 0.4, 0.6, 0.8] : const [0.35, 0.75];
    for (final s in g) {
      final walker = PolylineWalker(s);
      for (final f in fractions) {
        final (p, heading) = walker.at(f);
        const len = 18.0;
        final back = p - Offset(math.cos(heading), math.sin(heading)) * len;
        final left = p - Offset(math.cos(heading - 0.5), math.sin(heading - 0.5)) * 12;
        final right = p - Offset(math.cos(heading + 0.5), math.sin(heading + 0.5)) * 12;
        canvas.drawLine(back, p, arrow);
        canvas.drawLine(left, p, arrow);
        canvas.drawLine(right, p, arrow);
      }
    }
    for (var i = 0; i < g.length; i++) {
      final start = g[i].first;
      canvas.drawCircle(start, 16, Paint()..color = AppColors.startDot);
      if (g.length == 1) {
        canvas.drawCircle(start, 6, Paint()..color = Colors.white);
      } else {
        final tp = TextPainter(
          text: TextSpan(
            text: '${i + 1}',
            style: const TextStyle(color: Colors.white, fontSize: 18, fontWeight: FontWeight.w800),
          ),
          textDirection: TextDirection.ltr,
        )..layout();
        tp.paint(canvas, start - Offset(tp.width / 2, tp.height / 2));
      }
    }
  }

  /// REPLAY_STROKE_ANIMATION: the dot draws the strokes one after another,
  /// in order. Time is shared out by stroke length.
  void _paintDemo(Canvas canvas, List<List<Offset>> g, double f) {
    final walkers = [for (final s in g) PolylineWalker(s)];
    final total = walkers.fold<double>(0, (a, w) => a + w.length);
    var remaining = f.clamp(0.0, 1.0) * total;
    final trailPaint = Paint()
      ..color = AppColors.teal.withAlpha(140)
      ..strokeWidth = 8
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;
    Offset dot = g.first.first;
    for (final w in walkers) {
      if (w.length <= 0) continue;
      final frac = (remaining / w.length).clamp(0.0, 1.0);
      final trail = w.prefix(frac);
      if (trail.length >= 2) canvas.drawPath(_path(trail), trailPaint);
      dot = w.at(frac).$1;
      remaining -= w.length;
      if (remaining <= 0) break;
    }
    canvas.drawCircle(dot, 12, Paint()..color = AppColors.teal);
  }

  /// Repaints for ink and animation come through `repaint`; this only has
  /// to notice a different configuration.
  @override
  bool shouldRepaint(covariant HandwritingPainter old) =>
      !identical(old.ink, ink) ||
      !identical(old.guideStrokes, guideStrokes) ||
      !identical(old.writingLineYs, writingLineYs) ||
      old.showGuide != showGuide ||
      !identical(old.hint, hint) ||
      !identical(old.demo, demo) ||
      !identical(old.demoStatic, demoStatic);
}
