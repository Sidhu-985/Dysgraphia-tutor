import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../theme/app_theme.dart';

/// Line chart of the practice scores the backend recorded in this session.
/// Draws only the values it is given. It never interpolates, smooths or
/// extrapolates: straight segments join the real points, and the tinted
/// area is simply the region under those segments. The chart reveals from
/// left to right once (instant under reduced motion).
class ScoreChart extends StatelessWidget {
  final List<double> scores;

  const ScoreChart({super.key, required this.scores});

  /// Index of the best score (the first one, when several tie), or null.
  static int? bestIndex(List<double> scores) {
    if (scores.isEmpty) return null;
    var best = 0;
    for (var i = 1; i < scores.length; i++) {
      if (scores[i] > scores[best]) best = i;
    }
    return best;
  }

  /// One plain sentence about the scores. It states what the numbers are
  /// (best, and which attempt) and never claims improvement.
  static String? takeaway(List<double> scores) {
    final b = bestIndex(scores);
    if (b == null) return null;
    final best = (scores[b].clamp(0.0, 1.0) * 100).round();
    if (scores.length == 1) return 'One attempt so far, with a practice score of $best.';
    return 'Best practice score so far: $best, on attempt ${b + 1} of ${scores.length}.';
  }

  @override
  Widget build(BuildContext context) {
    final pcts = scores.map((s) => (s.clamp(0.0, 1.0) * 100).round()).join(', ');
    final take = takeaway(scores);
    return Semantics(
      label: 'Practice scores for each attempt: $pcts percent.${take == null ? '' : ' $take'}',
      child: TweenAnimationBuilder<double>(
        tween: Tween(begin: 0, end: 1),
        duration: AppMotion.duration(context, AppMotion.reveal),
        curve: AppMotion.curve,
        builder: (_, t, _) => CustomPaint(painter: _ScorePainter(scores, t), size: Size.infinite),
      ),
    );
  }
}

class _ScorePainter extends CustomPainter {
  final List<double> scores;
  final double reveal;

  _ScorePainter(this.scores, [this.reveal = 1.0]);

  @override
  void paint(Canvas canvas, Size size) {
    const left = 44.0, bottom = 28.0, top = 30.0, right = 16.0;
    final w = size.width - left - right, h = size.height - top - bottom;
    if (w <= 0 || h <= 0) return;
    final grid = Paint()
      ..color = AppColors.creamDeep
      ..strokeWidth = 1.5;
    final tp = TextPainter(textDirection: TextDirection.ltr);
    for (final v in const [0, 50, 100]) {
      final y = top + h * (1 - v / 100);
      canvas.drawLine(Offset(left, y), Offset(left + w, y), grid);
      tp.text = TextSpan(
        text: '$v%',
        style: const TextStyle(fontSize: 13, color: AppColors.inkMuted),
      );
      tp.layout();
      tp.paint(canvas, Offset(left - tp.width - 6, y - tp.height / 2));
    }
    if (scores.isEmpty) return;
    final n = scores.length;
    Offset at(int i) => Offset(left + (n == 1 ? w / 2 : w * i / (n - 1)), top + h * (1 - scores[i].clamp(0.0, 1.0)));
    final line = Paint()
      ..color = AppColors.primary
      ..strokeWidth = 3.5
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;
    final path = Path()..moveTo(at(0).dx, at(0).dy);
    for (var i = 1; i < n; i++) {
      path.lineTo(at(i).dx, at(i).dy);
    }
    canvas.save();
    canvas.clipRect(Rect.fromLTRB(0, 0, left + w * reveal + 8, size.height));
    if (n > 1) {
      final area = Path.from(path)
        ..lineTo(at(n - 1).dx, top + h)
        ..lineTo(at(0).dx, top + h)
        ..close();
      canvas.drawPath(
        area,
        Paint()
          ..shader = LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [AppColors.primary.withValues(alpha: 0.16), AppColors.primary.withValues(alpha: 0.0)],
          ).createShader(Rect.fromLTWH(left, top, w, h)),
      );
    }
    canvas.drawPath(path, line);
    final step = math.max(1, (n / 10).ceil());
    for (var i = 0; i < n; i++) {
      canvas.drawCircle(at(i), 6, Paint()..color = AppColors.primary);
      canvas.drawCircle(at(i), 3, Paint()..color = Colors.white);
      if (i % step == 0 || i == n - 1) {
        tp.text = TextSpan(
          text: '${i + 1}',
          style: const TextStyle(fontSize: 13, color: AppColors.inkMuted),
        );
        tp.layout();
        tp.paint(canvas, Offset(at(i).dx - tp.width / 2, top + h + 6));
      }
    }
    // The best attempt, marked with a ring and its value. Drawn once the
    // reveal has passed it.
    final b = ScoreChart.bestIndex(scores);
    if (b != null && n > 1 && reveal >= 1) {
      final p = at(b);
      canvas.drawCircle(
        p,
        10,
        Paint()
          ..color = AppColors.secondary
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2.5,
      );
      tp.text = TextSpan(
        text: 'Best ${(scores[b].clamp(0.0, 1.0) * 100).round()}',
        style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w700, color: AppColors.secondary),
      );
      tp.layout();
      final x = (p.dx - tp.width / 2).clamp(left, left + w - tp.width).toDouble();
      tp.paint(canvas, Offset(x, math.max(0, p.dy - 14 - tp.height)));
    }
    canvas.restore();
  }

  @override
  bool shouldRepaint(covariant _ScorePainter old) => old.scores != scores || old.reveal != reveal;
}
