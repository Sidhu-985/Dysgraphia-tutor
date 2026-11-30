import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../models/bundled_catalogue.dart';
import '../models/exercise.dart';
import '../theme/app_theme.dart';
import 'letter_guide.dart';

/// Brand pieces: the logo mark, the wordmark, the pen-stroke motif used for
/// every illustration (hero, empty, loading, success, error) and the product
/// preview frame. All original, all drawn in code.

/// The logo: one continuous pen stroke (a loop that lands on the baseline)
/// between a start dot and an end dot, on a navy tile.
class AppLogoMark extends StatelessWidget {
  final double size;
  final bool onDark;

  const AppLogoMark({super.key, this.size = 52, this.onDark = true});

  @override
  Widget build(BuildContext context) => ExcludeSemantics(
    child: CustomPaint(
      size: Size.square(size),
      painter: LogoMarkPainter(onDark: onDark),
    ),
  );
}

class LogoMarkPainter extends CustomPainter {
  final bool onDark;

  const LogoMarkPainter({this.onDark = true});

  @override
  void paint(Canvas canvas, Size size) {
    final s = size.shortestSide;
    final tile = RRect.fromRectAndRadius(Offset.zero & size, Radius.circular(s * 0.28));
    canvas.drawRRect(tile, Paint()..color = onDark ? Colors.white : AppColors.navy);
    final ink = onDark ? AppColors.navy : Colors.white;
    // baseline
    canvas.drawLine(
      Offset(s * 0.18, s * 0.70),
      Offset(s * 0.82, s * 0.70),
      Paint()
        ..color = ink.withValues(alpha: 0.18)
        ..strokeWidth = s * 0.035
        ..strokeCap = StrokeCap.round,
    );
    final path = Path()
      ..moveTo(s * 0.22, s * 0.70)
      ..cubicTo(s * 0.48, s * 0.70, s * 0.66, s * 0.22, s * 0.48, s * 0.26)
      ..cubicTo(s * 0.32, s * 0.30, s * 0.46, s * 0.70, s * 0.78, s * 0.70);
    canvas.drawPath(
      path,
      Paint()
        ..color = AppColors.brandTeal
        ..style = PaintingStyle.stroke
        ..strokeWidth = s * 0.085
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round,
    );
    canvas.drawCircle(Offset(s * 0.22, s * 0.70), s * 0.065, Paint()..color = ink);
    canvas.drawCircle(Offset(s * 0.78, s * 0.70), s * 0.045, Paint()..color = AppColors.primary);
  }

  @override
  bool shouldRepaint(covariant LogoMarkPainter old) => old.onDark != onDark;
}

/// Logo mark plus the product name.
class AppWordmark extends StatelessWidget {
  final bool onDark;
  final double markSize;

  const AppWordmark({super.key, this.onDark = true, this.markSize = 44});

  @override
  Widget build(BuildContext context) => Row(
    mainAxisSize: MainAxisSize.min,
    children: [
      AppLogoMark(size: markSize, onDark: onDark),
      SizedBox(width: markSize * 0.3),
      Flexible(
        child: Semantics(
          header: true,
          child: Text(
            'Dysgraphia Tutor',
            style: TextStyle(
              fontFamily: kAppFontFamily,
              fontSize: markSize * 0.44,
              fontWeight: FontWeight.w700,
              letterSpacing: -0.2,
              color: onDark ? Colors.white : AppColors.ink,
            ),
          ),
        ),
      ),
    ],
  );
}

/// The one illustration style: a single continuous teal pen stroke with a
/// start dot and an end dot on faint four-line paper. It draws itself once
/// (static under reduced motion). Decorative only; it is not learner data.
class AppStrokeMotif extends StatelessWidget {
  final bool onDark;
  final int loops;

  const AppStrokeMotif({super.key, this.onDark = false, this.loops = 3});

  @override
  Widget build(BuildContext context) => ExcludeSemantics(
    child: TweenAnimationBuilder<double>(
      tween: Tween(begin: 0, end: 1),
      duration: AppMotion.duration(context, AppMotion.reveal),
      curve: Curves.easeInOutCubic,
      builder: (_, t, _) => CustomPaint(
        painter: _MotifPainter(t, onDark: onDark, loops: loops),
        size: Size.infinite,
      ),
    ),
  );
}

class _MotifPainter extends CustomPainter {
  final double t;
  final bool onDark;
  final int loops;

  _MotifPainter(this.t, {required this.onDark, required this.loops});

  @override
  void paint(Canvas canvas, Size size) {
    if (size.isEmpty) return;
    final rule = onDark ? Colors.white : AppColors.primary;
    final top = size.height * 0.12, mid = size.height * 0.5, base = size.height * 0.88;
    final line = Paint()..strokeWidth = 1.5;
    canvas.drawLine(Offset(0, top), Offset(size.width, top), line..color = rule.withValues(alpha: 0.18));
    canvas.drawLine(Offset(0, base), Offset(size.width, base), line..color = rule.withValues(alpha: 0.32));
    for (var x = 0.0; x < size.width; x += 16) {
      canvas.drawLine(
        Offset(x, mid),
        Offset(math.min(x + 8, size.width), mid),
        line..color = rule.withValues(alpha: 0.18),
      );
    }
    final h = base - top;
    const pad = 14.0;
    final step = (size.width - pad * 2) / loops;
    final path = Path()..moveTo(pad, base);
    for (var i = 0; i < loops; i++) {
      final x0 = pad + step * i;
      path.cubicTo(x0 + step * 0.55, base, x0 + step * 0.85, top - h * 0.05, x0 + step * 0.5, top + h * 0.08);
      path.cubicTo(x0 + step * 0.2, top + h * 0.2, x0 + step * 0.45, base, x0 + step, base);
    }
    final metric = path.computeMetrics().first;
    final w = math.max(3.0, size.height * 0.055);
    canvas.drawPath(
      metric.extractPath(0, metric.length * t),
      Paint()
        ..color = onDark ? AppColors.brandTeal : AppColors.secondary
        ..style = PaintingStyle.stroke
        ..strokeWidth = w
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round,
    );
    final dot = onDark ? Colors.white : AppColors.ink;
    canvas.drawCircle(Offset(pad, base), w * 1.5, Paint()..color = dot);
    final tip = metric.getTangentForOffset(metric.length * t);
    if (tip != null) canvas.drawCircle(tip.position, w * 1.1, Paint()..color = AppColors.primary);
  }

  @override
  bool shouldRepaint(covariant _MotifPainter old) => old.t != t || old.onDark != onDark || old.loops != loops;
}

/// Home hero preview: a tablet frame showing the real letter demonstration
/// (the app's own [LetterGuide] widget drawing the bundled stroke model of a
/// letter, once). It is the product itself at small size, not a picture of
/// it, and it shows no learner data.
class ProductPreview extends StatelessWidget {
  final String exerciseId;

  const ProductPreview({super.key, this.exerciseId = 'letter_lower_a'});

  @override
  Widget build(BuildContext context) {
    return Semantics(
      image: true,
      label: 'Preview: the tutor shows how a letter is written, stroke by stroke.',
      child: ExcludeSemantics(
        child: Transform.rotate(
          angle: -0.045,
          child: AspectRatio(
            aspectRatio: 4 / 3,
            child: Container(
              padding: const EdgeInsets.all(10),
              decoration: BoxDecoration(
                color: const Color(0xFF0B1626),
                borderRadius: BorderRadius.circular(30),
                border: Border.all(color: Colors.white.withValues(alpha: 0.16)),
                boxShadow: AppShadows.overlay,
              ),
              child: ClipRRect(
                borderRadius: BorderRadius.circular(21),
                child: ColoredBox(
                  color: AppColors.paper,
                  child: FutureBuilder<Exercise?>(
                    future: BundledCatalogue.byId(exerciseId),
                    builder: (context, snap) => _PreviewBody(exercise: snap.data),
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _PreviewBody extends StatelessWidget {
  final Exercise? exercise;

  const _PreviewBody({required this.exercise});

  @override
  Widget build(BuildContext context) {
    final ex = exercise;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
          decoration: const BoxDecoration(
            border: Border(bottom: BorderSide(color: AppColors.hairline)),
          ),
          child: Row(
            children: [
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                decoration: BoxDecoration(color: AppColors.secondarySoft, borderRadius: BorderRadius.circular(999)),
                child: const Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(Icons.play_arrow_rounded, size: 14, color: AppColors.secondary),
                    SizedBox(width: 3),
                    Text(
                      'Show me how',
                      style: TextStyle(fontSize: 11, fontWeight: FontWeight.w600, color: AppColors.secondary),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  ex?.target == null ? 'Stroke order' : 'How to write ${ex!.target}',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w700, color: AppColors.ink),
                ),
              ),
            ],
          ),
        ),
        Expanded(
          child: ex == null
              ? const SizedBox.shrink()
              : TweenAnimationBuilder<double>(
                  tween: Tween(begin: 0, end: 1),
                  duration: AppMotion.duration(context, const Duration(milliseconds: 2200)),
                  curve: Curves.easeInOut,
                  builder: (_, t, _) => Padding(
                    padding: const EdgeInsets.all(6),
                    // The real demonstration widget, drawing the real stroke model.
                    child: LetterGuide(strokes: ex.guideStrokes, lines: ex.writingLines, progress: t),
                  ),
                ),
        ),
      ],
    );
  }
}
