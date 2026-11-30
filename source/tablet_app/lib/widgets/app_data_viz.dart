import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../theme/app_theme.dart';

/// Data-display components. Each one draws only the values it is given: no
/// smoothing, no estimates, no placeholder numbers. Animations run from zero
/// to the real value once and are instant under reduced motion.

/// Circular score dial (0-100) with the number in the middle.
class ScoreDial extends StatelessWidget {
  /// 0-100, as the backend reported it.
  final double score;
  final double size;
  final String caption;
  final Color color;

  const ScoreDial({
    super.key,
    required this.score,
    this.size = 132,
    this.caption = 'out of 100',
    this.color = AppColors.primary,
  });

  @override
  Widget build(BuildContext context) {
    final target = score.clamp(0.0, 100.0).toDouble();
    return Semantics(
      label: 'Practice score ${target.round()} out of 100',
      child: ExcludeSemantics(
        child: TweenAnimationBuilder<double>(
          tween: Tween(begin: 0, end: target),
          duration: AppMotion.duration(context, AppMotion.reveal),
          curve: AppMotion.curve,
          builder: (context, v, _) => SizedBox(
            width: size,
            height: size,
            child: CustomPaint(
              painter: _DialPainter(v / 100, color),
              child: Center(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text('${v.round()}', style: AppType.metric.copyWith(fontSize: size * 0.30)),
                    Text(
                      caption,
                      style: TextStyle(fontSize: math.max(12, size * 0.095), color: AppColors.inkMuted, height: 1.2),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _DialPainter extends CustomPainter {
  final double fraction;
  final Color color;

  _DialPainter(this.fraction, this.color);

  @override
  void paint(Canvas canvas, Size size) {
    final stroke = size.shortestSide * 0.085;
    final rect = (Offset.zero & size).deflate(stroke / 2);
    const start = -math.pi * 1.25, sweep = math.pi * 1.5; // 270 degree gauge, open at the bottom
    final track = Paint()
      ..color = AppColors.track
      ..style = PaintingStyle.stroke
      ..strokeWidth = stroke
      ..strokeCap = StrokeCap.round;
    canvas.drawArc(rect, start, sweep, false, track);
    if (fraction > 0) {
      canvas.drawArc(rect, start, sweep * fraction.clamp(0.0, 1.0), false, track..color = color);
    }
  }

  @override
  bool shouldRepaint(covariant _DialPainter old) => old.fraction != fraction || old.color != color;
}

/// One labelled 0-1 component of a score ("Shape", "Stroke count", ...).
class ComponentBar extends StatelessWidget {
  final String label;

  /// 0-1 as reported; null means the backend had no value (e.g. no pressure
  /// data), shown as "not measured" rather than as zero.
  final double? value;
  final Color color;
  final TextStyle? labelStyle;

  const ComponentBar({
    super.key,
    required this.label,
    required this.value,
    this.color = AppColors.primary,
    this.labelStyle,
  });

  @override
  Widget build(BuildContext context) {
    final v = value?.clamp(0.0, 1.0).toDouble();
    final style = labelStyle ?? Theme.of(context).textTheme.bodyMedium!;
    return Semantics(
      label: v == null ? '$label: not measured' : '$label: ${(v * 100).round()} percent',
      child: ExcludeSemantics(
        child: Row(
          children: [
            Expanded(
              flex: 5,
              child: Text(label, style: style, maxLines: 1, overflow: TextOverflow.ellipsis),
            ),
            const SizedBox(width: AppSpacing.sm),
            Expanded(
              flex: 6,
              child: v == null
                  ? Text('not measured', style: style.copyWith(color: AppColors.inkMuted))
                  : ClipRRect(
                      borderRadius: BorderRadius.circular(6),
                      child: TweenAnimationBuilder<double>(
                        tween: Tween(begin: 0, end: v),
                        duration: AppMotion.duration(context, AppMotion.reveal),
                        curve: AppMotion.curve,
                        builder: (_, a, _) => LinearProgressIndicator(
                          value: a,
                          minHeight: 8,
                          backgroundColor: AppColors.track,
                          color: color,
                        ),
                      ),
                    ),
            ),
            SizedBox(
              width: 44,
              child: Text(
                v == null ? '' : '${(v * 100).round()}',
                textAlign: TextAlign.right,
                style: style.copyWith(fontWeight: FontWeight.w600, fontFeatures: const [FontFeature.tabularFigures()]),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

enum BadgeTone { neutral, info, success, warning, error, learning }

/// Compact status badge: always an icon AND words, never colour alone.
class AppBadge extends StatelessWidget {
  final String label;
  final IconData icon;
  final BadgeTone tone;
  final bool adult;

  /// Replace the tone's colours (both or neither), for a surface with its
  /// own palette such as the adult dark view. The caller owns the contrast.
  final Color? background;
  final Color? foreground;

  const AppBadge({
    super.key,
    required this.label,
    required this.icon,
    this.tone = BadgeTone.neutral,
    this.adult = false,
    this.background,
    this.foreground,
  });

  @override
  Widget build(BuildContext context) {
    final (Color toneBg, Color toneFg) = switch (tone) {
      BadgeTone.neutral => (AppColors.softBlue, AppColors.inkMuted),
      BadgeTone.info => (AppColors.primarySoft, AppColors.primaryDeep),
      BadgeTone.success => (AppColors.successSoft, AppColors.successInk),
      BadgeTone.warning => (AppColors.warningSoft, AppColors.warningInk),
      BadgeTone.error => (AppColors.errorSoft, AppColors.errorInk),
      BadgeTone.learning => (AppColors.secondarySoft, AppColors.secondary),
    };
    final bg = background ?? toneBg, fg = foreground ?? toneFg;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
      decoration: BoxDecoration(color: bg, borderRadius: BorderRadius.circular(999)),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: 16, color: fg),
          const SizedBox(width: 6),
          Flexible(
            child: Text(
              label,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontFamily: adult ? kAdultFontFamily : kAppFontFamily,
                fontSize: 13.5,
                fontWeight: FontWeight.w600,
                color: fg,
                height: 1.2,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Placeholder block shown while real content loads. A slow opacity pulse;
/// static under reduced motion.
class AppSkeleton extends StatefulWidget {
  final double? width;
  final double height;
  final double radius;

  const AppSkeleton({super.key, this.width, this.height = 16, this.radius = 10});

  @override
  State<AppSkeleton> createState() => _AppSkeletonState();
}

class _AppSkeletonState extends State<AppSkeleton> with SingleTickerProviderStateMixin {
  late final AnimationController _c = AnimationController(vsync: this, duration: const Duration(milliseconds: 1100));

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (AppMotion.reduced(context)) {
      _c.stop();
      _c.value = 0.5;
    } else if (!_c.isAnimating) {
      _c.repeat(reverse: true);
    }
  }

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => ExcludeSemantics(
    child: FadeTransition(
      opacity: Tween(begin: 0.45, end: 1.0).animate(_c),
      child: Container(
        width: widget.width,
        height: widget.height,
        decoration: BoxDecoration(color: AppColors.track, borderRadius: BorderRadius.circular(widget.radius)),
      ),
    ),
  );
}

/// A tick that draws itself once inside a soft circle (completion, mastery).
class AppSuccessCheck extends StatelessWidget {
  final double size;

  const AppSuccessCheck({super.key, this.size = 96});

  @override
  Widget build(BuildContext context) => ExcludeSemantics(
    child: TweenAnimationBuilder<double>(
      tween: Tween(begin: 0, end: 1),
      duration: AppMotion.duration(context, AppMotion.reveal),
      curve: AppMotion.curve,
      builder: (_, t, _) => CustomPaint(size: Size.square(size), painter: _CheckPainter(t)),
    ),
  );
}

class _CheckPainter extends CustomPainter {
  final double t;

  _CheckPainter(this.t);

  @override
  void paint(Canvas canvas, Size size) {
    final c = size.center(Offset.zero), r = size.shortestSide / 2;
    canvas.drawCircle(c, r * (0.85 + 0.15 * t), Paint()..color = AppColors.successSoft);
    canvas.drawCircle(
      c,
      r * 0.62,
      Paint()
        ..color = AppColors.success
        ..style = PaintingStyle.fill,
    );
    final path = Path()
      ..moveTo(c.dx - r * 0.26, c.dy + r * 0.02)
      ..lineTo(c.dx - r * 0.07, c.dy + r * 0.21)
      ..lineTo(c.dx + r * 0.28, c.dy - r * 0.18);
    final metric = path.computeMetrics().first;
    canvas.drawPath(
      metric.extractPath(0, metric.length * t),
      Paint()
        ..color = Colors.white
        ..style = PaintingStyle.stroke
        ..strokeWidth = r * 0.12
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round,
    );
  }

  @override
  bool shouldRepaint(covariant _CheckPainter old) => old.t != t;
}

/// Thin ring showing a real fraction (e.g. letters practised of 26).
class ProgressRing extends StatelessWidget {
  final double fraction;
  final double size;
  final Color color;
  final Widget? child;

  const ProgressRing({super.key, required this.fraction, this.size = 64, this.color = AppColors.brandTeal, this.child});

  @override
  Widget build(BuildContext context) => TweenAnimationBuilder<double>(
    tween: Tween(end: fraction.clamp(0.0, 1.0).toDouble()),
    duration: AppMotion.duration(context, AppMotion.reveal),
    curve: AppMotion.curve,
    builder: (_, v, _) => SizedBox(
      width: size,
      height: size,
      child: CustomPaint(
        painter: _RingPainter(v, color),
        child: Center(child: child),
      ),
    ),
  );
}

class _RingPainter extends CustomPainter {
  final double f;
  final Color color;

  _RingPainter(this.f, this.color);

  @override
  void paint(Canvas canvas, Size size) {
    final w = size.shortestSide * 0.11;
    final rect = (Offset.zero & size).deflate(w / 2);
    final p = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = w
      ..strokeCap = StrokeCap.round
      ..color = AppColors.track;
    canvas.drawArc(rect, 0, math.pi * 2, false, p);
    if (f > 0) canvas.drawArc(rect, -math.pi / 2, math.pi * 2 * f, false, p..color = color);
  }

  @override
  bool shouldRepaint(covariant _RingPainter old) => old.f != f || old.color != color;
}
