import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../models/exercise.dart';
import '../theme/app_theme.dart';
import 'template_geometry.dart';

/// A still copy of what was on the paper when the learner pressed Submit:
/// the ink as drawn (canvas pixels) and where the model sat on that canvas.
/// Display only. It is built from the same points that were submitted and is
/// never sent anywhere or changed.
class AttemptSnapshot {
  /// One list of canvas-pixel points per pen stroke, in drawing order.
  final List<List<Offset>> ink;
  final Size canvasSize;
  final Exercise exercise;
  final double templateScale;

  const AttemptSnapshot({
    required this.ink,
    required this.canvasSize,
    required this.exercise,
    this.templateScale = 1.0,
  });

  /// The model's strokes in the same canvas pixels, using the same fit the
  /// writing canvas uses, so ink and model line up exactly as they did.
  List<List<Offset>> get model {
    final strokes = exercise.guideStrokes.where((s) => s.length >= 2).toList();
    final all = [for (final s in strokes) ...s];
    if (all.length < 2 || canvasSize.isEmpty) return const [];
    final wl = exercise.writingLines;
    final fit = TemplateFit.compute(
      fitPointsFor(all, wl?.ascender, wl?.baseline, descender: wl?.descender),
      canvasSize,
      templateScale: templateScale,
    );
    return [for (final s in strokes) fit.mapAll(s)];
  }
}

enum ReplayView { both, mine, model }

/// "Your writing next to the model": the learner's ink over the model
/// letter, with a toggle to see either alone. Static; nothing animates.
class AttemptReplay extends StatefulWidget {
  final AttemptSnapshot snapshot;

  const AttemptReplay({super.key, required this.snapshot});

  @override
  State<AttemptReplay> createState() => _AttemptReplayState();
}

class _AttemptReplayState extends State<AttemptReplay> {
  ReplayView _view = ReplayView.both;

  @override
  Widget build(BuildContext context) {
    return Column(
      key: const Key('attempt-replay'),
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Expanded(
          child: Semantics(
            image: true,
            label: switch (_view) {
              ReplayView.both => 'Your writing drawn over the model',
              ReplayView.mine => 'Your writing',
              ReplayView.model => 'The model',
            },
            child: Container(
              decoration: BoxDecoration(
                color: AppColors.paper,
                borderRadius: BorderRadius.circular(AppRadii.md),
                border: Border.all(color: AppColors.hairline),
              ),
              clipBehavior: Clip.antiAlias,
              child: CustomPaint(painter: _ReplayPainter(widget.snapshot, _view), size: Size.infinite),
            ),
          ),
        ),
        const SizedBox(height: AppSpacing.sm),
        // Three choices, each a full-size target, with words (not colour).
        Row(
          children: [
            for (final (v, label) in const [
              (ReplayView.both, 'Both'),
              (ReplayView.mine, 'Mine'),
              (ReplayView.model, 'Model'),
            ]) ...[
              if (v != ReplayView.both) const SizedBox(width: AppSpacing.sm),
              Expanded(
                child: Semantics(
                  button: true,
                  selected: _view == v,
                  label: 'Show $label',
                  child: ExcludeSemantics(
                    child: Material(
                      key: Key('replay-${v.name}'),
                      color: _view == v ? AppColors.navy : AppColors.softBlue,
                      borderRadius: BorderRadius.circular(AppRadii.sm),
                      clipBehavior: Clip.antiAlias,
                      child: InkWell(
                        onTap: () => setState(() => _view = v),
                        child: SizedBox(
                          height: AppSpacing.touchTarget - 12,
                          child: Center(
                            child: Text(
                              label,
                              style: TextStyle(
                                fontSize: 16,
                                fontWeight: FontWeight.w600,
                                color: _view == v ? Colors.white : AppColors.ink,
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ],
        ),
      ],
    );
  }
}

class _ReplayPainter extends CustomPainter {
  final AttemptSnapshot snap;
  final ReplayView view;

  _ReplayPainter(this.snap, this.view);

  @override
  void paint(Canvas canvas, Size size) {
    if (size.isEmpty) return;
    final model = snap.model;
    final pts = [for (final s in model) ...s, for (final s in snap.ink) ...s];
    if (pts.isEmpty) return;
    // Frame the ink and the model together (same scale for both), with a margin.
    var minX = double.infinity, minY = double.infinity, maxX = -double.infinity, maxY = -double.infinity;
    for (final p in pts) {
      minX = math.min(minX, p.dx);
      maxX = math.max(maxX, p.dx);
      minY = math.min(minY, p.dy);
      maxY = math.max(maxY, p.dy);
    }
    final w = math.max(maxX - minX, 1.0), h = math.max(maxY - minY, 1.0);
    final scale = math.min(size.width * 0.76 / w, size.height * 0.76 / h);
    final dx = (size.width - w * scale) / 2 - minX * scale, dy = (size.height - h * scale) / 2 - minY * scale;
    Offset m(Offset p) => Offset(p.dx * scale + dx, p.dy * scale + dy);

    void strokes(List<List<Offset>> list, Paint paint) {
      for (final s in list) {
        if (s.isEmpty) continue;
        if (s.length == 1) {
          canvas.drawCircle(m(s.first), paint.strokeWidth / 2, Paint()..color = paint.color);
          continue;
        }
        final path = Path()..moveTo(m(s.first).dx, m(s.first).dy);
        for (final p in s.skip(1)) {
          final q = m(p);
          path.lineTo(q.dx, q.dy);
        }
        canvas.drawPath(path, paint);
      }
    }

    Paint pen(Color c, double width) => Paint()
      ..color = c
      ..strokeWidth = width
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;

    final base = math.max(4.0, 14 * scale);
    if (view != ReplayView.mine) {
      strokes(model, pen(AppColors.guide.withValues(alpha: view == ReplayView.model ? 1 : 0.55), base));
    }
    if (view != ReplayView.model) {
      strokes(snap.ink, pen(AppColors.ink, math.max(2.5, 6 * scale)));
    }
  }

  @override
  bool shouldRepaint(covariant _ReplayPainter old) => old.snap != snap || old.view != view;
}
