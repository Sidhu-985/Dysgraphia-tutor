import 'attempt_result.dart';

/// One measured part of the backend's handwriting score (0-1).
class ScoreComponent {
  final String key;

  /// Child-friendly name ("Shape", "Sitting on the line").
  final String label;

  /// 0-1 as the backend reported it; null when it had no value (for
  /// example pressure on a device that does not report pressure).
  final double? value;

  /// One short, concrete tip for this part. Shown only when this is the
  /// part that scored lowest.
  final String tip;

  const ScoreComponent(this.key, this.label, this.value, this.tip);
}

/// Turns the backend's score breakdown into "what went well" and "what to
/// work on". It only SELECTS among the values the backend sent; it never
/// changes a value or invents one.
///
/// Rules (fixed, so the same attempt always reads the same way):
///  * strength: a measured part at or above [strongAt] (best two shown);
///  * focus: the lowest measured part, only if it is below [focusBelow];
///  * stroke note: only when the backend reports different expected and
///    actual stroke counts.
class ScoreInsights {
  static const double strongAt = 0.85;
  static const double focusBelow = 0.70;

  /// Display order and wording. Keys are the backend's breakdown keys.
  static const _parts = [
    ('shape_similarity', 'Shape', 'Look at the model again, then follow its shape slowly.'),
    ('stroke_count_match', 'Number of strokes', 'Check how many strokes the letter needs before you start.'),
    ('aspect_ratio_match', 'Size and proportions', 'Try to make it as tall and as wide as the model.'),
    ('curvature_similarity', 'Curves', 'Go slowly around the curves and keep them round.'),
    ('direction_consistency', 'Stroke direction', 'Start at the numbered dot and follow the arrows.'),
    ('baseline_alignment', 'Sitting on the line', 'Let the letter sit on the dark baseline.'),
    ('pressure_stability', 'Steady pressure', 'Press evenly from start to finish.'),
  ];

  final List<ScoreComponent> components;
  final List<ScoreComponent> strengths;
  final ScoreComponent? focus;

  /// "This letter has 2 strokes. You used 3." or null.
  final String? strokeNote;

  const ScoreInsights._(this.components, this.strengths, this.focus, this.strokeNote);

  static const empty = ScoreInsights._([], [], null, null);

  bool get hasBreakdown => components.any((c) => c.value != null);

  factory ScoreInsights.from(HandwritingScoreInfo? info) {
    if (info == null || info.breakdown.isEmpty) return empty;
    final b = info.breakdown;
    final components = <ScoreComponent>[
      for (final (key, label, tip) in _parts)
        if (b.containsKey(key))
          ScoreComponent(
            key,
            label,
            b[key] is num && (b[key] as num).isFinite ? (b[key] as num).toDouble() : null,
            tip,
          ),
    ];
    final measured = components.where((c) => c.value != null).toList();
    final strengths =
        (measured.where((c) => c.value! >= strongAt).toList()..sort((a, c) => c.value!.compareTo(a.value!)))
            .take(2)
            .toList();
    ScoreComponent? focus;
    if (measured.isNotEmpty) {
      final lowest = measured.reduce((a, c) => c.value! < a.value! ? c : a);
      if (lowest.value! < focusBelow) focus = lowest;
    }
    String? strokeNote;
    final e = b['expected_strokes'], a = b['actual_strokes'];
    if (e is num && a is num && e.toInt() != a.toInt()) {
      strokeNote =
          'This one has ${e.toInt()} ${e.toInt() == 1 ? 'stroke' : 'strokes'}. '
          'You used ${a.toInt()}.';
    }
    return ScoreInsights._(components, strengths, focus, strokeNote);
  }
}

/// One plain sentence that reads a practice score (0-100). It describes how
/// close the shape was to the model and nothing else: no grade, no claim
/// about the learner. Bands are fixed: 85+, 60-84, below 60.
String scoreReading(double score100) {
  if (score100 >= 85) return 'Very close to the model.';
  if (score100 >= 60) return 'Close to the model in most places.';
  return 'Quite different from the model this time.';
}
