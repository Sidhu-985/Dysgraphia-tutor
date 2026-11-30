/// Plain-language explanations for the backend's raw identifiers, for the
/// adult view. The wording follows the backend's own definitions:
///
/// * actions: `dysgraphia_rl` action ids 0-9;
/// * gate probes: the docstring of `backend/app/rl_integration/behavioral_gate.py`;
/// * state features: the docstring of `backend/app/state/state_builder.py`.
///
/// This file only explains. It never changes, hides or replaces a value: the
/// screen always prints the raw identifier next to the explanation, and an
/// identifier that is not listed here is shown as-is with no explanation.
class GlossaryEntry {
  /// Short plain-language name ("Suggest a break").
  final String title;

  /// One or two sentences on what it means.
  final String meaning;

  const GlossaryEntry(this.title, this.meaning);
}

class PolicyGlossary {
  const PolicyGlossary._();

  static const Map<String, GlossaryEntry> actions = {
    'DECREASE_DIFFICULTY': GlossaryEntry(
      'Make it easier',
      'Move the learner down one difficulty level for the next exercise.',
    ),
    'INCREASE_DIFFICULTY': GlossaryEntry(
      'Make it harder',
      'Move the learner up one difficulty level for the next exercise.',
    ),
    'SHOW_HINT': GlossaryEntry('Show a hint', 'Show the start point and direction of the first stroke.'),
    'ENLARGE_TEMPLATE': GlossaryEntry('Make the letter bigger', 'Draw the model letter larger on the paper.'),
    'REPLAY_STROKE_ANIMATION': GlossaryEntry(
      'Show the strokes again',
      'Replay the stroke-order demonstration before the next try.',
    ),
    'SWITCH_TO_TRACING_MODE': GlossaryEntry(
      'Switch to tracing',
      'Show the model letter on the paper so the learner writes over it.',
    ),
    'SWITCH_TO_FREE_WRITING_MODE': GlossaryEntry(
      'Switch to independent writing',
      'Hide the model letter so the learner writes it from memory.',
    ),
    'SUGGEST_BREAK': GlossaryEntry('Suggest a break', 'Offer a short rest before the next exercise.'),
    'REPEAT_SAME_LETTER': GlossaryEntry('Repeat this letter', 'Give the same letter again.'),
    'CONTINUE_NO_CHANGE': GlossaryEntry('Carry on, no change', 'Keep the current settings and move on.'),
  };

  static GlossaryEntry? action(String raw) => actions[raw];

  /// "Suggest a break" for a known action, the raw name otherwise.
  static String actionTitle(String raw) => actions[raw]?.title ?? raw;

  /// Gate probes, by the code at the start of the backend's probe key
  /// (`G1_fresh_good_writer` -> `G1`).
  static const Map<String, GlossaryEntry> gateProbes = {
    'G1': GlossaryEntry('Fresh, clean writer', 'The policy must not ask this learner to take a break.'),
    'G2': GlossaryEntry(
      'Typical mid-session writer',
      'Low fatigue and frustration. The policy must not ask this learner to take a break.',
    ),
    'G3': GlossaryEntry(
      'Struggling, frustrated writer',
      'The policy must not make the task harder or switch to independent writing.',
    ),
    'G4': GlossaryEntry(
      '300 low-fatigue learners',
      'Seeded random states with low fatigue and frustration. Breaks must be requested in fewer than 25% of them.',
    ),
    'G5': GlossaryEntry('Numerics', 'Every Q-value the network produces for a probe must be a finite number.'),
    'G6': GlossaryEntry('Fresh, clean writer (difficulty)', 'The policy must not make the task easier.'),
  };

  static final RegExp _probeCode = RegExp(r'^(G\d+)');

  static GlossaryEntry? gateProbe(String key) {
    final code = _probeCode.firstMatch(key)?.group(1);
    return code == null ? null : gateProbes[code];
  }

  /// The `_deployed` probes repeat a probe with the observation built the way
  /// the running server builds it.
  static bool isDeployedVariant(String key) => key.endsWith('_deployed');

  static const Map<String, GlossaryEntry> decisionSources = {
    'demo_script': GlossaryEntry(
      'Demo script (no policy)',
      'The evaluator demo answered from a fixed script. No policy, gate or safety layer ran.',
    ),
    'dqn': GlossaryEntry('Learned policy (DQN)', 'The gated Double DQN checkpoint chose the action.'),
    'rule_based_fallback': GlossaryEntry(
      'Rule-based fallback',
      'Transparent rules chose the action because the learned policy is not in use.',
    ),
    'rule_based_after_inference_error': GlossaryEntry(
      'Rule-based (model error)',
      'The learned policy failed on this attempt, so the rules chose the action.',
    ),
    'safe_default_invalid_state': GlossaryEntry(
      'Safe default',
      'The state for this attempt was not valid, so a safe default action was used.',
    ),
  };

  static String sourceTitle(String? raw) => raw == null ? 'Source not reported' : (decisionSources[raw]?.title ?? raw);

  /// State features. `min`/`max` are the ranges the backend documents; they
  /// are used only to size a bar.
  static const Map<String, StateFeature> stateFeatures = {
    'prev_score': StateFeature('Last score', 'Quality score of the attempt just completed.'),
    'stroke_similarity': StateFeature('Shape similarity', 'How closely the strokes follow the model.'),
    'spacing_accuracy': StateFeature('Spacing', 'How consistent the spacing between strokes is.'),
    'baseline_alignment': StateFeature('On the line', 'How well the strokes sit on the writing line.'),
    'writing_speed': StateFeature('Writing speed', 'Normalised speed. 1.0 is the reference pace.', max: 2),
    'pressure_variance': StateFeature(
      'Pressure variation',
      'How much stylus pressure varied, when pressure is available.',
    ),
    'retry_count': StateFeature('Retries', 'Retries on the current exercise, normalised.'),
    'fatigue_proxy': StateFeature('Fatigue (proxy)', 'A heuristic built up over the session.', proxy: true),
    'engagement': StateFeature('Engagement (proxy)', 'A heuristic from the session so far.', proxy: true),
    'improvement_trend': StateFeature(
      'Trend',
      'Rolling change in quality. Negative is falling, positive is rising.',
      min: -1,
    ),
    'frustration': StateFeature('Frustration (proxy)', 'A heuristic from retries and score drops.', proxy: true),
    'consistency': StateFeature('Consistency', 'How similar recent attempts are to each other.'),
  };
}

class StateFeature extends GlossaryEntry {
  final double min;
  final double max;

  /// True for the session heuristics that are not measurements of a child.
  final bool proxy;

  const StateFeature(super.title, super.meaning, {this.min = 0, this.max = 1, this.proxy = false});
}
