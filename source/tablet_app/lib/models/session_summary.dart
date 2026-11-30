/// Mirrors the backend's `SessionSummaryResponse`. Every number shown on the
/// progress / completion screens comes from here. Nothing is estimated or
/// filled in on the client.
class SessionSummary {
  final String sessionId;
  final int attemptCount;
  final List<double> scoreHistory;
  final int difficultyLevel;
  final int breakCount;
  final bool ended;

  /// Per-letter mastery for this session, keyed by exercise id, exactly as
  /// the backend tracks it. Empty for older backends.
  final Map<String, LetterProgress> letterMastery;

  /// Exercises practised in this session, most recent last.
  final List<String> recentExercises;

  /// Heuristic session proxies (0-1) the backend derives from retries,
  /// pauses and score changes. They are NOT measurements of how a child
  /// feels; adult view only. Null for older backends.
  final double? fatigue;
  final double? frustration;
  final double? engagement;

  const SessionSummary({
    required this.sessionId,
    required this.attemptCount,
    required this.scoreHistory,
    required this.difficultyLevel,
    required this.breakCount,
    required this.ended,
    this.letterMastery = const {},
    this.recentExercises = const [],
    this.fatigue,
    this.frustration,
    this.engagement,
  });

  factory SessionSummary.fromJson(Map<String, dynamic> json) {
    final mastery = <String, LetterProgress>{};
    final raw = json['letter_mastery'];
    if (raw is Map) {
      raw.forEach((k, v) {
        if (v is Map) mastery[k.toString()] = LetterProgress.fromJson(Map<String, dynamic>.from(v));
      });
    }
    double? unit(Object? v) => v is num && v.isFinite ? v.toDouble().clamp(0.0, 1.0).toDouble() : null;
    return SessionSummary(
      sessionId: json['session_id'] as String,
      attemptCount: json['attempt_count'] as int,
      scoreHistory: (json['score_history'] as List<dynamic>).map((v) => (v as num).toDouble()).toList(),
      difficultyLevel: json['difficulty_level'] as int,
      breakCount: (json['break_count'] as int?) ?? 0,
      ended: json['ended'] as bool,
      letterMastery: mastery,
      recentExercises: json['recent_exercises'] is List
          ? (json['recent_exercises'] as List).map((e) => e.toString()).toList()
          : const [],
      fatigue: unit(json['fatigue']),
      frustration: unit(json['frustration']),
      engagement: unit(json['engagement']),
    );
  }

  /// Best practice score in this session (0-1), or null with no attempts.
  double? get bestScore => scoreHistory.isEmpty ? null : scoreHistory.reduce((a, b) => a > b ? a : b);

  int get masteredCount => letterMastery.values.where((l) => l.mastered).length;
}

/// One exercise's progress inside a session (backend `letter_mastery` entry).
class LetterProgress {
  final String exerciseId;
  final int attempts;
  final int consecutiveSuccesses;
  final double bestScore; // 0-1
  final List<double> recentScores;
  final bool mastered;

  const LetterProgress({
    required this.exerciseId,
    required this.attempts,
    required this.consecutiveSuccesses,
    required this.bestScore,
    required this.recentScores,
    required this.mastered,
  });

  factory LetterProgress.fromJson(Map<String, dynamic> json) => LetterProgress(
    exerciseId: json['exercise_id']?.toString() ?? '',
    attempts: (json['attempts'] as num?)?.toInt() ?? 0,
    consecutiveSuccesses: (json['consecutive_successes'] as num?)?.toInt() ?? 0,
    bestScore: (json['best_score'] as num?)?.toDouble() ?? 0.0,
    recentScores: json['recent_scores'] is List
        ? (json['recent_scores'] as List).whereType<num>().map((v) => v.toDouble()).toList()
        : const [],
    mastered: json['mastered'] == true,
  );
}

/// Backend `/health` response: is the server up, and which policy is live.
///
/// Shown to the supervising adult exactly as reported: the app never infers
/// or upgrades the mode. "dqn" is shown as the learned policy only when the
/// backend also reports that the DQN is making the decisions.
class BackendHealth {
  final bool ok;
  final String policyMode; // "dqn" or "rule_based_fallback"
  final List<String> fallbackReasons;

  /// True only when the backend says the gated DQN makes the decisions.
  final bool dqnMakingDecisions;

  /// Behavioural gate result (null when no checkpoint was gated).
  final bool? gatePassed;
  final List<String> gateFailures;
  final String? checkpointSha256;
  final String? checkpointPath;

  /// The backend's whole `policy` object, unmodified, for the adult view.
  final Map<String, dynamic> details;

  const BackendHealth({
    required this.ok,
    required this.policyMode,
    required this.fallbackReasons,
    this.dqnMakingDecisions = false,
    this.gatePassed,
    this.gateFailures = const [],
    this.checkpointSha256,
    this.checkpointPath,
    this.details = const {},
  });

  // Read-only views of [details]; each is null when the backend did not send it.
  String? get decisionMaker => details['decision_maker'] is String ? details['decision_maker'] as String : null;
  bool? get safetyLayerActive => details['safety_layer_active'] is bool ? details['safety_layer_active'] as bool : null;
  bool? get gateEnabled =>
      details['behavioral_gate_enabled'] is bool ? details['behavioral_gate_enabled'] as bool : null;
  Map<String, dynamic> get _arch =>
      details['architecture'] is Map ? Map<String, dynamic>.from(details['architecture'] as Map) : const {};
  Map<String, dynamic> get _meta => details['checkpoint_metadata'] is Map
      ? Map<String, dynamic>.from(details['checkpoint_metadata'] as Map)
      : const {};
  Map<String, dynamic> get _gate => details['behavioral_gate_details'] is Map
      ? Map<String, dynamic>.from(details['behavioral_gate_details'] as Map)
      : const {};
  String? get algorithm => _arch['algorithm']?.toString();
  String? get network => _arch['network']?.toString();
  int? get stateDim => _arch['state_dim'] is num ? (_arch['state_dim'] as num).toInt() : null;
  int? get actionCount => _arch['n_actions'] is num ? (_arch['n_actions'] as num).toInt() : null;
  String? get sourceRun => _meta['source_run']?.toString();

  /// The checkpoint's own provenance note (states that it is simulation-trained).
  String? get checkpointNote => _meta['note']?.toString();
  double? get lowFatigueBreakRate =>
      _gate['low_fatigue_break_rate'] is num ? (_gate['low_fatigue_break_rate'] as num).toDouble() : null;

  /// Gate probe -> the action the checkpoint chose for it.
  Map<String, String> get gateProbes => _gate['probe_actions'] is Map
      ? {for (final e in (_gate['probe_actions'] as Map).entries) e.key.toString(): e.value.toString()}
      : const {};

  /// How often the checkpoint chose each action over the gate's low-fatigue
  /// probe population (action name -> count), as the gate reported it.
  Map<String, int> get lowFatigueActionCounts => _gate['low_fatigue_action_counts'] is Map
      ? {
          for (final e in (_gate['low_fatigue_action_counts'] as Map).entries)
            if (e.value is num) e.key.toString(): (e.value as num).toInt(),
        }
      : const {};

  /// Offline evaluation recorded in the checkpoint manifest, if any: the
  /// manifest key (which names the environment and episode count) and its
  /// numbers, unmodified.
  (String, Map<String, double>)? get offlineEvaluation {
    for (final e in _meta.entries) {
      if (e.key.startsWith('eval_') && e.value is Map) {
        return (
          e.key,
          {
            for (final v in (e.value as Map).entries)
              if (v.value is num) v.key.toString(): (v.value as num).toDouble(),
          },
        );
      }
    }
    return null;
  }

  /// The evaluator demo's in-app stand-in answered, not a server: no policy,
  /// gate or safety layer ran.
  bool get isDemo => policyMode == 'demo';

  /// The learned policy is shown as active only when BOTH fields agree.
  bool get learnedPolicyActive => policyMode == 'dqn' && dqnMakingDecisions;

  factory BackendHealth.fromJson(Map<String, dynamic> json) {
    final policy = (json['policy'] as Map?)?.cast<String, dynamic>() ?? const <String, dynamic>{};
    List<String> strings(Object? v) => ((v as List?) ?? const []).map((e) => e.toString()).toList();
    return BackendHealth(
      ok: json['status'] == 'ok',
      policyMode: (policy['policy_mode'] as String?) ?? 'unknown',
      fallbackReasons: strings(policy['fallback_reasons']),
      dqnMakingDecisions: policy['dqn_making_decisions'] == true,
      gatePassed: policy['behavioral_gate_passed'] is bool ? policy['behavioral_gate_passed'] as bool : null,
      gateFailures: strings(policy['behavioral_gate_failures']),
      checkpointSha256: policy['checkpoint_sha256'] is String ? policy['checkpoint_sha256'] as String : null,
      checkpointPath: policy['checkpoint_path'] is String ? policy['checkpoint_path'] as String : null,
      details: policy,
    );
  }
}
