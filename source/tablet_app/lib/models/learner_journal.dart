import 'package:flutter/widgets.dart';

import 'attempt_result.dart';
import 'exercise.dart';
import 'exercise_instruction.dart';
import 'session_summary.dart';

/// One attempt the backend accepted, with everything it reported about it.
/// Nothing here is computed or estimated on the client.
class JournalEntry {
  final DateTime at;
  final String childId;
  final Exercise exercise; // the exercise that was attempted
  final String mode; // "tracing" | "free_writing" at the time of the attempt
  final AttemptResult result;

  const JournalEntry({
    required this.at,
    required this.childId,
    required this.exercise,
    required this.mode,
    required this.result,
  });

  String get exerciseId => exercise.exerciseId;

  /// "Letter a", "Word SUN", "Straight line"; the backend prompt otherwise.
  String get label {
    final l = exerciseLabel(exercise);
    return l.isEmpty ? exercise.prompt : l;
  }

  /// Learner-facing practice score, 0-100, as the backend reports it.
  double get score100 => result.handwritingScore?.score ?? (result.qualityScore.clamp(0.0, 1.0) * 100);
}

/// What happened in THIS run of the app: accepted attempts and finished
/// sessions, exactly as the backend reported them. Kept in memory only (it
/// is not a stored learning record and is gone when the app closes), so the
/// home screen, the mastery states and the adult view never show anything
/// that did not actually happen.
class LearnerJournal extends ChangeNotifier {
  final List<JournalEntry> _entries = [];
  final List<(DateTime, String childId, SessionSummary)> _sessions = [];
  final Set<String> _mastered = {};

  /// Injectable clock (tests).
  final DateTime Function() _now;

  LearnerJournal({DateTime Function()? now}) : _now = now ?? DateTime.now;

  List<JournalEntry> get entries => List.unmodifiable(_entries);
  List<(DateTime, String, SessionSummary)> get sessions => List.unmodifiable(_sessions);
  bool get isEmpty => _entries.isEmpty;

  /// Call once per attempt the backend accepted (never for a replayed
  /// duplicate submission).
  void record({
    required String childId,
    required Exercise exercise,
    required String mode,
    required AttemptResult result,
  }) {
    if (result.duplicateSubmission) return;
    _entries.add(JournalEntry(at: _now(), childId: childId, exercise: exercise, mode: mode, result: result));
    final m = result.letterMastery;
    if (m != null && m.currentLetterMastered && m.currentExerciseId.isNotEmpty) {
      _mastered.add(m.currentExerciseId);
    }
    notifyListeners();
  }

  /// Call when a session ended and its summary was fetched.
  void recordSession(String childId, SessionSummary summary) {
    if (_sessions.any((s) => s.$3.sessionId == summary.sessionId)) return;
    _sessions.add((_now(), childId, summary));
    for (final l in summary.letterMastery.values) {
      if (l.mastered) _mastered.add(l.exerciseId);
    }
    notifyListeners();
  }

  Iterable<JournalEntry> forChild(String childId) => _entries.where((e) => e.childId == childId);

  int attempts(String exerciseId) => _entries.where((e) => e.exerciseId == exerciseId).length;

  /// Best practice score (0-100) for an exercise in this run, or null.
  double? best(String exerciseId) {
    double? b;
    for (final e in _entries) {
      if (e.exerciseId == exerciseId && (b == null || e.score100 > b)) b = e.score100;
    }
    return b;
  }

  /// True only when the backend itself reported this exercise as mastered.
  bool mastered(String exerciseId) => _mastered.contains(exerciseId);

  int get masteredCount => _mastered.length;

  /// Distinct exercises with at least one accepted attempt.
  int get practisedCount => {for (final e in _entries) e.exerciseId}.length;

  /// Mean practice score (0-100) over all accepted attempts, or null.
  double? get averageScore =>
      _entries.isEmpty ? null : _entries.fold<double>(0, (a, e) => a + e.score100) / _entries.length;

  /// Most recent first.
  List<JournalEntry> recent([int n = 5]) => _entries.reversed.take(n).toList();
}

/// Makes the app's single [LearnerJournal] available to every screen.
/// Screens use [maybeOf] and work without it (isolated widget tests).
class JournalScope extends InheritedNotifier<LearnerJournal> {
  const JournalScope({super.key, required LearnerJournal journal, required super.child}) : super(notifier: journal);

  /// Rebuilds the caller whenever the journal changes.
  static LearnerJournal? maybeOf(BuildContext context) =>
      context.dependOnInheritedWidgetOfExactType<JournalScope>()?.notifier;

  /// Reads the journal without subscribing (for callbacks).
  static LearnerJournal? read(BuildContext context) => context.getInheritedWidgetOfExactType<JournalScope>()?.notifier;
}
