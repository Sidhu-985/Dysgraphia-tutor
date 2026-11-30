import 'package:flutter/material.dart';

import '../models/exercise_instruction.dart' show exerciseIdLabel;
import '../models/learner_journal.dart';
import '../models/session_summary.dart';
import '../services/api_service.dart';
import '../theme/app_theme.dart';
import '../widgets/app_components.dart';
import '../widgets/app_data_viz.dart';
import '../widgets/brand.dart';
import 'exercise_selection_screen.dart' show kExercisesRouteName;

/// The closing words for a session, chosen from what the backend recorded.
/// The size of the celebration follows what really happened; a session with
/// many breaks, or with no attempts, is never described as a failure.
class SessionWrapUp {
  final String title;
  final String message;

  /// Whether the success tick is shown (only after at least one attempt).
  final bool celebrate;

  const SessionWrapUp(this.title, this.message, {this.celebrate = true});

  factory SessionWrapUp.from(SessionSummary? s) {
    if (s == null) return const SessionWrapUp('Session finished', 'You finished this practice session.');
    final mastered = s.masteredCount;
    if (s.attemptCount == 0) {
      return const SessionWrapUp(
        'Session finished',
        'No attempts this time. You can practise whenever you are ready.',
        celebrate: false,
      );
    }
    if (mastered > 0) {
      return SessionWrapUp(
        mastered == 1 ? 'You mastered a letter!' : 'You mastered $mastered letters!',
        'The tutor marked ${mastered == 1 ? 'it' : 'them'} as mastered in this session.',
      );
    }
    if (s.breakCount > 0 && s.breakCount * 2 >= s.attemptCount) {
      return const SessionWrapUp(
        'Well paced!',
        'You practised and rested when you needed to. Breaks are part of practising.',
      );
    }
    if (s.attemptCount <= 2) {
      return const SessionWrapUp('Nice start!', 'A short practice still counts.');
    }
    return const SessionWrapUp('Great practising!', 'You finished this practice session.');
  }
}

/// End-of-session screen. It praises effort and reports what happened
/// (attempts, breaks), exactly as the backend recorded it. It does not claim
/// the child's handwriting improved: a change between two practice scores in
/// one session is not evidence of that.
class CompletionScreen extends StatefulWidget {
  final ApiService api;
  final String sessionId;

  /// The learner code, so the finished session can be added to this run's
  /// journal. Optional for older call sites.
  final String? childId;

  const CompletionScreen({super.key, required this.api, required this.sessionId, this.childId});

  @override
  State<CompletionScreen> createState() => _CompletionScreenState();
}

class _CompletionScreenState extends State<CompletionScreen> {
  // Created once (and again only on "Try again"), not on every rebuild.
  late Future<SessionSummary> _summary = _load();

  /// Fetches the summary and adds the finished session to this run's
  /// journal (presentation only; the session has already ended).
  Future<SessionSummary> _load() async {
    final s = await widget.api.sessionSummary(widget.sessionId);
    if (mounted && widget.childId != null) JournalScope.read(context)?.recordSession(widget.childId!, s);
    return s;
  }

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    return Scaffold(
      body: DecoratedBox(
        decoration: const BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [AppColors.primarySoft, AppColors.bg],
          ),
        ),
        child: SafeArea(
          child: Center(
            child: SingleChildScrollView(
              padding: const EdgeInsets.all(AppSpacing.lg),
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: AppLayout.maxFormWidth),
                child: AppPanel(
                  raised: true,
                  padding: EdgeInsets.all(MediaQuery.sizeOf(context).width < 480 ? AppSpacing.lg : AppSpacing.xl),
                  child: FutureBuilder<SessionSummary>(
                    future: _summary,
                    builder: (context, snap) {
                      // While a (re)try is running, show loading: FutureBuilder keeps
                      // the previous error in the snapshot until the new result arrives.
                      final loading = snap.connectionState != ConnectionState.done;
                      final s = loading ? null : snap.data;
                      final wrap = SessionWrapUp.from(s);
                      return Column(
                        mainAxisSize: MainAxisSize.min,
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          // The celebration matches what happened: the tick draws
                          // itself once after real practice; a session with no
                          // attempts gets the quiet pen-stroke motif instead.
                          Center(
                            child: wrap.celebrate
                                ? const AppSuccessCheck(size: 104)
                                : const SizedBox(width: 120, height: 64, child: AppStrokeMotif()),
                          ),
                          const SizedBox(height: AppSpacing.md),
                          Semantics(
                            header: true,
                            child: Text(
                              wrap.title,
                              key: const Key('completion-title'),
                              style: text.displaySmall,
                              textAlign: TextAlign.center,
                            ),
                          ),
                          const SizedBox(height: AppSpacing.xs),
                          Text(
                            wrap.message,
                            key: const Key('completion-message'),
                            style: text.bodyLarge?.copyWith(color: AppColors.inkMuted),
                            textAlign: TextAlign.center,
                          ),
                          const SizedBox(height: AppSpacing.lg),
                          if (s != null) ...[
                            Text(
                              'You did ${s.attemptCount} ${s.attemptCount == 1 ? 'attempt' : 'attempts'}'
                              ' and took ${s.breakCount} ${s.breakCount == 1 ? 'break' : 'breaks'}.',
                              style: text.titleLarge,
                              textAlign: TextAlign.center,
                            ),
                            const SizedBox(height: AppSpacing.md),
                            AppStatRow(
                              alignment: WrapAlignment.center,
                              stats: [
                                ('Attempts', '${s.attemptCount}', Icons.edit_rounded),
                                ('Breaks', '${s.breakCount}', Icons.self_improvement_rounded),
                                if (s.bestScore != null)
                                  ('Best score', '${(s.bestScore! * 100).round()}', Icons.trending_up_rounded),
                              ],
                            ),
                            if (s.letterMastery.isNotEmpty) ...[
                              const SizedBox(height: AppSpacing.lg),
                              _MasteryUpdate(summary: s),
                            ],
                          ] else if (!loading && snap.hasError)
                            AppStatusBanner.error(
                              title: 'Summary not available',
                              message: '${describeError(snap.error!)} The session itself has ended.',
                              actionLabel: 'Try again',
                              onAction: () => setState(() {
                                _summary = _load();
                              }),
                            )
                          else
                            const AppLoadingState(message: 'Loading your summary...'),
                          const SizedBox(height: AppSpacing.xl),
                          ElevatedButton.icon(
                            key: const Key('choose-another'),
                            // Back to the dashboard when it is in the stack,
                            // otherwise to the first screen (never past it).
                            onPressed: () => Navigator.of(
                              context,
                            ).popUntil((r) => r.settings.name == kExercisesRouteName || r.isFirst),
                            icon: const Icon(Icons.grid_view_rounded),
                            label: const Text('Choose another exercise'),
                          ),
                          const SizedBox(height: AppSpacing.sm),
                          OutlinedButton(
                            key: const Key('back-to-start'),
                            onPressed: () => Navigator.of(context).popUntil((r) => r.isFirst),
                            child: const Text('Back to start'),
                          ),
                        ],
                      );
                    },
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

/// What the backend recorded for each exercise in this session: tries, best
/// score and whether it now counts as mastered.
class _MasteryUpdate extends StatelessWidget {
  final SessionSummary summary;

  const _MasteryUpdate({required this.summary});

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final items = summary.letterMastery.values.toList();
    final mastered = items.where((l) => l.mastered).length;
    return Container(
      key: const Key('mastery-update'),
      padding: const EdgeInsets.all(AppSpacing.md),
      decoration: BoxDecoration(color: AppColors.softBlue, borderRadius: BorderRadius.circular(AppRadii.md)),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          AppEyebrow(
            mastered > 0 ? '$mastered mastered in this session' : 'What you practised',
            icon: Icons.workspace_premium_rounded,
            color: AppColors.secondary,
          ),
          const SizedBox(height: AppSpacing.sm),
          for (final l in items)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 4),
              child: Semantics(
                label:
                    '${exerciseIdLabel(l.exerciseId)}: ${l.attempts} ${l.attempts == 1 ? 'try' : 'tries'}, '
                    'best ${(l.bestScore * 100).round()}${l.mastered ? ', mastered' : ''}',
                child: ExcludeSemantics(
                  child: Row(
                    children: [
                      Icon(
                        l.mastered ? Icons.workspace_premium_rounded : Icons.circle_outlined,
                        size: 20,
                        color: l.mastered ? AppColors.success : AppColors.border,
                      ),
                      const SizedBox(width: AppSpacing.sm),
                      Expanded(
                        child: Text(
                          exerciseIdLabel(l.exerciseId),
                          style: text.titleSmall,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      Text(
                        '${l.attempts} ${l.attempts == 1 ? 'try' : 'tries'}',
                        style: text.bodyMedium?.copyWith(color: AppColors.inkMuted),
                      ),
                      const SizedBox(width: AppSpacing.md),
                      SizedBox(
                        width: 40,
                        child: Text(
                          '${(l.bestScore * 100).round()}',
                          textAlign: TextAlign.right,
                          style: text.titleSmall?.copyWith(fontFeatures: const [FontFeature.tabularFigures()]),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
        ],
      ),
    );
  }
}
