import 'package:flutter/material.dart';

import '../models/learner_journal.dart';
import '../theme/app_theme.dart';
import 'app_components.dart';
import 'app_data_viz.dart';

/// Views over the [LearnerJournal]: what really happened in this run of the
/// app. Every number is a count or a value from backend responses.

String _two(int v) => v.toString().padLeft(2, '0');
String clock(DateTime t) => '${_two(t.hour)}:${_two(t.minute)}';

/// Recent accepted attempts, most recent first.
class RecentActivityList extends StatelessWidget {
  final List<JournalEntry> entries;
  final Color? rowColor;

  const RecentActivityList({super.key, required this.entries, this.rowColor});

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    return Column(
      children: [
        for (final e in entries)
          Padding(
            padding: const EdgeInsets.only(bottom: AppSpacing.sm),
            child: Semantics(
              label:
                  '${e.label}, score ${e.score100.round()}, at ${clock(e.at)}'
                  '${e.result.letterMastery?.currentLetterMastered == true ? ', mastered' : ''}',
              child: ExcludeSemantics(
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: AppSpacing.md, vertical: AppSpacing.sm + 2),
                  decoration: BoxDecoration(
                    color: rowColor ?? AppColors.paper,
                    borderRadius: BorderRadius.circular(AppRadii.md),
                    border: Border.all(color: AppColors.hairline),
                  ),
                  child: Row(
                    children: [
                      Container(
                        width: 40,
                        height: 40,
                        decoration: BoxDecoration(color: AppColors.softBlue, borderRadius: BorderRadius.circular(12)),
                        child: Icon(
                          e.mode == 'free_writing' ? Icons.edit_rounded : Icons.gesture_rounded,
                          color: AppColors.primary,
                          size: 22,
                        ),
                      ),
                      const SizedBox(width: AppSpacing.md),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(e.label, style: text.titleSmall, maxLines: 1, overflow: TextOverflow.ellipsis),
                            Text(
                              '${e.mode == 'free_writing' ? 'On your own' : 'Tracing'} · ${clock(e.at)}',
                              style: text.bodySmall?.copyWith(color: AppColors.inkMuted),
                            ),
                          ],
                        ),
                      ),
                      if (e.result.letterMastery?.currentLetterMastered == true) ...[
                        const Icon(Icons.workspace_premium_rounded, color: AppColors.success, size: 22),
                        const SizedBox(width: AppSpacing.sm),
                      ],
                      Text('${e.score100.round()}', style: AppType.metric.copyWith(fontSize: 22)),
                    ],
                  ),
                ),
              ),
            ),
          ),
      ],
    );
  }
}

/// Highlights: facts from this run stated as they are. A letter appears as
/// mastered only when the backend reported it; there are no invented badges.
class JournalHighlights extends StatelessWidget {
  final LearnerJournal journal;

  const JournalHighlights({super.key, required this.journal});

  @override
  Widget build(BuildContext context) {
    final entries = journal.entries;
    if (entries.isEmpty) return const SizedBox.shrink();
    final best = entries.reduce((a, b) => b.score100 > a.score100 ? b : a);
    final masteredLabels = <String>{
      for (final e in entries)
        if (journal.mastered(e.exerciseId)) e.label,
    };
    return Wrap(
      key: const Key('journal-highlights'),
      spacing: AppSpacing.sm,
      runSpacing: AppSpacing.sm,
      children: [
        for (final l in masteredLabels)
          AppBadge(label: 'Mastered: $l', icon: Icons.workspace_premium_rounded, tone: BadgeTone.success),
        AppBadge(
          label: 'Best score: ${best.score100.round()} (${best.label})',
          icon: Icons.trending_up_rounded,
          tone: BadgeTone.info,
        ),
        AppBadge(
          label: '${journal.practisedCount} ${journal.practisedCount == 1 ? 'exercise' : 'exercises'} practised',
          icon: Icons.checklist_rounded,
          tone: BadgeTone.learning,
        ),
      ],
    );
  }
}

/// Four headline numbers for this run.
class JournalStats extends StatelessWidget {
  final LearnerJournal journal;

  const JournalStats({super.key, required this.journal});

  @override
  Widget build(BuildContext context) {
    final avg = journal.averageScore;
    return AppStatRow(
      stats: [
        ('Attempts', '${journal.entries.length}', Icons.edit_rounded),
        ('Practised', '${journal.practisedCount}', Icons.checklist_rounded),
        ('Mastered', '${journal.masteredCount}', Icons.workspace_premium_rounded),
        ('Average score', avg == null ? '–' : '${avg.round()}', Icons.speed_rounded),
      ],
    );
  }
}
