import 'package:flutter/material.dart';

import '../models/learner_journal.dart';
import '../theme/app_theme.dart';
import '../widgets/app_components.dart';
import '../widgets/app_data_viz.dart';
import '../widgets/journal_widgets.dart';
import '../widgets/score_chart.dart';

/// "My progress": learning analytics for this run of the app, built only
/// from attempts the backend accepted and sessions that ended (the
/// [LearnerJournal]). With nothing recorded it says so; it never fills the
/// page with sample numbers.
class LearnerProgressScreen extends StatelessWidget {
  const LearnerProgressScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final journal = JournalScope.maybeOf(context);
    return Scaffold(
      appBar: AppBar(title: const Text('My progress')),
      body: SafeArea(
        child: journal == null || journal.isEmpty
            ? AppEmptyState(
                icon: Icons.insights_rounded,
                title: 'Nothing to show yet',
                message: 'Trace or write a letter and press Submit. Your scores and letters will appear here.',
                action: ElevatedButton.icon(
                  key: const Key('progress-empty-start'),
                  onPressed: () => Navigator.of(context).maybePop(),
                  icon: const Icon(Icons.arrow_back_rounded),
                  label: const Text('Choose a letter'),
                ),
              )
            : _Body(journal: journal),
      ),
    );
  }
}

class _Body extends StatelessWidget {
  final LearnerJournal journal;

  const _Body({required this.journal});

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final entries = journal.entries;
    final scores = [for (final e in entries) e.score100 / 100];
    // One row per exercise, most recently practised first.
    final byExercise = <String, List<JournalEntry>>{};
    for (final e in entries) {
      byExercise.putIfAbsent(e.exerciseId, () => []).add(e);
    }
    final rows = byExercise.values.toList()..sort((a, b) => b.last.at.compareTo(a.last.at));

    return LayoutBuilder(
      builder: (context, c) {
        final gutter = AppSpacing.gutter(c.maxWidth);
        final wide = c.maxWidth >= AppLayout.wideBreakpoint;
        final chart = AppPanel(
          padding: const EdgeInsets.all(AppSpacing.lg),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const AppSectionHeader(
                title: 'Practice score, attempt by attempt',
                subtitle: 'Each dot is one attempt, in order. Scores are practice estimates, not test results.',
                icon: Icons.show_chart_rounded,
              ),
              const SizedBox(height: AppSpacing.md),
              SizedBox(
                height: 240,
                child: scores.length < 2
                    ? const AppEmptyState(
                        icon: Icons.looks_one_outlined,
                        title: 'One attempt so far',
                        message: 'Do another one to see how your scores change.',
                      )
                    : ScoreChart(scores: scores),
              ),
              if (scores.length >= 2) ...[
                const SizedBox(height: AppSpacing.sm),
                Text(
                  ScoreChart.takeaway(scores)!,
                  key: const Key('chart-takeaway'),
                  style: text.bodyMedium?.copyWith(color: AppColors.inkMuted),
                ),
              ],
            ],
          ),
        );
        final table = AppPanel(
          padding: const EdgeInsets.all(AppSpacing.lg),
          child: Column(
            key: const Key('progress-by-exercise'),
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const AppSectionHeader(
                title: 'By exercise',
                subtitle: 'Tries, best score and latest score for everything practised.',
                icon: Icons.checklist_rounded,
              ),
              const SizedBox(height: AppSpacing.md),
              for (final r in rows) ...[
                _ExerciseRow(entries: r, mastered: journal.mastered(r.first.exerciseId)),
                if (r != rows.last) const Divider(height: AppSpacing.md),
              ],
            ],
          ),
        );
        return SingleChildScrollView(
          padding: EdgeInsets.all(gutter),
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: AppLayout.maxContentWidth),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  JournalStats(journal: journal),
                  const SizedBox(height: AppSpacing.md),
                  JournalHighlights(journal: journal),
                  const SizedBox(height: AppSpacing.lg),
                  GroupMasteryRings(journal: journal),
                  const SizedBox(height: AppSpacing.lg),
                  if (wide)
                    Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Expanded(flex: 6, child: chart),
                        const SizedBox(width: AppSpacing.lg),
                        Expanded(flex: 5, child: table),
                      ],
                    )
                  else ...[
                    chart,
                    const SizedBox(height: AppSpacing.lg),
                    table,
                  ],
                  if (journal.sessions.isNotEmpty) ...[
                    const SizedBox(height: AppSpacing.lg),
                    AppPanel(
                      padding: const EdgeInsets.all(AppSpacing.lg),
                      child: Column(
                        key: const Key('progress-sessions'),
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          const AppSectionHeader(
                            title: 'Finished sessions',
                            subtitle: 'As the tutor server recorded them.',
                            icon: Icons.event_available_rounded,
                          ),
                          const SizedBox(height: AppSpacing.sm),
                          for (final (at, _, s) in journal.sessions.reversed)
                            Padding(
                              padding: const EdgeInsets.symmetric(vertical: 6),
                              child: Row(
                                children: [
                                  Text(clock(at), style: text.titleSmall),
                                  const SizedBox(width: AppSpacing.md),
                                  Expanded(
                                    child: Text(
                                      '${s.attemptCount} ${s.attemptCount == 1 ? 'attempt' : 'attempts'} · '
                                      '${s.breakCount} ${s.breakCount == 1 ? 'break' : 'breaks'}'
                                      '${s.bestScore == null ? '' : ' · best ${(s.bestScore! * 100).round()}'}',
                                      style: text.bodyMedium,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                        ],
                      ),
                    ),
                  ],
                  const SizedBox(height: AppSpacing.lg),
                  Text(
                    'This page covers this run of the app only: it is kept in memory and is not a stored record.',
                    style: text.bodySmall?.copyWith(color: AppColors.inkMuted),
                    textAlign: TextAlign.center,
                  ),
                ],
              ),
            ),
          ),
        );
      },
    );
  }
}

class _ExerciseRow extends StatelessWidget {
  final List<JournalEntry> entries; // one exercise, oldest first
  final bool mastered;

  const _ExerciseRow({required this.entries, required this.mastered});

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final best = entries.map((e) => e.score100).reduce((a, b) => a > b ? a : b);
    final last = entries.last.score100;
    return Semantics(
      label:
          '${entries.first.label}: ${entries.length} ${entries.length == 1 ? 'try' : 'tries'}, '
          'best ${best.round()}, latest ${last.round()}${mastered ? ', mastered' : ''}',
      child: ExcludeSemantics(
        child: Row(
          children: [
            Expanded(
              flex: 5,
              child: Row(
                children: [
                  Flexible(
                    child: Text(
                      entries.first.label,
                      style: text.titleSmall,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                  if (mastered) ...[
                    const SizedBox(width: 6),
                    const Icon(Icons.workspace_premium_rounded, size: 20, color: AppColors.success),
                  ],
                ],
              ),
            ),
            Expanded(
              flex: 3,
              child: Text(
                '${entries.length} ${entries.length == 1 ? 'try' : 'tries'}',
                style: text.bodyMedium?.copyWith(color: AppColors.inkMuted),
              ),
            ),
            SizedBox(
              width: 132,
              child: ClipRRect(
                borderRadius: BorderRadius.circular(6),
                child: LinearProgressIndicator(
                  value: best / 100,
                  minHeight: 8,
                  backgroundColor: AppColors.track,
                  color: AppColors.primary,
                ),
              ),
            ),
            SizedBox(
              width: 44,
              child: Text(
                '${best.round()}',
                textAlign: TextAlign.right,
                style: text.titleSmall?.copyWith(fontFeatures: const [FontFeature.tabularFigures()]),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// Small helper so other screens can show the same ring: real fraction only.
class PractisedRing extends StatelessWidget {
  final int practised;
  final int total;

  const PractisedRing({super.key, required this.practised, required this.total});

  @override
  Widget build(BuildContext context) => Semantics(
    label: '$practised of $total practised',
    child: ExcludeSemantics(
      child: ProgressRing(
        fraction: total == 0 ? 0 : practised / total,
        child: Text('$practised', style: AppType.metric.copyWith(fontSize: 20)),
      ),
    ),
  );
}

/// One ring per letter group: how many of its 26 letters the tutor server
/// has reported as mastered in this run, with the number practised beside
/// it. Counts come only from the journal (accepted attempts and the server's
/// own mastery flag); nothing is inferred from scores. Words and shapes have
/// no fixed total here, so they get a count and no ring.
class GroupMasteryRings extends StatelessWidget {
  final LearnerJournal journal;

  const GroupMasteryRings({super.key, required this.journal});

  static const _groups = [('Small letters', 'letter_lower_'), ('Capital letters', 'letter_upper_')];
  static const _lettersPerGroup = 26;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final ids = {for (final e in journal.entries) e.exerciseId};
    final other = ids.where((id) => !id.startsWith('letter_')).length;
    return AppPanel(
      padding: const EdgeInsets.all(AppSpacing.lg),
      child: Column(
        key: const Key('group-mastery'),
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const AppSectionHeader(
            title: 'Mastered, by group',
            subtitle: 'A letter counts as mastered only when the tutor server reports it, in this run of the app.',
            icon: Icons.workspace_premium_rounded,
          ),
          const SizedBox(height: AppSpacing.md),
          Wrap(
            spacing: AppSpacing.xl,
            runSpacing: AppSpacing.md,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              for (final (name, prefix) in _groups)
                _GroupRing(
                  name: name,
                  practised: ids.where((id) => id.startsWith(prefix)).length,
                  mastered: ids.where((id) => id.startsWith(prefix) && journal.mastered(id)).length,
                  total: _lettersPerGroup,
                ),
              if (other > 0)
                Text(
                  'Words and shapes: $other practised',
                  key: const Key('group-other'),
                  style: text.bodyMedium?.copyWith(color: AppColors.inkMuted),
                ),
            ],
          ),
        ],
      ),
    );
  }
}

class _GroupRing extends StatelessWidget {
  final String name;
  final int practised, mastered, total;

  const _GroupRing({required this.name, required this.practised, required this.mastered, required this.total});

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    return Semantics(
      label: '$name: $mastered of $total mastered, $practised practised',
      child: ExcludeSemantics(
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            ProgressRing(
              fraction: mastered / total,
              size: 72,
              color: AppColors.success,
              child: Text('$mastered', style: AppType.metric.copyWith(fontSize: 22)),
            ),
            const SizedBox(width: AppSpacing.md),
            Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(name, style: text.titleSmall),
                Text('$mastered of $total mastered', style: text.bodyMedium),
                Text('$practised practised', style: text.bodyMedium?.copyWith(color: AppColors.inkMuted)),
              ],
            ),
          ],
        ),
      ),
    );
  }
}
