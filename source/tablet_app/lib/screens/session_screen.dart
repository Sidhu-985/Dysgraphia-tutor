import 'package:flutter/material.dart';

import '../demo/demo_shell.dart';

import '../models/learner_journal.dart';
import '../services/api_service.dart';
import '../theme/app_theme.dart';
import '../widgets/app_components.dart';
import '../widgets/brand.dart';
import '../widgets/journal_widgets.dart';
import 'exercise_selection_screen.dart';
import 'learner_progress_screen.dart';
import 'tutor_insights_screen.dart';

/// Home screen. Explains in one glance what the app does, then the
/// supervising adult enters the learner's pseudonymous code and continues to
/// exercise selection. No network call is made until the adult presses
/// Start Session.
class SessionScreen extends StatefulWidget {
  final ApiService api;

  const SessionScreen({super.key, required this.api});

  @override
  State<SessionScreen> createState() => _SessionScreenState();
}

/// Same pattern the backend enforces (STUDY_LEARNER_ID_PATTERN): a short
/// code, never a real name or e-mail address.
final RegExp kLearnerCodePattern = RegExp(r'^[A-Za-z0-9][A-Za-z0-9_-]{2,39}$');

class _SessionScreenState extends State<SessionScreen> {
  final _childIdController = TextEditingController(text: 'demo_child_1');
  String? _fieldError;

  @override
  void dispose() {
    _childIdController.dispose();
    super.dispose();
  }

  void _start() {
    final code = _childIdController.text.trim();
    if (!kLearnerCodePattern.hasMatch(code)) {
      setState(() => _fieldError = 'Use a short code like P-0042 (letters, numbers, - or _), not a name.');
      return;
    }
    setState(() => _fieldError = null);
    Navigator.of(context).push(
      MaterialPageRoute<void>(
        settings: const RouteSettings(name: kExercisesRouteName),
        builder: (_) => ExerciseSelectionScreen(api: widget.api, childId: code),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final journal = JournalScope.maybeOf(context);
    return Scaffold(
      body: LayoutBuilder(
        builder: (context, c) {
          final wide = c.maxWidth >= AppLayout.wideBreakpoint;
          final gutter = AppSpacing.gutter(c.maxWidth);
          final form = _StartPanel(controller: _childIdController, fieldError: _fieldError, onStart: _start);
          Widget constrained(Widget child, {EdgeInsets? padding}) => Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: AppLayout.maxContentWidth),
              child: Padding(
                padding: padding ?? EdgeInsets.symmetric(horizontal: gutter),
                child: child,
              ),
            ),
          );
          return SingleChildScrollView(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                AppHeroBand(
                  child: SafeArea(
                    bottom: false,
                    child: constrained(
                      padding: EdgeInsets.fromLTRB(
                        gutter,
                        wide ? AppSpacing.xl : AppSpacing.lg,
                        gutter,
                        wide ? AppSpacing.xxl : AppSpacing.xl,
                      ),
                      wide
                          ? Row(
                              crossAxisAlignment: CrossAxisAlignment.center,
                              children: [
                                Expanded(
                                  flex: 7,
                                  child: Column(
                                    crossAxisAlignment: CrossAxisAlignment.start,
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      const _Story(wide: true),
                                      const SizedBox(height: AppSpacing.lg),
                                      ConstrainedBox(
                                        constraints: const BoxConstraints(maxWidth: 620),
                                        child: _StartPanel(
                                          controller: _childIdController,
                                          fieldError: _fieldError,
                                          onStart: _start,
                                          compact: true,
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                                const SizedBox(width: AppSpacing.xl),
                                const Expanded(flex: 4, child: ProductPreview()),
                              ],
                            )
                          : Column(
                              crossAxisAlignment: CrossAxisAlignment.stretch,
                              children: [
                                const _Story(wide: false),
                                const SizedBox(height: AppSpacing.lg),
                                // The start action comes before the preview on small screens.
                                form,
                              ],
                            ),
                    ),
                  ),
                ),
                if (!wide)
                  constrained(
                    Center(
                      child: ConstrainedBox(
                        constraints: const BoxConstraints(maxWidth: 440),
                        child: const ProductPreview(),
                      ),
                    ),
                    padding: EdgeInsets.fromLTRB(gutter, AppSpacing.xl, gutter, 0),
                  ),
                // Real activity from this run, only when there is some.
                if (journal != null && !journal.isEmpty)
                  constrained(
                    _ThisRun(journal: journal, api: widget.api),
                    padding: EdgeInsets.fromLTRB(gutter, AppSpacing.xl, gutter, 0),
                  ),
                constrained(
                  const _HowItWorks(),
                  padding: EdgeInsets.fromLTRB(gutter, AppSpacing.xl, gutter, AppSpacing.lg),
                ),
                constrained(
                  Align(
                    alignment: Alignment.centerLeft,
                    child: Wrap(
                      spacing: AppSpacing.sm,
                      runSpacing: AppSpacing.xs,
                      children: [
                        TextButton.icon(
                          key: const Key('home-insights'),
                          onPressed: () => Navigator.of(
                            context,
                          ).push(MaterialPageRoute<void>(builder: (_) => TutorInsightsScreen(api: widget.api))),
                          icon: const Icon(Icons.supervisor_account_outlined),
                          label: const Text('For adults: tutor insights'),
                        ),
                        // Not offered inside the demo itself.
                        if (!DemoScope.isDemo(context))
                          TextButton.icon(
                            key: const Key('open-demo'),
                            onPressed: () => Navigator.of(
                              context,
                              rootNavigator: true,
                            ).push(MaterialPageRoute<void>(builder: (_) => const DemoShell(autoTour: true))),
                            icon: const Icon(Icons.play_circle_outline_rounded),
                            label: const Text('For evaluators: guided demo (synthetic data)'),
                          ),
                      ],
                    ),
                  ),
                  padding: EdgeInsets.fromLTRB(gutter, 0, gutter, AppSpacing.xxl),
                ),
              ],
            ),
          );
        },
      ),
    );
  }
}

/// Wordmark, the one-line promise, who it is for, and proof chips. Every
/// chip states something the repository can show (see docs/EVALUATOR_GUIDE.md).
class _Story extends StatelessWidget {
  final bool wide;

  const _Story({required this.wide});

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        const AppWordmark(),
        const SizedBox(height: AppSpacing.lg),
        Text(
          'Handwriting practice that adapts after every try.',
          style: AppType.hero(context, wide: wide).copyWith(color: Colors.white, fontSize: wide ? 46 : 36),
        ),
        const SizedBox(height: AppSpacing.md),
        Text(
          'Adaptive handwriting practice for children who find writing hard. Watch a letter, trace it, '
          'then write it on your own.',
          style: text.bodyLarge?.copyWith(color: AppColors.onNavyMuted),
        ),
        const SizedBox(height: AppSpacing.lg),
        const Wrap(
          spacing: AppSpacing.sm,
          runSpacing: AppSpacing.sm,
          children: [
            _ProofChip(icon: Icons.gesture_rounded, label: '52 letters drawn from stroke data'),
            _ProofChip(icon: Icons.shield_outlined, label: 'Safety layer checks every decision'),
            _ProofChip(icon: Icons.science_outlined, label: 'Simulation-trained, not clinically validated'),
          ],
        ),
      ],
    );
  }
}

class _ProofChip extends StatelessWidget {
  final IconData icon;
  final String label;

  const _ProofChip({required this.icon, required this.label});

  @override
  Widget build(BuildContext context) => Container(
    padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
    decoration: BoxDecoration(
      color: Colors.white.withValues(alpha: 0.08),
      borderRadius: BorderRadius.circular(999),
      border: Border.all(color: Colors.white.withValues(alpha: 0.20)),
    ),
    child: Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Icon(icon, size: 18, color: Colors.white),
        const SizedBox(width: 8),
        Flexible(
          child: Text(
            label,
            style: const TextStyle(fontSize: 14, fontWeight: FontWeight.w500, color: Colors.white, height: 1.25),
          ),
        ),
      ],
    ),
  );
}

class _StartPanel extends StatelessWidget {
  final TextEditingController controller;
  final String? fieldError;
  final VoidCallback onStart;

  /// Hero version: field and button on one row, no intro sentence.
  final bool compact;

  const _StartPanel({required this.controller, required this.fieldError, required this.onStart, this.compact = false});

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final field = TextField(
      controller: controller,
      style: const TextStyle(fontSize: 19),
      textInputAction: TextInputAction.go,
      onSubmitted: (_) => onStart(),
      decoration: InputDecoration(
        labelText: 'Child ID',
        helperText: 'For the adult: a code, not a name (e.g. P-0042)',
        errorText: fieldError,
        prefixIcon: const Icon(Icons.badge_outlined),
      ),
    );
    final button = ElevatedButton(
      key: const Key('start-session'),
      onPressed: onStart,
      child: const Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Flexible(child: Text('Start Session')),
          SizedBox(width: AppSpacing.sm),
          Icon(Icons.arrow_forward_rounded),
        ],
      ),
    );
    return Container(
      padding: EdgeInsets.all(compact ? AppSpacing.md + 4 : AppSpacing.lg),
      decoration: BoxDecoration(
        color: AppColors.paper,
        borderRadius: BorderRadius.circular(AppRadii.xl),
        boxShadow: AppShadows.raised,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: [
          Semantics(header: true, child: Text("Let's practise writing!", style: text.titleLarge)),
          if (!compact) ...[
            const SizedBox(height: AppSpacing.xs),
            Text(
              'Take your time. You can take a break whenever you need one.',
              style: text.bodyMedium?.copyWith(color: AppColors.inkMuted),
            ),
          ],
          SizedBox(height: compact ? AppSpacing.md : AppSpacing.lg),
          if (compact)
            Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Expanded(child: field),
                const SizedBox(width: AppSpacing.md),
                // Aligned with the field box (the helper text hangs below it).
                Padding(padding: const EdgeInsets.only(top: 0), child: button),
              ],
            )
          else ...[
            field,
            const SizedBox(height: AppSpacing.lg),
            button,
          ],
        ],
      ),
    );
  }
}

/// The four practice steps as one rail: equal-height steps joined by a
/// pen-stroke line (horizontal on wide screens, vertical on narrow ones).
class _HowItWorks extends StatelessWidget {
  const _HowItWorks();

  static const _steps = [
    (Icons.grid_view_rounded, 'Choose', 'Pick a letter, a word or a shape.'),
    (Icons.play_circle_outline_rounded, 'Watch and trace', 'See the strokes in order, then trace the guide.'),
    (Icons.edit_outlined, 'Write on your own', 'Try it without the guide on lined paper.'),
    (Icons.tune_rounded, 'Next step', 'The tutor suggests a hint, a new level or a break.'),
  ];

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    return LayoutBuilder(
      builder: (context, c) {
        final horizontal = c.maxWidth >= 760;
        Widget node(int i) => Container(
          width: 44,
          height: 44,
          alignment: Alignment.center,
          decoration: BoxDecoration(
            color: AppColors.paper,
            shape: BoxShape.circle,
            border: Border.all(color: AppColors.secondary, width: 2),
          ),
          child: Icon(_steps[i].$1, color: AppColors.secondary, size: 22),
        );
        Widget copy(int i, {TextAlign align = TextAlign.start}) => Column(
          crossAxisAlignment: align == TextAlign.start ? CrossAxisAlignment.start : CrossAxisAlignment.center,
          mainAxisSize: MainAxisSize.min,
          children: [
            Text('${i + 1}. ${_steps[i].$2}', style: text.titleMedium, textAlign: align),
            const SizedBox(height: 4),
            Text(
              _steps[i].$3,
              style: text.bodyMedium?.copyWith(color: AppColors.inkMuted),
              textAlign: align,
            ),
          ],
        );
        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const AppEyebrow('How it works', color: AppColors.secondary),
            const SizedBox(height: AppSpacing.xs),
            Semantics(header: true, child: Text('How practice works', style: text.headlineSmall)),
            const SizedBox(height: AppSpacing.lg),
            if (horizontal)
              Stack(
                children: [
                  // The joining line runs through the centres of the four nodes.
                  Positioned(
                    top: 21,
                    left: c.maxWidth / 8,
                    right: c.maxWidth / 8,
                    child: Container(height: 2, color: AppColors.secondary.withValues(alpha: 0.35)),
                  ),
                  Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      for (var i = 0; i < _steps.length; i++)
                        Expanded(
                          child: Padding(
                            padding: const EdgeInsets.symmetric(horizontal: AppSpacing.sm),
                            child: Column(
                              children: [
                                node(i),
                                const SizedBox(height: AppSpacing.md),
                                copy(i, align: TextAlign.center),
                              ],
                            ),
                          ),
                        ),
                    ],
                  ),
                ],
              )
            else
              for (var i = 0; i < _steps.length; i++)
                IntrinsicHeight(
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Column(
                        children: [
                          node(i),
                          if (i < _steps.length - 1)
                            Expanded(child: Container(width: 2, color: AppColors.secondary.withValues(alpha: 0.35))),
                        ],
                      ),
                      const SizedBox(width: AppSpacing.md),
                      Expanded(
                        child: Padding(
                          padding: const EdgeInsets.only(top: 6, bottom: AppSpacing.lg),
                          child: copy(i),
                        ),
                      ),
                    ],
                  ),
                ),
          ],
        );
      },
    );
  }
}

/// "Welcome back": what really happened in this run of the app.
class _ThisRun extends StatelessWidget {
  final LearnerJournal journal;
  final ApiService api;

  const _ThisRun({required this.journal, required this.api});

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final last = journal.entries.last;
    return Column(
      key: const Key('home-this-run'),
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        const AppEyebrow('This session so far', color: AppColors.secondary),
        const SizedBox(height: AppSpacing.xs),
        Row(
          children: [
            Expanded(
              child: Semantics(header: true, child: Text('Welcome back, ${last.childId}', style: text.headlineSmall)),
            ),
            TextButton.icon(
              key: const Key('home-progress'),
              onPressed: () =>
                  Navigator.of(context).push(MaterialPageRoute<void>(builder: (_) => const LearnerProgressScreen())),
              icon: const Icon(Icons.insights_rounded),
              label: const Text('My progress'),
            ),
          ],
        ),
        const SizedBox(height: AppSpacing.md),
        JournalStats(journal: journal),
        const SizedBox(height: AppSpacing.md),
        JournalHighlights(journal: journal),
        const SizedBox(height: AppSpacing.lg),
        Text('Recent activity', style: text.titleMedium),
        const SizedBox(height: AppSpacing.sm),
        RecentActivityList(entries: journal.recent(4)),
      ],
    );
  }
}
