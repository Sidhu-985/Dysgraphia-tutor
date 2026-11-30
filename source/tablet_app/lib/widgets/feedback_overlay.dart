import 'package:flutter/material.dart';

import '../models/attempt_result.dart';
import '../models/exercise_instruction.dart';
import '../models/score_insights.dart';
import '../theme/app_theme.dart';
import 'app_components.dart';
import 'app_data_viz.dart';
import 'attempt_replay.dart';

/// Shows the backend's response to one attempt: the intervention message
/// the child sees, what the screen will do next, and the practice score.
///
/// The score is labelled as a **practice estimate of shape match**. It is
/// an engineering proxy (docs/QUALITY_SCORE.md), not a test result or a
/// clinical measure, and the UI must not present it as either. This widget
/// only maps `intervention.type` to an icon and to a plain description of the
/// action the writing screen carries out for that type. It does not decide
/// which intervention to show; the safety-checked policy on the server
/// already did.
///
/// Audit-driven (2026-11): internal implementation labels (Rule-based
/// fallback, rule_based_fallback, policy_mode, decision_source) are no
/// longer shown on this learner-facing card. The backend still reports
/// them in the API response for developer/audit use, and they remain in
/// the AttemptResult model for an optional supervisor view; this widget
/// simply does not render them. The "For the adult" line that previously
/// exposed `decisionLabel` has been removed; the supervisor-facing
/// `PolicyStatusCard` (collapsed by default) is the place where adults
/// see the audit information.
class FeedbackOverlay extends StatelessWidget {
  final AttemptResult result;
  final VoidCallback onDismiss;

  /// What was on the paper at Submit, to show beside the model. Optional.
  final AttemptSnapshot? attempt;

  /// True inside the writing instrument: the result fills the instrument as
  /// its own state (no floating card). False when shown on its own.
  final bool fill;

  const FeedbackOverlay({super.key, required this.result, required this.onDismiss, this.attempt, this.fill = false});

  static IconData iconFor(String type) {
    switch (type) {
      case 'hint':
        return Icons.lightbulb_outline;
      case 'break':
        return Icons.self_improvement;
      case 'difficulty_adjustment':
        return Icons.tune;
      case 'template_size':
        return Icons.zoom_in;
      case 'stroke_animation':
        return Icons.play_circle_outline;
      case 'mode_change':
        return Icons.swap_horiz;
      case 'repeat_exercise':
        return Icons.repeat;
      case 'letter_rotation':
        return Icons.swap_horiz;
      default:
        return Icons.thumb_up_alt_outlined;
    }
  }

  static String nextStepLabel(String type) {
    switch (type) {
      case 'hint':
        return 'Show me the hint';
      case 'break':
        return 'Start the break';
      case 'stroke_animation':
        return 'Watch it';
      case 'letter_rotation':
        return 'Try the next letter';
      default:
        return 'Next';
    }
  }

  /// What the writing screen does after "Next", in child-friendly words.
  /// Derived only from the intervention type and the next exercise and mode
  /// the backend sent; null when there is nothing to add to the message.
  static String? whatHappensNext(AttemptResult r) {
    final next = exerciseLabel(r.nextExercise);
    final how = r.mode == 'free_writing' ? 'on your own' : 'tracing';
    final upNext = next.isEmpty ? null : 'Up next: $next, $how.';
    switch (r.intervention.type) {
      case 'hint':
        return 'You will see where to start and which way to go.';
      case 'stroke_animation':
        return 'A moving dot will show how it is drawn.';
      case 'template_size':
        return 'The guide will be drawn bigger.';
      case 'break':
        return 'A short rest screen will open. You can skip it.';
      case 'letter_rotation':
        return 'You mastered this letter — well done! Now another letter at the same level.';
      default:
        return upNext;
    }
  }

  @override
  Widget build(BuildContext context) {
    final intervention = result.intervention;
    final text = Theme.of(context).textTheme;
    final score = result.qualityScore.clamp(0.0, 1.0).toDouble();
    final pct = (score * 100).round();
    // The backend's learner-facing 0-100 score when it sends one; otherwise
    // the same value derived from quality_score.
    final score100 = result.handwritingScore?.score ?? score * 100;
    final next = whatHappensNext(result);
    final header = Row(
      children: [
        Container(
          width: 56,
          height: 56,
          decoration: BoxDecoration(color: AppColors.secondarySoft, borderRadius: BorderRadius.circular(AppRadii.md)),
          child: Icon(iconFor(intervention.type), size: 32, color: AppColors.secondary),
        ),
        const SizedBox(width: AppSpacing.md),
        Expanded(child: Text(intervention.message, style: text.headlineSmall)),
      ],
    );
    // 2. The backend's recommendation (learner-facing only: internal policy
    // labels stay on the adult surfaces).
    final recommendation = Container(
      key: const Key('feedback-recommendation'),
      padding: const EdgeInsets.all(AppSpacing.md),
      decoration: BoxDecoration(color: AppColors.softBlue, borderRadius: BorderRadius.circular(AppRadii.md)),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const AppEyebrow('Next step', icon: Icons.east_rounded, color: AppColors.secondary),
          if (next != null) ...[
            const SizedBox(height: AppSpacing.xs),
            Text(next, key: const Key('what-happens-next'), style: text.bodyLarge),
          ],
        ],
      ),
    );
    return TweenAnimationBuilder<double>(
      tween: Tween(begin: 0, end: 1),
      duration: AppMotion.duration(context, AppMotion.slow),
      curve: AppMotion.curve,
      builder: (context, t, child) => Opacity(
        opacity: t,
        child: Transform.translate(offset: Offset(0, 16 * (1 - t)), child: child),
      ),
      child: Semantics(
        liveRegion: true,
        container: true,
        child: Container(
          key: const Key('feedback-card'),
          margin: fill ? EdgeInsets.zero : const EdgeInsets.all(AppSpacing.md),
          constraints: BoxConstraints(maxWidth: fill ? double.infinity : 720),
          decoration: fill
              ? const BoxDecoration(color: AppColors.paper)
              : BoxDecoration(
                  color: AppColors.paper,
                  borderRadius: BorderRadius.circular(AppRadii.xl),
                  border: Border.all(color: AppColors.hairline),
                  boxShadow: AppShadows.raised,
                ),
          child: LayoutBuilder(
            builder: (context, box) {
              final narrow = box.maxWidth < 560;
              // Ink beside the model needs room: two columns from 820 dp.
              final sideBySide = attempt != null && box.maxWidth >= 820 && box.maxHeight >= 360;
              final pad = narrow ? AppSpacing.md : AppSpacing.lg;
              // 1. The backend's evaluation of this attempt.
              final evaluation = Container(
                key: const Key('feedback-evaluation'),
                padding: const EdgeInsets.all(AppSpacing.md),
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(AppRadii.md),
                  border: Border.all(color: AppColors.hairline),
                ),
                child: _Evaluation(result: result, pct: pct, score100: score100, narrow: narrow),
              );
              final details = Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  header,
                  const SizedBox(height: AppSpacing.md),
                  if (attempt != null && !sideBySide) ...[
                    SizedBox(
                      height: narrow ? 200 : 240,
                      child: AttemptReplay(snapshot: attempt!),
                    ),
                    const SizedBox(height: AppSpacing.md),
                  ],
                  evaluation,
                  const SizedBox(height: AppSpacing.sm),
                  recommendation,
                ],
              );
              final action = ElevatedButton(
                key: const Key('feedback-next'),
                onPressed: onDismiss,
                style: ElevatedButton.styleFrom(
                  minimumSize: Size(narrow ? double.infinity : 200, AppSpacing.touchTarget),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Flexible(child: Text(nextStepLabel(intervention.type), textAlign: TextAlign.center)),
                    const SizedBox(width: AppSpacing.sm),
                    const Icon(Icons.arrow_forward_rounded),
                  ],
                ),
              );
              // Content scrolls if the screen is short; the action is pinned so
              // the learner can always continue.
              final scroller = Flexible(
                fit: fill ? FlexFit.tight : FlexFit.loose,
                child: SingleChildScrollView(padding: EdgeInsets.fromLTRB(pad, pad, pad, 0), child: details),
              );
              final pinned = Padding(
                padding: EdgeInsets.fromLTRB(pad, AppSpacing.md, pad, pad),
                child: Align(alignment: narrow ? Alignment.center : Alignment.centerRight, child: action),
              );
              if (sideBySide) {
                return Row(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Expanded(
                      flex: 5,
                      child: Padding(
                        padding: EdgeInsets.fromLTRB(pad, pad, 0, pad),
                        child: AttemptReplay(snapshot: attempt!),
                      ),
                    ),
                    Expanded(
                      flex: 7,
                      child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [scroller, pinned]),
                    ),
                  ],
                );
              }
              return Column(
                mainAxisSize: fill ? MainAxisSize.max : MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [scroller, pinned],
              );
            },
          ),
        ),
      ),
    );
  }
}

/// "Your writing": the backend's evaluation of this attempt. The dial and
/// the sentence show the reported score; the two columns below come from the
/// reported breakdown through [ScoreInsights] (selection only).
class _Evaluation extends StatelessWidget {
  final AttemptResult result;
  final int pct;
  final double score100;
  final bool narrow;

  const _Evaluation({required this.result, required this.pct, required this.score100, required this.narrow});

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final insights = ScoreInsights.from(result.handwritingScore);
    final mastery = result.letterMastery;
    final reading = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        const AppEyebrow('Your writing', icon: Icons.edit_outlined),
        const SizedBox(height: AppSpacing.xs),
        Text(scoreReading(score100), key: const Key('score-reading'), style: text.titleLarge),
        const SizedBox(height: 2),
        Text('Practice score (shape match): $pct%', style: text.bodyMedium?.copyWith(fontWeight: FontWeight.w600)),
        Text(
          'A practice estimate from this app, not a test result.',
          style: text.bodyMedium?.copyWith(color: AppColors.inkMuted),
        ),
      ],
    );
    final wentWell = insights.strengths.isEmpty
        ? null
        : Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              const AppEyebrow('Went well', icon: Icons.check_rounded, color: AppColors.successInk),
              const SizedBox(height: AppSpacing.sm),
              Wrap(
                key: const Key('feedback-strengths'),
                spacing: AppSpacing.sm,
                runSpacing: AppSpacing.xs,
                children: [
                  for (final c in insights.strengths)
                    AppBadge(label: c.label, icon: Icons.check_rounded, tone: BadgeTone.success),
                ],
              ),
            ],
          );
    final workOn = (insights.focus == null && insights.strokeNote == null)
        ? null
        : Column(
            key: const Key('feedback-focus'),
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              const AppEyebrow('Keep working on', icon: Icons.lightbulb_outline_rounded, color: AppColors.warningInk),
              const SizedBox(height: AppSpacing.sm),
              if (insights.focus != null) ...[
                Text(
                  'Keep working on: ${insights.focus!.label.toLowerCase()}',
                  style: text.bodyMedium?.copyWith(fontWeight: FontWeight.w600),
                ),
                Text(insights.focus!.tip, style: text.bodyMedium),
              ],
              if (insights.strokeNote != null) Text(insights.strokeNote!, style: text.bodyMedium),
            ],
          );
    final dial = ScoreDial(score: score100, size: narrow ? 104 : 124, color: AppColors.primary);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      mainAxisSize: MainAxisSize.min,
      children: [
        if (narrow) ...[
          Center(child: dial),
          const SizedBox(height: AppSpacing.sm),
          reading,
        ] else
          Row(
            crossAxisAlignment: CrossAxisAlignment.center,
            children: [
              dial,
              const SizedBox(width: AppSpacing.lg),
              Expanded(child: reading),
            ],
          ),
        if (wentWell != null || workOn != null) ...[
          const Padding(
            padding: EdgeInsets.symmetric(vertical: AppSpacing.md),
            child: Divider(),
          ),
          if (narrow || wentWell == null || workOn == null)
            Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: [
                ?wentWell,
                if (wentWell != null && workOn != null) const SizedBox(height: AppSpacing.md),
                ?workOn,
              ],
            )
          else
            // Two clean columns of equal weight.
            IntrinsicHeight(
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Expanded(child: wentWell),
                  const VerticalDivider(width: AppSpacing.xl),
                  Expanded(child: workOn),
                ],
              ),
            ),
        ],
        if (mastery != null && mastery.totalAtLevel > 0) ...[
          const SizedBox(height: AppSpacing.md),
          _MasteryLine(mastery: mastery),
        ],
      ],
    );
  }
}

/// Mastery at this level, exactly as the backend counts it.
class _MasteryLine extends StatelessWidget {
  final LetterMasteryInfo mastery;

  const _MasteryLine({required this.mastery});

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final done = mastery.masteredCountAtLevel, total = mastery.totalAtLevel;
    // Nothing mastered at this level yet: say so neutrally. An empty progress
    // bar would read as failure, so there is no bar until there is progress.
    if (done == 0 && !mastery.currentLetterMastered) {
      return Row(
        key: const Key('feedback-mastery'),
        children: [
          const Icon(Icons.flag_outlined, size: 20, color: AppColors.inkMuted),
          const SizedBox(width: AppSpacing.sm),
          Expanded(
            child: Text(
              'Not at "mastered" for this level yet. Keep practising.',
              style: text.bodyMedium?.copyWith(color: AppColors.inkMuted),
            ),
          ),
        ],
      );
    }
    return Semantics(
      label:
          '${mastery.currentLetterMastered ? 'You have mastered this one. ' : ''}'
          '$done of $total mastered at this level',
      child: ExcludeSemantics(
        child: Row(
          key: const Key('feedback-mastery'),
          children: [
            Icon(
              mastery.currentLetterMastered ? Icons.workspace_premium_outlined : Icons.flag_outlined,
              size: 20,
              color: mastery.currentLetterMastered ? AppColors.success : AppColors.inkMuted,
            ),
            const SizedBox(width: AppSpacing.sm),
            Expanded(
              child: Text(
                mastery.currentLetterMastered
                    ? 'Mastered! $done of $total at this level.'
                    : '$done of $total mastered at this level.',
                style: text.bodyMedium?.copyWith(fontWeight: FontWeight.w600),
              ),
            ),
            SizedBox(
              width: 96,
              child: ClipRRect(
                borderRadius: BorderRadius.circular(6),
                child: LinearProgressIndicator(
                  value: total == 0 ? 0 : done / total,
                  minHeight: 8,
                  backgroundColor: AppColors.track,
                  color: AppColors.success,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// Compact badge naming who chose the next step, exactly as the backend
/// reported it. "Learned policy" appears only for decision_source "dqn";
/// every other source is shown as what it is.
class DecisionBadge extends StatelessWidget {
  final AttemptResult result;

  const DecisionBadge({super.key, required this.result});

  @override
  Widget build(BuildContext context) {
    final (String label, IconData icon) = switch (result.decisionSource) {
      'dqn' => ('Learned policy', Icons.psychology_alt_outlined),
      'rule_based_fallback' => ('Rule-based fallback', Icons.rule_rounded),
      'rule_based_after_inference_error' => ('Rule-based (model error)', Icons.rule_rounded),
      'safe_default_invalid_state' => ('Safe default', Icons.shield_outlined),
      _ => (result.decisionSource ?? 'Not reported', Icons.help_outline_rounded),
    };
    return Container(
      key: const Key('decision-badge'),
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
      decoration: BoxDecoration(color: AppColors.bg, borderRadius: BorderRadius.circular(999)),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: 15, color: AppColors.inkMuted),
          const SizedBox(width: 4),
          Flexible(
            child: Text(
              label,
              style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600, color: AppColors.inkMuted),
            ),
          ),
          if (result.safetyOverridden == true) ...[
            const SizedBox(width: 6),
            const Icon(Icons.shield_outlined, size: 15, color: AppColors.inkMuted),
            const SizedBox(width: 2),
            const Flexible(
              child: Text(
                'safety rules',
                style: TextStyle(fontSize: 13, fontWeight: FontWeight.w600, color: AppColors.inkMuted),
              ),
            ),
          ],
        ],
      ),
    );
  }
}
