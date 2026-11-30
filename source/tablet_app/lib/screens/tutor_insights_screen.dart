import 'package:flutter/material.dart';

import '../models/learner_journal.dart';
import '../models/policy_glossary.dart';
import '../models/session_summary.dart';
import '../services/api_service.dart';
import '../theme/app_theme.dart';
import '../widgets/app_components.dart';
import '../widgets/app_data_viz.dart';
import '../widgets/brand.dart';

/// Adult / therapist view: which policy is live, whether the behavioural
/// gate passed, and how each decision in this run of the app was made
/// (policy -> pedagogical layer -> safety layer -> what the learner saw).
///
/// Kept apart from the child's screens and set in Inter. Every value is the
/// backend's own report (`/health`, and the fields of each attempt
/// response); nothing is inferred, upgraded or summarised into a claim.
/// [PolicyGlossary] adds a plain-language reading next to each raw
/// identifier; the raw identifier is always printed too.
class TutorInsightsScreen extends StatefulWidget {
  final ApiService api;

  const TutorInsightsScreen({super.key, required this.api});

  @override
  State<TutorInsightsScreen> createState() => _TutorInsightsScreenState();
}

class _TutorInsightsScreenState extends State<TutorInsightsScreen> {
  late Future<BackendHealth> _health = widget.api.health();

  // Light by default. The choice is kept for this run of the app only.
  static bool _night = false;

  void _reload() => setState(() {
    _health = widget.api.health();
  });

  @override
  Widget build(BuildContext context) {
    final journal = JournalScope.maybeOf(context);
    final palette = _night ? InsightsPalette.night : InsightsPalette.light;
    return Scaffold(
      backgroundColor: palette.bg,
      appBar: AppBar(
        title: const Text('Tutor insights'),
        actions: [
          const Padding(
            padding: EdgeInsets.only(right: AppSpacing.sm),
            child: Center(
              child: AppBadge(label: 'For adults', icon: Icons.supervisor_account_outlined, adult: true),
            ),
          ),
          IconButton(
            key: const Key('insights-theme'),
            tooltip: _night ? 'Switch to light view' : 'Switch to dark view',
            onPressed: () => setState(() => _night = !_night),
            icon: Icon(_night ? Icons.light_mode_outlined : Icons.dark_mode_outlined, color: Colors.white),
          ),
          IconButton(
            tooltip: 'Refresh server status',
            onPressed: _reload,
            icon: const Icon(Icons.refresh_rounded, color: Colors.white),
          ),
          const SizedBox(width: AppSpacing.sm),
        ],
      ),
      body: _P(
        palette: palette,
        child: DefaultTextStyle.merge(
          style: palette.body,
          child: LayoutBuilder(
            builder: (context, c) {
              final wide = c.maxWidth >= 1000;
              final gutter = AppSpacing.gutter(c.maxWidth);
              final decisions = _DecisionLog(entries: journal?.entries.reversed.toList() ?? const []);
              // One scroll view for the whole page: nothing is clipped by a
              // column that scrolls on its own.
              return SingleChildScrollView(
                key: const Key('insights-scroll'),
                padding: EdgeInsets.all(gutter),
                child: Center(
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: 1280),
                    child: FutureBuilder<BackendHealth>(
                      future: _health,
                      builder: (context, snap) {
                        final loading = snap.connectionState != ConnectionState.done;
                        final Widget status;
                        if (loading) {
                          status = const _StatusSkeleton();
                        } else if (snap.hasError) {
                          status = AppStatusBanner.error(
                            title: 'Server status not available',
                            message: describeError(snap.error!),
                            actionLabel: 'Try again',
                            icon: Icons.cloud_off_rounded,
                            onAction: _reload,
                          );
                        } else {
                          status = _PolicyStatus(health: snap.data!);
                        }
                        return Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            _ProvenanceBanner(note: loading || snap.hasError ? null : snap.data!.checkpointNote),
                            const SizedBox(height: AppSpacing.lg),
                            if (wide)
                              Row(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Expanded(flex: 5, child: status),
                                  const SizedBox(width: AppSpacing.lg),
                                  Expanded(flex: 7, child: decisions),
                                ],
                              )
                            else ...[
                              status,
                              const SizedBox(height: AppSpacing.lg),
                              decisions,
                            ],
                          ],
                        );
                      },
                    ),
                  ),
                ),
              );
            },
          ),
        ),
      ),
    );
  }
}

/// The limit of what this tutor can claim, stated first. The body is the
/// checkpoint manifest's own note when the server sent one.
class _ProvenanceBanner extends StatelessWidget {
  final String? note;

  const _ProvenanceBanner({required this.note});

  @override
  Widget build(BuildContext context) => Container(
    key: const Key('insights-provenance'),
    padding: const EdgeInsets.all(AppSpacing.md),
    decoration: BoxDecoration(
      color: _P.of(context).warningSoft,
      borderRadius: BorderRadius.circular(AppRadii.lg),
      border: Border.all(color: _P.of(context).warning),
    ),
    child: Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Icon(Icons.science_outlined, color: _P.of(context).warningInk, size: AppIconSize.lg),
        const SizedBox(width: AppSpacing.md),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Semantics(
                header: true,
                child: Text(
                  'Simulation-trained, not clinically validated',
                  style: _P.of(context).title.copyWith(color: _P.of(context).warningInk),
                ),
              ),
              const SizedBox(height: 4),
              Text(
                'The learned policy was trained and evaluated on simulated learners. This app is a practice '
                'tool: it does not diagnose, and its scores are practice estimates.',
                style: _P.of(context).body,
              ),
              if (note != null) ...[
                const SizedBox(height: AppSpacing.sm),
                Text(
                  'FROM THE CHECKPOINT MANIFEST',
                  style: _P.of(context).label.copyWith(color: _P.of(context).warningInk),
                ),
                const SizedBox(height: 2),
                Text(note!, style: _P.of(context).mutedText.copyWith(color: _P.of(context).ink)),
              ],
            ],
          ),
        ),
      ],
    ),
  );
}

/// Colours and text styles for this screen, in a light and a dark set. The
/// dark set is for adults reading in a dim room; it is offered on this adult
/// screen only. Every text pairing in both sets is 4.5:1 or better
/// (checked in test/product_v3_test.dart).
class InsightsPalette {
  final bool dark;
  final Color bg, card, well, hairline, border, track;
  final Color ink, muted;
  final Color primary, primarySoft, indigo, secondary, secondarySoft;
  final Color successInk, successSoft, warning, warningInk, warningSoft, errorInk, errorSoft;

  const InsightsPalette._({
    required this.dark,
    required this.bg,
    required this.card,
    required this.well,
    required this.hairline,
    required this.border,
    required this.track,
    required this.ink,
    required this.muted,
    required this.primary,
    required this.primarySoft,
    required this.indigo,
    required this.secondary,
    required this.secondarySoft,
    required this.successInk,
    required this.warning,
    required this.warningInk,
    required this.warningSoft,
    required this.successSoft,
    required this.errorInk,
    required this.errorSoft,
  });

  static const light = InsightsPalette._(
    dark: false,
    bg: AppColors.bg,
    card: AppColors.paper,
    well: AppColors.softBlue,
    hairline: AppColors.hairline,
    border: AppColors.border,
    track: AppColors.track,
    ink: AppColors.ink,
    muted: AppColors.inkMuted,
    primary: AppColors.primary,
    primarySoft: AppColors.primarySoft,
    indigo: AppColors.indigo,
    secondary: AppColors.secondary,
    secondarySoft: AppColors.secondarySoft,
    successInk: AppColors.successInk,
    warning: AppColors.warning,
    warningInk: AppColors.warningInk,
    warningSoft: AppColors.warningSoft,
    successSoft: AppColors.successSoft,
    errorInk: AppColors.errorInk,
    errorSoft: AppColors.errorSoft,
  );

  static const night = InsightsPalette._(
    dark: true,
    bg: Color(0xFF0E1726),
    card: Color(0xFF16233A),
    well: Color(0xFF1D2C47),
    hairline: Color(0xFF2A3A55),
    border: Color(0xFF6F82A3),
    track: Color(0xFF2A3A55),
    ink: Color(0xFFEEF2F8),
    muted: Color(0xFFA9B6CB),
    primary: Color(0xFF8FA8FF),
    primarySoft: Color(0xFF1F2F5C),
    indigo: Color(0xFFA3A8F0),
    secondary: Color(0xFF5FD0C2),
    secondarySoft: Color(0xFF12403B),
    successInk: Color(0xFF6FD3A8),
    warning: Color(0xFF8A6A1E),
    warningInk: Color(0xFFF2C36B),
    warningSoft: Color(0xFF33290F),
    successSoft: Color(0xFF123A2C),
    errorInk: Color(0xFFF2A0A0),
    errorSoft: Color(0xFF40181A),
  );

  /// Pill colours (background, text and icon) for a status badge.
  (Color, Color) badge(BadgeTone tone) => switch (tone) {
    BadgeTone.neutral => (well, muted),
    BadgeTone.info => (primarySoft, primary),
    BadgeTone.success => (successSoft, successInk),
    BadgeTone.warning => (warningSoft, warningInk),
    BadgeTone.error => (errorSoft, errorInk),
    BadgeTone.learning => (secondarySoft, secondary),
  };

  TextStyle get title => AppType.adultTitle.copyWith(color: ink);
  TextStyle get body => AppType.adultBody.copyWith(color: ink);
  TextStyle get mutedText => AppType.adultMuted.copyWith(color: muted);
  TextStyle get label => AppType.adultLabel.copyWith(color: muted);
  TextStyle get mono => AppType.adultMono.copyWith(color: ink);
}

/// A status badge in this screen's palette. In the light view it is the
/// shared [AppBadge] untouched; in the dark view the pill takes the dark
/// set's tints so it sits in the page instead of glowing on it.
class _Badge extends StatelessWidget {
  final String label;
  final IconData icon;
  final BadgeTone tone;
  final bool adult;

  const _Badge({required this.label, required this.icon, this.tone = BadgeTone.neutral, this.adult = true});

  @override
  Widget build(BuildContext context) {
    final p = _P.of(context);
    if (!p.dark) return AppBadge(label: label, icon: icon, tone: tone, adult: adult);
    final (bg, fg) = p.badge(tone);
    return AppBadge(label: label, icon: icon, tone: tone, adult: adult, background: bg, foreground: fg);
  }
}

class _P extends InheritedWidget {
  final InsightsPalette palette;

  const _P({required this.palette, required super.child});

  static InsightsPalette of(BuildContext context) =>
      context.dependOnInheritedWidgetOfExactType<_P>()?.palette ?? InsightsPalette.light;

  @override
  bool updateShouldNotify(_P oldWidget) => oldWidget.palette != palette;
}

class _StatusSkeleton extends StatelessWidget {
  const _StatusSkeleton();

  @override
  Widget build(BuildContext context) => Semantics(
    label: 'Loading server status',
    child: const Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        AppSkeleton(height: 120, radius: AppRadii.lg),
        SizedBox(height: AppSpacing.md),
        AppSkeleton(height: 88, radius: AppRadii.lg),
        SizedBox(height: AppSpacing.md),
        AppSkeleton(height: 88, radius: AppRadii.lg),
      ],
    ),
  );
}

/// Section title in the adult style.
class _Heading extends StatelessWidget {
  final String title;
  final String? subtitle;

  const _Heading(this.title, {this.subtitle});

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.only(bottom: AppSpacing.sm + 4),
    child: Semantics(
      header: true,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(title, style: _P.of(context).title),
          if (subtitle != null) Text(subtitle!, style: _P.of(context).mutedText),
        ],
      ),
    ),
  );
}

class _Card extends StatelessWidget {
  final Widget child;

  const _Card({required this.child});

  @override
  Widget build(BuildContext context) => Container(
    width: double.infinity,
    padding: const EdgeInsets.all(AppSpacing.md),
    decoration: BoxDecoration(
      color: _P.of(context).card,
      borderRadius: BorderRadius.circular(AppRadii.lg),
      border: Border.all(color: _P.of(context).hairline),
    ),
    child: child,
  );
}

/// A label with its value, as a row of a definition list.
class _Fact extends StatelessWidget {
  final String label;
  final String value;
  final bool mono;

  const _Fact(this.label, this.value, {this.mono = false});

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.symmetric(vertical: 5),
    child: Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        SizedBox(width: 148, child: Text(label.toUpperCase(), style: _P.of(context).label)),
        const SizedBox(width: AppSpacing.sm),
        Expanded(child: Text(value, style: mono ? _P.of(context).mono : _P.of(context).body)),
      ],
    ),
  );
}

/// A raw backend identifier, set apart as the "technical" line.
class _Technical extends StatelessWidget {
  final String value;

  const _Technical(this.value);

  @override
  Widget build(BuildContext context) =>
      Text(value, style: _P.of(context).mono.copyWith(fontSize: 12.5, color: _P.of(context).muted, letterSpacing: 0.2));
}

/// Wraps [child] in a tooltip when there is an explanation for it.
class _Explained extends StatelessWidget {
  final String? message;
  final Widget child;

  const _Explained({required this.message, required this.child});

  @override
  Widget build(BuildContext context) => message == null
      ? child
      : Tooltip(
          message: message!,
          waitDuration: const Duration(milliseconds: 300),
          showDuration: const Duration(seconds: 6),
          constraints: const BoxConstraints(maxWidth: 320),
          padding: const EdgeInsets.all(12),
          textStyle: _P.of(context).mutedText.copyWith(color: Colors.white),
          child: child,
        );
}

/// Live policy status from `/health`, exactly as reported.
class _PolicyStatus extends StatelessWidget {
  final BackendHealth health;

  const _PolicyStatus({required this.health});

  @override
  Widget build(BuildContext context) {
    final h = health;
    final learned = h.learnedPolicyActive;
    final gate = h.gatePassed;
    final eval = h.offlineEvaluation;
    return Column(
      key: const Key('insights-policy'),
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        const _Heading('Active policy', subtitle: 'What the tutor server reports right now.'),
        _Card(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Container(
                    width: 48,
                    height: 48,
                    decoration: BoxDecoration(
                      color: learned ? _P.of(context).secondarySoft : _P.of(context).primarySoft,
                      borderRadius: BorderRadius.circular(14),
                    ),
                    child: Icon(
                      learned ? Icons.hub_outlined : Icons.rule_rounded,
                      color: learned ? _P.of(context).secondary : _P.of(context).primary,
                    ),
                  ),
                  const SizedBox(width: AppSpacing.md),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          h.isDemo
                              ? 'Demo: no server, no policy'
                              : (learned ? 'Learned policy (Double DQN)' : 'Rule-based fallback'),
                          key: const Key('insights-policy-title'),
                          style: _P.of(context).title.copyWith(fontSize: 20),
                        ),
                        Text(
                          h.decisionMaker ??
                              (learned ? 'The gated checkpoint is making the decisions.' : 'Transparent rules decide.'),
                          style: _P.of(context).mutedText,
                        ),
                      ],
                    ),
                  ),
                ],
              ),
              const SizedBox(height: AppSpacing.md),
              Wrap(
                spacing: AppSpacing.sm,
                runSpacing: AppSpacing.sm,
                children: [
                  _Badge(
                    adult: true,
                    label: gate == null ? 'Gate: not run' : (gate ? 'Gate: passed' : 'Gate: failed'),
                    icon: gate == null
                        ? Icons.help_outline_rounded
                        : (gate ? Icons.verified_outlined : Icons.report_gmailerrorred_rounded),
                    tone: gate == null ? BadgeTone.neutral : (gate ? BadgeTone.success : BadgeTone.warning),
                  ),
                  if (!h.isDemo)
                    _Badge(
                      adult: true,
                      label: learned ? 'Fallback: standing by' : 'Fallback: deciding',
                      icon: Icons.alt_route_rounded,
                      tone: learned ? BadgeTone.neutral : BadgeTone.info,
                    ),
                  if (h.safetyLayerActive != null)
                    _Badge(
                      adult: true,
                      label: h.safetyLayerActive! ? 'Safety layer: on' : 'Safety layer: off',
                      icon: Icons.shield_outlined,
                      tone: h.safetyLayerActive! ? BadgeTone.success : BadgeTone.error,
                    ),
                ],
              ),
            ],
          ),
        ),
        const SizedBox(height: AppSpacing.md),
        _Card(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text('Deployment', style: _P.of(context).title),
              const SizedBox(height: AppSpacing.xs),
              _Fact('Server mode', h.policyMode, mono: true),
              if (h.algorithm != null) _Fact('Algorithm', h.algorithm!),
              if (h.network != null) _Fact('Network', h.network!, mono: true),
              if (h.stateDim != null && h.actionCount != null)
                _Fact('State / actions', '${h.stateDim} features, ${h.actionCount} actions', mono: true),
              if (h.sourceRun != null) _Fact('Checkpoint', h.sourceRun!, mono: true),
              if (h.checkpointSha256 != null)
                _Fact(
                  'SHA-256',
                  '${h.checkpointSha256!.substring(0, h.checkpointSha256!.length.clamp(0, 16))}...',
                  mono: true,
                ),
            ],
          ),
        ),
        const SizedBox(height: AppSpacing.md),
        _Card(
          child: Column(
            key: const Key('insights-gate'),
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text('Behavioural gate', style: _P.of(context).title),
              Text(
                'Before the learned policy may decide, the server asks it what it would do for a set of '
                'reference learners. If any answer is unsafe, the rule-based fallback is used instead.',
                style: _P.of(context).mutedText,
              ),
              const SizedBox(height: AppSpacing.sm),
              _Fact('Result', gate == null ? 'not run' : (gate ? 'passed' : 'failed')),
              if (h.gateEnabled != null) _Fact('Enforced', h.gateEnabled! ? 'yes' : 'no'),
              if (h.gateFailures.isNotEmpty || h.fallbackReasons.isNotEmpty) ...[
                const SizedBox(height: AppSpacing.sm),
                Text('REASONS REPORTED BY THE SERVER', style: _P.of(context).label),
                for (final r in (h.fallbackReasons.isNotEmpty ? h.fallbackReasons : h.gateFailures))
                  Padding(
                    padding: const EdgeInsets.only(top: 4),
                    child: Text('- $r', style: _P.of(context).mutedText),
                  ),
              ],
              if (h.gateProbes.isNotEmpty) ...[
                const SizedBox(height: AppSpacing.md),
                Text('WHAT THE POLICY CHOSE FOR EACH REFERENCE LEARNER', style: _P.of(context).label),
                for (final e in h.gateProbes.entries) _ProbeRow(probe: e.key, action: e.value),
              ],
              if (h.lowFatigueActionCounts.isNotEmpty || h.lowFatigueBreakRate != null) ...[
                const SizedBox(height: AppSpacing.md),
                _LowFatigue(counts: h.lowFatigueActionCounts, breakRate: h.lowFatigueBreakRate),
              ],
            ],
          ),
        ),
        if (eval != null && eval.$2.isNotEmpty) ...[
          const SizedBox(height: AppSpacing.md),
          _OfflineEvaluation(sourceKey: eval.$1, values: eval.$2),
        ],
      ],
    );
  }
}

/// One gate probe: who the reference learner is, what the policy chose, and
/// the raw probe key and action underneath.
class _ProbeRow extends StatelessWidget {
  final String probe;
  final String action;

  const _ProbeRow({required this.probe, required this.action});

  @override
  Widget build(BuildContext context) {
    final g = PolicyGlossary.gateProbe(probe);
    final deployed = PolicyGlossary.isDeployedVariant(probe);
    final title = g == null ? probe.replaceAll('_', ' ') : '${g.title}${deployed ? ' (as deployed)' : ''}';
    final tip = g == null
        ? null
        : '${g.meaning}${deployed ? ' Checked again with the observation built the way the running server builds it.' : ''}';
    return _Explained(
      message: tip,
      child: Semantics(
        label: '$title. Policy chose: ${PolicyGlossary.actionTitle(action)}. ${tip ?? ''}',
        child: ExcludeSemantics(
          child: Padding(
            padding: const EdgeInsets.only(top: AppSpacing.sm),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Expanded(
                      child: Text(title, style: _P.of(context).body.copyWith(fontWeight: FontWeight.w600)),
                    ),
                    if (g != null) Icon(Icons.info_outline_rounded, size: 16, color: _P.of(context).muted),
                  ],
                ),
                Text('Chose: ${PolicyGlossary.actionTitle(action)}', style: _P.of(context).mutedText),
                _Technical('$probe = $action'),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

/// G4: how the checkpoint's choices were spread over the low-fatigue probe
/// population. Counts are the gate's own.
class _LowFatigue extends StatelessWidget {
  final Map<String, int> counts;
  final double? breakRate;

  const _LowFatigue({required this.counts, required this.breakRate});

  @override
  Widget build(BuildContext context) {
    final g4 = PolicyGlossary.gateProbes['G4']!;
    final total = counts.values.fold<int>(0, (a, b) => a + b);
    final rows = counts.entries.where((e) => e.value > 0).toList()..sort((a, b) => b.value.compareTo(a.value));
    return Column(
      key: const Key('insights-low-fatigue'),
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        _Explained(
          message: g4.meaning,
          child: Text('${g4.title.toUpperCase()}: WHAT THE POLICY CHOSE', style: _P.of(context).label),
        ),
        if (breakRate != null)
          Padding(
            padding: const EdgeInsets.only(top: 4),
            child: Text(
              'Breaks requested in ${(breakRate! * 100).round()}% of these states. The gate fails at 25% or more.',
              style: _P.of(context).mutedText,
            ),
          ),
        if (breakRate != null) _Technical('low_fatigue_break_rate = $breakRate'),
        const SizedBox(height: AppSpacing.xs),
        for (final e in rows)
          _Explained(
            message: '${PolicyGlossary.action(e.key)?.meaning ?? ''}\n${e.key}'.trim(),
            child: Semantics(
              label: '${PolicyGlossary.actionTitle(e.key)}: ${e.value} of $total',
              child: ExcludeSemantics(
                child: Padding(
                  padding: const EdgeInsets.symmetric(vertical: 3),
                  child: Row(
                    children: [
                      Expanded(
                        flex: 6,
                        child: Text(
                          PolicyGlossary.actionTitle(e.key),
                          style: _P.of(context).mutedText.copyWith(color: _P.of(context).ink),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      const SizedBox(width: AppSpacing.sm),
                      Expanded(
                        flex: 5,
                        child: ClipRRect(
                          borderRadius: BorderRadius.circular(4),
                          child: LinearProgressIndicator(
                            value: total == 0 ? 0 : e.value / total,
                            minHeight: 8,
                            backgroundColor: _P.of(context).track,
                            color: e.key == 'SUGGEST_BREAK' ? _P.of(context).warningInk : _P.of(context).primary,
                          ),
                        ),
                      ),
                      SizedBox(
                        width: 40,
                        child: Text('${e.value}', textAlign: TextAlign.right, style: _P.of(context).mono),
                      ),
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

/// The offline evaluation written in the checkpoint manifest. Simulation
/// only, and labelled so.
class _OfflineEvaluation extends StatelessWidget {
  final String sourceKey;
  final Map<String, double> values;

  const _OfflineEvaluation({required this.sourceKey, required this.values});

  static const _names = {
    'checkpoint': 'This checkpoint',
    'rule_based': 'Rule-based policy',
    'do_nothing': 'No intervention',
  };

  @override
  Widget build(BuildContext context) {
    String cell(String who, String metric) {
      final v = values['${who}_$metric'];
      return v == null ? 'n/a' : (v > 0 ? '+$v' : '$v');
    }

    final who = [
      for (final k in _names.keys)
        if (values.keys.any((v) => v.startsWith('${k}_'))) k,
    ];
    return _Card(
      child: Column(
        key: const Key('insights-evaluation'),
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text('Offline evaluation (simulation)', style: _P.of(context).title),
          Text(
            'Recorded in the checkpoint manifest. These are results with simulated learners, '
            'not with children, and do not show that the tutor helps a real child.',
            style: _P.of(context).mutedText,
          ),
          const SizedBox(height: AppSpacing.sm),
          Row(
            children: [
              Expanded(flex: 5, child: Text('POLICY', style: _P.of(context).label)),
              Expanded(
                flex: 3,
                child: Text('QUALITY GAIN', style: _P.of(context).label, textAlign: TextAlign.right),
              ),
              Expanded(
                flex: 3,
                child: Text('RETURN', style: _P.of(context).label, textAlign: TextAlign.right),
              ),
            ],
          ),
          const Divider(height: AppSpacing.md),
          for (final w in who)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 4),
              child: Row(
                children: [
                  Expanded(
                    flex: 5,
                    child: Text(
                      _names[w]!,
                      style: _P
                          .of(context)
                          .body
                          .copyWith(fontWeight: w == 'checkpoint' ? FontWeight.w600 : FontWeight.w400),
                    ),
                  ),
                  Expanded(
                    flex: 3,
                    child: Text(cell(w, 'quality_gain_mean'), style: _P.of(context).mono, textAlign: TextAlign.right),
                  ),
                  Expanded(
                    flex: 3,
                    child: Text(cell(w, 'return_mean'), style: _P.of(context).mono, textAlign: TextAlign.right),
                  ),
                ],
              ),
            ),
          const SizedBox(height: AppSpacing.xs),
          _Technical(sourceKey),
        ],
      ),
    );
  }
}

/// How each accepted attempt in this run was decided.
class _DecisionLog extends StatelessWidget {
  final List<JournalEntry> entries; // most recent first

  const _DecisionLog({required this.entries});

  @override
  Widget build(BuildContext context) {
    return Column(
      key: const Key('insights-decisions'),
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        _Heading(
          'Decisions in this run',
          subtitle: entries.isEmpty
              ? null
              : '${entries.length} accepted ${entries.length == 1 ? 'attempt' : 'attempts'}, most recent first. '
                    'Kept in memory only. Select a step to see what it means.',
        ),
        if (entries.isEmpty)
          _Card(
            child: Padding(
              padding: const EdgeInsets.symmetric(vertical: AppSpacing.lg),
              child: Column(
                children: [
                  SizedBox(width: 120, height: 56, child: AppStrokeMotif(onDark: _P.of(context).dark)),
                  const SizedBox(height: AppSpacing.sm),
                  Text('No decisions yet', style: _P.of(context).title, textAlign: TextAlign.center),
                  const SizedBox(height: 4),
                  Text(
                    'After the learner submits an attempt, the tutor\'s decision appears here: '
                    'what the policy proposed, what each safeguard did, and what the learner saw.',
                    style: _P.of(context).mutedText,
                    textAlign: TextAlign.center,
                  ),
                ],
              ),
            ),
          )
        else ...[
          _StateVisual(entry: entries.first),
          const SizedBox(height: AppSpacing.md),
          for (final e in entries.take(50))
            Padding(
              padding: const EdgeInsets.only(bottom: AppSpacing.sm + 4),
              child: _DecisionCard(entry: e),
            ),
        ],
      ],
    );
  }
}

String _two(int v) => v.toString().padLeft(2, '0');

enum _StageState { none, kept, changed }

class _Stage {
  final String label;

  /// Plain-language reading.
  final String title;

  /// The backend's raw value.
  final String technical;
  final _StageState state;

  /// What the value means (glossary), shown when the step is selected.
  final String? meaning;

  /// Why a layer changed the action, as the backend reported it.
  final String reason;
  final IconData icon;

  const _Stage({
    required this.label,
    required this.title,
    required this.technical,
    required this.icon,
    this.state = _StageState.none,
    this.meaning,
    this.reason = '',
  });
}

class _DecisionCard extends StatefulWidget {
  final JournalEntry entry;

  const _DecisionCard({required this.entry});

  @override
  State<_DecisionCard> createState() => _DecisionCardState();
}

class _DecisionCardState extends State<_DecisionCard> {
  int? _selected;

  List<_Stage> _stages() {
    final r = widget.entry.result;
    final ped = r.pedagogical;
    final proposed = (ped?['raw_action_name'] ?? r.safety.rawActionName).toString();
    final shaped = ped?['shaped_action_name']?.toString();
    final pedChanged = ped?['overridden'] == true;
    final safe = r.safety.safeActionName;
    final safetyChanged = r.safety.overridden;
    return [
      _Stage(
        label: r.decisionSource == 'demo_script' ? 'Script proposed' : 'Policy proposed',
        title: PolicyGlossary.actionTitle(proposed),
        technical: proposed,
        icon: Icons.hub_outlined,
        meaning: PolicyGlossary.action(proposed)?.meaning,
      ),
      if (shaped != null)
        _Stage(
          label: 'Pedagogical layer',
          title: PolicyGlossary.actionTitle(shaped),
          technical: pedChanged ? shaped : 'kept ($shaped)',
          icon: Icons.school_outlined,
          state: pedChanged ? _StageState.changed : _StageState.kept,
          meaning:
              'Teaching rules that can replace the proposal, for example to avoid repeating the same '
              'intervention. ${PolicyGlossary.action(shaped)?.meaning ?? ''}',
          reason: [ped?['rule'], ped?['reason']].where((v) => v != null && '$v'.isNotEmpty).join(': '),
        ),
      _Stage(
        label: 'Safety layer',
        title: PolicyGlossary.actionTitle(safe),
        technical: safetyChanged ? safe : 'kept ($safe)',
        icon: Icons.shield_outlined,
        state: safetyChanged ? _StageState.changed : _StageState.kept,
        meaning: 'Hard limits checked last, on every decision. ${PolicyGlossary.action(safe)?.meaning ?? ''}',
        reason: r.safety.reasons.join('; '),
      ),
      _Stage(
        label: 'Learner saw',
        title: '"${r.intervention.message}"',
        technical: r.intervention.type,
        icon: Icons.child_care_rounded,
        meaning: 'The message shown to the learner after this attempt.',
      ),
    ];
  }

  @override
  Widget build(BuildContext context) {
    final entry = widget.entry;
    final r = entry.result;
    final dqn = r.decisionSource == 'dqn';
    final stages = _stages();
    final pedChanged = r.pedagogical?['overridden'] == true;
    final changed = [
      for (final s in stages)
        if (s.state == _StageState.changed && s.reason.isNotEmpty) s,
    ];
    final sel = _selected == null ? null : stages[_selected!];
    return _Card(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  '${entry.label}  ·  ${entry.score100.round()}/100',
                  style: _P.of(context).title.copyWith(fontSize: 16),
                ),
              ),
              Text(
                '${_two(entry.at.hour)}:${_two(entry.at.minute)}:${_two(entry.at.second)}',
                style: _P.of(context).mono.copyWith(color: _P.of(context).muted),
              ),
            ],
          ),
          const SizedBox(height: AppSpacing.sm),
          Wrap(
            spacing: AppSpacing.sm,
            runSpacing: AppSpacing.xs,
            children: [
              _Explained(
                message: PolicyGlossary.decisionSources[r.decisionSource]?.meaning,
                child: _Badge(
                  adult: true,
                  label: PolicyGlossary.sourceTitle(r.decisionSource),
                  icon: dqn ? Icons.hub_outlined : Icons.rule_rounded,
                  tone: dqn ? BadgeTone.learning : BadgeTone.info,
                ),
              ),
              if (pedChanged)
                const _Badge(
                  adult: true,
                  label: 'Pedagogical layer changed it',
                  icon: Icons.school_outlined,
                  tone: BadgeTone.warning,
                ),
              if (r.safety.overridden)
                const _Badge(
                  adult: true,
                  label: 'Safety override',
                  icon: Icons.shield_outlined,
                  tone: BadgeTone.warning,
                ),
              _Badge(
                adult: true,
                label: entry.mode == 'free_writing' ? 'Independent' : 'Tracing',
                icon: entry.mode == 'free_writing' ? Icons.edit_rounded : Icons.gesture_rounded,
              ),
            ],
          ),
          const SizedBox(height: AppSpacing.md),
          _Pipeline(
            stages: stages,
            selected: _selected,
            onSelect: (i) => setState(() => _selected = _selected == i ? null : i),
          ),
          for (final s in changed)
            Padding(
              padding: const EdgeInsets.only(top: AppSpacing.sm),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Padding(
                    padding: const EdgeInsets.only(top: 2),
                    child: Icon(Icons.swap_horiz_rounded, size: 18, color: _P.of(context).warningInk),
                  ),
                  const SizedBox(width: 6),
                  Expanded(
                    child: Text.rich(
                      TextSpan(
                        children: [
                          TextSpan(
                            text: '${s.label} changed it. ',
                            style: _P
                                .of(context)
                                .mutedText
                                .copyWith(color: _P.of(context).ink, fontWeight: FontWeight.w600),
                          ),
                          TextSpan(text: s.reason, style: _P.of(context).mutedText),
                        ],
                      ),
                    ),
                  ),
                ],
              ),
            ),
          if (sel != null)
            Container(
              key: const Key('stage-detail'),
              width: double.infinity,
              margin: const EdgeInsets.only(top: AppSpacing.sm),
              padding: const EdgeInsets.all(AppSpacing.sm + 4),
              decoration: BoxDecoration(color: _P.of(context).well, borderRadius: BorderRadius.circular(AppRadii.sm)),
              child: Semantics(
                liveRegion: true,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '${sel.label}: ${sel.title}',
                      style: _P.of(context).body.copyWith(fontWeight: FontWeight.w600),
                    ),
                    if (sel.meaning != null) Text(sel.meaning!.trim(), style: _P.of(context).mutedText),
                    if (sel.reason.isNotEmpty) Text('Reason reported: ${sel.reason}', style: _P.of(context).mutedText),
                    const SizedBox(height: 4),
                    _Technical('technical: ${sel.technical}'),
                  ],
                ),
              ),
            ),
        ],
      ),
    );
  }
}

/// The decision pipeline: left to right when there is room, top to bottom
/// otherwise. Each step is a button that opens its explanation.
class _Pipeline extends StatelessWidget {
  final List<_Stage> stages;
  final int? selected;
  final ValueChanged<int> onSelect;

  const _Pipeline({required this.stages, required this.selected, required this.onSelect});

  @override
  Widget build(BuildContext context) => LayoutBuilder(
    builder: (context, c) {
      final horizontal = c.maxWidth >= 600;
      final tiles = [
        for (var i = 0; i < stages.length; i++)
          _StageTile(stage: stages[i], selected: selected == i, onTap: () => onSelect(i)),
      ];
      if (!horizontal) {
        return Column(
          key: const Key('pipeline-vertical'),
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            for (var i = 0; i < tiles.length; i++) ...[
              tiles[i],
              if (i < tiles.length - 1)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 2),
                  child: Icon(Icons.arrow_downward_rounded, size: 18, color: _P.of(context).border),
                ),
            ],
          ],
        );
      }
      return IntrinsicHeight(
        key: const Key('pipeline-horizontal'),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            for (var i = 0; i < tiles.length; i++) ...[
              Expanded(child: tiles[i]),
              if (i < tiles.length - 1)
                SizedBox(
                  width: 22,
                  child: Center(child: Icon(Icons.arrow_forward_rounded, size: 18, color: _P.of(context).border)),
                ),
            ],
          ],
        ),
      );
    },
  );
}

class _StageTile extends StatelessWidget {
  final _Stage stage;
  final bool selected;
  final VoidCallback onTap;

  const _StageTile({required this.stage, required this.selected, required this.onTap});

  @override
  Widget build(BuildContext context) {
    final s = stage;
    final changed = s.state == _StageState.changed;
    final border = selected ? _P.of(context).primary : (changed ? _P.of(context).warningInk : _P.of(context).hairline);
    final stateWord = switch (s.state) {
      _StageState.none => '',
      _StageState.kept => 'Kept',
      _StageState.changed => 'Changed',
    };
    return _Explained(
      message: s.meaning?.trim(),
      child: Semantics(
        button: true,
        selected: selected,
        label: '${s.label}${stateWord.isEmpty ? '' : ', $stateWord'}: ${s.title}. Technical value ${s.technical}.',
        child: ExcludeSemantics(
          child: Material(
            color: changed ? _P.of(context).warningSoft : _P.of(context).bg,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(AppRadii.sm),
              side: BorderSide(color: border, width: selected ? 2 : 1),
            ),
            clipBehavior: Clip.antiAlias,
            child: InkWell(
              onTap: onTap,
              child: ConstrainedBox(
                constraints: const BoxConstraints(minHeight: AppSpacing.touchTarget),
                child: Padding(
                  padding: const EdgeInsets.all(10),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Row(
                        children: [
                          Icon(s.icon, size: 16, color: changed ? _P.of(context).warningInk : _P.of(context).muted),
                          const SizedBox(width: 6),
                          Expanded(
                            child: Text(
                              s.label.toUpperCase(),
                              style: _P.of(context).label.copyWith(fontSize: 11, letterSpacing: 0.3),
                              maxLines: 2,
                              overflow: TextOverflow.ellipsis,
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 4),
                      Text(
                        s.title,
                        style: _P.of(context).body.copyWith(fontWeight: FontWeight.w600, height: 1.3),
                        maxLines: 3,
                        overflow: TextOverflow.ellipsis,
                      ),
                      const SizedBox(height: 2),
                      _Technical(s.technical),
                      if (stateWord.isNotEmpty) ...[
                        const SizedBox(height: 6),
                        Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(
                              changed ? Icons.swap_horiz_rounded : Icons.check_rounded,
                              size: 14,
                              color: changed ? _P.of(context).warningInk : _P.of(context).successInk,
                            ),
                            const SizedBox(width: 4),
                            Text(
                              stateWord,
                              style: _P
                                  .of(context)
                                  .label
                                  .copyWith(color: changed ? _P.of(context).warningInk : _P.of(context).successInk),
                            ),
                          ],
                        ),
                      ],
                    ],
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

/// The 12-feature state the policy saw for the latest attempt, as a compact
/// grid of bars. Labelled as what the values are.
class _StateVisual extends StatelessWidget {
  final JournalEntry entry;

  const _StateVisual({required this.entry});

  @override
  Widget build(BuildContext context) {
    final r = entry.result;
    final names = r.stateFeatureNames;
    final has = names.isNotEmpty && names.length == r.stateVector.length;
    if (!has) return const SizedBox.shrink();
    return _Card(
      child: Column(
        key: const Key('insights-state'),
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text('State the policy saw (latest attempt)', style: _P.of(context).title),
          Text(
            '${names.length} features. Those marked "proxy" are heuristic proxies, not measurements of a child.',
            style: _P.of(context).mutedText,
          ),
          const SizedBox(height: AppSpacing.sm),
          LayoutBuilder(
            builder: (context, c) {
              final cols = c.maxWidth >= 560 ? 3 : 2;
              const gap = AppSpacing.md;
              final w = (c.maxWidth - gap * (cols - 1)) / cols;
              return Wrap(
                spacing: gap,
                runSpacing: AppSpacing.sm,
                children: [
                  for (var i = 0; i < names.length; i++)
                    SizedBox(
                      width: w,
                      child: _FeatureCell(name: names[i], value: r.stateVector[i]),
                    ),
                ],
              );
            },
          ),
        ],
      ),
    );
  }
}

class _FeatureCell extends StatelessWidget {
  final String name;
  final double value;

  const _FeatureCell({required this.name, required this.value});

  @override
  Widget build(BuildContext context) {
    final f = PolicyGlossary.stateFeatures[name];
    final title = f?.title ?? name.replaceAll('_', ' ');
    final min = f?.min ?? 0, max = f?.max ?? 1;
    return _Explained(
      message: f == null ? null : '${f.meaning}\nRange $min to $max. Technical: $name',
      child: Semantics(
        label: '$title: ${value.toStringAsFixed(2)}. ${f?.meaning ?? ''}',
        child: ExcludeSemantics(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Expanded(
                    child: Text(
                      title,
                      style: _P.of(context).mutedText.copyWith(color: _P.of(context).ink, fontSize: 13),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                  Text(value.toStringAsFixed(2), style: _P.of(context).mono.copyWith(fontSize: 13)),
                ],
              ),
              const SizedBox(height: 4),
              SizedBox(
                height: 6,
                width: double.infinity,
                child: CustomPaint(
                  painter: _RangeBarPainter(
                    value: value,
                    min: min,
                    max: max,
                    proxy: f?.proxy ?? false,
                    palette: _P.of(context),
                  ),
                ),
              ),
              const SizedBox(height: 2),
              _Technical(name),
            ],
          ),
        ),
      ),
    );
  }
}

/// A bar from the range's zero to the value. A range that spans zero
/// (the trend) grows left or right from the middle.
class _RangeBarPainter extends CustomPainter {
  final double value, min, max;
  final bool proxy;
  final InsightsPalette palette;

  _RangeBarPainter({
    required this.value,
    required this.min,
    required this.max,
    required this.proxy,
    required this.palette,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final r = Radius.circular(size.height / 2);
    canvas.drawRRect(RRect.fromRectAndRadius(Offset.zero & size, r), Paint()..color = palette.track);
    double x(double v) => ((v.clamp(min, max) - min) / (max - min)) * size.width;
    final zero = x(0), at = x(value);
    final left = zero < at ? zero : at, right = zero < at ? at : zero;
    if (right - left > 0.5) {
      canvas.drawRRect(
        RRect.fromRectAndRadius(Rect.fromLTRB(left, 0, right, size.height), r),
        Paint()..color = proxy ? palette.indigo : palette.primary,
      );
    }
    if (min < 0) {
      canvas.drawRect(Rect.fromLTWH(zero - 0.75, 0, 1.5, size.height), Paint()..color = palette.border);
    }
  }

  @override
  bool shouldRepaint(covariant _RangeBarPainter old) =>
      old.value != value || old.min != min || old.max != max || old.proxy != proxy || old.palette != palette;
}
