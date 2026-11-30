import 'package:flutter/material.dart';

import '../models/learner_journal.dart';
import '../screens/session_screen.dart';
import '../services/api_service.dart';
import '../theme/app_theme.dart';
import 'demo_backend.dart';
import 'demo_tour.dart';

/// Marks the subtree as the evaluator demo, so screens can say so and can
/// hide the entry into the demo itself.
class DemoScope extends InheritedWidget {
  const DemoScope({super.key, required super.child});

  static bool isDemo(BuildContext context) => context.getInheritedWidgetOfExactType<DemoScope>() != null;

  @override
  bool updateShouldNotify(DemoScope oldWidget) => false;
}

/// The evaluator demo: the real screens, running against [DemoBackend]
/// instead of a server, under a permanent "Demo, synthetic data" bar.
///
/// It is sealed off from real use:
///  * its own [ApiService], whose client never opens a connection;
///  * its own [LearnerJournal], thrown away on exit. The real journal above
///    is not reachable from the demo's screens (the nearest [JournalScope]
///    is this one);
///  * its own navigator, so leaving the demo returns to exactly the screen
///    it was opened from.
class DemoShell extends StatefulWidget {
  /// Starts the guided tour as soon as the demo opens.
  final bool autoTour;

  const DemoShell({super.key, this.autoTour = false});

  @override
  State<DemoShell> createState() => _DemoShellState();
}

class _DemoShellState extends State<DemoShell> {
  final DemoBackend _backend = DemoBackend();
  late final ApiService _api = ApiService(baseUrl: 'http://demo.invalid', client: _backend.client());
  final LearnerJournal _journal = LearnerJournal();
  final GlobalKey<NavigatorState> _nav = GlobalKey<NavigatorState>();
  final GlobalKey _stage = GlobalKey();
  late final DemoTour _tour = DemoTour(navigator: _nav, stage: _stage, api: _api);

  @override
  void initState() {
    super.initState();
    if (widget.autoTour) WidgetsBinding.instance.addPostFrameCallback((_) => _tour.run());
  }

  @override
  void dispose() {
    _tour.cancel();
    _tour.dispose();
    _api.close();
    _journal.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => DemoScope(
    child: JournalScope(
      journal: _journal,
      child: Scaffold(
        body: Column(
          children: [
            ValueListenableBuilder<String?>(
              valueListenable: _tour.step,
              builder: (context, step, _) => _DemoBar(
                step: step,
                onTour: step == null ? _tour.run : null,
                onStop: step == null ? null : _tour.cancel,
                onExit: () {
                  _tour.cancel();
                  Navigator.of(context).pop();
                },
              ),
            ),
            Expanded(
              child: NavigatorPopHandler(
                onPopWithResult: (_) => _nav.currentState?.maybePop(),
                child: KeyedSubtree(
                  key: _stage,
                  child: Navigator(
                    key: _nav,
                    onGenerateRoute: (_) => MaterialPageRoute<void>(builder: (_) => SessionScreen(api: _api)),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    ),
  );
}

class _DemoBar extends StatelessWidget {
  final String? step;
  final VoidCallback? onTour;
  final VoidCallback? onStop;
  final VoidCallback onExit;

  const _DemoBar({required this.step, required this.onTour, required this.onStop, required this.onExit});

  @override
  Widget build(BuildContext context) {
    final style = AppType.adultMuted.copyWith(color: AppColors.ink);
    return Material(
      key: const Key('demo-bar'),
      color: AppColors.warningSoft,
      child: SafeArea(
        bottom: false,
        child: Container(
          decoration: const BoxDecoration(
            border: Border(bottom: BorderSide(color: AppColors.warning, width: 1.5)),
          ),
          padding: const EdgeInsets.symmetric(horizontal: AppSpacing.md, vertical: AppSpacing.xs),
          child: LayoutBuilder(
            builder: (context, c) {
              final message = Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Icon(Icons.science_outlined, color: AppColors.warningInk),
                  const SizedBox(width: AppSpacing.sm),
                  Expanded(
                    child: Semantics(
                      liveRegion: true,
                      child: Text.rich(
                        TextSpan(
                          children: [
                            TextSpan(
                              text: DemoBackend.label,
                              style: style.copyWith(fontWeight: FontWeight.w700, color: AppColors.warningInk),
                            ),
                            TextSpan(
                              text: step == null
                                  ? '. No server and no learner record. Scores and decisions are scripted, '
                                        'not computed from what is drawn.'
                                  : '. Guided tour: $step',
                            ),
                          ],
                        ),
                        style: style,
                        maxLines: 4,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                  ),
                ],
              );
              final actions = Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  if (onTour != null)
                    TextButton.icon(
                      key: const Key('demo-tour'),
                      onPressed: onTour,
                      icon: const Icon(Icons.play_arrow_rounded),
                      label: const Text('Guided tour'),
                    ),
                  if (onStop != null)
                    TextButton.icon(
                      key: const Key('demo-tour-stop'),
                      onPressed: onStop,
                      icon: const Icon(Icons.stop_rounded),
                      label: const Text('Stop'),
                    ),
                  TextButton(key: const Key('demo-exit'), onPressed: onExit, child: const Text('Exit demo')),
                ],
              );
              // Phones: the message above, the actions below.
              return c.maxWidth < 640
                  ? Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        message,
                        Align(
                          alignment: Alignment.centerRight,
                          child: FittedBox(child: actions),
                        ),
                      ],
                    )
                  : Row(
                      children: [
                        Expanded(child: message),
                        const SizedBox(width: AppSpacing.sm),
                        actions,
                      ],
                    );
            },
          ),
        ),
      ),
    );
  }
}
