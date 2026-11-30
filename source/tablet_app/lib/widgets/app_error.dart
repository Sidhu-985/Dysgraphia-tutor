import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../theme/app_theme.dart';

/// Last-resort error handling. An error nothing else caught is written to
/// the debug log and noted here; the app then shows a calm notice meant for
/// the supervising adult instead of a red screen or a silent failure.
///
/// Nothing is sent anywhere, and nothing about the learner is recorded.
abstract final class AppErrors {
  /// A short description of the most recent uncaught error, or null.
  static final ValueNotifier<String?> last = ValueNotifier<String?>(null);

  static void record(Object error, [StackTrace? stack]) {
    debugPrint('Uncaught error: $error');
    if (stack != null) debugPrintStack(stackTrace: stack, maxFrames: 20);
    // Notifying during a build is not allowed, so wait for the frame to end.
    scheduleMicrotask(() => last.value = error.toString().split('\n').first);
  }

  /// Installs the handlers. Called once from `main`, never from tests (the
  /// test framework needs its own `FlutterError.onError`).
  static void install() {
    final previous = FlutterError.onError;
    FlutterError.onError = (details) {
      previous?.call(details); // keeps the normal console report
      if (!details.silent) record(details.exception, details.stack);
    };
    PlatformDispatcher.instance.onError = (error, stack) {
      record(error, stack);
      return true;
    };
    ErrorWidget.builder = (details) => const FriendlyErrorPanel();
  }

  /// Runs [body] so that errors thrown outside Flutter's own callbacks
  /// (timers, futures nobody awaited) are also recorded.
  static void guard(void Function() body) => runZonedGuarded(body, record);
}

/// Stands in for a part of the screen that failed to build.
class FriendlyErrorPanel extends StatelessWidget {
  const FriendlyErrorPanel({super.key});

  @override
  Widget build(BuildContext context) => Container(
    color: AppColors.softBlue,
    alignment: Alignment.center,
    padding: const EdgeInsets.all(AppSpacing.md),
    child: const Directionality(
      textDirection: TextDirection.ltr,
      child: Text(
        'This part could not be shown. Please ask a grown-up to go back and try again.',
        textAlign: TextAlign.center,
        style: TextStyle(fontFamily: kAppFontFamily, fontSize: 16, color: AppColors.ink, height: 1.4),
      ),
    ),
  );
}

/// Wraps the app (via `MaterialApp.builder`) and shows a notice for the
/// adult when [AppErrors.last] is set. The notice names the problem in one
/// line, never blocks the child's screen, and can be dismissed.
class AppErrorNotice extends StatelessWidget {
  final Widget child;

  const AppErrorNotice({super.key, required this.child});

  @override
  Widget build(BuildContext context) => ValueListenableBuilder<String?>(
    valueListenable: AppErrors.last,
    child: child,
    builder: (context, error, child) => Column(
      children: [
        if (error != null)
          Material(
            key: const Key('app-error-notice'),
            color: AppColors.warningSoft,
            child: SafeArea(
              bottom: false,
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: AppSpacing.md, vertical: AppSpacing.xs),
                child: Row(
                  children: [
                    const Icon(Icons.error_outline_rounded, color: AppColors.warningInk),
                    const SizedBox(width: AppSpacing.sm),
                    Expanded(
                      child: Semantics(
                        liveRegion: true,
                        child: Text(
                          'For the adult: something went wrong, but the app is still running. '
                          'If it keeps happening, restart the app. ($error)',
                          style: AppType.adultMuted.copyWith(color: AppColors.ink),
                          maxLines: 3,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ),
                    TextButton(
                      key: const Key('app-error-dismiss'),
                      onPressed: () => AppErrors.last.value = null,
                      child: const Text('Dismiss'),
                    ),
                  ],
                ),
              ),
            ),
          ),
        Expanded(child: child!),
      ],
    ),
  );
}
