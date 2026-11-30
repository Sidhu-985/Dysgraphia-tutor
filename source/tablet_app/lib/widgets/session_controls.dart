import 'package:flutter/material.dart';

import '../theme/app_theme.dart';

/// Bottom toolbar: Clear / Undo / Retry / Submit. Every callback is
/// provided by the parent screen; this widget has no logic of its own.
/// Buttons are at least 64 dp tall, so they are easy for children to hit.
///
/// Layouts: one row (tablets), a compact row with icon-over-label tools
/// (phones), or a column beside the canvas ([vertical], wide landscape).
class SessionControls extends StatelessWidget {
  final VoidCallback onClear;
  final VoidCallback onUndo;
  final VoidCallback onRetry;
  final VoidCallback onSubmit;
  final bool submitEnabled;
  final bool isSubmitting;
  final bool vertical;

  const SessionControls({
    super.key,
    required this.onClear,
    required this.onUndo,
    required this.onRetry,
    required this.onSubmit,
    this.submitEnabled = true,
    this.isSubmitting = false,
    this.vertical = false,
  });

  @override
  Widget build(BuildContext context) {
    // A plain ElevatedButton (not ElevatedButton.icon, which builds a
    // private subclass) so `find.byType(ElevatedButton)` matches it.
    Widget submitButton({bool compact = false}) => ElevatedButton(
      key: const Key('submit'),
      onPressed: submitEnabled && !isSubmitting ? onSubmit : null,
      style: ElevatedButton.styleFrom(
        minimumSize: Size(compact ? 0 : 140, AppSpacing.touchTarget),
        padding: compact ? const EdgeInsets.symmetric(horizontal: AppSpacing.sm) : null,
      ),
      child: FittedBox(
        fit: BoxFit.scaleDown,
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            isSubmitting
                ? const SizedBox(
                    width: 22,
                    height: 22,
                    child: CircularProgressIndicator(strokeWidth: 3, color: AppColors.ink),
                  )
                : const Icon(Icons.check_circle_outline, size: 28),
            const SizedBox(width: AppSpacing.sm),
            const Text('Submit'),
          ],
        ),
      ),
    );
    Widget submitLabelled({bool compact = false}) => Semantics(
      label: isSubmitting ? 'Checking your writing' : null,
      child: submitButton(compact: compact),
    );

    // One compact cluster for the three secondary tools, so the paper and
    // the single primary action (Submit) carry the weight.
    final cluster = _ToolCluster(onClear: onClear, onUndo: onUndo, onRetry: onRetry);

    if (vertical) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: [
          cluster,
          const SizedBox(height: AppSpacing.md),
          submitLabelled(compact: true),
        ],
      );
    }

    return LayoutBuilder(
      builder: (context, c) {
        if (c.maxWidth < 560) {
          return Row(
            children: [
              Expanded(flex: 3, child: cluster),
              const SizedBox(width: AppSpacing.sm),
              Expanded(flex: 2, child: submitLabelled(compact: true)),
            ],
          );
        }
        return Row(
          children: [
            SizedBox(width: 288, child: cluster),
            const Spacer(),
            ConstrainedBox(constraints: const BoxConstraints(minWidth: 220), child: submitLabelled()),
          ],
        );
      },
    );
  }
}

/// Clear / Undo / Retry as one segmented control. Each segment is a full
/// 64 dp target with an icon and a word.
class _ToolCluster extends StatelessWidget {
  final VoidCallback onClear;
  final VoidCallback onUndo;
  final VoidCallback onRetry;

  const _ToolCluster({required this.onClear, required this.onUndo, required this.onRetry});

  @override
  Widget build(BuildContext context) {
    final tools = [
      ('Clear', Icons.close_rounded, onClear, 'Clear the paper'),
      ('Undo', Icons.undo_rounded, onUndo, 'Undo the last stroke'),
      ('Retry', Icons.replay_rounded, onRetry, 'Start this try again'),
    ];
    return Material(
      key: const Key('tool-cluster'),
      color: AppColors.paper,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(18),
        side: const BorderSide(color: AppColors.hairline, width: 1.5),
      ),
      clipBehavior: Clip.antiAlias,
      child: IntrinsicHeight(
        child: Row(
          children: [
            for (var i = 0; i < tools.length; i++) ...[
              if (i > 0) const VerticalDivider(width: 1, thickness: 1, color: AppColors.hairline),
              Expanded(
                child: Tooltip(
                  message: tools[i].$4,
                  child: InkWell(
                    onTap: tools[i].$3,
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(minHeight: AppSpacing.touchTarget),
                      child: Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          Icon(tools[i].$2, size: 22, color: AppColors.inkMuted),
                          const SizedBox(height: 2),
                          FittedBox(
                            child: Text(
                              tools[i].$1,
                              style: const TextStyle(fontSize: 14, fontWeight: FontWeight.w600, color: AppColors.ink),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
