import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show SystemUiOverlayStyle;

/// Shared design tokens for Dysgraphia Tutor.
///
/// Identity: midnight navy structure, royal blue for actions, teal for
/// learning, indigo as the quiet second accent, on warm off-white. Writing
/// surfaces always stay plain white.
///
/// Accessibility rule baked into the tokens: the brand teal, success,
/// warning and coral hues do not reach 4.5:1 with white, so they are used
/// as FILLS and GRAPHICS only (on navy, or with navy text). Text and
/// white-on-colour controls use the "ink"/"deep" variants below. The pairs
/// are checked in `test/redesign_test.dart` and `test/design_system_v3_test.dart`
/// (WCAG 2.x formula), not assumed.

/// Child-facing typeface (bundled, SIL OFL). Letters being taught are not
/// set in this font: they are drawn from the backend's own stroke data
/// (LetterGlyph), so they always match the model the learner traces.
const String kAppFontFamily = 'Lexend';

/// Adult-facing typeface (bundled, SIL OFL): the Tutor Insights screen and
/// other supervisor-only surfaces.
const String kAdultFontFamily = 'Inter';

abstract final class AppColors {
  // Brand (from the product palette)
  static const navy = Color(0xFF14243A); // midnight navy: structure, app bars, hero
  static const primary = Color(0xFF4169E1); // royal blue: actions, selection (white text 4.85:1)
  static const indigo = Color(0xFF6B72D9); // second accent (graphics, large text)
  static const brandTeal = Color(0xFF21A99A); // teal as a fill/graphic (never white text on it)

  // Surfaces
  static const bg = Color(0xFFF8F9FC); // warm off-white page
  static const paper = Color(0xFFFFFFFF);
  static const softBlue = Color(0xFFEFF4FB); // tinted panels and wells
  static const track = Color(0xFFE1E8F2);
  static const border = Color(0xFF7A8AA5); // control outlines (>= 3:1 on white and page)
  static const hairline = Color(0xFFDCE3EE);
  static const white = Colors.white;

  /// Secondary text on navy (app bars, hero band).
  static const onNavyMuted = Color(0xFFC3CFE2);

  // Accessible variants for text and white-on-colour controls
  static const primarySoft = Color(0xFFE7ECFB);
  static const primaryDeep = Color(0xFF2F55D4); // royal for text on tinted surfaces (>= 4.5:1)
  static const secondary = Color(0xFF0D746B); // deep teal: learning accent that can carry text
  static const secondarySoft = Color(0xFFDDF3F0);
  static const indigoDeep = Color(0xFF5158C4);
  static const indigoSoft = Color(0xFFE8E9FA);

  // Hero glow (decorative only)
  static const gradientBlue = primary;
  static const gradientGreen = brandTeal;
  static const gradientSky = Color(0xFF8FA8F0);
  static const gradientTeal = indigo;

  // Text
  static const ink = Color(0xFF0F1B2D);
  static const inkMuted = Color(0xFF4A5A72);

  // Writing
  static const guide = Color(0xFF7F93B2);
  static const startDot = Color(0xFF1B7556);

  // Feedback
  static const success = Color(0xFF269B72); // icons and fills (3.5:1 on white)
  static const successInk = Color(0xFF1B7556); // text
  static const successSoft = Color(0xFFE3F4EC);
  static const warning = Color(0xFFE6A23C); // fills and icons on dark only
  static const warningInk = Color(0xFF8A5A0B);
  static const warningSoft = Color(0xFFFDF3E1);
  static const coral = Color(0xFFE77979); // soft coral: fills only
  static const errorInk = Color(0xFFB3373B);
  static const errorSoft = Color(0xFFFCECEC);
  static const info = primary;
  static const infoSoft = primarySoft;

  // Backward-compatible aliases used by existing widgets.
  static const cream = bg;
  static const creamDeep = track;
  static const teal = secondary;
  static const tealSoft = secondarySoft;
  static const lavender = primary;
  static const lavenderSoft = primarySoft;
  static const blue = primary;
  static const blueSoft = primarySoft;
}

/// Named typography roles on top of the Material text theme, so screens ask
/// for a role ("metric", "instruction") instead of repeating sizes.
abstract final class AppType {
  /// Hero display: only the home headline. 44 on phones, 52 on wide screens,
  /// Lexend 700, tracking -1%.
  static TextStyle hero(BuildContext c, {required bool wide}) => TextStyle(
    fontFamily: kAppFontFamily,
    fontSize: wide ? 52 : 44,
    fontWeight: FontWeight.w700,
    height: 1.08,
    letterSpacing: wide ? -0.52 : -0.44,
  );
  static TextStyle display(BuildContext c) => Theme.of(c).textTheme.displaySmall!;
  static TextStyle pageTitle(BuildContext c) => Theme.of(c).textTheme.headlineMedium!;
  static TextStyle section(BuildContext c) => Theme.of(c).textTheme.headlineSmall!;
  static TextStyle subheading(BuildContext c) => Theme.of(c).textTheme.titleLarge!;
  static TextStyle body(BuildContext c) => Theme.of(c).textTheme.bodyLarge!;
  static TextStyle supporting(BuildContext c) => Theme.of(c).textTheme.bodyMedium!.copyWith(color: AppColors.inkMuted);
  static TextStyle label(BuildContext c) => Theme.of(c).textTheme.labelMedium!;

  /// Big numbers (scores, counts). Tabular figures keep columns steady.
  static const metric = TextStyle(
    fontFamily: kAppFontFamily,
    fontSize: 34,
    fontWeight: FontWeight.w700,
    height: 1.05,
    letterSpacing: -0.8,
    color: AppColors.ink,
    fontFeatures: [FontFeature.tabularFigures()],
  );

  /// The sentence that tells the learner what to write.
  static TextStyle instruction(BuildContext c) =>
      Theme.of(c).textTheme.headlineSmall!.copyWith(fontWeight: FontWeight.w700);

  /// Adult-facing text (Inter): denser, neutral, for supervisor surfaces.
  static const adultTitle = TextStyle(
    fontFamily: kAdultFontFamily,
    fontSize: 18,
    fontWeight: FontWeight.w600,
    height: 1.3,
    color: AppColors.ink,
  );
  static const adultBody = TextStyle(
    fontFamily: kAdultFontFamily,
    fontSize: 15,
    fontWeight: FontWeight.w400,
    height: 1.5,
    color: AppColors.ink,
  );
  static const adultMuted = TextStyle(
    fontFamily: kAdultFontFamily,
    fontSize: 14,
    fontWeight: FontWeight.w400,
    height: 1.45,
    color: AppColors.inkMuted,
  );
  static const adultLabel = TextStyle(
    fontFamily: kAdultFontFamily,
    fontSize: 12,
    fontWeight: FontWeight.w600,
    height: 1.3,
    letterSpacing: 0.6,
    color: AppColors.inkMuted,
  );
  static const adultMono = TextStyle(
    fontFamily: kAdultFontFamily,
    fontSize: 14,
    fontWeight: FontWeight.w500,
    height: 1.4,
    color: AppColors.ink,
    fontFeatures: [FontFeature.tabularFigures()],
  );
}

abstract final class AppSpacing {
  static const xs = 4.0;
  static const sm = 8.0;
  static const md = 16.0;
  static const lg = 24.0;
  static const xl = 32.0;
  static const xxl = 48.0;

  /// Minimum size of anything a child taps.
  static const touchTarget = 64.0;

  /// Page gutter: tighter on phones, roomier on tablets.
  static double gutter(double width) => width < 600 ? md : lg;
}

abstract final class AppRadii {
  static const sm = 12.0;
  static const md = 16.0;
  static const lg = 20.0;
  static const xl = 24.0;
  static const xxl = 28.0;

  static BorderRadius all(double r) => BorderRadius.circular(r);
}

abstract final class AppIconSize {
  static const sm = 20.0;
  static const md = 24.0;
  static const lg = 32.0;
  static const xl = 48.0;
}

/// Content widths that keep lines readable on wide tablets.
abstract final class AppLayout {
  static const maxContentWidth = 1180.0;
  static const maxFormWidth = 560.0;

  /// Width at which two-column layouts start.
  static const wideBreakpoint = 860.0;

  /// Breakpoints: compact (phones) < 600 <= medium (tablet portrait) < 860
  /// <= expanded (tablet landscape, laptops) < 1280 <= large (desktop).
  static const compact = 600.0;
  static const large = 1280.0;
}

/// Motion tokens. Every animation in the app goes through [duration], so it
/// becomes instant when the platform asks for reduced motion.
abstract final class AppMotion {
  static const fast = Duration(milliseconds: 150);
  static const medium = Duration(milliseconds: 250);
  static const slow = Duration(milliseconds: 400);

  /// Celebrations and data reveals (score dial, completion).
  static const reveal = Duration(milliseconds: 700);
  static const curve = Curves.easeOutCubic;
  static const emphasized = Curves.easeInOutCubicEmphasized;

  static bool reduced(BuildContext context) => MediaQuery.maybeOf(context)?.disableAnimations ?? false;

  static Duration duration(BuildContext context, Duration d) => reduced(context) ? Duration.zero : d;
}

/// Three elevation levels. Each is two soft layers tinted with the navy (a
/// tight contact shadow plus a wide ambient one), never a single hard drop.
abstract final class AppShadows {
  static List<BoxShadow> _two(double a1, double b1, double y1, double a2, double b2, double y2) => [
    BoxShadow(
      color: AppColors.navy.withValues(alpha: a1),
      blurRadius: b1,
      offset: Offset(0, y1),
    ),
    BoxShadow(
      color: AppColors.navy.withValues(alpha: a2),
      blurRadius: b2,
      offset: Offset(0, y2),
    ),
  ];

  /// Level 1: cards at rest.
  static List<BoxShadow> get resting => _two(0.06, 2, 1, 0.06, 12, 4);

  /// Level 2: the element the eye should land on (start card, result panel).
  static List<BoxShadow> get raised => _two(0.08, 4, 2, 0.10, 28, 12);

  /// Level 3: dialogs and anything floating above the page.
  static List<BoxShadow> get overlay => _two(0.10, 8, 4, 0.14, 48, 24);

  /// Kept for existing call sites: same as [resting].
  static List<BoxShadow> get card => resting;

  /// 1 px inner highlight along the top edge of a raised white card.
  static const Border topHighlight = Border(top: BorderSide(color: Color(0xCCFFFFFF)));
}

abstract final class AppGradients {
  /// The brand gradient. Decorative regions only, never behind writing.
  static const brand = LinearGradient(
    begin: Alignment.topLeft,
    end: Alignment.bottomRight,
    colors: [AppColors.gradientSky, AppColors.gradientBlue, AppColors.gradientTeal, AppColors.gradientGreen],
    stops: [0.0, 0.35, 0.70, 1.0],
  );

  /// Navy overlay laid on top of [brand] where white text sits on it, so the
  /// text keeps at least 4.5:1 contrast across the whole gradient.
  static LinearGradient get scrim => LinearGradient(
    begin: Alignment.topCenter,
    end: Alignment.bottomCenter,
    colors: [AppColors.navy.withValues(alpha: 0.72), AppColors.navy.withValues(alpha: 0.55)],
  );
}

/// Reusable gradient background. Keep writing canvases and cards white.
class AppGradientBackground extends StatelessWidget {
  final Widget child;

  /// Adds a navy scrim so white text placed directly on the gradient stays
  /// readable.
  final bool scrim;

  const AppGradientBackground({super.key, required this.child, this.scrim = false});

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      decoration: const BoxDecoration(gradient: AppGradients.brand),
      child: scrim
          ? DecoratedBox(
              decoration: BoxDecoration(gradient: AppGradients.scrim),
              child: child,
            )
          : child,
    );
  }
}

/// White rounded panel for handwriting or other high-contrast content.
class AppWritingSurface extends StatelessWidget {
  final Widget child;
  final EdgeInsetsGeometry padding;

  const AppWritingSurface({super.key, required this.child, this.padding = const EdgeInsets.all(AppSpacing.md)});

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: padding,
      decoration: BoxDecoration(
        color: AppColors.paper,
        borderRadius: BorderRadius.circular(AppRadii.xl),
        border: Border.all(color: AppColors.border, width: 1.5),
        boxShadow: AppShadows.card,
      ),
      child: child,
    );
  }
}

ThemeData buildAppTheme() {
  final scheme = ColorScheme.fromSeed(seedColor: AppColors.primary, brightness: Brightness.light).copyWith(
    primary: AppColors.primary,
    onPrimary: Colors.white,
    primaryContainer: AppColors.primarySoft,
    onPrimaryContainer: AppColors.ink,
    secondary: AppColors.secondary,
    onSecondary: Colors.white,
    secondaryContainer: AppColors.secondarySoft,
    onSecondaryContainer: AppColors.ink,
    surface: AppColors.paper,
    onSurface: AppColors.ink,
    onSurfaceVariant: AppColors.inkMuted,
    outline: AppColors.border,
    outlineVariant: AppColors.hairline,
    surfaceTint: Colors.transparent,
    error: AppColors.errorInk,
  );

  const base = TextTheme(
    // Lexend runs wider than Roboto, so sizes are ~1 pt smaller for the same
    // optical size. Body text never goes below 16 (15 for adult-only notes).
    displaySmall: TextStyle(fontSize: 32, fontWeight: FontWeight.w700, height: 1.15, letterSpacing: -0.6),
    headlineMedium: TextStyle(fontSize: 28, fontWeight: FontWeight.w700, height: 1.2, letterSpacing: -0.4),
    headlineSmall: TextStyle(fontSize: 24, fontWeight: FontWeight.w600, height: 1.25, letterSpacing: -0.3),
    titleLarge: TextStyle(fontSize: 20, fontWeight: FontWeight.w600, height: 1.3, letterSpacing: -0.2),
    titleMedium: TextStyle(fontSize: 18, fontWeight: FontWeight.w600, height: 1.3),
    titleSmall: TextStyle(fontSize: 16, fontWeight: FontWeight.w600, height: 1.3),
    bodyLarge: TextStyle(fontSize: 18, height: 1.55),
    bodyMedium: TextStyle(fontSize: 16, height: 1.5),
    bodySmall: TextStyle(fontSize: 15, height: 1.45),
    labelLarge: TextStyle(fontSize: 18, fontWeight: FontWeight.w600),
    labelMedium: TextStyle(fontSize: 13, fontWeight: FontWeight.w600, letterSpacing: 0.52),
  );
  final textTheme = base.apply(bodyColor: AppColors.ink, displayColor: AppColors.ink);

  return ThemeData(
    useMaterial3: true,
    fontFamily: kAppFontFamily,
    // One transition everywhere (Android, iOS, web, desktop) so moving between
    // screens always feels the same.
    pageTransitionsTheme: PageTransitionsTheme(
      builders: {for (final p in TargetPlatform.values) p: const ZoomPageTransitionsBuilder()},
    ),
    focusColor: AppColors.primary.withValues(alpha: 0.18),
    hoverColor: AppColors.primary.withValues(alpha: 0.06),
    colorScheme: scheme,
    scaffoldBackgroundColor: AppColors.bg,
    textTheme: textTheme,
    visualDensity: VisualDensity.standard,
    appBarTheme: const AppBarTheme(
      backgroundColor: AppColors.navy,
      foregroundColor: Colors.white,
      surfaceTintColor: Colors.transparent,
      scrolledUnderElevation: 0,
      elevation: 0,
      centerTitle: false,
      toolbarHeight: 64,
      systemOverlayStyle: SystemUiOverlayStyle.light,
      titleTextStyle: TextStyle(
        fontFamily: kAppFontFamily,
        fontSize: 21,
        fontWeight: FontWeight.w600,
        color: Colors.white,
        letterSpacing: -0.2,
      ),
      iconTheme: IconThemeData(color: Colors.white),
      actionsIconTheme: IconThemeData(color: Colors.white),
    ),
    elevatedButtonTheme: ElevatedButtonThemeData(
      style: ElevatedButton.styleFrom(
        backgroundColor: AppColors.primary,
        foregroundColor: Colors.white,
        disabledBackgroundColor: AppColors.track,
        disabledForegroundColor: AppColors.inkMuted,
        elevation: 0,
        minimumSize: const Size(AppSpacing.touchTarget * 2, AppSpacing.touchTarget),
        padding: const EdgeInsets.symmetric(horizontal: AppSpacing.lg, vertical: AppSpacing.md),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(18)),
        textStyle: const TextStyle(fontFamily: kAppFontFamily, fontSize: 19, fontWeight: FontWeight.w600),
      ),
    ),
    // Dark text on a cobalt outline. Controls on navy (e.g. the letter-case
    // switch in the letter page's app bar) override this locally; the global
    // style stays dark so every other outlined button is unaffected.
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: OutlinedButton.styleFrom(
        foregroundColor: AppColors.ink,
        backgroundColor: AppColors.paper,
        minimumSize: const Size(AppSpacing.touchTarget, AppSpacing.touchTarget),
        padding: const EdgeInsets.symmetric(horizontal: AppSpacing.md, vertical: AppSpacing.md),
        // Quiet secondary style: a neutral outline (3.5:1 against the page)
        // so secondary buttons never compete with the cobalt primary action.
        side: const BorderSide(color: AppColors.border, width: 1.5),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(18)),
        textStyle: const TextStyle(fontFamily: kAppFontFamily, fontSize: 17, fontWeight: FontWeight.w600),
      ),
    ),
    textButtonTheme: TextButtonThemeData(
      style: TextButton.styleFrom(
        foregroundColor: AppColors.primary,
        minimumSize: const Size(AppSpacing.touchTarget, 48),
        padding: const EdgeInsets.symmetric(horizontal: AppSpacing.md, vertical: AppSpacing.sm),
        textStyle: const TextStyle(fontFamily: kAppFontFamily, fontSize: 18, fontWeight: FontWeight.w600),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      ),
    ),
    chipTheme: ChipThemeData(
      backgroundColor: AppColors.paper,
      selectedColor: AppColors.primarySoft,
      side: const BorderSide(color: AppColors.hairline, width: 1.5),
      labelStyle: const TextStyle(
        fontFamily: kAppFontFamily,
        fontSize: 16,
        fontWeight: FontWeight.w600,
        color: AppColors.ink,
      ),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      padding: const EdgeInsets.symmetric(horizontal: AppSpacing.sm, vertical: AppSpacing.xs),
    ),
    progressIndicatorTheme: const ProgressIndicatorThemeData(
      color: AppColors.primary,
      linearTrackColor: AppColors.track,
    ),
    dialogTheme: DialogThemeData(
      backgroundColor: AppColors.paper,
      surfaceTintColor: Colors.transparent,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(AppRadii.xl)),
      titleTextStyle: const TextStyle(
        fontFamily: kAppFontFamily,
        fontSize: 24,
        fontWeight: FontWeight.w700,
        color: AppColors.ink,
      ),
      contentTextStyle: const TextStyle(fontFamily: kAppFontFamily, fontSize: 18, height: 1.45, color: AppColors.ink),
    ),
    tooltipTheme: const TooltipThemeData(
      textStyle: TextStyle(fontFamily: kAppFontFamily, fontSize: 15, color: Colors.white),
      decoration: BoxDecoration(color: AppColors.navy, borderRadius: BorderRadius.all(Radius.circular(8))),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: true,
      fillColor: AppColors.paper,
      labelStyle: const TextStyle(fontFamily: kAppFontFamily, fontSize: 18, color: AppColors.inkMuted),
      helperStyle: const TextStyle(fontFamily: kAppFontFamily, fontSize: 15, color: AppColors.inkMuted),
      helperMaxLines: 2,
      errorMaxLines: 3,
      errorStyle: const TextStyle(fontFamily: kAppFontFamily, fontSize: 15, color: AppColors.errorInk),
      border: OutlineInputBorder(borderRadius: BorderRadius.circular(16)),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(16),
        borderSide: const BorderSide(color: AppColors.border, width: 2),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(16),
        borderSide: const BorderSide(color: AppColors.primary, width: 2.5),
      ),
    ),
    cardTheme: CardThemeData(
      color: AppColors.paper,
      surfaceTintColor: Colors.transparent,
      elevation: 2,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
    ),
    dividerTheme: const DividerThemeData(color: AppColors.hairline, thickness: 1, space: 1),
  );
}
