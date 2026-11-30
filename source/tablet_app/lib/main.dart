import 'package:flutter/material.dart';

import 'models/learner_journal.dart';
import 'services/api_service.dart';
import 'screens/session_screen.dart';
import 'theme/app_theme.dart';
import 'widgets/app_error.dart';

/// Backend base URL.
///
/// - Android emulator talking to a backend on your host machine: use
///   http://10.0.2.2:8000
/// - iOS simulator / desktop / web (same machine): use http://127.0.0.1:8000
/// - Physical tablet on the same network as the backend: use the host
///   machine's LAN IP, e.g. http://192.168.1.23:8000
///
/// Override at build/run time instead of editing this file:
///   flutter run --dart-define=BACKEND_URL=http://192.168.1.23:8000
const String kBackendUrl = String.fromEnvironment('BACKEND_URL', defaultValue: 'http://127.0.0.1:8000');

void main() {
  // Uncaught errors are logged and shown to the adult as a calm notice
  // (see AppErrors), never as a red screen in front of a child.
  AppErrors.guard(() {
    WidgetsFlutterBinding.ensureInitialized();
    AppErrors.install();
    runApp(const DysgraphiaTutorApp());
  });
}

class DysgraphiaTutorApp extends StatefulWidget {
  final ApiService? api;

  /// Optional journal (tests); the app creates its own otherwise.
  final LearnerJournal? journal;

  const DysgraphiaTutorApp({super.key, this.api, this.journal});

  @override
  State<DysgraphiaTutorApp> createState() => _DysgraphiaTutorAppState();
}

class _DysgraphiaTutorAppState extends State<DysgraphiaTutorApp> {
  late final ApiService _api = widget.api ?? ApiService(baseUrl: kBackendUrl);
  late final LearnerJournal _journal = widget.journal ?? LearnerJournal();

  @override
  void dispose() {
    // Close the HTTP client only when this widget created it.
    if (widget.api == null) _api.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    // The journal sits above the navigator so every screen sees the same
    // record of what really happened in this run.
    return JournalScope(
      journal: _journal,
      child: MaterialApp(
        title: 'Dysgraphia Tutor',
        debugShowCheckedModeBanner: false,
        theme: buildAppTheme(),
        builder: (context, child) => AppErrorNotice(child: child ?? const SizedBox.shrink()),
        home: SessionScreen(api: _api),
      ),
    );
  }
}
