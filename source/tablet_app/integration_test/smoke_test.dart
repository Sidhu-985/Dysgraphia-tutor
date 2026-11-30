// On-device smoke test. Run with a device or emulator attached:
//   flutter test integration_test/smoke_test.dart
// The same journey runs as a widget test in test/smoke_flow_test.dart.

import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

import 'smoke_flow.dart';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('Home -> letter -> trace -> submit -> result', (tester) async {
    final catalogue = await rootBundle.loadString('assets/demo/catalogue.json');
    await runSmokeFlow(tester, catalogueJson: catalogue);
  });
}
