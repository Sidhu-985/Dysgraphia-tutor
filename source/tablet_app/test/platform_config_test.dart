// Release-readiness facts about the generated platform folders. These read
// the files; they do not build an APK (no Android SDK in CI here).

import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

void main() {
  final main = File('android/app/src/main/AndroidManifest.xml').readAsStringSync();
  final debug = File('android/app/src/debug/AndroidManifest.xml').readAsStringSync();

  test('release builds can reach the server: INTERNET is in the main manifest', () {
    expect(main, contains('android.permission.INTERNET'));
  });

  test('plain http is allowed in debug builds only', () {
    expect(main, isNot(contains('usesCleartextTraffic')));
    expect(main, isNot(contains('networkSecurityConfig')));
    expect(debug, contains('@xml/network_security_config'));
    expect(
      File('android/app/src/debug/res/xml/network_security_config.xml').readAsStringSync(),
      contains('cleartextTrafficPermitted="true"'),
    );
    expect(File('android/app/src/main/res/xml/network_security_config.xml').existsSync(), isFalse);
  });

  test('app name and orientation', () {
    expect(main, contains('android:label="Dysgraphia Tutor"'));
    expect(main, contains('android:screenOrientation="fullUser"'));
    expect(File('web/index.html').readAsStringSync(), contains('<title>Dysgraphia Tutor</title>'));
  });
}
