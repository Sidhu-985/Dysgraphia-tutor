// Runs the integration smoke journey as a widget test (no device needed).

import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import '../integration_test/smoke_flow.dart';

void main() {
  for (final size in const [Size(1280, 800), Size(800, 1280)]) {
    testWidgets('smoke: Home -> letter -> trace -> submit -> result at $size', (tester) async {
      tester.view.physicalSize = size;
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.reset);
      await runSmokeFlow(tester, catalogueJson: File('test/fixtures/catalogue.json').readAsStringSync());
    });
  }
}
