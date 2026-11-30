import 'dart:convert';

import 'package:flutter/services.dart' show AssetBundle, rootBundle;

import 'exercise.dart';

/// The exercise catalogue bundled with the app: the backend's own
/// `/exercises` response, saved as an asset. It lets the home preview and
/// the offline demo draw real letter models without a server. A real session
/// never uses it: sessions always take their exercises from the backend.
abstract final class BundledCatalogue {
  static const assetPath = 'assets/demo/catalogue.json';
  static Future<List<Exercise>>? _cache;
  static Future<String>? _raw;

  /// The asset text exactly as bundled.
  static Future<String> raw([AssetBundle? bundle]) => _raw ??= (bundle ?? rootBundle).loadString(assetPath);

  static Future<List<Exercise>> load([AssetBundle? bundle]) => _cache ??= raw(bundle).then(
    (text) => (jsonDecode(text) as List<dynamic>).map((e) => Exercise.fromJson(e as Map<String, dynamic>)).toList(),
  );

  /// One exercise by id, or null when the catalogue does not have it.
  static Future<Exercise?> byId(String id) async {
    for (final e in await load()) {
      if (e.exerciseId == id) return e;
    }
    return null;
  }
}
