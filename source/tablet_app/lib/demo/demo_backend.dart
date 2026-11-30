import 'dart:convert';

import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

import '../models/bundled_catalogue.dart';

/// A stand-in for the tutor server, used only by the evaluator demo.
///
/// It answers the app's requests in memory. No request leaves the device:
/// the HTTP client it returns never opens a socket. The letter models are
/// the real ones (the bundled copy of the backend's `/exercises` response).
/// Everything else is SYNTHETIC and scripted:
///
///  * scores and breakdowns come from [_script], in order, whatever is
///    drawn. They are not computed from the ink;
///  * no policy, gate or safety layer runs. Responses say
///    `policy_mode: "demo"` and `decision_source: "demo_script"`, and the
///    adult screens show that instead of "learned policy" or "fallback".
class DemoBackend {
  /// Marker used wherever the app shows where demo values came from.
  static const policyMode = 'demo';
  static const decisionSource = 'demo_script';
  static const label = 'Demo, synthetic data';

  /// Every request the demo answered ("GET /health", ...), for tests.
  final List<String> requests = [];

  int _attempts = 0;
  int _breaks = 0;
  final List<double> _scores = [];
  bool _ended = false;

  /// Where the letter models come from: the bundled asset unless a test
  /// supplies the same text directly.
  final Future<String> Function() _catalogue;

  DemoBackend({String? catalogueJson})
    : _catalogue = catalogueJson == null ? BundledCatalogue.raw : (() async => catalogueJson);

  http.Client client() => MockClient(_handle);

  // (score, raw action, intervention type, message, shape, baseline)
  static const List<(double, String, String, String, double, double)> _script = [
    (72, 'SHOW_HINT', 'hint', 'Start at the green dot and follow the arrows.', 0.74, 0.62),
    (88, 'CONTINUE_NO_CHANGE', 'continue', 'Nice and steady. Keep going!', 0.90, 0.81),
    (93, 'CONTINUE_NO_CHANGE', 'continue', 'Lovely. One more for practice.', 0.95, 0.90),
  ];

  static const List<String> _features = [
    'prev_score', 'stroke_similarity', 'spacing_accuracy', 'baseline_alignment', 'writing_speed',
    'pressure_variance', 'retry_count', 'fatigue_proxy', 'engagement', 'improvement_trend', 'frustration',
    'consistency', //
  ];

  Future<Map<String, dynamic>?> _exercise(String id) async {
    final all = (jsonDecode(await _catalogue()) as List<dynamic>).cast<Map<String, dynamic>>();
    for (final e in all) {
      if (e['exercise_id'] == id) return e;
    }
    return null;
  }

  http.Response _json(Object body, [int status = 200]) =>
      http.Response.bytes(utf8.encode(jsonEncode(body)), status, headers: {'content-type': 'application/json'});

  Future<http.Response> _handle(http.Request req) async {
    final path = req.url.path;
    requests.add('${req.method} $path');
    if (path == '/health') {
      return _json({
        'status': 'ok',
        'policy': {
          'policy_mode': policyMode,
          'dqn_making_decisions': false,
          'decision_maker': 'Demo script. No server, no policy, no gate.',
        },
      });
    }
    if (path == '/exercises') {
      return http.Response.bytes(utf8.encode(await _catalogue()), 200);
    }
    if (path.startsWith('/exercise/')) {
      final e = await _exercise(path.substring('/exercise/'.length));
      return e == null ? _json({'detail': 'unknown exercise'}, 404) : _json(e);
    }
    if (path == '/session/start') {
      final body = jsonDecode(req.body) as Map<String, dynamic>;
      final e = await _exercise((body['exercise_id'] as String?) ?? 'letter_lower_a');
      if (e == null) return _json({'detail': 'unknown exercise'}, 404);
      _attempts = 0;
      _breaks = 0;
      _scores.clear();
      _ended = false;
      return _json({
        'session_id': 'demo-session',
        'child_id': body['child_id'],
        'exercise': e,
        'data_source': 'demo',
        'policy_mode': policyMode,
        'practice_mode': body['practice_mode'] ?? 'tracing',
      });
    }
    if (path == '/attempt/submit') {
      final body = jsonDecode(req.body) as Map<String, dynamic>;
      final id = body['exercise_id'] as String;
      final e = await _exercise(id);
      if (e == null) return _json({'detail': 'unknown exercise'}, 404);
      final (score, action, type, message, shape, baseline) = _script[_attempts % _script.length];
      _attempts += 1;
      _scores.add(score / 100);
      return _json({
        'session_id': 'demo-session',
        'attempt_id': body['attempt_id'],
        'exercise_id': id,
        'quality_score': score / 100,
        'static_features': <String, dynamic>{},
        'dynamic_features': <String, dynamic>{},
        'state_vector': [score / 100, shape, 0.7, baseline, 0.9, 0.0, 0.0, 0.1 * _attempts, 0.8, 0.1, 0.05, 0.85],
        'state_feature_names': _features,
        'safety': {
          'raw_action_id': 0,
          'raw_action_name': action,
          'safe_action_id': 0,
          'safe_action_name': action,
          'overridden': false,
          'reasons': <String>[],
        },
        'pedagogical': {
          'raw_action_id': 0,
          'raw_action_name': action,
          'shaped_action_id': 0,
          'shaped_action_name': action,
          'overridden': false,
          'rule': null,
          'reason': null,
        },
        'intervention': {
          'action_id': 0,
          'action_name': action,
          'type': type,
          'message': message,
          'params': <String, dynamic>{},
        },
        'reward': 0.0,
        'reward_components': <String, dynamic>{},
        'next_exercise': e,
        'session_summary': <String, dynamic>{},
        'presentation': {'difficulty_level': e['difficulty'], 'template_scale': 1.0, 'mode': 'tracing'},
        'policy_mode': policyMode,
        'decision_source': decisionSource,
        'safety_overridden': false,
        'duplicate_submission': false,
        'handwriting_score': {
          'score': score,
          'normalized': score / 100,
          'breakdown': {
            'shape_similarity': shape,
            'stroke_count_match': 1.0,
            'aspect_ratio_match': 0.88,
            'curvature_similarity': 0.80,
            'direction_consistency': 0.86,
            'baseline_alignment': baseline,
            'pressure_stability': null,
            'expected_strokes': (e['template_strokes'] as List?)?.length ?? 1,
            'actual_strokes': (e['template_strokes'] as List?)?.length ?? 1,
            'pressure_available': false,
          },
        },
        'letter_mastery': {
          'current_exercise_id': id,
          'current_letter': e['target'],
          'current_difficulty_level': e['difficulty'],
          'current_letter_mastered': false,
          'mastered_count_at_level': 0,
          'total_at_level': 26,
          'remaining_at_level': 26,
          'next_exercise_id': id,
          'next_letter': e['target'],
          'all_at_level_mastered': false,
        },
      });
    }
    if (path.endsWith('/summary')) {
      return _json({
        'session_id': 'demo-session',
        'attempt_count': _attempts,
        'score_history': _scores,
        'difficulty_level': 4,
        'break_count': _breaks,
        'ended': _ended,
      });
    }
    if (path.endsWith('/end')) {
      _ended = true;
      return _json(<String, dynamic>{});
    }
    if (path.endsWith('/break_complete')) {
      _breaks += 1;
      return _json(<String, dynamic>{});
    }
    return _json({'detail': 'not part of the demo'}, 404);
  }
}
