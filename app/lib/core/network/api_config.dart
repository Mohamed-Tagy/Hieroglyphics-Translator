import 'dart:io';

import 'package:shared_preferences/shared_preferences.dart';

class ApiConfig {
  ApiConfig(this._preferences);

  final SharedPreferences _preferences;
  static const _key = 'server_url';
  static const _buildUrl = String.fromEnvironment('BACKEND_URL');

  bool get onboardingComplete =>
      _preferences.getBool('onboarding_complete') ?? false;

  Future<void> completeOnboarding() async {
    await _preferences.setBool('onboarding_complete', true);
  }

  String get baseUrl =>
      _preferences.getString(_key) ??
      (_buildUrl.isNotEmpty
          ? normalize(_buildUrl)
          : Platform.isAndroid
          ? 'http://10.0.2.2:8000'
          : 'http://localhost:8000');

  static String normalize(String input) {
    var value = input.trim();
    if (!value.contains('://')) value = 'http://$value';
    final uri = Uri.tryParse(value);
    if (uri == null ||
        !['http', 'https'].contains(uri.scheme) ||
        uri.host.isEmpty ||
        uri.userInfo.isNotEmpty ||
        uri.hasQuery ||
        uri.hasFragment ||
        (uri.path.isNotEmpty && uri.path != '/')) {
      throw const FormatException(
        'Enter a valid HTTP or HTTPS server address.',
      );
    }
    return uri
        .replace(
          port: !uri.hasPort && uri.scheme == 'http' ? 8000 : uri.port,
          path: '',
        )
        .toString();
  }

  Future<void> save(String value) async {
    final normalized = normalize(value);
    if (!await _preferences.setString(_key, normalized)) {
      throw StateError('Could not save the server address.');
    }
  }
}
