import 'package:flutter/foundation.dart';

import '../../../core/network/api_client.dart';
import '../../../core/network/api_config.dart';
import '../model/server_status.dart';

class ConnectionViewModel extends ChangeNotifier {
  ConnectionViewModel(this._config, this._client);

  final ApiConfig _config;
  final ApiClient _client;
  bool _disposed = false;

  bool isChecking = false;
  String? error;
  ServerStatus? status;

  String get address => _config.baseUrl;

  Future<void> saveAndCheck(String address) async {
    if (isChecking) return;
    isChecking = true;
    error = null;
    status = null;
    notifyListeners();
    try {
      await _config.save(address);
      status = await _client.checkConnection();
    } on FormatException catch (exception) {
      error = exception.message;
    } catch (_) {
      error =
          'Could not verify the Kemet server. Check the address and network.';
    } finally {
      isChecking = false;
      if (!_disposed) notifyListeners();
    }
  }

  @override
  void dispose() {
    _disposed = true;
    _client.close();
    super.dispose();
  }
}
