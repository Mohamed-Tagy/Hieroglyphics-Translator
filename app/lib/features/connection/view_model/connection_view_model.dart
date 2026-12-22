import 'package:dio/dio.dart';
import 'package:flutter/foundation.dart';

import '../../../core/network/api_client.dart';
import '../../../core/network/api_config.dart';
import '../model/server_status.dart';

enum ConnectionFailure { invalidAddress, timeout, disconnected }

class ConnectionViewModel extends ChangeNotifier {
  ConnectionViewModel(this._config, this._client);

  final ApiConfig _config;
  final ApiClient _client;
  bool _disposed = false;

  bool isChecking = false;
  String? error;
  ConnectionFailure? failure;
  ServerStatus? status;
  ServerStatus? testedStatus;
  String? testedAddress;

  String get address => _config.baseUrl;

  Future<void> saveAndCheck(String address) => _check(address, save: true);

  Future<void> testConnection(String address) => _check(address, save: false);

  Future<void> _check(String input, {required bool save}) async {
    if (isChecking || _disposed) return;
    isChecking = true;
    error = null;
    failure = null;
    testedStatus = null;
    testedAddress = null;
    String? normalized;
    notifyListeners();
    try {
      normalized = ApiConfig.normalize(input);
      testedAddress = normalized;
      if (save) {
        await _config.save(normalized);
      }
      final isActive = normalized == address;
      if (isActive) {
        status = null;
        if (!_disposed) notifyListeners();
      }
      final response = await _client.checkConnection(address: normalized);
      testedStatus = response;
      if (isActive) status = response;
    } on FormatException catch (exception) {
      failure = ConnectionFailure.invalidAddress;
      error = exception.message;
    } on DioException catch (exception) {
      failure = switch (exception.type) {
        DioExceptionType.connectionTimeout ||
        DioExceptionType.receiveTimeout ||
        DioExceptionType.sendTimeout => ConnectionFailure.timeout,
        _ => ConnectionFailure.disconnected,
      };
      error = failure == ConnectionFailure.timeout
          ? 'No response. Check the address and Wi-Fi, then try again.'
          : 'Could not verify the Kemet server. Check the address and network.';
      if (normalized == address) status = null;
    } catch (_) {
      failure = ConnectionFailure.disconnected;
      error =
          'Could not verify the Kemet server. Check the address and network.';
      if (normalized == address) status = null;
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
